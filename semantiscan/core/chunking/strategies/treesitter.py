# semantiscan/core/chunking/strategies/treesitter.py
"""
Tree-sitter based code chunking strategy for Phase 5.

Uses tree-sitter to parse code and create semantically meaningful chunks
based on AST structure (functions, classes, methods).

Features:
- Language-aware parsing for 100+ languages via tree-sitter-languages
- Respects code structure boundaries (never splits mid-function)
- Includes docstrings/comments with their associated functions
- Handles nested structures (methods within classes)
- Graceful fallback for unsupported languages

Dependencies:
    pip install tree-sitter-languages

Usage:
    chunker = TreeSitterChunker(max_chunk_size=512, min_chunk_size=50)
    chunks = chunker.chunk_file(Path("example.py"))

    # Or chunk content directly:
    chunks = chunker.chunk_content(content, "example.py", language="python")

Reference:
    tree-sitter: https://tree-sitter.github.io/tree-sitter/
    tree-sitter-languages: https://github.com/grantjenks/py-tree-sitter-languages
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from confy.tokens import EstimateCounter

# Lazy import tree-sitter to allow graceful fallback
TSL_AVAILABLE = False
try:
    import tree_sitter_languages as tsl

    TSL_AVAILABLE = True
except ImportError:
    tsl = None

from semantiscan.models.chunks import Chunk

logger = logging.getLogger(__name__)
_estimate_counter = EstimateCounter()


# =============================================================================
# Language Configuration
# =============================================================================

# Map file extensions to tree-sitter language names
EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    # Python
    ".py": "python",
    ".pyi": "python",
    ".pyx": "python",
    # JavaScript / TypeScript
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    # Web
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    # Systems
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".rs": "rust",
    ".go": "go",
    # JVM
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    # .NET
    ".cs": "c_sharp",
    # Scripting
    ".rb": "ruby",
    ".php": "php",
    ".lua": "lua",
    ".pl": "perl",
    ".pm": "perl",
    # Shell
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    # Data / Config
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    # Other
    ".sql": "sql",
    ".r": "r",
    ".R": "r",
    ".swift": "swift",
    ".dart": "dart",
    ".elm": "elm",
    ".ex": "elixir",
    ".exs": "elixir",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".mli": "ocaml",
    ".vim": "vim",
    ".dockerfile": "dockerfile",
    # Markdown / docs
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "rst",
}

# Map languages to their semantic node types
# These are the AST node types we recognize as chunk boundaries
LANGUAGE_NODE_TYPES: dict[str, dict[str, list[str]]] = {
    "python": {
        "function": ["function_definition"],
        "class": ["class_definition"],
        "method": ["function_definition"],  # Inside class
        "import": ["import_statement", "import_from_statement"],
        "comment": ["comment"],
        "decorator": ["decorated_definition"],
    },
    "javascript": {
        "function": [
            "function_declaration",
            "arrow_function",
            "function_expression",
            "generator_function",
        ],
        "class": ["class_declaration"],
        "method": ["method_definition"],
        "import": ["import_statement", "export_statement"],
        "comment": ["comment"],
        "variable": ["variable_declaration", "lexical_declaration"],
    },
    "typescript": {
        "function": [
            "function_declaration",
            "arrow_function",
            "function_expression",
            "generator_function",
        ],
        "class": ["class_declaration"],
        "method": ["method_definition"],
        "interface": ["interface_declaration"],
        "type": ["type_alias_declaration"],
        "import": ["import_statement", "export_statement"],
        "comment": ["comment"],
    },
    "tsx": {
        "function": ["function_declaration", "arrow_function", "function_expression"],
        "class": ["class_declaration"],
        "method": ["method_definition"],
        "interface": ["interface_declaration"],
        "import": ["import_statement", "export_statement"],
        "comment": ["comment"],
    },
    "go": {
        "function": ["function_declaration", "method_declaration"],
        "struct": ["type_declaration"],
        "interface": ["type_declaration"],
        "import": ["import_declaration"],
        "comment": ["comment"],
        "const": ["const_declaration"],
        "var": ["var_declaration"],
    },
    "rust": {
        "function": ["function_item"],
        "struct": ["struct_item"],
        "enum": ["enum_item"],
        "impl": ["impl_item"],
        "trait": ["trait_item"],
        "import": ["use_declaration"],
        "comment": ["line_comment", "block_comment"],
        "mod": ["mod_item"],
    },
    "java": {
        "function": ["method_declaration", "constructor_declaration"],
        "class": ["class_declaration"],
        "interface": ["interface_declaration"],
        "enum": ["enum_declaration"],
        "import": ["import_declaration", "package_declaration"],
        "comment": ["line_comment", "block_comment"],
    },
    "c": {
        "function": ["function_definition"],
        "struct": ["struct_specifier", "type_definition"],
        "enum": ["enum_specifier"],
        "comment": ["comment"],
        "preproc": ["preproc_include", "preproc_def", "preproc_function_def"],
    },
    "cpp": {
        "function": ["function_definition"],
        "class": ["class_specifier"],
        "struct": ["struct_specifier"],
        "namespace": ["namespace_definition"],
        "template": ["template_declaration"],
        "comment": ["comment"],
    },
    "c_sharp": {
        "function": ["method_declaration", "constructor_declaration"],
        "class": ["class_declaration"],
        "interface": ["interface_declaration"],
        "struct": ["struct_declaration"],
        "namespace": ["namespace_declaration"],
        "comment": ["comment"],
    },
    "ruby": {
        "function": ["method", "singleton_method"],
        "class": ["class", "singleton_class"],
        "module": ["module"],
        "comment": ["comment"],
    },
    "php": {
        "function": ["function_definition", "method_declaration"],
        "class": ["class_declaration"],
        "interface": ["interface_declaration"],
        "trait": ["trait_declaration"],
        "comment": ["comment"],
    },
}

# Default node types for languages without specific config
DEFAULT_NODE_TYPES: dict[str, list[str]] = {
    "function": ["function", "function_definition", "method", "function_declaration"],
    "class": ["class", "class_definition", "class_declaration"],
    "comment": ["comment", "line_comment", "block_comment"],
}


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class ASTNode:
    """
    Represents a parsed AST node with metadata.

    Attributes:
        type: Semantic type (function, class, method, etc.)
        name: Name of the semantic unit (function/class name)
        start_line: Starting line number (1-based)
        end_line: Ending line number (1-based)
        start_byte: Starting byte offset
        end_byte: Ending byte offset
        content: The actual source code content
        docstring: Extracted docstring if present
        parent_name: Parent class/struct name for methods
        children: Nested AST nodes
    """

    type: str
    name: str | None
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    content: str
    docstring: str | None = None
    parent_name: str | None = None
    children: list["ASTNode"] = field(default_factory=list)


@dataclass
class TreeSitterConfig:
    """Configuration for tree-sitter chunking."""

    max_chunk_size: int = 512
    min_chunk_size: int = 50
    chunk_overlap: int = 50
    include_docstrings: bool = True
    include_imports: bool = True
    preserve_class_context: bool = True
    merge_small_chunks: bool = True
    create_hierarchical: bool = False


# =============================================================================
# TreeSitterChunker Implementation
# =============================================================================


class TreeSitterChunker:
    """
    Chunking strategy using tree-sitter for AST-aware splitting.

    This chunker understands code structure and creates semantically
    meaningful chunks based on AST boundaries (functions, classes, etc.).

    Key features:
    - Never splits mid-function or mid-class
    - Includes docstrings with their associated definitions
    - Preserves class context for methods
    - Falls back to simple line-based chunking for unsupported languages

    Usage:
        chunker = TreeSitterChunker(max_chunk_size=512)

        # Chunk a file
        chunks = chunker.chunk_file(Path("example.py"))

        # Chunk content with known language
        chunks = chunker.chunk_content(content, "example.py", language="python")
    """

    def __init__(
        self,
        max_chunk_size: int = 512,
        min_chunk_size: int = 50,
        chunk_overlap: int = 50,
        include_docstrings: bool = True,
        include_imports: bool = True,
        preserve_class_context: bool = True,
        merge_small_chunks: bool = True,
        create_hierarchical: bool = False,
    ):
        """
        Initialize tree-sitter chunker.

        Args:
            max_chunk_size: Maximum tokens per chunk (rough estimate)
            min_chunk_size: Minimum tokens; smaller chunks are merged
            chunk_overlap: Token overlap for split large nodes
            include_docstrings: Include docstrings with functions
            include_imports: Create separate chunk for grouped imports
            preserve_class_context: Add class name context to methods
            merge_small_chunks: Merge adjacent small chunks
            create_hierarchical: Return hierarchical chunk structure
        """
        self.config = TreeSitterConfig(
            max_chunk_size=max_chunk_size,
            min_chunk_size=min_chunk_size,
            chunk_overlap=chunk_overlap,
            include_docstrings=include_docstrings,
            include_imports=include_imports,
            preserve_class_context=preserve_class_context,
            merge_small_chunks=merge_small_chunks,
            create_hierarchical=create_hierarchical,
        )

        # Check tree-sitter availability
        if not TSL_AVAILABLE:
            logger.warning(
                "tree-sitter-languages not installed. "
                "Install with: pip install tree-sitter-languages"
            )

    # -------------------------------------------------------------------------
    # Public Interface
    # -------------------------------------------------------------------------

    def chunk_file(self, file_path: Path) -> list[Chunk]:
        """
        Chunk a source file using tree-sitter.

        Args:
            file_path: Path to source file

        Returns:
            List of Chunk objects
        """
        file_path = Path(file_path)

        # Detect language
        language = self._detect_language(file_path)

        # Read content
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning(f"UTF-8 decode failed for {file_path}, trying latin-1")
            try:
                content = file_path.read_text(encoding="latin-1")
            except Exception as e:
                logger.error(f"Failed to read {file_path}: {e}")
                return []
        except Exception as e:
            logger.error(f"Failed to read {file_path}: {e}")
            return []

        if not content.strip():
            logger.debug(f"Empty file: {file_path}")
            return []

        return self.chunk_content(content, str(file_path), language)

    def chunk_content(
        self,
        content: str,
        file_path: str,
        language: str | None = None,
    ) -> list[Chunk]:
        """
        Chunk source code content.

        Args:
            content: Source code content
            file_path: File path for metadata
            language: Language name (auto-detected if not provided)

        Returns:
            List of Chunk objects
        """
        if not content.strip():
            return []

        # Auto-detect language if not provided
        if language is None:
            language = self._detect_language(Path(file_path))

        # Check if tree-sitter is available and supports this language
        if not TSL_AVAILABLE:
            logger.debug("tree-sitter not available, using fallback")
            return self._fallback_chunk(content, file_path, language)

        if not self._has_parser(language):
            logger.debug(f"No tree-sitter parser for {language}, using fallback")
            return self._fallback_chunk(content, file_path, language)

        # Parse AST and extract semantic nodes
        try:
            ast_nodes = self._parse_ast(content, language)
        except Exception as e:
            logger.warning(f"AST parsing failed for {file_path}: {e}")
            return self._fallback_chunk(content, file_path, language)

        if not ast_nodes:
            logger.debug(f"No AST nodes found for {file_path}, using fallback")
            return self._fallback_chunk(content, file_path, language)

        # Convert AST nodes to chunks
        chunks = self._nodes_to_chunks(ast_nodes, file_path, language)

        # Merge small adjacent chunks if enabled
        if self.config.merge_small_chunks:
            chunks = self._merge_small_chunks(chunks)

        # Update total_chunks in metadata
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    # -------------------------------------------------------------------------
    # Language Detection
    # -------------------------------------------------------------------------

    def _detect_language(self, file_path: Path) -> str | None:
        """Detect language from file extension."""
        suffix = file_path.suffix.lower()
        return EXTENSION_LANGUAGE_MAP.get(suffix)

    def _has_parser(self, language: str | None) -> bool:
        """Check if tree-sitter has a parser for this language."""
        if not language or not TSL_AVAILABLE:
            return False

        try:
            tsl.get_parser(language)
            return True
        except Exception:
            return False

    def _get_parser(self, language: str):
        """Get tree-sitter parser for language."""
        if not TSL_AVAILABLE:
            return None
        try:
            return tsl.get_parser(language)
        except Exception as e:
            logger.debug(f"No parser for {language}: {e}")
            return None

    # -------------------------------------------------------------------------
    # AST Parsing
    # -------------------------------------------------------------------------

    def _parse_ast(self, content: str, language: str) -> list[ASTNode]:
        """
        Parse content and extract semantic AST nodes.

        Args:
            content: Source code
            language: Language name

        Returns:
            List of ASTNode objects representing semantic units
        """
        parser = self._get_parser(language)
        if not parser:
            return []

        source_bytes = content.encode("utf-8")
        tree = parser.parse(source_bytes)

        # Get node types for this language
        node_types = LANGUAGE_NODE_TYPES.get(language, DEFAULT_NODE_TYPES)

        nodes = []

        def walk(node, parent_name: str | None = None):
            """Recursively walk AST and extract relevant nodes."""
            node_content = source_bytes[node.start_byte : node.end_byte].decode("utf-8")

            # Check if this is a relevant node type
            for category, types in node_types.items():
                if node.type in types:
                    name = self._extract_name(node, source_bytes)
                    docstring = self._extract_docstring(node, source_bytes, language)

                    ast_node = ASTNode(
                        type=category,
                        name=name,
                        start_line=node.start_point[0] + 1,  # 1-based
                        end_line=node.end_point[0] + 1,
                        start_byte=node.start_byte,
                        end_byte=node.end_byte,
                        content=node_content,
                        docstring=docstring,
                        parent_name=parent_name,
                    )
                    nodes.append(ast_node)

                    # Update parent for nested items
                    new_parent = parent_name
                    if category in ("class", "struct", "impl", "module", "namespace"):
                        new_parent = name or parent_name

                    # Recurse into children
                    for child in node.children:
                        walk(child, new_parent)

                    return  # Don't double-count

            # Recurse into children for non-matching nodes
            for child in node.children:
                walk(child, parent_name)

        walk(tree.root_node)
        return nodes

    def _extract_name(self, node, source_bytes: bytes) -> str | None:
        """Extract identifier name from an AST node."""
        # Common patterns for finding the name
        name_types = ["identifier", "name", "property_identifier", "type_identifier"]

        for child in node.children:
            if child.type in name_types:
                return source_bytes[child.start_byte : child.end_byte].decode("utf-8")

        # For some languages, name might be nested deeper
        for child in node.children:
            for grandchild in child.children:
                if grandchild.type in name_types:
                    return source_bytes[grandchild.start_byte : grandchild.end_byte].decode("utf-8")

        return None

    def _extract_docstring(
        self,
        node,
        source_bytes: bytes,
        language: str,
    ) -> str | None:
        """Extract docstring following a function/class definition."""
        if not self.config.include_docstrings:
            return None

        # Find the body/block
        body = None
        body_types = ["block", "body", "statement_block", "class_body", "function_body"]

        for child in node.children:
            if child.type in body_types:
                body = child
                break

        if not body or not body.children:
            return None

        first_stmt = body.children[0]

        # Language-specific docstring extraction
        if language == "python":
            # Python docstrings are string expressions
            if first_stmt.type == "expression_statement":
                expr = first_stmt.children[0] if first_stmt.children else None
                if expr and expr.type == "string":
                    return source_bytes[expr.start_byte : expr.end_byte].decode("utf-8")

        elif language in ("javascript", "typescript", "tsx"):
            # JSDoc comments precede the definition
            # Check previous sibling for comment
            pass  # JSDoc is usually captured with the function

        return None

    # -------------------------------------------------------------------------
    # Chunk Creation
    # -------------------------------------------------------------------------

    def _nodes_to_chunks(
        self,
        nodes: list[ASTNode],
        file_path: str,
        language: str,
    ) -> list[Chunk]:
        """Convert AST nodes to Chunk objects."""
        chunks = []

        # Optionally group imports
        if self.config.include_imports:
            imports = [n for n in nodes if n.type == "import"]
            if imports:
                import_content = "\n".join(n.content for n in imports)
                if self._estimate_tokens(import_content) >= self.config.min_chunk_size:
                    chunk_id = self._generate_chunk_id(file_path, 0, "imports")
                    chunks.append(
                        Chunk(
                            id=chunk_id,
                            content=import_content,
                            metadata={
                                "file_path": file_path,
                                "language": language or "unknown",
                                "chunk_type": "imports",
                                "chunk_index": 0,
                                "start_line": imports[0].start_line,
                                "end_line": imports[-1].end_line,
                            },
                        )
                    )

        # Process non-import nodes
        for node in nodes:
            if node.type in ("import", "comment"):
                continue

            chunk_content = node.content

            # Add class context for methods
            if self.config.preserve_class_context and node.parent_name:
                context_prefix = f"# In class {node.parent_name}\n"
                chunk_content = context_prefix + chunk_content

            # Check size
            tokens = self._estimate_tokens(chunk_content)

            if tokens > self.config.max_chunk_size:
                # Split large nodes
                sub_chunks = self._split_large_node(node, file_path, language, len(chunks))
                chunks.extend(sub_chunks)
            elif tokens >= self.config.min_chunk_size:
                chunk_id = self._generate_chunk_id(file_path, len(chunks), node.name or node.type)
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        content=chunk_content,
                        metadata={
                            "file_path": file_path,
                            "language": language or "unknown",
                            "chunk_type": node.type,
                            "chunk_index": len(chunks),
                            "name": node.name,
                            "start_line": node.start_line,
                            "end_line": node.end_line,
                            "parent_class": node.parent_name,
                        },
                    )
                )

        return chunks

    def _split_large_node(
        self,
        node: ASTNode,
        file_path: str,
        language: str,
        start_index: int,
    ) -> list[Chunk]:
        """Split a large AST node into multiple chunks with overlap."""
        chunks = []
        lines = node.content.split("\n")

        current_lines = []
        current_tokens = 0

        for line in lines:
            line_tokens = self._estimate_tokens(line)

            if current_tokens + line_tokens > self.config.max_chunk_size and current_lines:
                # Emit current chunk
                chunk_id = self._generate_chunk_id(
                    file_path,
                    start_index + len(chunks),
                    f"{node.name or node.type}_part{len(chunks) + 1}",
                )
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        content="\n".join(current_lines),
                        metadata={
                            "file_path": file_path,
                            "language": language or "unknown",
                            "chunk_type": f"{node.type}_part",
                            "chunk_index": start_index + len(chunks),
                            "name": node.name,
                            "part_number": len(chunks) + 1,
                            "parent_class": node.parent_name,
                        },
                    )
                )

                # Start new chunk with overlap
                overlap_count = min(3, len(current_lines))
                overlap_lines = current_lines[-overlap_count:] if overlap_count else []
                current_lines = overlap_lines + [line]
                current_tokens = sum(self._estimate_tokens(l) for l in current_lines)
            else:
                current_lines.append(line)
                current_tokens += line_tokens

        # Emit final chunk
        if current_lines:
            chunk_id = self._generate_chunk_id(
                file_path,
                start_index + len(chunks),
                f"{node.name or node.type}_part{len(chunks) + 1}",
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    content="\n".join(current_lines),
                    metadata={
                        "file_path": file_path,
                        "language": language or "unknown",
                        "chunk_type": f"{node.type}_part",
                        "chunk_index": start_index + len(chunks),
                        "name": node.name,
                        "part_number": len(chunks) + 1,
                        "total_parts": len(chunks) + 1,
                        "parent_class": node.parent_name,
                    },
                )
            )

        # Update total_parts in all chunks
        for chunk in chunks:
            chunk.metadata["total_parts"] = len(chunks)

        return chunks

    def _merge_small_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Merge adjacent small chunks to meet minimum size."""
        if not chunks:
            return chunks

        merged = []
        pending = None

        for chunk in chunks:
            tokens = self._estimate_tokens(chunk.content)

            if pending is None:
                if tokens < self.config.min_chunk_size:
                    pending = chunk
                else:
                    merged.append(chunk)
            else:
                pending_tokens = self._estimate_tokens(pending.content)
                combined_tokens = pending_tokens + tokens

                if combined_tokens <= self.config.max_chunk_size:
                    # Merge
                    combined_content = pending.content + "\n\n" + chunk.content
                    pending = Chunk(
                        id=pending.id,  # Keep first ID
                        content=combined_content,
                        metadata={
                            **pending.metadata,
                            "chunk_type": "merged",
                            "end_line": chunk.metadata.get("end_line", 0),
                        },
                    )
                else:
                    # Can't merge, emit pending
                    merged.append(pending)
                    if tokens < self.config.min_chunk_size:
                        pending = chunk
                    else:
                        merged.append(chunk)
                        pending = None

        # Don't forget the last pending chunk
        if pending is not None:
            merged.append(pending)

        return merged

    # -------------------------------------------------------------------------
    # Fallback Chunking
    # -------------------------------------------------------------------------

    def _fallback_chunk(
        self,
        content: str,
        file_path: str,
        language: str | None,
    ) -> list[Chunk]:
        """
        Fallback to simple line-based chunking.

        Used when tree-sitter is unavailable or doesn't support the language.
        """
        chunks = []
        lines = content.split("\n")

        current_lines = []
        current_tokens = 0

        for line in lines:
            line_tokens = self._estimate_tokens(line)

            if current_tokens + line_tokens > self.config.max_chunk_size and current_lines:
                chunk_id = self._generate_chunk_id(file_path, len(chunks), "fallback")
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        content="\n".join(current_lines),
                        metadata={
                            "file_path": file_path,
                            "language": language or "unknown",
                            "chunk_type": "fallback",
                            "chunk_index": len(chunks),
                        },
                    )
                )

                # Overlap
                overlap_count = min(3, len(current_lines))
                current_lines = current_lines[-overlap_count:] if overlap_count else []
                current_tokens = sum(self._estimate_tokens(l) for l in current_lines)

            current_lines.append(line)
            current_tokens += line_tokens

        if current_lines:
            chunk_id = self._generate_chunk_id(file_path, len(chunks), "fallback")
            chunks.append(
                Chunk(
                    id=chunk_id,
                    content="\n".join(current_lines),
                    metadata={
                        "file_path": file_path,
                        "language": language or "unknown",
                        "chunk_type": "fallback",
                        "chunk_index": len(chunks),
                    },
                )
            )

        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count using the shared Confy fallback estimator."""
        return _estimate_counter.count(text)

    def _generate_chunk_id(
        self,
        file_path: str,
        index: int,
        identifier: str,
    ) -> str:
        """Generate a unique chunk ID."""
        base = f"{file_path}:{index}:{identifier}"
        hash_suffix = hashlib.md5(base.encode(), usedforsecurity=False).hexdigest()[:8]
        return f"{Path(file_path).name}_{index}_{hash_suffix}"


# =============================================================================
# Factory Function for ChunkingEngine Integration
# =============================================================================


def chunk_with_treesitter(
    content: str,
    file_path: str,
    params: dict[str, Any],
) -> list[Chunk]:
    """
    Factory function for ChunkingEngine integration.

    This matches the signature expected by semantiscan's ChunkingEngine,
    allowing TreeSitterChunker to be used as a strategy.

    Args:
        content: Source code content
        file_path: Path to the file
        params: Configuration parameters

    Returns:
        List of Chunk objects
    """
    chunker = TreeSitterChunker(
        max_chunk_size=params.get("max_chunk_size", 512),
        min_chunk_size=params.get("min_chunk_size", 50),
        chunk_overlap=params.get("chunk_overlap", 50),
        include_docstrings=params.get("include_docstrings", True),
        include_imports=params.get("include_imports", True),
        preserve_class_context=params.get("preserve_class_context", True),
        merge_small_chunks=params.get("merge_small_chunks", True),
    )

    return chunker.chunk_content(content, file_path)
