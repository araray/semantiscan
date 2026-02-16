# semantiscan/analysis/language_registry.py
"""
Language registry for semantiscan.

Maps file extensions to language configurations and capabilities.
All language-specific data is driven by configuration (confy) or
explicit registration — *not* hardcoded tables.  The built-in
defaults are fallbacks only and can be overridden at startup.

Integration with chunking:
    The existing ``semantiscan.chunking.detect_language()`` function
    uses a flat ``extension → language`` map.  This registry provides
    a richer abstraction that includes comment styles, tree-sitter
    availability, and chunk-type hints.  It can export a flat map via
    :meth:`LanguageRegistry.to_extension_map` for backward compat.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 32 (Language Registry)
    - SEMANTISCAN_SPECIFICATION.md Section 11.2 (Language Detection)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)

__all__ = [
    "LanguageInfo",
    "LanguageRegistry",
    "get_default_registry",
]


# ─── Data model ────────────────────────────────────────────────────────


@dataclass
class LanguageInfo:
    """Information about a programming language.

    Attributes:
        name: Canonical language identifier (e.g. ``"python"``).
        extensions: File extensions including the dot (e.g. ``[".py", ".pyw"]``).
        comment_styles: Comment prefix strings (e.g. ``["#"]`` or ``["//", "/*"]``).
        tree_sitter_available: Whether a tree-sitter grammar is installed.
        chunk_types: AST node types the tree-sitter chunker should extract.
        string_delimiters: String literal delimiters for the language.
        multiline_comment: Tuple of (open, close) for block comments, or *None*.
    """

    name: str
    extensions: List[str]
    comment_styles: List[str] = field(default_factory=list)
    tree_sitter_available: bool = False
    chunk_types: List[str] = field(default_factory=list)
    string_delimiters: List[str] = field(default_factory=lambda: ['"', "'"])
    multiline_comment: Optional[tuple] = None


# ─── Registry ──────────────────────────────────────────────────────────


class LanguageRegistry:
    """Registry of supported programming languages.

    Populated from configuration or explicit :meth:`register` calls,
    with sensible defaults when created via :func:`get_default_registry`.

    Thread-safe for reads after initial population.  Not designed for
    concurrent mutation.

    Examples:
        >>> registry = get_default_registry()
        >>> registry.get_language(".py")
        'python'
        >>> info = registry.get_info("python")
        >>> info.comment_styles
        ['#']
    """

    def __init__(self) -> None:
        self._languages: Dict[str, LanguageInfo] = {}
        self._extension_map: Dict[str, str] = {}

    # ── Mutation ────────────────────────────────────────────────────

    def register(self, info: LanguageInfo) -> None:
        """Register (or update) a language.

        Args:
            info: Language information to register.  Extensions are
                  lower-cased before storage.  If the language name
                  already exists the entry is replaced.
        """
        self._languages[info.name] = info
        for ext in info.extensions:
            self._extension_map[ext.lower()] = info.name

    def register_many(self, items: List[LanguageInfo]) -> None:
        """Batch-register multiple languages."""
        for item in items:
            self.register(item)

    # ── Queries ─────────────────────────────────────────────────────

    def get_language(self, extension: str) -> Optional[str]:
        """Get canonical language name from a file extension.

        Args:
            extension: File extension including the dot (e.g. ``".py"``).
                       Case-insensitive.

        Returns:
            Language name or *None* if unrecognised.
        """
        return self._extension_map.get(extension.lower())

    def get_language_for_path(self, file_path: str) -> Optional[str]:
        """Get language name from a full file path.

        Args:
            file_path: Absolute or relative file path.

        Returns:
            Language name or *None*.
        """
        from pathlib import Path as _P

        return self.get_language(_P(file_path).suffix)

    def get_info(self, language: str) -> Optional[LanguageInfo]:
        """Get full language info by canonical name.

        Args:
            language: Language identifier (e.g. ``"python"``).

        Returns:
            :class:`LanguageInfo` or *None*.
        """
        return self._languages.get(language)

    @property
    def supported_extensions(self) -> Set[str]:
        """All registered file extensions (lower-cased, with dot)."""
        return set(self._extension_map.keys())

    @property
    def supported_languages(self) -> Set[str]:
        """All registered language names."""
        return set(self._languages.keys())

    def is_supported(self, extension: str) -> bool:
        """Check whether a file extension is recognised.

        Args:
            extension: File extension (e.g. ``".rs"``).
        """
        return extension.lower() in self._extension_map

    # ── Export / interop ────────────────────────────────────────────

    def to_extension_map(self) -> Dict[str, str]:
        """Export a flat ``{ext: language}`` dict for backward compat.

        Compatible with ``semantiscan.chunking.configure_language_map()``.
        """
        return dict(self._extension_map)

    def __len__(self) -> int:
        return len(self._languages)

    def __contains__(self, language: str) -> bool:
        return language in self._languages

    def __repr__(self) -> str:
        return (
            f"LanguageRegistry(languages={len(self._languages)}, "
            f"extensions={len(self._extension_map)})"
        )


# ─── Default registry builder ──────────────────────────────────────────


def _detect_tree_sitter(module_name: str) -> bool:
    """Check if a tree-sitter grammar package is importable."""
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def get_default_registry() -> LanguageRegistry:
    """Create a :class:`LanguageRegistry` pre-populated with built-in
    defaults.

    Tree-sitter availability is probed at call time.  Override entries
    afterward with :meth:`LanguageRegistry.register` if needed.

    Returns:
        A fresh, fully populated :class:`LanguageRegistry`.
    """
    registry = LanguageRegistry()

    defaults: List[LanguageInfo] = [
        LanguageInfo(
            name="python",
            extensions=[".py", ".pyw", ".pyi"],
            comment_styles=["#"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_python"),
            chunk_types=[
                "function_definition",
                "class_definition",
                "decorated_definition",
            ],
            string_delimiters=['"', "'", '"""', "'''"],
        ),
        LanguageInfo(
            name="javascript",
            extensions=[".js", ".jsx", ".mjs", ".cjs"],
            comment_styles=["//"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_javascript"),
            chunk_types=[
                "function_declaration",
                "class_declaration",
                "arrow_function",
                "export_statement",
            ],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="typescript",
            extensions=[".ts", ".tsx"],
            comment_styles=["//"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_typescript"),
            chunk_types=[
                "function_declaration",
                "class_declaration",
                "interface_declaration",
                "type_alias_declaration",
                "export_statement",
            ],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="rust",
            extensions=[".rs"],
            comment_styles=["//"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_rust"),
            chunk_types=[
                "function_item",
                "impl_item",
                "struct_item",
                "enum_item",
                "trait_item",
            ],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="go",
            extensions=[".go"],
            comment_styles=["//"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_go"),
            chunk_types=["function_declaration", "method_declaration", "type_declaration"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="java",
            extensions=[".java"],
            comment_styles=["//"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_java"),
            chunk_types=[
                "class_declaration",
                "method_declaration",
                "interface_declaration",
            ],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="cpp",
            extensions=[".cpp", ".cc", ".cxx", ".hpp", ".h", ".hxx"],
            comment_styles=["//"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_cpp"),
            chunk_types=["function_definition", "class_specifier", "struct_specifier"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="c",
            extensions=[".c"],
            comment_styles=["//"],
            tree_sitter_available=_detect_tree_sitter("tree_sitter_c"),
            chunk_types=["function_definition", "struct_specifier"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="ruby",
            extensions=[".rb", ".rake", ".gemspec"],
            comment_styles=["#"],
            chunk_types=["method", "class", "module"],
        ),
        LanguageInfo(
            name="php",
            extensions=[".php"],
            comment_styles=["//", "#"],
            chunk_types=["function_definition", "class_declaration", "method_declaration"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="swift",
            extensions=[".swift"],
            comment_styles=["//"],
            chunk_types=["function_declaration", "class_declaration", "protocol_declaration"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="kotlin",
            extensions=[".kt", ".kts"],
            comment_styles=["//"],
            chunk_types=["function_declaration", "class_declaration"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="scala",
            extensions=[".scala", ".sc"],
            comment_styles=["//"],
            chunk_types=["function_definition", "class_definition", "object_definition"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="shell",
            extensions=[".sh", ".bash", ".zsh"],
            comment_styles=["#"],
            chunk_types=["function_definition"],
        ),
        # ── Markup / data languages ────────────────────────────────
        LanguageInfo(
            name="markdown",
            extensions=[".md", ".markdown", ".mdx"],
            comment_styles=[],
        ),
        LanguageInfo(
            name="toml",
            extensions=[".toml"],
            comment_styles=["#"],
        ),
        LanguageInfo(
            name="yaml",
            extensions=[".yaml", ".yml"],
            comment_styles=["#"],
        ),
        LanguageInfo(
            name="json",
            extensions=[".json", ".jsonl", ".jsonc"],
            comment_styles=[],
        ),
        LanguageInfo(
            name="xml",
            extensions=[".xml", ".xsd", ".xsl"],
            comment_styles=[],
            multiline_comment=("<!--", "-->"),
        ),
        LanguageInfo(
            name="html",
            extensions=[".html", ".htm"],
            comment_styles=[],
            multiline_comment=("<!--", "-->"),
        ),
        LanguageInfo(
            name="css",
            extensions=[".css", ".scss", ".sass", ".less"],
            comment_styles=["//"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="sql",
            extensions=[".sql"],
            comment_styles=["--"],
            multiline_comment=("/*", "*/"),
        ),
        LanguageInfo(
            name="text",
            extensions=[".txt", ".text", ".log", ".cfg", ".ini"],
            comment_styles=[],
        ),
    ]

    registry.register_many(defaults)
    return registry
