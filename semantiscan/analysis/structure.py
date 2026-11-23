# semantiscan/analysis/structure.py
"""
Code structure extraction.

Builds a structural model of the codebase:

- Module → Class → Method hierarchy
- Function signatures with type annotations
- Import relationships
- Decorator information
- Module and class docstrings

This data enriches chunk metadata and enables structural queries
like "show me the class hierarchy for authentication" or "what
methods does ``DatabasePool`` expose?".

Strategy:
    - **Python**: Uses the stdlib ``ast`` module — always available,
      no extra dependencies.
    - **Other languages**: Delegates to tree-sitter when the grammar
      is installed.  Falls back to a minimal regex-based heuristic
      otherwise (captures functions/classes but not signatures).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 29 (Code Structure Analysis)
"""

from __future__ import annotations

import ast
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "Symbol",
    "ModuleStructure",
    "PythonImport",
    "ProjectStructure",
    "StructureExtractor",
    "extract_python_structure",
    "extract_python_imports",
    "extract_structure",
]


# =====================================================================
# Data Models
# =====================================================================


@dataclass
class Symbol:
    """A named code symbol (function, class, variable, module).

    Attributes:
        name: Short name (e.g. ``"login"``).
        qualified_name: Dot-separated path (e.g. ``"auth.Auth.login"``).
        kind: One of ``"module"``, ``"class"``, ``"function"``,
              ``"method"``, ``"variable"``, ``"constant"``.
        file_path: File where the symbol is defined.
        start_line: First line (1-based).
        end_line: Last line (1-based).
        signature: Human-readable signature string, if applicable.
        docstring: First line of the docstring, or *None*.
        decorators: Decorator names (without ``@``).
        parent: Qualified name of the enclosing symbol, or *None*.
        children: Qualified names of immediate children.
    """

    name: str
    qualified_name: str
    kind: str
    file_path: str
    start_line: int
    end_line: int
    signature: str | None = None
    docstring: str | None = None
    decorators: list[str] = field(default_factory=list)
    parent: str | None = None
    children: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (JSON-safe)."""
        return {
            "name": self.name,
            "qualified_name": self.qualified_name,
            "kind": self.kind,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "signature": self.signature,
            "docstring": self.docstring,
            "decorators": self.decorators,
            "parent": self.parent,
            "children": list(self.children),
        }


@dataclass(frozen=True)
class PythonImport:
    """A static import statement and its inclusive one-based source span."""

    module: str
    member: str | None
    level: int
    start_line: int
    end_line: int


def _python_imports(tree: ast.AST) -> tuple[PythonImport, ...]:
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = node.end_lineno or node.lineno
            if isinstance(node, ast.ImportFrom):
                sites.extend(
                    PythonImport(node.module or "", alias.name, node.level, node.lineno, end)
                    for alias in node.names
                )
            else:
                sites.extend(
                    PythonImport(alias.name, None, 0, node.lineno, end) for alias in node.names
                )
    return tuple(sorted(sites, key=lambda site: site.start_line))


def extract_python_imports(source: str | bytes, *, file_path: str) -> tuple[PythonImport, ...]:
    """Parse caller-owned Python source without loading the module or reading its imports."""
    return _python_imports(ast.parse(source, filename=file_path))


@dataclass
class ModuleStructure:
    """Structural model of a single source file.

    Attributes:
        file_path: Relative or absolute path string.
        language: Canonical language identifier (e.g. ``"python"``).
        imports: Raw import strings found in the file.
        symbols: Top-level and nested symbols extracted.
        module_docstring: Module-level docstring, if present.
        import_sites: Parsed Python import statements, or None for legacy structure data.
    """

    file_path: str
    language: str
    imports: list[str] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    module_docstring: str | None = None
    import_sites: tuple[PythonImport, ...] | None = None


@dataclass
class ProjectStructure:
    """Structural model of an entire project / collection of files.

    Provides efficient lookups by qualified name and parent
    traversal.  Populated incrementally via :meth:`add_module`.
    """

    root_path: str
    modules: dict[str, ModuleStructure] = field(default_factory=dict)
    symbol_index: dict[str, Symbol] = field(default_factory=dict)

    # ── Mutation ────────────────────────────────────────────────────

    def add_module(self, module: ModuleStructure) -> None:
        """Add a module and index all its symbols."""
        self.modules[module.file_path] = module
        for sym in module.symbols:
            self.symbol_index[sym.qualified_name] = sym

    # ── Queries ─────────────────────────────────────────────────────

    def get_symbol(self, qualified_name: str) -> Symbol | None:
        """Look up a symbol by its fully-qualified name."""
        return self.symbol_index.get(qualified_name)

    def get_children(self, qualified_name: str) -> list[Symbol]:
        """Return direct children of a symbol.

        For a class, this returns methods and nested classes.
        """
        return [s for s in self.symbol_index.values() if s.parent == qualified_name]

    def get_symbols_in_file(self, file_path: str) -> list[Symbol]:
        """Return all symbols defined in a specific file."""
        mod = self.modules.get(file_path)
        return list(mod.symbols) if mod else []

    def get_symbols_by_kind(self, kind: str) -> list[Symbol]:
        """Return all symbols of a given kind across the project.

        Args:
            kind: ``"class"``, ``"function"``, ``"method"``, etc.
        """
        return [s for s in self.symbol_index.values() if s.kind == kind]

    def search_symbols(self, pattern: str) -> list[Symbol]:
        """Search symbols by name (case-insensitive substring match).

        Args:
            pattern: Search string.

        Returns:
            Matching symbols, sorted by qualified name.
        """
        pat_lower = pattern.lower()
        matches = [s for s in self.symbol_index.values() if pat_lower in s.name.lower()]
        return sorted(matches, key=lambda s: s.qualified_name)

    @property
    def stats(self) -> dict[str, int]:
        """Summary counts by symbol kind."""
        counts: dict[str, int] = {}
        for sym in self.symbol_index.values():
            counts[sym.kind] = counts.get(sym.kind, 0) + 1
        counts["modules"] = len(self.modules)
        return counts


# =====================================================================
# Python Extractor (ast-based, zero extra deps)
# =====================================================================


def _format_python_signature(node: ast.FunctionDef) -> str:
    """Build a human-readable signature string from an AST node."""
    parts: list[str] = []
    args = node.args

    # Positional-only
    for arg in args.posonlyargs:
        parts.append(_arg_repr(arg))
    if args.posonlyargs:
        parts.append("/")

    # Regular positional / keyword
    n_defaults = len(args.defaults)
    n_args = len(args.args)
    for i, arg in enumerate(args.args):
        default_index = i - (n_args - n_defaults)
        default = args.defaults[default_index] if default_index >= 0 else None
        parts.append(_arg_repr(arg, default))

    # *args
    if args.vararg:
        parts.append(f"*{_arg_repr(args.vararg)}")
    elif args.kwonlyargs:
        parts.append("*")

    # Keyword-only
    for i, arg in enumerate(args.kwonlyargs):
        default = args.kw_defaults[i]
        parts.append(_arg_repr(arg, default))

    # **kwargs
    if args.kwarg:
        parts.append(f"**{_arg_repr(args.kwarg)}")

    sig = f"({', '.join(parts)})"

    # Return annotation
    if node.returns:
        sig += f" -> {ast.unparse(node.returns)}"

    return sig


def _arg_repr(arg: ast.arg, default: ast.expr | None = None) -> str:
    """Format a single function argument."""
    s = arg.arg
    if arg.annotation:
        s += f": {ast.unparse(arg.annotation)}"
    if default is not None:
        s += f" = {ast.unparse(default)}"
    return s


def _get_docstring_first_line(node: ast.AST) -> str | None:
    """Extract the first line of a docstring from an AST node."""
    ds = ast.get_docstring(node)
    if not ds:
        return None
    first_line = ds.strip().split("\n")[0].strip()
    return first_line if first_line else None


def _get_decorator_names(node: ast.AST) -> list[str]:
    """Extract decorator names from a function or class node."""
    decorators: list[str] = []
    for dec in getattr(node, "decorator_list", []):
        try:
            decorators.append(ast.unparse(dec))
        except Exception:
            decorators.append("<unknown>")
    return decorators


def extract_python_structure(
    source: str,
    file_path: str,
    module_prefix: str = "",
) -> ModuleStructure:
    """Extract structure from Python source code using ``ast``.

    Args:
        source: Python source code string.
        file_path: File path (for metadata).
        module_prefix: Dot-prefix for qualified names
            (e.g. ``"mypackage.submodule"``).

    Returns:
        :class:`ModuleStructure` with all extracted symbols.

    The extractor handles:
        - Module-level functions and classes
        - Nested classes and methods
        - Static methods, class methods, properties
        - Decorator detection
        - Import extraction
        - Type-annotated signatures
    """
    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        logger.warning("Syntax error in %s: %s — skipping", file_path, exc)
        return ModuleStructure(file_path=file_path, language="python")

    module = ModuleStructure(
        file_path=file_path,
        language="python",
        module_docstring=_get_docstring_first_line(tree),
        import_sites=_python_imports(tree),
    )

    # ── Extract imports ─────────────────────────────────────────────
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module.imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            for alias in node.names:
                module.imports.append(f"{base}.{alias.name}" if base else alias.name)

    # ── Extract symbols (recursive) ────────────────────────────────
    _walk_python_symbols(
        tree,
        symbols=module.symbols,
        file_path=file_path,
        prefix=module_prefix,
        parent_qname=None,
        source_lines=source.split("\n"),
    )

    return module


def _walk_python_symbols(
    node: ast.AST,
    *,
    symbols: list[Symbol],
    file_path: str,
    prefix: str,
    parent_qname: str | None,
    source_lines: list[str],
) -> None:
    """Recursively walk AST nodes and extract symbols."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "method" if parent_qname and "." in (parent_qname or "") else "function"
            # If inside a class, it's a method
            if isinstance(node, ast.ClassDef):
                kind = "method"
            name = child.name
            qname = f"{prefix}.{name}" if prefix else name
            decorators = _get_decorator_names(child)

            sym = Symbol(
                name=name,
                qualified_name=qname,
                kind=kind,
                file_path=file_path,
                start_line=child.lineno,
                end_line=child.end_lineno or child.lineno,
                signature=_format_python_signature(child),
                docstring=_get_docstring_first_line(child),
                decorators=decorators,
                parent=parent_qname,
            )
            symbols.append(sym)

            # If parent exists, register as child
            if parent_qname:
                for s in symbols:
                    if s.qualified_name == parent_qname:
                        s.children.append(qname)
                        break

            # Recurse into nested functions/classes
            _walk_python_symbols(
                child,
                symbols=symbols,
                file_path=file_path,
                prefix=qname,
                parent_qname=qname,
                source_lines=source_lines,
            )

        elif isinstance(child, ast.ClassDef):
            name = child.name
            qname = f"{prefix}.{name}" if prefix else name
            decorators = _get_decorator_names(child)

            # Build a simple signature showing base classes
            bases = []
            for base in child.bases:
                try:
                    bases.append(ast.unparse(base))
                except Exception:
                    bases.append("?")
            sig = f"({', '.join(bases)})" if bases else None

            sym = Symbol(
                name=name,
                qualified_name=qname,
                kind="class",
                file_path=file_path,
                start_line=child.lineno,
                end_line=child.end_lineno or child.lineno,
                signature=sig,
                docstring=_get_docstring_first_line(child),
                decorators=decorators,
                parent=parent_qname,
            )
            symbols.append(sym)

            if parent_qname:
                for s in symbols:
                    if s.qualified_name == parent_qname:
                        s.children.append(qname)
                        break

            # Recurse into class body
            _walk_python_symbols(
                child,
                symbols=symbols,
                file_path=file_path,
                prefix=qname,
                parent_qname=qname,
                source_lines=source_lines,
            )


# =====================================================================
# Generic / Fallback Extractor (regex-based)
# =====================================================================


# Patterns for common language constructs
_FUNCTION_PATTERNS: dict[str, re.Pattern] = {
    "javascript": re.compile(
        r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)",
        re.MULTILINE,
    ),
    "typescript": re.compile(
        r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*(?:<[^>]*>)?\s*\(([^)]*)\)",
        re.MULTILINE,
    ),
    "rust": re.compile(
        r"^(?:pub\s+)?(?:async\s+)?fn\s+(\w+)\s*(?:<[^>]*>)?\s*\(([^)]*)\)",
        re.MULTILINE,
    ),
    "go": re.compile(r"^func\s+(?:\([^)]*\)\s+)?(\w+)\s*\(([^)]*)\)", re.MULTILINE),
    "java": re.compile(
        r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:\w+\s+)+(\w+)\s*\(([^)]*)\)\s*(?:throws\s+\w+)?\s*\{",
        re.MULTILINE,
    ),
}

_CLASS_PATTERNS: dict[str, re.Pattern] = {
    "javascript": re.compile(r"^(?:export\s+)?class\s+(\w+)", re.MULTILINE),
    "typescript": re.compile(r"^(?:export\s+)?class\s+(\w+)", re.MULTILINE),
    "rust": re.compile(r"^(?:pub\s+)?(?:struct|enum|trait)\s+(\w+)", re.MULTILINE),
    "go": re.compile(r"^type\s+(\w+)\s+struct", re.MULTILINE),
    "java": re.compile(r"^(?:public\s+)?(?:abstract\s+)?class\s+(\w+)", re.MULTILINE),
}


def extract_generic_structure(
    source: str,
    file_path: str,
    language: str,
    module_prefix: str = "",
) -> ModuleStructure:
    """Regex-based fallback extractor for non-Python languages.

    Extracts functions and classes using language-specific patterns.
    Less precise than AST-based extraction but works without extra deps.

    Args:
        source: Source code string.
        file_path: File path.
        language: Language identifier.
        module_prefix: Dot-prefix for qualified names.

    Returns:
        :class:`ModuleStructure` with best-effort extracted symbols.
    """
    module = ModuleStructure(file_path=file_path, language=language)
    lines = source.split("\n")

    # Extract functions
    fn_pattern = _FUNCTION_PATTERNS.get(language)
    if fn_pattern:
        for match in fn_pattern.finditer(source):
            name = match.group(1)
            params = match.group(2).strip() if match.lastindex and match.lastindex >= 2 else ""
            line_no = source[: match.start()].count("\n") + 1
            qname = f"{module_prefix}.{name}" if module_prefix else name
            # Estimate end line (next function or class, or EOF)
            end_line = _estimate_end_line(source, match.end(), lines)
            module.symbols.append(
                Symbol(
                    name=name,
                    qualified_name=qname,
                    kind="function",
                    file_path=file_path,
                    start_line=line_no,
                    end_line=end_line,
                    signature=f"({params})" if params else "()",
                )
            )

    # Extract classes / types
    cls_pattern = _CLASS_PATTERNS.get(language)
    if cls_pattern:
        for match in cls_pattern.finditer(source):
            name = match.group(1)
            line_no = source[: match.start()].count("\n") + 1
            qname = f"{module_prefix}.{name}" if module_prefix else name
            end_line = _estimate_end_line(source, match.end(), lines)
            module.symbols.append(
                Symbol(
                    name=name,
                    qualified_name=qname,
                    kind="class",
                    file_path=file_path,
                    start_line=line_no,
                    end_line=end_line,
                )
            )

    return module


def _estimate_end_line(source: str, match_end: int, lines: list[str]) -> int:
    """Heuristic: estimate end line for a construct starting at match_end."""
    current_line = source[:match_end].count("\n") + 1
    # Simple heuristic: look for next blank line or next construct
    for i in range(current_line, min(current_line + 200, len(lines))):
        line = lines[i] if i < len(lines) else ""
        # Detect next top-level construct
        stripped = line.lstrip()
        if stripped and not stripped[0].isspace() and i > current_line + 1:
            if any(
                stripped.startswith(kw)
                for kw in (
                    "def ",
                    "class ",
                    "fn ",
                    "func ",
                    "function ",
                    "pub ",
                    "type ",
                    "export ",
                )
            ):
                return i
    return min(current_line + 20, len(lines))


# =====================================================================
# Unified Entry Point
# =====================================================================


class StructureExtractor:
    """Facade that dispatches to the appropriate language-specific
    extractor.

    Usage::

        extractor = StructureExtractor()
        module = extractor.extract_file(Path("src/auth.py"))
        for sym in module.symbols:
            print(f"{sym.kind}: {sym.qualified_name}")

    Custom extractors can be registered for additional languages
    via :meth:`register_extractor`.
    """

    def __init__(self) -> None:
        self._extractors: dict[str, Callable[..., ModuleStructure]] = {
            "python": self._extract_python,
        }

    def register_extractor(self, language: str, fn: Callable[..., ModuleStructure]) -> None:
        """Register a custom extractor for a language.

        The callable must accept ``(source, file_path, module_prefix)``
        and return a :class:`ModuleStructure`.
        """
        self._extractors[language] = fn

    def extract_file(
        self,
        path: Path,
        *,
        language: str | None = None,
        module_prefix: str = "",
    ) -> ModuleStructure:
        """Extract structure from a single source file.

        Args:
            path: Path to the source file.
            language: Language override.  If *None*, detected from
                      the file extension using the language registry.
            module_prefix: Dot-prefix for qualified names.

        Returns:
            :class:`ModuleStructure` for the file.
        """
        if language is None:
            from .language_registry import get_default_registry

            registry = get_default_registry()
            language = registry.get_language_for_path(str(path)) or "unknown"

        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Cannot read %s: %s", path, exc)
            return ModuleStructure(file_path=str(path), language=language)

        return self.extract_source(
            source,
            file_path=str(path),
            language=language,
            module_prefix=module_prefix,
        )

    def extract_source(
        self,
        source: str,
        *,
        file_path: str,
        language: str,
        module_prefix: str = "",
    ) -> ModuleStructure:
        """Extract structure from source code string.

        Args:
            source: Source code content.
            file_path: File path for metadata.
            language: Language identifier.
            module_prefix: Dot-prefix for qualified names.

        Returns:
            :class:`ModuleStructure`.
        """
        extractor = self._extractors.get(language)
        if extractor:
            return extractor(source, file_path, module_prefix)
        # Fallback to regex
        return extract_generic_structure(source, file_path, language, module_prefix)

    def extract_project(
        self,
        root: Path,
        *,
        file_paths: list[Path] | None = None,
        language_filter: str | None = None,
    ) -> ProjectStructure:
        """Extract structure from an entire project directory.

        Args:
            root: Project root directory.
            file_paths: Explicit file list.  If *None*, discovers
                        files under *root* with known extensions.
            language_filter: If set, only extract files of this language.

        Returns:
            :class:`ProjectStructure` with all modules indexed.
        """
        from .language_registry import get_default_registry

        registry = get_default_registry()
        project = ProjectStructure(root_path=str(root))

        if file_paths is None:
            file_paths = self._discover_files(root, registry)

        for fp in file_paths:
            lang = registry.get_language_for_path(str(fp))
            if lang is None:
                continue
            if language_filter and lang != language_filter:
                continue

            # Derive module prefix from relative path
            try:
                rel = fp.relative_to(root)
                prefix = str(rel.with_suffix("")).replace("/", ".").replace("\\", ".")
            except ValueError:
                prefix = fp.stem

            mod = self.extract_file(fp, language=lang, module_prefix=prefix)
            project.add_module(mod)

        return project

    def _discover_files(self, root: Path, registry: Any) -> list[Path]:
        """Discover source files under root using registry extensions."""
        files: list[Path] = []
        skip_dirs = {
            "__pycache__",
            ".git",
            "node_modules",
            ".venv",
            "venv",
            ".tox",
            "build",
            "dist",
            ".mypy_cache",
            ".pytest_cache",
        }

        for item in root.rglob("*"):
            if item.is_file() and registry.is_supported(item.suffix):
                # Skip hidden and excluded directories
                parts = item.relative_to(root).parts
                if not any(p in skip_dirs or p.startswith(".") for p in parts[:-1]):
                    files.append(item)

        return sorted(files)

    # ── Private dispatchers ─────────────────────────────────────────

    @staticmethod
    def _extract_python(source: str, file_path: str, module_prefix: str) -> ModuleStructure:
        return extract_python_structure(source, file_path, module_prefix)


# Convenience top-level function


def extract_structure(
    source: str,
    *,
    file_path: str,
    language: str,
    module_prefix: str = "",
) -> ModuleStructure:
    """Extract structure from a source string.

    Convenience wrapper around :class:`StructureExtractor`.

    Args:
        source: Source code.
        file_path: Path for metadata.
        language: Language identifier.
        module_prefix: Qualified-name prefix.

    Returns:
        :class:`ModuleStructure`.
    """
    return StructureExtractor().extract_source(
        source,
        file_path=file_path,
        language=language,
        module_prefix=module_prefix,
    )
