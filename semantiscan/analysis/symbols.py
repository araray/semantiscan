# semantiscan/analysis/symbols.py
"""
Symbol extraction and cross-reference indexing.

Given a :class:`~semantiscan.analysis.structure.ProjectStructure`, this
module builds a cross-reference index that enables queries such as:

- "Find all references to ``AuthManager``"
- "What methods does ``DatabasePool`` expose?"
- "Where is ``validate_token`` called from?"

The index is purely text-based (scanning source for name occurrences).
It does **not** resolve scopes or perform type inference — that would
require a full type-checker.  The heuristic approach is sufficient for
RAG context enrichment and developer exploration.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 30 (Symbol Extraction & Cross-References)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from .structure import ModuleStructure, ProjectStructure, Symbol

logger = logging.getLogger(__name__)

__all__ = [
    "SymbolReference",
    "SymbolIndex",
    "build_symbol_index",
]


# =====================================================================
# Data Models
# =====================================================================


@dataclass
class SymbolReference:
    """A location where a symbol is referenced (used, not defined).

    Attributes:
        symbol_name: Short name of the referenced symbol.
        referencing_file: File that contains the reference.
        line: Line number (1-based) of the reference.
        context: Short surrounding text snippet.
        referencing_symbol: Qualified name of the symbol that contains
            the reference, or *None* if at module level.
    """

    symbol_name: str
    referencing_file: str
    line: int
    context: str = ""
    referencing_symbol: Optional[str] = None


@dataclass
class SymbolEntry:
    """An entry in the symbol index combining definition and references.

    Attributes:
        symbol: The symbol definition.
        references: Locations where this symbol is referenced.
        imported_by: Modules that import this symbol.
    """

    symbol: Symbol
    references: List[SymbolReference] = field(default_factory=list)
    imported_by: List[str] = field(default_factory=list)

    @property
    def reference_count(self) -> int:
        """Total number of references (excluding the definition)."""
        return len(self.references)


class SymbolIndex:
    """Cross-reference index for symbols across a project.

    Built from a :class:`ProjectStructure` by scanning source files
    for occurrences of defined symbol names.

    Thread-safe for reads after :meth:`build`.

    Examples:
        >>> project = extractor.extract_project(Path("myproject"))
        >>> index = build_symbol_index(project, source_reader=Path.read_text)
        >>> refs = index.find_references("AuthManager")
        >>> for ref in refs:
        ...     print(f"  {ref.referencing_file}:{ref.line}")
    """

    def __init__(self) -> None:
        self._entries: Dict[str, SymbolEntry] = {}
        self._name_to_qualified: Dict[str, List[str]] = {}

    # ── Build ───────────────────────────────────────────────────────

    def add_definition(self, symbol: Symbol) -> None:
        """Add a symbol definition to the index."""
        entry = SymbolEntry(symbol=symbol)
        self._entries[symbol.qualified_name] = entry
        self._name_to_qualified.setdefault(symbol.name, []).append(symbol.qualified_name)

    def add_reference(self, ref: SymbolReference, qualified_name: str) -> None:
        """Add a reference to a known symbol."""
        entry = self._entries.get(qualified_name)
        if entry:
            entry.references.append(ref)

    def add_import_reference(self, qualified_name: str, importing_file: str) -> None:
        """Record that a file imports a symbol."""
        entry = self._entries.get(qualified_name)
        if entry and importing_file not in entry.imported_by:
            entry.imported_by.append(importing_file)

    # ── Queries ─────────────────────────────────────────────────────

    def find_references(self, name: str) -> List[SymbolReference]:
        """Find all references to a symbol by short or qualified name.

        If *name* is a short name that resolves to multiple qualified
        names, references for all of them are returned.

        Args:
            name: Symbol name (short or fully-qualified).

        Returns:
            List of :class:`SymbolReference` sorted by file and line.
        """
        # Try qualified name first
        entry = self._entries.get(name)
        if entry:
            return sorted(entry.references, key=lambda r: (r.referencing_file, r.line))

        # Fall back to short name
        qnames = self._name_to_qualified.get(name, [])
        refs: List[SymbolReference] = []
        for qn in qnames:
            e = self._entries.get(qn)
            if e:
                refs.extend(e.references)
        return sorted(refs, key=lambda r: (r.referencing_file, r.line))

    def find_definition(self, name: str) -> Optional[Symbol]:
        """Find the definition of a symbol.

        Args:
            name: Short or qualified name.

        Returns:
            :class:`Symbol` or *None*.
        """
        entry = self._entries.get(name)
        if entry:
            return entry.symbol

        qnames = self._name_to_qualified.get(name, [])
        if qnames:
            e = self._entries.get(qnames[0])
            return e.symbol if e else None
        return None

    def get_entry(self, qualified_name: str) -> Optional[SymbolEntry]:
        """Get the full entry for a symbol by qualified name."""
        return self._entries.get(qualified_name)

    def most_referenced(self, top_n: int = 20) -> List[SymbolEntry]:
        """Return symbols with the most references.

        Args:
            top_n: Maximum entries to return.

        Returns:
            Entries sorted by reference count (descending).
        """
        entries = sorted(
            self._entries.values(),
            key=lambda e: e.reference_count,
            reverse=True,
        )
        return entries[:top_n]

    def unreferenced_symbols(self) -> List[Symbol]:
        """Return symbols that are never referenced (potential dead code).

        Excludes: ``__init__``, ``__main__``, ``main``, private names
        starting with ``_``.
        """
        excluded = {"__init__", "__main__", "main", "__all__"}
        return [
            e.symbol
            for e in self._entries.values()
            if e.reference_count == 0
            and e.symbol.name not in excluded
            and not e.symbol.name.startswith("_")
            and e.symbol.kind in ("function", "method", "class")
        ]

    @property
    def total_symbols(self) -> int:
        return len(self._entries)

    @property
    def total_references(self) -> int:
        return sum(e.reference_count for e in self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, qualified_name: str) -> bool:
        return qualified_name in self._entries


# =====================================================================
# Builder
# =====================================================================


def build_symbol_index(
    project: ProjectStructure,
    *,
    source_reader: Optional[object] = None,
    skip_small_names: int = 2,
) -> SymbolIndex:
    """Build a :class:`SymbolIndex` from a :class:`ProjectStructure`.

    Phase 1: Populate definitions from the project's symbol index.
    Phase 2: Scan each source file for occurrences of known symbol
             names (text-based cross-referencing).

    Args:
        project: A populated :class:`ProjectStructure`.
        source_reader: A callable ``(file_path: str) -> str`` that
            returns source code.  If *None*, reads from disk using
            ``Path.read_text()``.
        skip_small_names: Skip symbol names shorter than this
            (avoids noise from ``x``, ``i``, etc.).

    Returns:
        A fully populated :class:`SymbolIndex`.
    """
    index = SymbolIndex()

    # Phase 1: Register all definitions
    for sym in project.symbol_index.values():
        index.add_definition(sym)

    # Collect names worth searching for (avoid very short names)
    searchable: Dict[str, List[str]] = {}
    for sym in project.symbol_index.values():
        if len(sym.name) >= skip_small_names and sym.kind in (
            "function",
            "method",
            "class",
            "variable",
            "constant",
        ):
            searchable.setdefault(sym.name, []).append(sym.qualified_name)

    if not searchable:
        return index

    # Build a combined regex for efficient scanning
    # Sort by length descending to match longest names first
    sorted_names = sorted(searchable.keys(), key=len, reverse=True)
    # Escape names for regex and use word boundaries
    pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted_names) + r")\b")

    # Phase 2: Scan source files for references
    read_fn = source_reader if callable(source_reader) else _default_reader

    for file_path, module in project.modules.items():
        try:
            source = read_fn(file_path)  # type: ignore[operator]
        except Exception:
            continue

        # Build set of names *defined* in this file (to avoid self-refs at def site)
        defined_here: Set[str] = set()
        defined_lines: Dict[str, Set[int]] = {}
        for sym in module.symbols:
            defined_here.add(sym.name)
            defined_lines.setdefault(sym.name, set()).add(sym.start_line)

        lines = source.split("\n")
        for line_no, line_text in enumerate(lines, start=1):
            for match in pattern.finditer(line_text):
                name = match.group(1)
                # Skip if this is the definition line itself
                if name in defined_lines and line_no in defined_lines[name]:
                    continue

                # Find the enclosing symbol for context
                enclosing = _find_enclosing_symbol(module, line_no)

                context = line_text.strip()[:120]

                # Add reference to all matching qualified names
                for qname in searchable.get(name, []):
                    # Skip self-references (definition file + same symbol)
                    if (
                        qname.endswith(f".{name}")
                        and file_path
                        == project.symbol_index.get(
                            qname,
                            Symbol(
                                name="",
                                qualified_name="",
                                kind="",
                                file_path="",
                                start_line=0,
                                end_line=0,
                            ),
                        ).file_path
                    ):
                        sym_def = project.symbol_index.get(qname)
                        if sym_def and sym_def.start_line <= line_no <= sym_def.end_line:
                            continue

                    ref = SymbolReference(
                        symbol_name=name,
                        referencing_file=file_path,
                        line=line_no,
                        context=context,
                        referencing_symbol=enclosing,
                    )
                    index.add_reference(ref, qname)

        # Cross-reference imports
        for imp in module.imports:
            # Check if any known symbol matches the import
            parts = imp.split(".")
            for i in range(len(parts)):
                candidate = ".".join(parts[i:])
                if candidate in index:
                    index.add_import_reference(candidate, file_path)

    return index


def _find_enclosing_symbol(module: ModuleStructure, line: int) -> Optional[str]:
    """Find the qualified name of the innermost symbol enclosing a line."""
    best: Optional[Symbol] = None
    for sym in module.symbols:
        if sym.start_line <= line <= sym.end_line:
            if best is None or (sym.end_line - sym.start_line) < (best.end_line - best.start_line):
                best = sym
    return best.qualified_name if best else None


def _default_reader(file_path: str) -> str:
    """Default source reader: read UTF-8 from disk."""
    return Path(file_path).read_text(encoding="utf-8", errors="replace")
