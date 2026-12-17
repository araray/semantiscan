# semantiscan/analysis/__init__.py
"""
Code intelligence for semantiscan.

This package provides structural analysis capabilities:

- **Structure extraction** — Module → Class → Method hierarchies,
  function signatures, decorators, docstrings.
- **Symbol indexing** — Cross-reference index for "find references"
  and "find definition" queries.
- **Dependency graph** — Import/dependency analysis with cycle
  detection and impact assessment.
- **Language registry** — Extension-to-language mapping with
  metadata about comment styles, tree-sitter availability, etc.

Quick start::

    from semantiscan.analysis import StructureExtractor, build_dependency_graph

    extractor = StructureExtractor()
    project = extractor.extract_project(Path("myproject"))

    # Find all classes
    classes = project.get_symbols_by_kind("class")

    # Build dependency graph
    graph = build_dependency_graph(project)
    deps = graph.get_dependents("mypackage.database")

References:
    - SEMANTISCAN_SPECIFICATION.md Sections 29–32 (Code Intelligence)
    - SEMANTISCAN_SPECIFICATION.md Section 71 (Phase 5)
"""

from __future__ import annotations

from .cpp_declarations import (
    CppDeclarationSpan,
    CppIncludeSite,
    cpp_language,
    extract_cpp_declarations,
    extract_cpp_includes,
    extract_cpp_local_includes,
)
from .declarations import (
    DeclarationSpan,
    ecmascript_language,
    extract_ecmascript_declarations,
)
from .dependencies import (
    DependencyGraph,
    ModuleDependency,
    build_dependency_graph,
)
from .language_registry import (
    LanguageInfo,
    LanguageRegistry,
    get_default_registry,
)
from .structure import (
    ModuleStructure,
    ProjectStructure,
    PythonImport,
    StructureExtractor,
    Symbol,
    extract_python_imports,
    extract_python_structure,
    extract_structure,
)
from .symbols import (
    SymbolIndex,
    SymbolReference,
    build_symbol_index,
)
from .symbol_suggestions import suggest_declarations

__all__ = [
    # ECMAScript declarations (exact byte spans)
    "DeclarationSpan",
    "ecmascript_language",
    "extract_ecmascript_declarations",
    # C++ declarations (exact byte spans)
    "CppDeclarationSpan",
    "CppIncludeSite",
    "cpp_language",
    "extract_cpp_declarations",
    "extract_cpp_includes",
    "extract_cpp_local_includes",
    # Structure (§29)
    "Symbol",
    "ModuleStructure",
    "ProjectStructure",
    "PythonImport",
    "StructureExtractor",
    "extract_python_structure",
    "extract_python_imports",
    "extract_structure",
    # Symbols (§30)
    "SymbolIndex",
    "SymbolReference",
    "build_symbol_index",
    "suggest_declarations",
    # Dependencies (§31)
    "DependencyGraph",
    "ModuleDependency",
    "build_dependency_graph",
    # Language Registry (§32)
    "LanguageInfo",
    "LanguageRegistry",
    "get_default_registry",
]
