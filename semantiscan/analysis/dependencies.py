# semantiscan/analysis/dependencies.py
"""
Dependency graph analysis for codebases.

Analyses import / dependency relationships between modules:

- "Show me everything that depends on the database module"
- "What would break if I changed the auth API?"
- Smart context assembly: when retrieving auth code, pull related
  database code too.

The graph is built from :class:`~semantiscan.analysis.structure.ProjectStructure`
import data.  For Python files it uses the extracted ``imports`` list;
for other languages it falls back to regex-based import detection.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 31 (Dependency Graph Analysis)
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from .structure import ProjectStructure

logger = logging.getLogger(__name__)

__all__ = [
    "ModuleDependency",
    "DependencyGraph",
    "build_dependency_graph",
]


# =====================================================================
# Data Models
# =====================================================================


@dataclass
class ModuleDependency:
    """Dependency information for a single module.

    Attributes:
        file_path: Path of the module.
        module_name: Derived module name (e.g. ``"mypackage.auth"``).
        imports: Set of module names this module imports.
        imported_by: Set of module names that import this module.
        external_imports: Imports that are NOT part of the project
            (third-party or stdlib).
    """

    file_path: str
    module_name: str
    imports: Set[str] = field(default_factory=set)
    imported_by: Set[str] = field(default_factory=set)
    external_imports: Set[str] = field(default_factory=set)


class DependencyGraph:
    """Directed dependency graph for a project.

    Nodes are module names (derived from file paths relative to the
    project root).  Edges represent import relationships:
    ``A → B`` means "A imports B".

    Examples:
        >>> graph = build_dependency_graph(project)
        >>> graph.get_imports("mypackage.auth")
        {'mypackage.database', 'mypackage.config'}
        >>> graph.get_importers("mypackage.database")
        {'mypackage.auth', 'mypackage.api'}
        >>> graph.get_dependents("mypackage.database")
        {'mypackage.auth', 'mypackage.api', 'mypackage.middleware'}
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, ModuleDependency] = {}
        # Adjacency: importer → set of imported
        self._edges: Dict[str, Set[str]] = defaultdict(set)
        # Reverse adjacency: imported → set of importers
        self._reverse_edges: Dict[str, Set[str]] = defaultdict(set)

    # ── Mutation ────────────────────────────────────────────────────

    def add_module(self, dep: ModuleDependency) -> None:
        """Add a module node to the graph."""
        self._nodes[dep.module_name] = dep

    def add_edge(self, importer: str, imported: str) -> None:
        """Record that *importer* imports *imported*."""
        self._edges[importer].add(imported)
        self._reverse_edges[imported].add(importer)
        # Update the ModuleDependency objects if they exist
        if importer in self._nodes:
            self._nodes[importer].imports.add(imported)
        if imported in self._nodes:
            self._nodes[imported].imported_by.add(importer)

    # ── Direct queries ──────────────────────────────────────────────

    def get_imports(self, module_name: str) -> Set[str]:
        """Return modules directly imported by *module_name*."""
        return set(self._edges.get(module_name, set()))

    def get_importers(self, module_name: str) -> Set[str]:
        """Return modules that directly import *module_name*."""
        return set(self._reverse_edges.get(module_name, set()))

    def get_dependency(self, module_name: str) -> Optional[ModuleDependency]:
        """Get the :class:`ModuleDependency` for a module."""
        return self._nodes.get(module_name)

    # ── Transitive queries ──────────────────────────────────────────

    def get_dependents(self, module_name: str, *, max_depth: int = 10) -> Set[str]:
        """Return all modules that transitively depend on *module_name*.

        A depends on B if there is a directed path of imports from
        A to B.  This answers "what would break if I changed B?".

        Args:
            module_name: Module to query.
            max_depth: Maximum traversal depth to prevent cycles.

        Returns:
            Set of module names (excludes *module_name* itself).
        """
        return self._bfs_reverse(module_name, max_depth)

    def get_transitive_imports(self, module_name: str, *, max_depth: int = 10) -> Set[str]:
        """Return all modules transitively imported by *module_name*.

        This answers "what does this module ultimately depend on?".

        Args:
            module_name: Module to query.
            max_depth: Maximum traversal depth.

        Returns:
            Set of module names (excludes *module_name* itself).
        """
        return self._bfs_forward(module_name, max_depth)

    # ── Analysis ────────────────────────────────────────────────────

    def find_cycles(self) -> List[List[str]]:
        """Detect circular dependency chains.

        Uses iterative DFS-based cycle detection.

        Returns:
            List of cycles, each a list of module names forming the
            cycle (first and last element are the same).
        """
        visited: Set[str] = set()
        on_stack: Set[str] = set()
        stack: List[str] = []
        cycles: List[List[str]] = []

        def _dfs(node: str) -> None:
            visited.add(node)
            on_stack.add(node)
            stack.append(node)

            for neighbour in self._edges.get(node, set()):
                if neighbour not in visited:
                    _dfs(neighbour)
                elif neighbour in on_stack:
                    # Found a cycle
                    idx = stack.index(neighbour)
                    cycle = stack[idx:] + [neighbour]
                    cycles.append(cycle)

            stack.pop()
            on_stack.discard(node)

        for node in self._nodes:
            if node not in visited:
                _dfs(node)

        return cycles

    def leaf_modules(self) -> List[str]:
        """Return modules that import nothing from the project."""
        return sorted(m for m in self._nodes if not self._edges.get(m))

    def root_modules(self) -> List[str]:
        """Return modules that are not imported by anything."""
        return sorted(m for m in self._nodes if not self._reverse_edges.get(m))

    def most_imported(self, top_n: int = 10) -> List[Tuple[str, int]]:
        """Return the most-imported modules.

        Args:
            top_n: Number of results.

        Returns:
            List of ``(module_name, importer_count)`` sorted descending.
        """
        counts = [(name, len(self._reverse_edges.get(name, set()))) for name in self._nodes]
        counts.sort(key=lambda x: x[1], reverse=True)
        return counts[:top_n]

    def most_importing(self, top_n: int = 10) -> List[Tuple[str, int]]:
        """Return the modules with the most imports (highest coupling).

        Args:
            top_n: Number of results.

        Returns:
            List of ``(module_name, import_count)`` sorted descending.
        """
        counts = [(name, len(self._edges.get(name, set()))) for name in self._nodes]
        counts.sort(key=lambda x: x[1], reverse=True)
        return counts[:top_n]

    @property
    def stats(self) -> Dict[str, int]:
        """Summary statistics for the graph."""
        edge_count = sum(len(v) for v in self._edges.values())
        return {
            "modules": len(self._nodes),
            "edges": edge_count,
            "cycles": len(self.find_cycles()),
            "leaf_modules": len(self.leaf_modules()),
            "root_modules": len(self.root_modules()),
        }

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, module_name: str) -> bool:
        return module_name in self._nodes

    # ── Private helpers ─────────────────────────────────────────────

    def _bfs_forward(self, start: str, max_depth: int) -> Set[str]:
        """BFS along import edges (who does start depend on?)."""
        visited: Set[str] = set()
        frontier = [start]
        depth = 0
        while frontier and depth < max_depth:
            next_frontier: List[str] = []
            for node in frontier:
                for nb in self._edges.get(node, set()):
                    if nb not in visited and nb != start:
                        visited.add(nb)
                        next_frontier.append(nb)
            frontier = next_frontier
            depth += 1
        return visited

    def _bfs_reverse(self, start: str, max_depth: int) -> Set[str]:
        """BFS along reverse edges (who depends on start?)."""
        visited: Set[str] = set()
        frontier = [start]
        depth = 0
        while frontier and depth < max_depth:
            next_frontier: List[str] = []
            for node in frontier:
                for nb in self._reverse_edges.get(node, set()):
                    if nb not in visited and nb != start:
                        visited.add(nb)
                        next_frontier.append(nb)
            frontier = next_frontier
            depth += 1
        return visited


# =====================================================================
# Builder
# =====================================================================


def _file_path_to_module_name(file_path: str, root: str) -> str:
    """Derive a module name from a file path relative to a root.

    ``src/auth/manager.py`` → ``src.auth.manager``
    """
    try:
        rel = Path(file_path).relative_to(root)
    except ValueError:
        rel = Path(file_path)

    parts = list(rel.with_suffix("").parts)
    # Remove __init__ since the package name is the directory
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]

    return ".".join(parts) if parts else file_path


def _resolve_import(
    import_name: str,
    known_modules: Set[str],
    root_packages: Set[str],
) -> Optional[str]:
    """Try to resolve an import string to a known project module.

    Tries progressively shorter prefixes:
        ``mypackage.auth.login`` → ``mypackage.auth`` → ``mypackage``

    Returns:
        The matching module name, or *None* if external.
    """
    parts = import_name.split(".")
    for i in range(len(parts), 0, -1):
        candidate = ".".join(parts[:i])
        if candidate in known_modules:
            return candidate

    # Check if the top-level package is a known root
    if parts and parts[0] in root_packages:
        # It's an internal import to a module we don't have
        return None

    return None


def build_dependency_graph(
    project: ProjectStructure,
) -> DependencyGraph:
    """Build a :class:`DependencyGraph` from a :class:`ProjectStructure`.

    Uses the ``imports`` list from each :class:`ModuleStructure` to
    resolve internal vs external dependencies.

    Args:
        project: A populated project structure.

    Returns:
        A fully populated :class:`DependencyGraph`.
    """
    graph = DependencyGraph()

    # Phase 1: Register all modules and compute module names
    file_to_module: Dict[str, str] = {}
    for file_path in project.modules:
        module_name = _file_path_to_module_name(file_path, project.root_path)
        file_to_module[file_path] = module_name

    known_modules: Set[str] = set(file_to_module.values())

    # Determine root packages (top-level directories/modules)
    root_packages: Set[str] = set()
    for m in known_modules:
        parts = m.split(".")
        if parts:
            root_packages.add(parts[0])

    # Phase 2: Create nodes
    for file_path, module_name in file_to_module.items():
        dep = ModuleDependency(
            file_path=file_path,
            module_name=module_name,
        )
        graph.add_module(dep)

    # Phase 3: Resolve imports and create edges
    for file_path, mod_struct in project.modules.items():
        importer = file_to_module.get(file_path)
        if not importer:
            continue

        dep = graph.get_dependency(importer)
        if not dep:
            continue

        for imp in mod_struct.imports:
            resolved = _resolve_import(imp, known_modules, root_packages)
            if resolved and resolved != importer:
                graph.add_edge(importer, resolved)
            elif resolved is None:
                # External import
                top_level = imp.split(".")[0]
                dep.external_imports.add(top_level)

    return graph
