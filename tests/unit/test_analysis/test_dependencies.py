# tests/unit/test_analysis/test_dependencies.py
"""
Tests for semantiscan.analysis.dependencies.

Covers:
    - DependencyGraph construction and queries
    - build_dependency_graph from ProjectStructure
    - Direct and transitive dependency queries
    - Cycle detection
    - Leaf/root module identification
    - Most-imported/most-importing analysis
    - External vs internal import classification
"""

import pytest

from semantiscan.analysis.dependencies import (
    DependencyGraph,
    ModuleDependency,
    build_dependency_graph,
)
from semantiscan.analysis.structure import (
    ModuleStructure,
    ProjectStructure,
    extract_python_imports,
)

# ─── DependencyGraph direct API ────────────────────────────────────────


class TestDependencyGraph:
    @pytest.fixture
    def graph(self):
        """A→B, A→C, B→D, C→D pattern."""
        g = DependencyGraph()
        for name in ("a", "b", "c", "d"):
            g.add_module(ModuleDependency(file_path=f"{name}.py", module_name=name))
        g.add_edge("a", "b")
        g.add_edge("a", "c")
        g.add_edge("b", "d")
        g.add_edge("c", "d")
        return g

    def test_get_imports(self, graph):
        assert graph.get_imports("a") == {"b", "c"}
        assert graph.get_imports("d") == set()

    def test_get_importers(self, graph):
        assert graph.get_importers("d") == {"b", "c"}
        assert graph.get_importers("a") == set()

    def test_get_dependents(self, graph):
        """Transitive reverse: who depends on d?"""
        deps = graph.get_dependents("d")
        assert deps == {"a", "b", "c"}

    def test_get_transitive_imports(self, graph):
        """Transitive forward: what does a depend on?"""
        imports = graph.get_transitive_imports("a")
        assert imports == {"b", "c", "d"}

    def test_leaf_modules(self, graph):
        """d imports nothing."""
        assert graph.leaf_modules() == ["d"]

    def test_root_modules(self, graph):
        """a is imported by nothing."""
        assert graph.root_modules() == ["a"]

    def test_most_imported(self, graph):
        top = graph.most_imported(top_n=2)
        # d is imported by both b and c
        assert top[0][0] == "d"
        assert top[0][1] == 2

    def test_most_importing(self, graph):
        top = graph.most_importing(top_n=2)
        # a imports both b and c
        assert top[0][0] == "a"
        assert top[0][1] == 2

    def test_stats(self, graph):
        s = graph.stats
        assert s["modules"] == 4
        assert s["edges"] == 4
        assert s["leaf_modules"] == 1
        assert s["root_modules"] == 1

    def test_contains(self, graph):
        assert "a" in graph
        assert "z" not in graph

    def test_len(self, graph):
        assert len(graph) == 4

    def test_get_dependency(self, graph):
        dep = graph.get_dependency("a")
        assert dep is not None
        assert dep.module_name == "a"
        assert "b" in dep.imports

    def test_get_dependency_missing(self, graph):
        assert graph.get_dependency("z") is None


class TestCycleDetection:
    def test_no_cycles(self):
        g = DependencyGraph()
        for name in ("a", "b"):
            g.add_module(ModuleDependency(file_path=f"{name}.py", module_name=name))
        g.add_edge("a", "b")
        assert g.find_cycles() == []

    def test_simple_cycle(self):
        g = DependencyGraph()
        for name in ("a", "b"):
            g.add_module(ModuleDependency(file_path=f"{name}.py", module_name=name))
        g.add_edge("a", "b")
        g.add_edge("b", "a")
        cycles = g.find_cycles()
        assert len(cycles) >= 1
        # At least one cycle contains both a and b
        cycle_nodes = set()
        for c in cycles:
            cycle_nodes.update(c)
        assert "a" in cycle_nodes
        assert "b" in cycle_nodes

    def test_three_node_cycle(self):
        g = DependencyGraph()
        for name in ("a", "b", "c"):
            g.add_module(ModuleDependency(file_path=f"{name}.py", module_name=name))
        g.add_edge("a", "b")
        g.add_edge("b", "c")
        g.add_edge("c", "a")
        cycles = g.find_cycles()
        assert len(cycles) >= 1


class TestEmptyGraph:
    def test_empty_graph_queries(self):
        g = DependencyGraph()
        assert g.get_imports("a") == set()
        assert g.get_importers("a") == set()
        assert g.get_dependents("a") == set()
        assert g.leaf_modules() == []
        assert g.root_modules() == []
        assert g.find_cycles() == []
        assert len(g) == 0


# ─── build_dependency_graph ────────────────────────────────────────────


class TestBuildDependencyGraph:
    """Test building a graph from ProjectStructure."""

    @pytest.fixture
    def project(self):
        """
        Project layout:
            mypackage/auth.py     imports: mypackage.database, jwt
            mypackage/database.py imports: mypackage.config
            mypackage/config.py   imports: (nothing internal)
            mypackage/api.py      imports: mypackage.auth, mypackage.database
        """
        proj = ProjectStructure(root_path="/project")

        modules = [
            ModuleStructure(
                file_path="/project/mypackage/auth.py",
                language="python",
                imports=["mypackage.database", "jwt", "hashlib"],
            ),
            ModuleStructure(
                file_path="/project/mypackage/database.py",
                language="python",
                imports=["mypackage.config", "sqlalchemy"],
            ),
            ModuleStructure(
                file_path="/project/mypackage/config.py",
                language="python",
                imports=["os", "pathlib.Path"],
            ),
            ModuleStructure(
                file_path="/project/mypackage/api.py",
                language="python",
                imports=[
                    "mypackage.auth",
                    "mypackage.database",
                    "flask",
                ],
            ),
        ]

        for mod in modules:
            proj.modules[mod.file_path] = mod

        return proj

    def test_graph_has_all_modules(self, project):
        graph = build_dependency_graph(project)
        assert len(graph) == 4

    def test_direct_imports(self, project):
        graph = build_dependency_graph(project)
        auth_imports = graph.get_imports("mypackage.auth")
        assert "mypackage.database" in auth_imports

    def test_reverse_imports(self, project):
        graph = build_dependency_graph(project)
        db_importers = graph.get_importers("mypackage.database")
        assert "mypackage.auth" in db_importers
        assert "mypackage.api" in db_importers

    def test_transitive_dependents(self, project):
        graph = build_dependency_graph(project)
        # What depends on config (transitively)?
        deps = graph.get_dependents("mypackage.config")
        # database → config, auth → database, api → auth/database
        assert "mypackage.database" in deps
        assert "mypackage.auth" in deps
        assert "mypackage.api" in deps

    def test_external_imports(self, project):
        graph = build_dependency_graph(project)
        auth_dep = graph.get_dependency("mypackage.auth")
        assert auth_dep is not None
        assert "jwt" in auth_dep.external_imports
        assert "hashlib" in auth_dep.external_imports

    def test_leaf_and_root(self, project):
        graph = build_dependency_graph(project)
        leaves = graph.leaf_modules()
        roots = graph.root_modules()
        # config imports nothing internal
        assert "mypackage.config" in leaves
        # api is not imported by anything
        assert "mypackage.api" in roots

    def test_empty_project(self):
        proj = ProjectStructure(root_path="/empty")
        graph = build_dependency_graph(proj)
        assert len(graph) == 0


def test_static_python_edges_keep_multiline_import_sites_and_resolve_src_layout():
    files = {
        "src/app/__init__.py": "",
        "src/app/database.py": "def connect(): pass\n",
        "src/app/routing.py": "from . import (\n    database as store,\n)\ndef setup():\n    from app.database import connect\n",
        "src/app/main.py": "import app.routing\n",
        "src/other.py": "",
        "src/app/invalid.py": "from .. import other\n",
    }
    project = ProjectStructure(root_path="/project")
    for name, source in files.items():
        path = f"/project/{name}"
        project.add_module(ModuleStructure(path, "python", import_sites=extract_python_imports(source, file_path=path)))
    graph = build_dependency_graph(project)
    assert graph.resolve_modules("app.database") == {"src.app.database"}
    assert graph.resolve_modules("database", match_basename=True) == {"src.app.database"}
    assert graph.resolve_modules("src/app/database.py") == {"src.app.database"}
    assert graph.get_dependency("src.app.database").file_path == "/project/src/app/database.py"
    assert graph.get_dependents("src.app.database") == {"src.app.routing", "src.app.main"}
    assert graph.get_imports("src.app.invalid") == set()
    sites = graph.get_import_sites("src.app.routing", "src.app.database")
    assert [(site.module, site.member, site.level, site.start_line, site.end_line) for site in sites] == [
        ("", "database", 1, 1, 3), ("app.database", "connect", 0, 5, 5),
    ]


def test_ambiguous_static_targets_keep_separate_nodes_without_guessing():
    files = {
        "pkg/store.py": "",
        "pkg/store/__init__.py": "",
        "src/pkg/store.py": "",
        "use.py": "from pkg import store\n",
        "src/pkg/use.py": "from . import store\n",
    }
    project = ProjectStructure(root_path="/project")
    for name, source in files.items():
        path = f"/project/{name}"
        project.add_module(ModuleStructure(path, "python", import_sites=extract_python_imports(source, file_path=path)))
    graph = build_dependency_graph(project)
    assert graph.resolve_modules("pkg.store") == {"pkg/store.py", "pkg/store/__init__.py", "src.pkg.store"}
    assert graph.resolve_modules("pkg/store.py") == {"pkg/store.py"}
    assert graph.get_imports("use") == set()
    assert graph.get_imports("src.pkg.use") == {"src.pkg.store"}


def test_directory_opened_at_package_root_keeps_relative_imports():
    project = ProjectStructure(root_path="/project/account")
    for name, text in {"__init__.py": "", "store.py": "", "views.py": "from . import store\n"}.items():
        path = f"/project/account/{name}"
        project.add_module(ModuleStructure(path, "python", import_sites=extract_python_imports(text, file_path=path)))
    graph = build_dependency_graph(project)
    assert graph.get_imports("account.views") == {"account.store"}
