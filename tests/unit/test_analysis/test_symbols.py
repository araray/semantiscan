# tests/unit/test_analysis/test_symbols.py
"""
Tests for semantiscan.analysis.symbols.

Covers:
    - SymbolIndex population and queries
    - build_symbol_index from a ProjectStructure
    - Cross-reference resolution
    - find_references, find_definition
    - most_referenced, unreferenced_symbols
    - Import-based cross-referencing
"""

import textwrap

import pytest

from semantiscan.analysis.structure import (
    ModuleStructure,
    ProjectStructure,
    Symbol,
    extract_python_structure,
)
from semantiscan.analysis.symbols import (
    SymbolIndex,
    SymbolReference,
    build_symbol_index,
)

# ─── SymbolIndex direct API ────────────────────────────────────────────


class TestSymbolIndex:
    @pytest.fixture
    def index(self):
        idx = SymbolIndex()
        idx.add_definition(
            Symbol(
                name="AuthManager",
                qualified_name="auth.AuthManager",
                kind="class",
                file_path="auth.py",
                start_line=1,
                end_line=50,
            )
        )
        idx.add_definition(
            Symbol(
                name="login",
                qualified_name="auth.AuthManager.login",
                kind="method",
                file_path="auth.py",
                start_line=10,
                end_line=25,
                parent="auth.AuthManager",
            )
        )
        return idx

    def test_find_definition_by_qualified_name(self, index):
        sym = index.find_definition("auth.AuthManager")
        assert sym is not None
        assert sym.name == "AuthManager"

    def test_find_definition_by_short_name(self, index):
        sym = index.find_definition("AuthManager")
        assert sym is not None
        assert sym.kind == "class"

    def test_find_definition_missing(self, index):
        assert index.find_definition("Nonexistent") is None

    def test_find_references_empty(self, index):
        refs = index.find_references("AuthManager")
        assert refs == []

    def test_add_and_find_references(self, index):
        ref = SymbolReference(
            symbol_name="AuthManager",
            referencing_file="app.py",
            line=42,
            context="mgr = AuthManager()",
        )
        index.add_reference(ref, "auth.AuthManager")

        refs = index.find_references("auth.AuthManager")
        assert len(refs) == 1
        assert refs[0].line == 42

    def test_find_references_by_short_name(self, index):
        ref = SymbolReference(
            symbol_name="AuthManager",
            referencing_file="app.py",
            line=5,
        )
        index.add_reference(ref, "auth.AuthManager")

        refs = index.find_references("AuthManager")
        assert len(refs) == 1

    def test_most_referenced(self, index):
        for i in range(3):
            index.add_reference(
                SymbolReference(
                    symbol_name="AuthManager",
                    referencing_file=f"file{i}.py",
                    line=i + 1,
                ),
                "auth.AuthManager",
            )
        top = index.most_referenced(top_n=5)
        assert top[0].symbol.name == "AuthManager"
        assert top[0].reference_count == 3

    def test_unreferenced_symbols(self, index):
        unrefs = index.unreferenced_symbols()
        # login is a method and AuthManager is a class — both have 0 refs
        names = [s.name for s in unrefs]
        assert "AuthManager" in names
        assert "login" in names

    def test_total_counts(self, index):
        assert index.total_symbols == 2
        assert index.total_references == 0

    def test_contains(self, index):
        assert "auth.AuthManager" in index
        assert "nope" not in index

    def test_get_entry(self, index):
        entry = index.get_entry("auth.AuthManager")
        assert entry is not None
        assert entry.symbol.name == "AuthManager"

    def test_import_references(self, index):
        index.add_import_reference("auth.AuthManager", "app.py")
        entry = index.get_entry("auth.AuthManager")
        assert "app.py" in entry.imported_by


# ─── build_symbol_index ────────────────────────────────────────────────


class TestBuildSymbolIndex:
    """Test the full build_symbol_index pipeline."""

    @pytest.fixture
    def project_with_sources(self, tmp_path):
        """Create a small project with source files on disk."""
        auth_src = textwrap.dedent("""\
            class AuthManager:
                def login(self, username, password):
                    pass
                def logout(self):
                    pass

            def hash_password(password):
                return password
        """)
        app_src = textwrap.dedent("""\
            from auth import AuthManager

            def main():
                mgr = AuthManager()
                mgr.login("user", "pass")
                hashed = hash_password("secret")
        """)

        auth_file = tmp_path / "auth.py"
        app_file = tmp_path / "app.py"
        auth_file.write_text(auth_src)
        app_file.write_text(app_src)

        # Build project structure
        project = ProjectStructure(root_path=str(tmp_path))

        auth_mod = extract_python_structure(auth_src, str(auth_file), module_prefix="auth")
        app_mod = extract_python_structure(app_src, str(app_file), module_prefix="app")

        project.add_module(auth_mod)
        project.add_module(app_mod)

        return project

    def test_builds_index(self, project_with_sources):
        index = build_symbol_index(project_with_sources)
        assert index.total_symbols > 0

    def test_finds_cross_file_references(self, project_with_sources):
        index = build_symbol_index(project_with_sources)
        refs = index.find_references("AuthManager")
        # AuthManager should be referenced in app.py
        ref_files = [r.referencing_file for r in refs]
        assert any("app.py" in f for f in ref_files)

    def test_finds_method_references(self, project_with_sources):
        index = build_symbol_index(project_with_sources)
        refs = index.find_references("login")
        # login should be referenced in app.py
        ref_files = [r.referencing_file for r in refs]
        assert any("app.py" in f for f in ref_files)

    def test_skips_small_names(self, project_with_sources):
        """Names shorter than skip_small_names are not indexed for refs."""
        index = build_symbol_index(project_with_sources, skip_small_names=20)
        # With a very high threshold, no references should be found
        assert index.total_references == 0

    def test_custom_source_reader(self):
        """Test with a custom source reader (no disk I/O)."""
        sources = {
            "a.py": "class Foo:\n    pass\n",
            "b.py": "x = Foo()\n",
        }

        project = ProjectStructure(root_path="/fake")
        for path, src in sources.items():
            mod = extract_python_structure(src, path)
            project.add_module(mod)

        index = build_symbol_index(
            project,
            source_reader=lambda fp: sources.get(fp, ""),
        )
        refs = index.find_references("Foo")
        assert any(r.referencing_file == "b.py" for r in refs)

    def test_empty_project(self):
        """Empty project produces empty index."""
        project = ProjectStructure(root_path="/empty")
        index = build_symbol_index(project)
        assert index.total_symbols == 0
        assert index.total_references == 0
