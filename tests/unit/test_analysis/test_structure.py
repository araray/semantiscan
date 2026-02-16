# tests/unit/test_analysis/test_structure.py
"""
Tests for semantiscan.analysis.structure.

Covers:
    - Symbol, ModuleStructure, ProjectStructure data models
    - Python AST-based extraction (functions, classes, methods, nesting)
    - Signature extraction with type annotations
    - Decorator and docstring extraction
    - Import extraction
    - Generic/regex fallback extraction
    - StructureExtractor facade
    - ProjectStructure queries (search, stats, etc.)
"""

import textwrap

import pytest

from semantiscan.analysis.structure import (
    ModuleStructure,
    ProjectStructure,
    StructureExtractor,
    Symbol,
    extract_generic_structure,
    extract_python_structure,
    extract_structure,
)

# ─── Symbol data model ─────────────────────────────────────────────────


class TestSymbol:
    def test_basic_construction(self):
        sym = Symbol(
            name="login",
            qualified_name="auth.login",
            kind="function",
            file_path="auth.py",
            start_line=1,
            end_line=10,
        )
        assert sym.name == "login"
        assert sym.qualified_name == "auth.login"
        assert sym.kind == "function"
        assert sym.parent is None
        assert sym.children == []
        assert sym.decorators == []

    def test_to_dict(self):
        sym = Symbol(
            name="X",
            qualified_name="m.X",
            kind="class",
            file_path="m.py",
            start_line=1,
            end_line=5,
            decorators=["dataclass"],
        )
        d = sym.to_dict()
        assert d["name"] == "X"
        assert d["kind"] == "class"
        assert d["decorators"] == ["dataclass"]


# ─── ModuleStructure ───────────────────────────────────────────────────


class TestModuleStructure:
    def test_empty_module(self):
        mod = ModuleStructure(file_path="empty.py", language="python")
        assert mod.imports == []
        assert mod.symbols == []
        assert mod.module_docstring is None


# ─── ProjectStructure ──────────────────────────────────────────────────


class TestProjectStructure:
    @pytest.fixture
    def project(self):
        proj = ProjectStructure(root_path="/project")
        mod = ModuleStructure(
            file_path="auth.py",
            language="python",
            symbols=[
                Symbol(
                    name="AuthManager",
                    qualified_name="auth.AuthManager",
                    kind="class",
                    file_path="auth.py",
                    start_line=1,
                    end_line=50,
                    children=["auth.AuthManager.login"],
                ),
                Symbol(
                    name="login",
                    qualified_name="auth.AuthManager.login",
                    kind="method",
                    file_path="auth.py",
                    start_line=10,
                    end_line=25,
                    parent="auth.AuthManager",
                ),
                Symbol(
                    name="hash_password",
                    qualified_name="auth.hash_password",
                    kind="function",
                    file_path="auth.py",
                    start_line=55,
                    end_line=60,
                ),
            ],
        )
        proj.add_module(mod)
        return proj

    def test_get_symbol(self, project):
        sym = project.get_symbol("auth.AuthManager")
        assert sym is not None
        assert sym.kind == "class"

    def test_get_symbol_missing(self, project):
        assert project.get_symbol("nonexistent") is None

    def test_get_children(self, project):
        children = project.get_children("auth.AuthManager")
        assert len(children) == 1
        assert children[0].name == "login"

    def test_get_symbols_in_file(self, project):
        syms = project.get_symbols_in_file("auth.py")
        assert len(syms) == 3

    def test_get_symbols_in_file_missing(self, project):
        assert project.get_symbols_in_file("missing.py") == []

    def test_get_symbols_by_kind(self, project):
        classes = project.get_symbols_by_kind("class")
        assert len(classes) == 1
        assert classes[0].name == "AuthManager"

    def test_search_symbols(self, project):
        matches = project.search_symbols("auth")
        names = [s.name for s in matches]
        assert "AuthManager" in names

    def test_search_symbols_case_insensitive(self, project):
        matches = project.search_symbols("LOGIN")
        assert len(matches) == 1
        assert matches[0].name == "login"

    def test_stats(self, project):
        stats = project.stats
        assert stats["class"] == 1
        assert stats["method"] == 1
        assert stats["function"] == 1
        assert stats["modules"] == 1


# ─── Python Extraction ─────────────────────────────────────────────────


class TestPythonExtraction:
    """Test extract_python_structure with various Python constructs."""

    def test_simple_function(self):
        source = textwrap.dedent("""\
            def hello():
                \"\"\"Say hello.\"\"\"
                print("Hello")
        """)
        mod = extract_python_structure(source, "test.py")
        assert len(mod.symbols) == 1
        sym = mod.symbols[0]
        assert sym.name == "hello"
        assert sym.kind == "function"
        assert sym.signature == "()"
        assert sym.docstring == "Say hello."
        assert sym.start_line == 1

    def test_function_with_args(self):
        source = textwrap.dedent("""\
            def add(x: int, y: int = 0) -> int:
                return x + y
        """)
        mod = extract_python_structure(source, "math.py")
        sym = mod.symbols[0]
        assert sym.name == "add"
        assert "x: int" in sym.signature
        assert "y: int = 0" in sym.signature
        assert "-> int" in sym.signature

    def test_class_with_methods(self):
        source = textwrap.dedent("""\
            class MyClass:
                \"\"\"A test class.\"\"\"
                def method_a(self):
                    pass
                def method_b(self, x):
                    pass
        """)
        mod = extract_python_structure(source, "cls.py")
        names = [s.name for s in mod.symbols]
        assert "MyClass" in names
        assert "method_a" in names
        assert "method_b" in names

        cls = [s for s in mod.symbols if s.name == "MyClass"][0]
        assert cls.kind == "class"
        assert cls.docstring == "A test class."
        assert len(cls.children) == 2

        meth = [s for s in mod.symbols if s.name == "method_a"][0]
        assert meth.kind == "method"
        assert meth.parent == "MyClass"

    def test_nested_class(self):
        source = textwrap.dedent("""\
            class Outer:
                class Inner:
                    def inner_method(self):
                        pass
        """)
        mod = extract_python_structure(source, "nested.py")
        names = {s.name: s for s in mod.symbols}
        assert "Outer" in names
        assert "Inner" in names
        assert "inner_method" in names
        assert names["Inner"].parent == "Outer"
        assert names["inner_method"].parent == "Outer.Inner"

    def test_decorators(self):
        source = textwrap.dedent("""\
            @staticmethod
            def static_fn():
                pass

            @property
            def my_prop(self):
                return self._val
        """)
        mod = extract_python_structure(source, "dec.py")
        static_fn = [s for s in mod.symbols if s.name == "static_fn"][0]
        assert "staticmethod" in static_fn.decorators

        prop = [s for s in mod.symbols if s.name == "my_prop"][0]
        assert "property" in prop.decorators

    def test_async_function(self):
        source = textwrap.dedent("""\
            async def fetch_data(url: str) -> dict:
                pass
        """)
        mod = extract_python_structure(source, "async.py")
        sym = mod.symbols[0]
        assert sym.name == "fetch_data"
        assert sym.kind == "function"
        assert "url: str" in sym.signature

    def test_imports(self):
        source = textwrap.dedent("""\
            import os
            import sys
            from pathlib import Path
            from typing import Dict, List
        """)
        mod = extract_python_structure(source, "imports.py")
        assert "os" in mod.imports
        assert "sys" in mod.imports
        assert "pathlib.Path" in mod.imports
        assert "typing.Dict" in mod.imports
        assert "typing.List" in mod.imports

    def test_module_docstring(self):
        source = textwrap.dedent('''\
            """This is a module docstring."""
            def foo():
                pass
        ''')
        mod = extract_python_structure(source, "doc.py")
        assert mod.module_docstring == "This is a module docstring."

    def test_class_with_bases(self):
        source = textwrap.dedent("""\
            class Child(Parent, Mixin):
                pass
        """)
        mod = extract_python_structure(source, "inherit.py")
        cls = mod.symbols[0]
        assert cls.name == "Child"
        assert cls.signature is not None
        assert "Parent" in cls.signature
        assert "Mixin" in cls.signature

    def test_syntax_error_returns_empty(self):
        """Syntax errors should return an empty module, not crash."""
        source = "def broken(:"
        mod = extract_python_structure(source, "bad.py")
        assert mod.language == "python"
        assert mod.symbols == []

    def test_module_prefix(self):
        source = "def foo(): pass"
        mod = extract_python_structure(source, "pkg/mod.py", module_prefix="pkg.mod")
        sym = mod.symbols[0]
        assert sym.qualified_name == "pkg.mod.foo"

    def test_empty_source(self):
        mod = extract_python_structure("", "empty.py")
        assert mod.symbols == []
        assert mod.imports == []

    def test_kwargs_and_varargs(self):
        source = textwrap.dedent("""\
            def flexible(*args, key=None, **kwargs):
                pass
        """)
        mod = extract_python_structure(source, "flex.py")
        sig = mod.symbols[0].signature
        assert "*args" in sig
        assert "**kwargs" in sig
        assert "key" in sig


# ─── Generic / regex extraction ────────────────────────────────────────


class TestGenericExtraction:
    """Test the regex-based fallback extractor."""

    def test_javascript_function(self):
        source = textwrap.dedent("""\
            function handleLogin(username, password) {
                // ...
            }

            async function fetchData(url) {
                // ...
            }
        """)
        mod = extract_generic_structure(source, "app.js", "javascript")
        names = [s.name for s in mod.symbols]
        assert "handleLogin" in names
        assert "fetchData" in names

    def test_javascript_class(self):
        source = textwrap.dedent("""\
            class AuthManager {
                constructor() {}
            }
        """)
        mod = extract_generic_structure(source, "auth.js", "javascript")
        names = [s.name for s in mod.symbols]
        assert "AuthManager" in names

    def test_rust_function(self):
        source = textwrap.dedent("""\
            pub fn validate_token(token: &str) -> Result<Claims, Error> {
                // ...
            }
        """)
        mod = extract_generic_structure(source, "auth.rs", "rust")
        assert len(mod.symbols) >= 1
        assert mod.symbols[0].name == "validate_token"

    def test_unknown_language(self):
        """Unknown languages return empty symbols."""
        mod = extract_generic_structure("some content", "file.xyz", "unknown_lang")
        assert mod.symbols == []
        assert mod.language == "unknown_lang"


# ─── StructureExtractor facade ─────────────────────────────────────────


class TestStructureExtractor:
    """Test the unified StructureExtractor class."""

    def test_extract_source_python(self):
        ext = StructureExtractor()
        source = "def hello(): pass"
        mod = ext.extract_source(source, file_path="test.py", language="python")
        assert len(mod.symbols) == 1
        assert mod.symbols[0].name == "hello"

    def test_extract_source_javascript(self):
        ext = StructureExtractor()
        source = "function greet(name) { return name; }"
        mod = ext.extract_source(source, file_path="test.js", language="javascript")
        assert len(mod.symbols) >= 1

    def test_extract_file(self, tmp_path):
        """Extract structure from an actual file on disk."""
        py_file = tmp_path / "sample.py"
        py_file.write_text(
            textwrap.dedent("""\
            class Greeter:
                def greet(self, name: str) -> str:
                    return f"Hello {name}"
        """)
        )

        ext = StructureExtractor()
        mod = ext.extract_file(py_file)
        names = [s.name for s in mod.symbols]
        assert "Greeter" in names
        assert "greet" in names

    def test_extract_file_nonexistent(self, tmp_path):
        """Non-existent file returns empty module."""
        ext = StructureExtractor()
        mod = ext.extract_file(tmp_path / "nope.py", language="python")
        assert mod.symbols == []

    def test_register_custom_extractor(self):
        """Custom extractors can be registered for any language."""
        ext = StructureExtractor()

        def custom_extractor(source, file_path, module_prefix):
            return ModuleStructure(
                file_path=file_path,
                language="custom",
                symbols=[
                    Symbol(
                        name="custom_sym",
                        qualified_name="custom_sym",
                        kind="function",
                        file_path=file_path,
                        start_line=1,
                        end_line=1,
                    )
                ],
            )

        ext.register_extractor("custom", custom_extractor)
        mod = ext.extract_source("anything", file_path="f.custom", language="custom")
        assert len(mod.symbols) == 1
        assert mod.symbols[0].name == "custom_sym"

    def test_extract_project(self, tmp_path):
        """Extract structure from a project directory."""
        # Create a small Python project
        (tmp_path / "main.py").write_text("def main(): pass\n")
        (tmp_path / "utils.py").write_text(
            textwrap.dedent("""\
            def helper(x):
                return x * 2

            class Config:
                pass
        """)
        )

        ext = StructureExtractor()
        project = ext.extract_project(tmp_path)

        assert len(project.modules) == 2
        all_names = [s.name for s in project.symbol_index.values()]
        assert "main" in all_names
        assert "helper" in all_names
        assert "Config" in all_names

    def test_extract_project_skips_hidden_dirs(self, tmp_path):
        """Hidden directories and __pycache__ are skipped."""
        (tmp_path / "good.py").write_text("def ok(): pass\n")
        cache_dir = tmp_path / "__pycache__"
        cache_dir.mkdir()
        (cache_dir / "cached.py").write_text("def cached(): pass\n")

        ext = StructureExtractor()
        project = ext.extract_project(tmp_path)
        files = list(project.modules.keys())
        assert any("good.py" in f for f in files)
        assert not any("cached.py" in f for f in files)


# ─── Convenience function ──────────────────────────────────────────────


class TestExtractStructureConvenience:
    def test_extract_structure(self):
        mod = extract_structure(
            "def foo(): pass",
            file_path="test.py",
            language="python",
        )
        assert len(mod.symbols) == 1
