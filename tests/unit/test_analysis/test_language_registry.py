# tests/unit/test_analysis/test_language_registry.py
"""
Tests for semantiscan.analysis.language_registry.

Covers:
    - LanguageInfo data model
    - LanguageRegistry registration, queries, and export
    - get_default_registry built-in defaults
    - Edge cases: case insensitivity, unknown extensions, duplicates
"""

import pytest

from semantiscan.analysis.language_registry import (
    LanguageInfo,
    LanguageRegistry,
    get_default_registry,
)

# ─── LanguageInfo ──────────────────────────────────────────────────────


class TestLanguageInfo:
    """Test the LanguageInfo dataclass."""

    def test_basic_construction(self):
        info = LanguageInfo(name="python", extensions=[".py", ".pyw"])
        assert info.name == "python"
        assert info.extensions == [".py", ".pyw"]
        assert info.comment_styles == []
        assert info.tree_sitter_available is False
        assert info.chunk_types == []
        assert info.multiline_comment is None

    def test_full_construction(self):
        info = LanguageInfo(
            name="javascript",
            extensions=[".js"],
            comment_styles=["//"],
            tree_sitter_available=True,
            chunk_types=["function_declaration"],
            multiline_comment=("/*", "*/"),
        )
        assert info.comment_styles == ["//"]
        assert info.tree_sitter_available is True
        assert info.multiline_comment == ("/*", "*/")


# ─── LanguageRegistry ──────────────────────────────────────────────────


class TestLanguageRegistry:
    """Test the LanguageRegistry class."""

    @pytest.fixture
    def registry(self):
        """A registry with a few test entries."""
        reg = LanguageRegistry()
        reg.register(LanguageInfo(name="python", extensions=[".py", ".pyw"]))
        reg.register(LanguageInfo(name="javascript", extensions=[".js", ".jsx"]))
        return reg

    def test_get_language(self, registry):
        assert registry.get_language(".py") == "python"
        assert registry.get_language(".js") == "javascript"

    def test_get_language_case_insensitive(self, registry):
        assert registry.get_language(".PY") == "python"
        assert registry.get_language(".Js") == "javascript"

    def test_get_language_unknown(self, registry):
        assert registry.get_language(".xyz") is None

    def test_get_language_for_path(self, registry):
        assert registry.get_language_for_path("src/auth.py") == "python"
        assert registry.get_language_for_path("/tmp/app.jsx") == "javascript"
        assert registry.get_language_for_path("README.md") is None

    def test_get_info(self, registry):
        info = registry.get_info("python")
        assert info is not None
        assert info.name == "python"
        assert ".py" in info.extensions

    def test_get_info_unknown(self, registry):
        assert registry.get_info("cobol") is None

    def test_supported_extensions(self, registry):
        exts = registry.supported_extensions
        assert ".py" in exts
        assert ".pyw" in exts
        assert ".js" in exts
        assert ".jsx" in exts

    def test_supported_languages(self, registry):
        langs = registry.supported_languages
        assert "python" in langs
        assert "javascript" in langs

    def test_is_supported(self, registry):
        assert registry.is_supported(".py") is True
        assert registry.is_supported(".xyz") is False

    def test_register_overwrites(self, registry):
        """Re-registering a language replaces the old entry."""
        registry.register(LanguageInfo(name="python", extensions=[".py", ".py3"]))
        assert registry.get_language(".py3") == "python"
        # Old .pyw extension is gone because the LanguageInfo was replaced
        # but the extension map still has it from the first registration
        # This is expected: we update the language dict but don't clean
        # up stale extensions. The language mapping for .pyw still points to python.
        info = registry.get_info("python")
        assert info is not None
        assert ".py3" in info.extensions

    def test_register_many(self):
        reg = LanguageRegistry()
        reg.register_many(
            [
                LanguageInfo(name="a", extensions=[".a"]),
                LanguageInfo(name="b", extensions=[".b"]),
            ]
        )
        assert reg.get_language(".a") == "a"
        assert reg.get_language(".b") == "b"

    def test_to_extension_map(self, registry):
        ext_map = registry.to_extension_map()
        assert isinstance(ext_map, dict)
        assert ext_map[".py"] == "python"
        assert ext_map[".js"] == "javascript"

    def test_contains(self, registry):
        assert "python" in registry
        assert "cobol" not in registry

    def test_len(self, registry):
        assert len(registry) == 2

    def test_repr(self, registry):
        r = repr(registry)
        assert "LanguageRegistry" in r
        assert "languages=2" in r

    def test_empty_registry(self):
        reg = LanguageRegistry()
        assert len(reg) == 0
        assert reg.get_language(".py") is None
        assert reg.supported_extensions == set()


# ─── Default registry ──────────────────────────────────────────────────


class TestDefaultRegistry:
    """Test get_default_registry() built-in defaults."""

    @pytest.fixture
    def default_reg(self):
        return get_default_registry()

    def test_python_registered(self, default_reg):
        assert default_reg.get_language(".py") == "python"
        info = default_reg.get_info("python")
        assert info is not None
        assert "#" in info.comment_styles

    def test_javascript_registered(self, default_reg):
        assert default_reg.get_language(".js") == "javascript"

    def test_typescript_registered(self, default_reg):
        assert default_reg.get_language(".ts") == "typescript"
        assert default_reg.get_language(".tsx") == "typescript"

    def test_rust_registered(self, default_reg):
        assert default_reg.get_language(".rs") == "rust"

    def test_go_registered(self, default_reg):
        assert default_reg.get_language(".go") == "go"

    def test_markdown_registered(self, default_reg):
        assert default_reg.get_language(".md") == "markdown"

    def test_toml_registered(self, default_reg):
        assert default_reg.get_language(".toml") == "toml"

    def test_json_registered(self, default_reg):
        assert default_reg.get_language(".json") == "json"

    def test_sql_registered(self, default_reg):
        assert default_reg.get_language(".sql") == "sql"

    def test_many_languages(self, default_reg):
        """At least 15 languages should be registered by default."""
        assert len(default_reg) >= 15

    def test_extension_coverage(self, default_reg):
        """Key extensions should all be mapped."""
        expected = [
            ".py",
            ".js",
            ".ts",
            ".rs",
            ".go",
            ".java",
            ".cpp",
            ".c",
            ".rb",
            ".md",
            ".toml",
            ".yaml",
            ".json",
        ]
        for ext in expected:
            assert default_reg.is_supported(ext), f"{ext} not supported"

    def test_fresh_instance_each_call(self):
        """Each call should return a new registry (no shared state)."""
        r1 = get_default_registry()
        r2 = get_default_registry()
        assert r1 is not r2
