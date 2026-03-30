# tests/config/test_phase5_config_migration.py
"""Tests for Phase 5: semantiscan config migration to confy.

Verifies that:
1. DEFAULT_CONFIG is unchanged and importable from the canonical path
2. get_app_defaults() returns independent deep copies
3. get_default_config() returns independent deep copies
4. validate_config() is preserved with identical behavior
5. load_config() emits DeprecationWarning and returns correct config
6. find_config_file() still works for CLI diagnostics
7. config/__init__.py exports the correct public API
8. Removed functions (merge_configs, load_from_toml, load_from_env, expand_path)
   are no longer available
9. CLI context _load_config works with confy and falls back gracefully
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture
def default_config() -> dict[str, Any]:
    """Return a fresh copy of DEFAULT_CONFIG for assertions."""
    from semantiscan.config.loader import DEFAULT_CONFIG

    return deepcopy(DEFAULT_CONFIG)


@pytest.fixture
def config_toml_file(tmp_path: Path) -> Path:
    """Create a minimal semantiscan TOML config file."""
    config_file = tmp_path / "semantiscan.toml"
    config_file.write_text(
        """\
[chunking]
chunk_size = 2000
chunk_overlap = 300

[retrieval]
top_k = 15
""",
        encoding="utf-8",
    )
    return config_file


@pytest.fixture
def pyproject_toml_with_semantiscan(tmp_path: Path) -> Path:
    """Create a pyproject.toml with [tool.semantiscan] section."""
    config_file = tmp_path / "pyproject.toml"
    config_file.write_text(
        """\
[project]
name = "myproject"

[tool.semantiscan]
[tool.semantiscan.chunking]
chunk_size = 3000
""",
        encoding="utf-8",
    )
    return config_file


# ==========================================================================
# Test: DEFAULT_CONFIG preservation
# ==========================================================================


class TestDefaultConfig:
    """Verify DEFAULT_CONFIG is unchanged and importable."""

    def test_import_path_canonical(self):
        """DEFAULT_CONFIG is importable from the canonical path."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        assert isinstance(DEFAULT_CONFIG, dict)

    def test_import_path_via_init(self):
        """DEFAULT_CONFIG is importable via config package __init__."""
        from semantiscan.config import DEFAULT_CONFIG

        assert isinstance(DEFAULT_CONFIG, dict)

    def test_required_sections_present(self, default_config):
        """All expected top-level sections exist."""
        expected_sections = {
            "chunking",
            "retrieval",
            "indexing",
            "git",
            "discovery",
            "embedding",
            "storage",
            "llm",
            "logging",
            "cache",
            "metadata_store",
            "metastore",
            "graph",
            "ingestion",
            "output",
            "memory",
            "mcp",
            "evaluation",
            "observability",
            "enrichment",
            "sota",
            "document",
        }
        assert expected_sections == set(default_config.keys())

    def test_chunking_defaults(self, default_config):
        """Spot-check chunking defaults are unchanged."""
        c = default_config["chunking"]
        assert c["chunk_size"] == 1500
        assert c["chunk_overlap"] == 200
        assert c["min_chunk_size"] == 100
        assert c["max_chunk_size"] == 4000
        assert c["strategy"] == "recursive"

    def test_retrieval_defaults(self, default_config):
        """Spot-check retrieval defaults are unchanged."""
        r = default_config["retrieval"]
        assert r["top_k"] == 10
        assert r["similarity_threshold"] == 0.5
        assert r["hybrid_search"] is False
        assert r["bm25_weight"] == 0.3
        assert r["vector_weight"] == 0.7

    def test_indexing_extensions_unchanged(self, default_config):
        """Supported extensions list is preserved."""
        exts = default_config["indexing"]["supported_extensions"]
        assert ".py" in exts
        assert ".js" in exts
        assert ".md" in exts
        assert len(exts) >= 20  # Sanity check: still has a substantial list


# ==========================================================================
# Test: get_app_defaults()
# ==========================================================================


class TestGetAppDefaults:
    """Verify get_app_defaults returns independent deep copies."""

    def test_returns_dict(self):
        from semantiscan.config.loader import get_app_defaults

        result = get_app_defaults()
        assert isinstance(result, dict)

    def test_deep_copy_independence(self):
        """Mutations to the returned dict do not affect DEFAULT_CONFIG."""
        from semantiscan.config.loader import DEFAULT_CONFIG, get_app_defaults

        result = get_app_defaults()
        result["chunking"]["chunk_size"] = 9999
        assert DEFAULT_CONFIG["chunking"]["chunk_size"] == 1500

    def test_matches_default_config(self):
        from semantiscan.config.loader import DEFAULT_CONFIG, get_app_defaults

        result = get_app_defaults()
        assert result == DEFAULT_CONFIG


# ==========================================================================
# Test: get_default_config()
# ==========================================================================


class TestGetDefaultConfig:
    """Verify get_default_config returns independent deep copies."""

    def test_returns_dict(self):
        from semantiscan.config.loader import get_default_config

        result = get_default_config()
        assert isinstance(result, dict)

    def test_deep_copy_independence(self):
        from semantiscan.config.loader import DEFAULT_CONFIG, get_default_config

        result = get_default_config()
        result["retrieval"]["top_k"] = 999
        assert DEFAULT_CONFIG["retrieval"]["top_k"] == 10


# ==========================================================================
# Test: validate_config() — behavior preserved
# ==========================================================================


class TestValidateConfig:
    """Verify validate_config is preserved with identical behavior."""

    def test_valid_defaults(self, default_config):
        """Default config passes validation with no errors."""
        from semantiscan.config.loader import validate_config

        errors = validate_config(default_config)
        assert errors == []

    def test_chunk_size_below_min(self, default_config):
        """Detects chunk_size < min_chunk_size."""
        from semantiscan.config.loader import validate_config

        default_config["chunking"]["chunk_size"] = 50  # below min_chunk_size=100
        errors = validate_config(default_config)
        assert any("chunk_size" in e and "min_chunk_size" in e for e in errors)

    def test_chunk_overlap_too_large(self, default_config):
        """Detects chunk_overlap >= chunk_size."""
        from semantiscan.config.loader import validate_config

        default_config["chunking"]["chunk_overlap"] = 1500  # equals chunk_size
        errors = validate_config(default_config)
        assert any("chunk_overlap" in e for e in errors)

    def test_invalid_strategy(self, default_config):
        """Detects invalid chunking strategy."""
        from semantiscan.config.loader import validate_config

        default_config["chunking"]["strategy"] = "invalid"
        errors = validate_config(default_config)
        assert any("strategy" in e for e in errors)

    def test_top_k_out_of_range(self, default_config):
        """Detects top_k outside valid range."""
        from semantiscan.config.loader import validate_config

        default_config["retrieval"]["top_k"] = 0
        errors = validate_config(default_config)
        assert any("top_k" in e for e in errors)

    def test_similarity_threshold_out_of_range(self, default_config):
        """Detects similarity_threshold outside 0.0-1.0."""
        from semantiscan.config.loader import validate_config

        default_config["retrieval"]["similarity_threshold"] = 1.5
        errors = validate_config(default_config)
        assert any("similarity_threshold" in e for e in errors)

    def test_temperature_out_of_range(self, default_config):
        """Detects LLM temperature outside 0.0-2.0."""
        from semantiscan.config.loader import validate_config

        default_config["llm"]["temperature"] = 3.0
        errors = validate_config(default_config)
        assert any("temperature" in e for e in errors)

    def test_empty_config_valid(self):
        """An empty config dict has no validation errors."""
        from semantiscan.config.loader import validate_config

        assert validate_config({}) == []

    def test_import_via_init(self, default_config):
        """validate_config is importable via config package __init__."""
        from semantiscan.config import validate_config

        errors = validate_config(default_config)
        assert errors == []


# ==========================================================================
# Test: Removed functions no longer available
# ==========================================================================


class TestRemovedFunctions:
    """Verify old pipeline functions are removed from the module."""

    def test_merge_configs_not_exported(self):
        """merge_configs is not in config __init__ __all__."""
        from semantiscan.config import __all__

        assert "merge_configs" not in __all__

    def test_merge_configs_not_in_loader(self):
        """merge_configs is no longer a public function in loader."""
        from semantiscan.config import loader

        assert not hasattr(loader, "merge_configs")

    def test_load_from_toml_not_in_loader(self):
        """load_from_toml is no longer available."""
        from semantiscan.config import loader

        assert not hasattr(loader, "load_from_toml")

    def test_load_from_env_not_in_loader(self):
        """load_from_env is no longer available."""
        from semantiscan.config import loader

        assert not hasattr(loader, "load_from_env")

    def test_expand_path_not_in_loader(self):
        """expand_path is no longer available as a public function."""
        from semantiscan.config import loader

        assert not hasattr(loader, "expand_path")


# ==========================================================================
# Test: load_config() deprecated shim
# ==========================================================================


class TestLoadConfigShim:
    """Verify the deprecated load_config() shim."""

    def test_emits_deprecation_warning(self):
        """load_config() emits DeprecationWarning."""
        from semantiscan.config.loader import load_config

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            load_config()
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1
            assert "deprecated" in str(deprecation_warnings[0].message).lower()

    def test_returns_dict(self):
        """load_config() returns a config dict regardless of confy availability."""
        from semantiscan.config.loader import load_config

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = load_config()
        assert isinstance(result, dict)
        assert "chunking" in result

    def test_defaults_preserved(self):
        """load_config() with no args returns defaults."""
        from semantiscan.config.loader import DEFAULT_CONFIG, load_config

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = load_config()
        assert result["chunking"]["chunk_size"] == DEFAULT_CONFIG["chunking"]["chunk_size"]

    def test_overrides_applied(self):
        """load_config(overrides=...) merges overrides on top of defaults."""
        from semantiscan.config.loader import load_config

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = load_config(overrides={"chunking": {"chunk_size": 5000}})
        assert result["chunking"]["chunk_size"] == 5000

    def test_llmcore_config_merged(self):
        """load_config(llmcore_config=...) merges llmcore config."""
        from semantiscan.config.loader import load_config

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = load_config(llmcore_config={"retrieval": {"top_k": 42}})
        assert result["retrieval"]["top_k"] == 42

    def test_fallback_without_confy(self):
        """load_config() works even when confy is not importable."""
        from semantiscan.config.loader import load_config

        with (
            mock.patch.dict("sys.modules", {"confy": None, "confy.loader": None}),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore", DeprecationWarning)
            result = load_config(overrides={"chunking": {"chunk_size": 7777}})
        assert result["chunking"]["chunk_size"] == 7777

    def test_import_via_init(self):
        """load_config is importable via config package __init__."""
        from semantiscan.config import load_config

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = load_config()
        assert isinstance(result, dict)


# ==========================================================================
# Test: find_config_file()
# ==========================================================================


class TestFindConfigFile:
    """Verify find_config_file() still works for CLI diagnostics."""

    def test_finds_semantiscan_toml(self, tmp_path):
        """Finds semantiscan.toml in search directory."""
        from semantiscan.config.loader import find_config_file

        (tmp_path / "semantiscan.toml").write_text("[chunking]\n", encoding="utf-8")
        result = find_config_file(start_dir=tmp_path)
        assert result is not None
        assert result.name == "semantiscan.toml"

    def test_finds_dot_semantiscan_toml(self, tmp_path):
        """Finds .semantiscan.toml in search directory."""
        from semantiscan.config.loader import find_config_file

        (tmp_path / ".semantiscan.toml").write_text("[chunking]\n", encoding="utf-8")
        result = find_config_file(start_dir=tmp_path)
        assert result is not None
        assert result.name == ".semantiscan.toml"

    def test_finds_pyproject_with_semantiscan(self, pyproject_toml_with_semantiscan):
        """Finds pyproject.toml with [tool.semantiscan] section."""
        from semantiscan.config.loader import find_config_file

        result = find_config_file(start_dir=pyproject_toml_with_semantiscan.parent)
        assert result is not None
        assert result.name == "pyproject.toml"

    def test_skips_pyproject_without_semantiscan(self, tmp_path):
        """Skips pyproject.toml that lacks [tool.semantiscan]."""
        from semantiscan.config.loader import find_config_file

        (tmp_path / "pyproject.toml").write_text('[project]\nname = "test"\n', encoding="utf-8")
        result = find_config_file(start_dir=tmp_path)
        assert result is None

    def test_returns_none_when_nothing_found(self, tmp_path):
        """Returns None when no config file is found."""
        from semantiscan.config.loader import find_config_file

        result = find_config_file(start_dir=tmp_path)
        assert result is None

    def test_searches_upward(self, tmp_path):
        """Searches upward through directory hierarchy."""
        from semantiscan.config.loader import find_config_file

        (tmp_path / "semantiscan.toml").write_text("[chunking]\n", encoding="utf-8")
        child = tmp_path / "sub" / "dir"
        child.mkdir(parents=True)
        result = find_config_file(start_dir=child)
        assert result is not None
        assert result.name == "semantiscan.toml"


# ==========================================================================
# Test: config/__init__.py exports
# ==========================================================================


class TestInitExports:
    """Verify config package __init__.py exports the correct API."""

    def test_all_exports(self):
        from semantiscan.config import __all__

        expected = {
            "DEFAULT_CONFIG",
            "get_app_defaults",
            "get_default_config",
            "load_config",
            "validate_config",
        }
        assert set(__all__) == expected

    def test_get_app_defaults_exported(self):
        """get_app_defaults is importable from config package."""
        from semantiscan.config import get_app_defaults

        assert callable(get_app_defaults)


# ==========================================================================
# Test: _expand_paths_in_config
# ==========================================================================


class TestExpandPathsInConfig:
    """Test internal path expansion utility."""

    def test_expands_tilde_in_cache_directory(self):
        from semantiscan.config.loader import _expand_paths_in_config

        config = {"cache": {"directory": "~/test/dir"}}
        _expand_paths_in_config(config)
        assert "~" not in config["cache"]["directory"]
        assert config["cache"]["directory"].endswith("test/dir")

    def test_preserves_none_values(self):
        from semantiscan.config.loader import _expand_paths_in_config

        config = {"storage": {"persist_directory": None}}
        _expand_paths_in_config(config)
        assert config["storage"]["persist_directory"] is None

    def test_ignores_missing_sections(self):
        """Doesn't fail when expected sections are absent."""
        from semantiscan.config.loader import _expand_paths_in_config

        config = {"other": {"key": "val"}}
        _expand_paths_in_config(config)  # Should not raise
        assert config == {"other": {"key": "val"}}

    def test_expands_env_vars(self, monkeypatch):
        from semantiscan.config.loader import _expand_paths_in_config

        monkeypatch.setenv("TESTDIR", "/custom/path")
        config = {"cache": {"directory": "$TESTDIR/cache"}}
        _expand_paths_in_config(config)
        assert config["cache"]["directory"] == "/custom/path/cache"


# ==========================================================================
# Test: CLI context _load_config
# ==========================================================================


class TestCLIContextLoadConfig:
    """Test GlobalContext._load_config() with confy and fallback."""

    def test_fallback_without_confy(self):
        """_load_config returns defaults when confy is not importable."""
        from semantiscan.cli.context import GlobalContext

        ctx = GlobalContext()

        # Mock confy import to fail
        with mock.patch.dict("sys.modules", {"confy": None, "confy.loader": None}):
            config = ctx._load_config()

        assert isinstance(config, dict)
        assert "chunking" in config
        assert config["chunking"]["chunk_size"] == 1500

    def test_config_property_lazy(self):
        """config property is populated lazily."""
        from semantiscan.cli.context import GlobalContext

        ctx = GlobalContext()
        assert ctx._config is None
        _ = ctx.config
        assert ctx._config is not None


# ==========================================================================
# Test: _merge_dicts fallback
# ==========================================================================


class TestMergeDictsFallback:
    """Test the internal _merge_dicts fallback for when confy is unavailable."""

    def test_basic_merge(self):
        from semantiscan.config.loader import _merge_dicts

        base = {"a": 1, "b": {"c": 2, "d": 3}}
        override = {"b": {"c": 99}, "e": 5}
        result = _merge_dicts(base, override)
        assert result == {"a": 1, "b": {"c": 99, "d": 3}, "e": 5}

    def test_does_not_mutate_inputs(self):
        from semantiscan.config.loader import _merge_dicts

        base = {"a": {"b": 1}}
        override = {"a": {"c": 2}}
        _merge_dicts(base, override)
        assert base == {"a": {"b": 1}}
        assert override == {"a": {"c": 2}}

    def test_override_replaces_non_dict(self):
        from semantiscan.config.loader import _merge_dicts

        base = {"a": [1, 2, 3]}
        override = {"a": [4, 5]}
        result = _merge_dicts(base, override)
        assert result["a"] == [4, 5]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
