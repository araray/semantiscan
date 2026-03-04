# tests/cli/test_config_tree.py
"""
Tests for the ``semantiscan config tree`` CLI command.

Verifies that the full unified configuration tree (llmcore + semantiscan)
is correctly built and displayed in all output modes (TOML, JSON, flat).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from semantiscan.cli.commands.config import _build_full_config, _flatten_dict

# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------


class TestBuildFullConfig:
    """Tests for ``_build_full_config()``."""

    def test_returns_dict_and_sources(self):
        """Should return a (dict, list[str]) tuple."""
        cfg, sources = _build_full_config(None)
        assert isinstance(cfg, dict)
        assert isinstance(sources, list)
        assert len(sources) > 0

    def test_contains_semantiscan_section(self):
        """semantiscan defaults must always be present."""
        cfg, _ = _build_full_config(None)
        assert "semantiscan" in cfg
        # Verify a known default value
        assert cfg["semantiscan"]["chunking"]["chunk_size"] == 1500

    def test_contains_llmcore_section_or_fallback(self):
        """llmcore section should be present (real or fallback)."""
        cfg, sources = _build_full_config(None)
        assert "llmcore" in cfg
        assert "default_provider" in cfg["llmcore"]

    def test_llmcore_defaults_loaded_when_available(self):
        """When llmcore's default_config.toml is reachable, the full tree
        should include sections like 'providers', 'logging', etc."""
        cfg, sources = _build_full_config(None)
        # If llmcore defaults were loaded, we'll have more than just
        # 'llmcore' and 'semantiscan' top-level keys
        source_strs = " ".join(sources)
        if "llmcore package defaults" in source_strs:
            # Full defaults loaded — expect rich structure
            assert "providers" in cfg or "logging" in cfg
        else:
            # Fallback mode — only minimal keys present
            assert "llmcore" in cfg

    def test_custom_config_path_included_in_sources(self, tmp_path):
        """An explicit --config path should appear in the sources list."""
        fake_config = tmp_path / "custom.toml"
        fake_config.write_text("[llmcore]\ndefault_provider = 'openai'\n")
        _, sources = _build_full_config(str(fake_config))
        assert any("--config" in s for s in sources)

    def test_custom_config_overrides_defaults(self, tmp_path):
        """Values from a custom config file should override defaults."""
        fake_config = tmp_path / "custom.toml"
        fake_config.write_text("[llmcore]\ndefault_provider = 'openai'\n")
        cfg, _ = _build_full_config(str(fake_config))
        assert cfg["llmcore"]["default_provider"] == "openai"

    def test_fallback_when_confy_unavailable(self):
        """When confy cannot be imported, should still return merged defaults."""
        with patch.dict("sys.modules", {"confy": None, "confy.loader": None}):
            cfg, sources = _build_full_config(None)
            assert "semantiscan" in cfg
            assert "llmcore" in cfg
            assert any("confy unavailable" in s or "fallback" in s for s in sources)


class TestFlattenDict:
    """Tests for ``_flatten_dict()``."""

    def test_flat_simple(self):
        d = {"a": 1, "b": 2}
        result = _flatten_dict(d)
        assert ("a", 1) in result
        assert ("b", 2) in result

    def test_flat_nested(self):
        d = {"top": {"mid": {"deep": 42}}}
        result = _flatten_dict(d)
        assert ("top.mid.deep", 42) in result

    def test_flat_mixed(self):
        d = {"x": 1, "y": {"z": 2}}
        result = _flatten_dict(d)
        assert ("x", 1) in result
        assert ("y.z", 2) in result

    def test_flat_empty(self):
        assert _flatten_dict({}) == []

    def test_flat_preserves_list_values(self):
        d = {"items": [1, 2, 3]}
        result = _flatten_dict(d)
        assert ("items", [1, 2, 3]) in result


# ---------------------------------------------------------------------------
# CLI integration tests (Click test runner)
# ---------------------------------------------------------------------------

try:
    from click.testing import CliRunner

    from semantiscan.cli import cli

    HAS_CLI = True
except ImportError:
    HAS_CLI = False


@pytest.mark.skipif(not HAS_CLI, reason="CLI dependencies not available")
class TestConfigTreeCLI:
    """Integration tests using Click's test runner."""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_tree_runs_without_error(self, runner):
        """``semantiscan config tree`` should exit 0."""
        result = runner.invoke(cli, ["config", "tree"])
        assert result.exit_code == 0, f"output: {result.output}"

    def test_tree_json_output(self, runner):
        """``--json`` flag should produce valid JSON."""
        result = runner.invoke(cli, ["--json", "config", "tree"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "semantiscan" in data

    def test_tree_section_filter(self, runner):
        """``--section semantiscan`` should only show that section."""
        result = runner.invoke(cli, ["--json", "config", "tree", "--section", "semantiscan"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "semantiscan" in data
        # Should NOT contain other top-level keys
        assert "providers" not in data

    def test_tree_section_invalid(self, runner):
        """Invalid section name should produce an error message."""
        result = runner.invoke(cli, ["config", "tree", "--section", "nonexistent"])
        assert result.exit_code == 0  # Not an abort, just a message
        assert "Unknown section" in result.output

    def test_tree_flat_output(self, runner):
        """``--flat`` should produce dot-notation key=value pairs."""
        result = runner.invoke(cli, ["config", "tree", "--flat"])
        assert result.exit_code == 0
        assert "semantiscan.chunking.chunk_size" in result.output

    def test_tree_sources_flag(self, runner):
        """``--sources`` should show configuration source metadata."""
        result = runner.invoke(cli, ["config", "tree", "--sources"])
        assert result.exit_code == 0
        assert "sources" in result.output.lower() or "defaults" in result.output.lower()

    def test_tree_with_custom_config(self, runner, tmp_path):
        """``--config`` should load and merge the specified file."""
        custom = tmp_path / "test.toml"
        custom.write_text("[llmcore]\ndefault_provider = 'anthropic'\n")
        result = runner.invoke(
            cli, ["--json", "--config", str(custom), "config", "tree", "--section", "llmcore"]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["llmcore"]["default_provider"] == "anthropic"
