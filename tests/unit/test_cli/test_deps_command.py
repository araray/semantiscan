# tests/unit/test_cli/test_deps_command.py
"""
Tests for the ``deps`` CLI command.

Validates dependency graph analysis via the CLI interface,
using the small_repo fixture as the test corpus.

References:
    - SEMANTISCAN_SPECIFICATION.md §31 (Dependency Graph Analysis)
    - SEMANTISCAN_SPECIFICATION.md §71 (Phase 5 Roadmap)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from semantiscan.cli import cli

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "small_repo"


@pytest.fixture
def runner():
    """Click CliRunner with isolated filesystem access."""
    return CliRunner()


# ── Basic invocation ─────────────────────────────────────────────


class TestDepsBasic:
    """Basic invocation and help."""

    def test_help(self, runner):
        result = runner.invoke(cli, ["deps", "--help"])
        assert result.exit_code == 0
        assert "Analyse import dependencies" in result.output
        assert "--module" in result.output
        assert "--cycles" in result.output
        assert "--impact" in result.output

    def test_nonexistent_path(self, runner):
        result = runner.invoke(cli, ["deps", "/nonexistent/path"])
        assert result.exit_code != 0

    def test_stats_only(self, runner):
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--stats-only"])
        assert result.exit_code == 0
        assert "Dependency Graph Summary" in result.output

    def test_overview(self, runner):
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR)])
        assert result.exit_code == 0
        # Should show graph overview
        assert "Dependency Graph Summary" in result.output


# ── JSON output ──────────────────────────────────────────────────


class TestDepsJSON:
    """JSON output mode tests."""

    def test_stats_json(self, runner):
        result = runner.invoke(cli, ["--json", "deps", str(FIXTURE_DIR), "--stats-only"])
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_start = i
                break
        assert json_start is not None
        data = json.loads("\n".join(lines[json_start:]))
        assert "modules" in data
        assert "edges" in data
        assert "cycles" in data

    def test_overview_json(self, runner):
        result = runner.invoke(cli, ["--json", "deps", str(FIXTURE_DIR)])
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_start = i
                break
        assert json_start is not None
        data = json.loads("\n".join(lines[json_start:]))
        assert "stats" in data
        assert "most_imported" in data
        assert "most_importing" in data
        assert "root_modules" in data
        assert "leaf_modules" in data
        assert "cycles" in data


# ── Cycle detection ──────────────────────────────────────────────


class TestDepsCycles:
    """Cycle detection tests."""

    def test_cycles_clean_project(self, runner):
        """small_repo has no cycles."""
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--cycles"])
        assert result.exit_code == 0
        assert "No circular dependencies" in result.output

    def test_cycles_json(self, runner):
        result = runner.invoke(cli, ["--json", "deps", str(FIXTURE_DIR), "--cycles"])
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_start = i
                break
        assert json_start is not None
        data = json.loads("\n".join(lines[json_start:]))
        assert data["count"] == 0
        assert data["cycles"] == []


# ── Module-specific queries ──────────────────────────────────────


class TestDepsModuleQueries:
    """Module-specific dependency queries."""

    def test_module_not_found(self, runner):
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--module", "nonexistent.module"])
        assert result.exit_code == 0
        assert "not found" in result.output

    def test_imports_query(self, runner):
        # auth module in the fixture
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--imports", "auth"])
        assert result.exit_code == 0
        # auth.py does not import other modules from the project
        # (it's self-contained in the fixture)

    def test_importers_query(self, runner):
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--importers", "database"])
        assert result.exit_code == 0

    def test_impact_query(self, runner):
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--impact", "database"])
        assert result.exit_code == 0

    def test_impact_nonexistent(self, runner):
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--impact", "nonexistent"])
        assert result.exit_code == 0
        assert "not found" in result.output


# ── Options ──────────────────────────────────────────────────────


class TestDepsOptions:
    """Option handling tests."""

    def test_top_n(self, runner):
        result = runner.invoke(cli, ["deps", str(FIXTURE_DIR), "--top-n", "3"])
        assert result.exit_code == 0

    def test_language_filter(self, runner):
        result = runner.invoke(
            cli, ["deps", str(FIXTURE_DIR), "--language", "python", "--stats-only"]
        )
        assert result.exit_code == 0

    def test_quiet(self, runner):
        result = runner.invoke(cli, ["-q", "deps", str(FIXTURE_DIR), "--stats-only"])
        assert result.exit_code == 0
        assert "Analysing" not in result.output


# ── CLI registration ─────────────────────────────────────────────


class TestCLIRegistration:
    """Verify both commands are properly registered."""

    def test_structure_in_help(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert "structure" in result.output

    def test_deps_in_help(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert "deps" in result.output

    def test_all_expected_commands(self, runner):
        result = runner.invoke(cli, ["--help"])
        expected = [
            "ask",
            "query",
            "ingest",
            "index",
            "prompt",
            "config",
            "stats",
            "structure",
            "deps",
            "version",
        ]
        for cmd in expected:
            assert cmd in result.output, f"Command '{cmd}' missing from CLI help"
