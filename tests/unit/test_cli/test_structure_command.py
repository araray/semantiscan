# tests/unit/test_cli/test_structure_command.py
"""
Tests for the ``structure`` CLI command.

Validates code structure analysis via the CLI interface,
using the small_repo fixture as the test corpus.

References:
    - SEMANTISCAN_SPECIFICATION.md §29–30 (Code Structure)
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


class TestStructureBasic:
    """Basic invocation and help."""

    def test_help(self, runner):
        result = runner.invoke(cli, ["structure", "--help"])
        assert result.exit_code == 0
        assert "Analyse code structure" in result.output
        assert "--kind" in result.output
        assert "--search" in result.output

    def test_nonexistent_path(self, runner):
        result = runner.invoke(cli, ["structure", "/nonexistent/path"])
        assert result.exit_code != 0

    def test_stats_only(self, runner):
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR), "--stats-only"])
        assert result.exit_code == 0
        assert "Structure Summary" in result.output

    def test_overview(self, runner):
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR)])
        assert result.exit_code == 0
        # Should show file tree with symbols
        assert "auth.py" in result.output or "auth" in result.output
        assert "database.py" in result.output or "database" in result.output


# ── JSON output ──────────────────────────────────────────────────


class TestStructureJSON:
    """JSON output mode tests."""

    def test_stats_json(self, runner):
        result = runner.invoke(cli, ["--json", "structure", str(FIXTURE_DIR), "--stats-only"])
        assert result.exit_code == 0
        # JSON may be multi-line; find the opening brace
        lines = result.output.strip().split("\n")
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_start = i
                break
        assert json_start is not None, f"No JSON found in output: {result.output!r}"
        data = json.loads("\n".join(lines[json_start:]))
        assert "modules" in data
        assert isinstance(data["modules"], int)
        assert data["modules"] >= 2  # auth.py + database.py at minimum

    def test_overview_json(self, runner):
        result = runner.invoke(cli, ["--json", "structure", str(FIXTURE_DIR)])
        assert result.exit_code == 0
        # Find the JSON part (after any dim status messages)
        lines = result.output.strip().split("\n")
        # Find the opening brace
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_start = i
                break
        assert json_start is not None
        data = json.loads("\n".join(lines[json_start:]))
        assert "root" in data
        assert "stats" in data
        assert "modules" in data

    def test_kind_filter_json(self, runner):
        result = runner.invoke(cli, ["--json", "structure", str(FIXTURE_DIR), "--kind", "class"])
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("["):
                json_start = i
                break
        assert json_start is not None
        data = json.loads("\n".join(lines[json_start:]))
        assert isinstance(data, list)
        assert len(data) >= 2  # AuthManager + DatabaseConnection
        for sym in data:
            assert sym["kind"] == "class"

    def test_search_json(self, runner):
        result = runner.invoke(cli, ["--json", "structure", str(FIXTURE_DIR), "--search", "auth"])
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("["):
                json_start = i
                break
        assert json_start is not None
        data = json.loads("\n".join(lines[json_start:]))
        assert isinstance(data, list)
        assert len(data) >= 1
        assert all("auth" in s["name"].lower() for s in data)


# ── Filtering ────────────────────────────────────────────────────


class TestStructureFiltering:
    """Symbol filtering tests."""

    def test_kind_class(self, runner):
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR), "--kind", "class"])
        assert result.exit_code == 0
        assert "AuthManager" in result.output
        # Rich may truncate long names with "…"; check prefix
        assert "DatabaseConnect" in result.output or "DatabaseConnecti" in result.output

    def test_kind_function(self, runner):
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR), "--kind", "function"])
        assert result.exit_code == 0
        # Rich may truncate long names; check prefix
        assert "authenticate" in result.output

    def test_search_database(self, runner):
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR), "--search", "database"])
        assert result.exit_code == 0
        # Rich may truncate long names; check prefix
        assert "DatabaseConnect" in result.output or "DatabaseConnecti" in result.output

    def test_search_no_match(self, runner):
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR), "--search", "nonexistent_xyz"])
        assert result.exit_code == 0
        assert "No symbols matching" in result.output

    def test_kind_no_match(self, runner):
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR), "--kind", "constant"])
        assert result.exit_code == 0
        assert "No symbols of kind" in result.output


# ── Single file mode ─────────────────────────────────────────────


class TestStructureSingleFile:
    """Single file analysis tests."""

    def test_single_file_auth(self, runner):
        auth_path = str(FIXTURE_DIR / "auth.py")
        result = runner.invoke(cli, ["structure", str(FIXTURE_DIR), "--file", auth_path])
        assert result.exit_code == 0
        assert "auth.py" in result.output
        assert "python" in result.output.lower()

    def test_single_file_json(self, runner):
        auth_path = str(FIXTURE_DIR / "auth.py")
        result = runner.invoke(cli, ["--json", "structure", str(FIXTURE_DIR), "--file", auth_path])
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        json_start = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_start = i
                break
        assert json_start is not None
        data = json.loads("\n".join(lines[json_start:]))
        assert data["language"] == "python"
        assert len(data["symbols"]) >= 3  # authenticate_user, validate_token, AuthManager

    def test_single_file_nonexistent(self, runner):
        result = runner.invoke(
            cli, ["structure", str(FIXTURE_DIR), "--file", "/nonexistent/file.py"]
        )
        assert result.exit_code != 0


# ── Language filter ──────────────────────────────────────────────


class TestStructureLanguageFilter:
    """Language filtering tests."""

    def test_python_filter(self, runner):
        result = runner.invoke(
            cli, ["structure", str(FIXTURE_DIR), "--language", "python", "--stats-only"]
        )
        assert result.exit_code == 0
        # Should only include Python files


# ── Quiet/verbose ────────────────────────────────────────────────


class TestStructureVerbosity:
    """Verbosity option tests."""

    def test_quiet(self, runner):
        result = runner.invoke(cli, ["-q", "structure", str(FIXTURE_DIR), "--stats-only"])
        assert result.exit_code == 0
        # Should not show "Analysing:" message
        assert "Analysing" not in result.output
