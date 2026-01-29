# tests/cli/test_cli.py
"""
Tests for semantiscan CLI.

These tests verify the CLI commands work correctly with mocked backends.
"""

from unittest.mock import MagicMock, Mock, patch

import pytest
from click.testing import CliRunner

# Skip all tests if click/rich not available
pytest.importorskip("click")
pytest.importorskip("rich")

from semantiscan.cli import CLI_AVAILABLE, cli


@pytest.fixture
def runner():
    """Create CLI test runner."""
    return CliRunner()


class TestCLIBasics:
    """Test basic CLI functionality."""

    def test_cli_available(self):
        """Test CLI dependencies are available."""
        assert CLI_AVAILABLE is True

    def test_help(self, runner):
        """Test --help works."""
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "semantiscan" in result.output
        assert "ingest" in result.output
        assert "query" in result.output

    def test_version_command(self, runner):
        """Test version command."""
        result = runner.invoke(cli, ["version"])
        assert result.exit_code == 0
        assert "semantiscan" in result.output


class TestIngestCommand:
    """Test ingest command."""

    def test_ingest_help(self, runner):
        """Test ingest --help."""
        result = runner.invoke(cli, ["ingest", "--help"])
        assert result.exit_code == 0
        assert "PATH" in result.output
        assert "--collection" in result.output
        assert "--dry-run" in result.output

    def test_ingest_dry_run(self, runner, tmp_path):
        """Test ingest --dry-run."""
        # Create a test file
        test_file = tmp_path / "test.py"
        test_file.write_text("def hello(): pass")

        result = runner.invoke(cli, ["ingest", str(tmp_path), "--dry-run"])

        # Should show files without actually indexing
        assert result.exit_code == 0
        assert "Dry run" in result.output or "test.py" in result.output

    def test_ingest_nonexistent_path(self, runner):
        """Test ingest with nonexistent path."""
        result = runner.invoke(cli, ["ingest", "/nonexistent/path"])
        assert result.exit_code != 0


class TestQueryCommand:
    """Test query command."""

    def test_query_help(self, runner):
        """Test query --help."""
        result = runner.invoke(cli, ["query", "--help"])
        assert result.exit_code == 0
        assert "QUESTION" in result.output
        assert "--collection" in result.output
        assert "--top-k" in result.output


class TestIndexCommands:
    """Test index subcommands."""

    def test_index_help(self, runner):
        """Test index --help."""
        result = runner.invoke(cli, ["index", "--help"])
        assert result.exit_code == 0
        assert "status" in result.output
        assert "delete" in result.output
        assert "list" in result.output

    def test_index_status_help(self, runner):
        """Test index status --help."""
        result = runner.invoke(cli, ["index", "status", "--help"])
        assert result.exit_code == 0
        assert "--collection" in result.output

    def test_index_delete_requires_confirmation(self, runner):
        """Test index delete asks for confirmation."""
        result = runner.invoke(cli, ["index", "delete", "test_collection"], input="n\n")
        assert result.exit_code == 0
        assert "Cancelled" in result.output or "Delete" in result.output


class TestConfigCommands:
    """Test config subcommands."""

    def test_config_help(self, runner):
        """Test config --help."""
        result = runner.invoke(cli, ["config", "--help"])
        assert result.exit_code == 0
        assert "show" in result.output
        assert "validate" in result.output

    def test_config_show(self, runner):
        """Test config show."""
        result = runner.invoke(cli, ["config", "show"])
        assert result.exit_code == 0
        # Should show TOML config
        assert "chunking" in result.output or "retrieval" in result.output

    def test_config_show_section(self, runner):
        """Test config show --section."""
        result = runner.invoke(cli, ["config", "show", "--section", "chunking"])
        assert result.exit_code == 0
        assert "chunk" in result.output.lower()

    def test_config_show_invalid_section(self, runner):
        """Test config show with invalid section."""
        result = runner.invoke(cli, ["config", "show", "--section", "nonexistent"])
        assert "Unknown section" in result.output

    def test_config_validate(self, runner):
        """Test config validate."""
        result = runner.invoke(cli, ["config", "validate"])
        assert result.exit_code == 0
        assert "valid" in result.output.lower()

    def test_config_path(self, runner):
        """Test config path."""
        result = runner.invoke(cli, ["config", "path"])
        assert result.exit_code == 0
        assert "search" in result.output.lower() or "semantiscan.toml" in result.output


class TestCLIOptions:
    """Test CLI global options."""

    def test_verbose_flag(self, runner):
        """Test --verbose flag."""
        result = runner.invoke(cli, ["--verbose", "version"])
        assert result.exit_code == 0

    def test_quiet_flag(self, runner):
        """Test --quiet flag."""
        result = runner.invoke(cli, ["--quiet", "version"])
        assert result.exit_code == 0

    def test_config_option(self, runner, tmp_path):
        """Test --config option with valid file."""
        # Create a minimal config file
        config_file = tmp_path / "test_config.toml"
        config_file.write_text("[chunking]\nchunk_size = 1000\n")

        result = runner.invoke(cli, ["--config", str(config_file), "config", "validate"])
        assert result.exit_code == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
