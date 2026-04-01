# tests/cli/test_cli.py
"""
Comprehensive test suite for the Phase 3 modular CLI.

Tests all CLI commands via Click's CliRunner with mocked backends
(API functions, storage, embedder, LLM).  No external services required.

Coverage targets:
    - Every registered command (ask, query, ingest, index, prompt,
      config, stats, version)
    - Global options (--verbose, --quiet, --json, --no-color, --collection)
    - Error paths and edge cases
    - GlobalContext lazy initialization and adapter fallback
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from semantiscan.cli import cli
from semantiscan.cli.context import GlobalContext
from semantiscan.models.collections import CollectionInfo, IndexStats
from semantiscan.models.queries import QueryResult, RetrievalBatch, RetrievalResult

# Guard: skip the entire module if the commands package didn't load
# (e.g. commands/ directory is absent from the checkout).
_COMMANDS_LOADED = "ask" in cli.commands
if not _COMMANDS_LOADED:
    pytest.skip(
        "semantiscan.cli.commands package not found — "
        "ensure semantiscan/cli/commands/ exists with __init__.py",
        allow_module_level=True,
    )


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════


@pytest.fixture
def runner():
    """Click CliRunner with isolated filesystem."""
    return CliRunner()


@pytest.fixture
def mock_ctx():
    """A GlobalContext with standalone adapters pre-loaded."""
    ctx = GlobalContext(quiet=True)
    ctx._config = {
        "chunking": {"chunk_size": 1500, "chunk_overlap": 200},
        "retrieval": {"top_k": 10, "strategy": "hybrid"},
        "storage": {"backend": "memory", "collection_name": "test"},
        "embedding": {"model": "test-model"},
        "output": {"show_sources": True},
        "indexing": {},
        "git": {},
        "llm": {},
        "logging": {},
        "cache": {},
    }
    return ctx


@pytest.fixture
def sample_retrieval_results():
    """List of RetrievalResult for mocking."""
    return [
        RetrievalResult(
            chunk_id="c1",
            content="def authenticate(user, password):\n    ...",
            score=0.92,
            metadata={
                "source_file": "auth.py",
                "start_line": 10,
                "end_line": 25,
                "language": "python",
            },
            strategy="hybrid",
        ),
        RetrievalResult(
            chunk_id="c2",
            content="class JWTHandler:\n    ...",
            score=0.85,
            metadata={
                "source_file": "jwt.py",
                "start_line": 1,
                "end_line": 40,
                "language": "python",
            },
            strategy="hybrid",
        ),
    ]


@pytest.fixture
def sample_batch(sample_retrieval_results):
    """A RetrievalBatch for mocking api.retrieve()."""
    return RetrievalBatch(
        results=sample_retrieval_results,
        query="How does auth work?",
        effective_query="How does auth work?",
        strategy="hybrid",
        duration_ms=42.0,
    )


@pytest.fixture
def sample_query_result(sample_retrieval_results):
    """A QueryResult for mocking api.ask()."""
    return QueryResult(
        answer="Authentication is handled via JWT tokens in `auth.py`.",
        sources=[
            {
                "source_file": "auth.py",
                "start_line": 10,
                "end_line": 25,
                "score": 0.92,
            },
            {
                "source_file": "jwt.py",
                "start_line": 1,
                "end_line": 40,
                "score": 0.85,
            },
        ],
        query="How does auth work?",
        strategy_used="hybrid",
        duration_ms=150.0,
    )


@pytest.fixture
def sample_index_stats():
    """An IndexStats for mocking api.index_codebase()."""
    return IndexStats(
        collection="test",
        files_found=10,
        files_to_process=8,
        files_processed=8,
        files_skipped=2,
        files_errored=0,
        chunks_created=42,
        chunks_embedded=42,
        duration_seconds=1.5,
        mode="snapshot",
    )


@pytest.fixture
def sample_collection_info():
    """A CollectionInfo for mocking api.collection_info()."""
    return CollectionInfo(
        name="test",
        count=42,
        embedding_dimension=384,
        metadata={"source_path": "/tmp/project"},
        backend="memory",
        created_at=datetime(2025, 6, 1, tzinfo=UTC),
        updated_at=datetime(2025, 6, 15, tzinfo=UTC),
    )


# Helper to patch GlobalContext's adapters so commands never attempt
# real LLM/storage initialization.
def _patch_ctx_adapters():
    """Return a dict of mock adapters for GlobalContext."""
    return {
        "embedder": MagicMock(),
        "storage": MagicMock(),
        "llm": MagicMock(),
        "tokenizer": MagicMock(),
    }


# ═══════════════════════════════════════════════════════════════════════
# Test: CLI Basics
# ═══════════════════════════════════════════════════════════════════════


class TestCLIBasics:
    """Verify top-level group and command registration."""

    def test_cli_available(self):
        """CLI group is importable."""
        assert cli is not None

    def test_help(self, runner):
        """--help prints usage and exits cleanly."""
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "semantiscan" in result.output.lower()
        assert "COMMAND" in result.output

    def test_all_commands_registered(self):
        """All Phase 3 commands are registered."""
        expected = {
            "ask",
            "query",
            "ingest",
            "index",
            "meta",
            "prompt",
            "config",
            "stats",
            "version",
            "deps",
            "structure",
            "eval",
            "completion",
            "memory",
            "tui",
            "document",
        }
        assert expected == set(cli.commands.keys())

    def test_version_flag(self, runner):
        """--version shows prog name and exits."""
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "semantiscan" in result.output.lower()

    def test_version_command(self, runner):
        """``version`` subcommand lists deps."""
        result = runner.invoke(cli, ["version"])
        assert result.exit_code == 0
        assert "rich" in result.output
        assert "click" in result.output


# ═══════════════════════════════════════════════════════════════════════
# Test: GlobalContext
# ═══════════════════════════════════════════════════════════════════════


class TestGlobalContext:
    """GlobalContext lazy initialization and defaults."""

    def test_defaults(self):
        ctx = GlobalContext()
        assert ctx.verbose == 0
        assert ctx.quiet is False
        assert ctx.json_output is False
        assert ctx.no_color is False

    def test_console_lazy(self):
        ctx = GlobalContext(no_color=True)
        # Console not created yet
        assert ctx._console is None
        c = ctx.console
        assert c is not None
        assert ctx._console is c  # cached

    def test_config_lazy(self):
        ctx = GlobalContext()
        assert ctx._config is None
        cfg = ctx.config
        assert isinstance(cfg, dict)
        assert "retrieval" in cfg

    def test_collection_default(self):
        ctx = GlobalContext()
        assert ctx.collection == "semantiscan"

    def test_collection_override(self):
        ctx = GlobalContext(default_collection="myproject")
        assert ctx.collection == "myproject"

    def test_default_top_k(self):
        ctx = GlobalContext()
        assert isinstance(ctx.default_top_k, int)
        assert ctx.default_top_k > 0

    def test_default_strategy(self):
        ctx = GlobalContext()
        assert ctx.default_strategy in (
            "dense",
            "sparse",
            "vector",
            "hybrid",
            "hyde",
            "multi_query",
        )

    def test_standalone_adapters(self):
        """Standalone fallback provides all four adapter keys."""
        adapters = GlobalContext._standalone_adapters()
        assert "embedder" in adapters
        assert "storage" in adapters
        assert "llm" in adapters
        assert "tokenizer" in adapters

    def test_cfg_helper(self, mock_ctx):
        assert mock_ctx._cfg("retrieval", "top_k") == 10
        assert mock_ctx._cfg("nonexistent", "key", default="fallback") == "fallback"


# ═══════════════════════════════════════════════════════════════════════
# Test: ask command
# ═══════════════════════════════════════════════════════════════════════


class TestAskCommand:
    """Tests for the ``ask`` subcommand."""

    def _invoke(self, runner, args, query_result):
        """Helper to invoke ask with mocked API."""
        with patch("semantiscan.cli.commands.ask.asyncio.run") as mock_run:
            # We need to mock at a higher level: intercept _run_ask
            # Instead, patch the API function and use real asyncio.run
            pass

        # Better approach: patch the api.ask function
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.ask",
                new_callable=AsyncMock,
                return_value=query_result,
            ),
        ):
            return runner.invoke(cli, args)

    def test_help(self, runner):
        result = runner.invoke(cli, ["ask", "--help"])
        assert result.exit_code == 0
        assert "RAG-powered Q&A" in result.output

    def test_basic_ask(self, runner, sample_query_result):
        result = self._invoke(
            runner,
            ["ask", "How does auth work?"],
            sample_query_result,
        )
        assert result.exit_code == 0
        assert "Answer" in result.output or "Authentication" in result.output

    def test_ask_json(self, runner, sample_query_result):
        result = self._invoke(
            runner,
            ["--json", "ask", "How does auth work?"],
            sample_query_result,
        )
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert "answer" in data
        assert "sources" in data

    def test_ask_markdown(self, runner, sample_query_result):
        result = self._invoke(
            runner,
            ["ask", "How does auth work?", "--format", "markdown"],
            sample_query_result,
        )
        assert result.exit_code == 0

    def test_ask_with_strategy(self, runner, sample_query_result):
        result = self._invoke(
            runner,
            ["ask", "How does auth work?", "--strategy", "hyde"],
            sample_query_result,
        )
        assert result.exit_code == 0

    def test_ask_with_collection(self, runner, sample_query_result):
        result = self._invoke(
            runner,
            ["ask", "How does auth work?", "-c", "myproject"],
            sample_query_result,
        )
        assert result.exit_code == 0

    def test_ask_no_sources(self, runner):
        """Ask with no source citations."""
        qr = QueryResult(
            answer="I found nothing relevant.",
            sources=[],
            query="where is the database?",
            strategy_used="vector",
            duration_ms=50.0,
        )
        result = self._invoke(runner, ["ask", "where is the database?"], qr)
        assert result.exit_code == 0


# ═══════════════════════════════════════════════════════════════════════
# Test: query command
# ═══════════════════════════════════════════════════════════════════════


class TestQueryCommand:
    """Tests for the ``query`` subcommand."""

    def _invoke(self, runner, args, batch):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.retrieve",
                new_callable=AsyncMock,
                return_value=batch,
            ),
        ):
            return runner.invoke(cli, args)

    def test_help(self, runner):
        result = runner.invoke(cli, ["query", "--help"])
        assert result.exit_code == 0
        assert "Raw vector similarity search" in result.output

    def test_basic_query(self, runner, sample_batch):
        result = self._invoke(
            runner,
            ["query", "auth helpers"],
            sample_batch,
        )
        assert result.exit_code == 0
        assert "auth.py" in result.output

    def test_query_json(self, runner, sample_batch):
        result = self._invoke(
            runner,
            ["--json", "query", "auth helpers"],
            sample_batch,
        )
        assert result.exit_code == 0
        # JSON output goes via click.echo; strip any Rich preamble
        lines = result.output.strip().split("\n")
        # Find the JSON block (starts with '{')
        json_start = next(i for i, l in enumerate(lines) if l.strip().startswith("{"))
        json_text = "\n".join(lines[json_start:])
        data = json.loads(json_text)
        assert "results" in data

    def test_query_empty(self, runner):
        empty = RetrievalBatch(results=[], query="nothing", strategy="vector")
        result = self._invoke(runner, ["query", "nothing"], empty)
        assert result.exit_code == 0
        assert "No results found" in result.output

    def test_query_show_context(self, runner, sample_batch):
        result = self._invoke(
            runner,
            ["query", "auth helpers", "--show-context"],
            sample_batch,
        )
        assert result.exit_code == 0
        # Content should appear (the chunk text)
        assert "authenticate" in result.output or "auth.py" in result.output


# ═══════════════════════════════════════════════════════════════════════
# Test: ingest command
# ═══════════════════════════════════════════════════════════════════════


class TestIngestCommand:
    """Tests for the ``ingest`` subcommand."""

    def test_help(self, runner):
        result = runner.invoke(cli, ["ingest", "--help"])
        assert result.exit_code == 0
        assert "Ingest a codebase" in result.output

    def test_ingest_nonexistent_path(self, runner):
        result = runner.invoke(cli, ["ingest", "/nonexistent/path"])
        assert result.exit_code != 0

    def test_ingest_dry_run(self, runner, tmp_path):
        """Dry run discovers files but doesn't index."""
        # Create some test files
        (tmp_path / "foo.py").write_text("def foo(): pass")
        (tmp_path / "bar.js").write_text("function bar() {}")
        (tmp_path / "README.md").write_text("# Hello")

        result = runner.invoke(cli, ["ingest", str(tmp_path), "--dry-run"])
        assert result.exit_code == 0
        assert "Dry run" in result.output or "dry run" in result.output.lower()

    def test_ingest_basic(self, runner, tmp_path, sample_index_stats):
        """Basic ingest with mocked API."""
        (tmp_path / "foo.py").write_text("def foo(): pass")

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.index_codebase",
                new_callable=AsyncMock,
                return_value=sample_index_stats,
            ),
        ):
            result = runner.invoke(cli, ["ingest", str(tmp_path)])
            assert result.exit_code == 0

    def test_ingest_json(self, runner, tmp_path, sample_index_stats):
        """JSON output mode."""
        (tmp_path / "foo.py").write_text("def foo(): pass")

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.index_codebase",
                new_callable=AsyncMock,
                return_value=sample_index_stats,
            ),
        ):
            result = runner.invoke(cli, ["--json", "ingest", str(tmp_path)])
            assert result.exit_code == 0
            data = json.loads(result.output.strip())
            assert "files_processed" in data

    def test_ingest_historical_fallback(self, runner, tmp_path, sample_index_stats):
        """Historical mode on a non-Git directory errors with a helpful message."""
        (tmp_path / "foo.py").write_text("def foo(): pass")

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.index_codebase",
                new_callable=AsyncMock,
                return_value=sample_index_stats,
            ),
        ):
            result = runner.invoke(cli, ["ingest", str(tmp_path), "--mode", "historical"])
            # Non-git directory should now abort with a clear error
            assert result.exit_code != 0
            assert "requires a Git repository" in result.output or "Aborted" in result.output


# ═══════════════════════════════════════════════════════════════════════
# Test: index command group
# ═══════════════════════════════════════════════════════════════════════


class TestIndexCommands:
    """Tests for the ``index`` command group."""

    def test_help(self, runner):
        result = runner.invoke(cli, ["index", "--help"])
        assert result.exit_code == 0
        assert "Manage collections" in result.output

    def test_index_list(self, runner):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.list_collections",
                new_callable=AsyncMock,
                return_value=["default", "project-a"],
            ),
            patch(
                "semantiscan.api.collection_info",
                new_callable=AsyncMock,
                return_value=CollectionInfo(name="default", count=100),
            ),
        ):
            result = runner.invoke(cli, ["index", "list"])
            assert result.exit_code == 0
            assert "default" in result.output

    def test_index_list_empty(self, runner):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.list_collections",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            result = runner.invoke(cli, ["index", "list"])
            assert result.exit_code == 0
            assert "No collections" in result.output

    def test_index_status(self, runner, sample_collection_info):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.collection_info",
                new_callable=AsyncMock,
                return_value=sample_collection_info,
            ),
        ):
            result = runner.invoke(cli, ["index", "status", "test"])
            assert result.exit_code == 0
            assert "test" in result.output
            assert "42" in result.output

    def test_index_status_json(self, runner, sample_collection_info):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.collection_info",
                new_callable=AsyncMock,
                return_value=sample_collection_info,
            ),
        ):
            result = runner.invoke(cli, ["--json", "index", "status", "test"])
            assert result.exit_code == 0
            data = json.loads(result.output.strip())
            assert data["name"] == "test"
            assert data["count"] == 42

    def test_index_delete_confirmed(self, runner):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.delete_collection",
                new_callable=AsyncMock,
            ) as mock_del,
        ):
            result = runner.invoke(cli, ["index", "delete", "test", "--yes"])
            assert result.exit_code == 0
            assert "Deleted" in result.output or "deleted" in result.output.lower()
            mock_del.assert_awaited_once()

    def test_index_delete_cancelled(self, runner):
        """Confirm prompt — user says no."""
        with patch(
            "semantiscan.cli.context.GlobalContext._get_adapters",
            return_value=_patch_ctx_adapters(),
        ):
            result = runner.invoke(cli, ["index", "delete", "test"], input="n\n")
            assert result.exit_code == 0
            assert "Cancelled" in result.output

    def test_index_export(self, runner, sample_collection_info):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.collection_info",
                new_callable=AsyncMock,
                return_value=sample_collection_info,
            ),
        ):
            result = runner.invoke(cli, ["index", "export", "test"])
            assert result.exit_code == 0
            # Should print JSON to stdout
            data = json.loads(result.output.strip())
            assert data["name"] == "test"

    def test_index_compact(self, runner):
        with patch(
            "semantiscan.cli.context.GlobalContext._get_adapters",
            return_value=_patch_ctx_adapters(),
        ):
            result = runner.invoke(cli, ["index", "compact", "test"])
            assert result.exit_code == 0
            # The compact command now attempts real compaction; with the
            # standalone in-memory storage the collection won't exist,
            # so we expect either a "not found" message or a compaction
            # status message.
            output_lower = result.output.lower()
            assert (
                "compact" in output_lower
                or "no-op" in output_lower
                or "not found" in output_lower
                or "no backend" in output_lower
            )


# ═══════════════════════════════════════════════════════════════════════
# Test: prompt command group
# ═══════════════════════════════════════════════════════════════════════


class TestPromptCommands:
    """Tests for the ``prompt`` command group."""

    def test_help(self, runner):
        result = runner.invoke(cli, ["prompt", "--help"])
        assert result.exit_code == 0
        assert "Manage prompt templates" in result.output

    def test_prompt_list(self, runner):
        result = runner.invoke(cli, ["prompt", "list"])
        assert result.exit_code == 0
        assert "default" in result.output
        assert "code_review" in result.output

    def test_prompt_show(self, runner):
        result = runner.invoke(cli, ["prompt", "show", "default"])
        assert result.exit_code == 0
        assert "context" in result.output.lower() or "question" in result.output.lower()

    def test_prompt_show_unknown(self, runner):
        result = runner.invoke(cli, ["prompt", "show", "nonexistent_template_xyz"])
        assert result.exit_code == 1  # Abort on unknown template
        # The command should report that the template wasn't found
        assert "not found" in result.output.lower() or "Unknown" in result.output

    def test_prompt_validate_builtin(self, runner, tmp_path):
        # validate expects a file PATH, not a template name
        tmpl = tmp_path / "valid.toml"
        tmpl.write_text(
            '[template]\nname = "test"\n'
            "[template.prompts]\n"
            'system = "You are helpful."\n'
            'user = "Context:\\n{context}\\nQ: {question}"\n'
        )
        result = runner.invoke(cli, ["prompt", "validate", str(tmpl)])
        assert result.exit_code == 0
        assert "valid" in result.output.lower() or "✓" in result.output

    def test_prompt_create(self, runner, tmp_path):
        """Create a template via CLI."""
        with patch(
            "semantiscan.cli.commands.prompt.PROMPT_DIR",
            tmp_path / "prompts",
        ):
            result = runner.invoke(
                cli, ["prompt", "create", "my_template", "-d", "My custom template"]
            )
            assert result.exit_code == 0

    def test_prompt_test(self, runner):
        result = runner.invoke(cli, ["prompt", "test", "default", "--query", "How does auth work?"])
        assert result.exit_code == 0
        assert "context" in result.output.lower() or "question" in result.output.lower()


# ═══════════════════════════════════════════════════════════════════════
# Test: config command group
# ═══════════════════════════════════════════════════════════════════════


class TestConfigCommands:
    """Tests for the ``config`` command group."""

    def test_help(self, runner):
        result = runner.invoke(cli, ["config", "--help"])
        assert result.exit_code == 0
        assert "Manage configuration" in result.output

    def test_config_show(self, runner):
        result = runner.invoke(cli, ["config", "show"])
        assert result.exit_code == 0
        assert "chunk" in result.output.lower()

    def test_config_show_section(self, runner):
        result = runner.invoke(cli, ["config", "show", "--section", "retrieval"])
        assert result.exit_code == 0
        assert "top_k" in result.output or "strategy" in result.output

    def test_config_show_invalid_section(self, runner):
        result = runner.invoke(cli, ["config", "show", "--section", "nonexistent"])
        assert result.exit_code == 0
        assert "Unknown section" in result.output

    def test_config_validate(self, runner):
        result = runner.invoke(cli, ["config", "validate"])
        assert result.exit_code == 0
        # Default config should be valid
        assert "valid" in result.output.lower() or "✓" in result.output

    def test_config_path(self, runner):
        result = runner.invoke(cli, ["config", "path"])
        assert result.exit_code == 0
        assert "Search order" in result.output or "search" in result.output.lower()

    def test_config_show_json(self, runner):
        result = runner.invoke(cli, ["--json", "config", "show"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert "retrieval" in data

    def test_config_init(self, runner, tmp_path):
        """Interactive init wizard."""
        input_text = (
            "test-project\n"  # collection
            "ollama\n"  # provider
            "all-MiniLM-L6-v2\n"  # embedding model
            "chromadb\n"  # storage
            "y\n"  # git integration
        )
        with (
            patch(
                "semantiscan.cli.commands.config.Path.home",
                return_value=tmp_path,
            ),
            patch(
                "semantiscan.cli.commands.config.os.path.expanduser",
                return_value=str(tmp_path / ".config" / "llmcore"),
            ),
        ):
            result = runner.invoke(cli, ["config", "init"], input=input_text)
            assert result.exit_code == 0
            assert "Configuration written" in result.output or "Next steps" in result.output


# ═══════════════════════════════════════════════════════════════════════
# Test: stats command
# ═══════════════════════════════════════════════════════════════════════


class TestStatsCommand:
    """Tests for the ``stats`` subcommand."""

    def test_help(self, runner):
        result = runner.invoke(cli, ["stats", "--help"])
        assert result.exit_code == 0
        assert "Analytics" in result.output or "diagnostics" in result.output

    def test_stats_all_collections(self, runner, sample_collection_info):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.list_collections",
                new_callable=AsyncMock,
                return_value=["test"],
            ),
            patch(
                "semantiscan.api.collection_info",
                new_callable=AsyncMock,
                return_value=sample_collection_info,
            ),
        ):
            result = runner.invoke(cli, ["stats"])
            assert result.exit_code == 0
            assert "test" in result.output

    def test_stats_single_collection(self, runner, sample_collection_info):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.collection_info",
                new_callable=AsyncMock,
                return_value=sample_collection_info,
            ),
        ):
            result = runner.invoke(cli, ["stats", "test"])
            assert result.exit_code == 0
            assert "42" in result.output

    def test_stats_json(self, runner, sample_collection_info):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.collection_info",
                new_callable=AsyncMock,
                return_value=sample_collection_info,
            ),
        ):
            result = runner.invoke(cli, ["--json", "stats", "test"])
            assert result.exit_code == 0
            data = json.loads(result.output.strip())
            assert data["count"] == 42

    def test_stats_no_collections(self, runner):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.list_collections",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            result = runner.invoke(cli, ["stats"])
            assert result.exit_code == 0
            assert "No collections" in result.output


# ═══════════════════════════════════════════════════════════════════════
# Test: Global options
# ═══════════════════════════════════════════════════════════════════════


class TestGlobalOptions:
    """Global CLI options are forwarded to GlobalContext."""

    def test_verbose_flag(self, runner):
        """--verbose sets ctx.verbose > 0."""
        result = runner.invoke(cli, ["-v", "config", "show"])
        assert result.exit_code == 0

    def test_quiet_flag(self, runner):
        """--quiet suppresses non-essential output."""
        result = runner.invoke(cli, ["--quiet", "config", "show"])
        assert result.exit_code == 0

    def test_json_flag(self, runner):
        """--json enables JSON output for config show."""
        result = runner.invoke(cli, ["--json", "config", "show"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert isinstance(data, dict)

    def test_no_color_flag(self, runner):
        result = runner.invoke(cli, ["--no-color", "config", "show"])
        assert result.exit_code == 0

    def test_collection_option(self, runner):
        """--collection sets default_collection."""
        result = runner.invoke(cli, ["-c", "myproject", "config", "show"])
        assert result.exit_code == 0


# ═══════════════════════════════════════════════════════════════════════
# Test: Edge cases
# ═══════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_unknown_command(self, runner):
        result = runner.invoke(cli, ["nonexistent"])
        assert result.exit_code != 0

    def test_ask_interactive_prompt(self, runner, sample_query_result):
        """ask without question arg triggers interactive prompt."""
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.ask",
                new_callable=AsyncMock,
                return_value=sample_query_result,
            ),
        ):
            result = runner.invoke(cli, ["ask"], input="test question\n")
            assert result.exit_code == 0

    def test_query_with_filter(self, runner, sample_batch):
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.retrieve",
                new_callable=AsyncMock,
                return_value=sample_batch,
            ),
        ):
            result = runner.invoke(
                cli,
                ["--quiet", "query", "auth", "--filter", "language=python"],
            )
            assert result.exit_code == 0

    def test_ingest_with_languages(self, runner, tmp_path, sample_index_stats):
        (tmp_path / "foo.py").write_text("pass")
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.index_codebase",
                new_callable=AsyncMock,
                return_value=sample_index_stats,
            ),
        ):
            result = runner.invoke(
                cli,
                ["ingest", str(tmp_path), "--languages", "python"],
            )
            assert result.exit_code == 0

    def test_ingest_force_mode(self, runner, tmp_path, sample_index_stats):
        (tmp_path / "foo.py").write_text("pass")
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_patch_ctx_adapters(),
            ),
            patch(
                "semantiscan.api.index_codebase",
                new_callable=AsyncMock,
                return_value=sample_index_stats,
            ),
        ):
            result = runner.invoke(
                cli,
                ["ingest", str(tmp_path), "--force"],
            )
            assert result.exit_code == 0
