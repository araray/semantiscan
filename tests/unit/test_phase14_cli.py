# tests/unit/test_phase14_cli.py
"""
Phase 14 — CLI Integration Tests.

Tests for:
  1. SOTA CLI integration: ``--as-of``, ``--actor-id``, ``--workspace``
     options on ``query`` and ``ask`` commands; ``strategy="sota"`` choice.
  2. Enrichment CLI smoke tests: ``meta enrichment status``, ``replay``,
     ``dead-letters``, ``run-once`` via Click's ``CliRunner``.
  3. Watch command: ``meta enrichment watch`` wrapping
     ``background_enrichment_loop()``.

References:
    - Spec §40.3: SOTA Pipeline Orchestrator
    - Spec §72.3: Background Enrichment (Polling Loop)
    - Spec §75.1: Enrichment CLI
    - Spec §140.2: ask command
    - Spec §140.3: query command
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════


def _mock_adapters() -> dict[str, Any]:
    """Return a dict of mock adapters for GlobalContext._get_adapters."""
    return {
        "embedder": MagicMock(),
        "storage": MagicMock(),
        "llm": MagicMock(),
        "tokenizer": MagicMock(),
    }


def _sample_query_result():
    """Create a minimal QueryResult for ask tests."""
    from semantiscan.models.queries import QueryResult

    return QueryResult(
        answer="Answer from SOTA.",
        sources=[{"source_file": "auth.py", "start_line": 1, "score": 0.9}],
        query="test?",
        strategy_used="sota",
        duration_ms=42.0,
    )


def _sample_batch():
    """Create a minimal RetrievalBatch for query tests."""
    from semantiscan.models.queries import RetrievalBatch

    return RetrievalBatch(results=[], strategy="sota", duration_ms=10.0)


@dataclass
class _FakeRunStats:
    """Minimal stand-in for EnrichmentRunStats."""

    total_processed: int = 0
    total_skipped: int = 0
    total_errors: int = 0
    dead_lettered: int = 0
    enricher_stats: dict[str, dict[str, int]] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════
# 1. SOTA CLI Integration — query command
# ═══════════════════════════════════════════════════════════════════════


class TestQuerySOTACLI:
    """Verify ``query`` command accepts and propagates SOTA parameters."""

    @pytest.mark.asyncio
    async def test_sota_strategy_accepted(self):
        """strategy='sota' wires graph_store and meta_store via retrieve()."""
        from semantiscan.cli.commands.query import _run_query

        mock_graph = MagicMock()
        mock_meta = MagicMock()
        ctx = MagicMock()
        ctx.console = MagicMock()
        ctx.collection = "default"
        ctx.default_top_k = 5
        ctx.quiet = True
        ctx.json_output = False
        ctx.storage = MagicMock()
        ctx.embedder = MagicMock()
        ctx.llm = MagicMock()
        ctx.retrieval_config = {}
        ctx._cfg = MagicMock(return_value=False)
        ctx.get_graph_store = AsyncMock(return_value=mock_graph)
        ctx.get_meta_store_v2 = AsyncMock(return_value=mock_meta)

        mock_batch = MagicMock()
        mock_batch.results = []

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_retrieve:
            mock_retrieve.return_value = mock_batch

            await _run_query(
                ctx,
                question="test query",
                collection=None,
                top_k=None,
                strategy="sota",
                show_context=False,
                filter_str=None,
                collections=None,
                rerank=False,
                rerank_model=None,
            )

            kw = mock_retrieve.call_args.kwargs
            assert kw["graph_store"] is mock_graph
            assert kw["metadata_store"] is mock_meta
            assert kw["strategy"] == "sota"

    @pytest.mark.asyncio
    async def test_as_of_passed_to_retrieve(self):
        """--as-of value propagates to retrieve()."""
        from semantiscan.cli.commands.query import _run_query

        ctx = MagicMock()
        ctx.console = MagicMock()
        ctx.collection = "default"
        ctx.default_top_k = 5
        ctx.quiet = True
        ctx.json_output = False
        ctx.storage = MagicMock()
        ctx.embedder = MagicMock()
        ctx.llm = MagicMock()
        ctx.retrieval_config = {}
        ctx._cfg = MagicMock(return_value=False)

        mock_batch = MagicMock()
        mock_batch.results = []

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_retrieve:
            mock_retrieve.return_value = mock_batch

            await _run_query(
                ctx,
                question="q",
                collection=None,
                top_k=None,
                strategy="vector",
                show_context=False,
                filter_str=None,
                collections=None,
                rerank=False,
                rerank_model=None,
                as_of="2025-01-01T00:00:00Z",
                actor_id="user-42",
                workspace="acme",
            )

            kw = mock_retrieve.call_args.kwargs
            assert kw["as_of"] == "2025-01-01T00:00:00Z"
            assert kw["actor_id"] == "user-42"
            assert kw["workspace"] == "acme"

    @pytest.mark.asyncio
    async def test_defaults_none_when_not_passed(self):
        """SOTA params default to None when omitted."""
        from semantiscan.cli.commands.query import _run_query

        ctx = MagicMock()
        ctx.console = MagicMock()
        ctx.collection = "default"
        ctx.default_top_k = 5
        ctx.quiet = True
        ctx.json_output = False
        ctx.storage = MagicMock()
        ctx.embedder = MagicMock()
        ctx.llm = MagicMock()
        ctx.retrieval_config = {}
        ctx._cfg = MagicMock(return_value=False)

        mock_batch = MagicMock()
        mock_batch.results = []

        with patch("semantiscan.api.retrieve", new_callable=AsyncMock) as mock_retrieve:
            mock_retrieve.return_value = mock_batch

            await _run_query(
                ctx,
                question="q",
                collection=None,
                top_k=None,
                strategy="vector",
                show_context=False,
                filter_str=None,
                collections=None,
                rerank=False,
                rerank_model=None,
            )

            kw = mock_retrieve.call_args.kwargs
            assert kw["as_of"] is None
            assert kw["actor_id"] is None
            assert kw["workspace"] is None

    def test_query_cli_sota_strategy_choice(self):
        """Click accepts strategy='sota' on the query command."""
        from semantiscan.cli import cli

        runner = CliRunner()
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.api.retrieve",
                new_callable=AsyncMock,
                return_value=_sample_batch(),
            ) as mock_ret,
        ):
            result = runner.invoke(cli, ["--json", "query", "test", "--strategy", "sota"])
            # Exit 0 — strategy accepted
            assert result.exit_code == 0, result.output

    def test_query_cli_as_of_option(self):
        """--as-of is accepted and propagated via CliRunner."""
        from semantiscan.cli import cli

        runner = CliRunner()
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.api.retrieve",
                new_callable=AsyncMock,
                return_value=_sample_batch(),
            ) as mock_ret,
        ):
            result = runner.invoke(
                cli,
                [
                    "--json",
                    "query",
                    "test",
                    "--as-of",
                    "abc123",
                    "--actor-id",
                    "agent-1",
                    "--workspace",
                    "ws-prod",
                ],
            )
            assert result.exit_code == 0, result.output
            kw = mock_ret.call_args.kwargs
            assert kw["as_of"] == "abc123"
            assert kw["actor_id"] == "agent-1"
            assert kw["workspace"] == "ws-prod"


# ═══════════════════════════════════════════════════════════════════════
# 1b. SOTA CLI Integration — ask command
# ═══════════════════════════════════════════════════════════════════════


class TestAskSOTACLI:
    """Verify ``ask`` command accepts and propagates SOTA parameters."""

    @pytest.mark.asyncio
    async def test_sota_strategy_wires_graph_and_meta(self):
        """strategy='sota' wires graph_store and meta_store via ask()."""
        from semantiscan.cli.commands.ask import _run_ask

        mock_graph = MagicMock()
        mock_meta = MagicMock()
        ctx = MagicMock()
        ctx.console = MagicMock()
        ctx.collection = "default"
        ctx.default_top_k = 5
        ctx.default_strategy = "sota"
        ctx.show_sources = False
        ctx.quiet = True
        ctx.json_output = True
        ctx.storage = MagicMock()
        ctx.embedder = MagicMock()
        ctx.llm = MagicMock()
        ctx.retrieval_config = {}
        ctx.config = {}
        ctx._cfg = MagicMock(return_value=False)
        ctx.get_graph_store = AsyncMock(return_value=mock_graph)
        ctx.get_meta_store_v2 = AsyncMock(return_value=mock_meta)

        with patch("semantiscan.api.ask", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = _sample_query_result()

            await _run_ask(
                ctx,
                question="test?",
                collection=None,
                top_k=None,
                strategy="sota",
                filter_str=None,
                show_sources=None,
                session=None,
                output_format="json",
                collections=None,
                rerank=False,
                rerank_model=None,
                set_values=(),
                values_file=None,
                rewrite_query=None,
                as_of="commit-sha",
                actor_id="agent-x",
                workspace="ws-1",
            )

            kw = mock_ask.call_args.kwargs
            assert kw["graph_store"] is mock_graph
            assert kw["metadata_store"] is mock_meta
            assert kw["as_of"] == "commit-sha"
            assert kw["actor_id"] == "agent-x"
            assert kw["workspace"] == "ws-1"

    @pytest.mark.asyncio
    async def test_as_of_defaults_none(self):
        """SOTA params default to None on _run_ask when omitted."""
        from semantiscan.cli.commands.ask import _run_ask

        ctx = MagicMock()
        ctx.console = MagicMock()
        ctx.collection = "default"
        ctx.default_top_k = 5
        ctx.default_strategy = "vector"
        ctx.show_sources = False
        ctx.quiet = True
        ctx.json_output = True
        ctx.storage = MagicMock()
        ctx.embedder = MagicMock()
        ctx.llm = MagicMock()
        ctx.retrieval_config = {}
        ctx.config = {}
        ctx._cfg = MagicMock(return_value=False)

        with patch("semantiscan.api.ask", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = _sample_query_result()

            await _run_ask(
                ctx,
                question="test?",
                collection=None,
                top_k=None,
                strategy="vector",
                filter_str=None,
                show_sources=None,
                session=None,
                output_format="json",
                collections=None,
                rerank=False,
                rerank_model=None,
                set_values=(),
                values_file=None,
                rewrite_query=None,
            )

            kw = mock_ask.call_args.kwargs
            assert kw["as_of"] is None
            assert kw["actor_id"] is None
            assert kw["workspace"] is None

    def test_ask_cli_sota_strategy_choice(self):
        """Click accepts strategy='sota' on the ask command."""
        from semantiscan.cli import cli

        runner = CliRunner()
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.api.ask",
                new_callable=AsyncMock,
                return_value=_sample_query_result(),
            ),
        ):
            result = runner.invoke(cli, ["ask", "test?", "--strategy", "sota", "--format", "json"])
            assert result.exit_code == 0, result.output

    def test_ask_cli_as_of_and_actor_id(self):
        """--as-of / --actor-id / --workspace are accepted on ask."""
        from semantiscan.cli import cli

        runner = CliRunner()
        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.api.ask",
                new_callable=AsyncMock,
                return_value=_sample_query_result(),
            ) as mock_ask,
        ):
            result = runner.invoke(
                cli,
                [
                    "ask",
                    "question",
                    "--as-of",
                    "2025-06-01",
                    "--actor-id",
                    "bot-99",
                    "--workspace",
                    "dev",
                    "--format",
                    "json",
                ],
            )
            assert result.exit_code == 0, result.output
            kw = mock_ask.call_args.kwargs
            assert kw["as_of"] == "2025-06-01"
            assert kw["actor_id"] == "bot-99"
            assert kw["workspace"] == "dev"


# ═══════════════════════════════════════════════════════════════════════
# 2. Enrichment CLI Smoke Tests
# ═══════════════════════════════════════════════════════════════════════


class TestEnrichmentStatusCLI:
    """Smoke tests for ``meta enrichment status``."""

    def test_status_rich_output(self):
        """status command prints enricher table (non-JSON)."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.get_status = AsyncMock(
            return_value={
                "latest_event_id": 42,
                "enrichers": {
                    "parser_treesitter": {
                        "checkpoint": 40,
                        "pending": 2,
                        "dead_letters": 0,
                    },
                    "git_annotator": {
                        "checkpoint": 42,
                        "pending": 0,
                        "dead_letters": 1,
                    },
                },
            }
        )
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(cli, ["meta", "enrichment", "status"])
            assert result.exit_code == 0, result.output
            assert "Enrichment Status" in result.output
            assert "parser_treesitter" in result.output
            assert "git_annotator" in result.output

    def test_status_json_output(self):
        """status --json produces valid JSON."""
        from semantiscan.cli import cli

        runner = CliRunner()
        status_data = {
            "latest_event_id": 10,
            "enrichers": {
                "parser_treesitter": {
                    "checkpoint": 10,
                    "pending": 0,
                    "dead_letters": 0,
                },
            },
        }
        mock_manager = AsyncMock()
        mock_manager.get_status = AsyncMock(return_value=status_data)
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(cli, ["--json", "meta", "enrichment", "status"])
            assert result.exit_code == 0, result.output
            data = json.loads(result.output)
            assert data["latest_event_id"] == 10


class TestEnrichmentReplayCLI:
    """Smoke tests for ``meta enrichment replay``."""

    def test_replay_rich_output(self):
        """replay command shows completion stats."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.replay = AsyncMock(
            return_value=_FakeRunStats(
                total_processed=25, total_skipped=3, total_errors=1, dead_lettered=0
            )
        )
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(cli, ["meta", "enrichment", "replay", "parser_treesitter"])
            assert result.exit_code == 0, result.output
            assert "Replay complete" in result.output
            assert "25" in result.output  # total_processed

    def test_replay_json_output(self):
        """replay --json produces valid JSON with stats."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.replay = AsyncMock(return_value=_FakeRunStats(total_processed=10))
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(
                cli,
                ["--json", "meta", "enrichment", "replay", "parser_treesitter"],
            )
            assert result.exit_code == 0, result.output
            # The replay command prints a status line before JSON;
            # extract the JSON object starting at first '{'.
            json_start = result.output.index("{")
            data = json.loads(result.output[json_start:])
            assert data["stats"]["processed"] == 10

    def test_replay_since_option(self):
        """--since passes since_event_id to manager.replay()."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.replay = AsyncMock(return_value=_FakeRunStats())
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(
                cli,
                [
                    "meta",
                    "enrichment",
                    "replay",
                    "git_annotator",
                    "--since",
                    "100",
                ],
            )
            assert result.exit_code == 0, result.output
            mock_manager.replay.assert_awaited_once()
            call_kw = mock_manager.replay.call_args.kwargs
            assert call_kw["since_event_id"] == 100
            assert call_kw["enricher_name"] == "git_annotator"


class TestEnrichmentDeadLettersCLI:
    """Smoke tests for ``meta enrichment dead-letters``."""

    def test_dead_letters_empty(self):
        """No dead letters shows success message."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.enrichers = {"parser_treesitter": MagicMock()}
        mock_manager.get_dead_letters = AsyncMock(return_value=[])
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(cli, ["meta", "enrichment", "dead-letters"])
            assert result.exit_code == 0, result.output
            assert "No dead-lettered events" in result.output

    def test_dead_letters_shows_entries(self):
        """Dead letters are listed per enricher."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.enrichers = {"parser_treesitter": MagicMock()}
        mock_manager.get_dead_letters = AsyncMock(
            return_value=[
                {"event_id": 5, "error": "Parse error on line 42"},
                {"event_id": 8, "error": "Timeout"},
            ]
        )
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(
                cli,
                ["meta", "enrichment", "dead-letters", "--enricher", "parser_treesitter"],
            )
            assert result.exit_code == 0, result.output
            assert "Dead Letters" in result.output
            assert "parser_treesitter" in result.output

    def test_dead_letters_json(self):
        """dead-letters --json produces valid JSON."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.enrichers = {"parser_treesitter": MagicMock()}
        mock_manager.get_dead_letters = AsyncMock(return_value=[{"event_id": 5, "error": "fail"}])
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(
                cli,
                [
                    "--json",
                    "meta",
                    "enrichment",
                    "dead-letters",
                    "--enricher",
                    "parser_treesitter",
                ],
            )
            assert result.exit_code == 0, result.output
            data = json.loads(result.output)
            assert "parser_treesitter" in data

    def test_dead_letters_clear(self):
        """--clear calls manager.clear_dead_letters()."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.clear_dead_letters = AsyncMock(return_value=3)
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(
                cli,
                [
                    "meta",
                    "enrichment",
                    "dead-letters",
                    "--enricher",
                    "parser_treesitter",
                    "--clear",
                ],
            )
            assert result.exit_code == 0, result.output
            assert "Cleared 3" in result.output
            mock_manager.clear_dead_letters.assert_awaited_once_with("parser_treesitter")

    def test_dead_letters_clear_requires_enricher(self):
        """--clear without --enricher produces an error."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(cli, ["meta", "enrichment", "dead-letters", "--clear"])
            # Should fail with non-zero exit code
            assert result.exit_code != 0


class TestEnrichmentRunOnceCLI:
    """Smoke tests for ``meta enrichment run-once``."""

    def test_run_once_rich_output(self):
        """run-once shows batch completion stats."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.run_once = AsyncMock(
            return_value=_FakeRunStats(total_processed=15, total_skipped=2, total_errors=0)
        )
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(cli, ["meta", "enrichment", "run-once"])
            assert result.exit_code == 0, result.output
            assert "Enrichment batch complete" in result.output
            assert "15" in result.output

    def test_run_once_json_output(self):
        """run-once --json produces valid JSON."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.run_once = AsyncMock(
            return_value=_FakeRunStats(total_processed=7, total_errors=1)
        )
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(cli, ["--json", "meta", "enrichment", "run-once"])
            assert result.exit_code == 0, result.output
            data = json.loads(result.output)
            assert data["processed"] == 7
            assert data["errors"] == 1

    def test_run_once_enricher_filter(self):
        """--enricher passes enricher_name to manager.run_once()."""
        from semantiscan.cli import cli

        runner = CliRunner()
        mock_manager = AsyncMock()
        mock_manager.run_once = AsyncMock(return_value=_FakeRunStats())
        mock_store = AsyncMock()

        with (
            patch(
                "semantiscan.cli.context.GlobalContext._get_adapters",
                return_value=_mock_adapters(),
            ),
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
        ):
            result = runner.invoke(
                cli,
                ["meta", "enrichment", "run-once", "--enricher", "git_annotator"],
            )
            assert result.exit_code == 0, result.output
            mock_manager.run_once.assert_awaited_once_with(enricher_name="git_annotator")


# ═══════════════════════════════════════════════════════════════════════
# 3. Enrichment Watch Command
# ═══════════════════════════════════════════════════════════════════════


class TestEnrichmentWatchCLI:
    """Tests for ``meta enrichment watch``."""

    def test_watch_command_registered(self):
        """watch is registered as an enrichment subcommand."""
        from semantiscan.cli.commands.meta import enrichment_group

        cmd_names = list(enrichment_group.commands.keys())
        assert "watch" in cmd_names

    @pytest.mark.asyncio
    async def test_watch_calls_background_loop(self):
        """watch calls background_enrichment_loop with the manager."""
        from semantiscan.cli.commands.meta import _enrichment_watch

        mock_manager = AsyncMock()
        mock_manager.initialize = AsyncMock()
        mock_manager.close = AsyncMock()
        mock_manager.config = MagicMock()
        mock_manager.config.poll_interval_seconds = 5.0

        mock_store = AsyncMock()
        ctx = MagicMock()
        ctx.console = MagicMock()

        with (
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
            patch(
                "semantiscan.metastore.enrichment.manager.background_enrichment_loop",
                new_callable=AsyncMock,
            ) as mock_loop,
        ):
            await _enrichment_watch(ctx, poll_interval=None)

            mock_manager.initialize.assert_awaited_once()
            mock_loop.assert_awaited_once_with(mock_manager)

    @pytest.mark.asyncio
    async def test_watch_poll_interval_override(self):
        """--poll-interval overrides config value."""
        from semantiscan.cli.commands.meta import _enrichment_watch

        mock_manager = AsyncMock()
        mock_manager.initialize = AsyncMock()
        mock_manager.close = AsyncMock()
        mock_manager.config = MagicMock()
        mock_manager.config.poll_interval_seconds = 5.0

        mock_store = AsyncMock()
        ctx = MagicMock()
        ctx.console = MagicMock()

        with (
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
            patch(
                "semantiscan.metastore.enrichment.manager.background_enrichment_loop",
                new_callable=AsyncMock,
            ),
        ):
            await _enrichment_watch(ctx, poll_interval=2.0)

            assert mock_manager.config.poll_interval_seconds == 2.0

    @pytest.mark.asyncio
    async def test_watch_graceful_shutdown_on_cancel(self):
        """CancelledError triggers graceful cleanup."""
        from semantiscan.cli.commands.meta import _enrichment_watch

        mock_manager = AsyncMock()
        mock_manager.initialize = AsyncMock()
        mock_manager.close = AsyncMock()
        mock_manager.config = MagicMock()
        mock_manager.config.poll_interval_seconds = 5.0

        mock_store = AsyncMock()
        ctx = MagicMock()
        ctx.console = MagicMock()

        with (
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new_callable=AsyncMock,
                return_value=(mock_manager, mock_store),
            ),
            patch(
                "semantiscan.metastore.enrichment.manager.background_enrichment_loop",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError,
            ),
        ):
            await _enrichment_watch(ctx, poll_interval=None)

            # Verify cleanup happened
            mock_manager.close.assert_awaited_once()
            mock_store.close.assert_awaited_once()


# ═══════════════════════════════════════════════════════════════════════
# 4. Import / Registration Tests
# ═══════════════════════════════════════════════════════════════════════


class TestPhase14Imports:
    """Verify new CLI wiring is importable and properly registered."""

    def test_query_command_has_sota_choice(self):
        """query --strategy includes 'sota'."""
        from semantiscan.cli.commands.query import query_command

        for param in query_command.params:
            if param.name == "strategy":
                assert "sota" in param.type.choices
                break
        else:
            pytest.fail("strategy param not found on query_command")

    def test_ask_command_has_sota_choice(self):
        """ask --strategy includes 'sota'."""
        from semantiscan.cli.commands.ask import ask_command

        for param in ask_command.params:
            if param.name == "strategy":
                assert "sota" in param.type.choices
                break
        else:
            pytest.fail("strategy param not found on ask_command")

    def test_query_command_has_as_of_option(self):
        """query has --as-of option."""
        from semantiscan.cli.commands.query import query_command

        param_names = [p.name for p in query_command.params]
        assert "as_of" in param_names

    def test_query_command_has_actor_id_option(self):
        """query has --actor-id option."""
        from semantiscan.cli.commands.query import query_command

        param_names = [p.name for p in query_command.params]
        assert "actor_id" in param_names

    def test_query_command_has_workspace_option(self):
        """query has --workspace option."""
        from semantiscan.cli.commands.query import query_command

        param_names = [p.name for p in query_command.params]
        assert "workspace" in param_names

    def test_ask_command_has_as_of_option(self):
        """ask has --as-of option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "as_of" in param_names

    def test_ask_command_has_actor_id_option(self):
        """ask has --actor-id option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "actor_id" in param_names

    def test_ask_command_has_workspace_option(self):
        """ask has --workspace option."""
        from semantiscan.cli.commands.ask import ask_command

        param_names = [p.name for p in ask_command.params]
        assert "workspace" in param_names

    def test_enrichment_watch_registered(self):
        """watch command is in the enrichment group."""
        from semantiscan.cli.commands.meta import enrichment_group

        assert "watch" in enrichment_group.commands

    def test_enrichment_watch_has_poll_interval(self):
        """watch has --poll-interval option."""
        from semantiscan.cli.commands.meta import enrichment_group

        watch_cmd = enrichment_group.commands["watch"]
        param_names = [p.name for p in watch_cmd.params]
        assert "poll_interval" in param_names
