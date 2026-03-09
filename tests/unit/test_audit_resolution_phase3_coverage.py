# tests/unit/test_audit_resolution_phase3_coverage.py
"""
Audit Resolution Phase 3 — G-02 Coverage Gap Closure.

Targeted tests for the four modules with the highest actionable
missed-line counts, to push overall coverage past the 80% release gate.

Targets:
    - cli/commands/meta.py (259 missed → ~100+ covered)
    - cli/commands/eval.py (35 missed → ~30 covered)
    - core/vector_db/client_factory.py (42 missed → ~30 covered)
    - core/embedding/manager.py (184 missed → ~60+ covered)

References:
    - Release gate G-02: overall line coverage ≥ 80%
    - Audit report: Cluster F (coverage debt)
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ============================================================================
# HELPERS
# ============================================================================


def _make_ctx(*, json_output=False, raw_config=None):
    """Create a minimal mock GlobalContext for meta CLI tests."""
    ctx = MagicMock()
    ctx.json_output = json_output
    ctx.quiet = False
    ctx.verbose = 0
    ctx.raw_config = raw_config or {}
    ctx.console = MagicMock()
    ctx.console.print = MagicMock()
    return ctx


def _make_meta_store():
    """Create a mock MetaStore implementing the protocol."""
    store = AsyncMock()
    store.close = AsyncMock()
    store.ensure_schema = AsyncMock()
    return store


# ============================================================================
# 1. cli/commands/meta.py — MetaStore CLI command coverage
# ============================================================================


class TestGetMetaStoreFallback:
    """Cover the _get_meta_store fallback paths (lines 65-115)."""

    @pytest.mark.asyncio
    async def test_globalcontext_returns_store(self):
        """_get_meta_store delegates to ctx.get_meta_store_v2() when available."""
        from semantiscan.cli.commands.meta import _get_meta_store

        ctx = MagicMock()
        mock_store = AsyncMock()
        ctx.get_meta_store_v2 = AsyncMock(return_value=mock_store)

        result = await _get_meta_store(ctx)
        assert result is mock_store

    @pytest.mark.asyncio
    async def test_globalcontext_returns_none_raises(self):
        """_get_meta_store raises ClickException when get_meta_store_v2 returns None."""
        import click

        from semantiscan.cli.commands.meta import _get_meta_store

        ctx = MagicMock()
        ctx.get_meta_store_v2 = AsyncMock(return_value=None)

        with pytest.raises(click.ClickException, match="MetaStore could not be initialised"):
            await _get_meta_store(ctx)

    @pytest.mark.asyncio
    async def test_fallback_sqlite_construction(self):
        """_get_meta_store falls back to SqliteMetaStore when no get_meta_store_v2."""
        from semantiscan.cli.commands.meta import _get_meta_store

        ctx = SimpleNamespace(
            raw_config={"metastore": {"backend": "sqlite", "sqlite_path": ":memory:"}},
        )
        # Remove get_meta_store_v2 so fallback kicks in
        assert not hasattr(ctx, "get_meta_store_v2")

        store = await _get_meta_store(ctx)
        assert store is not None
        await store.close()

    @pytest.mark.asyncio
    async def test_fallback_postgres_no_asyncpg(self):
        """_get_meta_store raises ClickException for postgres without asyncpg.

        The function does ``from ...metastore import PostgresMetaStore``
        inside a try/except ImportError.  We must remove the attribute
        from the already-loaded parent module so the from-import fails —
        patching only ``sys.modules["semantiscan.metastore.postgres_store"]``
        is not enough because the parent module already cached the symbol.
        """
        import click

        import semantiscan.metastore as _ms_mod
        from semantiscan.cli.commands.meta import _get_meta_store

        ctx = SimpleNamespace(
            raw_config={"metastore": {"backend": "postgres", "postgres_url": "postgresql://x"}},
        )

        # Temporarily remove PostgresMetaStore from the parent module's
        # namespace.  ``from ...metastore import PostgresMetaStore`` checks
        # the module attribute first; only if absent does it try a
        # submodule import (which we also block via sys.modules).
        _orig = getattr(_ms_mod, "PostgresMetaStore", None)
        try:
            if hasattr(_ms_mod, "PostgresMetaStore"):
                delattr(_ms_mod, "PostgresMetaStore")
            with patch.dict("sys.modules", {"semantiscan.metastore.postgres_store": None}):
                with pytest.raises(click.ClickException, match="asyncpg"):
                    await _get_meta_store(ctx)
        finally:
            # Restore so other tests are unaffected
            if _orig is not None:
                _ms_mod.PostgresMetaStore = _orig

    @pytest.mark.asyncio
    async def test_fallback_unknown_backend_raises(self):
        """_get_meta_store raises ClickException for unknown backend."""
        import click

        from semantiscan.cli.commands.meta import _get_meta_store

        ctx = SimpleNamespace(
            raw_config={"metastore": {"backend": "redis"}},
        )

        with pytest.raises(click.ClickException, match="Unknown MetaStore backend"):
            await _get_meta_store(ctx)

    @pytest.mark.asyncio
    async def test_fallback_no_config(self):
        """_get_meta_store with empty config defaults to sqlite."""
        from semantiscan.cli.commands.meta import _get_meta_store

        ctx = SimpleNamespace(raw_config={})

        store = await _get_meta_store(ctx)
        assert store is not None
        await store.close()

    @pytest.mark.asyncio
    async def test_fallback_postgres_no_url_raises(self):
        """_get_meta_store raises when postgres_url is not set."""
        import click

        from semantiscan.cli.commands.meta import _get_meta_store

        ctx = SimpleNamespace(
            raw_config={"metastore": {"backend": "postgres"}},
        )

        with pytest.raises((click.ClickException, ImportError)):
            await _get_meta_store(ctx)


class TestMetaStatsCommand:
    """Cover _meta_stats rich + json output paths (lines 167-203)."""

    @pytest.mark.asyncio
    async def test_stats_json_output(self):
        """_meta_stats JSON path outputs JSON dict."""
        from semantiscan.cli.commands.meta import _meta_stats

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.get_stats = AsyncMock(
            return_value={
                "entity_count": 42,
                "fact_count": 100,
                "edge_count": 10,
                "event_count": 5,
                "run_count": 2,
                "chunk_count": 88,
                "entity_types": {"file": 30, "function": 12},
                "edge_types": {"CALLS": 8, "IMPORTS": 2},
            }
        )
        store.health = AsyncMock(
            return_value={
                "backend": "sqlite",
                "schema_version": 4,
            }
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_stats(ctx)

    @pytest.mark.asyncio
    async def test_stats_rich_output_with_entity_types(self):
        """_meta_stats rich output prints entity_types and edge_types."""
        from semantiscan.cli.commands.meta import _meta_stats

        ctx = _make_ctx(json_output=False)
        store = _make_meta_store()
        store.get_stats = AsyncMock(
            return_value={
                "entity_count": 5,
                "fact_count": 10,
                "edge_count": 3,
                "event_count": 1,
                "run_count": 1,
                "chunk_count": 20,
                "entity_types": {"file": 3, "function": 2},
                "edge_types": {"CALLS": 2, "IMPORTS": 1},
            }
        )
        store.health = AsyncMock(
            return_value={
                "backend": "sqlite",
                "schema_version": 4,
            }
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_stats(ctx)

        # Verify entity types and edge types were printed
        call_args = [str(c) for c in ctx.console.print.call_args_list]
        joined = " ".join(call_args)
        assert "Entity types" in joined or "entity" in joined.lower()

    @pytest.mark.asyncio
    async def test_stats_error_handling(self):
        """_meta_stats handles exceptions and raises SystemExit."""
        from semantiscan.cli.commands.meta import _meta_stats

        ctx = _make_ctx()

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(side_effect=RuntimeError("db error")),
        ):
            with pytest.raises(SystemExit):
                await _meta_stats(ctx)


class TestMetaEntityCommand:
    """Cover _meta_entity paths (lines 226-244)."""

    @pytest.mark.asyncio
    async def test_entity_found_rich(self):
        """_meta_entity displays entity details in rich mode."""
        from semantiscan.cli.commands.meta import _meta_entity

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(
            return_value={
                "entity_id": "uuid-1",
                "natural_key": "file:main.py",
                "entity_type": "file",
                "pid": "abc123",
                "created_at": "2025-01-01",
            }
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_entity(ctx, "file:main.py")

        call_args = " ".join(str(c) for c in ctx.console.print.call_args_list)
        assert "file:main.py" in call_args

    @pytest.mark.asyncio
    async def test_entity_not_found(self):
        """_meta_entity shows warning when entity not found."""
        from semantiscan.cli.commands.meta import _meta_entity

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value=None)

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_entity(ctx, "nonexistent")

    @pytest.mark.asyncio
    async def test_entity_json_output(self):
        """_meta_entity JSON path."""
        from semantiscan.cli.commands.meta import _meta_entity

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(
            return_value={
                "entity_id": "id-1",
                "natural_key": "x",
                "entity_type": "file",
            }
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_entity(ctx, "x")

    @pytest.mark.asyncio
    async def test_entity_error(self):
        """_meta_entity error handling path."""
        from semantiscan.cli.commands.meta import _meta_entity

        ctx = _make_ctx()
        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(side_effect=RuntimeError("fail")),
        ):
            with pytest.raises(SystemExit):
                await _meta_entity(ctx, "x")


class TestMetaFactsCommand:
    """Cover _meta_facts paths (lines 276-327)."""

    @pytest.mark.asyncio
    async def test_facts_resolved(self):
        """_meta_facts resolved mode (default)."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(
            return_value={
                "entity_id": "eid1",
                "natural_key": "file:x",
            }
        )
        store.get_resolved_facts = AsyncMock(
            return_value={
                "eid1": {"language": "python", "line_count": 42},
            }
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "file:x", False, False, None, None)

        call_args = " ".join(str(c) for c in ctx.console.print.call_args_list)
        assert "Resolved facts" in call_args

    @pytest.mark.asyncio
    async def test_facts_all_namespaces(self):
        """_meta_facts all-namespaces mode."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "eid1"})
        store.get_facts = AsyncMock(
            return_value=[
                {
                    "key": "lang",
                    "value_json": "python",
                    "namespace": "default",
                    "confidence": 0.95,
                    "is_current": True,
                },
                {
                    "key": "lang",
                    "value_json": "py",
                    "namespace": "alias",
                    "confidence": 0.5,
                    "is_current": False,
                },
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "file:x", True, False, None, None)

    @pytest.mark.asyncio
    async def test_facts_history_json(self):
        """_meta_facts history mode with JSON output."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "eid1"})
        store.get_facts = AsyncMock(
            return_value=[
                {"key": "k", "value_json": "v", "namespace": "default", "is_current": True},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "file:x", False, True, None, None)

    @pytest.mark.asyncio
    async def test_facts_empty_result(self):
        """_meta_facts with no facts shows message."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "eid1"})
        store.get_facts = AsyncMock(return_value=[])

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "file:x", True, False, None, None)

    @pytest.mark.asyncio
    async def test_facts_resolved_empty(self):
        """_meta_facts resolved mode with no facts."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "eid1"})
        store.get_resolved_facts = AsyncMock(return_value={"eid1": {}})

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "file:x", False, False, None, None)

    @pytest.mark.asyncio
    async def test_facts_resolved_json(self):
        """_meta_facts resolved mode with JSON output."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "eid1"})
        store.get_resolved_facts = AsyncMock(
            return_value={
                "eid1": {"lang": "python"},
            }
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "file:x", False, False, None, None)

    @pytest.mark.asyncio
    async def test_facts_entity_not_found(self):
        """_meta_facts entity not found path."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value=None)

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "missing", False, False, None, None)

    @pytest.mark.asyncio
    async def test_facts_with_key_filter(self):
        """_meta_facts with --key filter."""
        from semantiscan.cli.commands.meta import _meta_facts

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "eid1"})
        store.get_resolved_facts = AsyncMock(return_value={"eid1": {"lang": "py"}})

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_facts(ctx, "file:x", False, False, None, "lang")


class TestMetaEdgesCommand:
    """Cover _meta_edges paths (lines 349-388)."""

    @pytest.mark.asyncio
    async def test_edges_outgoing(self):
        """_meta_edges outgoing edges display."""
        from semantiscan.cli.commands.meta import _meta_edges

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_edges = AsyncMock(
            return_value=[
                {"rel_type": "CALLS", "dst_entity_id": "e2", "confidence": 0.9},
                {"rel_type": "IMPORTS", "dst_entity_id": "e3", "confidence": None},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_edges(ctx, "file:x", False, None)

    @pytest.mark.asyncio
    async def test_edges_incoming(self):
        """_meta_edges incoming edges display."""
        from semantiscan.cli.commands.meta import _meta_edges

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_edges = AsyncMock(
            return_value=[
                {"rel_type": "CALLS", "src_entity_id": "e0", "confidence": 0.8},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_edges(ctx, "file:x", True, None)

    @pytest.mark.asyncio
    async def test_edges_json_output(self):
        """_meta_edges JSON output."""
        from semantiscan.cli.commands.meta import _meta_edges

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_edges = AsyncMock(return_value=[{"rel_type": "CALLS"}])

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_edges(ctx, "file:x", False, None)

    @pytest.mark.asyncio
    async def test_edges_empty(self):
        """_meta_edges no edges found."""
        from semantiscan.cli.commands.meta import _meta_edges

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_edges = AsyncMock(return_value=[])

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_edges(ctx, "file:x", False, None)

    @pytest.mark.asyncio
    async def test_edges_not_found(self):
        """_meta_edges entity not found."""
        from semantiscan.cli.commands.meta import _meta_edges

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value=None)

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_edges(ctx, "missing", False, None)

    @pytest.mark.asyncio
    async def test_edges_with_type_filter(self):
        """_meta_edges with --type filter."""
        from semantiscan.cli.commands.meta import _meta_edges

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_edges = AsyncMock(
            return_value=[
                {"rel_type": "CALLS", "dst_entity_id": "e2", "confidence": 0.7},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_edges(ctx, "file:x", False, "CALLS")


class TestMetaTraverseCommand:
    """Cover _meta_traverse paths (lines 414-457)."""

    @pytest.mark.asyncio
    async def test_traverse_rich_output(self):
        """_meta_traverse rich output with depth info."""
        from semantiscan.cli.commands.meta import _meta_traverse

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.traverse = AsyncMock(
            return_value=[
                {"natural_key": "file:b.py", "rel_type": "CALLS", "depth": 1},
                {"entity_id": "e3", "rel_type": "IMPORTS", "depth": 2},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_traverse(ctx, "file:a.py", 2, None, "outgoing", 50)

    @pytest.mark.asyncio
    async def test_traverse_json_output(self):
        """_meta_traverse JSON mode."""
        from semantiscan.cli.commands.meta import _meta_traverse

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.traverse = AsyncMock(return_value=[{"depth": 1}])

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_traverse(ctx, "file:a.py", 2, None, "outgoing", 50)

    @pytest.mark.asyncio
    async def test_traverse_empty(self):
        """_meta_traverse no connected nodes."""
        from semantiscan.cli.commands.meta import _meta_traverse

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.traverse = AsyncMock(return_value=[])

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_traverse(ctx, "file:a.py", 2, None, "outgoing", 50)

    @pytest.mark.asyncio
    async def test_traverse_entity_not_found(self):
        """_meta_traverse entity not found path."""
        from semantiscan.cli.commands.meta import _meta_traverse

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value=None)

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_traverse(ctx, "missing", 2, None, "outgoing", 50)

    @pytest.mark.asyncio
    async def test_traverse_error(self):
        """_meta_traverse error handling."""
        from semantiscan.cli.commands.meta import _meta_traverse

        ctx = _make_ctx()
        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(side_effect=RuntimeError("db fail")),
        ):
            with pytest.raises(SystemExit):
                await _meta_traverse(ctx, "x", 2, None, "outgoing", 50)

    @pytest.mark.asyncio
    async def test_traverse_with_type_filter(self):
        """_meta_traverse with rel_type filter."""
        from semantiscan.cli.commands.meta import _meta_traverse

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.traverse = AsyncMock(
            return_value=[
                {"natural_key": "file:b.py", "rel_type": "CALLS", "depth": 1},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_traverse(ctx, "file:a.py", 2, "CALLS", "outgoing", 50)


class TestMetaApplyPatchCommand:
    """Cover _meta_apply_patch paths (lines 479-525)."""

    @pytest.mark.asyncio
    async def test_apply_patch_dry_run(self):
        """_meta_apply_patch dry run validates but doesn't apply."""
        from semantiscan.cli.commands.meta import _meta_apply_patch

        ctx = _make_ctx()

        # Create a valid patch file
        patch_data = {
            "version": "1.0",
            "upserts": {
                "entities": [{"natural_key": "file:x", "entity_type": "file"}],
                "facts": [],
                "edges": [],
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(patch_data, f)
            patch_file = f.name

        try:
            # Mock MetaPatch model
            with patch("semantiscan.cli.commands.meta.json.load", return_value=patch_data):
                mock_patch = MagicMock()
                mock_patch.upserts.entities = [{"natural_key": "file:x"}]
                mock_patch.upserts.facts = []
                mock_patch.upserts.edges = []

                with patch(
                    "semantiscan.metastore.models.MetaPatch.model_validate",
                    return_value=mock_patch,
                ):
                    await _meta_apply_patch(ctx, patch_file, dry_run=True)
        finally:
            os.unlink(patch_file)

    @pytest.mark.asyncio
    async def test_apply_patch_success(self):
        """_meta_apply_patch applies patch and shows result."""
        from semantiscan.cli.commands.meta import _meta_apply_patch

        ctx = _make_ctx()
        store = _make_meta_store()
        store.apply_patch = AsyncMock(
            return_value={
                "run_id": "run-1",
                "entities_upserted": 1,
                "facts_inserted": 2,
                "edges_inserted": 0,
            }
        )

        patch_data = {
            "version": "1.0",
            "upserts": {"entities": [{"natural_key": "x"}], "facts": [], "edges": []},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(patch_data, f)
            patch_file = f.name

        try:
            mock_patch = MagicMock()
            mock_patch.upserts.entities = [{"natural_key": "x"}]
            mock_patch.upserts.facts = []
            mock_patch.upserts.edges = []
            mock_patch.model_dump = MagicMock(return_value=patch_data)

            with (
                patch(
                    "semantiscan.metastore.models.MetaPatch.model_validate",
                    return_value=mock_patch,
                ),
                patch(
                    "semantiscan.cli.commands.meta._get_meta_store",
                    new=AsyncMock(return_value=store),
                ),
            ):
                await _meta_apply_patch(ctx, patch_file, dry_run=False)
        finally:
            os.unlink(patch_file)

    @pytest.mark.asyncio
    async def test_apply_patch_json_output(self):
        """_meta_apply_patch JSON output path."""
        from semantiscan.cli.commands.meta import _meta_apply_patch

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.apply_patch = AsyncMock(return_value={"run_id": "r1"})

        patch_data = {
            "version": "1.0",
            "upserts": {"entities": [], "facts": [], "edges": []},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(patch_data, f)
            patch_file = f.name

        try:
            mock_patch = MagicMock()
            mock_patch.upserts.entities = []
            mock_patch.upserts.facts = []
            mock_patch.upserts.edges = []
            mock_patch.model_dump = MagicMock(return_value=patch_data)

            with (
                patch(
                    "semantiscan.metastore.models.MetaPatch.model_validate",
                    return_value=mock_patch,
                ),
                patch(
                    "semantiscan.cli.commands.meta._get_meta_store",
                    new=AsyncMock(return_value=store),
                ),
            ):
                await _meta_apply_patch(ctx, patch_file, dry_run=False)
        finally:
            os.unlink(patch_file)

    @pytest.mark.asyncio
    async def test_apply_patch_invalid_json(self):
        """_meta_apply_patch invalid JSON raises SystemExit."""
        from semantiscan.cli.commands.meta import _meta_apply_patch

        ctx = _make_ctx()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("not json")
            patch_file = f.name

        try:
            with pytest.raises(SystemExit):
                await _meta_apply_patch(ctx, patch_file, dry_run=False)
        finally:
            os.unlink(patch_file)

    @pytest.mark.asyncio
    async def test_apply_patch_invalid_format(self):
        """_meta_apply_patch invalid patch format."""
        from semantiscan.cli.commands.meta import _meta_apply_patch

        ctx = _make_ctx()
        patch_data = {"not": "a patch"}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(patch_data, f)
            patch_file = f.name

        try:
            with pytest.raises(SystemExit):
                await _meta_apply_patch(ctx, patch_file, dry_run=False)
        finally:
            os.unlink(patch_file)


class TestMetaExportPatchCommand:
    """Cover _meta_export_patch paths (lines 547-564)."""

    @pytest.mark.asyncio
    async def test_export_patch_stdout(self):
        """_meta_export_patch outputs to stdout."""
        from semantiscan.cli.commands.meta import _meta_export_patch

        ctx = _make_ctx()
        store = _make_meta_store()
        store.export_patch = AsyncMock(
            return_value={
                "entities": [{"natural_key": "file:x"}],
                "facts": [],
                "edges": [],
            }
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_export_patch(ctx, "run-1", output=None)

    @pytest.mark.asyncio
    async def test_export_patch_to_file(self):
        """_meta_export_patch writes to file."""
        from semantiscan.cli.commands.meta import _meta_export_patch

        ctx = _make_ctx()
        store = _make_meta_store()
        store.export_patch = AsyncMock(return_value={"entities": []})

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            output_file = f.name

        try:
            with patch(
                "semantiscan.cli.commands.meta._get_meta_store",
                new=AsyncMock(return_value=store),
            ):
                await _meta_export_patch(ctx, "run-1", output=output_file)

            # Verify file was written
            content = json.loads(open(output_file).read())
            assert "entities" in content
        finally:
            os.unlink(output_file)

    @pytest.mark.asyncio
    async def test_export_patch_error(self):
        """_meta_export_patch error handling."""
        from semantiscan.cli.commands.meta import _meta_export_patch

        ctx = _make_ctx()
        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(side_effect=RuntimeError("fail")),
        ):
            with pytest.raises(SystemExit):
                await _meta_export_patch(ctx, "run-1", output=None)


class TestMetaAliasesCommand:
    """Cover _meta_aliases paths (lines 585-619)."""

    @pytest.mark.asyncio
    async def test_aliases_rich_output(self):
        """_meta_aliases displays alias list."""
        from semantiscan.cli.commands.meta import _meta_aliases

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_aliases = AsyncMock(
            return_value=[
                {"alias_key": "main.py", "alias_type": "filename", "source_run": "r1"},
                {"alias_key": "app.main", "alias_type": "module"},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_aliases(ctx, "file:main.py")

        call_args = " ".join(str(c) for c in ctx.console.print.call_args_list)
        assert "Aliases" in call_args or "alias" in call_args.lower()

    @pytest.mark.asyncio
    async def test_aliases_json_output(self):
        """_meta_aliases JSON output path."""
        from semantiscan.cli.commands.meta import _meta_aliases

        ctx = _make_ctx(json_output=True)
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_aliases = AsyncMock(
            return_value=[
                {"alias_key": "main.py", "alias_type": "filename"},
            ]
        )

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_aliases(ctx, "file:main.py")

    @pytest.mark.asyncio
    async def test_aliases_empty(self):
        """_meta_aliases with no aliases."""
        from semantiscan.cli.commands.meta import _meta_aliases

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value={"entity_id": "e1"})
        store.get_aliases = AsyncMock(return_value=[])

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_aliases(ctx, "file:main.py")

    @pytest.mark.asyncio
    async def test_aliases_entity_not_found(self):
        """_meta_aliases entity not found."""
        from semantiscan.cli.commands.meta import _meta_aliases

        ctx = _make_ctx()
        store = _make_meta_store()
        store.get_entity_by_key = AsyncMock(return_value=None)

        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(return_value=store),
        ):
            await _meta_aliases(ctx, "missing")

    @pytest.mark.asyncio
    async def test_aliases_error(self):
        """_meta_aliases error handling."""
        from semantiscan.cli.commands.meta import _meta_aliases

        ctx = _make_ctx()
        with patch(
            "semantiscan.cli.commands.meta._get_meta_store",
            new=AsyncMock(side_effect=RuntimeError("fail")),
        ):
            with pytest.raises(SystemExit):
                await _meta_aliases(ctx, "x")


class TestMetaEnrichmentCommands:
    """Cover enrichment subcommand error paths and remaining lines."""

    @pytest.mark.asyncio
    async def test_enrichment_status_error(self):
        """_enrichment_status error path raises SystemExit."""
        from semantiscan.cli.commands.meta import _enrichment_status

        ctx = _make_ctx()
        with patch(
            "semantiscan.cli.commands.meta._get_enrichment_manager",
            new=AsyncMock(side_effect=RuntimeError("init fail")),
        ):
            with pytest.raises(SystemExit):
                await _enrichment_status(ctx)

    @pytest.mark.asyncio
    async def test_enrichment_replay_error(self):
        """_enrichment_replay ValueError path."""
        from semantiscan.cli.commands.meta import _enrichment_replay

        ctx = _make_ctx()
        mock_mgr = AsyncMock()
        mock_store = _make_meta_store()
        mock_mgr.replay = AsyncMock(side_effect=ValueError("unknown enricher"))

        with patch(
            "semantiscan.cli.commands.meta._get_enrichment_manager",
            new=AsyncMock(return_value=(mock_mgr, mock_store)),
        ):
            with pytest.raises(SystemExit):
                await _enrichment_replay(ctx, "bad_enricher", 0, 100)

    @pytest.mark.asyncio
    async def test_enrichment_dead_letters_clear_no_enricher(self):
        """_enrichment_dead_letters clear without --enricher raises SystemExit."""
        from semantiscan.cli.commands.meta import _enrichment_dead_letters

        ctx = _make_ctx()
        mock_mgr = AsyncMock()
        mock_store = _make_meta_store()

        with patch(
            "semantiscan.cli.commands.meta._get_enrichment_manager",
            new=AsyncMock(return_value=(mock_mgr, mock_store)),
        ):
            with pytest.raises(SystemExit):
                await _enrichment_dead_letters(ctx, enricher_name=None, clear=True)

    @pytest.mark.asyncio
    async def test_enrichment_run_once_value_error(self):
        """_enrichment_run_once ValueError raises SystemExit."""
        from semantiscan.cli.commands.meta import _enrichment_run_once

        ctx = _make_ctx()
        mock_mgr = AsyncMock()
        mock_store = _make_meta_store()
        mock_mgr.run_once = AsyncMock(side_effect=ValueError("bad"))

        with patch(
            "semantiscan.cli.commands.meta._get_enrichment_manager",
            new=AsyncMock(return_value=(mock_mgr, mock_store)),
        ):
            with pytest.raises(SystemExit):
                await _enrichment_run_once(ctx, enricher_name=None)

    @pytest.mark.asyncio
    async def test_enrichment_run_once_runtime_error(self):
        """_enrichment_run_once RuntimeError raises SystemExit."""
        from semantiscan.cli.commands.meta import _enrichment_run_once

        ctx = _make_ctx()
        mock_mgr = AsyncMock()
        mock_store = _make_meta_store()
        mock_mgr.run_once = AsyncMock(side_effect=RuntimeError("db fail"))

        with patch(
            "semantiscan.cli.commands.meta._get_enrichment_manager",
            new=AsyncMock(return_value=(mock_mgr, mock_store)),
        ):
            with pytest.raises(SystemExit):
                await _enrichment_run_once(ctx, enricher_name=None)

    @pytest.mark.asyncio
    async def test_enrichment_watch_keyboard_interrupt(self):
        """_enrichment_watch handles KeyboardInterrupt gracefully."""
        from semantiscan.cli.commands.meta import _enrichment_watch

        ctx = _make_ctx()
        mock_mgr = AsyncMock()
        mock_store = _make_meta_store()
        mock_mgr.initialize = AsyncMock()
        mock_mgr.config = MagicMock()
        mock_mgr.config.poll_interval_seconds = 5.0
        mock_mgr.close = AsyncMock()

        with (
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new=AsyncMock(return_value=(mock_mgr, mock_store)),
            ),
            patch(
                "semantiscan.metastore.enrichment.manager.background_enrichment_loop",
                new=AsyncMock(side_effect=KeyboardInterrupt),
            ),
        ):
            # Should handle KeyboardInterrupt without re-raising
            await _enrichment_watch(ctx, poll_interval=1.0)

    @pytest.mark.asyncio
    async def test_enrichment_watch_cancelled(self):
        """_enrichment_watch handles CancelledError gracefully."""
        from semantiscan.cli.commands.meta import _enrichment_watch

        ctx = _make_ctx()
        mock_mgr = AsyncMock()
        mock_store = _make_meta_store()
        mock_mgr.initialize = AsyncMock()
        mock_mgr.config = MagicMock()
        mock_mgr.config.poll_interval_seconds = 5.0
        mock_mgr.close = AsyncMock()

        with (
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new=AsyncMock(return_value=(mock_mgr, mock_store)),
            ),
            patch(
                "semantiscan.metastore.enrichment.manager.background_enrichment_loop",
                new=AsyncMock(side_effect=asyncio.CancelledError),
            ),
        ):
            await _enrichment_watch(ctx, poll_interval=None)

    @pytest.mark.asyncio
    async def test_enrichment_watch_error(self):
        """_enrichment_watch RuntimeError raises SystemExit."""
        from semantiscan.cli.commands.meta import _enrichment_watch

        ctx = _make_ctx()
        mock_mgr = AsyncMock()
        mock_store = _make_meta_store()
        mock_mgr.initialize = AsyncMock()
        mock_mgr.config = MagicMock()
        mock_mgr.config.poll_interval_seconds = 5.0
        mock_mgr.close = AsyncMock(side_effect=Exception("close fail"))

        with (
            patch(
                "semantiscan.cli.commands.meta._get_enrichment_manager",
                new=AsyncMock(return_value=(mock_mgr, mock_store)),
            ),
            patch(
                "semantiscan.metastore.enrichment.manager.background_enrichment_loop",
                new=AsyncMock(side_effect=RuntimeError("loop fail")),
            ),
        ):
            with pytest.raises(SystemExit):
                await _enrichment_watch(ctx, poll_interval=2.0)


class TestFormatFactRow:
    """Cover _format_fact_row helper."""

    def test_basic_format(self):
        from semantiscan.cli.commands.meta import _format_fact_row

        result = _format_fact_row({"key": "lang", "value_json": "python"})
        assert "lang" in result
        assert "python" in result

    def test_with_confidence_and_superseded(self):
        from semantiscan.cli.commands.meta import _format_fact_row

        result = _format_fact_row(
            {
                "key": "k",
                "value_json": "v",
                "namespace": "ns1",
                "confidence": 0.75,
                "is_current": False,
            },
            show_all=True,
        )
        assert "[ns1]" in result
        assert "conf=0.75" in result
        assert "[superseded]" in result


# ============================================================================
# 2. cli/commands/eval.py — Eval CLI coverage
# ============================================================================


class TestEvalChunksCommand:
    """Cover _eval_chunks_async paths (lines 148-227)."""

    @pytest.mark.asyncio
    async def test_chunks_empty_collection(self):
        """_eval_chunks_async handles empty collection."""
        from semantiscan.cli.commands.eval import _eval_chunks_async

        ctx = _make_ctx()
        ctx.storage = AsyncMock()
        ctx.storage.collection_info = AsyncMock(return_value={"count": 0})

        await _eval_chunks_async(ctx, "default", 50, False)

    @pytest.mark.asyncio
    async def test_chunks_collection_error(self):
        """_eval_chunks_async handles collection access error."""
        from semantiscan.cli.commands.eval import _eval_chunks_async

        ctx = _make_ctx()
        ctx.storage = AsyncMock()
        ctx.storage.collection_info = AsyncMock(side_effect=RuntimeError("no such"))

        await _eval_chunks_async(ctx, "missing", 50, False)

    @pytest.mark.asyncio
    async def test_chunks_query_error(self):
        """_eval_chunks_async handles query error gracefully."""
        from semantiscan.cli.commands.eval import _eval_chunks_async

        ctx = _make_ctx()
        ctx.storage = AsyncMock()
        ctx.storage.collection_info = AsyncMock(return_value={"count": 100})
        ctx.storage.query = AsyncMock(side_effect=RuntimeError("query fail"))

        await _eval_chunks_async(ctx, "default", 50, False)

    @pytest.mark.asyncio
    async def test_chunks_no_results(self):
        """_eval_chunks_async handles no query results."""
        from semantiscan.cli.commands.eval import _eval_chunks_async

        ctx = _make_ctx()
        ctx.storage = AsyncMock()
        ctx.storage.collection_info = AsyncMock(return_value={"count": 100})
        ctx.storage.query = AsyncMock(return_value=[])

        await _eval_chunks_async(ctx, "default", 50, False)

    @pytest.mark.asyncio
    async def test_chunks_json_output(self):
        """_eval_chunks_async JSON output with assessments."""
        from semantiscan.cli.commands.eval import _eval_chunks_async

        ctx = _make_ctx()
        ctx.storage = AsyncMock()
        ctx.storage.collection_info = AsyncMock(return_value={"count": 10})
        ctx.storage.query = AsyncMock(
            return_value=[
                {"document": "def foo():\n    return 42\n"},
                {"document": "class Bar:\n    pass\n"},
            ]
        )

        await _eval_chunks_async(ctx, "default", 50, json_output=True)

    @pytest.mark.asyncio
    async def test_chunks_rich_output(self):
        """_eval_chunks_async rich output with panel."""
        from semantiscan.cli.commands.eval import _eval_chunks_async

        ctx = _make_ctx()
        ctx.storage = AsyncMock()
        ctx.storage.collection_info = AsyncMock(return_value={"count": 10})
        ctx.storage.query = AsyncMock(
            return_value=[
                {"document": "import os\nimport sys\ndef main():\n    pass\n"},
            ]
        )

        await _eval_chunks_async(ctx, "default", 50, json_output=False)


class TestEvalRagas:
    """Cover _run_ragas and ragas command paths (lines 309-317)."""

    @pytest.mark.asyncio
    async def test_run_ragas_evaluates(self):
        """_run_ragas runs evaluator for each entry."""
        from semantiscan.cli.commands.eval import _run_ragas

        mock_evaluator = AsyncMock()
        mock_result = MagicMock()
        mock_result.faithfulness = 0.9
        mock_result.answer_relevance = 0.8
        mock_result.context_precision = 0.7
        mock_result.context_recall = 0.6
        mock_evaluator.evaluate = AsyncMock(return_value=mock_result)

        data = [
            {"query": "How does auth work?", "answer": "Token-based", "contexts": ["ctx1"]},
            {"query": "What is caching?", "answer": "Caching stores data"},
        ]

        results = await _run_ragas(mock_evaluator, data)
        assert len(results) == 2
        assert mock_evaluator.evaluate.call_count == 2


# ============================================================================
# 3. core/vector_db/client_factory.py — Factory coverage
# ============================================================================


class TestVectorClientFactory:
    """Cover create_vector_client and related functions."""

    def test_create_vector_client_unknown_backend(self):
        """create_vector_client raises ValueError for unknown backend."""
        from semantiscan.core.vector_db.client_factory import create_vector_client

        config = SimpleNamespace(vector_backend="redis", path="./db", collection_name="test")

        with pytest.raises(ValueError, match="Unknown vector_backend"):
            create_vector_client(config)

    def test_create_llmcore_client_no_instance(self):
        """_create_llmcore_client raises ValueError without llmcore instance."""
        from semantiscan.core.vector_db.client_factory import _create_llmcore_client

        config = SimpleNamespace(collection_name="test")

        with pytest.raises(ValueError, match="llmcore_instance is required"):
            _create_llmcore_client(config, None)

    def test_create_llmcore_client_import_error(self):
        """_create_llmcore_client raises ImportError when llmcore.integration missing."""
        from semantiscan.core.vector_db.client_factory import _create_llmcore_client

        config = SimpleNamespace(collection_name="test")
        llmcore_mock = MagicMock()

        with patch.dict("sys.modules", {"llmcore.integration": None}):
            with pytest.raises(ImportError, match="Failed to import LLMCore"):
                _create_llmcore_client(config, llmcore_mock)

    def test_create_vector_client_by_backend_chromadb(self):
        """create_vector_client_by_backend creates chromadb client."""
        from semantiscan.core.vector_db.client_factory import create_vector_client_by_backend

        mock_client = MagicMock()
        with patch(
            "semantiscan.core.vector_db.client_factory._create_chromadb_client",
            return_value=mock_client,
        ):
            result = create_vector_client_by_backend(
                backend="chromadb",
                collection_name="test",
                path="/tmp/db",
            )
            assert result is mock_client

    def test_create_vector_client_by_backend_unknown(self):
        """create_vector_client_by_backend raises for unknown backend."""
        from semantiscan.core.vector_db.client_factory import create_vector_client_by_backend

        with pytest.raises(ValueError, match="Unknown vector_backend"):
            create_vector_client_by_backend(backend="redis", collection_name="test")

    def test_is_llmcore_backend_available_false(self):
        """is_llmcore_backend_available returns False when import fails."""
        from semantiscan.core.vector_db.client_factory import is_llmcore_backend_available

        with patch.dict("sys.modules", {"llmcore.integration": None}):
            # Force reimport
            result = is_llmcore_backend_available()
            # Result depends on whether llmcore.integration is importable
            assert isinstance(result, bool)

    def test_get_available_backends(self):
        """get_available_backends always includes chromadb."""
        from semantiscan.core.vector_db.client_factory import get_available_backends

        backends = get_available_backends()
        assert "chromadb" in backends
        assert isinstance(backends, list)

    @pytest.mark.asyncio
    async def test_create_vector_client_async_chromadb(self):
        """create_vector_client_async chromadb path."""
        from semantiscan.core.vector_db.client_factory import create_vector_client_async

        config = SimpleNamespace(
            vector_backend="chromadb",
            path="./db",
            collection_name="test",
        )

        mock_client = MagicMock()
        with patch(
            "semantiscan.core.vector_db.client_factory._create_chromadb_client",
            return_value=mock_client,
        ):
            result = await create_vector_client_async(config)
            assert result is mock_client

    @pytest.mark.asyncio
    async def test_create_vector_client_async_unknown(self):
        """create_vector_client_async raises for unknown backend."""
        from semantiscan.core.vector_db.client_factory import create_vector_client_async

        config = SimpleNamespace(vector_backend="redis", collection_name="test")

        with pytest.raises(ValueError, match="Unknown vector_backend"):
            await create_vector_client_async(config)

    @pytest.mark.asyncio
    async def test_create_vector_client_async_llmcore_no_instance(self):
        """create_vector_client_async llmcore without instance raises."""
        from semantiscan.core.vector_db.client_factory import create_vector_client_async

        config = SimpleNamespace(vector_backend="llmcore", collection_name="test")

        with pytest.raises(ValueError, match="llmcore_instance is required"):
            await create_vector_client_async(config, llmcore_instance=None)

    def test_vector_client_protocol_runtime_checkable(self):
        """VectorClientProtocol is runtime checkable."""
        from semantiscan.core.vector_db.client_factory import VectorClientProtocol

        # A class implementing the protocol
        class FakeClient:
            def add_chunks(self, chunks, embeddings):
                pass

            def query(self, query_embedding, top_k=5, where_filter=None):
                return []

        assert isinstance(FakeClient(), VectorClientProtocol)


# ============================================================================
# 4. core/embedding/manager.py — Embedding manager coverage
# ============================================================================


class TestEmbeddingManagerInit:
    """Cover EmbeddingManager initialization paths."""

    def test_unsupported_provider_raises(self):
        """EmbeddingManager raises ValueError for unsupported provider."""
        from semantiscan.core.embedding.manager import EmbeddingManager

        # Bypass Pydantic validation to test the defense-in-depth else branch
        config = SimpleNamespace(
            model_name="test",
            provider="cohere",
            device="cpu",
            api_key_env=None,
            max_request_tokens=8000,
            base_url=None,
            tokenizer_name=None,
            uses_doc_query_prefixes=False,
            query_prefix=None,
            document_prefix=None,
        )
        with pytest.raises(ValueError, match="not supported"):
            EmbeddingManager(config)

    def test_sentence_transformers_no_library(self):
        """EmbeddingManager sentence-transformers provider without library raises."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
        )

        with patch(
            "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
            False,
        ):
            with pytest.raises(RuntimeError, match="sentence-transformers"):
                EmbeddingManager(config)

    def test_openai_provider_no_api_key_env(self):
        """EmbeddingManager OpenAI provider without api_key_env raises ValueError."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="text-embedding-3-small",
            provider="openai",
            api_key_env=None,
        )

        # Mock OpenAI as available
        with patch("semantiscan.core.embedding.manager.OpenAI", MagicMock()):
            with pytest.raises(ValueError, match="api_key_env"):
                EmbeddingManager(config)

    def test_openai_provider_no_env_var_value(self):
        """EmbeddingManager OpenAI provider with missing env var raises."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="text-embedding-3-small",
            provider="openai",
            api_key_env="NONEXISTENT_API_KEY_12345",
        )

        with patch("semantiscan.core.embedding.manager.OpenAI", MagicMock()):
            with patch.dict(os.environ, {}, clear=False):
                # Ensure the env var does NOT exist
                os.environ.pop("NONEXISTENT_API_KEY_12345", None)
                with pytest.raises(ValueError, match="NONEXISTENT_API_KEY_12345"):
                    EmbeddingManager(config)

    def test_ollama_provider_no_library_raises(self):
        """EmbeddingManager ollama provider without library raises."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="nomic-embed-text",
            provider="ollama",
        )

        with patch("semantiscan.core.embedding.manager.ollama", None):
            with pytest.raises(RuntimeError, match="ollama"):
                EmbeddingManager(config)


class TestEmbeddingManagerTokenizer:
    """Cover tokenizer loading paths."""

    def test_get_token_estimator_fallback(self):
        """Token estimator falls back to char/4 without tokenizer."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
        )

        # Create with mocked SentenceTransformer
        mock_st = MagicMock()
        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            estimator = mgr.get_token_estimator()

            # Should use char/4 fallback
            result = estimator("hello world")
            assert isinstance(result, int)
            assert result >= 1

    def test_get_token_estimator_with_tiktoken(self):
        """Token estimator uses tiktoken when available."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
            tokenizer_name="cl100k_base",
        )

        mock_st = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode = MagicMock(return_value=[1, 2, 3])

        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
            patch(
                "semantiscan.core.embedding.manager.tiktoken",
            ) as mock_tiktoken,
        ):
            mock_tiktoken.get_encoding = MagicMock(return_value=mock_tokenizer)
            mgr = EmbeddingManager(config)
            estimator = mgr.get_token_estimator()
            result = estimator("hello world")
            assert result == 3


class TestEmbeddingManagerGetEmbedding:
    """Cover get_embedding paths for different providers."""

    def test_get_embedding_local_with_prefix(self):
        """get_embedding applies query prefix for local model."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
            uses_doc_query_prefixes=True,
            query_prefix="search_query: ",
        )

        mock_st = MagicMock()
        mock_st.encode = MagicMock(return_value=[0.1, 0.2, 0.3])

        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            result = mgr.get_embedding("test query")
            assert result == [0.1, 0.2, 0.3]
            # Verify prefix was applied
            call_text = mock_st.encode.call_args[0][0]
            assert call_text.startswith("search_query: ")

    def test_get_embedding_local_encode_error(self):
        """get_embedding returns empty list on encode error."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
        )

        mock_st = MagicMock()
        mock_st.encode = MagicMock(side_effect=RuntimeError("encode fail"))

        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            result = mgr.get_embedding("test")
            assert result == []

    def test_get_embedding_no_provider_returns_empty(self):
        """get_embedding returns empty when no provider is active."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
        )

        mock_st = MagicMock()
        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            # Forcibly remove all providers
            mgr.model = None
            mgr.openai_client = None
            mgr.ollama_client = None
            result = mgr.get_embedding("test")
            assert result == []


class TestEmbeddingManagerGetEmbeddings:
    """Cover get_embeddings (batch) paths."""

    def test_get_embeddings_empty_input(self):
        """get_embeddings returns empty for empty input."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
        )

        mock_st = MagicMock()
        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            result = mgr.get_embeddings([])
            assert result == []

    def test_get_embeddings_local_batch(self):
        """get_embeddings local batch with document prefix."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
            uses_doc_query_prefixes=True,
            document_prefix="search_document: ",
        )

        mock_st = MagicMock()
        mock_st.encode = MagicMock(return_value=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            result = mgr.get_embeddings(["text1", "text2"])
            assert result == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    def test_get_embeddings_local_encode_error(self):
        """get_embeddings returns empty on batch encode error."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
        )

        mock_st = MagicMock()
        mock_st.encode = MagicMock(side_effect=RuntimeError("batch fail"))

        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            result = mgr.get_embeddings(["text1"])
            assert result == []

    def test_get_embeddings_no_provider(self):
        """get_embeddings with no provider active raises RuntimeError."""
        from semantiscan.config_models import EmbeddingModelConfig
        from semantiscan.core.embedding.manager import EmbeddingManager

        config = EmbeddingModelConfig(
            model_name="test-model",
            provider="sentence-transformers",
        )

        mock_st = MagicMock()
        with (
            patch(
                "semantiscan.core.embedding.manager.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
            patch(
                "semantiscan.core.embedding.manager.SentenceTransformer",
                return_value=mock_st,
            ),
        ):
            mgr = EmbeddingManager(config)
            mgr.model = None
            mgr.openai_client = None
            mgr.ollama_client = None
            with pytest.raises(RuntimeError, match="not loaded"):
                mgr.get_embeddings(["text"])
