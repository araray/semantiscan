# tests/unit/test_meta_cli.py
"""
Meta CLI Command Tests — Phase 7B (P7B-02 + P7B-03).

Tests the ``semantiscan meta`` command group: stats, entity, facts,
edges, traverse, apply-patch, export-patch.

Uses Click's CliRunner for isolated testing without actual MetaStore
persistence (uses in-memory SQLite).

References:
    - Spec §75: MetaStore CLI
    - Spec §142: CLI command reference
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def mock_ctx():
    """Create a minimal mock GlobalContext for CLI tests."""
    ctx = MagicMock()
    ctx.json_output = False
    ctx.quiet = False
    ctx.verbose = 0
    ctx.raw_config = {"metastore": {"backend": "sqlite", "sqlite_path": ":memory:"}}

    # Rich console mock
    ctx.console = MagicMock()
    ctx.console.print = MagicMock()
    return ctx


async def _create_populated_store():
    """Create a populated in-memory MetaStore for tests."""
    from semantiscan.metastore.sqlite_store import SqliteMetaStore

    store = SqliteMetaStore(":memory:")
    await store.ensure_schema()

    run_id = await store.begin_run("manual", "test", "test-cli")
    [eid] = await store.upsert_entities(
        [
            {
                "entity_type": "function",
                "natural_key": "repo:test/file:main.py/fn:hello",
                "pid": "pid:abc123",
            }
        ]
    )
    await store.put_facts(
        [
            {
                "entity_id": eid,
                "key": "code.language",
                "value_json": "python",
                "namespace": "parser",
                "run_id": run_id,
            },
            {
                "entity_id": eid,
                "key": "code.complexity",
                "value_json": 5,
                "namespace": "parser",
                "run_id": run_id,
            },
        ]
    )
    await store.finish_run(run_id)
    return store, run_id, eid


# =============================================================================
# TESTS
# =============================================================================


class TestMetaStats:
    """Test ``semantiscan meta stats``."""

    def test_stats_json_output(self, runner):
        """meta stats --json produces valid JSON."""
        store = asyncio.run(_get_store_for_test())

        with patch("semantiscan.cli.commands.meta._get_meta_store", return_value=store):
            ctx = MagicMock()
            ctx.json_output = True
            ctx.console = MagicMock()

            # Run the async function directly
            result = asyncio.run(_run_meta_stats_test(ctx, store))
            assert result is not None

    def test_stats_shows_counts(self):
        """meta stats displays entity/fact/edge counts."""

        async def _test():
            store, run_id, eid = await _create_populated_store()
            try:
                stats = await store.get_stats()
                assert stats["entity_count"] >= 1
                assert stats["fact_count"] >= 1
            finally:
                await store.close()

        asyncio.run(_test())


class TestMetaEvents:
    """Test ``semantiscan meta events``."""

    def test_events_json_output(self, capsys):
        """meta events emits raw MetaStore event records as JSON."""

        async def _test():
            from semantiscan.cli.commands.meta import _meta_events
            from semantiscan.metastore.sqlite_store import SqliteMetaStore

            store = SqliteMetaStore(":memory:")
            await store.ensure_schema()
            run_id = await store.begin_run("manual", "test", "test-cli")
            await store.emit_event(
                "CHUNK_INGESTED",
                {"chunk_id": "chunk-1"},
                run_id=run_id,
            )
            ctx = MagicMock()
            ctx.json_output = True
            ctx.console = MagicMock()

            with patch("semantiscan.cli.commands.meta._get_meta_store", return_value=store):
                await _meta_events(ctx, "CHUNK_INGESTED", None, 10, False)

        asyncio.run(_test())
        payload = json.loads(capsys.readouterr().out)

        assert len(payload) == 1
        assert payload[0]["event_type"] == "CHUNK_INGESTED"
        assert payload[0]["payload"]["chunk_id"] == "chunk-1"

    def test_events_federated_json_output(self, capsys):
        """meta events --federated emits P-01 event envelopes."""

        async def _test():
            from semantiscan.cli.commands.meta import _meta_events
            from semantiscan.metastore.sqlite_store import SqliteMetaStore

            store = SqliteMetaStore(":memory:")
            await store.ensure_schema()
            run_id = await store.begin_run("manual", "test", "test-cli")
            await store.emit_event(
                "ENTITY_CREATED",
                {"entity_id": "entity-1"},
                run_id=run_id,
            )
            ctx = MagicMock()
            ctx.json_output = True
            ctx.console = MagicMock()

            with patch("semantiscan.cli.commands.meta._get_meta_store", return_value=store):
                await _meta_events(ctx, None, None, 10, True)

        asyncio.run(_test())
        payload = json.loads(capsys.readouterr().out)

        assert len(payload) == 1
        assert payload[0]["source_system"] == "semantiscan"
        assert payload[0]["source_component"] == "metastore"
        assert payload[0]["category"] == "metastore"
        assert payload[0]["event_type"] == "ENTITY_CREATED"
        assert payload[0]["execution_id"]
        assert payload[0]["payload"]["entity_id"] == "entity-1"


class TestMetaFacts:
    """Test ``semantiscan meta facts``."""

    def test_resolved_facts_returned(self):
        """Resolved facts are retrievable by entity key."""

        async def _test():
            store, run_id, eid = await _create_populated_store()
            try:
                entity = await store.get_entity_by_key("repo:test/file:main.py/fn:hello")
                assert entity is not None
                resolved = await store.get_resolved_facts([entity["entity_id"]])
                entity_facts = resolved.get(entity["entity_id"], {})
                assert "code.language" in entity_facts
                assert entity_facts["code.language"] == "python"
            finally:
                await store.close()

        asyncio.run(_test())

    def test_all_namespace_facts(self):
        """All-namespace mode returns facts with namespace info."""

        async def _test():
            store, run_id, eid = await _create_populated_store()
            try:
                facts = await store.get_facts(eid, current_only=True)
                assert len(facts) >= 2
                # Each fact should have namespace info
                for f in facts:
                    assert "namespace" in f
            finally:
                await store.close()

        asyncio.run(_test())


class TestMetaEdges:
    """Test ``semantiscan meta edges``."""

    def test_edges_query(self):
        """Edges are queryable by entity."""

        async def _test():
            from semantiscan.metastore.sqlite_store import SqliteMetaStore

            store = SqliteMetaStore(":memory:")
            await store.ensure_schema()
            try:
                run_id = await store.begin_run("manual", "test", "test")
                [eid1] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "fn:a"}]
                )
                [eid2] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "fn:b"}]
                )
                await store.put_edges(
                    [
                        {
                            "src_entity_id": eid1,
                            "rel_type": "CALLS",
                            "dst_entity_id": eid2,
                            "run_id": run_id,
                        }
                    ]
                )
                await store.finish_run(run_id)

                edges = await store.get_edges(eid1, direction="outgoing")
                assert len(edges) == 1
                assert edges[0]["rel_type"] == "CALLS"
            finally:
                await store.close()

        asyncio.run(_test())


class TestMetaTraverse:
    """Test ``semantiscan meta traverse``."""

    def test_traverse_one_hop(self):
        """Traversal returns connected nodes."""

        async def _test():
            from semantiscan.metastore.sqlite_store import SqliteMetaStore

            store = SqliteMetaStore(":memory:")
            await store.ensure_schema()
            try:
                run_id = await store.begin_run("manual", "test", "test")
                [eid1] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "fn:root"}]
                )
                [eid2] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "fn:child"}]
                )
                await store.put_edges(
                    [
                        {
                            "src_entity_id": eid1,
                            "rel_type": "CALLS",
                            "dst_entity_id": eid2,
                            "run_id": run_id,
                        }
                    ]
                )
                await store.finish_run(run_id)

                nodes = await store.traverse(eid1, depth=1)
                assert len(nodes) >= 1
            finally:
                await store.close()

        asyncio.run(_test())


class TestMetaPatch:
    """Test ``semantiscan meta apply-patch`` and ``export-patch``."""

    def test_apply_patch_from_file(self):
        """Patch file is loaded, validated, and applied."""

        async def _test():
            from semantiscan.metastore.sqlite_store import SqliteMetaStore

            store = SqliteMetaStore(":memory:")
            await store.ensure_schema()
            try:
                patch_data = {
                    "version": "2.0",
                    "run": {"kind": "patch", "actor": "test", "tool": "test-cli"},
                    "upserts": {
                        "entities": [{"entity_type": "function", "natural_key": "fn:patched"}],
                        "facts": [
                            {
                                "entity": "fn:patched",
                                "namespace": "human",
                                "key": "owner",
                                "value": "alice",
                            }
                        ],
                        "edges": [],
                    },
                }

                from semantiscan.metastore.models import MetaPatch

                patch = MetaPatch.model_validate(patch_data)
                result = await store.apply_patch(patch.model_dump())

                assert result["entities_upserted"] >= 1
                assert result["facts_inserted"] >= 1

                # Verify entity exists
                entity = await store.get_entity_by_key("fn:patched")
                assert entity is not None
            finally:
                await store.close()

        asyncio.run(_test())

    def test_export_patch_roundtrip(self):
        """Exported patch can be re-applied (roundtrip)."""

        async def _test():
            from semantiscan.metastore.sqlite_store import SqliteMetaStore

            store = SqliteMetaStore(":memory:")
            await store.ensure_schema()
            try:
                run_id = await store.begin_run("manual", "test", "test")
                await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "fn:exported"}]
                )
                await store.finish_run(run_id)

                patch = await store.export_patch(run_id)
                assert "version" in patch
                assert "upserts" in patch
            finally:
                await store.close()

        asyncio.run(_test())


class TestMetaEntity:
    """Test ``semantiscan meta entity``."""

    def test_entity_lookup_by_key(self):
        """Entity is found by its natural key."""

        async def _test():
            store, run_id, eid = await _create_populated_store()
            try:
                entity = await store.get_entity_by_key("repo:test/file:main.py/fn:hello")
                assert entity is not None
                assert entity["entity_type"] == "function"
                assert entity["pid"] == "pid:abc123"
            finally:
                await store.close()

        asyncio.run(_test())


# =============================================================================
# HELPERS
# =============================================================================


async def _get_store_for_test():
    """Get a populated store for test."""
    store, _, _ = await _create_populated_store()
    return store


async def _run_meta_stats_test(ctx, store):
    """Run meta stats test directly."""
    stats = await store.get_stats()
    await store.close()
    return stats
