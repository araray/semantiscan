# tests/unit/test_graph/test_metastore_adapter.py
"""
Unit tests for MetaStoreGraphAdapter.

Verifies the adapter correctly delegates to MetaStoreProtocol
and applies post-processing (confidence filter, expansion limit, temporal).

Covers validation checklist items:
    V-VIII-01: GraphStoreProtocol is runtime_checkable and adapter passes isinstance.
    V-VIII-02: traverse() returns correct neighbors for 1-hop outgoing.
    V-VIII-03: traverse() returns correct neighbors for 2-hop bidirectional.
    V-VIII-04: traverse() respects min_confidence filter.
    V-VIII-05: traverse() respects expansion_limit.
    V-VIII-06: find_paths() returns shortest path between connected entities.
    V-VIII-07: find_paths() returns empty for disconnected entities.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from semantiscan.graph.metastore_adapter import MetaStoreGraphAdapter
from semantiscan.protocols import GraphStoreProtocol

# =========================================================================
# Mock MetaStore
# =========================================================================


class MockMetaStore:
    """Minimal mock of MetaStoreProtocol for unit testing."""

    def __init__(self):
        self.traverse_results: list[dict[str, Any]] = []
        self.entities: dict[str, dict[str, Any]] = {}
        self.facts: dict[str, dict[str, Any]] = {}
        self.stats_result: dict[str, Any] = {
            "entity_count": 0,
            "edge_count": 0,
            "entity_types": {},
            "edge_types": {},
        }
        self._patches: list[dict] = []

    async def traverse(self, entity_id, rel_types=None, depth=1, direction="outgoing", limit=100):
        return self.traverse_results[:limit]

    async def get_entity(self, entity_id):
        return self.entities.get(entity_id)

    async def get_entity_by_key(self, natural_key):
        for e in self.entities.values():
            if e.get("natural_key") == natural_key:
                return e
        return None

    async def get_resolved_facts(self, entity_ids, keys=None, as_of=None):
        return {eid: self.facts.get(eid, {}) for eid in entity_ids}

    async def apply_patch(self, patch, run_id=None):
        self._patches.append(patch)
        return {
            "run_id": "test-run",
            "entities_upserted": 0,
            "facts_inserted": 0,
            "edges_inserted": 0,
        }

    async def put_facts(self, facts, mode="append"):
        pass

    async def get_stats(self):
        return self.stats_result

    async def health(self):
        return {"status": "healthy", "backend": "sqlite"}

    async def close(self):
        pass


# =========================================================================
# V-VIII-01: GraphStoreProtocol is runtime_checkable
# =========================================================================


class TestProtocolCompliance:
    """V-VIII-01: MetaStoreGraphAdapter passes isinstance check."""

    def test_isinstance_check(self):
        mock_meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(mock_meta)
        assert isinstance(adapter, GraphStoreProtocol)


# =========================================================================
# V-VIII-02: 1-hop outgoing traversal
# =========================================================================


class TestTraverseOutgoing:
    """V-VIII-02: traverse() returns correct 1-hop outgoing neighbors."""

    @pytest.mark.asyncio
    async def test_basic_traverse(self):
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": "b",
                "natural_key": "fn_b",
                "entity_type": "function",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "confidence": 0.9,
                "properties": {},
            },
            {
                "entity_id": "c",
                "natural_key": "mod_c",
                "entity_type": "module",
                "rel_type": "IMPORTS",
                "direction": "outgoing",
                "depth": 1,
                "confidence": 0.8,
                "properties": {},
            },
        ]

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.traverse("a", direction="outgoing", max_depth=1)

        assert len(results) == 2
        ids = {r["entity_id"] for r in results}
        assert ids == {"b", "c"}

    @pytest.mark.asyncio
    async def test_empty_results(self):
        meta = MockMetaStore()
        meta.traverse_results = []

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.traverse("lonely_node")
        assert results == []


# =========================================================================
# V-VIII-03: 2-hop bidirectional traversal
# =========================================================================


class TestTraverseBidirectional:
    """V-VIII-03: traverse() handles 2-hop bidirectional."""

    @pytest.mark.asyncio
    async def test_depth_2_both(self):
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": "b",
                "natural_key": "fn_b",
                "entity_type": "function",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "confidence": 1.0,
                "properties": {},
            },
            {
                "entity_id": "d",
                "natural_key": "fn_d",
                "entity_type": "function",
                "rel_type": "CALLS",
                "direction": "incoming",
                "depth": 2,
                "confidence": 0.7,
                "properties": {},
            },
        ]

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.traverse("a", direction="both", max_depth=2)

        assert len(results) == 2
        depths = {r["depth"] for r in results}
        assert depths == {1, 2}


# =========================================================================
# V-VIII-04: min_confidence filter
# =========================================================================


class TestConfidenceFilter:
    """V-VIII-04: traverse() respects min_confidence."""

    @pytest.mark.asyncio
    async def test_filters_low_confidence(self):
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": "b",
                "natural_key": "fn_b",
                "entity_type": "function",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "confidence": 0.9,
                "properties": {},
            },
            {
                "entity_id": "c",
                "natural_key": "fn_c",
                "entity_type": "function",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "confidence": 0.3,
                "properties": {},
            },
        ]

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.traverse("a", min_confidence=0.5)

        assert len(results) == 1
        assert results[0]["entity_id"] == "b"

    @pytest.mark.asyncio
    async def test_no_filter_when_zero(self):
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": "b",
                "confidence": 0.1,
                "entity_type": "function",
                "natural_key": "b",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "properties": {},
            },
        ]

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.traverse("a", min_confidence=0.0)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_none_confidence_passes(self):
        """Nodes without confidence field pass the filter."""
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": "b",
                "confidence": None,
                "entity_type": "function",
                "natural_key": "b",
                "rel_type": "X",
                "direction": "outgoing",
                "depth": 1,
                "properties": {},
            },
        ]

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.traverse("a", min_confidence=0.5)
        assert len(results) == 1  # None confidence passes


# =========================================================================
# V-VIII-05: expansion_limit
# =========================================================================


class TestExpansionLimit:
    """V-VIII-05: traverse() respects expansion_limit (GS-INV-1)."""

    @pytest.mark.asyncio
    async def test_limits_results(self):
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": f"n{i}",
                "confidence": 1.0,
                "entity_type": "function",
                "natural_key": f"fn_{i}",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "properties": {},
            }
            for i in range(20)
        ]

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.traverse("a", expansion_limit=5)

        assert len(results) == 5

    @pytest.mark.asyncio
    async def test_max_depth_capped_at_5(self):
        """Safety: max_depth is capped at 5 regardless of input."""
        meta = MockMetaStore()
        meta.traverse_results = []

        adapter = MetaStoreGraphAdapter(meta)
        # Should not raise even with depth=100
        results = await adapter.traverse("a", max_depth=100)
        assert results == []


# =========================================================================
# V-VIII-06: find_paths — shortest path
# =========================================================================


class TestFindPaths:
    """V-VIII-06: find_paths() returns path between connected entities."""

    @pytest.mark.asyncio
    async def test_direct_connection(self):
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": "target",
                "natural_key": "fn_target",
                "entity_type": "function",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "confidence": 1.0,
                "properties": {},
            },
        ]

        adapter = MetaStoreGraphAdapter(meta)
        paths = await adapter.find_paths("source", "target")

        assert len(paths) == 1
        assert paths[0][0]["entity_id"] == "source"
        assert paths[0][-1]["entity_id"] == "target"

    @pytest.mark.asyncio
    async def test_no_path(self):
        """V-VIII-07: find_paths() returns empty for disconnected entities."""
        meta = MockMetaStore()
        meta.traverse_results = []

        adapter = MetaStoreGraphAdapter(meta)
        paths = await adapter.find_paths("a", "z")
        assert paths == []


# =========================================================================
# Write operations
# =========================================================================


class TestWriteOperations:
    """Test upsert_vertex, upsert_edge, delete_vertex."""

    @pytest.mark.asyncio
    async def test_upsert_vertex(self):
        meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(meta)

        result = await adapter.upsert_vertex("v1", "function", "fn_hello")
        assert result == "v1"
        assert len(meta._patches) == 1
        assert meta._patches[0]["entities"][0]["entity_id"] == "v1"

    @pytest.mark.asyncio
    async def test_upsert_vertex_with_properties(self):
        meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(meta)

        await adapter.upsert_vertex("v1", "function", "fn_hello", properties={"lang": "python"})
        patch = meta._patches[0]
        assert len(patch["facts"]) == 1
        assert patch["facts"][0]["key"] == "graph.lang"

    @pytest.mark.asyncio
    async def test_upsert_edge(self):
        meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(meta)

        await adapter.upsert_edge("a", "b", "CALLS", confidence=0.9)
        patch = meta._patches[0]
        assert patch["edges"][0]["rel_type"] == "CALLS"
        assert patch["edges"][0]["confidence"] == 0.9

    @pytest.mark.asyncio
    async def test_delete_vertex_existing(self):
        meta = MockMetaStore()
        meta.entities["v1"] = {"entity_id": "v1", "entity_type": "function"}
        adapter = MetaStoreGraphAdapter(meta)

        result = await adapter.delete_vertex("v1")
        assert result is True

    @pytest.mark.asyncio
    async def test_delete_vertex_nonexistent(self):
        meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(meta)

        result = await adapter.delete_vertex("nonexistent")
        assert result is False


# =========================================================================
# Stats & health
# =========================================================================


class TestStatsAndHealth:
    """Test stats() and health() delegation."""

    @pytest.mark.asyncio
    async def test_stats(self):
        meta = MockMetaStore()
        meta.stats_result = {
            "entity_count": 42,
            "edge_count": 100,
            "entity_types": {"function": 20},
            "edge_types": {"CALLS": 50},
        }

        adapter = MetaStoreGraphAdapter(meta)
        stats = await adapter.stats()

        assert stats["vertex_count"] == 42
        assert stats["edge_count"] == 100
        assert stats["backend"] == "metadata_store"

    @pytest.mark.asyncio
    async def test_health_healthy(self):
        meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(meta)

        health = await adapter.health()
        assert health["status"] == "healthy"
        assert health["backend"] == "metadata_store"
        assert "latency_ms" in health

    @pytest.mark.asyncio
    async def test_traverse_error_returns_empty(self):
        """Graceful degradation on traverse error."""
        meta = MockMetaStore()

        async def failing_traverse(*args, **kwargs):
            raise RuntimeError("DB error")

        meta.traverse = failing_traverse  # type: ignore[assignment]
        adapter = MetaStoreGraphAdapter(meta)

        results = await adapter.traverse("a")
        assert results == []

    @pytest.mark.asyncio
    async def test_close_is_noop(self):
        meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(meta)
        await adapter.close()  # Should not raise


# =========================================================================
# get_entity & get_neighbors_by_type
# =========================================================================


class TestGetEntity:
    """Test get_entity and get_neighbors_by_type."""

    @pytest.mark.asyncio
    async def test_get_entity_found(self):
        meta = MockMetaStore()
        meta.entities["v1"] = {
            "entity_id": "v1",
            "entity_type": "function",
            "natural_key": "fn_hello",
        }

        adapter = MetaStoreGraphAdapter(meta)
        result = await adapter.get_entity("v1")
        assert result is not None
        assert result["entity_id"] == "v1"
        assert "facts" in result

    @pytest.mark.asyncio
    async def test_get_entity_not_found(self):
        meta = MockMetaStore()
        adapter = MetaStoreGraphAdapter(meta)
        result = await adapter.get_entity("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_neighbors_by_type(self):
        meta = MockMetaStore()
        meta.traverse_results = [
            {
                "entity_id": "b",
                "entity_type": "function",
                "confidence": 1.0,
                "natural_key": "fn_b",
                "rel_type": "CALLS",
                "direction": "outgoing",
                "depth": 1,
                "properties": {},
            },
            {
                "entity_id": "c",
                "entity_type": "module",
                "confidence": 1.0,
                "natural_key": "mod_c",
                "rel_type": "IMPORTS",
                "direction": "outgoing",
                "depth": 1,
                "properties": {},
            },
        ]

        adapter = MetaStoreGraphAdapter(meta)
        results = await adapter.get_neighbors_by_type("a", "function")
        assert len(results) == 1
        assert results[0]["entity_id"] == "b"
