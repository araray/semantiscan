# tests/unit/test_graph/test_sync_enricher.py
"""
Unit tests for GraphSyncEnricher.

Verifies event-driven synchronization from MetaStore to ArangoDB.

Covers validation checklist items:
    V-VIII-13: process() correctly maps ENTITY_CREATED → upsert_vertex().
    V-VIII-14: process() correctly maps EDGE_ADDED → upsert_edge().
    V-VIII-15: Sync watermark advances (tested via processed_count).

References:
    - Spec §99:   Graph Data Synchronization
    - Spec §99.2: Event-Driven Sync Pipeline
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from semantiscan.graph.sync_enricher import GraphSyncEnricher

# =========================================================================
# Mock ArangoDB adapter
# =========================================================================


class MockArangoAdapter:
    """Mock ArangoDBAdapter for testing sync enricher."""

    def __init__(self) -> None:
        self.upsert_vertex = AsyncMock(return_value="entity-id")
        self.upsert_edge = AsyncMock(return_value="edge-key")
        self.delete_vertex = AsyncMock(return_value=True)


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture
def mock_adapter():
    """Create a mock ArangoDB adapter."""
    return MockArangoAdapter()


@pytest.fixture
def enricher(mock_adapter):
    """Create a GraphSyncEnricher with mock adapter."""
    return GraphSyncEnricher(mock_adapter)


# =========================================================================
# V-VIII-13: ENTITY_CREATED → upsert_vertex
# =========================================================================


class TestEntityCreated:
    """Tests for ENTITY_CREATED event handling."""

    @pytest.mark.asyncio
    async def test_entity_created_calls_upsert_vertex(self, enricher, mock_adapter):
        """V-VIII-13a: ENTITY_CREATED maps to upsert_vertex."""
        event = {
            "event_type": "ENTITY_CREATED",
            "event_id": "evt-001",
            "payload": {
                "entity_id": "fn-uuid",
                "entity_type": "function",
                "natural_key": "auth.py::login",
                "properties": {"lines": 42},
                "namespace": "code",
            },
        }

        result = await enricher.process(event)

        mock_adapter.upsert_vertex.assert_called_once_with(
            entity_id="fn-uuid",
            entity_type="function",
            natural_key="auth.py::login",
            properties={"lines": 42},
            namespace="code",
        )
        assert result["skipped"] is False
        assert "error" not in result

    @pytest.mark.asyncio
    async def test_entity_created_defaults(self, enricher, mock_adapter):
        """V-VIII-13b: Missing fields use defaults."""
        event = {
            "event_type": "ENTITY_CREATED",
            "event_id": "evt-002",
            "payload": {
                "entity_id": "fn-uuid",
            },
        }

        await enricher.process(event)

        mock_adapter.upsert_vertex.assert_called_once_with(
            entity_id="fn-uuid",
            entity_type="unknown",
            natural_key="",
            properties={},
            namespace="default",
        )


# =========================================================================
# V-VIII-13 (variant): ENTITY_UPDATED → upsert_vertex
# =========================================================================


class TestEntityUpdated:
    """Tests for ENTITY_UPDATED event handling."""

    @pytest.mark.asyncio
    async def test_entity_updated_calls_upsert_vertex(self, enricher, mock_adapter):
        """ENTITY_UPDATED also maps to upsert_vertex (merge)."""
        event = {
            "event_type": "ENTITY_UPDATED",
            "event_id": "evt-003",
            "payload": {
                "entity_id": "fn-uuid",
                "entity_type": "function",
                "natural_key": "auth.py::login",
                "properties": {"lines": 50},
            },
        }

        await enricher.process(event)

        mock_adapter.upsert_vertex.assert_called_once()
        call_kwargs = mock_adapter.upsert_vertex.call_args
        assert call_kwargs.kwargs["entity_id"] == "fn-uuid"
        assert call_kwargs.kwargs["properties"] == {"lines": 50}


# =========================================================================
# V-VIII-14: EDGE_ADDED → upsert_edge
# =========================================================================


class TestEdgeAdded:
    """Tests for EDGE_ADDED event handling."""

    @pytest.mark.asyncio
    async def test_edge_added_calls_upsert_edge(self, enricher, mock_adapter):
        """V-VIII-14a: EDGE_ADDED maps to upsert_edge."""
        event = {
            "event_type": "EDGE_ADDED",
            "event_id": "evt-010",
            "payload": {
                "source_entity_id": "fn-a",
                "target_entity_id": "fn-b",
                "rel_type": "CALLS",
                "confidence": 0.95,
                "properties": {"call_count": 3},
                "run_id": "run-42",
            },
        }

        result = await enricher.process(event)

        mock_adapter.upsert_edge.assert_called_once_with(
            source_id="fn-a",
            target_id="fn-b",
            rel_type="CALLS",
            confidence=0.95,
            properties={"call_count": 3},
            run_id="run-42",
        )
        assert result["skipped"] is False

    @pytest.mark.asyncio
    async def test_edge_added_defaults(self, enricher, mock_adapter):
        """V-VIII-14b: Missing fields use defaults."""
        event = {
            "event_type": "EDGE_ADDED",
            "event_id": "evt-011",
            "payload": {
                "source_entity_id": "fn-a",
                "target_entity_id": "fn-b",
            },
        }

        await enricher.process(event)

        mock_adapter.upsert_edge.assert_called_once_with(
            source_id="fn-a",
            target_id="fn-b",
            rel_type="RELATED_TO",
            confidence=1.0,
            properties={},
            run_id=None,
        )


# =========================================================================
# FACT_ADDED → upsert_vertex (property update)
# =========================================================================


class TestFactAdded:
    """Tests for FACT_ADDED event handling."""

    @pytest.mark.asyncio
    async def test_fact_added_updates_vertex(self, enricher, mock_adapter):
        """FACT_ADDED with entity_id updates vertex properties."""
        event = {
            "event_type": "FACT_ADDED",
            "event_id": "evt-020",
            "payload": {
                "entity_id": "fn-uuid",
                "key": "description",
                "value_json": "Authenticates users",
            },
        }

        await enricher.process(event)

        mock_adapter.upsert_vertex.assert_called_once_with(
            entity_id="fn-uuid",
            entity_type="",
            natural_key="",
            properties={"description": "Authenticates users"},
        )

    @pytest.mark.asyncio
    async def test_fact_added_no_entity_id(self, enricher, mock_adapter):
        """FACT_ADDED without entity_id is skipped."""
        event = {
            "event_type": "FACT_ADDED",
            "event_id": "evt-021",
            "payload": {
                "key": "some_key",
                "value_json": "some_value",
            },
        }

        await enricher.process(event)

        mock_adapter.upsert_vertex.assert_not_called()


# =========================================================================
# ENTITY_TOMBSTONED → delete_vertex
# =========================================================================


class TestEntityTombstoned:
    """Tests for ENTITY_TOMBSTONED event handling."""

    @pytest.mark.asyncio
    async def test_tombstone_deletes_vertex(self, enricher, mock_adapter):
        """ENTITY_TOMBSTONED cascades delete to ArangoDB."""
        event = {
            "event_type": "ENTITY_TOMBSTONED",
            "event_id": "evt-030",
            "payload": {
                "entity_id": "fn-dead",
            },
        }

        await enricher.process(event)

        mock_adapter.delete_vertex.assert_called_once_with("fn-dead", cascade_edges=True)

    @pytest.mark.asyncio
    async def test_tombstone_no_entity_id(self, enricher, mock_adapter):
        """ENTITY_TOMBSTONED without entity_id is skipped."""
        event = {
            "event_type": "ENTITY_TOMBSTONED",
            "event_id": "evt-031",
            "payload": {},
        }

        await enricher.process(event)

        mock_adapter.delete_vertex.assert_not_called()


# =========================================================================
# V-VIII-15: Processed count (watermark proxy)
# =========================================================================


class TestProcessedCount:
    """Tests for event counting / watermark tracking."""

    @pytest.mark.asyncio
    async def test_processed_count_increments(self, enricher):
        """V-VIII-15: Processed count advances after each event."""
        assert enricher.processed_count == 0

        await enricher.process(
            {
                "event_type": "ENTITY_CREATED",
                "event_id": "evt-1",
                "payload": {"entity_id": "a", "entity_type": "fn"},
            }
        )
        assert enricher.processed_count == 1

        await enricher.process(
            {
                "event_type": "EDGE_ADDED",
                "event_id": "evt-2",
                "payload": {
                    "source_entity_id": "a",
                    "target_entity_id": "b",
                },
            }
        )
        assert enricher.processed_count == 2

    @pytest.mark.asyncio
    async def test_unknown_event_no_increment(self, enricher):
        """Unknown event types don't increment the count."""
        await enricher.process(
            {
                "event_type": "UNKNOWN_EVENT",
                "event_id": "evt-99",
                "payload": {},
            }
        )
        assert enricher.processed_count == 0


# =========================================================================
# Error handling
# =========================================================================


class TestErrorHandling:
    """Tests for error handling in sync enricher."""

    @pytest.mark.asyncio
    async def test_upsert_error_returns_error_dict(self, mock_adapter):
        """Adapter errors are caught and returned in result dict."""
        mock_adapter.upsert_vertex = AsyncMock(side_effect=Exception("ArangoDB down"))
        enricher = GraphSyncEnricher(mock_adapter)

        result = await enricher.process(
            {
                "event_type": "ENTITY_CREATED",
                "event_id": "evt-fail",
                "payload": {"entity_id": "fn-1"},
            }
        )

        assert "error" in result
        assert "ArangoDB down" in result["error"]

    @pytest.mark.asyncio
    async def test_error_does_not_increment_count(self, mock_adapter):
        """Failed events don't increment processed_count."""
        mock_adapter.upsert_vertex = AsyncMock(side_effect=Exception("fail"))
        enricher = GraphSyncEnricher(mock_adapter)

        await enricher.process(
            {
                "event_type": "ENTITY_CREATED",
                "event_id": "evt-fail",
                "payload": {"entity_id": "fn-1"},
            }
        )

        assert enricher.processed_count == 0


# =========================================================================
# Enricher protocol attributes
# =========================================================================


class TestEnricherProtocol:
    """Verify enricher protocol compliance."""

    def test_name(self, enricher):
        """Enricher has standard name."""
        assert enricher.name == "graph_sync"

    def test_description(self, enricher):
        """Enricher has description."""
        assert "Synchronize" in enricher.description
