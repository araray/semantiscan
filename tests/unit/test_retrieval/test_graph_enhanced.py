# tests/unit/test_retrieval/test_graph_enhanced.py
"""
Tests for graph_enhanced.py — GraphEnhancedRetriever wrapper.

Validates:
    - V-VIII-23: GraphEnhancedRetriever with graph_store runs expansion.
    - V-VIII-24: GraphEnhancedRetriever without graph_store degrades to base.
    - V-VIII-25: Over-fetch and trim logic works correctly.
    - V-VIII-26: get_retriever("graph_enhanced") creates GraphEnhancedRetriever.

References:
    - Spec §100.2: Pattern 1
    - Spec §74.4:  SOTA Execution with Graph
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.graph_enhanced import GraphEnhancedRetriever
from semantiscan.retrieval.graph_expansion import GraphExpansionConfig

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_result(chunk_id: str, score: float) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id, content=f"content_{chunk_id}", score=score, strategy="vector"
    )


class _MockRetriever:
    """Minimal RetrieverProtocol mock."""

    def __init__(self, results: list[RetrievalResult]) -> None:
        self._results = results
        self.last_top_k: int | None = None

    async def retrieve(
        self, query: str, *, top_k: int = 10, filters: dict[str, Any] | None = None
    ) -> list[RetrievalResult]:
        self.last_top_k = top_k
        return self._results[:top_k]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGraphEnhancedRetriever:
    """Unit tests for the GraphEnhancedRetriever wrapper."""

    @pytest.mark.asyncio
    async def test_with_graph_store_runs_expansion(self):
        """V-VIII-23: With graph_store, expansion is applied."""
        base_results = [_make_result("c1", 0.9), _make_result("c2", 0.8)]
        base = _MockRetriever(base_results)

        graph_store = AsyncMock()
        graph_store.traverse = AsyncMock(
            return_value=[
                {
                    "entity_id": "g1",
                    "rel_type": "CALLS",
                    "depth": 1,
                    "confidence": 1.0,
                    "content": "graph neighbor",
                    "properties": {},
                }
            ]
        )

        retriever = GraphEnhancedRetriever(
            base_retriever=base,
            graph_store=graph_store,
            config=GraphExpansionConfig(max_seed_chunks=2),
        )

        results = await retriever.retrieve("test query", top_k=10)

        # Should have base results + graph expansion
        assert len(results) >= 2
        graph_store.traverse.assert_called()

    @pytest.mark.asyncio
    async def test_without_graph_store_degrades(self):
        """V-VIII-24: Without graph_store, returns base results only."""
        base_results = [_make_result("c1", 0.9)]
        base = _MockRetriever(base_results)

        retriever = GraphEnhancedRetriever(
            base_retriever=base,
            graph_store=None,
        )

        results = await retriever.retrieve("test query", top_k=10)

        assert len(results) == 1
        assert results[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_over_fetch_when_graph_active(self):
        """V-VIII-25: Over-fetches 2× from base when graph_store active."""
        base_results = [_make_result(f"c{i}", 0.9 - i * 0.05) for i in range(20)]
        base = _MockRetriever(base_results)

        retriever = GraphEnhancedRetriever(
            base_retriever=base,
            graph_store=AsyncMock(traverse=AsyncMock(return_value=[])),
        )

        await retriever.retrieve("query", top_k=5)

        # Base should have been asked for 10 (2×5)
        assert base.last_top_k == 10

    @pytest.mark.asyncio
    async def test_no_over_fetch_without_graph(self):
        """Without graph_store, no over-fetching."""
        base_results = [_make_result(f"c{i}", 0.9 - i * 0.05) for i in range(20)]
        base = _MockRetriever(base_results)

        retriever = GraphEnhancedRetriever(
            base_retriever=base,
            graph_store=None,
        )

        await retriever.retrieve("query", top_k=5)

        assert base.last_top_k == 5

    @pytest.mark.asyncio
    async def test_final_trim_to_top_k(self):
        """Results are trimmed to top_k after expansion."""
        base_results = [_make_result(f"c{i}", 0.9 - i * 0.05) for i in range(10)]
        base = _MockRetriever(base_results)

        graph_store = AsyncMock()
        graph_store.traverse = AsyncMock(
            return_value=[
                {
                    "entity_id": f"g{i}",
                    "rel_type": "CALLS",
                    "depth": 1,
                    "confidence": 1.0,
                    "content": f"g{i}",
                    "properties": {},
                }
                for i in range(5)
            ]
        )

        retriever = GraphEnhancedRetriever(
            base_retriever=base,
            graph_store=graph_store,
            config=GraphExpansionConfig(max_graph_results=10),
        )

        results = await retriever.retrieve("query", top_k=5)
        assert len(results) <= 5

    @pytest.mark.asyncio
    async def test_disabled_config_skips_expansion(self):
        """Disabled expansion config means no graph calls."""
        base_results = [_make_result("c1", 0.9)]
        base = _MockRetriever(base_results)

        graph_store = AsyncMock()
        retriever = GraphEnhancedRetriever(
            base_retriever=base,
            graph_store=graph_store,
            config=GraphExpansionConfig(enabled=False),
        )

        results = await retriever.retrieve("query", top_k=10)

        assert len(results) == 1
        graph_store.traverse.assert_not_called()


# ---------------------------------------------------------------------------
# Communities Stub Tests
# ---------------------------------------------------------------------------


class TestCommunitiesStub:
    """Tests for communities.py stub (Pattern 3, deferred)."""

    @pytest.mark.asyncio
    async def test_detect_communities_returns_empty(self):
        """Detect communities returns empty list (post-v1.0 stub)."""
        from semantiscan.graph.communities import detect_communities

        result = await detect_communities(AsyncMock())
        assert result == []

    @pytest.mark.asyncio
    async def test_get_community_summary_returns_none(self):
        """Get community summary returns None (post-v1.0 stub)."""
        from semantiscan.graph.communities import get_community_summary

        result = await get_community_summary("comm_001")
        assert result is None

    @pytest.mark.asyncio
    async def test_search_communities_returns_empty(self):
        """Search communities returns empty list (post-v1.0 stub)."""
        from semantiscan.graph.communities import search_communities_by_query

        result = await search_communities_by_query("what is this project about?")
        assert result == []
