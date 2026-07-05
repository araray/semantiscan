# tests/unit/test_retrieval/test_graph_fusion.py
"""
Tests for graph_fusion.py — Pattern 2: Parallel Pipeline Fusion.

Validates:
    - V-VIII-16: parallel_graph_fusion returns vector_results when graph_store is None.
    - V-VIII-17: parallel_graph_fusion returns vector_results when seed_entity_ids is empty.
    - V-VIII-18: Parallel fusion merges vector and graph results via RRF.
    - V-VIII-19: Graph traversal failures are caught; surviving results still fused.
    - V-VIII-20: max_results limit is respected.
    - V-VIII-21: Temporal as_of is forwarded to graph_store.traverse().
    - V-VIII-22: Graph weight < vector weight produces lower graph scores.

References:
    - Spec §100.3: Pattern 2 — Parallel Pipeline Fusion
    - Spec §33:    Reciprocal Rank Fusion
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.graph_fusion import parallel_graph_fusion

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_result(
    chunk_id: str, score: float, content: str = "text", **meta: Any
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        content=content,
        score=score,
        metadata=meta,
        strategy="vector",
    )


def _make_graph_store(
    neighbors: list[dict[str, Any]] | None = None,
    error: Exception | None = None,
) -> AsyncMock:
    store = AsyncMock()
    if error:
        store.traverse = AsyncMock(side_effect=error)
    else:
        store.traverse = AsyncMock(return_value=neighbors or [])
    return store


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestParallelGraphFusion:
    """Unit tests for parallel_graph_fusion (Pattern 2)."""

    @pytest.mark.asyncio
    async def test_no_graph_store_returns_vector(self):
        """V-VIII-16: None graph_store returns vector_results capped to max_results."""
        vectors = [_make_result(f"v{i}", 0.9 - i * 0.1) for i in range(5)]

        result = await parallel_graph_fusion(
            "test query",
            vector_results=vectors,
            graph_store=None,
            seed_entity_ids=["e1"],
        )
        assert len(result) == 5
        assert all(r.chunk_id.startswith("v") for r in result)

    @pytest.mark.asyncio
    async def test_empty_seeds_returns_vector(self):
        """V-VIII-17: Empty seed_entity_ids returns vector_results."""
        vectors = [_make_result("v1", 0.9)]

        result = await parallel_graph_fusion(
            "test query",
            vector_results=vectors,
            graph_store=_make_graph_store(),
            seed_entity_ids=[],
        )
        assert result == vectors

    @pytest.mark.asyncio
    async def test_basic_fusion(self):
        """V-VIII-18: Merges vector and graph results via RRF."""
        vectors = [
            _make_result("shared", 0.9, content="from vector"),
            _make_result("v1", 0.8),
        ]
        graph_neighbors = [
            {
                "entity_id": "shared",
                "content": "from graph too",
                "rel_type": "CALLS",
                "depth": 1,
            },
            {
                "entity_id": "g1",
                "content": "graph only",
                "rel_type": "DEFINES",
                "depth": 1,
            },
        ]
        graph_store = _make_graph_store(graph_neighbors)

        result = await parallel_graph_fusion(
            "what calls login?",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["seed1"],
        )

        chunk_ids = [r.chunk_id for r in result]
        # "shared" should appear (boosted by both pipelines)
        assert "shared" in chunk_ids
        # All unique chunks should be present
        assert len(set(chunk_ids)) == len(chunk_ids)
        # Fused results should have the parallel_fusion strategy
        assert all(r.strategy == "parallel_fusion" for r in result)

    @pytest.mark.asyncio
    async def test_shared_chunk_boosted(self):
        """Chunks appearing in both pipelines get higher RRF score."""
        vectors = [
            _make_result("shared", 0.9),
            _make_result("v_only", 0.8),
        ]
        graph_neighbors = [
            {"entity_id": "shared", "content": "in both", "rel_type": "CALLS", "depth": 1},
            {"entity_id": "g_only", "content": "graph", "rel_type": "DEFINES", "depth": 1},
        ]
        graph_store = _make_graph_store(graph_neighbors)

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
        )

        # "shared" should be ranked first (highest combined score)
        assert result[0].chunk_id == "shared"
        assert result[0].metadata["source"] == "hybrid"
        assert result[0].metadata["fusion_sources"] == ["vector", "graph"]

    @pytest.mark.asyncio
    async def test_graph_entity_alias_boosts_vector_chunk(self):
        """Graph entity IDs matching vector metadata fuse onto the vector chunk ID."""
        vectors = [
            _make_result(
                "chunk-login",
                0.9,
                content="vector login chunk",
                entity_id="fn-login",
            ),
            _make_result("v_only", 0.8),
        ]
        graph_neighbors = [
            {
                "entity_id": "fn-login",
                "content": "graph login entity",
                "rel_type": "CALLS",
                "depth": 1,
                "entity_type": "function",
                "natural_key": "repo:app/fn:login",
            },
            {
                "entity_id": "graph-only",
                "content": "graph only",
                "rel_type": "DEFINES",
                "depth": 1,
                "entity_type": "function",
            },
        ]
        graph_store = _make_graph_store(graph_neighbors)

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
        )

        chunk_ids = [r.chunk_id for r in result]
        assert "chunk-login" in chunk_ids
        assert "fn-login" not in chunk_ids
        fused = next(r for r in result if r.chunk_id == "chunk-login")
        assert fused.content == "vector login chunk"
        assert fused.metadata["source"] == "hybrid"
        assert fused.metadata["fusion_sources"] == ["vector", "graph"]
        assert fused.metadata["graph_entity_id"] == "fn-login"
        assert fused.metadata["graph_rel_types"] == ["CALLS"]

        graph_only = next(r for r in result if r.chunk_id == "graph-only")
        assert graph_only.metadata["source"] == "graph"
        assert graph_only.metadata["fusion_sources"] == ["graph"]

    @pytest.mark.asyncio
    async def test_traversal_failure_graceful(self):
        """V-VIII-19: Graph traversal failures don't break fusion."""
        vectors = [_make_result("v1", 0.9)]
        graph_store = _make_graph_store(error=RuntimeError("ArangoDB down"))

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
        )

        # Should return vector results unchanged
        assert len(result) == 1
        assert result[0].chunk_id == "v1"

    @pytest.mark.asyncio
    async def test_max_results_limit(self):
        """V-VIII-20: Output capped at max_results."""
        vectors = [_make_result(f"v{i}", 0.9 - i * 0.05) for i in range(10)]
        graph_neighbors = [
            {"entity_id": f"g{i}", "content": f"graph{i}", "rel_type": "CALLS", "depth": 1}
            for i in range(10)
        ]
        graph_store = _make_graph_store(graph_neighbors)

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
            max_results=5,
        )

        assert len(result) <= 5

    @pytest.mark.asyncio
    async def test_as_of_forwarded(self):
        """V-VIII-21: as_of parameter forwarded to traverse."""
        vectors = [_make_result("v1", 0.9)]
        graph_store = _make_graph_store([])

        await parallel_graph_fusion(
            "query before migration",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
            as_of="2025-01-01T00:00:00Z",
        )

        graph_store.traverse.assert_called_once()
        call_kwargs = graph_store.traverse.call_args.kwargs
        assert call_kwargs.get("as_of") == "2025-01-01T00:00:00Z"

    @pytest.mark.asyncio
    async def test_weights_affect_ranking(self):
        """V-VIII-22: Graph weight < vector weight biases toward vector results."""
        vectors = [_make_result("v1", 0.9)]
        graph_neighbors = [{"entity_id": "g1", "content": "graph", "rel_type": "CALLS", "depth": 1}]
        graph_store = _make_graph_store(graph_neighbors)

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
            vector_weight=1.0,
            graph_weight=0.1,  # Very low graph weight
        )

        # With such low graph weight, vector result should rank first
        assert result[0].chunk_id == "v1"

    @pytest.mark.asyncio
    async def test_multiple_seeds(self):
        """Multiple seed entities produce combined graph results."""
        vectors = [_make_result("v1", 0.9)]

        graph_store = AsyncMock()
        graph_store.traverse = AsyncMock(
            side_effect=[
                [{"entity_id": "g1", "content": "from s1", "rel_type": "CALLS", "depth": 1}],
                [{"entity_id": "g2", "content": "from s2", "rel_type": "DEFINES", "depth": 1}],
            ]
        )

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1", "s2"],
        )

        chunk_ids = {r.chunk_id for r in result}
        assert "g1" in chunk_ids
        assert "g2" in chunk_ids

    @pytest.mark.asyncio
    async def test_fan_out_preserves_seed_order_and_skips_failed_seed(self):
        """Concurrent traversal keeps seed order and per-seed fallback.

        The slowest seed (s1) completes last and a middle seed (s2) fails,
        yet graph ranking must follow seed order (s1 before s3) and the
        failure must not fail the batch.
        """
        vectors = [_make_result("v1", 0.9)]

        async def _traverse(seed_id: str, **kwargs: Any) -> list[dict[str, Any]]:
            if seed_id == "s1":
                await asyncio.sleep(0.05)  # slowest seed completes last
                return [{"entity_id": "g1", "content": "from s1", "rel_type": "CALLS", "depth": 1}]
            if seed_id == "s2":
                raise RuntimeError("traversal failed")
            return [{"entity_id": "g2", "content": "from s3", "rel_type": "DEFINES", "depth": 1}]

        graph_store = AsyncMock()
        graph_store.traverse = AsyncMock(side_effect=_traverse)

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1", "s2", "s3"],
        )

        chunk_ids = [r.chunk_id for r in result]
        assert "g1" in chunk_ids
        assert "g2" in chunk_ids
        # Graph ranking follows seed order (s1 before s3), not completion order
        assert chunk_ids.index("g1") < chunk_ids.index("g2")
        g1 = next(r for r in result if r.chunk_id == "g1")
        g2 = next(r for r in result if r.chunk_id == "g2")
        assert g1.metadata["graph_seed_id"] == "s1"
        assert g2.metadata["graph_seed_id"] == "s3"
        assert graph_store.traverse.call_count == 3

    @pytest.mark.asyncio
    async def test_empty_neighbors_returns_vector(self):
        """No graph neighbors found → returns vector_results."""
        vectors = [_make_result("v1", 0.9)]
        graph_store = _make_graph_store([])

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
        )

        assert len(result) == 1
        assert result[0].chunk_id == "v1"

    @pytest.mark.asyncio
    async def test_graph_metadata_populated(self):
        """Graph results contain source=graph metadata."""
        vectors = [_make_result("v1", 0.9)]
        graph_neighbors = [
            {
                "entity_id": "g1",
                "content": "graph content",
                "rel_type": "IMPORTS",
                "depth": 2,
                "entity_type": "function",
                "natural_key": "repo:myrepo/fn:helper",
            }
        ]
        graph_store = _make_graph_store(graph_neighbors)

        result = await parallel_graph_fusion(
            "query",
            vector_results=vectors,
            graph_store=graph_store,
            seed_entity_ids=["s1"],
        )

        graph_results = [r for r in result if r.metadata.get("source") == "graph"]
        assert len(graph_results) == 1
        gr = graph_results[0]
        assert gr.metadata["fusion_sources"] == ["graph"]
        assert gr.metadata["graph_depth"] == 2
        assert gr.metadata["graph_rel_type"] == "IMPORTS"
        assert gr.metadata["graph_entity_id"] == "g1"
        assert gr.metadata["entity_type"] == "function"
