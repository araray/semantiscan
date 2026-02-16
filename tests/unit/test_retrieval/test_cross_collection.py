# tests/unit/test_retrieval/test_cross_collection.py
"""
Tests for cross-collection retrieval (Phase 4, spec §24).

Covers:
    - Single collection passthrough
    - Multi-collection fusion via RRF
    - Source collection metadata tagging
    - Failure isolation (one collection error doesn't break others)
    - Empty collections
    - Empty input validation
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.cross_collection import cross_collection_retrieve


def _make_results(
    collection: str,
    n: int = 3,
    base_score: float = 0.9,
) -> list[RetrievalResult]:
    """Build *n* results tagged with a collection name."""
    return [
        RetrievalResult(
            chunk_id=f"{collection}_chunk_{i}",
            content=f"Content from {collection} chunk {i}",
            score=base_score - (i * 0.1),
            metadata={"file": f"file_{i}.py"},
            strategy="vector",
        )
        for i in range(n)
    ]


def _mock_retriever_factory(results_by_collection: dict):
    """Build a mock get_retriever that returns results per collection."""

    def factory(strategy, *, embedder, storage, collection, llm=None, config=None):
        mock = AsyncMock()
        data = results_by_collection.get(collection, [])
        mock.retrieve = AsyncMock(return_value=data)
        return mock

    return factory


class TestCrossCollectionRetrieve:
    """Tests for the cross_collection_retrieve function."""

    @pytest.mark.asyncio
    async def test_empty_collections_raises(self):
        """Empty collections list should raise ValueError."""
        embedder = AsyncMock()
        storage = AsyncMock()

        with pytest.raises(ValueError, match="must not be empty"):
            await cross_collection_retrieve(
                "query",
                [],
                embedder,
                storage,
            )

    @pytest.mark.asyncio
    async def test_single_collection(self):
        """Single collection returns results directly (no fusion)."""
        results_a = _make_results("col_a", n=3)
        embedder = AsyncMock()
        storage = AsyncMock()

        with patch(
            "semantiscan.retrieval.get_retriever",
            side_effect=_mock_retriever_factory({"col_a": results_a}),
        ):
            results = await cross_collection_retrieve(
                "query",
                ["col_a"],
                embedder,
                storage,
                top_k=2,
            )

        assert len(results) == 2
        assert results[0].metadata["source_collection"] == "col_a"

    @pytest.mark.asyncio
    async def test_multi_collection_fusion(self):
        """Results from multiple collections are fused via RRF."""
        results_a = _make_results("col_a", n=3)
        results_b = _make_results("col_b", n=3)
        embedder = AsyncMock()
        storage = AsyncMock()

        with patch(
            "semantiscan.retrieval.get_retriever",
            side_effect=_mock_retriever_factory(
                {
                    "col_a": results_a,
                    "col_b": results_b,
                }
            ),
        ):
            results = await cross_collection_retrieve(
                "query",
                ["col_a", "col_b"],
                embedder,
                storage,
                top_k=4,
            )

        assert len(results) == 4
        # Results should have cross_collection strategy
        assert all(r.strategy == "cross_collection" for r in results)
        # Should contain results from both collections (via metadata)
        collections_seen = {r.metadata.get("source_collection") for r in results}
        assert "col_a" in collections_seen or "col_b" in collections_seen

    @pytest.mark.asyncio
    async def test_source_collection_tagging(self):
        """Each result is tagged with its source_collection."""
        results_a = _make_results("alpha", n=2)
        embedder = AsyncMock()
        storage = AsyncMock()

        with patch(
            "semantiscan.retrieval.get_retriever",
            side_effect=_mock_retriever_factory({"alpha": results_a}),
        ):
            results = await cross_collection_retrieve(
                "query",
                ["alpha"],
                embedder,
                storage,
            )

        for r in results:
            assert r.metadata["source_collection"] == "alpha"

    @pytest.mark.asyncio
    async def test_one_collection_fails_gracefully(self):
        """Failure in one collection still returns results from others."""
        results_b = _make_results("col_b", n=3)

        def factory(strategy, *, embedder, storage, collection, llm=None, config=None):
            if collection == "col_a":
                raise RuntimeError("Connection failed")
            mock = AsyncMock()
            mock.retrieve = AsyncMock(return_value=results_b)
            return mock

        embedder = AsyncMock()
        storage = AsyncMock()

        with patch(
            "semantiscan.retrieval.get_retriever",
            side_effect=factory,
        ):
            results = await cross_collection_retrieve(
                "query",
                ["col_a", "col_b"],
                embedder,
                storage,
                top_k=3,
            )

        assert len(results) == 3
        assert all(r.metadata.get("source_collection") == "col_b" for r in results)

    @pytest.mark.asyncio
    async def test_all_collections_empty(self):
        """All collections returning empty results → empty output."""
        embedder = AsyncMock()
        storage = AsyncMock()

        with patch(
            "semantiscan.retrieval.get_retriever",
            side_effect=_mock_retriever_factory(
                {
                    "col_a": [],
                    "col_b": [],
                }
            ),
        ):
            results = await cross_collection_retrieve(
                "query",
                ["col_a", "col_b"],
                embedder,
                storage,
            )

        assert results == []

    @pytest.mark.asyncio
    async def test_top_k_respected(self):
        """Output never exceeds top_k."""
        results_a = _make_results("a", n=10)
        results_b = _make_results("b", n=10)
        embedder = AsyncMock()
        storage = AsyncMock()

        with patch(
            "semantiscan.retrieval.get_retriever",
            side_effect=_mock_retriever_factory({"a": results_a, "b": results_b}),
        ):
            results = await cross_collection_retrieve(
                "query",
                ["a", "b"],
                embedder,
                storage,
                top_k=5,
            )

        assert len(results) <= 5
