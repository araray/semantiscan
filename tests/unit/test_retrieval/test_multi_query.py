# tests/unit/test_retrieval/test_multi_query.py
"""Unit tests for MultiQueryRetriever.

Tests cover:
- Query expansion via LLM
- Fusion of multi-query results
- Fallback when LLM fails
- Always includes original query
- Concurrent search fan-out: order preservation and per-item fallback
"""

import asyncio

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.multi_query import MultiQueryRetriever

# =========================================================================
# Mock backends
# =========================================================================


class MockEmbedder:
    async def embed(self, texts, *, model=None):
        return [[0.1]] * len(texts)


class MockStorage:
    def __init__(self, results=None):
        self._results = results or []
        self.query_count = 0

    async def query(self, collection, query_embedding, top_k=10, filters=None):
        self.query_count += 1
        return self._results[:top_k]


class MockLLM:
    """Returns predictable query expansions."""

    def __init__(self, response="query variant 1\nquery variant 2\nquery variant 3"):
        self._response = response

    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        return self._response


class FailingLLM:
    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        raise RuntimeError("LLM failed")


def _results():
    return [
        {"id": "c1", "document": "code1", "score": 0.9, "metadata": {}},
    ]


# =========================================================================
# Tests
# =========================================================================


class TestMultiQueryExpansion:
    """Full multi-query pipeline."""

    @pytest.mark.asyncio
    async def test_expands_and_searches(self):
        storage = MockStorage(_results())
        llm = MockLLM("alt query 1\nalt query 2\nalt query 3")
        retriever = MultiQueryRetriever(
            MockEmbedder(),
            storage,
            "col",
            llm,
            num_queries=3,
        )

        results = await retriever.retrieve("original query", top_k=5)

        # original + 3 variants = 4 searches
        assert storage.query_count == 4
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_results_have_multi_query_strategy(self):
        storage = MockStorage(_results())
        llm = MockLLM("alt1\nalt2")
        retriever = MultiQueryRetriever(
            MockEmbedder(),
            storage,
            "col",
            llm,
            num_queries=2,
        )

        results = await retriever.retrieve("q")
        assert all(r.strategy == "multi_query_rrf" for r in results)


class TestMultiQueryFallback:
    """When LLM expansion fails, original query still runs."""

    @pytest.mark.asyncio
    async def test_llm_failure_still_uses_original(self):
        storage = MockStorage(_results())
        retriever = MultiQueryRetriever(
            MockEmbedder(),
            storage,
            "col",
            FailingLLM(),
        )

        results = await retriever.retrieve("original")

        # Should still search with original query
        assert storage.query_count == 1
        assert len(results) > 0


class StubVectorRetriever:
    """Per-query delays force out-of-order completion; one variant fails."""

    _delays = {"original": 0.05, "v1": 0.02, "v2": 0.0, "v3": 0.0}

    async def retrieve(self, query, *, top_k=10, filters=None):
        await asyncio.sleep(self._delays.get(query, 0.0))
        if query == "v2":
            raise RuntimeError("variant search failed")
        return [
            RetrievalResult(
                chunk_id=f"{query}-hit",
                content=query,
                score=1.0,
                metadata={},
                strategy="vector",
            )
        ]


class TestMultiQueryFanOut:
    """Concurrent search fan-out preserves order and per-item fallback."""

    @pytest.mark.asyncio
    async def test_order_preserved_and_failed_variant_skipped(self):
        llm = MockLLM("v1\nv2\nv3")
        retriever = MultiQueryRetriever(
            MockEmbedder(),
            MockStorage(_results()),
            "col",
            llm,
            num_queries=3,
        )
        retriever._vector_retriever = StubVectorRetriever()

        results = await retriever.retrieve("original", top_k=10)

        # Each surviving query contributes one unique chunk at rank 0, so all
        # fused RRF scores tie; the stable sort therefore keeps list order:
        # original first, then variants in generation order — even though the
        # original query's search completed last.  The failing variant (v2) is
        # dropped without failing the batch.
        assert [r.chunk_id for r in results] == ["original-hit", "v1-hit", "v3-hit"]


class TestMultiQueryParsing:
    """LLM response parsing for query variants."""

    @pytest.mark.asyncio
    async def test_strips_numbering(self):
        storage = MockStorage(_results())
        llm = MockLLM("1. first query\n2. second query\n3) third query")
        retriever = MultiQueryRetriever(
            MockEmbedder(),
            storage,
            "col",
            llm,
            num_queries=3,
        )

        await retriever.retrieve("q")
        # 1 original + 3 parsed variants = 4
        assert storage.query_count == 4

    @pytest.mark.asyncio
    async def test_respects_num_queries_limit(self):
        storage = MockStorage(_results())
        llm = MockLLM("q1\nq2\nq3\nq4\nq5")
        retriever = MultiQueryRetriever(
            MockEmbedder(),
            storage,
            "col",
            llm,
            num_queries=2,
        )

        await retriever.retrieve("q")
        # 1 original + 2 variants (limited) = 3
        assert storage.query_count == 3
