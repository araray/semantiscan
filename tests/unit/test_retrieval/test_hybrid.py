# tests/unit/test_retrieval/test_hybrid.py
"""Unit tests for HybridRetriever.

Tests cover:
- Fallback to pure vector when no BM25 index
- Hybrid RRF fusion with BM25 index
- BM25 index injection
- Weight configuration
"""

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.bm25 import BM25Index
from semantiscan.retrieval.hybrid import HybridRetriever

# =========================================================================
# Mock backends
# =========================================================================


class MockEmbedder:
    async def embed(self, texts, *, model=None):
        return [[0.1, 0.2, 0.3]] * len(texts)


class MockStorage:
    def __init__(self, results=None):
        self._results = results or []

    async def query(self, collection, query_embedding, top_k=10, filters=None):
        return self._results[:top_k]

    async def create_collection(self, name, **kw):
        pass


def _canned_storage_results():
    return [
        {
            "id": "chunk_auth",
            "document": "def authenticate(user, password):",
            "score": 0.9,
            "metadata": {},
        },
        {"id": "chunk_user", "document": "class UserManager:", "score": 0.7, "metadata": {}},
        {"id": "chunk_log", "document": "import logging", "score": 0.3, "metadata": {}},
    ]


# =========================================================================
# Tests
# =========================================================================


class TestHybridFallback:
    """When BM25 index is absent, fall back to pure vector results."""

    @pytest.mark.asyncio
    async def test_no_bm25_returns_vector_results(self):
        storage = MockStorage(_canned_storage_results())
        retriever = HybridRetriever(MockEmbedder(), storage, "col")

        results = await retriever.retrieve("authenticate", top_k=3)

        assert len(results) == 3
        assert results[0].chunk_id == "chunk_auth"
        # Without BM25, strategy comes from vector retriever
        assert results[0].strategy == "vector"


class TestHybridWithBM25:
    """When BM25 index is present, results should be fused."""

    @pytest.fixture()
    def hybrid_with_bm25(self):
        storage = MockStorage(_canned_storage_results())
        retriever = HybridRetriever(MockEmbedder(), storage, "col")

        bm25 = BM25Index()
        bm25.add_documents(
            [
                "def authenticate(user, password): check(user)",
                "class UserManager: create_user()",
                "import logging; logger = logging.getLogger()",
            ],
            ["chunk_auth", "chunk_user", "chunk_log"],
        )
        retriever.set_bm25_index(bm25)
        return retriever

    @pytest.mark.asyncio
    async def test_fused_results(self, hybrid_with_bm25):
        results = await hybrid_with_bm25.retrieve("authenticate user", top_k=3)

        assert len(results) == 3
        # Fused results should have the hybrid_rrf strategy
        assert results[0].strategy == "hybrid_rrf"

    @pytest.mark.asyncio
    async def test_respects_top_k(self, hybrid_with_bm25):
        results = await hybrid_with_bm25.retrieve("authenticate", top_k=1)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_build_bm25_index(self):
        storage = MockStorage(_canned_storage_results())
        retriever = HybridRetriever(MockEmbedder(), storage, "col")

        await retriever.build_bm25_index(
            ["hello world", "foo bar"],
            ["d1", "d2"],
        )

        assert retriever.bm25_index is not None
        assert retriever.bm25_index.doc_count == 2


class TestHybridWeights:
    """Weight parameters affect fusion balance."""

    @pytest.mark.asyncio
    async def test_custom_weights(self):
        storage = MockStorage(_canned_storage_results())
        retriever = HybridRetriever(
            MockEmbedder(),
            storage,
            "col",
            semantic_weight=0.9,
            keyword_weight=0.1,
        )
        bm25 = BM25Index()
        bm25.add_documents(["authenticate"], ["chunk_auth"])
        retriever.set_bm25_index(bm25)

        results = await retriever.retrieve("authenticate", top_k=3)
        # Should not crash; weights are applied in RRF
        assert len(results) > 0
