# tests/unit/test_retrieval/test_factory.py
"""Unit tests for the get_retriever factory function.

Tests cover:
- Each strategy creates the correct class
- LLM requirement enforcement for hyde/multi_query
- Unknown strategy raises ValueError
- Config passthrough
"""

import pytest

from semantiscan.retrieval import get_retriever
from semantiscan.retrieval.hybrid import HybridRetriever
from semantiscan.retrieval.hyde import HyDERetriever
from semantiscan.retrieval.multi_query import MultiQueryRetriever
from semantiscan.retrieval.vector import VectorRetriever

# =========================================================================
# Minimal mocks (only need to pass type checks)
# =========================================================================


class MockEmbedder:
    async def embed(self, texts, *, model=None):
        return [[0.0]] * len(texts)


class MockStorage:
    async def query(self, collection, query_embedding, top_k=10, filters=None):
        return []

    async def create_collection(self, name, **kw):
        pass


class MockLLM:
    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        return ""


# =========================================================================
# Tests
# =========================================================================


class TestRetrieverFactory:
    """get_retriever creates the correct retriever type."""

    @pytest.fixture()
    def deps(self):
        return {
            "embedder": MockEmbedder(),
            "storage": MockStorage(),
            "collection": "test-col",
        }

    def test_vector_strategy(self, deps):
        r = get_retriever("vector", **deps)
        assert isinstance(r, VectorRetriever)

    def test_hybrid_strategy(self, deps):
        r = get_retriever("hybrid", **deps)
        assert isinstance(r, HybridRetriever)

    def test_hyde_strategy_with_llm(self, deps):
        r = get_retriever("hyde", **deps, llm=MockLLM())
        assert isinstance(r, HyDERetriever)

    def test_multi_query_strategy_with_llm(self, deps):
        r = get_retriever("multi_query", **deps, llm=MockLLM())
        assert isinstance(r, MultiQueryRetriever)

    def test_hyde_without_llm_raises(self, deps):
        with pytest.raises(ValueError, match="requires an LLM"):
            get_retriever("hyde", **deps)

    def test_multi_query_without_llm_raises(self, deps):
        with pytest.raises(ValueError, match="requires an LLM"):
            get_retriever("multi_query", **deps)

    def test_unknown_strategy_raises(self, deps):
        with pytest.raises(ValueError, match="Unknown retrieval strategy"):
            get_retriever("nonexistent", **deps)

    def test_config_passthrough_hybrid(self, deps):
        r = get_retriever(
            "hybrid",
            **deps,
            config={"semantic_weight": 0.9, "keyword_weight": 0.1, "rrf_k": 30},
        )
        assert isinstance(r, HybridRetriever)
        assert r.semantic_weight == 0.9
        assert r.keyword_weight == 0.1
        assert r.rrf_k == 30

    def test_config_passthrough_hyde(self, deps):
        r = get_retriever(
            "hyde",
            **deps,
            llm=MockLLM(),
            config={"num_hypotheticals": 5},
        )
        assert isinstance(r, HyDERetriever)
        assert r.num_hypotheticals == 5

    def test_graph_enhanced_creates_graph_retriever(self, deps):
        """graph_enhanced is accepted and creates GraphEnhancedRetriever."""
        from semantiscan.retrieval.graph_enhanced import GraphEnhancedRetriever

        r = get_retriever("graph_enhanced", **deps)
        assert isinstance(r, GraphEnhancedRetriever)
