# tests/unit/test_retrieval/test_hyde.py
"""Unit tests for HyDERetriever.

Tests cover:
- Successful HyDE pipeline (generate → embed → search → fuse)
- Graceful degradation when all generations fail
- Partial failure (some generations succeed)
- Concurrent generation fan-out: order preservation and per-item fallback
"""

import asyncio

import pytest

from semantiscan.retrieval.hyde import HyDERetriever

# =========================================================================
# Mock backends
# =========================================================================


class MockEmbedder:
    async def embed(self, texts, *, model=None):
        return [[0.1, 0.2]] * len(texts)


class MockStorage:
    def __init__(self, results=None):
        self._results = results or []
        self.query_count = 0

    async def query(self, collection, query_embedding, top_k=10, filters=None):
        self.query_count += 1
        return self._results[:top_k]


class MockLLM:
    """LLM that returns predictable hypothetical answers."""

    def __init__(self, responses=None, fail_at=None):
        self._responses = responses or ["def authenticate(user): ..."]
        self._call_count = 0
        self._fail_at = fail_at or set()

    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        idx = self._call_count
        self._call_count += 1
        if idx in self._fail_at:
            raise RuntimeError("LLM generation failed")
        return self._responses[idx % len(self._responses)]


class FailingLLM:
    """LLM that always fails."""

    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        raise RuntimeError("LLM unavailable")


def _storage_results():
    return [
        {"id": "c1", "document": "auth code", "score": 0.9, "metadata": {}},
        {"id": "c2", "document": "user code", "score": 0.7, "metadata": {}},
    ]


# =========================================================================
# Tests
# =========================================================================


class TestHyDEPipeline:
    """Full HyDE pipeline: generate hypotheticals → embed → search → fuse."""

    @pytest.mark.asyncio
    async def test_generates_and_searches(self):
        storage = MockStorage(_storage_results())
        llm = MockLLM(responses=["hyp1", "hyp2", "hyp3"])
        retriever = HyDERetriever(
            MockEmbedder(),
            storage,
            "col",
            llm,
            num_hypotheticals=3,
        )

        results = await retriever.retrieve("how does auth work?", top_k=2)

        assert len(results) <= 2
        # Should have searched with original + 3 hypotheticals = 4 queries
        assert storage.query_count == 4

    @pytest.mark.asyncio
    async def test_results_have_hyde_strategy(self):
        storage = MockStorage(_storage_results())
        llm = MockLLM()
        retriever = HyDERetriever(MockEmbedder(), storage, "col", llm)

        results = await retriever.retrieve("how?")
        # Fused results should have hyde_rrf strategy
        assert all(r.strategy == "hyde_rrf" for r in results)


class TestHyDEFallback:
    """When LLM generation fails, fall back to vector retrieval."""

    @pytest.mark.asyncio
    async def test_all_generations_fail_falls_back(self):
        storage = MockStorage(_storage_results())
        retriever = HyDERetriever(
            MockEmbedder(),
            storage,
            "col",
            FailingLLM(),
        )

        results = await retriever.retrieve("query")

        # Should still return results (from vector fallback)
        assert len(results) > 0
        assert results[0].strategy == "vector"

    @pytest.mark.asyncio
    async def test_partial_failure_still_works(self):
        storage = MockStorage(_storage_results())
        # Fails on generations 1 and 2 (0-indexed), succeeds on 0
        llm = MockLLM(fail_at={1, 2})
        retriever = HyDERetriever(
            MockEmbedder(),
            storage,
            "col",
            llm,
            num_hypotheticals=3,
        )

        results = await retriever.retrieve("query")

        # Should still get results (from 1 successful hypothetical + original)
        assert len(results) > 0


class TrackingEmbedder:
    """Embedder that records every ``embed()`` call."""

    def __init__(self):
        self.calls: list[list[str]] = []

    async def embed(self, texts, *, model=None):
        self.calls.append(list(texts))
        return [[0.1, 0.2]] * len(texts)


class DelayedMockLLM:
    """LLM with per-call delays, forcing out-of-order completion under fan-out."""

    def __init__(self, responses, delays, fail_at=None):
        self._responses = responses
        self._delays = delays
        self._fail_at = fail_at or set()
        self._call_count = 0

    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        idx = self._call_count
        self._call_count += 1
        await asyncio.sleep(self._delays[idx])
        if idx in self._fail_at:
            raise RuntimeError("LLM generation failed")
        return self._responses[idx]


class TestHyDEFanOut:
    """Concurrent generation fan-out preserves order and per-item fallback."""

    @pytest.mark.asyncio
    async def test_order_preserved_despite_completion_order(self):
        storage = MockStorage(_storage_results())
        embedder = TrackingEmbedder()
        llm = DelayedMockLLM(
            responses=["hyp-a", "hyp-b", "hyp-c"],
            delays=[0.05, 0.02, 0.0],  # first generation completes last
        )
        retriever = HyDERetriever(embedder, storage, "col", llm, num_hypotheticals=3)

        await retriever.retrieve("query", top_k=2)

        # Step 3 embeds hypotheticals sequentially, so embed-call order reveals
        # the hypotheticals list order: generation order, not completion order.
        hyp_embeds = [call[0] for call in embedder.calls if call[0].startswith("hyp-")]
        assert hyp_embeds == ["hyp-a", "hyp-b", "hyp-c"]

    @pytest.mark.asyncio
    async def test_slow_failure_skips_item_without_failing_batch(self):
        storage = MockStorage(_storage_results())
        llm = DelayedMockLLM(
            responses=["hyp-a", "hyp-b", "hyp-c"],
            delays=[0.05, 0.0, 0.0],
            fail_at={0},  # slowest generation fails after the others complete
        )
        retriever = HyDERetriever(MockEmbedder(), storage, "col", llm, num_hypotheticals=3)

        results = await retriever.retrieve("query", top_k=2)

        assert len(results) > 0
        # 2 surviving hypotheticals + original query = 3 searches
        assert storage.query_count == 3


class TestHyDEConfig:
    """Configuration parameters."""

    @pytest.mark.asyncio
    async def test_num_hypotheticals_controls_generation_count(self):
        storage = MockStorage(_storage_results())
        llm = MockLLM(responses=["h"] * 5)
        retriever = HyDERetriever(
            MockEmbedder(),
            storage,
            "col",
            llm,
            num_hypotheticals=5,
        )

        await retriever.retrieve("query")

        # 5 hypotheticals + 1 original query = 6 searches
        assert storage.query_count == 6
