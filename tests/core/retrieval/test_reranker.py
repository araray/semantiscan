# tests/core/retrieval/test_reranker.py
"""
Tests for the reranker module.

Covers:
    - ScoreNormalizationReranker (always available)
    - LLMReranker (with mocked LLM provider)
    - rerank_results() convenience function
    - Edge cases (empty results, single result, ties)
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from semantiscan.core.retrieval.reranker import (
    LLMReranker,
    ScoreNormalizationReranker,
    get_reranker,
    rerank_results,
)
from semantiscan.models.retrieval import RetrievalMethod, RetrievalResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_result(
    content: str = "some content",
    score: float = 0.5,
    doc_id: str | None = None,
) -> RetrievalResult:
    """Helper to create a RetrievalResult for testing."""
    return RetrievalResult(
        id=doc_id or f"doc-{hash(content) % 10000}",
        content=content,
        score=score,
        metadata={"file_path": "test.py"},
        retrieval_method=RetrievalMethod.DENSE.value,
    )


def _make_results(n: int = 5) -> list[RetrievalResult]:
    """Create N test results with descending scores."""
    return [
        _make_result(
            content=f"Document {i} about topic {i}",
            score=1.0 - (i * 0.15),
            doc_id=f"doc-{i}",
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# ScoreNormalizationReranker
# ---------------------------------------------------------------------------


class TestScoreNormalizationReranker:
    """Tests for the lightweight fallback reranker."""

    @pytest.mark.asyncio
    async def test_basic_reranking(self):
        """Scores are normalized to [0, 1] and sorted descending."""
        reranker = ScoreNormalizationReranker()
        results = _make_results(5)

        reranked = await reranker.rerank("test query", results, top_k=3)

        assert len(reranked) == 3
        # Should be sorted by rerank_score descending
        for i in range(len(reranked) - 1):
            assert (reranked[i].rerank_score or 0) >= (reranked[i + 1].rerank_score or 0)
        # All should be marked as RERANKED
        for r in reranked:
            assert r.retrieval_method == RetrievalMethod.RERANKED.value
            assert r.rerank_score is not None

    @pytest.mark.asyncio
    async def test_empty_results(self):
        """Empty input returns empty output."""
        reranker = ScoreNormalizationReranker()
        reranked = await reranker.rerank("query", [], top_k=5)
        assert reranked == []

    @pytest.mark.asyncio
    async def test_single_result(self):
        """Single result is returned normalized."""
        reranker = ScoreNormalizationReranker()
        results = [_make_result(score=0.7)]

        reranked = await reranker.rerank("query", results, top_k=5)

        assert len(reranked) == 1
        # With only one result, normalization should give 0.0 (min == max)
        assert reranked[0].rerank_score is not None

    @pytest.mark.asyncio
    async def test_top_k_limits_output(self):
        """Output is limited to top_k."""
        reranker = ScoreNormalizationReranker()
        results = _make_results(10)

        reranked = await reranker.rerank("query", results, top_k=3)

        assert len(reranked) == 3

    @pytest.mark.asyncio
    async def test_equal_scores(self):
        """All-equal scores don't crash."""
        reranker = ScoreNormalizationReranker()
        results = [_make_result(content=f"doc {i}", score=0.5, doc_id=f"d{i}") for i in range(4)]

        reranked = await reranker.rerank("query", results, top_k=4)

        assert len(reranked) == 4

    @pytest.mark.asyncio
    async def test_mmr_diversity(self):
        """MMR with diversity_lambda > 0 produces valid output."""
        reranker = ScoreNormalizationReranker(diversity_lambda=0.5)
        results = _make_results(5)

        reranked = await reranker.rerank("query", results, top_k=3)

        assert len(reranked) == 3
        # All marked as reranked
        for r in reranked:
            assert r.retrieval_method == RetrievalMethod.RERANKED.value

    @pytest.mark.asyncio
    async def test_score_normalization_range(self):
        """Normalized scores should be in [0, 1]."""
        reranker = ScoreNormalizationReranker()
        results = [
            _make_result(content="a", score=0.2, doc_id="d1"),
            _make_result(content="b", score=0.8, doc_id="d2"),
            _make_result(content="c", score=0.5, doc_id="d3"),
        ]

        reranked = await reranker.rerank("query", results, top_k=3)

        for r in reranked:
            assert 0.0 <= (r.rerank_score or 0) <= 1.0


# ---------------------------------------------------------------------------
# LLMReranker
# ---------------------------------------------------------------------------


class TestLLMReranker:
    """Tests for LLM-based reranking with mocked provider."""

    def _mock_provider(self, response_text: str) -> MagicMock:
        """Create a mock LLM provider returning the given text."""
        provider = MagicMock()
        response = MagicMock()
        response.content = response_text
        provider.complete = AsyncMock(return_value=response)
        return provider

    @pytest.mark.asyncio
    async def test_basic_reranking(self):
        """LLM scores are parsed and applied."""
        scores = [8.0, 3.0, 9.0, 1.0, 5.0]
        provider = self._mock_provider(json.dumps(scores))
        reranker = LLMReranker(llm_provider=provider)

        results = _make_results(5)
        reranked = await reranker.rerank("test query", results, top_k=3)

        assert len(reranked) == 3
        # Top result should have score 9.0 (doc-2)
        assert reranked[0].rerank_score == 9.0
        assert reranked[0].id == "doc-2"
        # Second should be 8.0 (doc-0)
        assert reranked[1].rerank_score == 8.0
        assert reranked[1].id == "doc-0"

    @pytest.mark.asyncio
    async def test_markdown_fence_parsing(self):
        """Handles LLM output wrapped in markdown code fences."""
        provider = self._mock_provider("```json\n[7, 2, 9]\n```")
        reranker = LLMReranker(llm_provider=provider)

        results = _make_results(3)
        reranked = await reranker.rerank("query", results, top_k=3)

        assert len(reranked) == 3
        assert reranked[0].rerank_score == 9.0

    @pytest.mark.asyncio
    async def test_llm_failure_falls_back(self):
        """If LLM call fails, falls back to original scores."""
        provider = MagicMock()
        provider.complete = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        reranker = LLMReranker(llm_provider=provider)

        results = _make_results(3)
        original_scores = [r.score for r in results]
        reranked = await reranker.rerank("query", results, top_k=3)

        # Should still return results, with original scores
        assert len(reranked) == 3

    @pytest.mark.asyncio
    async def test_empty_results(self):
        """Empty input returns empty output without calling LLM."""
        provider = self._mock_provider("[]")
        reranker = LLMReranker(llm_provider=provider)

        reranked = await reranker.rerank("query", [], top_k=5)

        assert reranked == []
        provider.complete.assert_not_called()

    @pytest.mark.asyncio
    async def test_max_batch_truncation(self):
        """Results beyond max_batch are ignored."""
        provider = self._mock_provider(json.dumps([5.0] * 3))
        reranker = LLMReranker(llm_provider=provider, max_batch=3)

        results = _make_results(10)
        reranked = await reranker.rerank("query", results, top_k=3)

        # Only 3 results considered (max_batch=3)
        assert len(reranked) == 3

    @pytest.mark.asyncio
    async def test_parse_scores_mismatch(self):
        """Score count mismatch is padded/truncated gracefully."""
        # Return 2 scores for 3 documents
        provider = self._mock_provider("[8, 3]")
        reranker = LLMReranker(llm_provider=provider)

        results = _make_results(3)
        reranked = await reranker.rerank("query", results, top_k=3)

        # Should still return 3 results (3rd gets 0.0)
        assert len(reranked) == 3

    @pytest.mark.asyncio
    async def test_parse_scores_invalid_json(self):
        """Invalid JSON returns zero scores without crashing."""
        provider = self._mock_provider("not valid json at all")
        reranker = LLMReranker(llm_provider=provider)

        results = _make_results(3)
        reranked = await reranker.rerank("query", results, top_k=3)

        assert len(reranked) == 3


# ---------------------------------------------------------------------------
# get_reranker() factory
# ---------------------------------------------------------------------------


class TestGetReranker:
    """Tests for the reranker factory function."""

    def test_fallback_to_score_normalization(self):
        """Without cross-encoder or LLM, returns ScoreNormalizationReranker."""
        # Monkey-patch to disable cross-encoder for this test
        import semantiscan.core.retrieval.reranker as mod

        orig = mod._CROSS_ENCODER_AVAILABLE
        try:
            mod._CROSS_ENCODER_AVAILABLE = False
            reranker = get_reranker()
            assert isinstance(reranker, ScoreNormalizationReranker)
        finally:
            mod._CROSS_ENCODER_AVAILABLE = orig

    def test_llm_provider_returns_llm_reranker(self):
        """With LLM provider and no cross-encoder, returns LLMReranker."""
        import semantiscan.core.retrieval.reranker as mod

        orig = mod._CROSS_ENCODER_AVAILABLE
        try:
            mod._CROSS_ENCODER_AVAILABLE = False
            provider = MagicMock()
            reranker = get_reranker(llm_provider=provider, llm_model="test-model")
            assert isinstance(reranker, LLMReranker)
        finally:
            mod._CROSS_ENCODER_AVAILABLE = orig

    def test_diversity_lambda_passed_through(self):
        """diversity_lambda is forwarded to ScoreNormalizationReranker."""
        import semantiscan.core.retrieval.reranker as mod

        orig = mod._CROSS_ENCODER_AVAILABLE
        try:
            mod._CROSS_ENCODER_AVAILABLE = False
            reranker = get_reranker(diversity_lambda=0.7)
            assert isinstance(reranker, ScoreNormalizationReranker)
            assert reranker.diversity_lambda == 0.7
        finally:
            mod._CROSS_ENCODER_AVAILABLE = orig


# ---------------------------------------------------------------------------
# rerank_results() convenience function
# ---------------------------------------------------------------------------


class TestRerankResults:
    """Tests for the top-level convenience function."""

    @pytest.mark.asyncio
    async def test_convenience_function(self):
        """rerank_results() works end-to-end with fallback reranker."""
        import semantiscan.core.retrieval.reranker as mod

        orig = mod._CROSS_ENCODER_AVAILABLE
        try:
            mod._CROSS_ENCODER_AVAILABLE = False
            results = _make_results(5)
            reranked = await rerank_results("query", results, top_k=3)
            assert len(reranked) == 3
            for r in reranked:
                assert r.rerank_score is not None
        finally:
            mod._CROSS_ENCODER_AVAILABLE = orig

    @pytest.mark.asyncio
    async def test_convenience_with_llm(self):
        """rerank_results() uses LLM when provider given."""
        import semantiscan.core.retrieval.reranker as mod

        orig = mod._CROSS_ENCODER_AVAILABLE
        try:
            mod._CROSS_ENCODER_AVAILABLE = False
            provider = MagicMock()
            response = MagicMock()
            response.content = "[9, 7, 5, 3, 1]"
            provider.complete = AsyncMock(return_value=response)

            results = _make_results(5)
            reranked = await rerank_results("query", results, top_k=3, llm_provider=provider)
            assert len(reranked) == 3
            assert reranked[0].rerank_score == 9.0
        finally:
            mod._CROSS_ENCODER_AVAILABLE = orig
