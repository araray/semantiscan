# tests/unit/test_retrieval/test_reranker_phase4.py
"""
Phase 4 reranker tests — cross-encoder and standalone helpers.

Covers:
    - rerank_with_cross_encoder (graceful degradation when sentence-transformers absent)
    - rerank_with_llm convenience wrapper
    - HAS_CROSS_ENCODER flag

References:
    - SEMANTISCAN_SPECIFICATION.md §23.2
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.reranker import (
    CrossEncoderReranker,
    clear_cross_encoder_reranker_cache,
    rerank_with_cross_encoder,
    rerank_with_llm,
)


def _make_results(n: int = 5) -> list[RetrievalResult]:
    """Build *n* dummy retrieval results."""
    return [
        RetrievalResult(
            chunk_id=f"chunk_{i}",
            content=f"Content of chunk {i}",
            score=1.0 - (i * 0.1),
            metadata={"file": f"file_{i}.py"},
            strategy="vector",
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# rerank_with_cross_encoder
# ---------------------------------------------------------------------------


class TestRerankWithCrossEncoder:
    """Tests for cross-encoder reranking function."""

    @pytest.fixture(autouse=True)
    def clear_reranker_cache(self):
        clear_cross_encoder_reranker_cache()
        yield
        clear_cross_encoder_reranker_cache()

    @pytest.mark.asyncio
    async def test_empty_results(self):
        """Empty input returns empty."""
        result = await rerank_with_cross_encoder("query", [])
        assert result == []

    @pytest.mark.asyncio
    async def test_fallback_without_sentence_transformers(self):
        """Without sentence-transformers, returns top_k as-is."""
        results = _make_results(10)
        with patch("semantiscan.retrieval.reranker.HAS_CROSS_ENCODER", False):
            reranked = await rerank_with_cross_encoder(
                "query",
                results,
                top_k=3,
            )
        assert len(reranked) == 3
        # Should be first 3 (truncated, not reranked)
        assert reranked[0].chunk_id == "chunk_0"

    @pytest.mark.asyncio
    async def test_cross_encoder_scoring(self):
        """Cross-encoder scores and sorts correctly."""
        results = _make_results(4)

        mock_model = MagicMock()
        # Return reversed scores so chunk_3 becomes best
        mock_model.predict.return_value = [0.1, 0.3, 0.7, 0.9]

        with (
            patch("semantiscan.retrieval.reranker.HAS_CROSS_ENCODER", True),
            patch(
                "semantiscan.retrieval.reranker._CrossEncoder",
                return_value=mock_model,
                create=True,
            ),
        ):
            reranked = await rerank_with_cross_encoder(
                "query",
                results,
                top_k=2,
            )

        assert len(reranked) == 2
        assert reranked[0].chunk_id == "chunk_3"  # Highest score
        assert reranked[1].chunk_id == "chunk_2"
        assert reranked[0].score == pytest.approx(0.9)
        assert reranked[0].metadata["reranker"] == "cross-encoder/ms-marco-MiniLM-L-12-v2"
        assert reranked[0].metadata["original_score"] == results[3].score

    @pytest.mark.asyncio
    async def test_strategy_tagging(self):
        """Reranked results have strategy tagged."""
        results = _make_results(2)
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.5, 0.8]

        with (
            patch("semantiscan.retrieval.reranker.HAS_CROSS_ENCODER", True),
            patch(
                "semantiscan.retrieval.reranker._CrossEncoder",
                return_value=mock_model,
                create=True,
            ),
        ):
            reranked = await rerank_with_cross_encoder("q", results, top_k=2)

        assert reranked[0].strategy == "reranked(vector)"

    @pytest.mark.asyncio
    async def test_exception_fallback(self):
        """On exception, returns top_k of input."""
        results = _make_results(5)

        with (
            patch("semantiscan.retrieval.reranker.HAS_CROSS_ENCODER", True),
            patch(
                "semantiscan.retrieval.reranker._CrossEncoder",
                side_effect=RuntimeError("model load failed"),
                create=True,
            ),
        ):
            reranked = await rerank_with_cross_encoder(
                "q",
                results,
                top_k=3,
            )

        assert len(reranked) == 3
        assert reranked[0].chunk_id == "chunk_0"

    @pytest.mark.asyncio
    async def test_cross_encoder_warm_up_is_idempotent(self):
        """Explicit warm-up loads the cross-encoder exactly once."""
        mock_model = MagicMock()

        with (
            patch("semantiscan.retrieval.reranker.HAS_CROSS_ENCODER", True),
            patch(
                "semantiscan.retrieval.reranker._CrossEncoder",
                return_value=mock_model,
                create=True,
            ) as mock_cross_encoder,
        ):
            reranker = CrossEncoderReranker("test-reranker")
            await reranker.warm_up()
            await reranker.warm_up()

        assert reranker.is_warmed_up is True
        mock_cross_encoder.assert_called_once_with("test-reranker")

    @pytest.mark.asyncio
    async def test_cross_encoder_warm_up_is_concurrency_safe(self):
        """Concurrent warm-up calls share one model load."""
        mock_model = MagicMock()

        with (
            patch("semantiscan.retrieval.reranker.HAS_CROSS_ENCODER", True),
            patch(
                "semantiscan.retrieval.reranker._CrossEncoder",
                return_value=mock_model,
                create=True,
            ) as mock_cross_encoder,
        ):
            reranker = CrossEncoderReranker("test-reranker")
            await asyncio.gather(*(reranker.warm_up() for _ in range(10)))

        assert reranker.is_warmed_up is True
        mock_cross_encoder.assert_called_once_with("test-reranker")

    @pytest.mark.asyncio
    async def test_helper_reuses_cached_cross_encoder_model(self):
        """Module-level helper reuses the same warmed model across calls."""
        results = _make_results(2)
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.2, 0.8]

        with (
            patch("semantiscan.retrieval.reranker.HAS_CROSS_ENCODER", True),
            patch(
                "semantiscan.retrieval.reranker._CrossEncoder",
                return_value=mock_model,
                create=True,
            ) as mock_cross_encoder,
        ):
            await rerank_with_cross_encoder("q", results, model_name="cached-model", top_k=1)
            await rerank_with_cross_encoder("q", results, model_name="cached-model", top_k=1)

        mock_cross_encoder.assert_called_once_with("cached-model")
        assert mock_model.predict.call_count == 2


# ---------------------------------------------------------------------------
# rerank_with_llm
# ---------------------------------------------------------------------------


class TestRerankWithLLM:
    """Tests for the standalone rerank_with_llm helper."""

    @pytest.mark.asyncio
    async def test_delegates_to_llm_reranker(self):
        """Uses LLMReranker internally."""
        results = _make_results(3)
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="8")

        reranked = await rerank_with_llm("query", results, llm, top_k=2)

        assert len(reranked) == 2
        assert llm.chat.call_count == 3  # One per result

    @pytest.mark.asyncio
    async def test_empty_results(self):
        """Empty input returns empty."""
        llm = AsyncMock()
        reranked = await rerank_with_llm("q", [], llm)
        assert reranked == []
