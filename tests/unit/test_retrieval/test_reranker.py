# tests/unit/test_retrieval/test_reranker.py
"""Unit tests for LLMReranker.

Tests cover:
- Score parsing from LLM responses
- Reranking order
- max_candidates limiting
- Graceful handling of LLM failures
"""

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.reranker import LLMReranker

# =========================================================================
# Mock LLM
# =========================================================================


class MockLLM:
    """Returns a score based on chunk_id pattern."""

    def __init__(self, scores=None):
        self._scores = scores or {}
        self._call_count = 0

    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        self._call_count += 1
        # Extract chunk reference from message and return mapped score
        for key, score in self._scores.items():
            if key in message:
                return str(score)
        return "5"


class FailingLLM:
    async def chat(self, message, *, system=None, session_id=None, enable_rag=False):
        raise RuntimeError("LLM failed")


def _make_result(chunk_id: str, score: float = 0.5) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        content=f"content of {chunk_id}",
        score=score,
        metadata={},
        strategy="test",
    )


# =========================================================================
# Score Parsing
# =========================================================================


class TestScoreParsing:
    """_parse_score handles various LLM output formats."""

    def test_plain_integer(self):
        assert LLMReranker._parse_score("8") == 8.0

    def test_integer_with_text(self):
        assert LLMReranker._parse_score("Score: 7") == 7.0

    def test_clamped_above_10(self):
        assert LLMReranker._parse_score("15") == 10.0

    def test_negative_input_extracts_digits(self):
        # The regex \b(\d+)\b finds "3" in "-3" (minus is not a word char)
        assert LLMReranker._parse_score("-3") == 3.0

    def test_no_number_defaults_to_5(self):
        assert LLMReranker._parse_score("highly relevant") == 5.0

    def test_multiple_numbers_takes_first(self):
        assert LLMReranker._parse_score("I'd rate this 9 out of 10") == 9.0

    def test_zero_score(self):
        assert LLMReranker._parse_score("0") == 0.0


# =========================================================================
# Reranking
# =========================================================================


class TestReranking:
    """Full reranking pipeline."""

    @pytest.mark.asyncio
    async def test_reranks_by_llm_score(self):
        llm = MockLLM(
            scores={
                "content of low": "2",
                "content of high": "9",
                "content of mid": "5",
            }
        )
        reranker = LLMReranker(llm, top_k=3)

        results = [
            _make_result("low", 0.9),  # High original score but low LLM score
            _make_result("high", 0.1),  # Low original score but high LLM score
            _make_result("mid", 0.5),
        ]

        reranked = await reranker.rerank("test query", results)

        assert reranked[0].chunk_id == "high"
        assert reranked[-1].chunk_id == "low"

    @pytest.mark.asyncio
    async def test_respects_top_k(self):
        llm = MockLLM()
        reranker = LLMReranker(llm, top_k=2)

        results = [_make_result(f"c{i}") for i in range(5)]
        reranked = await reranker.rerank("query", results)

        assert len(reranked) == 2

    @pytest.mark.asyncio
    async def test_respects_max_candidates(self):
        llm = MockLLM()
        reranker = LLMReranker(llm, top_k=10, max_candidates=3)

        results = [_make_result(f"c{i}") for i in range(10)]
        reranked = await reranker.rerank("query", results)

        # Only 3 candidates scored, even though 10 were provided
        assert llm._call_count == 3

    @pytest.mark.asyncio
    async def test_strategy_label_updated(self):
        llm = MockLLM()
        reranker = LLMReranker(llm, top_k=1)

        results = [_make_result("c1")]
        reranked = await reranker.rerank("query", results)

        assert reranked[0].strategy.startswith("reranked_")

    @pytest.mark.asyncio
    async def test_scores_normalised_to_0_1(self):
        llm = MockLLM(scores={"content of c1": "8"})
        reranker = LLMReranker(llm, top_k=1)

        results = [_make_result("c1")]
        reranked = await reranker.rerank("query", results)

        assert reranked[0].score == 0.8  # 8/10


class TestRerankerFailure:
    """Graceful handling when LLM scoring fails."""

    @pytest.mark.asyncio
    async def test_llm_failure_preserves_original(self):
        reranker = LLMReranker(FailingLLM(), top_k=3)

        original = [_make_result("c1", 0.9), _make_result("c2", 0.5)]
        reranked = await reranker.rerank("query", original)

        # Original results should be preserved (not lost)
        assert len(reranked) == 2
        assert reranked[0].score == 0.9  # Original score kept
