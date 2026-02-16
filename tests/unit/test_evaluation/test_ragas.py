# tests/unit/test_evaluation/test_ragas.py
"""
Tests for semantiscan.evaluation.ragas — RAGAS-style RAG evaluation.

Tests use a mock LLM judge that returns deterministic JSON responses
to verify the evaluation logic without real LLM calls.

References:
    - SEMANTISCAN_SPECIFICATION.md §54 (RAG Evaluation Framework)
"""

from __future__ import annotations

import json

import pytest

from semantiscan.evaluation.ragas import RAGASEvaluator, RAGASResult

# ── Mock LLM Judge ───────────────────────────────────────────────────


class MockLLMJudge:
    """Deterministic LLM judge for testing.

    Accepts a list of responses that will be returned in order.
    Each response is a dict that gets JSON-serialised.
    """

    def __init__(self, responses: list[dict] | None = None):
        self._responses = list(responses or [])
        self._call_count = 0
        self.prompts: list[str] = []

    async def chat(
        self,
        message: str,
        *,
        system: str | None = None,
        enable_rag: bool = False,
    ) -> str:
        self.prompts.append(message)
        if self._call_count < len(self._responses):
            resp = self._responses[self._call_count]
        else:
            resp = {"error": "no more mock responses"}
        self._call_count += 1
        return json.dumps(resp)


class FailingLLMJudge:
    """LLM judge that always raises exceptions."""

    async def chat(self, message: str, **kwargs) -> str:
        raise RuntimeError("LLM service unavailable")


class MarkdownLLMJudge:
    """LLM judge that wraps JSON in markdown code fences."""

    def __init__(self, response: dict):
        self._response = response

    async def chat(self, message: str, **kwargs) -> str:
        return f"```json\n{json.dumps(self._response)}\n```"


# ── RAGASResult ──────────────────────────────────────────────────────


class TestRAGASResult:
    """Tests for the RAGASResult dataclass."""

    def test_harmonic_mean_all_equal(self):
        """When all scores are equal, overall = that score."""
        r = RAGASResult(
            context_precision=0.8,
            context_recall=0.8,
            faithfulness=0.8,
            answer_relevance=0.8,
        )
        assert r.overall == pytest.approx(0.8)

    def test_harmonic_mean_all_zero(self):
        """All zeros → overall = 0.0."""
        r = RAGASResult()
        assert r.overall == 0.0

    def test_harmonic_mean_one_zero(self):
        """Harmonic mean skips zeros (uses only nonzero)."""
        r = RAGASResult(
            context_precision=1.0,
            context_recall=0.0,  # zero
            faithfulness=1.0,
            answer_relevance=1.0,
        )
        # H-mean of [1.0, 1.0, 1.0] = 1.0
        assert r.overall == pytest.approx(1.0)

    def test_harmonic_mean_mixed(self):
        """Known mixed values: H(0.5, 1.0) = 2/(1/0.5 + 1/1.0) = 2/3."""
        r = RAGASResult(
            context_precision=0.5,
            context_recall=0.0,
            faithfulness=1.0,
            answer_relevance=0.0,
        )
        expected = 2 / (1 / 0.5 + 1 / 1.0)  # = 2/3
        assert r.overall == pytest.approx(expected)

    def test_to_dict(self):
        """to_dict() returns rounded values."""
        r = RAGASResult(
            context_precision=0.12345,
            context_recall=0.67891,
            faithfulness=0.99999,
            answer_relevance=0.50001,
        )
        d = r.to_dict()
        assert d["context_precision"] == 0.1235
        assert d["faithfulness"] == 1.0
        assert "overall" in d
        assert "details" in d


# ── Context Precision ────────────────────────────────────────────────


class TestContextPrecision:
    """Tests for evaluate_context_precision."""

    @pytest.mark.asyncio
    async def test_all_relevant(self):
        """All contexts relevant → score = 1.0."""
        judge = MockLLMJudge(
            [
                {"relevant": True, "reason": "matches query"},
                {"relevant": True, "reason": "matches query"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_context_precision(
            query="How does auth work?",
            contexts=["Auth module uses JWT", "Login requires password"],
        )
        assert result["score"] == 1.0
        assert len(result["per_context"]) == 2

    @pytest.mark.asyncio
    async def test_none_relevant(self):
        """No relevant contexts → score = 0.0."""
        judge = MockLLMJudge(
            [
                {"relevant": False, "reason": "unrelated"},
                {"relevant": False, "reason": "unrelated"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_context_precision(
            query="How does auth work?",
            contexts=["Weather is nice", "Cats are cute"],
        )
        assert result["score"] == 0.0

    @pytest.mark.asyncio
    async def test_partial_relevance(self):
        """1 of 2 relevant → score = 0.5."""
        judge = MockLLMJudge(
            [
                {"relevant": True, "reason": "relevant"},
                {"relevant": False, "reason": "off-topic"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_context_precision(
            query="auth",
            contexts=["auth code", "weather code"],
        )
        assert result["score"] == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_empty_contexts(self):
        """Empty context list → score = 0.0."""
        evaluator = RAGASEvaluator(llm=MockLLMJudge())
        result = await evaluator.evaluate_context_precision("query", [])
        assert result["score"] == 0.0


# ── Context Recall ───────────────────────────────────────────────────


class TestContextRecall:
    """Tests for evaluate_context_recall."""

    @pytest.mark.asyncio
    async def test_all_claims_supported(self):
        """All claims supported → score = 1.0."""
        judge = MockLLMJudge(
            [
                # First call: extract claims
                {"claims": ["JWT is used", "Passwords are hashed"]},
                # Then check each claim
                {"supported": True, "reason": "found in context"},
                {"supported": True, "reason": "found in context"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_context_recall(
            query="auth",
            answer="Auth uses JWT. Passwords are hashed.",
            contexts=["Auth module: JWT tokens, bcrypt passwords"],
        )
        assert result["score"] == 1.0

    @pytest.mark.asyncio
    async def test_no_claims_supported(self):
        """No claims supported → score = 0.0."""
        judge = MockLLMJudge(
            [
                {"claims": ["claim1", "claim2"]},
                {"supported": False, "reason": "not in context"},
                {"supported": False, "reason": "not in context"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_context_recall(
            query="q",
            answer="a",
            contexts=["c"],
        )
        assert result["score"] == 0.0

    @pytest.mark.asyncio
    async def test_no_claims_extracted(self):
        """No claims extracted from answer → score = 0.0."""
        judge = MockLLMJudge([{"claims": []}])
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_context_recall(
            query="q",
            answer="...",
            contexts=["c"],
        )
        assert result["score"] == 0.0


# ── Faithfulness ─────────────────────────────────────────────────────


class TestFaithfulness:
    """Tests for evaluate_faithfulness."""

    @pytest.mark.asyncio
    async def test_fully_grounded(self):
        """All statements grounded → score = 1.0."""
        judge = MockLLMJudge(
            [
                {"claims": ["statement A"]},
                {"grounded": True, "reason": "found"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_faithfulness(
            answer="Statement A.",
            contexts=["Source for A"],
        )
        assert result["score"] == 1.0

    @pytest.mark.asyncio
    async def test_hallucination(self):
        """Ungrounded statement → score = 0.0."""
        judge = MockLLMJudge(
            [
                {"claims": ["hallucinated fact"]},
                {"grounded": False, "reason": "not in context"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_faithfulness(
            answer="Hallucinated fact.",
            contexts=["Unrelated context"],
        )
        assert result["score"] == 0.0

    @pytest.mark.asyncio
    async def test_no_claims_trivially_faithful(self):
        """No claims extracted → trivially faithful (1.0)."""
        judge = MockLLMJudge([{"claims": []}])
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_faithfulness(
            answer="",
            contexts=["context"],
        )
        assert result["score"] == 1.0


# ── Answer Relevance ─────────────────────────────────────────────────


class TestAnswerRelevance:
    """Tests for evaluate_answer_relevance."""

    @pytest.mark.asyncio
    async def test_highly_relevant(self):
        """LLM rates answer as highly relevant."""
        judge = MockLLMJudge([{"score": 0.95, "reason": "directly answers"}])
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_answer_relevance(
            query="What is X?",
            answer="X is ...",
        )
        assert result["score"] == pytest.approx(0.95)

    @pytest.mark.asyncio
    async def test_irrelevant_answer(self):
        """LLM rates answer as irrelevant."""
        judge = MockLLMJudge([{"score": 0.1, "reason": "off-topic"}])
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_answer_relevance(
            query="What is X?",
            answer="The weather is nice.",
        )
        assert result["score"] == pytest.approx(0.1)

    @pytest.mark.asyncio
    async def test_score_clamped_high(self):
        """Scores > 1.0 are clamped to 1.0."""
        judge = MockLLMJudge([{"score": 1.5, "reason": "overshot"}])
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_answer_relevance("q", "a")
        assert result["score"] == 1.0

    @pytest.mark.asyncio
    async def test_score_clamped_low(self):
        """Scores < 0.0 are clamped to 0.0."""
        judge = MockLLMJudge([{"score": -0.5, "reason": "negative"}])
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_answer_relevance("q", "a")
        assert result["score"] == 0.0


# ── Full Evaluation ──────────────────────────────────────────────────


class TestFullEvaluation:
    """Tests for the top-level evaluate() method."""

    @pytest.mark.asyncio
    async def test_full_pipeline(self):
        """Full evaluation returns a populated RAGASResult."""
        judge = MockLLMJudge(
            [
                # context_precision: 1 context
                {"relevant": True, "reason": "yes"},
                # context_recall: extract claims, then check
                {"claims": ["fact A"]},
                {"supported": True, "reason": "found"},
                # faithfulness: extract claims, then check
                {"claims": ["fact A"]},
                {"grounded": True, "reason": "grounded"},
                # answer_relevance
                {"score": 0.9, "reason": "good"},
            ]
        )
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate(
            query="What is X?",
            answer="Fact A.",
            contexts=["Source for A"],
        )
        assert isinstance(result, RAGASResult)
        assert result.context_precision == 1.0
        assert result.context_recall == 1.0
        assert result.faithfulness == 1.0
        assert result.answer_relevance == pytest.approx(0.9)
        assert result.overall > 0.0

    @pytest.mark.asyncio
    async def test_empty_contexts_returns_error(self):
        """Empty contexts → result with error detail."""
        evaluator = RAGASEvaluator(llm=MockLLMJudge())
        result = await evaluator.evaluate(
            query="q",
            answer="a",
            contexts=[],
        )
        assert result.overall == 0.0
        assert "error" in result.details


# ── Error Handling ───────────────────────────────────────────────────


class TestErrorHandling:
    """Tests for graceful degradation when LLM fails."""

    @pytest.mark.asyncio
    async def test_llm_failure_graceful(self):
        """LLM exception → returns error dict, doesn't crash."""
        evaluator = RAGASEvaluator(llm=FailingLLMJudge())
        result = await evaluator.evaluate_answer_relevance("q", "a")
        # Should not raise; returns default score
        assert result["score"] == 0.0

    @pytest.mark.asyncio
    async def test_markdown_fenced_json(self):
        """LLM wraps JSON in markdown fences → still parsed."""
        judge = MarkdownLLMJudge({"score": 0.85, "reason": "good"})
        evaluator = RAGASEvaluator(llm=judge)
        result = await evaluator.evaluate_answer_relevance("q", "a")
        assert result["score"] == pytest.approx(0.85)


# ── JSON Parsing ─────────────────────────────────────────────────────


class TestJSONParsing:
    """Tests for _parse_json static method."""

    def test_clean_json(self):
        result = RAGASEvaluator._parse_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_with_code_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = RAGASEvaluator._parse_json(text)
        assert result == {"key": "value"}

    def test_json_with_bare_fence(self):
        text = '```\n{"key": 42}\n```'
        result = RAGASEvaluator._parse_json(text)
        assert result == {"key": 42}

    def test_invalid_json(self):
        result = RAGASEvaluator._parse_json("not json at all")
        assert "error" in result

    def test_empty_string(self):
        result = RAGASEvaluator._parse_json("")
        assert "error" in result
