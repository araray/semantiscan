# semantiscan/evaluation/ragas.py
"""
RAGAS-style reference-free RAG evaluation.

Implements four core metrics inspired by the RAGAS framework
(Retrieval-Augmented Generation Assessment) that assess RAG
pipeline quality **without** requiring ground-truth answers:

- **Context Precision**: Are the retrieved chunks relevant to the query?
- **Context Recall**: Does the answer cover the information in the context?
- **Faithfulness**: Is the answer grounded in (supported by) the context?
- **Answer Relevance**: Does the answer actually address the query?

All metrics use an LLM-as-judge approach: an LLM evaluates the
quality of retrieval and generation rather than comparing against
a gold standard.

Usage::

    from semantiscan.evaluation.ragas import RAGASEvaluator

    evaluator = RAGASEvaluator(llm=my_llm_adapter)
    result = await evaluator.evaluate(
        query="How does authentication work?",
        answer="The auth module uses JWT tokens...",
        contexts=["auth.py: class AuthManager ..."],
    )
    print(result)
    # RAGASResult(context_precision=0.9, faithfulness=0.85, ...)

References:
    - SEMANTISCAN_SPECIFICATION.md §54 (RAG Evaluation Framework)
    - Es, Rahmad, et al. "RAGAS: Automated Evaluation of RAG" (2023)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

__all__ = [
    "RAGASResult",
    "RAGASEvaluator",
]


# ── Data Models ──────────────────────────────────────────────────────


@dataclass
class RAGASResult:
    """Result of a RAGAS-style evaluation.

    Attributes:
        context_precision: Fraction of retrieved contexts that are
            relevant to the query (0–1).
        context_recall: Fraction of answer claims that can be
            attributed to the retrieved contexts (0–1).
        faithfulness: Fraction of answer statements that are
            supported by the context (0–1).
        answer_relevance: How well the answer addresses the query
            (0–1).
        overall: Harmonic mean of all four metrics.
        details: Per-context and per-claim breakdown for debugging.
    """

    context_precision: float = 0.0
    context_recall: float = 0.0
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    overall: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Compute the overall score as harmonic mean."""
        scores = [
            self.context_precision,
            self.context_recall,
            self.faithfulness,
            self.answer_relevance,
        ]
        nonzero = [s for s in scores if s > 0]
        if nonzero:
            self.overall = len(nonzero) / sum(1.0 / s for s in nonzero)
        else:
            self.overall = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict."""
        return {
            "context_precision": round(self.context_precision, 4),
            "context_recall": round(self.context_recall, 4),
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevance": round(self.answer_relevance, 4),
            "overall": round(self.overall, 4),
            "details": self.details,
        }


# ── LLM Judge Protocol ──────────────────────────────────────────────


@runtime_checkable
class LLMJudgeProtocol(Protocol):
    """Minimal protocol for the LLM used as judge."""

    async def chat(
        self,
        message: str,
        *,
        system: str | None = None,
        enable_rag: bool = False,
    ) -> str:
        """Send a chat message and return the response."""
        ...


# ── Evaluator ────────────────────────────────────────────────────────


class RAGASEvaluator:
    """RAGAS-style reference-free RAG evaluator.

    Uses an LLM-as-judge to assess retrieval and generation quality
    along four dimensions.

    Args:
        llm: An LLM adapter conforming to :class:`LLMJudgeProtocol`.
    """

    def __init__(self, llm: LLMJudgeProtocol) -> None:
        self._llm = llm

    async def evaluate(
        self,
        query: str,
        answer: str,
        contexts: list[str],
    ) -> RAGASResult:
        """Run full RAGAS evaluation.

        Args:
            query: The user's original question.
            answer: The generated answer from the RAG pipeline.
            contexts: Retrieved context chunks (text content).

        Returns:
            :class:`RAGASResult` with all four metrics.
        """
        if not contexts:
            return RAGASResult(details={"error": "no contexts provided"})

        # Run all four evaluations concurrently would be ideal,
        # but we do them sequentially to avoid rate-limiting.
        cp = await self.evaluate_context_precision(query, contexts)
        cr = await self.evaluate_context_recall(query, answer, contexts)
        faith = await self.evaluate_faithfulness(answer, contexts)
        rel = await self.evaluate_answer_relevance(query, answer)

        return RAGASResult(
            context_precision=cp["score"],
            context_recall=cr["score"],
            faithfulness=faith["score"],
            answer_relevance=rel["score"],
            details={
                "context_precision": cp,
                "context_recall": cr,
                "faithfulness": faith,
                "answer_relevance": rel,
            },
        )

    # ── Individual Metrics ───────────────────────────────────────────

    async def evaluate_context_precision(self, query: str, contexts: list[str]) -> dict[str, Any]:
        """Context Precision: are the retrieved chunks relevant?

        The LLM judges each chunk's relevance to the query.

        Returns:
            Dict with ``"score"`` (0–1) and ``"per_context"`` details.
        """
        if not contexts:
            return {"score": 0.0, "per_context": []}

        per_context: list[dict[str, Any]] = []
        relevant_count = 0

        for i, ctx in enumerate(contexts):
            prompt = (
                f"Judge whether the following context is relevant to the query.\n\n"
                f"Query: {query}\n\n"
                f"Context:\n{ctx[:2000]}\n\n"
                f'Respond with ONLY a JSON object: {{"relevant": true/false, "reason": "brief explanation"}}'
            )

            result = await self._llm_judge(prompt)
            is_relevant = result.get("relevant", False)
            if is_relevant:
                relevant_count += 1
            per_context.append(
                {
                    "index": i,
                    "relevant": is_relevant,
                    "reason": result.get("reason", ""),
                }
            )

        score = relevant_count / len(contexts) if contexts else 0.0
        return {"score": score, "per_context": per_context}

    async def evaluate_context_recall(
        self, query: str, answer: str, contexts: list[str]
    ) -> dict[str, Any]:
        """Context Recall: does the answer cover what's in the context?

        Checks whether each answer claim can be attributed to a context.

        Returns:
            Dict with ``"score"`` (0–1) and ``"claims"`` details.
        """
        # Step 1: Extract claims from the answer
        claims = await self._extract_claims(answer)
        if not claims:
            return {"score": 0.0, "claims": []}

        # Step 2: For each claim, check if it's supported by contexts
        combined_context = "\n---\n".join(c[:1000] for c in contexts)
        supported_count = 0
        claim_results: list[dict[str, Any]] = []

        for claim in claims:
            prompt = (
                f"Is the following claim supported by the context?\n\n"
                f"Claim: {claim}\n\n"
                f"Context:\n{combined_context[:3000]}\n\n"
                f'Respond with ONLY a JSON object: {{"supported": true/false, "reason": "brief explanation"}}'
            )
            result = await self._llm_judge(prompt)
            is_supported = result.get("supported", False)
            if is_supported:
                supported_count += 1
            claim_results.append(
                {
                    "claim": claim,
                    "supported": is_supported,
                    "reason": result.get("reason", ""),
                }
            )

        score = supported_count / len(claims) if claims else 0.0
        return {"score": score, "claims": claim_results}

    async def evaluate_faithfulness(self, answer: str, contexts: list[str]) -> dict[str, Any]:
        """Faithfulness: is the answer grounded in the context?

        Checks that the answer doesn't hallucinate beyond the context.

        Returns:
            Dict with ``"score"`` (0–1) and ``"statements"`` details.
        """
        # Extract factual statements from the answer
        statements = await self._extract_claims(answer)
        if not statements:
            return {"score": 1.0, "statements": []}  # No claims = trivially faithful

        combined_context = "\n---\n".join(c[:1000] for c in contexts)
        grounded_count = 0
        stmt_results: list[dict[str, Any]] = []

        for stmt in statements:
            prompt = (
                f"Can the following statement be inferred from the context? "
                f"Answer 'true' ONLY if the context contains enough information "
                f"to support the statement.\n\n"
                f"Statement: {stmt}\n\n"
                f"Context:\n{combined_context[:3000]}\n\n"
                f'Respond with ONLY a JSON object: {{"grounded": true/false, "reason": "brief explanation"}}'
            )
            result = await self._llm_judge(prompt)
            is_grounded = result.get("grounded", False)
            if is_grounded:
                grounded_count += 1
            stmt_results.append(
                {
                    "statement": stmt,
                    "grounded": is_grounded,
                    "reason": result.get("reason", ""),
                }
            )

        score = grounded_count / len(statements) if statements else 0.0
        return {"score": score, "statements": stmt_results}

    async def evaluate_answer_relevance(self, query: str, answer: str) -> dict[str, Any]:
        """Answer Relevance: does the answer address the query?

        Returns:
            Dict with ``"score"`` (0–1) and ``"reason"``.
        """
        prompt = (
            f"Rate how well the following answer addresses the query.\n\n"
            f"Query: {query}\n\n"
            f"Answer: {answer[:2000]}\n\n"
            f"Respond with ONLY a JSON object: "
            f'{{"score": <float 0.0-1.0>, "reason": "brief explanation"}}'
        )
        result = await self._llm_judge(prompt)
        score = float(result.get("score", 0.0))
        # Clamp to [0, 1]
        score = max(0.0, min(1.0, score))
        return {"score": score, "reason": result.get("reason", "")}

    # ── Private Helpers ──────────────────────────────────────────────

    async def _extract_claims(self, text: str) -> list[str]:
        """Extract factual claims/statements from text using LLM.

        Returns:
            List of claim strings.
        """
        prompt = (
            f"Extract the key factual claims from the following text.\n\n"
            f"Text: {text[:2000]}\n\n"
            f'Respond with ONLY a JSON object: {{"claims": ["claim1", "claim2", ...]}}'
        )
        result = await self._llm_judge(prompt)
        claims = result.get("claims", [])
        if isinstance(claims, list):
            return [str(c) for c in claims if c]
        return []

    async def _llm_judge(self, prompt: str) -> dict[str, Any]:
        """Send a judging prompt to the LLM and parse the JSON response.

        Handles parse failures gracefully by returning a default dict.

        Args:
            prompt: The evaluation prompt.

        Returns:
            Parsed JSON dict from the LLM response.
        """
        try:
            response = await self._llm.chat(
                message=prompt,
                system=(
                    "You are an evaluation judge. Respond with ONLY valid JSON, "
                    "no markdown, no explanation, no code fences."
                ),
                enable_rag=False,
            )
            return self._parse_json(response)
        except Exception as e:
            logger.warning("LLM judge call failed: %s", e)
            return {"error": str(e)}

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Parse JSON from LLM response, stripping code fences if present.

        Args:
            text: Raw LLM response text.

        Returns:
            Parsed dict, or ``{"error": ...}`` on failure.
        """
        # Strip markdown code fences
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # Remove ```json or ``` prefix and trailing ```
            lines = cleaned.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.debug("JSON parse failed for LLM response: %s", e)
            return {"error": f"JSON parse failed: {e}", "raw": text[:200]}
