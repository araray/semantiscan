# semantiscan/retrieval/reranker.py
"""
Reranking pipeline for improving retrieval precision.

Phase 2 implements the LLM-based reranker (works immediately via
existing ``LLMProtocol``).  Cross-encoder reranker is deferred to
Phase 4 (requires ``sentence-transformers`` dependency).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 23 (Reranking Pipeline)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..models.queries import RetrievalResult
from ..protocols import LLMProtocol

logger = logging.getLogger(__name__)

_RERANK_SYSTEM = (
    "You are a relevance scoring assistant. You will be given a query and "
    "a code/text snippet. Rate the relevance of the snippet to the query "
    "on a scale from 0 to 10, where 0 = completely irrelevant and "
    "10 = perfectly answers the query. Respond with ONLY a single integer."
)

_RERANK_USER = "Query: {query}\n\nSnippet:\n{content}\n\nRelevance score (0-10):"


class LLMReranker:
    """Reranks retrieval results using LLM-as-judge scoring.

    For each ``(query, chunk)`` pair the LLM assigns a relevance
    score (0–10).  Results are re-sorted by the LLM score.

    Args:
        llm: LLM for scoring.
        top_k: Number of results to keep after reranking.
        max_candidates: Maximum candidates to send to the LLM
            (to limit cost).  Default is 20.

    Example::

        reranker = LLMReranker(llm, top_k=5, max_candidates=20)
        reranked = await reranker.rerank(query, results)
    """

    def __init__(
        self,
        llm: LLMProtocol,
        top_k: int = 5,
        max_candidates: int = 20,
    ) -> None:
        self.llm = llm
        self.top_k = top_k
        self.max_candidates = max_candidates

    async def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Rerank results using LLM-as-judge.

        Args:
            query: The user's query.
            results: Candidate results to rerank.

        Returns:
            Reranked list of ``RetrievalResult`` (top_k items).
        """
        candidates = results[: self.max_candidates]
        scored: List[RetrievalResult] = []

        for result in candidates:
            try:
                prompt = _RERANK_USER.format(
                    query=query,
                    content=result.content[:1500],  # Truncate long chunks
                )
                response = await self.llm.chat(
                    prompt,
                    system=_RERANK_SYSTEM,
                    enable_rag=False,
                )
                # Parse integer score
                score = self._parse_score(response)
                scored.append(
                    RetrievalResult(
                        chunk_id=result.chunk_id,
                        content=result.content,
                        score=score / 10.0,  # Normalise to [0, 1]
                        metadata=result.metadata,
                        strategy=f"reranked_{result.strategy}",
                    )
                )
            except Exception as e:
                logger.warning(
                    "LLM reranking failed for chunk %s: %s",
                    result.chunk_id,
                    e,
                )
                # Keep original score on failure
                scored.append(result)

        # Sort by reranked score descending
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[: self.top_k]

    @staticmethod
    def _parse_score(response: str) -> float:
        """Extract numeric score from LLM response.

        Tolerant of surrounding text; extracts the first integer found.

        Args:
            response: Raw LLM response text.

        Returns:
            Score clamped to [0, 10].
        """
        import re

        match = re.search(r"\b(\d+)\b", response.strip())
        if match:
            return float(min(max(int(match.group(1)), 0), 10))
        # Default to mid-range if parsing fails
        logger.debug("Could not parse reranker score from: %s", response[:100])
        return 5.0
