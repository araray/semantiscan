# semantiscan/retrieval/reranker.py
"""
Result reranking pipeline for improving retrieval precision.

Supports two reranking approaches:

1. **Cross-encoder** (lightweight, fast) — uses a small model to score
   query-document pairs jointly.  Requires ``sentence-transformers``.
   Recommended models:
   - ``cross-encoder/ms-marco-MiniLM-L-12-v2`` (22 MB, fast)
   - ``BAAI/bge-reranker-v2-m3`` (568 MB, multilingual)
   - ``mixedbread-ai/mxbai-rerank-xsmall-v1`` (4 MB, ultra-light)

2. **LLM-as-judge** (heavy, most accurate) — uses an LLM to evaluate
   relevance of each result.  Reserved for high-stakes queries.

References:
    - SEMANTISCAN_SPECIFICATION.md §23 (Reranking Pipeline)
"""

from __future__ import annotations

import asyncio
import logging
import time

from ..models.queries import RetrievalResult
from ..protocols import LLMProtocol

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-encoder availability probe
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import CrossEncoder as _CrossEncoder

    HAS_CROSS_ENCODER = True
except ImportError:
    HAS_CROSS_ENCODER = False
    logger.debug("sentence-transformers not available; cross-encoder reranking disabled")

_RERANK_SYSTEM = (
    "You are a relevance scoring assistant. You will be given a query and "
    "a code/text snippet. Rate the relevance of the snippet to the query "
    "on a scale from 0 to 10, where 0 = completely irrelevant and "
    "10 = perfectly answers the query. Respond with ONLY a single integer."
)

_RERANK_USER = "Query: {query}\n\nSnippet:\n{content}\n\nRelevance score (0-10):"


DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"


class CrossEncoderReranker:
    """Cached cross-encoder reranker with an explicit warm-up lifecycle."""

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._warmup_lock = asyncio.Lock()

    @property
    def is_warmed_up(self) -> bool:
        """Return whether the cross-encoder model is loaded."""
        return self._model is not None

    async def warm_up(self) -> None:
        """Load the cross-encoder model once, off the event loop."""
        if self._model is not None:
            return
        if not HAS_CROSS_ENCODER:
            raise RuntimeError("sentence-transformers is not installed")

        async with self._warmup_lock:
            if self._model is not None:
                return
            start = time.monotonic()
            self._model = await asyncio.to_thread(_CrossEncoder, self.model_name)
            duration_ms = (time.monotonic() - start) * 1000
            logger.info(
                "Cross-encoder reranker '%s' warmed up in %.0f ms",
                self.model_name,
                duration_ms,
            )

    async def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Rerank retrieval results using the warmed cross-encoder model."""
        if not results:
            return results

        await self.warm_up()
        if self._model is None:
            raise RuntimeError("cross-encoder model failed to warm up")

        pairs = [(query, r.content) for r in results]
        scores = await asyncio.to_thread(self._model.predict, pairs)
        scored_results = list(zip(results, scores, strict=False))
        scored_results.sort(key=lambda x: float(x[1]), reverse=True)

        reranked: list[RetrievalResult] = []
        for result, score in scored_results[:top_k]:
            reranked.append(
                RetrievalResult(
                    chunk_id=result.chunk_id,
                    content=result.content,
                    score=float(score),
                    metadata={
                        **result.metadata,
                        "original_score": result.score,
                        "reranker": self.model_name,
                    },
                    strategy=f"reranked({result.strategy})",
                )
            )

        return reranked


_CROSS_ENCODER_RERANKERS: dict[str, CrossEncoderReranker] = {}


def get_cross_encoder_reranker(
    model_name: str | None = None,
) -> CrossEncoderReranker:
    """Return the cached cross-encoder reranker for *model_name*."""
    resolved_model = model_name or DEFAULT_CROSS_ENCODER_MODEL
    reranker = _CROSS_ENCODER_RERANKERS.get(resolved_model)
    if reranker is None:
        reranker = CrossEncoderReranker(resolved_model)
        _CROSS_ENCODER_RERANKERS[resolved_model] = reranker
    return reranker


async def warm_up_cross_encoder(model_name: str | None = None) -> CrossEncoderReranker:
    """Warm and return the cached cross-encoder reranker for *model_name*."""
    reranker = get_cross_encoder_reranker(model_name)
    await reranker.warm_up()
    return reranker


def clear_cross_encoder_reranker_cache() -> None:
    """Clear cached cross-encoder rerankers, primarily for tests."""
    _CROSS_ENCODER_RERANKERS.clear()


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
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Rerank results using LLM-as-judge.

        Args:
            query: The user's query.
            results: Candidate results to rerank.

        Returns:
            Reranked list of ``RetrievalResult`` (top_k items).
        """
        candidates = results[: self.max_candidates]
        scored: list[RetrievalResult] = []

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


# ---------------------------------------------------------------------------
# Cross-encoder reranking (Phase 4)
# ---------------------------------------------------------------------------


async def rerank_with_cross_encoder(
    query: str,
    results: list[RetrievalResult],
    *,
    model_name: str | None = None,
    top_k: int = 5,
) -> list[RetrievalResult]:
    """Rerank results using a cross-encoder model.

    Cross-encoders process (query, document) pairs jointly, producing
    more accurate relevance scores than embedding similarity alone.

    Args:
        query: The search query.
        results: Initial retrieval results to rerank.
        model_name: Cross-encoder model to use.  When *None*,
            falls back to :data:`DEFAULT_CROSS_ENCODER_MODEL`.
        top_k: Number of results to return after reranking.

    Returns:
        Reranked results, top_k best.  Falls back to truncated
        input on any failure.

    References:
        - SEMANTISCAN_SPECIFICATION.md §23.2
    """
    if not results:
        return results

    # Resolve None → module default (callers may pass None explicitly)
    if model_name is None:
        model_name = DEFAULT_CROSS_ENCODER_MODEL

    if not HAS_CROSS_ENCODER:
        logger.warning(
            "sentence-transformers not installed; "
            "cross-encoder reranking unavailable, returning top_k as-is"
        )
        return results[:top_k]

    try:
        reranker = get_cross_encoder_reranker(model_name)
        return await reranker.rerank(query, results, top_k=top_k)

    except ImportError:
        logger.warning("sentence-transformers not installed, skipping reranking")
        return results[:top_k]
    except Exception as e:
        logger.error("Cross-encoder reranking failed: %s", e)
        return results[:top_k]


# ---------------------------------------------------------------------------
# Standalone LLM reranking helper (Phase 4)
# ---------------------------------------------------------------------------


async def rerank_with_llm(
    query: str,
    results: list[RetrievalResult],
    llm: LLMProtocol,
    *,
    top_k: int = 5,
) -> list[RetrievalResult]:
    """Rerank results using an LLM as a relevance judge.

    Convenience wrapper around ``LLMReranker`` for one-shot usage.

    Args:
        query: The search query.
        results: Results to rerank.
        llm: LLM protocol for scoring.
        top_k: Number to return.

    Returns:
        Reranked results.

    References:
        - SEMANTISCAN_SPECIFICATION.md §23.2
    """
    reranker = LLMReranker(llm, top_k=top_k, max_candidates=len(results))
    return await reranker.rerank(query, results)
