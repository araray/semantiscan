# semantiscan/core/retrieval/reranker.py
"""
Result Reranking Module.

Provides reranking strategies to improve retrieval precision by
re-scoring initial retrieval results with a more expensive model.

Strategies:
    - CrossEncoderReranker: Uses a cross-encoder model (sentence-transformers)
      to compute query-document relevance scores.  Requires the optional
      ``sentence-transformers`` package.
    - LLMReranker: Uses an LLM to judge relevance (slower but no extra deps).
    - ScoreNormalizationReranker: Lightweight fallback that normalizes and
      diversity-samples without any external model.

The ``rerank_results()`` convenience function auto-selects the best available
strategy based on installed dependencies and configuration.

Example::

    from semantiscan.core.retrieval.reranker import rerank_results

    reranked = await rerank_results(
        query="How does authentication work?",
        results=initial_results,
        top_k=5,
    )
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from semantiscan.models.retrieval import RetrievalMethod, RetrievalResult

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency probes
# ---------------------------------------------------------------------------

_CROSS_ENCODER_AVAILABLE = False
try:
    from sentence_transformers import CrossEncoder  # type: ignore[import-untyped]

    _CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CrossEncoder = None  # type: ignore[assignment,misc]

_LLMCORE_AVAILABLE = False
try:
    from llmcore.providers.base import Message as _LLMMessage  # type: ignore[import-untyped]
    from llmcore.providers.base import (
        MessageRole as _LLMMessageRole,  # type: ignore[import-untyped]
    )

    _LLMCORE_AVAILABLE = True
except ImportError:
    from dataclasses import dataclass as _dataclass
    from enum import Enum as _Enum

    class _LLMMessageRole(str, _Enum):  # type: ignore[no-redef]
        """Minimal fallback so tests can mock llm_provider without llmcore."""

        SYSTEM = "system"
        USER = "user"
        ASSISTANT = "assistant"

    @_dataclass
    class _LLMMessage:  # type: ignore[no-redef]
        """Minimal fallback for ``Message``."""

        role: _LLMMessageRole  # type: ignore[assignment]
        content: str


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class RerankerBase(ABC):
    """Abstract base class for reranking strategies."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """Rerank *results* for *query* and return the top *top_k*.

        Implementations MUST:
        - set ``rerank_score`` on every returned result
        - set ``retrieval_method`` to ``RetrievalMethod.RERANKED``
        - return results sorted by ``rerank_score`` descending
        """
        ...


# ---------------------------------------------------------------------------
# CrossEncoder reranker
# ---------------------------------------------------------------------------


class CrossEncoderReranker(RerankerBase):
    """Rerank with a sentence-transformers ``CrossEncoder``.

    Uses a cross-encoder model (e.g. ``cross-encoder/ms-marco-MiniLM-L-6-v2``)
    to compute pairwise query-document relevance scores.  This is the highest
    quality reranking option but requires ``sentence-transformers`` installed.

    Args:
        model_name: HuggingFace model id for a CrossEncoder.
        device: Torch device string (``"cpu"``, ``"cuda"``, etc.).
        batch_size: Prediction batch size.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        if not _CROSS_ENCODER_AVAILABLE:
            raise ImportError(
                "CrossEncoderReranker requires sentence-transformers. "
                "Install with: pip install sentence-transformers"
            )
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: CrossEncoder | None = None
        self._device = device
        logger.info("CrossEncoderReranker: model=%s device=%s", model_name, device)

    def _get_model(self) -> CrossEncoder:
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            logger.info("Loading cross-encoder model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name, device=self._device)
        return self._model

    async def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """Rerank *results* using cross-encoder pairwise scoring.

        Runs the cross-encoder inference in a thread pool to avoid blocking
        the event loop.
        """
        if not results:
            return []

        model = self._get_model()
        pairs = [(query, r.content) for r in results]

        start = time.monotonic()

        # Run in executor since predict() is CPU-bound
        loop = asyncio.get_running_loop()
        scores: list[float] = await loop.run_in_executor(
            None,
            lambda: model.predict(pairs, batch_size=self.batch_size).tolist(),
        )

        elapsed_ms = (time.monotonic() - start) * 1000
        logger.info(
            "CrossEncoder reranked %d results in %.1fms",
            len(results),
            elapsed_ms,
        )

        # Annotate and sort
        scored = list(zip(results, scores))
        scored.sort(key=lambda pair: pair[1], reverse=True)

        reranked: list[RetrievalResult] = []
        for result, score in scored[:top_k]:
            result.rerank_score = float(score)
            result.retrieval_method = RetrievalMethod.RERANKED.value
            # Update the primary score to the rerank score for downstream
            result.score = float(score)
            reranked.append(result)

        return reranked


# ---------------------------------------------------------------------------
# LLM-based reranker
# ---------------------------------------------------------------------------


class LLMReranker(RerankerBase):
    """Rerank using an LLM to judge relevance.

    Sends a batch prompt asking the model to rate each document's relevance
    to the query on a 0–10 scale.  Slower and costlier than cross-encoder
    but needs no extra Python dependencies.

    Args:
        llm_provider: An object with an async ``complete(messages, ...)`` method
            (e.g. an llmcore provider instance).
        model: Model identifier for the LLM.
        max_batch: Maximum documents per LLM call.
    """

    def __init__(
        self,
        llm_provider: Any,
        model: str | None = None,
        max_batch: int = 20,
    ) -> None:
        self.llm_provider = llm_provider
        self.model = model
        self.max_batch = max_batch

    async def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """Rerank using LLM relevance judgments."""
        if not results:
            return []

        # Truncate to max_batch to control cost
        candidates = results[: self.max_batch]

        prompt = self._build_prompt(query, candidates)

        start = time.monotonic()

        try:
            response = await self.llm_provider.complete(
                messages=[
                    _LLMMessage(
                        role=_LLMMessageRole.SYSTEM,
                        content=(
                            "You are a relevance scoring expert. "
                            "Score each document's relevance to the query "
                            "on a 0-10 scale. Respond ONLY with a JSON array "
                            "of numbers, e.g. [8, 3, 9, 1, ...]. "
                            "Do NOT include any other text."
                        ),
                    ),
                    _LLMMessage(role=_LLMMessageRole.USER, content=prompt),
                ],
                model=self.model,
                temperature=0.0,
            )

            scores = self._parse_scores(response.content, len(candidates))

        except Exception as e:
            logger.warning("LLM reranking failed (%s), falling back to original scores", e)
            scores = [r.score for r in candidates]

        elapsed_ms = (time.monotonic() - start) * 1000
        logger.info("LLM reranked %d results in %.1fms", len(candidates), elapsed_ms)

        # Annotate and sort
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda pair: pair[1], reverse=True)

        reranked: list[RetrievalResult] = []
        for result, score in scored[:top_k]:
            result.rerank_score = float(score)
            result.retrieval_method = RetrievalMethod.RERANKED.value
            result.score = float(score)
            reranked.append(result)

        return reranked

    def _build_prompt(self, query: str, results: list[RetrievalResult]) -> str:
        """Build the relevance scoring prompt."""
        lines = [f"Query: {query}\n\nDocuments:\n"]
        for i, r in enumerate(results):
            # Truncate content for prompt efficiency
            content = r.content[:500]
            lines.append(f"[DOC {i}]\n{content}\n")
        lines.append(
            f"\nScore each document 0-10 for relevance to the query. "
            f"Return ONLY a JSON array of {len(results)} numbers."
        )
        return "\n".join(lines)

    @staticmethod
    def _parse_scores(text: str, expected_count: int) -> list[float]:
        """Parse LLM score output into a list of floats.

        Handles common LLM output quirks (markdown fences, extra text).
        Falls back to zero-scores on parse failure.
        """
        import json

        text = text.strip()
        # Strip markdown code fences
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                scores = [float(s) for s in parsed]
                if len(scores) == expected_count:
                    return scores
                # Pad or truncate
                if len(scores) < expected_count:
                    scores.extend([0.0] * (expected_count - len(scores)))
                return scores[:expected_count]
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        logger.warning("Failed to parse LLM reranking scores, returning zeros")
        return [0.0] * expected_count


# ---------------------------------------------------------------------------
# Score normalization reranker (no-dependency fallback)
# ---------------------------------------------------------------------------


class ScoreNormalizationReranker(RerankerBase):
    """Lightweight reranker using score normalization and diversity sampling.

    Does not require any external model.  Normalizes existing scores to
    [0, 1] and optionally applies max-marginal relevance (MMR) for
    diversity.

    Args:
        diversity_lambda: 0.0 = pure relevance, 1.0 = pure diversity.
            Set to 0.0 to disable MMR.
    """

    def __init__(self, diversity_lambda: float = 0.0) -> None:
        self.diversity_lambda = diversity_lambda

    async def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """Normalize scores and optionally apply MMR."""
        if not results:
            return []

        # Normalize scores to [0, 1]
        scores = [r.score for r in results]
        min_s = min(scores)
        max_s = max(scores)
        spread = max_s - min_s if max_s != min_s else 1.0

        for r in results:
            r.rerank_score = (r.score - min_s) / spread

        if self.diversity_lambda > 0.0:
            return self._mmr_select(results, top_k)

        # Pure relevance ordering
        results.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
        for r in results[:top_k]:
            r.retrieval_method = RetrievalMethod.RERANKED.value
            r.score = r.rerank_score or r.score
        return results[:top_k]

    def _mmr_select(
        self,
        results: list[RetrievalResult],
        top_k: int,
    ) -> list[RetrievalResult]:
        """Maximal Marginal Relevance selection for diversity.

        Greedy selection that balances relevance with novelty.
        Uses content hash similarity as a cheap proxy for semantic
        similarity (avoids needing embeddings).
        """
        lam = self.diversity_lambda
        selected: list[RetrievalResult] = []
        remaining = list(results)

        while remaining and len(selected) < top_k:
            best_score = -float("inf")
            best_idx = 0

            for i, candidate in enumerate(remaining):
                relevance = candidate.rerank_score or 0.0

                # Compute max similarity to already selected
                max_sim = 0.0
                if selected:
                    c_hash = hashlib.md5(candidate.content.encode()).hexdigest()
                    for s in selected:
                        s_hash = hashlib.md5(s.content.encode()).hexdigest()
                        # Crude similarity: shared prefix length / hash length
                        shared = sum(a == b for a, b in zip(c_hash, s_hash))
                        max_sim = max(max_sim, shared / len(c_hash))

                mmr_score = (1 - lam) * relevance - lam * max_sim

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            chosen = remaining.pop(best_idx)
            chosen.retrieval_method = RetrievalMethod.RERANKED.value
            chosen.score = chosen.rerank_score or chosen.score
            selected.append(chosen)

        return selected


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def get_reranker(
    model: str | None = None,
    llm_provider: Any | None = None,
    llm_model: str | None = None,
    device: str = "cpu",
    diversity_lambda: float = 0.0,
) -> RerankerBase:
    """Auto-select the best available reranker.

    Selection priority:
        1. CrossEncoderReranker — if ``sentence-transformers`` is installed
        2. LLMReranker — if an ``llm_provider`` is given
        3. ScoreNormalizationReranker — always available

    Args:
        model: Cross-encoder model name (only used for strategy 1).
        llm_provider: LLM provider for LLMReranker.
        llm_model: Model identifier for LLMReranker.
        device: Torch device for CrossEncoder.
        diversity_lambda: MMR lambda for ScoreNormalizationReranker.

    Returns:
        A concrete RerankerBase instance.
    """
    if _CROSS_ENCODER_AVAILABLE:
        effective_model = model or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        try:
            return CrossEncoderReranker(
                model_name=effective_model,
                device=device,
            )
        except Exception as e:
            logger.warning("CrossEncoder init failed (%s), trying fallback", e)

    if llm_provider is not None:
        return LLMReranker(llm_provider=llm_provider, model=llm_model)

    logger.info("No cross-encoder or LLM provider; using score normalization reranker")
    return ScoreNormalizationReranker(diversity_lambda=diversity_lambda)


# ---------------------------------------------------------------------------
# Public convenience function (matches spec import path)
# ---------------------------------------------------------------------------


async def rerank_results(
    query: str,
    results: list[RetrievalResult],
    top_k: int = 10,
    *,
    model: str | None = None,
    llm_provider: Any | None = None,
    llm_model: str | None = None,
    device: str = "cpu",
    diversity_lambda: float = 0.0,
) -> list[RetrievalResult]:
    """Rerank retrieval results using the best available strategy.

    This is the primary public API.  It selects a reranker via
    :func:`get_reranker` and applies it.

    Args:
        query: The search query.
        results: Initial retrieval results to rerank.
        top_k: Number of results to return after reranking.
        model: Optional cross-encoder model name.
        llm_provider: Optional LLM provider for LLM-based reranking.
        llm_model: Model identifier for the LLM reranker.
        device: Torch device for cross-encoder.
        diversity_lambda: MMR diversity parameter (0 = off).

    Returns:
        Reranked list of ``RetrievalResult`` (length ≤ top_k).
    """
    reranker = get_reranker(
        model=model,
        llm_provider=llm_provider,
        llm_model=llm_model,
        device=device,
        diversity_lambda=diversity_lambda,
    )
    return await reranker.rerank(query, results, top_k)


__all__ = [
    "RerankerBase",
    "CrossEncoderReranker",
    "LLMReranker",
    "ScoreNormalizationReranker",
    "get_reranker",
    "rerank_results",
]
