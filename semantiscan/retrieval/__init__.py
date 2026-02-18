# semantiscan/retrieval/__init__.py
"""
Retrieval strategy package (Phase 1–2 implementation).

Provides:
    - ``get_retriever()`` — factory for creating retrievers by strategy name
    - Individual retriever classes for direct construction
    - ``reciprocal_rank_fusion()`` — standalone RRF utility
    - ``route_query()`` — heuristic strategy selection
    - ``LLMReranker`` — LLM-based reranking

.. admonition:: Dual Retrieval Stacks (IP-AUDIT-0010)

   Two parallel retrieval implementations currently coexist:

   1. **This package** (``semantiscan.retrieval``) — Used by the
      async API (``api.retrieve()``).  Classes: ``VectorRetriever``,
      ``HybridRetriever``, ``HyDERetriever``, ``MultiQueryRetriever``.

   2. ``semantiscan.core.retrieval.strategies`` — Used by
      ``QueryPipeline``.  Classes: ``DenseRetriever``,
      ``SparseRetriever``, ``HybridRetriever`` (different interface).

   **Plan:** Unify around the ``core.retrieval.strategies`` module
   (more feature-complete) in a future release.  Until then, any bug
   fixes should be applied to **both** stacks.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 17 (Retrieval Architecture)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..protocols import EmbedderProtocol, LLMProtocol, VectorStoreProtocol
from .base import RetrieverProtocol
from .bm25 import BM25Index
from .cross_collection import cross_collection_retrieve
from .fusion import reciprocal_rank_fusion
from .hybrid import HybridRetriever
from .hyde import HyDERetriever
from .multi_query import MultiQueryRetriever
from .reranker import LLMReranker, rerank_with_cross_encoder, rerank_with_llm
from .router import route_query
from .vector import VectorRetriever

__all__ = [
    "RetrieverProtocol",
    "VectorRetriever",
    "BM25Index",
    "HybridRetriever",
    "HyDERetriever",
    "MultiQueryRetriever",
    "LLMReranker",
    "rerank_with_cross_encoder",
    "rerank_with_llm",
    "reciprocal_rank_fusion",
    "route_query",
    "get_retriever",
    "cross_collection_retrieve",
]


def get_retriever(
    strategy: str,
    *,
    embedder: EmbedderProtocol,
    storage: VectorStoreProtocol,
    collection: str,
    llm: LLMProtocol | None = None,
    config: dict[str, Any] | None = None,
) -> RetrieverProtocol:
    """Factory: create a retriever by strategy name.

    Args:
        strategy: One of ``"vector"``, ``"hybrid"``, ``"hyde"``, ``"multi_query"``.
        embedder: Embedding generator.
        storage: Vector store backend.
        collection: Collection to search.
        llm: LLM backend (required for ``"hyde"`` and ``"multi_query"``).
        config: Optional strategy-specific config dict.

    Returns:
        An object implementing ``RetrieverProtocol``.

    Raises:
        ValueError: If *strategy* is unknown or LLM is required but not provided.
    """
    cfg = config or {}

    if strategy == "vector":
        return VectorRetriever(embedder, storage, collection)

    if strategy == "hybrid":
        return HybridRetriever(
            embedder,
            storage,
            collection,
            semantic_weight=cfg.get("semantic_weight", 0.7),
            keyword_weight=cfg.get("keyword_weight", 0.3),
            rrf_k=cfg.get("rrf_k", 60),
        )

    if strategy == "hyde":
        if llm is None:
            raise ValueError("HyDE retriever requires an LLM backend")
        return HyDERetriever(
            embedder,
            storage,
            collection,
            llm,
            num_hypotheticals=cfg.get("num_hypotheticals", 3),
        )

    if strategy == "multi_query":
        if llm is None:
            raise ValueError("Multi-query retriever requires an LLM backend")
        return MultiQueryRetriever(
            embedder,
            storage,
            collection,
            llm,
            num_queries=cfg.get("num_queries", 3),
        )

    raise ValueError(
        f"Unknown retrieval strategy: '{strategy}'. "
        f"Valid strategies: vector, hybrid, hyde, multi_query"
    )
