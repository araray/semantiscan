# semantiscan/retrieval/__init__.py
"""
Retrieval strategy package — **canonical retrieval layer**.

Provides:
    - ``get_retriever()`` — factory for creating retrievers by strategy name
    - Individual retriever classes for direct construction
    - ``reciprocal_rank_fusion()`` — standalone RRF utility
    - ``route_query()`` — heuristic strategy selection
    - ``LLMReranker`` — LLM-based reranking
    - ``enrich_chunks_with_context()`` — Anthropic-style contextual enrichment (§58)

All retrieval consumers (``api.py``, ``QueryPipeline``) use
``get_retriever()`` as the single dispatch point (IP-AUDIT-0010).

Available strategies:
    - ``"vector"`` / ``"dense"``  — embedding similarity (VectorRetriever)
    - ``"sparse"``                — BM25 keyword scoring (SparseRetriever)
    - ``"hybrid"``                — vector + BM25 via RRF (HybridRetriever)
    - ``"hyde"``                  — hypothetical document embeddings (HyDERetriever)
    - ``"multi_query"`` / ``"multiquery"`` — query expansion + fusion (MultiQueryRetriever)

References:
    - SEMANTISCAN_SPECIFICATION.md Section 17 (Retrieval Architecture)
"""

from __future__ import annotations

import logging
from typing import Any

from ..protocols import EmbedderProtocol, LLMProtocol, VectorStoreProtocol
from .base import RetrieverProtocol
from .bm25 import BM25Index
from .contextual import enrich_chunks_with_context
from .cross_collection import cross_collection_retrieve
from .fusion import reciprocal_rank_fusion
from .graph_expansion import GraphExpansionConfig, GraphRuleFilter, expand_results_with_graph
from .graph_fusion import parallel_graph_fusion
from .hybrid import HybridRetriever
from .hyde import HyDERetriever
from .multi_query import MultiQueryRetriever
from .reranker import (
    DEFAULT_CROSS_ENCODER_MODEL,
    CrossEncoderReranker,
    LLMReranker,
    clear_cross_encoder_reranker_cache,
    get_cross_encoder_reranker,
    rerank_with_cross_encoder,
    rerank_with_llm,
    warm_up_cross_encoder,
)
from .router import route_query
from .sota import SOTAConfig, apply_auth_filter, apply_temporal_filter, sota_retrieve
from .sparse import SparseRetriever
from .vector import VectorRetriever

logger = logging.getLogger(__name__)

__all__ = [
    "RetrieverProtocol",
    "VectorRetriever",
    "SparseRetriever",
    "BM25Index",
    "HybridRetriever",
    "HyDERetriever",
    "MultiQueryRetriever",
    "CrossEncoderReranker",
    "LLMReranker",
    "DEFAULT_CROSS_ENCODER_MODEL",
    "get_cross_encoder_reranker",
    "warm_up_cross_encoder",
    "clear_cross_encoder_reranker_cache",
    "rerank_with_cross_encoder",
    "rerank_with_llm",
    "reciprocal_rank_fusion",
    "route_query",
    "get_retriever",
    "get_retriever_from_adapters",
    "cross_collection_retrieve",
    "enrich_chunks_with_context",
    # Phase 9C: Graph-enhanced retrieval
    "GraphExpansionConfig",
    "GraphRuleFilter",
    "expand_results_with_graph",
    "parallel_graph_fusion",
    # Phase 13: SOTA pipeline
    "SOTAConfig",
    "sota_retrieve",
    "apply_temporal_filter",
    "apply_auth_filter",
]


def get_retriever(
    strategy: str,
    *,
    embedder: EmbedderProtocol,
    storage: VectorStoreProtocol,
    collection: str,
    llm: LLMProtocol | None = None,
    config: dict[str, Any] | None = None,
    graph_store: Any | None = None,
    meta_store: Any | None = None,
) -> RetrieverProtocol:
    """Factory: create a retriever by strategy name.

    This is the **canonical** entry point for all retrieval strategy
    construction.  Both ``api.py`` and ``QueryPipeline`` use this
    factory to ensure a single code path (IP-AUDIT-0010 resolution).

    Args:
        strategy: One of ``"vector"``, ``"dense"``, ``"hybrid"``,
            ``"sparse"``, ``"hyde"``, ``"multi_query"``, ``"multiquery"``,
            ``"graph_enhanced"``.
        embedder: Embedding generator.
        storage: Vector store backend.
        collection: Collection to search.
        llm: LLM backend (required for ``"hyde"`` and ``"multi_query"``).
        config: Optional strategy-specific config dict.
        graph_store: Optional ``GraphStoreProtocol`` for graph-enhanced
            retrieval (Phase 9C).
        meta_store: Optional ``MetaStoreProtocol`` for chunk→entity
            resolution in graph-enhanced retrieval.

    Returns:
        An object implementing ``RetrieverProtocol``.

    Raises:
        ValueError: If *strategy* is unknown or LLM is required but not provided.

    Strategy aliases:
        - ``"dense"`` → ``"vector"`` (VectorRetriever)
        - ``"multiquery"`` → ``"multi_query"`` (MultiQueryRetriever)
    """
    cfg = config or {}

    # --- Normalise aliases ------------------------------------------------
    _aliases: dict[str, str] = {
        "dense": "vector",
        "multiquery": "multi_query",
    }
    strategy = _aliases.get(strategy, strategy)

    # --- Dispatch ---------------------------------------------------------

    if strategy == "vector":
        return VectorRetriever(embedder, storage, collection)

    if strategy == "sparse":
        return SparseRetriever(
            storage,
            collection,
            k1=cfg.get("bm25_k1", 1.5),
            b=cfg.get("bm25_b", 0.75),
        )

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

    if strategy == "graph_enhanced":
        from .graph_enhanced import GraphEnhancedRetriever
        from .graph_expansion import GraphExpansionConfig

        # Build base retriever (hybrid for broad recall)
        base = HybridRetriever(
            embedder,
            storage,
            collection,
            semantic_weight=cfg.get("semantic_weight", 0.7),
            keyword_weight=cfg.get("keyword_weight", 0.3),
            rrf_k=cfg.get("rrf_k", 60),
        )

        # Build expansion config from strategy config
        expansion_cfg = GraphExpansionConfig.from_config_dict(cfg)

        return GraphEnhancedRetriever(
            base_retriever=base,
            graph_store=graph_store,
            meta_store=meta_store,
            config=expansion_cfg,
        )

    raise ValueError(
        f"Unknown retrieval strategy: '{strategy}'. "
        f"Valid strategies: vector, dense, hybrid, sparse, hyde, multi_query, "
        f"multiquery, graph_enhanced"
    )


def get_retriever_from_adapters(
    strategy: str,
    *,
    embedding_adapter: Any,
    storage_adapter: Any,
    collection: str,
    llmcore_instance: Any | None = None,
    config: dict[str, Any] | None = None,
    graph_store: Any | None = None,
    meta_store: Any | None = None,
) -> RetrieverProtocol:
    """Factory: create a retriever from adapter objects.

    Convenience wrapper around :func:`get_retriever` that accepts
    the adapter types produced by ``semantiscan.adapters`` factories
    (``EmbeddingAdapterProtocol``, ``StorageAdapterProtocol``) and
    wraps them in protocol-compatible shims automatically.

    This is the preferred entry point for ``QueryPipeline`` and any
    other internal consumer that already holds adapter objects rather
    than protocol-typed objects.

    Args:
        strategy: Strategy name (canonical or alias).
        embedding_adapter: An ``EmbeddingAdapterProtocol`` implementation.
        storage_adapter: A ``StorageAdapterProtocol`` implementation.
        collection: Collection to search.
        llmcore_instance: llmcore instance (required for LLM-based
            strategies: ``"hyde"``, ``"multi_query"``).
        config: Optional strategy-specific config dict.
        graph_store: Optional ``GraphStoreProtocol`` for graph-enhanced
            retrieval (Phase 9C).
        meta_store: Optional ``MetaStoreProtocol`` for chunk→entity
            resolution in graph-enhanced retrieval.

    Returns:
        An object implementing ``RetrieverProtocol``.

    Raises:
        ValueError: If strategy is unknown or LLM is required but not provided.
    """
    from ._protocol_adapters import (
        EmbedderProtocolShim,
        LLMProtocolShim,
        VectorStoreProtocolShim,
    )

    embedder = EmbedderProtocolShim(embedding_adapter)
    storage = VectorStoreProtocolShim(storage_adapter)

    llm: LLMProtocol | None = None
    if llmcore_instance is not None:
        llm = LLMProtocolShim(llmcore_instance)

    return get_retriever(
        strategy,
        embedder=embedder,
        storage=storage,
        collection=collection,
        llm=llm,
        config=config,
        graph_store=graph_store,
        meta_store=meta_store,
    )
