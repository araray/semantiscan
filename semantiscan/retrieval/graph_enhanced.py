# semantiscan/retrieval/graph_enhanced.py
"""
Graph-Enhanced Retriever — combines base retrieval with graph expansion.

This retriever implements the ``RetrieverProtocol`` and performs:
    1. Base retrieval via a wrapped retriever (typically ``HybridRetriever``).
    2. Graph expansion via ``expand_results_with_graph()`` (Pattern 1, §100.2).

When ``graph_store`` is ``None``, degrades gracefully to the base retriever
with a logged warning.

References:
    - Spec §100.2: Pattern 1 — Graph-Enhanced Vector Search
    - Spec §40.2:  SOTA O axis
    - Spec §74:    Graph-Enhanced Retrieval Integration
"""

from __future__ import annotations

import logging
from typing import Any

from ..models.queries import RetrievalResult
from .base import RetrieverProtocol
from .graph_expansion import GraphExpansionConfig, expand_results_with_graph

logger = logging.getLogger(__name__)


class GraphEnhancedRetriever:
    """Retriever that augments base results with graph neighbor expansion.

    Wraps any ``RetrieverProtocol`` implementation and applies
    ``expand_results_with_graph()`` post-retrieval.

    Attributes:
        _base:         Wrapped base retriever.
        _graph_store:  GraphStoreProtocol implementation (or None).
        _meta_store:   MetaStoreProtocol for chunk→entity resolution (or None).
        _config:       Graph expansion configuration.
    """

    def __init__(
        self,
        base_retriever: RetrieverProtocol,
        graph_store: Any | None = None,
        meta_store: Any | None = None,
        config: GraphExpansionConfig | None = None,
    ) -> None:
        """Initialise the graph-enhanced retriever.

        Args:
            base_retriever: Underlying retriever for the S (Semantics) axis.
            graph_store:    ``GraphStoreProtocol`` for graph traversal.
                            If ``None``, graph expansion is skipped.
            meta_store:     ``MetaStoreProtocol`` for chunk→entity resolution.
            config:         Expansion config.  Defaults to ``GraphExpansionConfig()``.
        """
        self._base = base_retriever
        self._graph_store = graph_store
        self._meta_store = meta_store
        self._config = config or GraphExpansionConfig()

        if graph_store is None:
            logger.info(
                "GraphEnhancedRetriever: no graph_store provided; "
                "graph expansion will be skipped (graceful degradation)."
            )

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve with graph expansion.

        Steps:
            1. Base retrieval: ``self._base.retrieve(query, top_k=fetch_k)``.
               Over-fetches by 2× to account for graph deduplication.
            2. Graph expansion: ``expand_results_with_graph()`` adds
               structurally related results.
            3. Final trim to ``top_k``.

        Args:
            query:   Search query.
            top_k:   Maximum final results.
            filters: Optional metadata filters.

        Returns:
            Ranked ``RetrievalResult`` list with graph-expanded items.
        """
        # Over-fetch for base retrieval to leave room for graph additions
        fetch_k = top_k * 2 if self._graph_store is not None else top_k

        results = await self._base.retrieve(query, top_k=fetch_k, filters=filters)

        # Apply graph expansion (Pattern 1)
        if self._graph_store is not None and self._config.enabled:
            results = await expand_results_with_graph(
                results,
                self._graph_store,
                self._config,
                meta_store=self._meta_store,
            )

        # Re-sort by score and trim
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
