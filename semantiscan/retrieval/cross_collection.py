# semantiscan/retrieval/cross_collection.py
"""
Cross-collection retrieval.

Allows querying multiple collections at once, useful for:
- Searching across a project and its dependencies
- Querying different versions of the same project
- Organisation-wide code search

Results from each collection are tagged with ``source_collection``
metadata and fused via Reciprocal Rank Fusion (RRF).

References:
    - SEMANTISCAN_SPECIFICATION.md §24
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..models.queries import RetrievalResult
from ..protocols import EmbedderProtocol, VectorStoreProtocol
from .fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


async def cross_collection_retrieve(
    query: str,
    collections: List[str],
    embedder: EmbedderProtocol,
    storage: VectorStoreProtocol,
    *,
    top_k: int = 10,
    strategy: str = "vector",
    filters: Optional[Dict[str, Any]] = None,
    llm: Optional[Any] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[RetrievalResult]:
    """Retrieve from multiple collections with result fusion.

    Each collection is queried independently using the specified
    strategy, then results are merged via RRF.

    Args:
        query: Natural-language search query.
        collections: List of collection names to search.
        embedder: Embedding protocol.
        storage: Vector store protocol.
        top_k: Final number of results after fusion.
        strategy: Retrieval strategy per collection
            (``"vector"``, ``"hybrid"``, ``"hyde"``, ``"multi_query"``).
        filters: Optional metadata filters applied to each collection.
        llm: Optional LLM backend (required for ``"hyde"`` / ``"multi_query"``).
        config: Optional strategy-specific config dict.

    Returns:
        Fused ``RetrievalResult`` list from all collections,
        sorted by descending RRF score, limited to *top_k*.

    Raises:
        ValueError: If *collections* is empty.
    """
    if not collections:
        raise ValueError("collections must not be empty")

    async def _query_single(collection_name: str) -> List[RetrievalResult]:
        """Query one collection and tag results with source_collection."""
        # Lazy import to avoid circular dependency (cross_collection ↔ __init__)
        from . import get_retriever

        try:
            retriever = get_retriever(
                strategy,
                embedder=embedder,
                storage=storage,
                collection=collection_name,
                llm=llm,
                config=config,
            )
            results = await retriever.retrieve(
                query, top_k=top_k, filters=filters
            )
            # Tag each result with source collection
            for r in results:
                r.metadata["source_collection"] = collection_name
            return results
        except Exception as e:
            logger.warning(
                "Cross-collection query failed for %s: %s",
                collection_name,
                e,
            )
            return []

    # Query all collections concurrently
    per_collection = await asyncio.gather(
        *[_query_single(c) for c in collections]
    )

    # Filter out empty lists before fusion
    non_empty = [results for results in per_collection if results]

    if not non_empty:
        return []

    if len(non_empty) == 1:
        return non_empty[0][:top_k]

    # Fuse via RRF
    fused = reciprocal_rank_fusion(
        *non_empty,
        strategy_name="cross_collection",
    )

    return fused[:top_k]
