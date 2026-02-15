# semantiscan/retrieval/hybrid.py
"""
Hybrid retrieval: combines semantic vector search with BM25 keyword search.

Uses Reciprocal Rank Fusion (RRF) to merge results from both strategies.
This is the DEFAULT retrieval strategy and generally the best choice.

Impact: Adding BM25 to semantic search reduces retrieval failures by ~36%
on top of plain vector search (per Anthropic research).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 19.3 (Hybrid Retriever)
    - Cormack et al., SIGIR 2009 (RRF)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..models.queries import RetrievalResult
from ..protocols import EmbedderProtocol, VectorStoreProtocol
from .bm25 import BM25Index
from .fusion import reciprocal_rank_fusion
from .vector import VectorRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines semantic and keyword retrieval with RRF fusion.

    The BM25 index is built lazily: it is populated from documents
    retrieved via vector search (incremental build) or can be
    explicitly populated via :meth:`build_bm25_index`.

    Args:
        embedder: Embedding generator.
        storage: Vector store backend.
        collection: Collection to search.
        semantic_weight: RRF weight for semantic results (default 0.7).
        keyword_weight: RRF weight for BM25 results (default 0.3).
        rrf_k: RRF fusion constant (default 60).

    Example::

        retriever = HybridRetriever(embedder, storage, "my-project")
        results = await retriever.retrieve("authentication flow")
    """

    def __init__(
        self,
        embedder: EmbedderProtocol,
        storage: VectorStoreProtocol,
        collection: str,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
        rrf_k: int = 60,
    ) -> None:
        self.vector_retriever = VectorRetriever(embedder, storage, collection)
        self.bm25_index: Optional[BM25Index] = None
        self.collection = collection
        self.storage = storage
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self.rrf_k = rrf_k

    # ------------------------------------------------------------------
    # BM25 index management
    # ------------------------------------------------------------------

    def set_bm25_index(self, index: BM25Index) -> None:
        """Inject a pre-built BM25 index."""
        self.bm25_index = index

    async def build_bm25_index(
        self,
        documents: List[str],
        doc_ids: List[str],
    ) -> None:
        """Build the BM25 index from provided documents.

        Args:
            documents: Document texts.
            doc_ids: Corresponding IDs.
        """
        self.bm25_index = BM25Index()
        self.bm25_index.add_documents(documents, doc_ids)
        logger.debug(
            "BM25 index built with %d documents for collection '%s'",
            len(documents),
            self.collection,
        )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievalResult]:
        """Hybrid retrieval with RRF fusion.

        1. Over-fetch from vector search (3× top_k).
        2. Score with BM25 if index is available.
        3. Fuse with RRF.
        4. Return top_k.
        """
        fetch_k = top_k * 3

        # Semantic search
        semantic_results = await self.vector_retriever.retrieve(
            query,
            top_k=fetch_k,
            filters=filters,
        )

        # BM25 search (if available)
        keyword_results: List[RetrievalResult] = []
        if self.bm25_index and self.bm25_index.doc_count > 0:
            bm25_scores = self.bm25_index.score(query)
            for doc_id, score in bm25_scores[:fetch_k]:
                keyword_results.append(
                    RetrievalResult(
                        chunk_id=doc_id,
                        content="",  # Content comes from semantic results
                        score=score,
                        metadata={},
                        strategy="bm25",
                    )
                )

        # If no BM25, fall back to pure vector
        if not keyword_results:
            return semantic_results[:top_k]

        # Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            k=self.rrf_k,
            weights=[self.semantic_weight, self.keyword_weight],
            strategy_name="hybrid_rrf",
        )

        return fused[:top_k]
