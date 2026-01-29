# semantiscan/core/retrieval/strategies/hybrid.py
"""
Hybrid retrieval strategy combining dense and sparse retrieval.

Uses Reciprocal Rank Fusion (RRF) to combine results from
vector similarity (dense) and BM25 keyword search (sparse).
"""

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from semantiscan.adapters.embedding import EmbeddingAdapter
    from semantiscan.adapters.storage import StorageAdapter

from semantiscan.models.retrieval import RetrievalBatch, RetrievalMethod, RetrievalResult

from .dense import DenseRetriever
from .sparse import SparseRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retrieval combining dense (vector) and sparse (BM25) search.

    Uses Reciprocal Rank Fusion (RRF) to combine rankings from both
    retrieval methods. This provides:
    - Semantic understanding from dense retrieval
    - Exact keyword matching from sparse retrieval

    The combination typically outperforms either method alone.

    Usage:
        retriever = HybridRetriever(
            embedding_adapter=embedding,
            storage_adapter=storage,
            dense_weight=0.7,
            sparse_weight=0.3,
        )

        results = await retriever.retrieve(
            query="How does authentication work?",
            collection="myproject",
            top_k=10,
        )

    Reference:
        RRF paper: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
    """

    def __init__(
        self,
        embedding_adapter: "EmbeddingAdapter",
        storage_adapter: "StorageAdapter",
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        min_score: float = 0.0,
    ):
        """
        Initialize hybrid retriever.

        Args:
            embedding_adapter: Adapter for generating embeddings
            storage_adapter: Adapter for vector storage
            dense_weight: Weight for dense retrieval scores
            sparse_weight: Weight for sparse retrieval scores
            rrf_k: RRF constant (higher = more emphasis on top ranks)
            bm25_k1: BM25 k1 parameter
            bm25_b: BM25 b parameter
            min_score: Minimum score threshold
        """
        self.dense = DenseRetriever(
            embedding_adapter=embedding_adapter,
            storage_adapter=storage_adapter,
            min_score=0.0,  # We filter after fusion
        )
        self.sparse = SparseRetriever(
            storage_adapter=storage_adapter,
            k1=bm25_k1,
            b=bm25_b,
        )

        # Normalize weights
        total = dense_weight + sparse_weight
        self.dense_weight = dense_weight / total
        self.sparse_weight = sparse_weight / total

        self.rrf_k = rrf_k
        self.min_score = min_score

    async def retrieve(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalBatch:
        """
        Retrieve documents using hybrid search.

        Args:
            query: User's search query
            collection: Collection to search
            top_k: Number of results to return
            filter: Optional metadata filter (only applied to dense)

        Returns:
            RetrievalBatch with fused results
        """
        start_time = time.time()

        # Fetch extra results for fusion
        fetch_k = top_k * 2

        # Run both retrievers
        dense_batch = await self.dense.retrieve(
            query=query,
            collection=collection,
            top_k=fetch_k,
            filter=filter,
        )

        sparse_batch = await self.sparse.retrieve(
            query=query,
            collection=collection,
            top_k=fetch_k,
            filter=None,  # BM25 doesn't support filter yet
        )

        # Fuse results using RRF
        fused_results = self._rrf_fusion(
            dense_results=dense_batch.results,
            sparse_results=sparse_batch.results,
            top_k=top_k,
        )

        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=fused_results,
            total_found=len(fused_results),
            retrieval_method=RetrievalMethod.HYBRID.value,
            execution_time_ms=execution_time,
        )

    def retrieve_sync(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalBatch:
        """Synchronous version of retrieve."""
        start_time = time.time()

        fetch_k = top_k * 2

        dense_batch = self.dense.retrieve_sync(
            query=query,
            collection=collection,
            top_k=fetch_k,
            filter=filter,
        )

        sparse_batch = self.sparse.retrieve_sync(
            query=query,
            collection=collection,
            top_k=fetch_k,
            filter=None,
        )

        fused_results = self._rrf_fusion(
            dense_results=dense_batch.results,
            sparse_results=sparse_batch.results,
            top_k=top_k,
        )

        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=fused_results,
            total_found=len(fused_results),
            retrieval_method=RetrievalMethod.HYBRID.value,
            execution_time_ms=execution_time,
        )

    def _rrf_fusion(
        self,
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """
        Fuse results using Reciprocal Rank Fusion.

        RRF formula: score(d) = Σ 1/(k + rank(d))

        With weighted version: score(d) = w_dense * RRF_dense + w_sparse * RRF_sparse
        """
        rrf_scores: Dict[str, float] = {}
        doc_data: Dict[str, RetrievalResult] = {}

        # Process dense results
        for rank, result in enumerate(dense_results):
            rrf_score = self.dense_weight * (1.0 / (self.rrf_k + rank))
            rrf_scores[result.id] = rrf_scores.get(result.id, 0.0) + rrf_score

            if result.id not in doc_data:
                doc_data[result.id] = result

        # Process sparse results
        for rank, result in enumerate(sparse_results):
            rrf_score = self.sparse_weight * (1.0 / (self.rrf_k + rank))
            rrf_scores[result.id] = rrf_scores.get(result.id, 0.0) + rrf_score

            if result.id not in doc_data:
                doc_data[result.id] = result

        # Sort by RRF score
        sorted_ids = sorted(
            rrf_scores.keys(),
            key=lambda x: rrf_scores[x],
            reverse=True,
        )

        # Build final results
        results = []
        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0

        for doc_id in sorted_ids[:top_k]:
            original = doc_data[doc_id]
            normalized_score = rrf_scores[doc_id] / max_rrf

            if normalized_score < self.min_score:
                continue

            results.append(
                RetrievalResult(
                    id=original.id,
                    content=original.content,
                    score=normalized_score,
                    metadata=original.metadata,
                    retrieval_method=RetrievalMethod.HYBRID.value,
                    distance=original.distance,
                    bm25_score=original.bm25_score,
                )
            )

        return results

    async def build_sparse_index(self, collection: str) -> bool:
        """
        Pre-build the sparse (BM25) index for a collection.

        This is optional but can improve first-query latency.
        """
        return await self.sparse.build_index(collection)

    def clear_sparse_index(self, collection: Optional[str] = None) -> None:
        """Clear the sparse index cache."""
        self.sparse.clear_index(collection)
