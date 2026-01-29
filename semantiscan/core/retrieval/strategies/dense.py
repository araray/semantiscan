# semantiscan/core/retrieval/strategies/dense.py
"""
Dense (vector similarity) retrieval strategy.

This is the base retrieval strategy using embedding similarity
for finding relevant documents. Other strategies build on this.
"""

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from semantiscan.adapters.embedding import EmbeddingAdapter
    from semantiscan.adapters.storage import StorageAdapter

from semantiscan.models.retrieval import RetrievalBatch, RetrievalMethod, RetrievalResult

logger = logging.getLogger(__name__)


class DenseRetriever:
    """
    Dense retrieval using vector similarity.

    This is the fundamental retrieval strategy that embeds the query
    and finds similar documents by vector distance.

    Usage:
        retriever = DenseRetriever(embedding_adapter, storage_adapter)
        results = await retriever.retrieve(
            query="How does authentication work?",
            collection="myproject",
            top_k=10,
        )
    """

    def __init__(
        self,
        embedding_adapter: "EmbeddingAdapter",
        storage_adapter: "StorageAdapter",
        min_score: float = 0.0,
    ):
        """
        Initialize dense retriever.

        Args:
            embedding_adapter: Adapter for generating embeddings
            storage_adapter: Adapter for vector storage queries
            min_score: Minimum similarity score threshold
        """
        self.embedding = embedding_adapter
        self.storage = storage_adapter
        self.min_score = min_score

    async def retrieve(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalBatch:
        """
        Retrieve documents using vector similarity.

        Args:
            query: User's search query
            collection: Collection to search
            top_k: Number of results to return
            filter: Optional metadata filter

        Returns:
            RetrievalBatch with results
        """
        start_time = time.time()

        # Generate query embedding
        try:
            query_embedding = await self.embedding.generate_embedding_async(query)
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.DENSE.value,
            )

        # Query storage
        try:
            raw_results = await self.storage.query_async(
                collection=collection,
                query_embedding=query_embedding,
                top_k=top_k,
                filter=filter,
            )
        except Exception as e:
            logger.error(f"Vector query failed: {e}")
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.DENSE.value,
            )

        # Convert to RetrievalResults
        results = []
        for raw in raw_results:
            result = RetrievalResult.from_raw_result(raw, method=RetrievalMethod.DENSE.value)
            if result.score >= self.min_score:
                results.append(result)

        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=results,
            total_found=len(raw_results),
            retrieval_method=RetrievalMethod.DENSE.value,
            execution_time_ms=execution_time,
        )

    def retrieve_sync(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalBatch:
        """
        Synchronous version of retrieve.

        Uses the embedding and storage adapters' sync methods.
        """
        start_time = time.time()

        # Generate query embedding
        try:
            query_embedding = self.embedding.generate_embedding(query)
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.DENSE.value,
            )

        # Query storage
        try:
            raw_results = self.storage.query(
                collection=collection,
                query_embedding=query_embedding,
                top_k=top_k,
                filter=filter,
            )
        except Exception as e:
            logger.error(f"Vector query failed: {e}")
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.DENSE.value,
            )

        # Convert to RetrievalResults
        results = []
        for raw in raw_results:
            result = RetrievalResult.from_raw_result(raw, method=RetrievalMethod.DENSE.value)
            if result.score >= self.min_score:
                results.append(result)

        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=results,
            total_found=len(raw_results),
            retrieval_method=RetrievalMethod.DENSE.value,
            execution_time_ms=execution_time,
        )
