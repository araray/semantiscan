# semantiscan/core/retrieval/strategies/sparse.py
"""
Sparse (BM25/keyword) retrieval strategy.

Uses BM25 algorithm for keyword-based retrieval. This complements
dense retrieval by capturing exact keyword matches that embedding
similarity might miss.
"""

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from semantiscan.adapters.storage import StorageAdapter

from semantiscan.models.retrieval import RetrievalBatch, RetrievalMethod, RetrievalResult

# Lazy import rank_bm25
BM25_AVAILABLE = False
try:
    from rank_bm25 import BM25Okapi

    BM25_AVAILABLE = True
except ImportError:
    BM25Okapi = None

logger = logging.getLogger(__name__)


class SparseRetriever:
    """
    Sparse retrieval using BM25.

    BM25 is a keyword-based ranking algorithm that works well for:
    - Exact term matching
    - Queries with specific identifiers (function names, variables)
    - Complementing dense retrieval in hybrid setups

    Usage:
        retriever = SparseRetriever(storage_adapter, k1=1.5, b=0.75)

        # Build index from collection (required before search)
        await retriever.build_index(collection)

        results = await retriever.retrieve(
            query="authenticate user password",
            collection="myproject",
            top_k=10,
        )

    Note:
        Unlike dense retrieval, BM25 requires building an in-memory
        index first. This index needs to be rebuilt when documents change.
    """

    def __init__(
        self,
        storage_adapter: "StorageAdapter",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        """
        Initialize sparse retriever.

        Args:
            storage_adapter: Adapter for fetching documents
            k1: BM25 k1 parameter (term frequency saturation)
            b: BM25 b parameter (document length normalization)
        """
        self.storage = storage_adapter
        self.k1 = k1
        self.b = b

        # Index state (per collection)
        self._indexes: Dict[str, "BM25Okapi"] = {}
        self._corpus_ids: Dict[str, List[str]] = {}
        self._corpus_docs: Dict[str, List[str]] = {}
        self._corpus_metadata: Dict[str, List[Dict]] = {}

        if not BM25_AVAILABLE:
            logger.warning("rank-bm25 not installed. Install with: pip install rank-bm25")

    async def build_index(self, collection: str) -> bool:
        """
        Build BM25 index for a collection.

        Fetches all documents from the collection and builds
        an in-memory BM25 index.

        Args:
            collection: Collection to index

        Returns:
            True if index was built successfully
        """
        if not BM25_AVAILABLE:
            logger.error("Cannot build BM25 index: rank-bm25 not installed")
            return False

        logger.info(f"Building BM25 index for collection: {collection}")

        try:
            # Fetch all documents from collection
            docs_data = await self.storage.get_all_documents_async(collection)

            if not docs_data or not docs_data.get("ids"):
                logger.warning(f"No documents found in collection: {collection}")
                return False

            ids = docs_data["ids"]
            documents = docs_data.get("documents", [])
            metadata = docs_data.get("metadatas", [])

            if len(ids) != len(documents):
                logger.error("Mismatch between IDs and documents")
                return False

            # Tokenize documents
            tokenized = [self._tokenize(doc) for doc in documents]

            # Build BM25 index
            self._indexes[collection] = BM25Okapi(tokenized, k1=self.k1, b=self.b)
            self._corpus_ids[collection] = ids
            self._corpus_docs[collection] = documents
            self._corpus_metadata[collection] = metadata if metadata else [{} for _ in ids]

            logger.info(f"BM25 index built with {len(ids)} documents")
            return True

        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}")
            return False

    def build_index_sync(self, collection: str) -> bool:
        """Synchronous version of build_index."""
        if not BM25_AVAILABLE:
            logger.error("Cannot build BM25 index: rank-bm25 not installed")
            return False

        try:
            docs_data = self.storage.get_all_documents(collection)

            if not docs_data or not docs_data.get("ids"):
                logger.warning(f"No documents found in collection: {collection}")
                return False

            ids = docs_data["ids"]
            documents = docs_data.get("documents", [])
            metadata = docs_data.get("metadatas", [])

            tokenized = [self._tokenize(doc) for doc in documents]

            self._indexes[collection] = BM25Okapi(tokenized, k1=self.k1, b=self.b)
            self._corpus_ids[collection] = ids
            self._corpus_docs[collection] = documents
            self._corpus_metadata[collection] = metadata if metadata else [{} for _ in ids]

            return True

        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}")
            return False

    async def retrieve(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalBatch:
        """
        Retrieve documents using BM25.

        Args:
            query: User's search query
            collection: Collection to search
            top_k: Number of results to return
            filter: Optional metadata filter (not yet implemented)

        Returns:
            RetrievalBatch with results
        """
        start_time = time.time()

        if not BM25_AVAILABLE:
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.SPARSE.value,
            )

        # Build index if not exists
        if collection not in self._indexes:
            success = await self.build_index(collection)
            if not success:
                return RetrievalBatch(
                    query=query,
                    results=[],
                    retrieval_method=RetrievalMethod.SPARSE.value,
                )

        results = self._search(query, collection, top_k)
        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=results,
            total_found=len(results),
            retrieval_method=RetrievalMethod.SPARSE.value,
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

        if not BM25_AVAILABLE:
            return RetrievalBatch(
                query=query,
                results=[],
                retrieval_method=RetrievalMethod.SPARSE.value,
            )

        if collection not in self._indexes:
            success = self.build_index_sync(collection)
            if not success:
                return RetrievalBatch(
                    query=query,
                    results=[],
                    retrieval_method=RetrievalMethod.SPARSE.value,
                )

        results = self._search(query, collection, top_k)
        execution_time = (time.time() - start_time) * 1000

        return RetrievalBatch(
            query=query,
            results=results,
            total_found=len(results),
            retrieval_method=RetrievalMethod.SPARSE.value,
            execution_time_ms=execution_time,
        )

    def _search(
        self,
        query: str,
        collection: str,
        top_k: int,
    ) -> List[RetrievalResult]:
        """Perform BM25 search on indexed collection."""
        index = self._indexes.get(collection)
        ids = self._corpus_ids.get(collection, [])
        docs = self._corpus_docs.get(collection, [])
        metadata = self._corpus_metadata.get(collection, [])

        if not index or not ids:
            return []

        # Tokenize query
        tokenized_query = self._tokenize(query)

        # Get scores
        try:
            scores = index.get_scores(tokenized_query)
        except Exception as e:
            logger.error(f"BM25 scoring failed: {e}")
            return []

        if len(scores) == 0:
            return []

        # Get top-k indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        # Build results
        results = []
        max_score = max(scores) if max(scores) > 0 else 1.0

        for idx in top_indices:
            if scores[idx] <= 0:
                continue

            # Normalize score to 0-1 range
            normalized_score = scores[idx] / max_score

            results.append(
                RetrievalResult(
                    id=ids[idx],
                    content=docs[idx],
                    score=normalized_score,
                    metadata=metadata[idx] if idx < len(metadata) else {},
                    retrieval_method=RetrievalMethod.SPARSE.value,
                    bm25_score=scores[idx],
                )
            )

        return results

    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization for BM25.

        For code, we keep underscores and split on other boundaries.
        """
        # Convert to lowercase
        text = text.lower()

        # Simple tokenization: split on non-alphanumeric (except underscore)
        import re

        tokens = re.findall(r"[a-z0-9_]+", text)

        # Filter very short tokens
        return [t for t in tokens if len(t) > 1]

    def clear_index(self, collection: Optional[str] = None) -> None:
        """
        Clear cached index.

        Args:
            collection: Specific collection to clear, or all if None
        """
        if collection:
            self._indexes.pop(collection, None)
            self._corpus_ids.pop(collection, None)
            self._corpus_docs.pop(collection, None)
            self._corpus_metadata.pop(collection, None)
        else:
            self._indexes.clear()
            self._corpus_ids.clear()
            self._corpus_docs.clear()
            self._corpus_metadata.clear()
