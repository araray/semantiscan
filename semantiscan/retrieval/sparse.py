# semantiscan/retrieval/sparse.py
"""
Sparse (BM25 keyword) retrieval strategy.

Uses BM25 scoring for keyword-based document ranking. The index is
built lazily on the first retrieve() call by fetching all documents
from the vector store.

BM25 excels at:
- Exact identifier / symbol lookup (function names, class names)
- Queries containing specific technical terms
- Complementing dense retrieval in hybrid setups

Limitations:
- Requires fetching all documents to build the in-memory index
- Index is not persisted across instances (rebuilt per-retriever)
- No incremental updates — index is snapshot-based

References:
    - SEMANTISCAN_SPECIFICATION.md Section 19.2 (BM25 Implementation)
    - Robertson & Zaragoza, "The Probabilistic Relevance Framework:
      BM25 and Beyond", Foundations and Trends in IR, 2009.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models.queries import RetrievalResult
from ..protocols import VectorStoreProtocol
from .bm25 import BM25Index

logger = logging.getLogger(__name__)


class SparseRetriever:
    """BM25-based keyword retrieval implementing RetrieverProtocol.

    The BM25 index is built lazily on the first call to :meth:`retrieve`.
    All documents in the target collection are fetched from the vector
    store and indexed for keyword scoring.

    Args:
        storage: Vector store backend (any ``VectorStoreProtocol`` impl).
        collection: Collection to search.
        k1: BM25 term frequency saturation parameter (default 1.5).
        b: BM25 document length normalisation parameter (default 0.75).

    Example::

        retriever = SparseRetriever(storage, "my-project")
        results = await retriever.retrieve("parse_json_config", top_k=10)
    """

    def __init__(
        self,
        storage: VectorStoreProtocol,
        collection: str,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.storage = storage
        self.collection = collection
        self.k1 = k1
        self.b = b
        self._index: BM25Index | None = None
        self._doc_contents: dict[str, str] = {}
        self._doc_metadata: dict[str, dict[str, Any]] = {}

    async def _build_index(self) -> None:
        """Fetch all documents from the collection and build BM25 index.

        Fetches documents via VectorStoreProtocol.get() with a count()
        to determine collection size, then builds the BM25 index.

        Raises:
            RuntimeError: If no documents are found or fetch fails.
        """
        logger.info(
            "Building BM25 index for collection '%s'...",
            self.collection,
        )

        # Get collection document count
        try:
            doc_count = await self.storage.count(self.collection)
        except Exception as e:
            logger.error("Failed to count documents in '%s': %s", self.collection, e)
            raise RuntimeError(
                f"Cannot build BM25 index: failed to count collection '{self.collection}'"
            ) from e

        if doc_count == 0:
            logger.warning("Collection '%s' is empty; BM25 index will be empty.", self.collection)
            self._index = BM25Index(k1=self.k1, b=self.b)
            return

        # Use a zero-vector query to fetch documents (vector store always
        # returns documents with content and metadata).  We over-fetch to
        # get as many documents as possible.
        #
        # NOTE: This is a pragmatic approach. A dedicated "get_all" method
        # on VectorStoreProtocol would be cleaner but isn't part of the
        # current protocol spec.  The zero-vector trick retrieves up to
        # top_k documents with effectively random ordering.
        try:
            # Fetch in batches via zero-vector queries
            # VectorStoreProtocol.query() requires an embedding, so we
            # use a dummy one. The scores will be meaningless, but we
            # get document content + metadata.
            fetch_k = min(doc_count, 10000)  # Safety cap
            dummy_embedding = [0.0]  # Backend will handle dimension mismatch gracefully
            results = await self.storage.query(
                collection=self.collection,
                query_embedding=dummy_embedding,
                top_k=fetch_k,
            )
        except Exception as e:
            logger.error("Failed to fetch documents for BM25 index: %s", e)
            raise RuntimeError(
                f"Cannot build BM25 index: failed to fetch documents from '{self.collection}'"
            ) from e

        if not results:
            logger.warning("No documents returned from collection '%s'.", self.collection)
            self._index = BM25Index(k1=self.k1, b=self.b)
            return

        # Build index from fetched documents
        documents: list[str] = []
        doc_ids: list[str] = []

        for item in results:
            doc_id = item.get("id", "")
            content = item.get("document", "")
            metadata = item.get("metadata", {})

            if doc_id and content:
                doc_ids.append(doc_id)
                documents.append(content)
                self._doc_contents[doc_id] = content
                self._doc_metadata[doc_id] = metadata

        self._index = BM25Index(k1=self.k1, b=self.b)
        self._index.add_documents(documents, doc_ids)

        logger.info(
            "BM25 index built with %d documents for collection '%s'.",
            len(doc_ids),
            self.collection,
        )

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve documents by BM25 keyword scoring.

        Builds the index lazily on first call. Returns results sorted
        by descending BM25 score.

        Args:
            query: Search query (natural language or code identifiers).
            top_k: Maximum number of results to return.
            filters: Optional metadata filters (post-filter applied after
                     BM25 scoring since BM25 does not support pre-filtering).

        Returns:
            List of ``RetrievalResult`` sorted by descending BM25 score.
        """
        # Build index on first call
        if self._index is None:
            try:
                await self._build_index()
            except RuntimeError as e:
                logger.error("BM25 index build failed: %s", e)
                return []

        if self._index is None or self._index.doc_count == 0:
            return []

        # Score query against index
        scored = self._index.score(query)

        # Apply metadata filters (post-filter)
        if filters:
            scored = [
                (doc_id, score)
                for doc_id, score in scored
                if self._matches_filters(doc_id, filters)
            ]

        # Convert to RetrievalResult
        results: list[RetrievalResult] = []
        for doc_id, score in scored[:top_k]:
            if score <= 0:
                continue

            results.append(
                RetrievalResult(
                    chunk_id=doc_id,
                    content=self._doc_contents.get(doc_id, ""),
                    score=score,
                    metadata=self._doc_metadata.get(doc_id, {}),
                    strategy="sparse",
                )
            )

        return results

    def _matches_filters(
        self,
        doc_id: str,
        filters: dict[str, Any],
    ) -> bool:
        """Check if a document's metadata matches all filters.

        Simple equality-based matching.

        Args:
            doc_id: Document ID to check.
            filters: Key-value pairs that must all match.

        Returns:
            True if all filter conditions are satisfied.
        """
        metadata = self._doc_metadata.get(doc_id, {})
        return all(metadata.get(k) == v for k, v in filters.items())
