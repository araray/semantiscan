# semantiscan/retrieval/vector.py
"""
Vector similarity retrieval.

The most basic retrieval strategy:
1. Embed the query
2. Find nearest neighbours in vector store
3. Return results sorted by similarity

Good for: precise technical queries, code symbol lookup.
Weak for: conceptual queries, natural language descriptions.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 18 (Vector Retrieval)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..models.queries import RetrievalResult
from ..protocols import EmbedderProtocol, VectorStoreProtocol

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Pure vector similarity retrieval.

    Args:
        embedder: Embedding generator (any ``EmbedderProtocol`` implementation).
        storage: Vector store backend (any ``VectorStoreProtocol`` implementation).
        collection: Collection to search.

    Example::

        retriever = VectorRetriever(embedder, storage, "my-project")
        results = await retriever.retrieve("JWT token verification")
    """

    def __init__(
        self,
        embedder: EmbedderProtocol,
        storage: VectorStoreProtocol,
        collection: str,
    ) -> None:
        self.embedder = embedder
        self.storage = storage
        self.collection = collection

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievalResult]:
        """Retrieve by vector similarity.

        Args:
            query: Search query (natural language).
            top_k: Maximum number of results.
            filters: Optional metadata filters.

        Returns:
            Ordered list of ``RetrievalResult`` (highest score first).
        """
        # 1. Embed query
        query_vectors = await self.embedder.embed([query])
        query_vector = query_vectors[0]

        # 2. Vector search
        raw_results = await self.storage.query(
            collection=self.collection,
            query_embedding=query_vector,
            top_k=top_k,
            filters=filters,
        )

        # 3. Convert to RetrievalResult
        results: List[RetrievalResult] = []
        for item in raw_results:
            results.append(
                RetrievalResult(
                    chunk_id=item.get("id", ""),
                    content=item.get("document", ""),
                    score=item.get("score", 0.0),
                    metadata=item.get("metadata", {}),
                    strategy="vector",
                )
            )

        return results
