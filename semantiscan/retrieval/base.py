# semantiscan/retrieval/base.py
"""
Base protocol for retrieval strategies.

All retrieval strategies implement the same interface: given a query,
return a ranked list of RetrievalResult objects.  The protocol is
intentionally minimal — strategy-specific configuration lives in each
implementation's ``__init__``.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 17.2 (Base Retriever Protocol)
    - SEMANTISCAN_SPECIFICATION.md Section 46 (Protocol-Based Integration)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from ..models.queries import RetrievalResult


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Protocol that all retrievers must implement.

    Every retriever accepts a natural-language query and returns an
    ordered list of ``RetrievalResult`` objects (most relevant first).

    Implementations:
        - ``VectorRetriever``  — pure embedding similarity (§18)
        - ``HybridRetriever``  — semantic + BM25 via RRF (§19)
        - ``HyDERetriever``    — hypothetical document embeddings (§20)
        - ``MultiQueryRetriever`` — query expansion + fusion (§21)
    """

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievalResult]:
        """Retrieve relevant chunks for a query.

        Args:
            query: Search query (natural language).
            top_k: Maximum number of results to return.
            filters: Optional metadata filters (e.g. ``{"language": "python"}``).

        Returns:
            List of ``RetrievalResult`` sorted by descending relevance.
        """
        ...
