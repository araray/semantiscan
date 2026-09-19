# semantiscan/retrieval/multi_query.py
"""
Multi-query expansion retrieval.

Generates *N* reformulations of the original query via an LLM,
searches with each variant, and fuses results using RRF.  This
improves recall by casting a wider retrieval net.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 21 (Multi-Query Expansion)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..models.queries import RetrievalResult
from ..protocols import EmbedderProtocol, LLMProtocol, VectorStoreProtocol
from .fusion import reciprocal_rank_fusion
from .vector import VectorRetriever

logger = logging.getLogger(__name__)

MULTI_QUERY_PROMPT = (
    "You are a search query optimizer. Given the following question about "
    "a codebase, generate {n} alternative search queries that could help "
    "find the relevant code. Each query should approach the question from "
    "a different angle. Return ONLY the queries, one per line.\n\n"
    "Original question: {query}\n\n"
    "Alternative queries:"
)


class MultiQueryRetriever:
    """Multi-query expansion retrieval.

    Args:
        embedder: Embedding generator.
        storage: Vector store backend.
        collection: Collection to search.
        llm: LLM for generating query variants.
        num_queries: Number of query variants to generate (default 3).

    Example::

        retriever = MultiQueryRetriever(embedder, storage, "my-project", llm)
        results = await retriever.retrieve("How does error handling work?")
    """

    def __init__(
        self,
        embedder: EmbedderProtocol,
        storage: VectorStoreProtocol,
        collection: str,
        llm: LLMProtocol,
        num_queries: int = 3,
    ) -> None:
        self.embedder = embedder
        self.storage = storage
        self.collection = collection
        self.llm = llm
        self.num_queries = num_queries
        self._vector_retriever = VectorRetriever(embedder, storage, collection)

    async def _generate_queries(self, query: str) -> list[str]:
        """Generate alternative query reformulations via LLM.

        Returns:
            List of alternative queries (may be empty on failure).
        """
        try:
            prompt = MULTI_QUERY_PROMPT.format(n=self.num_queries, query=query)
            response = await self.llm.chat(
                prompt,
                system="You are a search query optimization assistant.",
                enable_rag=False,
            )
            # Parse: one query per line, filter empties
            queries = [
                line.strip().lstrip("0123456789.-) ")
                for line in response.strip().split("\n")
                if line.strip()
            ]
            return queries[: self.num_queries]
        except Exception as e:
            logger.warning("Multi-query generation failed: %s", e)
            return []

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Multi-query retrieval: generate variants → search each → fuse."""
        fetch_k = top_k * 2

        # 1. Generate alternative queries
        alt_queries = await self._generate_queries(query)

        # 2. Always include original query
        all_queries = [query] + alt_queries

        # 3. Search with each query (concurrent fan-out, capped at 4)
        semaphore = asyncio.Semaphore(4)
        failed = object()  # sentinel: distinguishes failure from an empty result list

        async def _search_one(q: str) -> Any:
            async with semaphore:
                try:
                    return await self._vector_retriever.retrieve(
                        q,
                        top_k=fetch_k,
                        filters=filters,
                    )
                except Exception as e:
                    logger.warning("Search for query variant '%s' failed: %s", q[:50], e)
                    return failed

        searched = await asyncio.gather(*[_search_one(q) for q in all_queries])
        # gather preserves input order (original query first); drop failed searches
        per_query_results: list[list[RetrievalResult]] = [
            results for results in searched if results is not failed
        ]

        if not per_query_results:
            return []

        # 4. Fuse with RRF
        fused = reciprocal_rank_fusion(
            *per_query_results,
            strategy_name="multi_query_rrf",
        )

        return fused[:top_k]
