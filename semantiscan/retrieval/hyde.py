# semantiscan/retrieval/hyde.py
"""
Hypothetical Document Embeddings (HyDE) retrieval.

Uses the LLM to generate hypothetical answers, then embeds those
answers for retrieval instead of the raw query.  This dramatically
improves retrieval for natural language questions about code.

Fallback: if all hypothetical generations fail, falls back to
standard VectorRetriever (graceful degradation).

Reference:
    Gao et al., "Precise Zero-Shot Dense Retrieval without
    Relevance Labels", ACL 2023.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 20 (HyDE Retrieval)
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

HYDE_PROMPT = (
    "Given the following question about a codebase, write a short code "
    "snippet or technical explanation that would answer it. Write as if "
    "you are writing the actual code or documentation that answers the "
    "question. Do not explain that you are generating a hypothetical — "
    "just write the answer directly.\n\n"
    "Question: {query}\n\n"
    "Hypothetical answer:"
)


class HyDERetriever:
    """HyDE-enhanced retrieval.

    Generates *N* hypothetical answers, embeds them, searches with each,
    then fuses results using RRF.

    Args:
        embedder: Embedding generator.
        storage: Vector store backend.
        collection: Collection to search.
        llm: LLM for generating hypothetical documents.
        num_hypotheticals: Number of hypothetical answers to generate (default 3).

    Example::

        retriever = HyDERetriever(embedder, storage, "my-project", llm)
        results = await retriever.retrieve("How does authentication work?")
    """

    def __init__(
        self,
        embedder: EmbedderProtocol,
        storage: VectorStoreProtocol,
        collection: str,
        llm: LLMProtocol,
        num_hypotheticals: int = 3,
    ) -> None:
        self.embedder = embedder
        self.storage = storage
        self.collection = collection
        self.llm = llm
        self.num_hypotheticals = num_hypotheticals
        # Fallback
        self._vector_retriever = VectorRetriever(embedder, storage, collection)

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """HyDE retrieval: generate hypotheticals → embed → search → fuse.

        Falls back to plain vector retrieval if all hypothetical
        generations fail.
        """
        # 1. Generate hypothetical answers (concurrent fan-out, capped at 4)
        semaphore = asyncio.Semaphore(4)

        async def _generate_one(index: int) -> str | None:
            """Generate one hypothetical; None on failure or empty output."""
            async with semaphore:
                try:
                    prompt = HYDE_PROMPT.format(query=query)
                    hyp = await self.llm.chat(
                        prompt,
                        system="You are a code documentation writer.",
                        enable_rag=False,
                    )
                    if hyp and hyp.strip():
                        return hyp.strip()
                except Exception as e:
                    logger.warning("HyDE generation %d failed: %s", index + 1, e)
            return None

        generated = await asyncio.gather(
            *[_generate_one(i) for i in range(self.num_hypotheticals)]
        )
        # gather preserves input order; drop failed/empty generations
        hypotheticals: list[str] = [hyp for hyp in generated if hyp is not None]

        # 2. Fallback if no hypotheticals generated
        if not hypotheticals:
            logger.warning("All HyDE generations failed; falling back to vector retrieval")
            return await self._vector_retriever.retrieve(
                query,
                top_k=top_k,
                filters=filters,
            )

        # 3. Embed hypotheticals and search with each
        fetch_k = top_k * 2
        per_hyp_results: list[list[RetrievalResult]] = []

        for hyp in hypotheticals:
            try:
                hyp_vectors = await self.embedder.embed([hyp])
                raw = await self.storage.query(
                    collection=self.collection,
                    query_embedding=hyp_vectors[0],
                    top_k=fetch_k,
                    filters=filters,
                )
                results = [
                    RetrievalResult(
                        chunk_id=item.get("id", ""),
                        content=item.get("document", ""),
                        score=item.get("score", 0.0),
                        metadata=item.get("metadata", {}),
                        strategy="hyde",
                    )
                    for item in raw
                ]
                per_hyp_results.append(results)
            except Exception as e:
                logger.warning("HyDE search for hypothetical failed: %s", e)

        if not per_hyp_results:
            logger.warning("All HyDE searches failed; falling back to vector retrieval")
            return await self._vector_retriever.retrieve(
                query,
                top_k=top_k,
                filters=filters,
            )

        # 4. Also include original query results
        original_results = await self._vector_retriever.retrieve(
            query,
            top_k=fetch_k,
            filters=filters,
        )
        all_lists = [original_results] + per_hyp_results

        # 5. Fuse with RRF
        fused = reciprocal_rank_fusion(
            *all_lists,
            strategy_name="hyde_rrf",
        )

        return fused[:top_k]
