# semantiscan/chunking/contextual.py
"""
Contextual chunk enrichment.

Implements Anthropic's contextual retrieval technique:
1. Take each chunk + its surrounding document context
2. Ask an LLM to generate a short situating summary (50-100 tokens)
3. Prepend the summary to the chunk before embedding

This bridges the semantic gap where a chunk like ``return self.users[id]``
is meaningless without knowing it's inside an auth module.

Impact: Anthropic reports 49% reduction in failed retrievals from
contextual retrieval alone, and 67% when combined with hybrid search
and reranking (the full pipeline semantiscan implements).

References:
    - https://www.anthropic.com/news/contextual-retrieval
    - SEMANTISCAN_SPECIFICATION.md §14
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..models.chunks import ChunkMetadata, ProcessedChunk
from ..protocols import LLMProtocol

logger = logging.getLogger(__name__)

# Maximum document context size in characters (~2000 tokens at ~4 chars/token).
# Keeps the LLM prompt within reasonable context-window budgets.
_MAX_DOC_CONTEXT_CHARS = 8000

CONTEXTUAL_PROMPT = """<document>
{document_content}
</document>

Here is the chunk we want to situate within the whole document:

<chunk>
{chunk_content}
</chunk>

Please give a short succinct context to situate this chunk within the overall \
document for the purposes of improving search retrieval of the chunk. \
Answer only with the succinct context and nothing else."""

_SYSTEM_PROMPT = (
    "You are a helpful assistant that provides concise context summaries "
    "for code and document chunks. Keep your response under 100 tokens."
)


async def enrich_chunk(
    chunk: ProcessedChunk,
    document_content: str,
    llm: LLMProtocol,
    *,
    max_context_tokens: int = 100,
) -> ProcessedChunk:
    """Enrich a single chunk with a contextual prefix.

    On failure, returns the original chunk unchanged (graceful degradation).

    Args:
        chunk: Chunk to enrich.
        document_content: Full document content for context.
        llm: LLM protocol for generating the summary.
        max_context_tokens: Advisory limit for the contextual prefix.

    Returns:
        New ``ProcessedChunk`` with contextual prefix prepended to content
        and stored in metadata.
    """
    try:
        prompt = CONTEXTUAL_PROMPT.format(
            document_content=document_content[:_MAX_DOC_CONTEXT_CHARS],
            chunk_content=chunk.content,
        )

        context = await llm.chat(
            message=prompt,
            system=_SYSTEM_PROMPT,
            enable_rag=False,  # External RAG pattern — CRITICAL
        )

        context_text = context.strip()
        if not context_text:
            logger.debug("Empty contextual prefix for chunk %s", chunk.id)
            return chunk

        # Build enriched content: contextual prefix + original content
        enriched_content = f"{context_text}\n\n{chunk.content}"

        # Preserve original metadata, adding enrichment info
        enriched_meta = ChunkMetadata.from_dict({
            **chunk.metadata.to_dict(),
            **chunk.metadata.extra,
        })
        enriched_meta.extra = {
            **chunk.metadata.extra,
            "contextual_prefix": context_text,
            "enriched": True,
        }

        return ProcessedChunk(
            id=chunk.id,
            content=enriched_content,
            metadata=enriched_meta,
            embedding=None,  # Must re-embed after enrichment
            hash=None,  # Will be recomputed in __post_init__
        )

    except Exception as e:
        logger.warning("Contextual enrichment failed for chunk %s: %s", chunk.id, e)
        return chunk  # Graceful degradation


async def enrich_chunks_with_context(
    chunks: List[ProcessedChunk],
    document_content: str,
    llm: LLMProtocol,
    *,
    max_context_tokens: int = 100,
    batch_size: int = 5,
) -> List[ProcessedChunk]:
    """Enrich a list of chunks with contextual summaries.

    Processes chunks in batches for concurrent throughput while
    respecting LLM rate limits.

    Args:
        chunks: Chunks to enrich.
        document_content: Full document content (for context window).
        llm: LLM protocol for generating summaries.
        max_context_tokens: Max tokens for each contextual prefix.
        batch_size: Number of chunks to process concurrently.

    Returns:
        New list of ``ProcessedChunk`` with contextual prefixes.
        Chunks that fail enrichment are returned unchanged.
    """
    if not chunks:
        return []

    enriched: List[ProcessedChunk] = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        tasks = [
            enrich_chunk(
                chunk,
                document_content,
                llm,
                max_context_tokens=max_context_tokens,
            )
            for chunk in batch
        ]
        batch_results = await asyncio.gather(*tasks, return_exceptions=False)
        enriched.extend(batch_results)

    enriched_count = sum(
        1 for c in enriched if c.metadata.extra.get("enriched", False)
    )
    logger.info(
        "Contextual enrichment: %d/%d chunks enriched",
        enriched_count,
        len(chunks),
    )

    return enriched
