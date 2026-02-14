# semantiscan/api.py
"""
High-level public API for semantiscan.

This module provides the primary entry points for library consumers.
All functions are async and accept protocol-typed backends, making
them testable with any adapter (llmcore, standalone, mock).

Phase 1 scope:
    - Fully defined function signatures and docstrings
    - Collection lifecycle operations (implemented)
    - Retrieval and indexing operations (stubs with TODO markers)

Phase 2+ will implement:
    - ask() — RAG-powered Q&A
    - retrieve() — raw retrieval without LLM synthesis
    - index_codebase() — full ingestion pipeline
    - get_context_for_query() — context assembly

Usage:
    from semantiscan.api import list_collections, collection_info
    from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore

    adapters = create_adapters_from_llmcore(llmcore_instance)
    storage = adapters["storage"]

    collections = await list_collections(storage=storage)
    info = await collection_info("my-project", storage=storage)

References:
    - SEMANTISCAN_SPECIFICATION.md Section 44 (Async-First API)
    - SEMANTISCAN_SPECIFICATION.md Section 4 (Module Structure)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .exceptions import (
    CollectionNotFoundError,
    RetrievalError,
    SemantiscanError,
    StorageError,
)
from .models.collections import CollectionInfo, IndexStats
from .models.queries import QueryResult, RetrievalBatch
from .protocols import (
    EmbedderProtocol,
    LLMProtocol,
    TokenizerProtocol,
    VectorStoreProtocol,
)

logger = logging.getLogger(__name__)


# =============================================================================
# COLLECTION LIFECYCLE (fully implemented in Phase 1)
# =============================================================================


async def list_collections(
    *,
    storage: VectorStoreProtocol,
) -> List[str]:
    """List all available vector store collections.

    Args:
        storage: Vector store backend (any VectorStoreProtocol impl).

    Returns:
        Sorted list of collection names. Empty list if none exist.

    Raises:
        StorageError: If the backend call fails.
    """
    return await storage.list_collections()


async def collection_info(
    name: str,
    *,
    storage: VectorStoreProtocol,
) -> CollectionInfo:
    """Get detailed information about a collection.

    Args:
        name: Collection name.
        storage: Vector store backend.

    Returns:
        CollectionInfo with name, count, metadata, and backend info.

    Raises:
        CollectionNotFoundError: If collection doesn't exist.
        StorageError: If the backend call fails.
    """
    info = await storage.collection_info(name)
    return CollectionInfo(
        name=info.get("name", name),
        count=info.get("count", 0),
        embedding_dimension=info.get("embedding_dimension"),
        metadata=info.get("metadata", {}),
    )


async def delete_collection(
    name: str,
    *,
    storage: VectorStoreProtocol,
) -> None:
    """Delete a collection and all its vectors.

    Idempotent: no error if collection doesn't exist.

    Args:
        name: Collection name to delete.
        storage: Vector store backend.

    Raises:
        StorageError: If the deletion fails.
    """
    await storage.delete_collection(name)
    logger.info(f"Deleted collection: {name}")


async def create_collection(
    name: str,
    *,
    storage: VectorStoreProtocol,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Create a new collection.

    Idempotent: no error if collection already exists.

    Args:
        name: Collection name.
        storage: Vector store backend.
        metadata: Optional collection-level metadata.

    Raises:
        StorageError: If creation fails.
    """
    await storage.create_collection(name, metadata=metadata)
    logger.info(f"Created collection: {name}")


# =============================================================================
# RETRIEVAL OPERATIONS (stubs — Phase 2)
# =============================================================================


async def retrieve(
    query: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    top_k: int = 10,
    strategy: str = "vector",
    filters: Optional[Dict[str, Any]] = None,
) -> RetrievalBatch:
    """Retrieve relevant chunks for a query (no LLM synthesis).

    This is the core retrieval function used by both the `query`
    CLI command and the `ask` pipeline.

    Args:
        query: User query string.
        collection: Collection to search.
        storage: Vector store backend.
        embedder: Embedding generator.
        top_k: Number of results to return.
        strategy: Retrieval strategy ("vector", "hybrid", "hyde", "multi_query").
        filters: Optional metadata filters.

    Returns:
        RetrievalBatch with scored results.

    Raises:
        RetrievalError: If retrieval fails.
        CollectionNotFoundError: If collection doesn't exist.

    .. note:: Phase 2+ will implement strategy dispatch, HyDE, multi-query, etc.
              Current implementation is vector-only.
    """
    import time

    start = time.monotonic()

    try:
        # Generate query embedding
        query_embeddings = await embedder.embed([query])
        query_embedding = query_embeddings[0]

        # Vector search
        raw_results = await storage.query(
            collection=collection,
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
        )

        # Convert to RetrievalResult objects
        from .models.queries import RetrievalResult

        results = [
            RetrievalResult(
                chunk_id=r["id"],
                content=r["document"],
                score=r["score"],
                metadata=r.get("metadata", {}),
                strategy=strategy,
            )
            for r in raw_results
        ]

        duration = (time.monotonic() - start) * 1000

        return RetrievalBatch(
            results=results,
            query=query,
            effective_query=query,
            strategy=strategy,
            duration_ms=duration,
        )

    except CollectionNotFoundError:
        raise
    except SemantiscanError:
        raise
    except Exception as e:
        raise RetrievalError(
            f"Retrieval failed: {e}",
            cause=e,
            details={"query": query, "collection": collection, "strategy": strategy},
        ) from e


async def ask(
    question: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    llm: LLMProtocol,
    top_k: int = 10,
    strategy: str = "vector",
    system_prompt: Optional[str] = None,
    session_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> QueryResult:
    """RAG-powered Q&A about your codebase.

    Pipeline: query → embed → retrieve → assemble context → LLM synthesis

    Args:
        question: User question.
        collection: Collection to search.
        storage: Vector store backend.
        embedder: Embedding generator.
        llm: LLM for answer synthesis.
        top_k: Number of context chunks.
        strategy: Retrieval strategy.
        system_prompt: Optional system prompt override.
        session_id: Optional session for follow-ups.
        filters: Optional metadata filters.

    Returns:
        QueryResult with answer, sources, and diagnostics.

    Raises:
        RetrievalError: If retrieval fails.
        LLMError: If LLM synthesis fails.

    .. note:: Phase 2+ will implement full pipeline. Current implementation
              is functional but minimal (vector retrieval + basic synthesis).
    """
    import time

    start = time.monotonic()

    # Step 1: Retrieve relevant chunks
    batch = await retrieve(
        question,
        collection=collection,
        storage=storage,
        embedder=embedder,
        top_k=top_k,
        strategy=strategy,
        filters=filters,
    )

    if not batch.results:
        return QueryResult(
            answer="No relevant code found for your question.",
            query=question,
            strategy_used=strategy,
            duration_ms=(time.monotonic() - start) * 1000,
            retrieval_results=batch,
        )

    # Step 2: Assemble context
    context_parts = []
    sources = []
    for r in batch.results:
        context_parts.append(
            f"--- {r.source_file}:{r.start_line}-{r.end_line} "
            f"(score: {r.score:.3f}) ---\n{r.content}"
        )
        sources.append(
            {
                "source_file": r.source_file,
                "start_line": r.start_line,
                "end_line": r.end_line,
                "score": r.score,
                "chunk_id": r.chunk_id,
            }
        )

    context_text = "\n\n".join(context_parts)

    # Step 3: Synthesize answer via LLM
    default_system = (
        "You are a code analysis assistant. Answer the question based on "
        "the provided code context. Be specific, cite file names and line "
        "numbers when relevant. If the context doesn't contain enough "
        "information, say so."
    )

    prompt = f"Context from the codebase:\n\n{context_text}\n\nQuestion: {question}"

    answer = await llm.chat(
        prompt,
        system=system_prompt or default_system,
        session_id=session_id,
        enable_rag=False,  # External RAG pattern
    )

    duration = (time.monotonic() - start) * 1000

    return QueryResult(
        answer=answer,
        sources=sources,
        query=question,
        strategy_used=strategy,
        duration_ms=duration,
        session_id=session_id,
        retrieval_results=batch,
    )


async def index_codebase(
    path: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    mode: str = "snapshot",
    force: bool = False,
) -> IndexStats:
    """Index a codebase or directory for semantic search.

    Args:
        path: Path to the directory to index.
        collection: Target collection name.
        storage: Vector store backend.
        embedder: Embedding generator.
        mode: Ingestion mode ("snapshot", "incremental").
        force: Force re-index even if unchanged.

    Returns:
        IndexStats with processing metrics.

    Raises:
        IndexingError: If indexing fails.

    .. note:: Phase 2 will integrate with the chunking pipeline.
              Phase 1 returns a stub response.
    """
    # TODO(Phase 2): Implement full ingestion pipeline
    #   - File discovery with gitignore support
    #   - Incremental change detection
    #   - Chunking strategy dispatch
    #   - Batch embedding
    #   - Vector storage
    logger.warning("index_codebase() is a Phase 2 stub — not yet implemented")
    return IndexStats(
        collection=collection,
        mode=mode,
    )
