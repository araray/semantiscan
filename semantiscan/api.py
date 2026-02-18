# semantiscan/api.py
"""
High-level public API for semantiscan.

This module provides the primary entry points for library consumers.
All functions are async and accept protocol-typed backends, making
them testable with any adapter (llmcore, standalone, mock).

Async API:
    - Collection lifecycle: list_collections, collection_info,
      create_collection, delete_collection
    - Retrieval: retrieve (multi-strategy), get_context_for_query
    - RAG Q&A: ask
    - Indexing: index_codebase

Sync wrappers (§45):
    - retrieve_sync, ask_sync, index_codebase_sync

Usage:
    from semantiscan.api import list_collections, collection_info
    from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore

    adapters = create_adapters_from_llmcore(llmcore_instance)
    storage = adapters["storage"]

    collections = await list_collections(storage=storage)
    info = await collection_info("my-project", storage=storage)

References:
    - SEMANTISCAN_SPECIFICATION.md Section 44 (Async-First API)
    - SEMANTISCAN_SPECIFICATION.md Section 45 (Synchronous Wrappers)
    - SEMANTISCAN_SPECIFICATION.md Section 4 (Module Structure)
"""

from __future__ import annotations

import logging
from typing import Any

from .exceptions import (
    CollectionNotFoundError,
    RetrievalError,
    SemantiscanError,
)
from .models.collections import CollectionInfo, IndexStats
from .models.queries import QueryResult, RetrievalBatch
from .protocols import (
    EmbedderProtocol,
    LLMProtocol,
    VectorStoreProtocol,
)

logger = logging.getLogger(__name__)


# =============================================================================
# COLLECTION LIFECYCLE (fully implemented in Phase 1)
# =============================================================================


async def list_collections(
    *,
    storage: VectorStoreProtocol,
) -> list[str]:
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
        backend=info.get("backend", "unknown"),
    )


async def delete_collection(
    name: str,
    *,
    storage: VectorStoreProtocol,
    force: bool = False,
) -> None:
    """Delete a collection and all its vectors.

    Idempotent: no error if collection doesn't exist.

    Args:
        name: Collection name to delete.
        storage: Vector store backend.
        force: If True, delete even if collection contains documents.

    Raises:
        StorageError: If the deletion fails.
    """
    if hasattr(storage, "delete_collection"):
        import inspect

        sig = inspect.signature(storage.delete_collection)
        if "force" in sig.parameters:
            await storage.delete_collection(name, force=force)
        else:
            await storage.delete_collection(name)
    else:
        await storage.delete_collection(name)
    logger.info(f"Deleted collection: {name}")


async def create_collection(
    name: str,
    *,
    storage: VectorStoreProtocol,
    metadata: dict[str, Any] | None = None,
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
# RETRIEVAL OPERATIONS
# =============================================================================


async def retrieve(
    query: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    top_k: int = 10,
    strategy: str = "vector",
    filters: dict[str, Any] | None = None,
    llm: LLMProtocol | None = None,
    retrieval_config: dict[str, Any] | None = None,
    query_cache: Any | None = None,
    rerank: bool = False,
    rerank_model: str | None = None,
    collections: list[str] | None = None,
) -> RetrievalBatch:
    """Retrieve relevant chunks for a query (no LLM synthesis).

    This is the core retrieval function used by both the ``query``
    CLI command and the ``ask`` pipeline.  Strategy dispatch is
    handled by the retrieval factory (:func:`~semantiscan.retrieval.get_retriever`).

    Args:
        query: User query string.
        collection: Collection to search.
        storage: Vector store backend.
        embedder: Embedding generator.
        top_k: Number of results to return.
        strategy: Retrieval strategy (``"vector"``, ``"hybrid"``,
            ``"hyde"``, ``"multi_query"``).
        filters: Optional metadata filters.
        llm: LLM backend (required for ``"hyde"`` and ``"multi_query"``).
        retrieval_config: Optional strategy-specific config dict
            (e.g. ``{"semantic_weight": 0.7, "keyword_weight": 0.3}``).
        query_cache: Optional :class:`~semantiscan.cache.QueryCache` instance.
        rerank: If *True*, apply cross-encoder reranking post-retrieval.
        rerank_model: Optional cross-encoder model name for reranking.
        collections: List of collection names for cross-collection search.

    Returns:
        RetrievalBatch with scored results.

    Raises:
        RetrievalError: If retrieval fails.
        CollectionNotFoundError: If collection doesn't exist.
    """
    import time

    from .retrieval import get_retriever

    start = time.monotonic()

    # Phase 4: Check query cache (§63)
    if query_cache is not None:
        cached = query_cache.get(query, collection, strategy, top_k, filters)
        if cached is not None:
            duration = (time.monotonic() - start) * 1000
            return RetrievalBatch(
                results=cached,
                query=query,
                effective_query=query,
                strategy=f"{strategy}+cached",
                duration_ms=duration,
            )

    try:
        # Phase 4: Cross-collection retrieval (§22)
        if collections:
            from .retrieval import cross_collection_retrieve

            results = await cross_collection_retrieve(
                query,
                collections,
                embedder=embedder,
                storage=storage,
                top_k=top_k,
                strategy=strategy,
                filters=filters,
                llm=llm,
            )
        else:
            retriever = get_retriever(
                strategy,
                embedder=embedder,
                storage=storage,
                collection=collection,
                llm=llm,
                config=retrieval_config,
            )
            results = await retriever.retrieve(query, top_k=top_k, filters=filters)

        # Phase 4: Cross-encoder reranking (§23)
        if rerank and results:
            try:
                from .retrieval import rerank_with_cross_encoder

                results = await rerank_with_cross_encoder(
                    query,
                    results,
                    top_k=top_k,
                    model_name=rerank_model,
                )
            except Exception as e:
                logger.warning("Reranking failed, returning unranked results: %s", e)

        duration = (time.monotonic() - start) * 1000

        batch = RetrievalBatch(
            results=results,
            query=query,
            effective_query=query,
            strategy=strategy,
            duration_ms=duration,
        )

        # Phase 4: Populate query cache on miss (§63)
        if query_cache is not None:
            query_cache.put(query, collection, strategy, top_k, filters, results)

        return batch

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
    system_prompt: str | None = None,
    session_id: str | None = None,
    filters: dict[str, Any] | None = None,
    retrieval_config: dict[str, Any] | None = None,
    query_cache: Any | None = None,
    rerank: bool = False,
    rerank_model: str | None = None,
    collections: list[str] | None = None,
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
        retrieval_config: Optional strategy-specific config dict.
        query_cache: Optional :class:`~semantiscan.cache.QueryCache` instance.
        rerank: If *True*, apply cross-encoder reranking.
        rerank_model: Optional cross-encoder model name.
        collections: List of collection names for cross-collection search.

    Returns:
        QueryResult with answer, sources, and diagnostics.

    Raises:
        RetrievalError: If retrieval fails.
        LLMError: If LLM synthesis fails.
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
        llm=llm,
        retrieval_config=retrieval_config,
        query_cache=query_cache,
        rerank=rerank,
        rerank_model=rerank_model,
        collections=collections,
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
    config: dict[str, Any] | None = None,
    progress_callback: Any | None = None,
    llm: Any | None = None,
    embedding_cache: Any | None = None,
) -> IndexStats:
    """Index a codebase or directory for semantic search.

    Uses :class:`~semantiscan.indexing.IndexManager` to orchestrate the
    full pipeline: discover files → incremental check → chunk →
    batch embed → store.

    Args:
        path: Path to the directory to index.
        collection: Target collection name.
        storage: Vector store backend.
        embedder: Embedding generator.
        mode: Ingestion mode (``"snapshot"`` or ``"incremental"``).
        force: Force re-index even if unchanged.
        config: Optional config dict with chunking/indexing settings.
        progress_callback: ``callback(current, total)`` for progress updates.
        llm: Optional LLM for contextual enrichment (Phase 4 §14).
        embedding_cache: Optional :class:`~semantiscan.cache.EmbeddingCache` (Phase 4 §63).

    Returns:
        IndexStats with processing metrics.

    Raises:
        IndexingError: If indexing fails.
    """
    from pathlib import Path as _Path

    from .indexing.manager import IndexManager

    incremental = mode == "incremental"
    manager = IndexManager(
        embedder=embedder,
        storage=storage,
        collection=collection,
        config=config or {},
        llm=llm,
        embedding_cache=embedding_cache,
    )

    stats = await manager.index(
        _Path(path),
        incremental=incremental,
        force=force,
        progress_callback=progress_callback,
    )
    return stats


# =============================================================================
# CONTEXT ASSEMBLY HELPER
# =============================================================================


async def get_context_for_query(
    query: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    top_k: int = 10,
    strategy: str = "vector",
    filters: dict[str, Any] | None = None,
    llm: LLMProtocol | None = None,
    max_tokens: int | None = None,
) -> str:
    """Retrieve and assemble context for prompt injection.

    Convenience wrapper around :func:`retrieve` that returns a single
    formatted context string suitable for inclusion in LLM prompts.

    Args:
        query: User query string.
        collection: Collection to search.
        storage: Vector store backend.
        embedder: Embedding generator.
        top_k: Number of chunks to include.
        strategy: Retrieval strategy.
        filters: Optional metadata filters.
        llm: LLM backend (for advanced strategies).
        max_tokens: Optional token budget (approximate char limit × 4).

    Returns:
        Formatted context string with source annotations.
    """
    batch = await retrieve(
        query,
        collection=collection,
        storage=storage,
        embedder=embedder,
        top_k=top_k,
        strategy=strategy,
        filters=filters,
        llm=llm,
    )

    if not batch.results:
        return ""

    parts = []
    char_budget = (max_tokens * 4) if max_tokens else None
    total_chars = 0

    for r in batch.results:
        entry = (
            f"--- {r.source_file}:{r.start_line}-{r.end_line} "
            f"(score: {r.score:.3f}) ---\n{r.content}"
        )
        if char_budget is not None:
            if total_chars + len(entry) > char_budget:
                break
            total_chars += len(entry)
        parts.append(entry)

    return "\n\n".join(parts)


# =============================================================================
# SYNCHRONOUS WRAPPERS (spec §45)
# =============================================================================


def retrieve_sync(
    query: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    top_k: int = 10,
    strategy: str = "vector",
    filters: dict[str, Any] | None = None,
    llm: LLMProtocol | None = None,
    retrieval_config: dict[str, Any] | None = None,
    query_cache: Any | None = None,
    rerank: bool = False,
    rerank_model: str | None = None,
    collections: list[str] | None = None,
) -> RetrievalBatch:
    """Synchronous wrapper for :func:`retrieve`.

    Calls ``asyncio.run()`` internally.  Do **not** call from within
    an existing async context — use :func:`retrieve` directly instead.
    """
    import asyncio

    return asyncio.run(
        retrieve(
            query,
            collection=collection,
            storage=storage,
            embedder=embedder,
            top_k=top_k,
            strategy=strategy,
            filters=filters,
            llm=llm,
            retrieval_config=retrieval_config,
            query_cache=query_cache,
            rerank=rerank,
            rerank_model=rerank_model,
            collections=collections,
        )
    )


def ask_sync(
    question: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    llm: LLMProtocol,
    top_k: int = 10,
    strategy: str = "vector",
    system_prompt: str | None = None,
    session_id: str | None = None,
    filters: dict[str, Any] | None = None,
    retrieval_config: dict[str, Any] | None = None,
    query_cache: Any | None = None,
    rerank: bool = False,
    rerank_model: str | None = None,
    collections: list[str] | None = None,
) -> QueryResult:
    """Synchronous wrapper for :func:`ask`.

    Calls ``asyncio.run()`` internally.  Do **not** call from within
    an existing async context — use :func:`ask` directly instead.
    """
    import asyncio

    return asyncio.run(
        ask(
            question,
            collection=collection,
            storage=storage,
            embedder=embedder,
            llm=llm,
            top_k=top_k,
            strategy=strategy,
            system_prompt=system_prompt,
            session_id=session_id,
            filters=filters,
            retrieval_config=retrieval_config,
            query_cache=query_cache,
            rerank=rerank,
            rerank_model=rerank_model,
            collections=collections,
        )
    )


def index_codebase_sync(
    path: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    mode: str = "snapshot",
    force: bool = False,
    config: dict[str, Any] | None = None,
    progress_callback: Any | None = None,
    llm: Any | None = None,
    embedding_cache: Any | None = None,
) -> IndexStats:
    """Synchronous wrapper for :func:`index_codebase`.

    Calls ``asyncio.run()`` internally.  Do **not** call from within
    an existing async context — use :func:`index_codebase` directly instead.
    """
    import asyncio

    return asyncio.run(
        index_codebase(
            path,
            collection=collection,
            storage=storage,
            embedder=embedder,
            mode=mode,
            force=force,
            config=config,
            progress_callback=progress_callback,
            llm=llm,
            embedding_cache=embedding_cache,
        )
    )
