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
from datetime import datetime
from typing import Any

from .events import EventType, emit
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

    # Parse datetime strings from pgvector backend.
    created_at = info.get("created_at")
    if isinstance(created_at, str):
        try:
            created_at = datetime.fromisoformat(created_at)
        except ValueError:
            created_at = None

    updated_at = info.get("updated_at")
    if isinstance(updated_at, str):
        try:
            updated_at = datetime.fromisoformat(updated_at)
        except ValueError:
            updated_at = None

    return CollectionInfo(
        name=info.get("name", name),
        count=info.get("count", 0),
        embedding_dimension=info.get("embedding_dimension"),
        embedding_model=info.get("embedding_model") or info.get("embedding_model_name"),
        embedding_model_provider=info.get("embedding_model_provider"),
        metadata=info.get("metadata", {}),
        backend=info.get("backend", "unknown"),
        created_at=created_at if isinstance(created_at, datetime) else None,
        updated_at=updated_at if isinstance(updated_at, datetime) else None,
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
    emit(EventType.COLLECTION_DELETED, source="api.delete_collection", data={"name": name})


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
    emit(EventType.COLLECTION_CREATED, source="api.create_collection", data={"name": name})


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
    metadata_store: Any | None = None,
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

    emit(
        EventType.RETRIEVAL_STARTED,
        source="api.retrieve",
        data={"query": query, "collection": collection, "strategy": strategy, "top_k": top_k},
    )

    # Phase 4: Check query cache (§63)
    if query_cache is not None:
        cached = query_cache.get(query, collection, strategy, top_k, filters)
        if cached is not None:
            duration = (time.monotonic() - start) * 1000
            emit(
                EventType.CACHE_HIT,
                source="api.retrieve",
                data={"query": query, "collection": collection, "result_count": len(cached)},
                duration_ms=duration,
            )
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

        # Phase 2: Enrich results with stored metadata
        if metadata_store and results:
            try:
                chunk_ids = [r.chunk_id for r in results if r.chunk_id]
                if chunk_ids:
                    stored = metadata_store.get_metadata_batch(chunk_ids)
                    enriched = 0
                    for r in results:
                        if r.chunk_id and r.chunk_id in stored:
                            r.metadata.update(stored[r.chunk_id])
                            enriched += 1
                    if enriched:
                        logger.debug(
                            "Enriched %d/%d results with stored metadata", enriched, len(results)
                        )
            except Exception as e:
                logger.warning("Metadata enrichment failed, returning unenriched results: %s", e)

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
            emit(EventType.CACHE_MISS, source="api.retrieve", data={"query": query})
            query_cache.put(query, collection, strategy, top_k, filters, results)

        emit(
            EventType.RETRIEVAL_COMPLETE,
            source="api.retrieve",
            data={
                "query": query,
                "collection": collection,
                "strategy": strategy,
                "result_count": len(results),
            },
            duration_ms=duration,
        )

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


# ---------------------------------------------------------------------------
# Internal helpers for ask()
# ---------------------------------------------------------------------------


async def _rewrite_query(query: str, *, llm: Any, rewrite_provider: str | None = None) -> str:
    """Rewrite a user query via LLM for improved retrieval.

    Extracts technical terms and reformulates the question to be
    more search-friendly.  Falls back to the original query on error.

    Args:
        query: The original user query.
        llm: LLM protocol instance.
        rewrite_provider: Optional LLM provider key override for the
            rewrite call (IP-AUDIT-0002: ``query_rewrite_provider_key``).
            Passed as ``provider=`` to ``llm.chat()``.  Ignored silently
            if the LLM implementation does not accept it.

    Returns:
        Rewritten query string, or *query* unchanged on failure.
    """
    rewrite_prompt = (
        "Rewrite the following question to be more effective for "
        "semantic code search.  Extract key technical terms, expand "
        "abbreviations, and include relevant synonyms.  Reply with "
        "ONLY the rewritten query, nothing else.\n\n"
        f"Original: {query}"
    )
    try:
        # Build optional kwargs — only pass provider if set to avoid
        # breaking LLM implementations that don't accept it.
        extra_kwargs: dict[str, Any] = {}
        if rewrite_provider:
            extra_kwargs["provider"] = rewrite_provider
        rewritten = await llm.chat(
            rewrite_prompt,
            system="You are a search query optimizer.  Respond only with the rewritten query.",
            enable_rag=False,
            **extra_kwargs,
        )
        result = rewritten.strip() if rewritten and rewritten.strip() else query
        if result != query:
            emit(
                EventType.QUERY_REWRITTEN,
                source="api._rewrite_query",
                data={"original": query, "rewritten": result},
            )
        return result
    except Exception:
        logger.debug("Query rewriting failed; using original query")
        return query


def _build_prompt_with_vars(
    context: str,
    question: str,
    template_vars: dict[str, str] | None,
    system_prompt: str,
    run_metadata: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build the prompt for LLM synthesis via :class:`PromptManager`.

    Always uses the :class:`PromptManager` for rendering, which injects
    built-in runtime variables (date, user, host, git info, etc.)
    automatically.  Falls back to a simple inline prompt only when the
    ``PromptManager`` is unavailable or rendering fails.

    Args:
        context: Retrieved code context text.
        question: Original user question.
        template_vars: Optional template variable dict.  If a
            ``"template"`` key is present it selects a named template;
            otherwise ``"default"`` is used.
        system_prompt: System prompt (passed through when not using a
            template's own system prompt).
        run_metadata: Optional runtime metadata dict (repo_name,
            git_ref, query_original, query_rewritten) forwarded to
            :func:`get_builtin_vars` for built-in placeholder injection.

    Returns:
        ``(system_prompt, user_prompt)`` tuple.
    """
    template_name = "default"
    extra_vars: dict[str, str] = {}

    if template_vars:
        template_name = template_vars.get("template", "default")
        extra_vars = {k: v for k, v in template_vars.items() if k != "template"}

    try:
        from semantiscan.prompts import PromptManager

        pm = PromptManager()

        # IP-AUDIT-0002: prompt_template_path support — when template_name
        # looks like a file path (contains separators or ends with .toml),
        # load it into the PromptManager before rendering.
        if template_name and (
            "/" in template_name or "\\" in template_name or template_name.endswith(".toml")
        ):
            import os

            if os.path.isfile(template_name):
                template_name = pm.load_toml_file(template_name)
                logger.debug(
                    "Loaded custom template from file: %s (registered as '%s')",
                    template_vars.get("template") if template_vars else None,
                    template_name,
                )
            else:
                logger.warning(
                    "prompt_template_path '%s' not found; falling back to 'default'",
                    template_name,
                )
                template_name = "default"

        rendered_system, rendered_user = pm.render(
            template_name,
            context=context,
            question=question,
            extra_vars=extra_vars if extra_vars else None,
            run_metadata=run_metadata,
        )
        return rendered_system, rendered_user
    except Exception:
        logger.debug(
            "PromptManager render for '%s' failed; using inline prompt",
            template_name,
        )

    # Fallback: simple inline prompt (no built-in vars)
    if extra_vars:
        extra = "\n".join(f"{k}: {v}" for k, v in extra_vars.items())
        user_prompt = (
            f"Context from the codebase:\n\n{context}\n\n"
            f"Additional context:\n{extra}\n\n"
            f"Question: {question}"
        )
    else:
        user_prompt = f"Context from the codebase:\n\n{context}\n\nQuestion: {question}"

    return system_prompt, user_prompt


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
    template_vars: dict[str, str] | None = None,
    rewrite_query: bool = False,
    rewrite_provider: str | None = None,
    metadata_store: Any | None = None,
    context_buffer: int | None = None,
    max_context_tokens: int | None = None,
    tokenizer: Any | None = None,
) -> QueryResult:
    """RAG-powered Q&A about your codebase.

    Pipeline: query → [rewrite] → embed → retrieve → assemble context → LLM synthesis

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
        template_vars: Optional dict of template variables for prompt
            assembly. If a ``"template"`` key is present it names a
            registered prompt template; otherwise key-value pairs are
            injected into the default prompt.
        rewrite_query: If *True*, use the LLM to rewrite the query for
            improved retrieval before embedding.
        rewrite_provider: Optional LLM provider key override for query
            rewriting.  Sourced from ``LLMConfig.query_rewrite_provider_key``
            when called via CLI.  ``None`` uses the default LLM provider.
        metadata_store: Optional metadata store for result enrichment.
        context_buffer: Safety buffer in tokens to reserve below the
            context window limit for the LLM response.  Sourced from
            ``LLMProviderConfig.context_buffer`` when called via CLI.
            When set together with *max_context_tokens*, the effective
            budget is ``max_context_tokens - context_buffer``.
        max_context_tokens: Maximum tokens available for the assembled
            context.  When ``0`` or ``None``, the function attempts
            auto-detection from the LLM's context window (via
            ``llm.get_context_window()`` if available), falling back
            to no truncation if detection fails.
        tokenizer: Optional tokenizer implementing ``count_tokens(str) → int``.
            When provided, used for accurate token counting during context
            truncation.  Falls back to a ``len(text) // 4`` heuristic.

    Returns:
        QueryResult with answer, sources, and diagnostics.

    Raises:
        RetrievalError: If retrieval fails.
        LLMError: If LLM synthesis fails.
    """
    import time

    start = time.monotonic()

    emit(
        EventType.PIPELINE_STARTED,
        source="api.ask",
        data={"question": question, "collection": collection, "strategy": strategy},
    )
    # Step 0: Optional LLM-based query rewriting for improved retrieval
    effective_question = question
    if rewrite_query:
        effective_question = await _rewrite_query(
            question, llm=llm, rewrite_provider=rewrite_provider
        )

    # Step 1: Retrieve relevant chunks
    batch = await retrieve(
        effective_question,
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
        metadata_store=metadata_store,
    )

    if not batch.results:
        return QueryResult(
            answer="No relevant code found for your question.",
            query=question,
            strategy_used=strategy,
            duration_ms=(time.monotonic() - start) * 1000,
            retrieval_results=batch,
        )

    # Step 2: Assemble context (with optional token-budget truncation)
    context_parts = []
    sources = []

    # Determine effective token budget for context truncation.
    # When max_context_tokens is set, apply truncation using
    # context_buffer as the safety margin (IP-AUDIT-0002).
    effective_buffer = context_buffer if context_buffer is not None else 200

    # Auto-detect max_context_tokens from LLM when not explicitly set.
    effective_max_ctx = max_context_tokens
    if not effective_max_ctx or effective_max_ctx <= 0:
        if hasattr(llm, "get_context_window"):
            try:
                ctx_window = llm.get_context_window()
                if ctx_window and ctx_window > 0:
                    effective_max_ctx = ctx_window
                    logger.debug(
                        "Auto-detected context window: %d tokens (buffer=%d)",
                        ctx_window,
                        effective_buffer,
                    )
            except Exception as e:
                logger.debug("Context window auto-detection failed: %s", e)

    if effective_max_ctx is not None and effective_max_ctx > 0:
        from .pipelines.query_formatting import truncate_context_to_token_limit

        # Build chunk dicts in the format expected by the truncation fn
        _chunk_dicts = []
        for r in batch.results:
            _chunk_dicts.append(
                {
                    "content": r.content,
                    "score": r.score,
                    "metadata": {
                        "file_path": r.source_file,
                        "line_start": r.start_line,
                        "line_end": r.end_line,
                    },
                }
            )

        # Build token estimator: prefer explicit tokenizer, fallback to heuristic
        if tokenizer is not None and hasattr(tokenizer, "count_tokens"):

            def _estimate_tokens(text: str) -> int:
                return tokenizer.count_tokens(text)

        else:
            # Heuristic token estimator (≈4 chars/token)
            def _estimate_tokens(text: str) -> int:
                return len(text) // 4

        used_chunks, context_text = truncate_context_to_token_limit(
            chunks_with_metadata=_chunk_dicts,
            token_estimator=_estimate_tokens,
            token_limit=effective_max_ctx,
            show_sources_in_text=True,
            buffer_tokens=effective_buffer,
        )

        # Build sources from the actually-used chunks
        for chunk in used_chunks:
            meta = chunk.get("metadata", {})
            sources.append(
                {
                    "source_file": meta.get("file_path", "unknown"),
                    "start_line": meta.get("line_start"),
                    "end_line": meta.get("line_end"),
                    "score": chunk.get("score"),
                    "chunk_id": chunk.get("chunk_id"),
                }
            )

        if len(used_chunks) < len(batch.results):
            logger.debug(
                "Context truncated: %d/%d chunks used (budget=%d tokens, buffer=%d tokens)",
                len(used_chunks),
                len(batch.results),
                effective_max_ctx,
                effective_buffer,
            )
    else:
        # No token budget — include all retrieved chunks (original behaviour)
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

    # Build run metadata for built-in prompt variables
    run_meta: dict[str, Any] = {
        "query_original": question,
        "query_rewritten": effective_question if rewrite_query else question,
    }

    rendered_system, rendered_user = _build_prompt_with_vars(
        context_text,
        question,
        template_vars,
        system_prompt or default_system,
        run_metadata=run_meta,
    )

    answer = await llm.chat(
        rendered_user,
        system=rendered_system,
        session_id=session_id,
        enable_rag=False,  # External RAG pattern
    )

    duration = (time.monotonic() - start) * 1000

    emit(
        EventType.PIPELINE_COMPLETE,
        source="api.ask",
        data={
            "question": question,
            "collection": collection,
            "strategy": strategy,
            "source_count": len(sources),
            "has_answer": bool(answer and answer.strip()),
        },
        duration_ms=duration,
    )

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
    start_ref: str | None = None,
    end_ref: str | None = None,
    enable_blame: bool = False,
    metadata_db_path: str | None = None,
    enable_commit_llm_analysis: bool = False,
    commit_llm_provider: str | None = None,
    commit_llm_model: str | None = None,
    prompt_manager: Any | None = None,
) -> IndexStats:
    """Index a codebase or directory for semantic search.

    Uses :class:`~semantiscan.indexing.IndexManager` to orchestrate the
    full pipeline: discover files → incremental check → chunk →
    batch embed → store.

    Supports four ingestion modes via the Git-aware path:

    - ``snapshot``: Index all tracked files at HEAD (default).
    - ``incremental``: Index only files changed since last run.
    - ``historical``: Index all files at each commit in a range.
    - ``historical_delta``: Index only changed files per commit.

    When *mode* is ``historical`` or ``historical_delta``, or when
    *start_ref*/*end_ref*/*enable_blame* are provided, the Git-aware
    path is activated automatically.

    Args:
        path: Path to the directory to index.
        collection: Target collection name.
        storage: Vector store backend.
        embedder: Embedding generator.
        mode: Ingestion mode (``"snapshot"``, ``"incremental"``,
            ``"historical"``, or ``"historical_delta"``).
        force: Force re-index even if unchanged.
        config: Optional config dict with chunking/indexing settings.
        progress_callback: ``callback(current, total)`` for progress updates.
        llm: Optional LLM for contextual enrichment (Phase 4 §14).
        embedding_cache: Optional :class:`~semantiscan.cache.EmbeddingCache` (Phase 4 §63).
        start_ref: Start git reference for historical modes.
        end_ref: End git reference for historical modes.
        enable_blame: Collect git blame information.
        enable_commit_llm_analysis: Run LLM analysis on git commits
            during ingestion (Phase 3 commentator).
        commit_llm_provider: Override LLM provider for commit analysis.
        commit_llm_model: Override LLM model for commit analysis.
        prompt_manager: Optional PromptManager for template-based prompts.

    Returns:
        IndexStats with processing metrics.

    Raises:
        IndexingError: If indexing fails.
    """
    from pathlib import Path as _Path

    from .indexing.manager import IndexManager

    # ---- Mode routing (Phase 1 git wiring) ----
    # historical/historical_delta → always git-aware
    # incremental → git-aware for proper delta tracking
    # snapshot + git flags → git-aware
    # snapshot without flags → standard path (backward compat)
    if mode in ("historical", "historical_delta"):
        git_mode = mode
    elif mode == "incremental":
        git_mode = "incremental"
    elif start_ref or end_ref or enable_blame:
        git_mode = "snapshot"
    else:
        git_mode = None

    incremental = mode == "incremental" and git_mode is None

    # Phase 2: Metadata store initialization
    metadata_store = None
    if metadata_db_path:
        try:
            from pathlib import Path as _MPath

            from .core.metadata.store_client import MetadataStoreClient

            _mpath = _MPath(metadata_db_path)
            _mpath.parent.mkdir(parents=True, exist_ok=True)
            # Read optional table name from config
            _log_table = (
                (config or {})
                .get("metadata_store", {})
                .get("ingestion_log_table_name", MetadataStoreClient.DEFAULT_LOG_TABLE_NAME)
            )
            metadata_store = MetadataStoreClient(db_path=_mpath, log_table_name=_log_table)
            logger.info("Metadata store opened: %s", metadata_db_path)
        except Exception as e:
            logger.warning(
                "Failed to open metadata store (%s), proceeding without: %s", metadata_db_path, e
            )
            metadata_store = None

    # Phase 3: LLM commit analysis — resolve from config if not explicit
    _cfg = config or {}
    _git_cfg = _cfg.get("ingestion", {})
    if isinstance(_git_cfg, dict):
        _git_subcfg = _git_cfg.get("git", {})
    else:
        _git_subcfg = {}
    if not enable_commit_llm_analysis and isinstance(_git_subcfg, dict):
        enable_commit_llm_analysis = bool(_git_subcfg.get("enable_commit_llm_analysis", False))
    if commit_llm_provider is None and isinstance(_git_subcfg, dict):
        commit_llm_provider = _git_subcfg.get("commit_llm_provider_key")

    manager = IndexManager(
        embedder=embedder,
        storage=storage,
        collection=collection,
        config=config or {},
        llm=llm,
        embedding_cache=embedding_cache,
        git_mode=git_mode,
        start_ref=start_ref,
        end_ref=end_ref,
        enable_blame=enable_blame,
        metadata_store=metadata_store,
        enable_commit_llm_analysis=enable_commit_llm_analysis,
        commit_llm_provider=commit_llm_provider,
        commit_llm_model=commit_llm_model,
        prompt_manager=prompt_manager,
    )

    emit(
        EventType.INDEX_STARTED,
        source="api.index_codebase",
        data={"path": path, "collection": collection, "mode": mode},
    )

    try:
        stats = await manager.index(
            _Path(path),
            incremental=incremental,
            force=force,
            progress_callback=progress_callback,
        )

        emit(
            EventType.INDEX_COMPLETED,
            source="api.index_codebase",
            data={
                "collection": collection,
                "files_processed": stats.files_processed,
                "chunks_created": stats.chunks_created,
                "duration_seconds": stats.duration_seconds,
            },
            duration_ms=stats.duration_seconds * 1000,
        )

        return stats
    except Exception as e:
        emit(
            EventType.INDEX_FAILED,
            source="api.index_codebase",
            data={"collection": collection, "error": str(e)},
        )
        raise
    finally:
        # Phase 2: Clean up metadata store connection
        if metadata_store is not None:
            try:
                metadata_store.close()
            except Exception as e:
                logger.debug("metadata store close error: %s", e)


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
    metadata_store: Any | None = None,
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
            metadata_store=metadata_store,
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
    template_vars: dict[str, str] | None = None,
    rewrite_query: bool = False,
    rewrite_provider: str | None = None,
    metadata_store: Any | None = None,
    context_buffer: int | None = None,
    max_context_tokens: int | None = None,
    tokenizer: Any | None = None,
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
            template_vars=template_vars,
            rewrite_query=rewrite_query,
            rewrite_provider=rewrite_provider,
            metadata_store=metadata_store,
            context_buffer=context_buffer,
            max_context_tokens=max_context_tokens,
            tokenizer=tokenizer,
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
    start_ref: str | None = None,
    end_ref: str | None = None,
    enable_blame: bool = False,
    metadata_db_path: str | None = None,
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
            start_ref=start_ref,
            end_ref=end_ref,
            enable_blame=enable_blame,
            metadata_db_path=metadata_db_path,
        )
    )
