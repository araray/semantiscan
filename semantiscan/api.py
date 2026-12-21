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

import inspect
import logging
import math
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from .events import EventType, emit
from .exceptions import (
    CollectionNotFoundError,
    ConfigurationError,
    RetrievalError,
    SemantiscanError,
)
from .indexing.exact import (
    ExactIndexGeneration,
    ExactIndexReceipt,
    ExactIndexSearch,
    ExactIndexSelection,
    index_exact_generation,
    read_exact_chunks,
    search_exact_chunks,
    verify_exact_generation,
)
from .models.chunks import ProcessedChunk
from .models.collections import CollectionInfo, IndexStats
from .models.queries import Citation, QueryResult, RetrievalBatch, RetrievalResult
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


def _assess_retrieval_confidence(results: list[Any]) -> float:
    """Assess retrieval confidence from result scores (§176.2.1 CRAG hook).

    Delegates to :func:`~semantiscan.retrieval.crag.assess_retrieval_confidence`
    and returns the scalar confidence score.  The full
    :class:`~semantiscan.retrieval.crag.ConfidenceSignal` is available
    via the CRAG module directly.

    Args:
        results: Ordered retrieval results (most relevant first).

    Returns:
        Confidence score in [0.0, 1.0].
    """
    from .retrieval.crag import assess_retrieval_confidence

    scores = [getattr(r, "score", 0.0) for r in results]
    signal = assess_retrieval_confidence(scores)
    return signal.score


async def _maybe_await(value: Any) -> Any:
    """Await coroutine-like values while preserving sync legacy adapters."""
    if inspect.isawaitable(value):
        return await value
    return value


async def _load_metadata_batch(
    metadata_store: Any,
    chunk_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Load chunk metadata from MetaStore v2 or the legacy metadata store."""
    if not chunk_ids:
        return {}

    if hasattr(metadata_store, "get_resolved_chunk_metadata"):
        resolved = await _maybe_await(metadata_store.get_resolved_chunk_metadata(chunk_ids))
    elif hasattr(metadata_store, "get_metadata_batch"):
        resolved = await _maybe_await(metadata_store.get_metadata_batch(chunk_ids))
    else:
        return {}

    if not isinstance(resolved, dict):
        return {}
    return {str(key): value for key, value in resolved.items() if isinstance(value, dict)}


def _merge_citation(existing: Citation | None, candidate: Citation | None) -> Citation | None:
    """Merge citation metadata without discarding explicit backend citations."""
    if existing is None:
        return candidate
    if candidate is None:
        return existing

    return Citation(
        source=candidate.source or existing.source,
        start_line=candidate.start_line if candidate.start_line is not None else existing.start_line,
        end_line=candidate.end_line if candidate.end_line is not None else existing.end_line,
        chunk_id=candidate.chunk_id or existing.chunk_id,
        document_id=candidate.document_id or existing.document_id,
        uri=candidate.uri or existing.uri,
        chunk_pid=candidate.chunk_pid or existing.chunk_pid,
        chunk_entity_id=candidate.chunk_entity_id or existing.chunk_entity_id,
        file_entity_id=candidate.file_entity_id or existing.file_entity_id,
        repo_entity_id=candidate.repo_entity_id or existing.repo_entity_id,
        run_id=candidate.run_id or existing.run_id,
        valid_from=candidate.valid_from or existing.valid_from,
        valid_to=candidate.valid_to or existing.valid_to,
        confidence=(
            existing.confidence if existing.confidence is not None else candidate.confidence
        ),
        namespace=candidate.namespace or existing.namespace,
        provenance={**existing.provenance, **candidate.provenance},
        metadata={**existing.metadata, **candidate.metadata},
    )


async def _enrich_results_with_metadata(
    results: list[RetrievalResult],
    metadata_store: Any,
) -> int:
    """Merge stored chunk metadata into retrieval results and refresh citations."""
    chunk_ids = [r.chunk_id for r in results if r.chunk_id]
    stored = await _load_metadata_batch(metadata_store, chunk_ids)
    enriched = 0

    for result in results:
        if not result.chunk_id:
            continue
        stored_metadata = stored.get(result.chunk_id)
        if not stored_metadata:
            continue

        result.metadata.update(stored_metadata)
        candidate = Citation.from_metadata(
            result.metadata,
            chunk_id=result.chunk_id,
            score=result.score,
            strategy=result.strategy,
        )
        result.citation = _merge_citation(result.citation, candidate)
        enriched += 1

    return enriched


def _source_from_retrieval_result(result: RetrievalResult) -> dict[str, Any]:
    """Build a public source dictionary from a retrieval result."""
    source = {
        "source_file": result.source_file,
        "start_line": result.start_line,
        "end_line": result.end_line,
        "score": result.score,
        "chunk_id": result.chunk_id,
    }
    citation = result.to_citation()
    if citation is not None:
        source["citation"] = citation.to_dict()
    return source


def _retrieval_config_with_as_of(
    retrieval_config: dict[str, Any] | None,
    as_of: str | None,
) -> dict[str, Any] | None:
    """Return a retrieval config carrying top-level temporal scope."""
    if as_of is None:
        return retrieval_config

    if retrieval_config is None:
        return {"as_of": as_of}

    if retrieval_config.get("as_of") == as_of:
        return retrieval_config

    merged = dict(retrieval_config)
    merged.setdefault("as_of", as_of)
    return merged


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
    graph_store: Any | None = None,
    as_of: str | None = None,
    actor_id: str | None = None,
    workspace: str | None = None,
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
            ``"hyde"``, ``"multi_query"``, ``"graph_enhanced"``,
            ``"sota"``).
        filters: Optional metadata filters.
        llm: LLM backend (required for ``"hyde"`` and ``"multi_query"``).
        retrieval_config: Optional strategy-specific config dict
            (e.g. ``{"semantic_weight": 0.7, "keyword_weight": 0.3}``).
        query_cache: Optional :class:`~semantiscan.cache.QueryCache` instance.
        rerank: If *True*, apply cross-encoder reranking post-retrieval.
        rerank_model: Optional cross-encoder model name for reranking.
        collections: List of collection names for cross-collection search.
        metadata_store: Optional MetaStoreProtocol for result enrichment
            and chunk→entity resolution in graph-enhanced retrieval.
        graph_store: Optional ``GraphStoreProtocol`` for graph-enhanced
            retrieval (Phase 9C).  When ``strategy="graph_enhanced"`` and
            this is provided, graph expansion is applied post-retrieval.
        as_of: ISO timestamp or commit SHA for temporal filtering
            (SOTA T axis, §40.2).  ``None`` = latest (no filtering).
        actor_id: Acting user/agent identifier for ACL filtering
            (SOTA A axis, §40.2).  ``None`` = open access.
        workspace: Workspace/tenant scope for multi-tenant ACL.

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
                total_found=len(cached),
            )

    try:
        # Phase 13: SOTA pipeline orchestrator (§40.3)
        # SOTA is a meta-strategy that composes S+O+T+A axes internally.
        # It is handled here rather than in get_retriever() because it
        # returns a RetrievalBatch directly and needs parameters (as_of,
        # actor_id) that the RetrieverProtocol does not expose.
        if strategy == "sota":
            from .retrieval.sota import SOTAConfig, sota_retrieve

            sota_cfg_dict = retrieval_config or {}
            sota_config = SOTAConfig.from_config_dict(sota_cfg_dict)

            batch = await sota_retrieve(
                query,
                collection=collection,
                storage=storage,
                embedder=embedder,
                top_k=top_k,
                filters=filters,
                llm=llm,
                meta_store=metadata_store,
                graph_store=graph_store,
                config=sota_config,
                retrieval_config=retrieval_config,
                as_of=as_of,
                actor_id=actor_id,
                workspace=workspace,
            )

            # Populate query cache on miss
            if query_cache is not None:
                emit(EventType.CACHE_MISS, source="api.retrieve", data={"query": query})
                query_cache.put(query, collection, strategy, top_k, filters, batch.results)

            return batch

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
            retriever_config = (
                _retrieval_config_with_as_of(retrieval_config, as_of)
                if strategy == "graph_enhanced"
                else retrieval_config
            )
            retriever = get_retriever(
                strategy,
                embedder=embedder,
                storage=storage,
                collection=collection,
                llm=llm,
                config=retriever_config,
                graph_store=graph_store,
                meta_store=metadata_store,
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
                enriched = await _enrich_results_with_metadata(results, metadata_store)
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
            total_found=len(results),
        )

        # §176.2.1 CRAG — retrieval confidence signal & compensatory retrieval.
        # Compute confidence and trigger fallback if a knowledge gap is
        # detected.  Compensatory retrieval tries a broader strategy or
        # expanded top_k as a one-shot fallback (no recursion).
        confidence = _assess_retrieval_confidence(results)
        batch.metadata["retrieval_confidence"] = confidence

        from .retrieval.crag import assess_retrieval_confidence as _crag_assess
        from .retrieval.crag import detect_knowledge_gap

        scores = [getattr(r, "score", 0.0) for r in results]
        signal = _crag_assess(scores)

        if detect_knowledge_gap(signal) and strategy in ("vector", "keyword"):
            # Compensatory retrieval: try hybrid strategy as fallback
            try:
                fallback_strategy = "hybrid"
                fb_retriever = get_retriever(
                    fallback_strategy,
                    embedder=embedder,
                    storage=storage,
                    collection=collection,
                    llm=llm,
                    config=retrieval_config,
                    graph_store=graph_store,
                    meta_store=metadata_store,
                )
                fb_results = await fb_retriever.retrieve(query, top_k=top_k, filters=filters)
                fb_confidence = _assess_retrieval_confidence(fb_results)

                if fb_confidence > confidence and fb_results:
                    logger.info(
                        "CRAG compensatory retrieval improved confidence: "
                        "%.2f → %.2f (fallback=%s)",
                        confidence,
                        fb_confidence,
                        fallback_strategy,
                    )
                    results = fb_results
                    batch = RetrievalBatch(
                        results=results,
                        query=query,
                        effective_query=query,
                        strategy=f"{strategy}+crag:{fallback_strategy}",
                        duration_ms=(time.monotonic() - start) * 1000,
                        total_found=len(results),
                    )
                    batch.metadata["retrieval_confidence"] = fb_confidence
                    batch.metadata["crag_compensatory"] = True
                    batch.metadata["original_confidence"] = confidence
            except Exception as e:
                logger.debug("CRAG compensatory retrieval failed: %s", e)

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
    graph_store: Any | None = None,
    as_of: str | None = None,
    actor_id: str | None = None,
    workspace: str | None = None,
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
        graph_store: Optional ``GraphStoreProtocol`` for graph-enhanced
            retrieval.  Forwarded to ``retrieve()``.
        context_buffer: Safety buffer in tokens to reserve below the
            context window limit for the LLM response.  Sourced from
            ``LLMProviderConfig.context_buffer`` when called via CLI.
            When set together with *max_context_tokens*, the effective
            budget is ``max_context_tokens - context_buffer``.
        max_context_tokens: Maximum tokens for packed retrieval evidence.
            When ``0`` or ``None``, the function attempts
            auto-detection from the LLM's context window (via
            ``llm.get_context_window()`` if available), falling back
            to no truncation if detection fails.
        tokenizer: Optional tokenizer implementing ``count_tokens(str) → int``.
            When provided, used for accurate token counting during context
            truncation. Falls back to LLMCore's character estimator.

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
        graph_store=graph_store,
        as_of=as_of,
        actor_id=actor_id,
        workspace=workspace,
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
            citation = r.to_citation()
            _chunk_dicts.append(
                {
                    "chunk_id": r.chunk_id,
                    "content": r.content,
                    "score": r.score,
                    "citation": citation.to_dict() if citation else None,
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
            from llmcore.tokens import count_tokens as _estimate_tokens

        used_chunks, context_text = truncate_context_to_token_limit(
            chunks_with_metadata=_chunk_dicts,
            token_estimator=_estimate_tokens,
            token_limit=effective_max_ctx,
            show_sources_in_text=True,
            buffer_tokens=effective_buffer,
            strict_token_limit=True,
        )

        if not used_chunks:
            return QueryResult(
                answer="No retrieved code fits the available context budget.",
                sources=[],
                query=question,
                strategy_used=strategy,
                session_id=session_id,
                retrieval_results=batch,
                duration_ms=(time.monotonic() - start) * 1000,
            )

        # Build sources from the actually-used chunks
        for chunk in used_chunks:
            meta = chunk.get("metadata", {})
            source = {
                "source_file": meta.get("file_path", "unknown"),
                "start_line": meta.get("line_start"),
                "end_line": meta.get("line_end"),
                "score": chunk.get("score"),
                "chunk_id": chunk.get("chunk_id"),
            }
            if chunk.get("citation"):
                source["citation"] = chunk["citation"]
            sources.append(source)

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
            sources.append(_source_from_retrieval_result(r))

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
    meta_store_v2: Any | None = None,
    enrichment_manager: Any | None = None,
    snapshot_reader: Callable[[Path], bytes | None] | None = None,
    snapshot_sink: Callable[[Sequence[ProcessedChunk]], Awaitable[None]] | None = None,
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
        meta_store_v2: Optional MetaStoreProtocol implementation for
            knowledge graph updates and event emission (§58).
        enrichment_manager: Optional ``EnrichmentManager`` for inline
            enrichment after ``CHUNK_INGESTED`` events (§72.2).
        snapshot_reader: Optional read policy for a working-tree text snapshot.
            Returning None skips a discovered file. Each included chunk stores
            the SHA-256 revision of the bytes supplied by this callback.
        snapshot_sink: Optional consumer of each acknowledged vector batch.
            Requires snapshot_reader. Consumers must leave the chunks unchanged.

    Returns:
        IndexStats with processing metrics.

    Raises:
        IndexingError: If indexing fails.
    """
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
    if snapshot_sink is not None and snapshot_reader is None:
        raise ValueError("snapshot_sink requires snapshot_reader")
    if snapshot_reader is not None and (mode != "snapshot" or git_mode is not None):
        raise ValueError("snapshot_reader requires a working-tree snapshot without Git flags")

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
        meta_store_v2=meta_store_v2,
        enrichment_manager=enrichment_manager,
    )

    emit(
        EventType.INDEX_STARTED,
        source="api.index_codebase",
        data={"path": path, "collection": collection, "mode": mode},
    )

    try:
        stats = await manager.index(
            Path(path),
            incremental=incremental,
            force=force,
            progress_callback=progress_callback,
            snapshot_reader=snapshot_reader,
            snapshot_sink=snapshot_sink,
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
    retrieval_config: dict[str, Any] | None = None,
    metadata_store: Any | None = None,
    graph_store: Any | None = None,
    as_of: str | None = None,
    actor_id: str | None = None,
    workspace: str | None = None,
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
        retrieval_config: Optional strategy-specific config dict.
        metadata_store: Optional MetaStoreProtocol for result enrichment.
        graph_store: Optional ``GraphStoreProtocol`` for graph-enhanced
            retrieval.
        as_of: ISO timestamp or commit SHA for temporal filtering.
        actor_id: Acting user/agent identifier for ACL filtering.
        workspace: Workspace/tenant scope for multi-tenant ACL.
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
        retrieval_config=retrieval_config,
        metadata_store=metadata_store,
        graph_store=graph_store,
        as_of=as_of,
        actor_id=actor_id,
        workspace=workspace,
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
# CLASS-BASED FACADE (spec §156)
# =============================================================================


class SemantiscanAPI:
    """Class-based facade bundling backends and configuration.

    Wraps the functional API with pre-bound backends.  Provides
    additional convenience methods for memory, metadata, and graph
    operations that require coordination across multiple subsystems.

    Usage::

        # From llmcore (production)
        from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore
        core = await LLMCore.create()
        adapters = create_adapters_from_llmcore(core)
        api = SemantiscanAPI(
            storage=adapters["storage"],
            embedder=adapters["embedder"],
            llm=adapters["llm"],
            tokenizer=adapters["tokenizer"],
        )
        result = await api.ask("How does auth work?", collection="proj")
        await api.close()

        # Standalone (testing)
        api = SemantiscanAPI(
            storage=InMemoryVectorStore(),
            embedder=SimpleEmbedder(dim=384),
        )

    References:
        - Spec §156: SemantiscanAPI Class-Based Facade
        - Spec §157: v1.0 API Additions (Memory, Metadata, Graph)

    .. versionadded:: 0.38.0
    """

    def __init__(
        self,
        *,
        storage: VectorStoreProtocol,
        embedder: EmbedderProtocol,
        llm: LLMProtocol | None = None,
        tokenizer: Any | None = None,
        meta_store: Any | None = None,
        graph_store: Any | None = None,
        memory_service: Any | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Initialise the API facade with protocol-typed backends.

        Args:
            storage: Vector store backend (required).
            embedder: Embedding generator (required).
            llm: LLM backend (optional; required for ``ask()``).
            tokenizer: Token counter (optional; improves context budgeting).
            meta_store: MetaStoreProtocol implementation (optional;
                required for ``metadata_*`` methods).
            graph_store: GraphStoreProtocol implementation (optional;
                graceful degradation when absent).
            memory_service: MemoryService instance (optional;
                required for ``memory_*`` methods).
            config: Additional configuration dict.
        """
        self._storage = storage
        self._embedder = embedder
        self._llm = llm
        self._tokenizer = tokenizer
        self._meta_store = meta_store
        self._graph_store = graph_store
        self._memory_service = memory_service
        self._config = config or {}
        self._closed = False

    # -- helpers --------------------------------------------------------------

    def _require_llm(self, operation: str) -> LLMProtocol:
        """Raise ``ConfigurationError`` if LLM is not configured."""
        if self._llm is None:
            raise ConfigurationError(
                f"{operation}() requires an LLM backend. "
                f"Provide llm= to SemantiscanAPI() or use .from_llmcore().",
                code="API_MISSING_LLM",
            )
        return self._llm

    def _require_meta_store(self, operation: str) -> Any:
        """Raise ``ConfigurationError`` if MetaStore is not configured."""
        if self._meta_store is None:
            raise ConfigurationError(
                f"{operation}() requires a MetaStore backend. "
                f"Provide meta_store= to SemantiscanAPI().",
                code="API_MISSING_METASTORE",
            )
        return self._meta_store

    def _require_memory_service(self, operation: str) -> Any:
        """Raise ``ConfigurationError`` if MemoryService is not configured."""
        if self._memory_service is None:
            raise ConfigurationError(
                f"{operation}() requires a MemoryService. "
                f"Provide memory_service= to SemantiscanAPI().",
                code="API_MISSING_MEMORY",
            )
        return self._memory_service

    # -- factory --------------------------------------------------------------

    @classmethod
    def from_llmcore(
        cls,
        llmcore_instance: Any,
        *,
        meta_store: Any | None = None,
        graph_store: Any | None = None,
        memory_service: Any | None = None,
        auto_memory: bool = True,
        config: dict[str, Any] | None = None,
    ) -> SemantiscanAPI:
        """Create a ``SemantiscanAPI`` from an llmcore instance.

        Convenience factory that extracts adapters from an initialised
        ``LLMCore`` object.

        Args:
            llmcore_instance: An initialised ``LLMCore`` instance.
            meta_store: Optional MetaStoreProtocol implementation.
                Also reused as the MemoryService's store when memory is
                auto-built.
            graph_store: Optional GraphStoreProtocol implementation.
            memory_service: Optional MemoryService.  When provided it is
                used as-is (``auto_memory`` is ignored).
            auto_memory: When True (default) and ``memory_service`` is
                omitted, build a default MemoryService from the llmcore
                adapters plus ``config`` (``metastore`` / ``memory``
                sections; SQLite at ``~/.llmcore/metastore.db`` by
                default).  On failure, memory stays disabled and a
                single warning is logged.
            config: Additional configuration dict.

        Returns:
            Configured ``SemantiscanAPI`` instance.

        Raises:
            ConfigurationError: If adapter creation fails.
        """
        try:
            from .adapters.llmcore_adapter import create_adapters_from_llmcore

            adapters = create_adapters_from_llmcore(llmcore_instance)
        except Exception as exc:
            raise ConfigurationError(
                f"Failed to create adapters from llmcore instance: {exc}",
                code="API_ADAPTER_CREATION_FAILED",
            ) from exc

        if memory_service is None:
            if auto_memory:
                memory_service = cls._build_default_memory_service(
                    adapters,
                    meta_store=meta_store,
                    config=config,
                )
            else:
                logger.warning(
                    "semantiscan memory disabled: auto_memory=False and no "
                    "memory_service provided; memory_* methods will raise "
                    "ConfigurationError"
                )

        return cls(
            storage=adapters["storage"],
            embedder=adapters["embedder"],
            llm=adapters.get("llm"),
            tokenizer=adapters.get("tokenizer"),
            meta_store=meta_store,
            graph_store=graph_store,
            memory_service=memory_service,
            config=config,
        )

    @staticmethod
    def _build_default_memory_service(
        adapters: dict[str, Any],
        *,
        meta_store: Any | None,
        config: dict[str, Any] | None,
        timeout: float = 60.0,
    ) -> Any | None:
        """Auto-build a default MemoryService for ``from_llmcore``.

        Delegates to the canonical construction path
        (:func:`semantiscan.memory.factory.build_memory_service`),
        reusing the llmcore-derived adapters for the vector plane.

        The build runs in a temporary event loop (directly, or in a
        worker thread when called from async code).  Loop-bound
        resources (the asyncpg pool) are released before that loop is
        discarded so the store reconnects lazily inside the caller's
        real event loop; aiosqlite connections need no such handling
        (each call binds to the then-current running loop).

        Args:
            adapters: llmcore-derived adapter dict.
            meta_store: Pre-built MetaStore to reuse (optional).
            config: Raw configuration dict.
            timeout: Wall-clock cap (seconds) for the async-context
                build path.

        Returns:
            A working MemoryService, or ``None`` (with a single warning
            naming the missing piece) when construction cannot proceed.
        """
        import asyncio

        try:
            from .memory.factory import build_memory_service

            async def _build() -> Any:
                service = await build_memory_service(
                    config,
                    meta_store=meta_store,
                    embedder=adapters.get("embedder"),
                    vector_store=adapters.get("storage"),
                    llm=adapters.get("llm"),
                )
                # This coroutine runs in a throwaway loop.  An asyncpg
                # pool created here (postgres backend) would be bound to
                # it and unusable afterwards — drop the pool now; the
                # store recreates it lazily in the caller's loop on
                # first use (schema is already ensured).  Only an owned
                # store may be touched: an injected one belongs to the
                # caller (and never connected inside this loop anyway).
                if service.owns_meta_store:
                    from .metastore import PostgresMetaStore

                    if PostgresMetaStore is not None and isinstance(
                        service.meta_store, PostgresMetaStore
                    ):
                        await service.meta_store.close()
                return service

            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # No running loop — safe to run directly.
                service = asyncio.run(_build())
            else:
                # Called from async context — run in an abandonable
                # daemon thread with its own loop so a slow build can
                # never block the caller's event loop past ``timeout``.
                service = SemantiscanAPI._run_build_in_thread(_build(), timeout=timeout)
            logger.debug("Auto-built default MemoryService for from_llmcore")
            return service
        except Exception as exc:
            logger.warning(
                "semantiscan memory disabled: failed to auto-build MemoryService (%s); "
                "memory_* methods will raise ConfigurationError",
                exc,
            )
            return None

    @staticmethod
    def _run_build_in_thread(coro: Any, *, timeout: float) -> Any:
        """Run *coro* to completion in a daemon thread with its own loop.

        Unlike ``ThreadPoolExecutor.submit(...).result(timeout=...)``
        (whose executor ``__exit__`` still joins the worker), this
        enforces the timeout for real: after ``timeout`` seconds the
        worker thread is abandoned rather than joined, so a hung build
        cannot stall the caller — and a build that completes late is
        closed by the worker itself instead of leaking its MetaStore
        connection/pool.

        Args:
            coro: Coroutine to run (should resolve to an object with an
                async ``close()`` for late-completion cleanup).
            timeout: Seconds to wait before abandoning the build.

        Returns:
            The coroutine's result.

        Raises:
            TimeoutError: If the build did not finish within ``timeout``.
            Exception: Whatever the coroutine raised.
        """
        import asyncio
        import threading

        lock = threading.Lock()
        state: dict[str, Any] = {"result": None, "error": None, "abandoned": False}

        async def _runner() -> None:
            try:
                result = await coro
            except BaseException as exc:  # noqa: BLE001 — handed to the caller below
                with lock:
                    state["error"] = exc
                return
            with lock:
                if not state["abandoned"]:
                    state["result"] = result
                    return
            # The caller gave up waiting — dispose of the late result in
            # this thread's loop so nothing leaks.
            close = getattr(result, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    logger.warning(
                        "Failed to close MemoryService built after timeout", exc_info=True
                    )

        thread = threading.Thread(
            target=asyncio.run,
            args=(_runner(),),
            name="semantiscan-memory-build",
            daemon=True,
        )
        thread.start()
        thread.join(timeout)
        with lock:
            if state["error"] is not None:
                raise state["error"]
            if state["result"] is not None:
                return state["result"]
            state["abandoned"] = True
        raise TimeoutError(f"MemoryService auto-build timed out after {timeout:.0f}s")

    # -- collection lifecycle -------------------------------------------------

    async def list_collections(self) -> list[str]:
        """List all available collections.

        Returns:
            Sorted list of collection names.
        """
        return await list_collections(storage=self._storage)

    async def collection_info(
        self,
        collection: str,
    ) -> CollectionInfo:
        """Get detailed information about a collection.

        Args:
            collection: Collection name.

        Returns:
            CollectionInfo with document count, metadata, etc.
        """
        return await collection_info(collection, storage=self._storage)

    async def create_collection(
        self,
        collection: str,
        **kwargs: Any,
    ) -> None:
        """Create a new collection.

        Args:
            collection: Name for the new collection.
            **kwargs: Backend-specific options.
        """
        await create_collection(collection, storage=self._storage, **kwargs)

    async def index_exact_generation(
        self,
        collection: str,
        generation: ExactIndexGeneration,
        *,
        batch_size: int = 100,
    ) -> ExactIndexReceipt:
        """Create or idempotently verify a caller-defined exact generation.

        This preserves caller-owned chunk IDs, text, and provenance metadata.
        The returned seal covers API custody; it does not make a mutable vector
        backend immutable to holders of direct storage credentials.
        """
        return await index_exact_generation(
            collection,
            generation,
            storage=self._storage,
            embedder=self._embedder,
            batch_size=batch_size,
        )

    async def verify_exact_generation(
        self, receipt: ExactIndexReceipt, generation: ExactIndexGeneration, *, batch_size: int = 100
    ) -> ExactIndexReceipt:
        """Check saved evidence against storage without creating a collection or using a model."""
        return await verify_exact_generation(
            receipt, generation, storage=self._storage, batch_size=batch_size
        )

    async def read_exact_chunks(
        self, receipt: ExactIndexReceipt, manifest: dict[str, Any], chunk_ids: list[str],
        *, byte_budget: int = 65_536,
    ) -> ExactIndexSelection:
        """Read a verified, ordered subset without embeddings or index writes."""
        return await read_exact_chunks(
            receipt, manifest, chunk_ids, storage=self._storage, byte_budget=byte_budget,
        )

    async def search_exact_chunks(
        self, receipt: ExactIndexReceipt, manifest: dict[str, Any],
        query_embedding: list[float], chunk_ids: list[str], *, top_k: int = 8,
        byte_budget: int = 65_536,
    ) -> ExactIndexSearch:
        """Rank and verify results from an explicitly scoped exact generation."""
        return await search_exact_chunks(
            receipt, manifest, query_embedding, chunk_ids, storage=self._storage,
            top_k=top_k, byte_budget=byte_budget,
        )

    async def delete_collection(self, collection: str, *, force: bool = False) -> None:
        """Delete a collection and all its data.

        Args:
            collection: Collection to delete.
        """
        await delete_collection(collection, storage=self._storage, force=force)

    # -- retrieval ------------------------------------------------------------

    def vector_capabilities(self) -> dict[str, Any]:
        """Describe declared storage capabilities without claiming a health probe.

        Unknown backends retain unknown persistence. Filter deletion requires
        an explicit declaration: a silent zero from an unsupported adapter must
        not be mistaken for verified absence of matching records.
        """
        return {
            "backend": type(self._storage).__name__,
            "persistence": getattr(self._storage, "persistence", "unknown"),
            "filter_delete": getattr(self._storage, "supports_filter_delete", False) is True,
        }

    async def add_texts(
        self, collection: str, texts: list[str], *,
        ids: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Embed and upsert caller-owned text/IDs/metadata through bound adapters.

        This is a mutable vector API, not an exact-generation custody receipt
        or an authoritative memory lifecycle. Validation precedes embedding.
        """
        if not isinstance(collection, str) or not collection.strip():
            raise ValueError("collection is required")
        if not isinstance(texts, list) or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("texts must contain nonblank strings")
        ids = [str(uuid.uuid4()) for _ in texts] if ids is None else list(ids)
        metadatas = [{} for _ in texts] if metadatas is None else [dict(m) for m in metadatas]
        if len(ids) != len(texts) or len(metadatas) != len(texts):
            raise ValueError("text, ID and metadata counts must match")
        if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("IDs must be unique nonblank strings")
        for meta in metadatas:
            for key, value in meta.items():
                if (not isinstance(key, str) or not key
                        or type(value) not in (str, int, float, bool)
                        or isinstance(value, float) and not math.isfinite(value)):
                    raise ValueError("metadata must contain finite scalar values with string keys")
        if not texts:
            return []
        embeddings = await self._embedder.embed(texts)
        if len(embeddings) != len(texts):
            raise ValueError("embedder returned the wrong vector count")
        if not embeddings[0] or any(len(v) != len(embeddings[0]) or any(type(x) not in (int, float) or not math.isfinite(x) for x in v) for v in embeddings):
            raise ValueError("embedder returned invalid vector dimensions or values")
        await self._storage.add(collection, ids, embeddings, texts, metadatas)
        return ids

    async def get_vectors(self, collection: str, ids: list[str]) -> list[dict[str, Any]]:
        """Read stored text and metadata by ID, without private adapter access."""
        return await self._storage.get(collection, ids) if ids else []

    async def delete_vectors(
        self, collection: str, *, ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Delete by IDs or supported filters, returning the backend's count.

        Mixed ID/filter semantics vary between adapters and are rejected.
        Unsupported filter deletion raises rather than reporting zero matches.
        """
        if (ids is None) == (filters is None):
            raise ValueError("provide exactly one of ids or filters")
        if ids is not None and not ids:
            return 0
        if filters is not None:
            if not filters:
                raise ValueError("empty deletion filters are not allowed")
            if not self.vector_capabilities()["filter_delete"]:
                raise NotImplementedError("backend does not declare filter deletion support")
        count = await self._storage.delete(collection, ids=ids, filters=filters)
        if type(count) is not int or count < 0:
            raise ValueError("backend did not report a valid deletion count")
        return count

    async def retrieve(
        self,
        query: str,
        *,
        collection: str,
        top_k: int = 10,
        strategy: str = "vector",
        filters: dict[str, Any] | None = None,
        retrieval_config: dict[str, Any] | None = None,
        query_cache: Any | None = None,
        rerank: bool = False,
        rerank_model: str | None = None,
        collections: list[str] | None = None,
        metadata_store: Any | None = None,
        as_of: str | None = None,
        actor_id: str | None = None,
        workspace: str | None = None,
    ) -> RetrievalBatch:
        """Retrieve relevant chunks for a query.

        Delegates to the functional ``retrieve()`` with pre-bound
        backends.

        Args:
            query: Search query string.
            collection: Collection to search.
            top_k: Number of results.
            strategy: Retrieval strategy (including ``"sota"`` for the
                full S+O+T+A pipeline).
            filters: Optional metadata filters.
            retrieval_config: Strategy-specific config.
            query_cache: Optional query cache.
            rerank: Apply cross-encoder reranking.
            rerank_model: Cross-encoder model name.
            collections: Cross-collection search targets.
            metadata_store: Override MetaStore for this call.
            as_of: ISO timestamp or commit SHA for temporal filtering
                (SOTA T axis).  ``None`` = latest.
            actor_id: Actor identifier for ACL filtering (SOTA A axis).
                ``None`` = open access.
            workspace: Workspace/tenant scope for multi-tenant ACL.

        Returns:
            RetrievalBatch with scored results.
        """
        return await retrieve(
            query,
            collection=collection,
            storage=self._storage,
            embedder=self._embedder,
            top_k=top_k,
            strategy=strategy,
            filters=filters,
            llm=self._llm,
            retrieval_config=retrieval_config,
            query_cache=query_cache,
            rerank=rerank,
            rerank_model=rerank_model,
            collections=collections,
            metadata_store=metadata_store or self._meta_store,
            graph_store=self._graph_store,
            as_of=as_of,
            actor_id=actor_id,
            workspace=workspace,
        )

    async def get_context_for_query(
        self,
        query: str,
        *,
        collection: str,
        top_k: int = 10,
        strategy: str = "vector",
        filters: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        retrieval_config: dict[str, Any] | None = None,
        as_of: str | None = None,
        actor_id: str | None = None,
        workspace: str | None = None,
    ) -> str:
        """Retrieve and format context for LLM prompt injection.

        Args:
            query: Search query.
            collection: Collection to search.
            top_k: Number of chunks.
            strategy: Retrieval strategy.
            filters: Optional metadata filters.
            max_tokens: Token budget (approximate).
            retrieval_config: Strategy-specific config.
            as_of: ISO timestamp or commit SHA for temporal filtering.
            actor_id: Actor identifier for ACL filtering.
            workspace: Workspace/tenant scope for multi-tenant ACL.

        Returns:
            Formatted context string with source annotations.
        """
        return await get_context_for_query(
            query,
            collection=collection,
            storage=self._storage,
            embedder=self._embedder,
            top_k=top_k,
            strategy=strategy,
            filters=filters,
            llm=self._llm,
            max_tokens=max_tokens,
            retrieval_config=retrieval_config,
            metadata_store=self._meta_store,
            graph_store=self._graph_store,
            as_of=as_of,
            actor_id=actor_id,
            workspace=workspace,
        )

    # -- RAG Q&A --------------------------------------------------------------

    async def ask(
        self,
        question: str,
        *,
        collection: str,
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
        context_buffer: int | None = None,
        max_context_tokens: int | None = None,
    ) -> QueryResult:
        """RAG Q&A — retrieve context and synthesise an answer.

        Delegates to the functional ``ask()`` with pre-bound backends.
        Requires an LLM backend.

        Args:
            question: User question.
            collection: Collection to search.
            top_k: Number of context chunks.
            strategy: Retrieval strategy.
            system_prompt: Optional system prompt override.
            session_id: Session for conversational follow-ups.
            filters: Metadata filters.
            retrieval_config: Strategy-specific config.
            query_cache: Optional query cache.
            rerank: Cross-encoder reranking.
            rerank_model: Cross-encoder model name.
            collections: Cross-collection search targets.
            template_vars: Prompt template variables.
            rewrite_query: LLM-based query rewriting.
            rewrite_provider: Provider for query rewriting.
            context_buffer: Token reservation for prompt framing.
            max_context_tokens: Hard cap on context tokens.

        Returns:
            QueryResult with answer, sources, and diagnostics.

        Raises:
            ConfigurationError: If LLM is not configured.
        """
        return await ask(
            question,
            collection=collection,
            storage=self._storage,
            embedder=self._embedder,
            llm=self._require_llm("ask"),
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
            metadata_store=self._meta_store,
            graph_store=self._graph_store,
            context_buffer=context_buffer,
            max_context_tokens=max_context_tokens,
            tokenizer=self._tokenizer,
        )

    # -- indexing -------------------------------------------------------------

    async def index_codebase(
        self,
        path: str,
        *,
        collection: str,
        mode: str = "snapshot",
        force: bool = False,
        config: dict[str, Any] | None = None,
        progress_callback: Any | None = None,
        embedding_cache: Any | None = None,
        start_ref: str | None = None,
        end_ref: str | None = None,
        enable_blame: bool = False,
        metadata_db_path: str | None = None,
        enrichment_manager: Any | None = None,
        snapshot_reader: Callable[[Path], bytes | None] | None = None,
        snapshot_sink: Callable[[Sequence[ProcessedChunk]], Awaitable[None]] | None = None,
    ) -> IndexStats:
        """Index a codebase for semantic search.

        Delegates to the functional ``index_codebase()`` with pre-bound
        backends.

        When a ``meta_store`` is configured on the API instance, it is
        automatically passed as ``meta_store_v2`` so that chunk entities
        and ``CHUNK_INGESTED`` events are created during ingestion.

        If no explicit *enrichment_manager* is provided and a
        ``meta_store`` is available, a default manager with
        ``ParserEnricher`` and ``GitAnnotatorEnricher`` is created
        automatically (§72.2).

        Args:
            path: Directory to index.
            collection: Target collection.
            mode: Ingestion mode (snapshot, incremental, historical,
                historical_delta).
            force: Force re-index.
            config: Chunking/indexing config overrides.
            progress_callback: Progress callback ``(current, total)``.
            embedding_cache: Optional embedding cache.
            start_ref: Git start reference.
            end_ref: Git end reference.
            enable_blame: Collect git blame.
            metadata_db_path: Legacy metadata DB path.
            enrichment_manager: Optional pre-configured
                ``EnrichmentManager``.  When *None* and a meta_store
                is available, a default manager is created.
            snapshot_reader: Read policy for a working-tree text snapshot.
            snapshot_sink: Optional consumer of acknowledged snapshot batches.

        Returns:
            IndexStats with processing metrics.
        """
        # Auto-construct enrichment manager when meta_store is
        # available but no explicit manager was provided (§72.2).
        _enr_manager = enrichment_manager
        if _enr_manager is None and self._meta_store is not None:
            try:
                from .metastore.enrichment import create_default_enrichment_manager

                _enr_manager = create_default_enrichment_manager(self._meta_store)
            except Exception:
                logger.debug(
                    "Could not create default enrichment manager; "
                    "proceeding without inline enrichment",
                    exc_info=True,
                )

        return await index_codebase(
            path,
            collection=collection,
            storage=self._storage,
            embedder=self._embedder,
            mode=mode,
            force=force,
            config=config,
            progress_callback=progress_callback,
            llm=self._llm,
            embedding_cache=embedding_cache,
            start_ref=start_ref,
            end_ref=end_ref,
            enable_blame=enable_blame,
            metadata_db_path=metadata_db_path,
            meta_store_v2=self._meta_store,
            enrichment_manager=_enr_manager,
            snapshot_reader=snapshot_reader,
            snapshot_sink=snapshot_sink,
        )

    # -- memory (§157.1) -----------------------------------------------------

    async def memory_add(
        self,
        text: str,
        *,
        tier: str = "core",
        kind: str = "long_term",
        source: str = "human",
        tags: list[str] | None = None,
        session_id: str | None = None,
        importance: float | None = None,
        tenant: str | None = None,
        workspace: str | None = None,
    ) -> str:
        """Add a memory item.

        Creates a memory item with dual-plane persistence (MetaStore +
        VectorStore).  Deduplication is handled automatically via
        content hashing.

        Args:
            text: Memory content text.
            tier: Memory tier (working, core, episodic, semantic).
            kind: Memory kind (ephemeral, short_term, long_term).
            source: Source attribution (agent, human, system, import).
            tags: Optional tags for categorisation.
            session_id: Optional session to link the memory to.
            importance: Manual importance override (0.0–1.0).
            tenant: Tenant ID (default from config).
            workspace: Workspace ID (default from config).

        Returns:
            Entity ID of the created (or deduplicated) memory item.

        Raises:
            ConfigurationError: If MemoryService is not configured.
        """
        svc = self._require_memory_service("memory_add")

        from .memory.models import (
            MemoryItem,
            MemoryKind,
            MemorySource,
            MemoryTier,
        )

        item = MemoryItem(
            text=text,
            tier=MemoryTier(tier.lower()) if isinstance(tier, str) else tier,
            kind=MemoryKind(kind.lower()) if isinstance(kind, str) else kind,
            source=MemorySource(source.lower()) if isinstance(source, str) else source,
            tags=tags or [],
            session_id=session_id,
            importance=importance if importance is not None else 0.5,
            tenant_id=tenant or "default",
            workspace_id=workspace or "default",
        )
        result = await svc.add(item)
        return result.entity_id or ""

    async def memory_search(
        self,
        text: str,
        *,
        top_k: int = 10,
        kinds: list[str] | None = None,
        tiers: list[str] | None = None,
        tags: list[str] | None = None,
        min_importance: float | None = None,
    ) -> Any:
        """Search memories using semantic similarity or local word matches.

        Args:
            text: Search query text.
            top_k: Maximum results (maps to MemoryQuery.limit).
            kinds: Filter by memory kind(s) — e.g. ["long_term", "short_term"].
            tiers: Filter by memory tier(s) — e.g. ["core", "episodic"].
            tags: Filter by tags (any match).
            min_importance: Minimum importance threshold.

        Returns:
            MemorySearchResponse with scored results.

        Raises:
            ConfigurationError: If MemoryService is not configured.

        References:
            §157.2 — Memory API entry points.
            §80.2  — MemoryQuery model.
        """
        svc = self._require_memory_service("memory_search")

        from .memory.models import MemoryQuery

        query = MemoryQuery(
            text=text,
            limit=top_k,
            kinds=kinds,
            tiers=tiers,
            tags=tags,
            min_importance=min_importance,
        )
        return await svc.search(query)

    async def memory_get(self, entity_id: str) -> Any:
        """Retrieve a single memory item by entity ID.

        Args:
            entity_id: The memory entity's UUID.

        Returns:
            MemoryItem or None if not found.

        Raises:
            ConfigurationError: If MemoryService is not configured.
        """
        svc = self._require_memory_service("memory_get")
        return await svc.get(entity_id)

    async def memory_link(
        self,
        source_id: str,
        target_id: str,
        *,
        rel_type: str = "SUPPORTS",
        confidence: float = 1.0,
    ) -> str:
        """Create a typed edge between two memory items.

        Args:
            source_id: Source entity ID.
            target_id: Target entity ID.
            rel_type: Relationship type (SUPPORTS, CONTRADICTS,
                DERIVED_FROM, etc.).
            confidence: Edge confidence (0.0–1.0).

        Returns:
            Edge ID.

        Raises:
            ConfigurationError: If MemoryService is not configured.
        """
        svc = self._require_memory_service("memory_link")

        from .memory.models import MemoryLink

        link = MemoryLink(
            src_id=source_id,
            dst_id=target_id,
            rel_type=rel_type,
            confidence=confidence,
        )
        return await svc.link(link)

    async def memory_forget(
        self,
        entity_id: str,
        *,
        hard: bool = False,
    ) -> bool:
        """Forget (tombstone) a memory item.

        Args:
            entity_id: Entity ID to forget.
            hard: If True, also request vector deletion. MetaStore history is retained.

        Returns:
            True if the item was found and forgotten.

        Raises:
            ConfigurationError: If MemoryService is not configured.
        """
        svc = self._require_memory_service("memory_forget")
        return await svc.forget(entity_id, hard=hard)

    async def memory_forget_with_receipt(
        self, entity_id: str, *, tenant_id: str, workspace_id: str
    ) -> Any:
        """Revoke scoped recall and return per-store cleanup evidence."""
        svc = self._require_memory_service("memory_forget_with_receipt")
        return await svc.forget_with_receipt(entity_id, tenant_id=tenant_id, workspace_id=workspace_id)

    async def memory_consolidate(self) -> Any:
        """Run memory decay/consolidation sweep.

        Returns:
            ConsolidationResult with decay statistics.

        Raises:
            ConfigurationError: If MemoryService is not configured.
        """
        svc = self._require_memory_service("memory_consolidate")
        return await svc.consolidate()

    # -- metadata (§157.2) ----------------------------------------------------

    async def metadata_patch(
        self,
        patch: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> str:
        """Apply a metadata patch (entities, facts, edges).

        Args:
            patch: JSON patch dict per MetaStore schema.
            dry_run: Validate only, do not persist.

        Returns:
            Run ID for the patch operation.

        Raises:
            ConfigurationError: If MetaStore is not configured.
        """
        ms = self._require_meta_store("metadata_patch")
        return await ms.apply_patch(patch, dry_run=dry_run)

    async def metadata_facts(
        self,
        entity_id: str,
        *,
        namespace: str | None = None,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Get resolved facts for an entity.

        Args:
            entity_id: Entity UUID.
            namespace: Optional namespace filter.
            as_of: Optional temporal query point.

        Returns:
            List of resolved fact dicts.

        Raises:
            ConfigurationError: If MetaStore is not configured.
        """
        ms = self._require_meta_store("metadata_facts")
        kwargs: dict[str, Any] = {"entity_id": entity_id}
        if namespace is not None:
            kwargs["namespace"] = namespace
        if as_of is not None:
            kwargs["as_of"] = as_of
        return await ms.get_resolved_facts(**kwargs)

    async def metadata_traverse(
        self,
        entity_id: str,
        *,
        rel_types: list[str] | None = None,
        depth: int = 1,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Navigate edges from an entity.

        Args:
            entity_id: Starting entity UUID.
            rel_types: Filter by relationship types.
            depth: Traversal depth (max hops).
            limit: Maximum results.

        Returns:
            List of traversal result dicts.

        Raises:
            ConfigurationError: If MetaStore is not configured.
        """
        ms = self._require_meta_store("metadata_traverse")
        return await ms.traverse(
            entity_id,
            rel_types=rel_types,
            depth=depth,
            limit=limit,
        )

    async def metadata_search_entities(
        self,
        *,
        entity_type: str | None = None,
        text: str | None = None,
        keys: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Search entities by type, text, or natural keys.

        Args:
            entity_type: Filter by entity type.
            text: Text search against natural keys.
            keys: Exact natural key matches.
            limit: Maximum results.

        Returns:
            List of entity dicts.

        Raises:
            ConfigurationError: If MetaStore is not configured.
        """
        ms = self._require_meta_store("metadata_search_entities")
        return await ms.search_entities(
            entity_type=entity_type,
            text=text,
            keys=keys,
            limit=limit,
        )

    # -- graph (§157.3) -------------------------------------------------------

    async def graph_traverse(
        self,
        entity_id: str,
        *,
        depth: int = 1,
        rel_types: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Navigate graph edges from an entity.

        Gracefully degrades to empty list when no graph store is
        configured.

        Args:
            entity_id: Starting entity UUID.
            depth: Traversal depth.
            rel_types: Filter by relationship types.
            limit: Maximum results.

        Returns:
            List of traversal result dicts (empty if no graph store).
        """
        if self._graph_store is None:
            logger.debug(
                "graph_traverse called without graph_store; returning empty",
            )
            return []
        return await self._graph_store.traverse(
            entity_id,
            depth=depth,
            rel_types=rel_types,
            limit=limit,
        )

    # -- lifecycle ------------------------------------------------------------

    async def close(self) -> None:
        """Release all backend resources.

        Closes meta_store, graph_store, the memory service's owned
        MetaStore, and any connection pools.  Safe to call multiple
        times (idempotent).
        """
        if self._closed:
            return
        self._closed = True

        if self._meta_store is not None and hasattr(self._meta_store, "close"):
            try:
                await self._meta_store.close()
            except Exception:
                logger.warning("Error closing meta_store", exc_info=True)

        if self._graph_store is not None and hasattr(self._graph_store, "close"):
            try:
                await self._graph_store.close()
            except Exception:
                logger.warning("Error closing graph_store", exc_info=True)

        # The auto-built MemoryService (from_llmcore) owns its MetaStore;
        # without this the aiosqlite worker thread / asyncpg pool leaks
        # and can hang the interpreter at exit.  MemoryService.close()
        # is a no-op for injected (caller-owned) stores.
        if self._memory_service is not None and hasattr(self._memory_service, "close"):
            try:
                await self._memory_service.close()
            except Exception:
                logger.warning("Error closing memory_service", exc_info=True)

    async def health(self) -> dict[str, Any]:
        """Check health of all configured subsystems.

        Returns:
            Dict with keys: storage, embedder, llm, meta_store,
            graph_store, memory_service.  Each value is a health dict
            or None if the subsystem is not configured.
        """
        result: dict[str, Any] = {
            "storage": "configured",
            "embedder": "configured",
            "llm": "configured" if self._llm is not None else None,
            "tokenizer": "configured" if self._tokenizer is not None else None,
            "meta_store": None,
            "graph_store": None,
            "memory_service": None,
        }

        if self._meta_store is not None:
            try:
                if hasattr(self._meta_store, "health"):
                    result["meta_store"] = await self._meta_store.health()
                else:
                    result["meta_store"] = "configured"
            except Exception as exc:
                result["meta_store"] = {"status": "error", "detail": str(exc)}

        if self._graph_store is not None:
            result["graph_store"] = "configured"

        if self._memory_service is not None:
            try:
                if hasattr(self._memory_service, "health_check"):
                    result["memory_service"] = await self._memory_service.health_check()
                else:
                    result["memory_service"] = "configured"
            except Exception as exc:
                result["memory_service"] = {"status": "error", "detail": str(exc)}

        return result

    async def __aenter__(self) -> SemantiscanAPI:
        """Support ``async with SemantiscanAPI(...) as api:``."""
        return self

    async def __aexit__(self, *exc: Any) -> None:
        """Close on context manager exit."""
        await self.close()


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
    graph_store: Any | None = None,
    as_of: str | None = None,
    actor_id: str | None = None,
    workspace: str | None = None,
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
            graph_store=graph_store,
            as_of=as_of,
            actor_id=actor_id,
            workspace=workspace,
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
    graph_store: Any | None = None,
    as_of: str | None = None,
    actor_id: str | None = None,
    workspace: str | None = None,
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
            graph_store=graph_store,
            as_of=as_of,
            actor_id=actor_id,
            workspace=workspace,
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
