# semantiscan/pipelines/query.py
"""
Query Pipeline — backward-compatible shim over :mod:`semantiscan.api`.

.. deprecated:: 0.25.1
    ``QueryPipeline`` is deprecated.  Use :func:`semantiscan.api.ask` /
    :func:`semantiscan.api.retrieve` instead.  This module will be
    removed in **v1.0**.

This thin wrapper preserves the legacy ``QueryPipeline(config, llmcore)``
constructor so that existing callers (llmchat, e2e tests, notebooks)
continue to work unchanged while the canonical code path in ``api.py``
handles all retrieval, synthesis, and event emission.

Phase 2, Step 2.2: Integrated with llmcore for all LLM operations.
P0-1 consolidation (v0.27.0): Reduced from 916 LOC to ~120 LOC shim.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from typing import Any

from semantiscan.config_models import AppConfig
from semantiscan.models.queries import RetrievedChunk
from semantiscan.pipelines.query_formatting import (
    format_error_response,
    format_response_json,
    format_response_text,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config-driven adapter wrappers (fallback when create_adapters_from_llmcore
# fails, e.g. MockLLMCore without _embedding_manager in e2e tests)
# ---------------------------------------------------------------------------


class _ConfigEmbedder:
    """Wraps :class:`~semantiscan.core.embedding.manager.EmbeddingManager`
    to satisfy :class:`~semantiscan.protocols.EmbedderProtocol`."""

    def __init__(self, manager: Any) -> None:
        self._manager = manager
        self._dim: int | None = None

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        vecs = self._manager.get_embeddings(texts)
        if vecs and self._dim is None:
            self._dim = len(vecs[0])
        return vecs

    async def warm_up(self) -> None:
        warm_up = getattr(self._manager, "warm_up", None)
        if callable(warm_up):
            result = warm_up()
            if inspect.isawaitable(result):
                await result

    @property
    def dimension(self) -> int:
        if self._dim is not None:
            return self._dim
        # Probe with a tiny dummy to discover the dimension lazily.
        probe = self._manager.get_embedding("dimension probe")
        self._dim = len(probe)
        return self._dim


class _ChatOnlyLLM:
    """Wraps an object with an async ``chat()`` method to satisfy
    :class:`~semantiscan.protocols.LLMProtocol`."""

    def __init__(self, llmcore_instance: Any) -> None:
        self._llmcore = llmcore_instance

    async def chat(
        self,
        message: str,
        *,
        system: str | None = None,
        session_id: str | None = None,
        enable_rag: bool = False,
        save_session: bool = False,
        stream: bool = False,
        provider: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> str:
        return await self._llmcore.chat(
            message,
            system_message=system,
            session_id=session_id,
            enable_rag=False,
            save_session=save_session,
            stream=stream,
            **kwargs,
        )


def _build_adapters_from_config(config: AppConfig, llmcore_instance: Any) -> tuple[Any, Any, Any]:
    """Build protocol-typed adapters from *config* when the llmcore
    instance lacks full capabilities (e.g. no embedding manager).

    This mirrors the old ``QueryPipeline.__init__`` behaviour:
    embeddings and storage come from config, only chat uses llmcore.

    Returns:
        ``(embedder, storage, llm)`` tuple.
    """
    # --- Embedder from config ---
    from semantiscan.core.embedding.manager import EmbeddingManager

    emb_key = config.embeddings.default_model
    emb_cfg = config.embeddings.models.get(emb_key)
    if emb_cfg is None:
        raise ValueError(f"Default embedding model '{emb_key}' not defined in configuration.")
    embedder = _ConfigEmbedder(EmbeddingManager(emb_cfg))

    # --- Storage from config ---
    try:
        import chromadb

        from semantiscan.adapters._chromadb_store import ChromaDBVectorStore

        db_path = config.database.path
        if db_path and db_path != ":memory:":
            client = chromadb.PersistentClient(path=db_path)
        else:
            client = chromadb.Client()
        storage = ChromaDBVectorStore(client=client)
    except ImportError:
        from semantiscan.adapters.standalone import InMemoryVectorStore

        storage = InMemoryVectorStore()

    # --- LLM from llmcore.chat() ---
    llm: Any = None
    if hasattr(llmcore_instance, "chat"):
        llm = _ChatOnlyLLM(llmcore_instance)

    return embedder, storage, llm


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _result_to_chunk(result: Any) -> RetrievedChunk:
    """Convert a :class:`~semantiscan.models.queries.RetrievalResult` to
    the legacy :class:`~semantiscan.models.queries.RetrievedChunk`.

    This preserves backward compatibility for callers that depend on
    ``RetrievedChunk`` fields (``file_path``, ``start_line``, etc.).
    """
    meta = result.metadata if hasattr(result, "metadata") else {}
    # Guard against non-dict metadata (e.g. MagicMock in tests).
    if not isinstance(meta, dict):
        meta = {}
    citation = _citation_dict(result)
    return RetrievedChunk(
        content=result.content,
        file_path=str(
            getattr(result, "source_file", None)
            or meta.get("file_path", meta.get("source_file", "unknown"))
        ),
        start_line=_safe_int(
            getattr(result, "start_line", None),
            meta.get("start_line", meta.get("line_start", 0)),
        ),
        end_line=_safe_int(
            getattr(result, "end_line", None),
            meta.get("end_line", meta.get("line_end", 0)),
        ),
        score=result.score,
        chunk_type=meta.get("chunk_type"),
        language=meta.get("language"),
        repo_name=meta.get("repo_name"),
        commit_hash=meta.get("commit_hash"),
        citation=citation,
    )


def _citation_dict(result: Any) -> dict[str, Any] | None:
    """Return a JSON-safe citation dictionary from a canonical retrieval result."""
    citation = None
    to_citation = getattr(result, "to_citation", None)
    if callable(to_citation):
        citation = to_citation()
    if citation is None:
        citation = getattr(result, "citation", None)

    if citation is None:
        return None
    if isinstance(citation, dict):
        return dict(citation)

    to_dict = getattr(citation, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, dict):
            return data
    return None


def _safe_int(primary: Any, fallback: Any = 0) -> int:
    value = primary if primary not in (None, "") else fallback
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _sources_from_query_result(result: Any) -> list[dict[str, Any]]:
    """Convert ``QueryResult.sources`` to the dict format expected by
    :func:`~semantiscan.pipelines.query_formatting.format_response_text`.
    """
    sources: list[dict[str, Any]] = []
    if not result.sources:
        return sources
    for s in result.sources:
        sources.append(
            {
                "content": "",  # answer text lives in result.answer
                "score": s.get("score"),
                "metadata": {
                    "file_path": s.get("source_file", s.get("file_path", "unknown")),
                    "start_line": s.get("start_line", 0),
                    "end_line": s.get("end_line", 0),
                },
            }
        )
    return sources


# ---------------------------------------------------------------------------
# QueryPipeline (deprecated shim)
# ---------------------------------------------------------------------------


class QueryPipeline:
    """Orchestrates the RAG query workflow for code search and Q&A.

    .. deprecated:: 0.25.1
        Use :func:`semantiscan.api.ask` / :func:`semantiscan.api.retrieve`
        instead.  This class now delegates all logic to ``api.py``.

    Args:
        config: Configuration dictionary conforming to :class:`AppConfig`.
        llmcore_instance: An initialized LLMCore instance.
    """

    def __init__(self, config: dict[str, Any], llmcore_instance: Any) -> None:
        if llmcore_instance is None:
            raise TypeError("llmcore_instance cannot be None")

        warnings.warn(
            "QueryPipeline is deprecated and will be removed in v1.0.0. "
            "Use semantiscan.api.ask() or semantiscan.api.retrieve() instead. "
            "See https://github.com/your-org/semantiscan/blob/main/docs/migration.md",
            DeprecationWarning,
            stacklevel=2,
        )

        # Parse and validate configuration
        self.config = AppConfig.model_validate(config)

        # Build protocol-typed adapters from the llmcore instance.
        # These are passed directly into api.retrieve() / api.ask().
        try:
            from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore

            adapters = create_adapters_from_llmcore(llmcore_instance)
            self._embedder = adapters["embedder"]
            self._storage = adapters["storage"]
            self._llm = adapters["llm"]
        except Exception as exc:
            # Fallback: build adapters from config.  This covers:
            #   - MockLLMCore without _embedding_manager (e2e tests)
            #   - Missing llmcore package (ImportError)
            #   - Partial llmcore init (ValueError)
            # Mirrors the old QueryPipeline behaviour where embeddings
            # and storage came from config and only chat() used llmcore.
            logger.info(
                "create_adapters_from_llmcore failed (%s: %s); building adapters from config.",
                type(exc).__name__,
                exc,
            )
            self._embedder, self._storage, self._llm = _build_adapters_from_config(
                self.config, llmcore_instance
            )

        self._collection: str = self.config.database.collection_name
        self.llmcore_instance = llmcore_instance  # kept for backward compat

        logger.info(
            "QueryPipeline initialized (shim). collection=%s strategy=%s",
            self._collection,
            self.config.retrieval.strategy,
        )

    # -----------------------------------------------------------------
    # retrieve() — pure vector retrieval (no LLM synthesis)
    # -----------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        where_filter: dict[str, Any] | None = None,
        enable_query_rewriting: bool | None = None,
        strategy: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for a query.

        Delegates to :func:`semantiscan.api.retrieve_sync` and converts
        the :class:`~semantiscan.models.queries.RetrievalBatch` result
        into the legacy ``list[RetrievedChunk]`` return type.

        Args:
            query: The search query string.
            top_k: Number of chunks (overrides config).
            where_filter: Optional metadata filters.
            enable_query_rewriting: Whether to rewrite the query via LLM.
            strategy: Retrieval strategy override.

        Returns:
            List of :class:`RetrievedChunk` objects.
        """
        from semantiscan.api import retrieve_sync

        effective_top_k = top_k if top_k is not None else self.config.retrieval.top_k
        effective_strategy = strategy if strategy is not None else self.config.retrieval.strategy
        effective_rewrite = (
            enable_query_rewriting
            if enable_query_rewriting is not None
            else (self.config.llm and self.config.llm.enable_query_rewriting)
        )

        # Optional query rewriting (legacy behavior)
        search_query = query
        if effective_rewrite and self._llm is not None:
            try:
                import asyncio

                from semantiscan.api import _rewrite_query

                search_query = asyncio.run(_rewrite_query(query, llm=self._llm))
            except Exception as exc:
                logger.warning("Query rewriting failed: %s. Using original.", exc)

        try:
            batch = retrieve_sync(
                search_query,
                collection=self._collection,
                storage=self._storage,
                embedder=self._embedder,
                top_k=effective_top_k,
                strategy=effective_strategy,
                filters=where_filter,
                llm=self._llm,
                rerank=self.config.retrieval.rerank,
                rerank_model=self.config.retrieval.rerank_model,
            )
            return [_result_to_chunk(r) for r in batch.results]
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc, exc_info=True)
            return []

    # -----------------------------------------------------------------
    # run() — full RAG pipeline (retrieve + LLM synthesis + format)
    # -----------------------------------------------------------------

    def run(
        self,
        query: str,
        top_k: int | None = None,
        output_format: str = "text",
        where_filter: dict[str, Any] | None = None,
        prompt_template_values: dict[str, Any] | None = None,
    ) -> str | None:
        """Execute the full RAG pipeline.

        Delegates to :func:`semantiscan.api.ask_sync` and formats the
        result using the legacy formatting helpers.

        Args:
            query: The user query.
            top_k: Number of chunks to retrieve (overrides config).
            output_format: ``"text"`` or ``"json"``.
            where_filter: Optional metadata filters.
            prompt_template_values: Optional template variable dict.

        Returns:
            Formatted response string, or *None* on critical failure.
        """
        from semantiscan.api import ask_sync

        if self._llm is None:
            return format_error_response(
                error_message="LLM not available. Cannot generate answer.",
                format=output_format,
                query_original=query,
            )

        # Map prompt_template_values to api.ask()'s template_vars
        template_vars: dict[str, str] | None = None
        if prompt_template_values:
            template_vars = {k: str(v) for k, v in prompt_template_values.items()}

        rewrite = bool(self.config.llm and self.config.llm.enable_query_rewriting)
        effective_top_k = top_k if top_k is not None else self.config.retrieval.top_k

        try:
            result = ask_sync(
                query,
                collection=self._collection,
                storage=self._storage,
                embedder=self._embedder,
                llm=self._llm,
                top_k=effective_top_k,
                strategy=self.config.retrieval.strategy,
                filters=where_filter,
                rerank=self.config.retrieval.rerank,
                rerank_model=self.config.retrieval.rerank_model,
                template_vars=template_vars,
                rewrite_query=rewrite,
            )
        except Exception as exc:
            logger.error("RAG pipeline failed: %s", exc, exc_info=True)
            return format_error_response(
                error_message=f"Pipeline error: {exc}",
                format=output_format,
                query_original=query,
            )

        # Format using legacy formatting helpers
        sources = _sources_from_query_result(result)

        if output_format == "json":
            return format_response_json(
                answer=result.answer,
                query_original=query,
                query_rewritten=None,  # api.ask handles rewriting internally
                sources=sources,
            )
        else:
            return format_response_text(
                answer=result.answer,
                query_original=query,
                query_rewritten=None,
                sources=sources,
                show_sources=True,
            )


# ============================================================================
# Module-level helper (backward compatibility)
# ============================================================================


def chunks_to_context_string(chunks: list[RetrievedChunk], include_sources: bool = True) -> str:
    """Convert a list of :class:`RetrievedChunk` to a formatted context string.

    Convenience function for llmchat integration.

    Args:
        chunks: List of retrieved chunks.
        include_sources: Whether to include source file information.

    Returns:
        Formatted context string suitable for LLM prompts.

    Example::

        chunks = pipeline.retrieve("authentication")
        context = chunks_to_context_string(chunks)
        answer = await llmcore.chat(
            message=f"Context:\\n{context}\\n\\nQuestion: {query}",
            enable_rag=False
        )
    """
    if not chunks:
        return "[No relevant context found]"

    return "\n\n".join(
        chunk.to_context_string(include_source_info=include_sources) for chunk in chunks
    )
