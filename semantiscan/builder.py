# semantiscan/builder.py
"""
Builder pattern for complex indexing operations (§47).

Provides a fluent interface for configuring and executing indexing
pipelines.  The builder accumulates settings via chained method
calls, then executes the full pipeline via :meth:`run`.

Usage:

    from semantiscan import IndexBuilder

    stats = await (
        IndexBuilder("/path/to/project")
        .collection("my-project")
        .languages(["python", "typescript"])
        .strategy("tree_sitter")
        .incremental(True)
        .git_aware(True)
        .contextual_enrichment(True)
        .batch_size(50)
        .on_progress(lambda current, total: logger.info("%d/%d", current, total))
        .build()
        .run()
    )

Design:
    - :class:`IndexBuilder` collects configuration via fluent setters.
    - :meth:`build` validates the configuration and returns a
      :class:`PreparedIndex` that is ready to execute.
    - :meth:`run` on :class:`PreparedIndex` delegates to :func:`api.index_codebase`.
    - All methods validate inputs eagerly (fail-fast).
    - The builder emits events via the event system (§48).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 47 (Builder Pattern)
    - SEMANTISCAN_SPECIFICATION.md Phase 7 (Advanced Features)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .events import EventType, emit
from .exceptions import ConfigurationError, SemantiscanError
from .models.collections import IndexStats
from .protocols import EmbedderProtocol, LLMProtocol, VectorStoreProtocol

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION CONTAINER
# =============================================================================


@dataclass
class IndexBuildConfig:
    """Validated configuration snapshot produced by :meth:`IndexBuilder.build`.

    This is an immutable record of all builder settings.  It is consumed
    by :class:`PreparedIndex` to execute the pipeline.

    Attributes:
        path: Filesystem path to index.
        collection_name: Target vector collection.
        language_filter: Optional list of languages to include.
        chunking_strategy: Chunking strategy name.
        is_incremental: Whether to perform incremental indexing.
        is_git_aware: Whether to use git-aware ingestion modes.
        use_contextual_enrichment: Whether to enable LLM enrichment.
        batch_size: Embedding batch size.
        force: Force re-indexing of unchanged files.
        git_mode: Git ingestion mode (snapshot, incremental, etc.)
        progress_callback: Optional ``(current, total) -> None`` callback.
        extra_config: Additional config dict passed to IndexManager.
        embedder: Optional pre-configured embedder.
        storage: Optional pre-configured storage.
        llm: Optional pre-configured LLM.
        embedding_cache: Optional embedding cache instance.
    """

    path: Path
    collection_name: str = ""
    language_filter: list[str] | None = None
    chunking_strategy: str = "tree_sitter"
    is_incremental: bool = False
    is_git_aware: bool = False
    use_contextual_enrichment: bool = False
    batch_size: int = 100
    force: bool = False
    git_mode: str = "snapshot"
    progress_callback: Callable[[int, int], None] | None = None
    extra_config: dict[str, Any] = field(default_factory=dict)
    embedder: EmbedderProtocol | None = None
    storage: VectorStoreProtocol | None = None
    llm: LLMProtocol | None = None
    embedding_cache: Any | None = None


# =============================================================================
# PREPARED INDEX (ready to execute)
# =============================================================================


class PreparedIndex:
    """A fully-configured indexing operation ready for execution.

    Created by :meth:`IndexBuilder.build`.  Call :meth:`run` to execute
    the indexing pipeline.

    This class is intentionally separate from the builder to enforce
    a clear *configure → validate → execute* lifecycle.
    """

    def __init__(self, config: IndexBuildConfig) -> None:
        self._config = config

    @property
    def config(self) -> IndexBuildConfig:
        """Access the validated build configuration."""
        return self._config

    async def run(self) -> IndexStats:
        """Execute the indexing pipeline.

        Delegates to :func:`semantiscan.api.index_codebase` with the
        accumulated builder settings.

        Returns:
            :class:`IndexStats` with processing metrics.

        Raises:
            ConfigurationError: If required backends (embedder, storage)
                are not provided.
            IndexingError: If the indexing pipeline fails.
        """
        from .api import index_codebase

        cfg = self._config

        if cfg.embedder is None:
            raise ConfigurationError(
                "IndexBuilder requires an embedder. "
                "Call .embedder(my_embedder) or provide one via "
                "create_adapters_from_llmcore().",
                code="BUILDER_MISSING_EMBEDDER",
            )

        if cfg.storage is None:
            raise ConfigurationError(
                "IndexBuilder requires a storage backend. "
                "Call .storage(my_store) or provide one via "
                "create_adapters_from_llmcore().",
                code="BUILDER_MISSING_STORAGE",
            )

        if not cfg.collection_name:
            raise ConfigurationError(
                "IndexBuilder requires a collection name. Call .collection('my-project').",
                code="BUILDER_MISSING_COLLECTION",
            )

        # Assemble the config dict
        index_config: dict[str, Any] = dict(cfg.extra_config)

        if cfg.language_filter:
            index_config["language_filter"] = cfg.language_filter
        if cfg.chunking_strategy:
            index_config["chunking_strategy"] = cfg.chunking_strategy
        if cfg.batch_size != 100:
            index_config["batch_size"] = cfg.batch_size

        mode = "incremental" if cfg.is_incremental else "snapshot"
        if cfg.is_git_aware:
            mode = cfg.git_mode

        emit(
            EventType.INDEX_STARTED,
            source="builder",
            data={
                "path": str(cfg.path),
                "collection": cfg.collection_name,
                "mode": mode,
                "strategy": cfg.chunking_strategy,
                "incremental": cfg.is_incremental,
            },
        )

        try:
            stats = await index_codebase(
                str(cfg.path),
                collection=cfg.collection_name,
                storage=cfg.storage,
                embedder=cfg.embedder,
                mode=mode,
                force=cfg.force,
                config=index_config,
                progress_callback=cfg.progress_callback,
                llm=cfg.llm if cfg.use_contextual_enrichment else None,
                embedding_cache=cfg.embedding_cache,
            )

            emit(
                EventType.INDEX_COMPLETED,
                source="builder",
                data={
                    "collection": cfg.collection_name,
                    "files_processed": stats.files_processed,
                    "chunks_created": stats.chunks_created,
                    "duration_seconds": stats.duration_seconds,
                },
                duration_ms=stats.duration_seconds * 1000,
            )

            return stats

        except SemantiscanError:
            raise
        except Exception as e:
            emit(
                EventType.INDEX_FAILED,
                source="builder",
                data={
                    "collection": cfg.collection_name,
                    "error": str(e),
                },
            )
            raise


# =============================================================================
# BUILDER (fluent API)
# =============================================================================


class IndexBuilder:
    """Fluent builder for configuring indexing operations.

    Example::

        stats = await (
            IndexBuilder("/path/to/project")
            .collection("my-project")
            .languages(["python", "typescript"])
            .strategy("tree_sitter")
            .incremental(True)
            .build()
            .run()
        )

    All setter methods return ``self`` to enable chaining.
    :meth:`build` validates the configuration and returns a
    :class:`PreparedIndex` ready for execution.
    """

    # Valid chunking strategies (from spec §11)
    _VALID_STRATEGIES = frozenset(
        {
            "tree_sitter",
            "antlr",
            "agnostic",
            "format",
            "text",
        }
    )

    # Valid git ingestion modes (from spec §16)
    _VALID_GIT_MODES = frozenset(
        {
            "snapshot",
            "incremental",
            "historical",
            "historical_delta",
        }
    )

    def __init__(self, path: str | Path) -> None:
        """Initialize the builder with a target path.

        Args:
            path: Filesystem path to the directory or file to index.

        Raises:
            ValueError: If *path* is empty.
        """
        if not path:
            raise ValueError("path must not be empty")
        self._path = Path(path)
        self._collection_name: str = ""
        self._language_filter: list[str] | None = None
        self._chunking_strategy: str = "tree_sitter"
        self._is_incremental: bool = False
        self._is_git_aware: bool = False
        self._use_contextual: bool = False
        self._batch_size: int = 100
        self._force: bool = False
        self._git_mode: str = "snapshot"
        self._progress_callback: Callable[[int, int], None] | None = None
        self._extra_config: dict[str, Any] = {}
        self._embedder: EmbedderProtocol | None = None
        self._storage: VectorStoreProtocol | None = None
        self._llm: LLMProtocol | None = None
        self._embedding_cache: Any | None = None

    # -- Fluent setters -------------------------------------------------------

    def collection(self, name: str) -> IndexBuilder:
        """Set the target collection name.

        Args:
            name: Non-empty collection name.

        Returns:
            ``self`` for chaining.
        """
        if not name or not name.strip():
            raise ValueError("collection name must not be empty")
        self._collection_name = name.strip()
        return self

    def languages(self, langs: list[str]) -> IndexBuilder:
        """Restrict indexing to specific programming languages.

        Args:
            langs: List of language identifiers (e.g., ``["python", "typescript"]``).

        Returns:
            ``self`` for chaining.
        """
        self._language_filter = list(langs)
        return self

    def strategy(self, name: str) -> IndexBuilder:
        """Set the chunking strategy.

        Args:
            name: One of ``"tree_sitter"``, ``"antlr"``, ``"agnostic"``,
                  ``"format"``, ``"text"``.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If *name* is not a valid strategy.
        """
        if name not in self._VALID_STRATEGIES:
            raise ValueError(
                f"Invalid chunking strategy '{name}'. "
                f"Valid strategies: {sorted(self._VALID_STRATEGIES)}"
            )
        self._chunking_strategy = name
        return self

    def incremental(self, flag: bool = True) -> IndexBuilder:
        """Enable or disable incremental indexing.

        When enabled, only files changed since the last indexing
        run are re-processed.

        Args:
            flag: ``True`` to enable, ``False`` to disable.

        Returns:
            ``self`` for chaining.
        """
        self._is_incremental = flag
        return self

    def git_aware(self, flag: bool = True) -> IndexBuilder:
        """Enable or disable git-aware ingestion.

        When enabled, the indexer uses git metadata (blame, commits)
        to enrich chunk metadata.

        Args:
            flag: ``True`` to enable, ``False`` to disable.

        Returns:
            ``self`` for chaining.
        """
        self._is_git_aware = flag
        return self

    def git_mode(self, mode: str) -> IndexBuilder:
        """Set the git ingestion mode.

        Implies :meth:`git_aware(True)`.

        Args:
            mode: One of ``"snapshot"``, ``"incremental"``,
                  ``"historical"``, ``"historical_delta"``.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If *mode* is not valid.
        """
        if mode not in self._VALID_GIT_MODES:
            raise ValueError(
                f"Invalid git mode '{mode}'. Valid modes: {sorted(self._VALID_GIT_MODES)}"
            )
        self._git_mode = mode
        self._is_git_aware = True
        return self

    def contextual_enrichment(self, flag: bool = True) -> IndexBuilder:
        """Enable or disable LLM-based contextual chunk enrichment.

        Requires an LLM backend to be configured.

        Args:
            flag: ``True`` to enable, ``False`` to disable.

        Returns:
            ``self`` for chaining.
        """
        self._use_contextual = flag
        return self

    def batch_size(self, size: int) -> IndexBuilder:
        """Set the embedding batch size.

        Args:
            size: Positive integer (number of chunks per batch).

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If *size* is not positive.
        """
        if size < 1:
            raise ValueError(f"batch_size must be positive, got {size}")
        self._batch_size = size
        return self

    def force(self, flag: bool = True) -> IndexBuilder:
        """Force re-indexing even for unchanged files.

        Args:
            flag: ``True`` to force, ``False`` for normal behavior.

        Returns:
            ``self`` for chaining.
        """
        self._force = flag
        return self

    def on_progress(self, callback: Callable[[int, int], None]) -> IndexBuilder:
        """Set a progress callback.

        Args:
            callback: ``(current, total) -> None`` called during indexing.

        Returns:
            ``self`` for chaining.
        """
        self._progress_callback = callback
        return self

    def config(self, extra: dict[str, Any]) -> IndexBuilder:
        """Merge additional config keys.

        Args:
            extra: Dict of additional IndexManager config values.

        Returns:
            ``self`` for chaining.
        """
        self._extra_config.update(extra)
        return self

    def set_embedder(self, embedder: EmbedderProtocol) -> IndexBuilder:
        """Set the embedding backend.

        Args:
            embedder: Any :class:`EmbedderProtocol` implementation.

        Returns:
            ``self`` for chaining.
        """
        self._embedder = embedder
        return self

    def set_storage(self, storage: VectorStoreProtocol) -> IndexBuilder:
        """Set the vector store backend.

        Args:
            storage: Any :class:`VectorStoreProtocol` implementation.

        Returns:
            ``self`` for chaining.
        """
        self._storage = storage
        return self

    def set_llm(self, llm: LLMProtocol) -> IndexBuilder:
        """Set the LLM backend (required for contextual enrichment).

        Args:
            llm: Any :class:`LLMProtocol` implementation.

        Returns:
            ``self`` for chaining.
        """
        self._llm = llm
        return self

    def set_embedding_cache(self, cache: Any) -> IndexBuilder:
        """Set an embedding cache instance.

        Args:
            cache: An :class:`~semantiscan.cache.EmbeddingCache` instance.

        Returns:
            ``self`` for chaining.
        """
        self._embedding_cache = cache
        return self

    # -- Build ----------------------------------------------------------------

    def build(self) -> PreparedIndex:
        """Validate configuration and produce a :class:`PreparedIndex`.

        Returns:
            A :class:`PreparedIndex` ready for :meth:`~PreparedIndex.run`.

        Raises:
            ConfigurationError: If the configuration is invalid (e.g.,
                contextual enrichment enabled without an LLM).
        """
        if self._use_contextual and self._llm is None:
            raise ConfigurationError(
                "Contextual enrichment requires an LLM. Call .set_llm(my_llm) before .build().",
                code="BUILDER_CONTEXTUAL_NO_LLM",
            )

        config = IndexBuildConfig(
            path=self._path,
            collection_name=self._collection_name,
            language_filter=self._language_filter,
            chunking_strategy=self._chunking_strategy,
            is_incremental=self._is_incremental,
            is_git_aware=self._is_git_aware,
            use_contextual_enrichment=self._use_contextual,
            batch_size=self._batch_size,
            force=self._force,
            git_mode=self._git_mode,
            progress_callback=self._progress_callback,
            extra_config=dict(self._extra_config),
            embedder=self._embedder,
            storage=self._storage,
            llm=self._llm,
            embedding_cache=self._embedding_cache,
        )

        return PreparedIndex(config)
