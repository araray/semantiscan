# semantiscan/indexing/manager.py
"""
Index manager: orchestrates the ingestion pipeline.

Pipeline: discover files → incremental check → chunk → batch embed → store.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 15 (Indexing & Incremental Updates)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from ..chunking import ChunkerProtocol, detect_language, get_chunker
from ..metastore.pid import pid_generator
from ..models.chunks import ChunkMetadata, ProcessedChunk
from ..models.collections import IndexStats
from ..protocols import EmbedderProtocol, VectorStoreProtocol

logger = logging.getLogger(__name__)


async def _settle_snapshot_write(write: Awaitable[None]) -> None:
    """Keep an admitted store mutation alive until its adapter has returned."""
    pending = asyncio.ensure_future(write)
    try:
        await asyncio.shield(pending)
    except asyncio.CancelledError:
        drained = asyncio.gather(pending, return_exceptions=True)
        while not drained.done():
            try:
                await asyncio.shield(drained)
            except asyncio.CancelledError:
                continue
        raise


# ======================================================================
# Token budget helpers
# ======================================================================


def _estimate_tokens(text: str) -> int:
    """Count tokens using LLMCore's shared primitive."""
    from llmcore.tokens import count_tokens

    return count_tokens(text)


def _get_embedding_max_tokens(config: dict[str, Any]) -> int:
    """Get the embedding model's ``max_request_tokens`` from config.

    Lookup order:
        1. config["embeddings"]["models"][<default_model>]["max_request_tokens"]
        2. Fallback: 8000 (safe default for most embedding models)

    The value returned is the *token* limit for a single embedding request.
    Files whose estimated token count fits within this limit can be embedded
    whole — no chunking needed.
    """
    emb_cfg = config.get("embeddings", {})
    default_model_key = emb_cfg.get("default_model", "")
    models = emb_cfg.get("models", {})
    model_cfg = models.get(default_model_key, {})

    # Support both dict and Pydantic model access
    if isinstance(model_cfg, dict):
        return model_cfg.get("max_request_tokens", 8000)
    return getattr(model_cfg, "max_request_tokens", 8000)


def _resolve_file_strategy(
    extension: str,
    config: dict[str, Any],
) -> str | None:
    """Resolve the configured chunking strategy for a file extension.

    Returns the strategy name if the user has explicitly configured a
    strategy for this extension, or ``None`` if no explicit config exists
    (meaning the file should be embedded whole when under the token limit).

    Lookup order:
        1. Exact match in ``config["chunking"]["strategies"]`` (either
           new-style rich objects with ``extensions`` lists, or simple
           ``{ext: method}`` dicts).
        2. ``None`` — no explicit config → whole-file preferred.
    """
    strategies = config.get("chunking", {}).get("strategies", {})

    for _name, strategy_cfg in strategies.items():
        # Rich strategy object (ANTLR, format, agnostic with extensions list)
        if hasattr(strategy_cfg, "extensions"):
            if extension in strategy_cfg.extensions:
                return _classify_strategy_obj(strategy_cfg)
        elif isinstance(strategy_cfg, dict) and "extensions" in strategy_cfg:
            if extension in strategy_cfg["extensions"]:
                return _classify_strategy_dict(strategy_cfg)

    return None


def _classify_strategy_obj(cfg: Any) -> str:
    """Classify a Pydantic strategy config into a get_chunker() strategy name."""
    if getattr(cfg, "grammar", "") and getattr(cfg, "entry_points", []):
        return "tree_sitter"
    if getattr(cfg, "parser", ""):
        return "text"  # format parsers not yet wired to get_chunker; use text
    method = getattr(cfg, "method", "")
    if method == "RecursiveSplitter":
        return "text"
    if method == "LineSplitter":
        return "text"
    return "text"


def _classify_strategy_dict(cfg: dict) -> str:
    """Classify a dict strategy config into a get_chunker() strategy name."""
    if cfg.get("grammar") and cfg.get("entry_points"):
        return "tree_sitter"
    if cfg.get("parser"):
        return "text"
    method = cfg.get("method", "")
    if method == "RecursiveSplitter":
        return "text"
    if method == "LineSplitter":
        return "text"
    return "text"


class IndexManager:
    """Orchestrates the full ingestion pipeline.

    Args:
        embedder: Embedding generator.
        storage: Vector store backend.
        collection: Target collection name.
        config: Optional config dict (chunking strategy, batch size, etc.).
        enrichment_manager: Optional ``EnrichmentManager`` for inline
            enrichment after ``CHUNK_INGESTED`` events (§72.2).

    Example::

        manager = IndexManager(embedder, storage, "my-project")
        stats = await manager.index(Path("./src"))
    """

    def __init__(
        self,
        embedder: EmbedderProtocol,
        storage: VectorStoreProtocol,
        collection: str,
        config: dict[str, Any] | None = None,
        llm: Any | None = None,
        embedding_cache: Any | None = None,
        git_mode: str | None = None,
        start_ref: str | None = None,
        end_ref: str | None = None,
        enable_blame: bool = False,
        metadata_store: Any | None = None,
        enable_commit_llm_analysis: bool = False,
        commit_llm_provider: str | None = None,
        commit_llm_model: str | None = None,
        prompt_manager: Any | None = None,
        meta_store_v2: Any | None = None,
        enrichment_manager: Any | None = None,
    ) -> None:
        self.embedder = embedder
        self.storage = storage
        self.collection = collection
        self.config = config or {}
        self.llm = llm
        self.embedding_cache = embedding_cache
        # Git ingestion parameters (Phase 1)
        self.git_mode = git_mode
        self.start_ref = start_ref
        self.end_ref = end_ref
        self.enable_blame = enable_blame
        # Phase 2: Optional metadata persistence (MetadataStoreClient)
        self.metadata_store = metadata_store
        # Phase 3: LLM commit analysis (commentator)
        self.enable_commit_llm_analysis = enable_commit_llm_analysis
        self.commit_llm_provider = commit_llm_provider
        self.commit_llm_model = commit_llm_model
        self.prompt_manager = prompt_manager
        # Phase 7B: MetaStore v2 knowledge graph (§54–65)
        self.meta_store_v2 = meta_store_v2
        # Phase 12: Enrichment framework integration (§72.2)
        self.enrichment_manager = enrichment_manager
        # In-memory content-hash state for incremental indexing
        self._state: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def index(
        self,
        path: Path,
        *,
        incremental: bool = True,
        force: bool = False,
        exclude_patterns: list[str] | None = None,
        languages: list[str] | None = None,
        batch_size: int = 100,
        chunker: ChunkerProtocol | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        snapshot_reader: Callable[[Path], bytes | None] | None = None,
        snapshot_sink: Callable[[Sequence[ProcessedChunk]], Awaitable[None]] | None = None,
    ) -> IndexStats:
        """Run the full indexing pipeline.

        Args:
            path: Root directory to index.
            incremental: Skip unchanged files (based on content hash).
            force: Re-index everything (overrides *incremental*).
            exclude_patterns: Additional exclusion patterns.
            languages: Limit to these languages (e.g. ``["python", "typescript"]``).
            batch_size: Batch size for embedding requests.
            chunker: Optional pre-configured chunker.  If *None*, one is
                created from config.
            progress_callback: ``callback(current, total)`` for progress updates.
            snapshot_reader: Optional caller-owned read policy for a full text
                snapshot. Returning None skips the file. Source revisions hash
                the exact bytes returned by this reader.
            snapshot_sink: Consumer of acknowledged vector batches. A write
                failure stops the snapshot and appears in its receipt.

        Returns:
            ``IndexStats`` with processing metrics.
        """
        start_time = time.monotonic()
        mode_label = (
            self.git_mode if self.git_mode else ("incremental" if incremental else "snapshot")
        )
        stats = IndexStats(collection=self.collection, mode=mode_label)
        if snapshot_sink is not None and snapshot_reader is None:
            raise ValueError("snapshot_sink requires snapshot_reader")
        if snapshot_reader is not None and (self.git_mode is not None or (incremental and not force)):
            raise ValueError("snapshot_reader requires a full working-tree snapshot")

        # ---- Git-aware dispatch (Phase 1) ----
        # When git_mode is set, delegate to _index_via_git() which uses
        # GitIngestor for file discovery + git metadata propagation.
        if self.git_mode is not None:
            try:
                return await self._index_via_git(
                    path,
                    stats=stats,
                    start_time=start_time,
                    batch_size=batch_size,
                    progress_callback=progress_callback,
                    chunker=chunker,
                )
            except Exception as e:
                logger.error("Git ingestion failed, returning partial stats: %s", e)
                stats.errors.append(f"Git ingestion failed: {e}")
                stats.duration_seconds = time.monotonic() - start_time
                return stats

        if force:
            incremental = False

        path = Path(path).resolve()
        if not path.is_dir():
            logger.error("Index path is not a directory: %s", path)
            stats.errors.append(f"Not a directory: {path}")
            return stats

        # Ensure collection exists
        try:
            creation = self.storage.create_collection(self.collection)
            if snapshot_reader is None:
                await creation
            else:
                await _settle_snapshot_write(creation)
        except Exception as e:
            logger.debug("Collection creation (idempotent): %s", e)

        # 1. Discover files
        files = self._discover_files(path, exclude_patterns, languages)
        stats.files_found = len(files)

        # 2. Filter to changed files (incremental)
        if incremental:
            files = self._filter_changed(files, path)
        stats.files_to_process = len(files)

        if not files:
            logger.info("No files to process (all up to date)")
            stats.duration_seconds = time.monotonic() - start_time
            return stats

        # 3. Compute embedding token budget
        #    Files smaller than this are embedded whole — no chunking.
        embedding_max_tokens = _get_embedding_max_tokens(self.config)
        logger.debug("Embedding token budget: %d tokens", embedding_max_tokens)

        # Chunking parameters from config (fixes F3: read chunk_size not max_chunk_size)
        chunk_cfg = self.config.get("chunking", {})
        cfg_chunk_size = chunk_cfg.get("chunk_size", chunk_cfg.get("max_chunk_size", 1500))
        cfg_min_chunk_size = chunk_cfg.get("min_chunk_size", 50)
        cfg_overlap = chunk_cfg.get("chunk_overlap", 50)

        # §13: hierarchical_enabled overrides strategy to "hierarchical"
        force_hierarchical = chunk_cfg.get("hierarchical_enabled", False)

        # 4. Process each file: whole-file-first, chunking only when needed
        all_chunks: list[ProcessedChunk] = []
        rich_doc_results: list[Any] = []  # Phase 4: rich document results
        pending_hashes: dict[str, str] = {}
        for i, file_path in enumerate(files):
            try:
                # --- Phase 4: Rich document dispatch ---
                # If the file has a rich document extension (.pdf, .epub,
                # .html, .htm, .djvu), delegate to RichDocumentIngestor
                # instead of the code-oriented chunking pipeline.
                from ..ingestion.identify import is_rich_document as _is_rich_doc

                if snapshot_reader is not None:
                    if _is_rich_doc(file_path):
                        stats.files_skipped += 1
                        continue
                    data = snapshot_reader(file_path)
                    if data is None:
                        stats.files_skipped += 1
                        continue
                    content = (
                        data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
                    )
                    source_revision = "sha256:" + hashlib.sha256(data).hexdigest()
                elif _is_rich_doc(file_path):
                    try:
                        rich_chunks = await self._process_rich_document(
                            file_path, path,
                        )
                        all_chunks.extend(rich_chunks)
                        stats.files_processed += 1
                        if progress_callback:
                            progress_callback(i + 1, len(files))
                        continue
                    except Exception as rich_err:
                        logger.warning(
                            "Rich document processing failed for %s, "
                            "falling through to text pipeline: %s",
                            file_path,
                            rich_err,
                        )
                        # Fall through to standard text pipeline as fallback

                if snapshot_reader is None:
                    content = file_path.read_text(encoding="utf-8", errors="replace")
                language = detect_language(file_path) or "text"
                relative_path = str(file_path.relative_to(path))
                ext = file_path.suffix.lower()
                first_chunk = len(all_chunks)

                # Skip empty / tiny files (fixes F9)
                if not content or not content.strip():
                    logger.debug("Skipping empty file: %s", relative_path)
                    stats.files_processed += 1
                    continue

                estimated_tokens = _estimate_tokens(content)

                # --- Decision: chunk or embed whole? ---
                #
                # P1: If a chunker was explicitly provided → always use it
                # P2: If file has an explicit per-format strategy in config → always chunk
                # P3: If file fits within embedding model context → embed whole
                # P4: Otherwise → chunk with best available strategy
                #
                file_strategy = None if chunker else _resolve_file_strategy(ext, self.config)
                must_chunk = (
                    chunker is not None
                    or file_strategy is not None
                    or estimated_tokens > embedding_max_tokens
                )

                if not must_chunk:
                    # --- Whole-file embedding (no chunking) ---
                    chunk_id = f"{relative_path}:whole"
                    end_line = content.count("\n") + 1
                    if snapshot_reader is not None and content.endswith("\n"):
                        end_line -= 1
                    metadata = ChunkMetadata(
                        file_path=relative_path,
                        language=language,
                        chunk_index=0,
                        total_chunks=1,
                        chunk_type="whole_file",
                        start_line=1,
                        end_line=end_line,
                    )
                    whole_chunk = ProcessedChunk(id=chunk_id, content=content, metadata=metadata)
                    all_chunks.append(whole_chunk)
                    logger.debug(
                        "Whole-file embed: %s (%d tokens ≤ %d limit)",
                        relative_path,
                        estimated_tokens,
                        embedding_max_tokens,
                    )
                else:
                    # --- Must chunk: resolve strategy per-file ---
                    if chunker is not None:
                        # Caller provided a chunker — honour it
                        file_chunker = chunker
                    else:
                        strategy = self._resolve_chunker_strategy(
                            ext, language, file_strategy, force_hierarchical
                        )
                        file_chunker = get_chunker(
                            strategy=strategy,
                            chunk_size=cfg_chunk_size,
                            min_chunk_size=cfg_min_chunk_size,
                            overlap=cfg_overlap,
                        )

                    chunks = file_chunker.chunk(content, language, relative_path)
                    all_chunks.extend(chunks)
                    logger.debug(
                        "Chunked: %s → %d chunks (strategy=%s, %d tokens > %d limit)",
                        relative_path,
                        len(chunks),
                        getattr(file_chunker, "__class__", type(file_chunker)).__name__,
                        estimated_tokens,
                        embedding_max_tokens,
                    )

                if snapshot_reader is not None:
                    for chunk in all_chunks[first_chunk:]:
                        chunk.metadata.source_revision = source_revision
                stats.files_processed += 1

                # Update content hash state
                content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
                pending_hashes[relative_path] = content_hash

            except Exception as e:
                logger.error("Failed to process %s: %s", file_path, e)
                stats.errors.append(str(e))

            if progress_callback:
                progress_callback(i + 1, len(files))

        stats.chunks_created = len(all_chunks)

        # 4a. Hierarchical context injection (§13)
        hier_cfg = self.config.get("chunking", {})
        hier_enabled = hier_cfg.get("hierarchical_enabled", False)
        include_parent = hier_cfg.get("include_parent_context", True)
        hier_max_depth = hier_cfg.get("hierarchical_max_depth", 3)

        if hier_enabled and include_parent and all_chunks:
            all_chunks = self._inject_hierarchical_context(all_chunks, max_depth=hier_max_depth)

        # 4b. Contextual enrichment (Phase 4, §14)
        contextual_cfg = self.config.get("chunking", {})
        contextual_enabled = contextual_cfg.get("contextual_enabled", False)
        contextual_batch_size = contextual_cfg.get("contextual_batch_size", 5)

        if contextual_enabled and self.llm is not None and all_chunks:
            try:
                from ..chunking.contextual import enrich_chunks_with_context

                # Group chunks by file for document-level context
                file_chunks: dict[str, list[ProcessedChunk]] = {}
                for c in all_chunks:
                    src = c.metadata.file_path or ""
                    file_chunks.setdefault(src, []).append(c)

                enriched_all: list[ProcessedChunk] = []
                for src_file, chunks_in_file in file_chunks.items():
                    doc_text = "\n\n".join(c.content for c in chunks_in_file)
                    enriched = await enrich_chunks_with_context(
                        chunks_in_file,
                        doc_text,
                        self.llm,
                        batch_size=contextual_batch_size,
                    )
                    enriched_all.extend(enriched)
                all_chunks = enriched_all
                logger.info("Contextual enrichment applied to %d chunks", len(all_chunks))
            except Exception as e:
                logger.warning("Contextual enrichment failed, using original chunks: %s", e)

        # 5. Batch embed and store
        if all_chunks:
            stored = await self._batch_embed_and_store(
                all_chunks, batch_size, stats, drain_writes=snapshot_reader is not None,
                snapshot_sink=snapshot_sink,
            )
            await self._register_chunks_in_metastore(stored)
            # Phase 2: Persist metadata to external store
            self._persist_chunk_metadata(stored)

        if stats.errors:
            # A failed batch can include some chunks of a previously indexed file.
            for relative_path in pending_hashes:
                self._state.pop(relative_path, None)
        else:
            self._state.update(pending_hashes)
        stats.duration_seconds = time.monotonic() - start_time
        logger.info(
            "Indexed %d files, %d chunks in %.1fs",
            stats.files_processed,
            stats.chunks_created,
            stats.duration_seconds,
        )
        return stats

    # ------------------------------------------------------------------
    # Git-aware ingestion path (Phase 1)
    # ------------------------------------------------------------------

    async def _index_via_git(
        self,
        path: Path,
        *,
        stats: IndexStats,
        start_time: float,
        batch_size: int = 100,
        progress_callback: Callable[[int, int], None] | None = None,
        chunker: ChunkerProtocol | None = None,
    ) -> IndexStats:
        """Ingest files using GitIngestor for git-aware discovery + metadata.

        This path replaces ``_discover_files()`` with ``GitIngestor.ingest()``,
        propagating ``GitContext`` into each chunk's metadata.

        Args:
            path: Root directory (must be a git repository).
            stats: Pre-initialized IndexStats to populate.
            start_time: ``time.monotonic()`` at pipeline start.
            batch_size: Batch size for embed+store.
            progress_callback: Optional ``callback(current, total)``.
            chunker: Optional pre-configured chunker.

        Returns:
            Populated IndexStats.
        """
        from ..core.git.ingestor import GitIngestor
        from ..core.git.modes import IngestionMode

        path = Path(path).resolve()

        # Map string mode to IngestionMode enum
        mode_map = {
            "snapshot": IngestionMode.SNAPSHOT,
            "incremental": IngestionMode.INCREMENTAL,
            "historical": IngestionMode.HISTORICAL,
            "historical_delta": IngestionMode.HISTORICAL_DELTA,
        }
        ingestion_mode = mode_map.get(self.git_mode, IngestionMode.SNAPSHOT)

        # Read git config from config dict
        git_cfg = self.config.get("ingestion", {})
        if isinstance(git_cfg, dict):
            git_subcfg = git_cfg.get("git", {})
        else:
            git_subcfg = getattr(git_cfg, "git", {})

        # Wire IP-AUDIT-0002: enable_commit_analysis gates commit metadata
        # persistence in the metadata store.  enable_commit_llm_analysis
        # implies enable_commit_analysis.
        enable_commit_tracking = bool(
            (
                git_subcfg.get("enable_commit_analysis", False)
                if isinstance(git_subcfg, dict)
                else getattr(git_subcfg, "enable_commit_analysis", False)
            )
            or self.enable_commit_llm_analysis
        )

        # State dir for incremental mode
        state_dir = None
        inc_cfg = git_cfg.get("incremental", {}) if isinstance(git_cfg, dict) else {}
        if isinstance(inc_cfg, dict):
            state_dir = inc_cfg.get("state_dir")

        # Exclude patterns
        disc_cfg = self.config.get("discovery", {})
        exclude_patterns = (
            disc_cfg.get("exclude_patterns", []) if isinstance(disc_cfg, dict) else []
        )

        # Create GitIngestor
        ingestor = GitIngestor(
            repo_path=path,
            mode=ingestion_mode,
            start_ref=self.start_ref,
            end_ref=self.end_ref,
            enable_blame=self.enable_blame,
            exclude_patterns=exclude_patterns or None,
            state_dir=state_dir,
            collection_name=self.collection,
        )

        repo_name = ingestor.get_repo_name()
        branch = ingestor.get_current_branch()

        # Ensure collection exists
        try:
            await self.storage.create_collection(self.collection)
        except Exception as e:
            logger.debug("Collection creation (idempotent): %s", e)

        # Chunking config
        embedding_max_tokens = _get_embedding_max_tokens(self.config)
        chunk_cfg = self.config.get("chunking", {})
        cfg_chunk_size = chunk_cfg.get("chunk_size", chunk_cfg.get("max_chunk_size", 1500))
        cfg_min_chunk_size = chunk_cfg.get("min_chunk_size", 50)
        cfg_overlap = chunk_cfg.get("chunk_overlap", 50)
        force_hierarchical = chunk_cfg.get("hierarchical_enabled", False)

        all_chunks: list[ProcessedChunk] = []
        files_processed = 0
        # Phase 3: Track unique commits for LLM analysis
        seen_commits: dict[str, Any] = {}  # short_sha → GitContext
        commit_files: dict[str, list[str]] = {}  # short_sha → [file_paths]

        async for file_info in ingestor.ingest():
            stats.files_found += 1

            # Skip deleted files — they signal removal, not indexing
            if file_info.is_deleted:
                logger.debug("Skipping deleted file: %s", file_info.relative_path)
                stats.files_skipped += 1
                continue

            # Read content: prefer pre-loaded content, fall back to disk
            content = file_info.content
            if content is None:
                try:
                    content = Path(file_info.path).read_text(encoding="utf-8", errors="replace")
                except Exception as e:
                    logger.warning("Cannot read %s: %s", file_info.path, e)
                    stats.errors.append(f"Cannot read {file_info.relative_path}: {e}")
                    continue

            if not content or not content.strip():
                logger.debug("Skipping empty file: %s", file_info.relative_path)
                stats.files_skipped += 1
                continue

            relative_path = file_info.relative_path
            language = detect_language(relative_path) or "text"
            ext = Path(relative_path).suffix.lower()
            estimated_tokens = _estimate_tokens(content)

            # Same whole-file-first / chunk decision as standard path
            file_strategy = None if chunker else _resolve_file_strategy(ext, self.config)
            must_chunk = (
                chunker is not None
                or file_strategy is not None
                or estimated_tokens > embedding_max_tokens
            )

            if not must_chunk:
                chunk_id = f"{relative_path}:whole"
                metadata = ChunkMetadata(
                    file_path=relative_path,
                    language=language,
                    chunk_index=0,
                    total_chunks=1,
                    chunk_type="whole_file",
                    start_line=1,
                    end_line=content.count("\n") + 1,
                )
                # Propagate git context
                if file_info.git_context:
                    metadata.apply_git_context(file_info.git_context)
                elif repo_name or branch:
                    metadata.git_repo_name = repo_name
                    metadata.git_branch = branch

                all_chunks.append(ProcessedChunk(id=chunk_id, content=content, metadata=metadata))
            else:
                if chunker is not None:
                    file_chunker = chunker
                else:
                    strategy = self._resolve_chunker_strategy(
                        ext, language, file_strategy, force_hierarchical
                    )
                    file_chunker = get_chunker(
                        strategy=strategy,
                        chunk_size=cfg_chunk_size,
                        min_chunk_size=cfg_min_chunk_size,
                        overlap=cfg_overlap,
                    )

                chunks = file_chunker.chunk(content, language, relative_path)
                # Propagate git context to every chunk from this file
                for c in chunks:
                    if file_info.git_context:
                        c.metadata.apply_git_context(file_info.git_context)
                    elif repo_name or branch:
                        c.metadata.git_repo_name = repo_name
                        c.metadata.git_branch = branch
                all_chunks.extend(chunks)

            # Phase 3: Track unique commits for LLM analysis
            if file_info.git_context and file_info.git_context.commit_sha:
                short_sha = file_info.git_context.commit_sha[:8]
                if short_sha not in seen_commits:
                    seen_commits[short_sha] = file_info.git_context
                commit_files.setdefault(short_sha, []).append(file_info.relative_path)

            files_processed += 1
            stats.files_processed = files_processed

            if progress_callback:
                progress_callback(files_processed, files_processed)

        stats.files_to_process = files_processed + stats.files_skipped
        stats.chunks_created = len(all_chunks)

        # Hierarchical context injection (same as standard path)
        hier_enabled = chunk_cfg.get("hierarchical_enabled", False)
        include_parent = chunk_cfg.get("include_parent_context", True)
        hier_max_depth = chunk_cfg.get("hierarchical_max_depth", 3)

        if hier_enabled and include_parent and all_chunks:
            all_chunks = self._inject_hierarchical_context(all_chunks, max_depth=hier_max_depth)

        # Contextual enrichment (same as standard path)
        contextual_enabled = chunk_cfg.get("contextual_enabled", False)
        contextual_batch_size = chunk_cfg.get("contextual_batch_size", 5)

        if contextual_enabled and self.llm is not None and all_chunks:
            try:
                from ..chunking.contextual import enrich_chunks_with_context

                file_chunks: dict[str, list[ProcessedChunk]] = {}
                for c in all_chunks:
                    src = c.metadata.file_path or ""
                    file_chunks.setdefault(src, []).append(c)

                enriched_all: list[ProcessedChunk] = []
                for src_file, chunks_in_file in file_chunks.items():
                    doc_text = "\n\n".join(c.content for c in chunks_in_file)
                    enriched = await enrich_chunks_with_context(
                        chunks_in_file,
                        doc_text,
                        self.llm,
                        batch_size=contextual_batch_size,
                    )
                    enriched_all.extend(enriched)
                all_chunks = enriched_all
                logger.info("Contextual enrichment applied to %d chunks", len(all_chunks))
            except Exception as e:
                logger.warning("Contextual enrichment failed, using original chunks: %s", e)

        # Phase 3: LLM commit analysis (commentator)
        commentator_stats = None
        if self.enable_commit_llm_analysis and self.llm is not None and seen_commits:
            commentator_stats = await self._run_commit_analysis(seen_commits, commit_files)

        # Batch embed and store
        if all_chunks:
            stored = await self._batch_embed_and_store(all_chunks, batch_size, stats)
            await self._register_chunks_in_metastore(stored)
            # Phase 2: Persist metadata and update ingestion log
            self._persist_chunk_metadata(stored)
            if self.metadata_store and enable_commit_tracking and not stats.has_errors:
                try:
                    # Find last commit SHA for ingestion log update
                    last_sha = next(
                        (
                            c.metadata.commit_sha
                            for c in reversed(all_chunks)
                            if c.metadata.commit_sha
                        ),
                        None,
                    )
                    if last_sha and repo_name:
                        self.metadata_store.update_last_ingested_commit(
                            repo_name, branch or "HEAD", last_sha
                        )
                        logger.debug(
                            "Updated ingestion log: %s/%s → %s",
                            repo_name,
                            branch or "HEAD",
                            last_sha,
                        )
                except Exception as e:
                    logger.warning("Ingestion log update failed: %s", e)

        stats.duration_seconds = time.monotonic() - start_time
        logger.info(
            "Git-indexed %d files, %d chunks in %.1fs (mode=%s)",
            stats.files_processed,
            stats.chunks_created,
            stats.duration_seconds,
            self.git_mode,
        )
        return stats

    # ------------------------------------------------------------------
    # Rich document processing (Phase 4 — Part XVII)
    # ------------------------------------------------------------------

    async def _process_rich_document(
        self,
        file_path: Path,
        root_path: Path,
    ) -> list[ProcessedChunk]:
        """Process a rich document file through the RichDocumentIngestor.

        Delegates to :class:`~semantiscan.ingestion.orchestrator.RichDocumentIngestor`
        for format-specific extraction, normalization, enrichment, and
        domain-adaptive chunking.  Returns the chunks as
        :class:`ProcessedChunk` instances (actually :class:`RichChunk`
        subtype) that the existing embed+store pipeline can consume.

        Args:
            file_path: Absolute path to the rich document.
            root_path: Root indexing directory (for relative path computation).

        Returns:
            List of chunks produced by the rich document pipeline.
        """
        from ..ingestion.orchestrator import RichDocumentIngestor

        ingestor = RichDocumentIngestor(
            config=self.config,
            collection=self.collection,
            # Note: embedder and storage are NOT passed here because
            # the IndexManager handles embed+store itself downstream.
            # The RichDocumentIngestor only runs stages 1–7.
        )

        result = await ingestor.ingest(file_path, incremental=False)

        if not result.success:
            logger.warning(
                "Rich document pipeline had failures for %s: %s",
                file_path,
                result.failed_stages,
            )

        # The chunks are RichChunk (subtype of ProcessedChunk)
        chunks = result.chunks

        # Adjust file_path in metadata to be relative to root_path
        relative = str(file_path.relative_to(root_path))
        for chunk in chunks:
            if hasattr(chunk, "metadata") and chunk.metadata:
                chunk.metadata.file_path = relative

        logger.info(
            "Rich document: %s → %d chunks (format=%s, %s)",
            file_path.name,
            len(chunks),
            result.format,
            "OK" if result.success else f"partial: {result.failed_stages}",
        )

        return chunks

    # ------------------------------------------------------------------
    # File discovery (git-aware, config-driven)
    # ------------------------------------------------------------------

    def _discover_files(
        self,
        path: Path,
        exclude_patterns: list[str] | None,
        languages: list[str] | None,
    ) -> list[Path]:
        """Discover files to index, respecting .gitignore and config.

        Uses :class:`~semantiscan.indexing.gitignore.GitIgnoreFilter` for
        proper gitignore support when the target is a Git repository.

        Fixes audit findings:
            - **F5**: Reads user config ``[semantiscan.discovery]`` section.
            - **F6**: Default excludes include ``antlr_parsers``, ``*.egg-info``.
            - **F7**: Uses ``fnmatch`` for glob pattern matching.

        Args:
            path: Root directory.
            exclude_patterns: Additional patterns to exclude (from CLI).
            languages: Limit to these languages.

        Returns:
            List of absolute file paths to index.
        """
        from .gitignore import GitIgnoreFilter

        # Build discovery config from [semantiscan.discovery] section
        discovery_cfg = self.config.get("discovery", {})

        git_filter = GitIgnoreFilter(path, discovery_cfg)

        # Build allowed extensions set from language filter
        allowed_extensions: set[str] | None = None
        if languages:
            from ..chunking import _get_language_map

            lang_map = _get_language_map()
            allowed_extensions = set()
            for ext, lang in lang_map.items():
                if lang in languages:
                    allowed_extensions.add(ext)
        else:
            # Accept any file with a known extension
            from ..chunking import _get_language_map

            allowed_extensions = set(_get_language_map().keys())

        files = git_filter.discover_files(
            allowed_extensions=allowed_extensions,
            extra_exclude_patterns=exclude_patterns,
        )

        logger.debug(
            "Discovered %d files in %s (git_repo=%s)",
            len(files),
            path,
            git_filter.is_git_repo,
        )
        return files

    # ------------------------------------------------------------------
    # Per-file strategy resolution (fixes F2, F4)
    # ------------------------------------------------------------------

    def _resolve_chunker_strategy(
        self,
        extension: str,
        language: str,
        explicit_strategy: str | None,
        force_hierarchical: bool,
    ) -> str:
        """Determine the best chunking strategy for a single file.

        Priority:
            1. ``force_hierarchical`` (§13 config flag) → ``"hierarchical"``
            2. ``explicit_strategy`` (from per-format config) → as-is
            3. Language-based heuristic:
               - ``.md`` / ``.markdown`` → ``"markdown_header"``
               - Known code language → ``"tree_sitter"``
            4. Fallback: ``config["chunking"]["default_strategy"]`` or ``"text"``

        Args:
            extension: File extension including dot (e.g. ``".py"``).
            language: Detected language name (e.g. ``"python"``).
            explicit_strategy: Strategy from per-format config, or None.
            force_hierarchical: Whether §13 hierarchical mode is forced.

        Returns:
            Strategy name suitable for :func:`get_chunker`.
        """
        if force_hierarchical:
            return "hierarchical"

        if explicit_strategy:
            return explicit_strategy

        # Language-based heuristic
        if language == "markdown" or extension in (".md", ".markdown"):
            return "markdown_header"

        # Code languages → tree-sitter (with automatic fallback in get_chunker)
        _CODE_LANGUAGES = {
            "python",
            "javascript",
            "typescript",
            "rust",
            "go",
            "java",
            "kotlin",
            "cpp",
            "c",
            "csharp",
            "ruby",
            "php",
            "swift",
            "scala",
            "lua",
            "r",
            "julia",
        }
        if language in _CODE_LANGUAGES:
            return "tree_sitter"

        # Config default
        default = self.config.get("chunking", {}).get("default_strategy", "text")
        # Normalize RecursiveSplitter → text for get_chunker compatibility
        if default == "RecursiveSplitter":
            return "text"
        return default

    # ------------------------------------------------------------------
    # Incremental filtering
    # ------------------------------------------------------------------

    def _filter_changed(
        self,
        files: list[Path],
        root: Path,
    ) -> list[Path]:
        """Filter to only changed files based on content hash.

        Args:
            files: Candidate file list.
            root: Root directory for relative paths.

        Returns:
            Files that have changed since last indexing.
        """
        changed: list[Path] = []
        for fp in files:
            rel = str(fp.relative_to(root))
            content = fp.read_text(encoding="utf-8", errors="replace")
            current_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

            if self._state.get(rel) != current_hash:
                changed.append(fp)

        logger.debug(
            "Incremental: %d/%d files changed",
            len(changed),
            len(files),
        )
        return changed

    # ------------------------------------------------------------------
    # MetaStore v2 integration (Phase 7B, §58, §72.2)
    # ------------------------------------------------------------------

    async def _register_chunks_in_metastore(
        self,
        chunks: list[ProcessedChunk],
    ) -> None:
        """Register chunks in MetaStore v2: entities, events, and linkage.

        When ``meta_store_v2`` is set, this method:
            1. Creates a provenance run.
            2. For each chunk, computes a PID, upserts a chunk entity,
               registers chunk linkage, and emits a ``CHUNK_INGESTED`` event.
            3. Runs inline enrichers (if ``enrichment_manager`` is set).
            4. Finishes the run.

        The ``CHUNK_INGESTED`` event payload includes chunk content and
        any available git metadata, enabling enrichers to operate without
        additional I/O.

        Graceful degradation: all MetaStore and enrichment errors are
        logged but never crash the indexing pipeline.

        Args:
            chunks: Processed chunks to register.

        References:
            - Spec §58: Event-Driven Architecture
            - Spec §72.2: Inline Enrichment (Fast Path)
        """
        if self.meta_store_v2 is None:
            return

        run_id: str | None = None
        try:
            run_id = await self.meta_store_v2.begin_run(
                kind="ingest",
                actor="user:indexer",
                tool="semantiscan",
                config={"collection": self.collection},
            )
        except Exception as e:
            logger.warning("MetaStore v2 begin_run failed: %s", e)
            return

        try:
            for chunk in chunks:
                language = getattr(chunk.metadata, "language", None) or "text"
                file_path = getattr(chunk.metadata, "file_path", None) or ""

                # Compute PID (§68)
                chunk_pid = pid_generator.compute_chunk_pid(chunk.content, language)

                # Upsert chunk entity with natural_key dedup (§72.2)
                natural_key = f"chunk://{chunk.id}"
                entity_ids = await self.meta_store_v2.upsert_entities(
                    [
                        {
                            "entity_type": "chunk",
                            "natural_key": natural_key,
                            "pid": chunk_pid,
                        }
                    ]
                )
                chunk_entity_id = entity_ids[0]

                # Register chunk ↔ entity linkage (meta_chunks)
                content_hash = hashlib.sha256(chunk.content.encode()).hexdigest()[:16]
                start_line = getattr(chunk.metadata, "start_line", None)
                end_line = getattr(chunk.metadata, "end_line", None)
                await self.meta_store_v2.put_chunks(
                    [
                        {
                            "chunk_id": chunk.id,
                            "chunk_entity_id": chunk_entity_id,
                            "chunk_pid": chunk_pid,
                            "file_path": file_path,
                            "language": language,
                            "start_line": start_line,
                            "end_line": end_line,
                            "content_hash": content_hash,
                            "collection": self.collection,
                        }
                    ]
                )

                # Emit CHUNK_INGESTED event (§58)
                # Build enriched payload — enrichers need content and
                # git metadata (§72.2, GitAnnotatorEnricher §71.3,
                # ParserEnricher §71.2, LLMSummarizerEnricher §71.4).
                event_payload: dict[str, Any] = {
                    "chunk_id": chunk.id,
                    "chunk_entity_id": chunk_entity_id,
                    "chunk_pid": chunk_pid,
                    "file_path": file_path,
                    "language": language,
                    "collection": self.collection,
                    "content": chunk.content,
                }
                # Propagate git metadata when available (§24.3)
                _meta = chunk.metadata
                _repo = getattr(_meta, "git_repo_name", None)
                if _repo:
                    event_payload["repo"] = _repo
                _commit = getattr(_meta, "commit_sha", None)
                if _commit:
                    event_payload["commit"] = _commit
                _author = getattr(_meta, "commit_author", None)
                if _author:
                    event_payload["author"] = _author
                _cdate = getattr(_meta, "commit_date", None)
                if _cdate:
                    event_payload["commit_date"] = _cdate
                _cmsg = getattr(_meta, "commit_message", None)
                if _cmsg:
                    event_payload["commit_message"] = _cmsg

                event_id = await self.meta_store_v2.emit_event(
                    "CHUNK_INGESTED",
                    event_payload,
                    run_id=run_id,
                )

                # Run inline enrichers (§72.2 fast path)
                if self.enrichment_manager is not None:
                    try:
                        await self.enrichment_manager.run_inline(event_id)
                    except Exception as enr_err:
                        logger.warning(
                            "Inline enrichment failed for event %d: %s",
                            event_id,
                            enr_err,
                        )
        except Exception as e:
            logger.warning("MetaStore v2 chunk registration failed: %s", e)

        try:
            await self.meta_store_v2.finish_run(run_id)
        except Exception as e:
            logger.warning("MetaStore v2 finish_run failed: %s", e)

    # ------------------------------------------------------------------
    # Embedding + storage
    # ------------------------------------------------------------------

    async def _batch_embed_and_store(
        self,
        chunks: list[ProcessedChunk],
        batch_size: int,
        stats: IndexStats,
        *,
        drain_writes: bool = False,
        snapshot_sink: Callable[[Sequence[ProcessedChunk]], Awaitable[None]] | None = None,
    ) -> list[ProcessedChunk]:
        """Return acknowledged chunks and record batch failures in the index receipt.

        When late chunking is enabled (§59) and a token-level embedder is
        available, chunks are grouped by source file and embedded using the
        late chunking algorithm for document-level contextual embeddings.
        Otherwise, falls back to standard per-chunk embedding.

        Args:
            chunks: Processed chunks to embed and store.
            batch_size: Number of chunks per batch.
        """
        # Phase 7 — Late chunking (§59): attempt document-level embedding
        late_cfg = self.config.get("chunking", {})
        late_enabled = late_cfg.get("late_chunking_enabled", False)

        if late_enabled:
            chunks = await self._try_late_chunking(chunks)

        stored: list[ProcessedChunk] = []
        total = len(chunks)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.content for c in batch]
            ids = [c.id for c in batch]
            metadatas = [c.metadata.to_dict() for c in batch]

            try:
                # Skip embedding for chunks already embedded by late chunking
                pre_embedded = all(c.embedding is not None for c in batch)
                if pre_embedded:
                    embeddings = [c.embedding for c in batch]
                elif self.embedding_cache is not None:
                    # Phase 4: Check embedding cache (§63)
                    embeddings = []
                    texts_to_embed = []
                    text_indices = []
                    for idx, text in enumerate(texts):
                        # If late chunking partially embedded this chunk, use it
                        if batch[idx].embedding is not None:
                            embeddings.append(batch[idx].embedding)
                            continue
                        cached = self.embedding_cache.get(text)
                        if cached is not None:
                            embeddings.append(cached)
                        else:
                            embeddings.append(None)
                            texts_to_embed.append(text)
                            text_indices.append(idx)

                    cache_hits = len(texts) - len(texts_to_embed)
                    if texts_to_embed:
                        new_embeddings = await self.embedder.embed(texts_to_embed)
                        for i, idx in enumerate(text_indices):
                            embeddings[idx] = new_embeddings[i]
                            self.embedding_cache.put(texts_to_embed[i], new_embeddings[i])

                    logger.debug(
                        "Embedding cache: %d hits, %d misses", cache_hits, len(texts_to_embed)
                    )
                else:
                    # Standard embedding — skip chunks already embedded by late chunking
                    needs_embedding = [(i, c) for i, c in enumerate(batch) if c.embedding is None]
                    if needs_embedding:
                        texts_to_embed = [c.content for _, c in needs_embedding]
                        new_embs = await self.embedder.embed(texts_to_embed)
                        embeddings = [c.embedding for c in batch]
                        for (idx, _), emb in zip(needs_embedding, new_embs):
                            embeddings[idx] = emb
                    else:
                        embeddings = [c.embedding for c in batch]

                if len(embeddings) != len(batch) or any(emb is None for emb in embeddings):
                    raise ValueError("Embedder returned an incomplete batch")
                write = self.storage.add(
                    collection=self.collection,
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                )
                if drain_writes:
                    await _settle_snapshot_write(write)
                else:
                    await write
                stored.extend(batch)
                stats.chunks_embedded += len(batch)
                logger.debug(
                    "Stored batch %d-%d/%d",
                    start + 1,
                    min(start + batch_size, total),
                    total,
                )
            except Exception as e:
                stats.errors.append(f"Chunks {start + 1}-{start + len(batch)}: {e}")
                logger.error(
                    "Batch embed/store failed for chunks %d-%d: %s",
                    start,
                    start + len(batch),
                    e,
                )
                continue
            if snapshot_sink is not None:
                try:
                    await _settle_snapshot_write(snapshot_sink(tuple(batch)))
                except Exception as e:
                    stats.errors.append(f"Snapshot sink failed: {e}")
                    break

        return stored

    async def _run_commit_analysis(
        self,
        seen_commits: dict[str, Any],
        commit_files: dict[str, list[str]],
    ) -> Any:
        """Run LLM commit analysis on unique commits (Phase 3).

        Creates a :class:`~semantiscan.core.llm.commentator.CommitAnalyzer`,
        analyses each unique commit, and persists results to the metadata
        store (if available).

        Args:
            seen_commits: Mapping of short SHA → GitContext.
            commit_files: Mapping of short SHA → list of changed file paths.

        Returns:
            :class:`~semantiscan.core.llm.commentator.CommentatorStats`
            or *None* on failure.
        """
        from ..core.llm.commentator import CommitAnalyzer
        from ..events import EventType, emit

        emit(
            EventType.COMMIT_ANALYSIS_STARTED,
            source="IndexManager._run_commit_analysis",
            data={"num_commits": len(seen_commits)},
        )

        try:
            analyzer = CommitAnalyzer(
                llm=self.llm,
                prompt_manager=self.prompt_manager,
                provider=self.commit_llm_provider,
                model=self.commit_llm_model,
            )

            # Build commit list from GitContext objects
            commit_list = list(seen_commits.values())
            results, commentator_stats = await analyzer.analyze_batch(
                commit_list, changed_files_map=commit_files
            )

            # Persist successful analyses to metadata store
            if self.metadata_store and any(r.ok for r in results):
                analysis_batch = []
                for result in results:
                    if not result.ok:
                        continue
                    analysis_batch.append(
                        {
                            "chunk_id": f"__commit__{result.commit_sha}",
                            "commit_hash": result.commit_sha,
                            "commit_message": result.analysis[:500] if result.analysis else None,
                            "llm_analysis": result.analysis,
                            "llm_category": result.category,
                        }
                    )
                if analysis_batch:
                    try:
                        self.metadata_store.add_metadata_batch(analysis_batch)
                        logger.debug(
                            "Persisted %d commit analyses to metadata store",
                            len(analysis_batch),
                        )
                    except Exception as e:
                        logger.warning("Failed to persist commit analyses: %s", e)

            emit(
                EventType.COMMIT_ANALYSIS_COMPLETE,
                source="IndexManager._run_commit_analysis",
                data=commentator_stats.to_dict(),
            )

            logger.info(
                "Commit analysis: %d analyzed, %d cached, %d failed (%.0fms)",
                commentator_stats.commits_analyzed,
                commentator_stats.commits_cached,
                commentator_stats.commits_failed,
                commentator_stats.total_duration_ms,
            )

            return commentator_stats

        except Exception as e:
            emit(
                EventType.COMMIT_ANALYSIS_FAILED,
                source="IndexManager._run_commit_analysis",
                data={"error": str(e)},
            )
            logger.warning("Commit analysis failed (non-fatal): %s", e)
            return None

    def _persist_chunk_metadata(self, chunks: list[ProcessedChunk]) -> None:
        """Persist chunk metadata to the external metadata store (Phase 2).

        Maps :class:`~semantiscan.models.chunks.ChunkMetadata` git fields
        to the :class:`~semantiscan.core.metadata.store_client.MetadataStoreClient`
        schema.  Extra fields (file_path, language, git_branch, etc.) are
        auto-serialised into the ``custom_metadata`` JSON column.

        Graceful degradation: logs failures without crashing the pipeline.

        Args:
            chunks: Processed chunks whose metadata should be persisted.
        """
        if not self.metadata_store:
            return

        metadata_batch: list[dict[str, Any]] = []
        for c in chunks:
            meta = c.metadata
            entry: dict[str, Any] = {"chunk_id": c.id}

            # Standard columns (MetadataStoreClient schema)
            if meta.commit_sha:
                entry["commit_hash"] = meta.commit_sha
            if meta.commit_author:
                entry["author_name"] = meta.commit_author
            if meta.commit_date:
                entry["commit_date"] = meta.commit_date
            if meta.commit_message:
                entry["commit_message"] = meta.commit_message

            # Extra fields → custom_metadata JSON column
            if meta.file_path:
                entry["file_path"] = meta.file_path
            if meta.language and meta.language != "unknown":
                entry["language"] = meta.language
            if meta.git_branch:
                entry["git_branch"] = meta.git_branch
            if meta.git_repo_name:
                entry["git_repo_name"] = meta.git_repo_name
            if meta.file_status:
                entry["file_status"] = meta.file_status

            metadata_batch.append(entry)

        if not metadata_batch:
            return

        try:
            self.metadata_store.add_metadata_batch(metadata_batch)
            logger.debug("Persisted metadata for %d chunks", len(metadata_batch))
        except Exception as e:
            logger.warning("Metadata persistence failed for %d chunks: %s", len(metadata_batch), e)

    async def _try_late_chunking(
        self,
        chunks: list[ProcessedChunk],
    ) -> list[ProcessedChunk]:
        """Attempt late chunking embedding grouped by source file.

        Groups chunks by their ``file_path`` metadata, rebuilds the
        original document text, and applies
        :func:`~semantiscan.chunking.late.embed_chunks_with_late_chunking`.

        Falls back gracefully to returning unmodified chunks on error.

        Args:
            chunks: All chunks to embed.

        Returns:
            Chunks, potentially with embeddings already assigned.
        """
        try:
            from ..chunking.late import (
                LateChunkingConfig,
                create_token_embedder,
                embed_chunks_with_late_chunking,
            )
        except ImportError:
            logger.debug("Late chunking module not available, skipping")
            return chunks

        # Event: late chunking started (§59 + §48)
        self._emit_late_chunking_event("started", chunk_count=len(chunks))

        # Attempt to create a token-level embedder from the standard embedder
        token_embedder = create_token_embedder(getattr(self.embedder, "_model", self.embedder))

        if token_embedder is None:
            logger.info(
                "Late chunking enabled but embedder does not support token-level "
                "access; will fall back to standard embedding"
            )
            self._emit_late_chunking_event(
                "fallback", reason="embedder_no_token_access", chunk_count=len(chunks)
            )
            return chunks

        late_cfg_dict = self.config.get("chunking", {})
        late_config = LateChunkingConfig(
            enabled=True,
            max_tokens_per_segment=late_cfg_dict.get("late_chunking_max_tokens_per_segment", 512),
            segment_overlap_tokens=late_cfg_dict.get("late_chunking_segment_overlap", 64),
            min_chunk_tokens=late_cfg_dict.get("late_chunking_min_chunk_tokens", 2),
            fallback_to_standard=late_cfg_dict.get("late_chunking_fallback_to_standard", True),
        )

        # Group chunks by source file for document-level encoding
        file_chunks: dict[str, list[ProcessedChunk]] = {}
        for c in chunks:
            src = c.metadata.file_path or ""
            file_chunks.setdefault(src, []).append(c)

        result: list[ProcessedChunk] = []
        files_succeeded = 0
        files_failed = 0
        for src_file, file_group in file_chunks.items():
            document = "\n\n".join(c.content for c in file_group)
            try:
                embedded = await embed_chunks_with_late_chunking(
                    document,
                    file_group,
                    token_embedder,
                    standard_embedder=self.embedder,
                    config=late_config,
                )
                result.extend(embedded)
                files_succeeded += 1
                logger.debug("Late-chunked %d chunks from %s", len(embedded), src_file)
                self._emit_late_chunking_event(
                    "file_complete",
                    file_path=src_file,
                    chunk_count=len(embedded),
                )
            except Exception as e:
                logger.warning(
                    "Late chunking failed for %s, using standard: %s",
                    src_file,
                    e,
                )
                files_failed += 1
                self._emit_late_chunking_event(
                    "fallback",
                    reason=str(e),
                    file_path=src_file,
                    chunk_count=len(file_group),
                )
                result.extend(file_group)

        self._emit_late_chunking_event(
            "complete",
            chunk_count=len(result),
            files_succeeded=files_succeeded,
            files_failed=files_failed,
        )
        return result

    def _emit_late_chunking_event(self, stage: str, **data: Any) -> None:
        """Emit a late chunking event via the event bus (§48 + §59).

        Args:
            stage: Event stage: "started", "file_complete", "fallback", "complete".
            **data: Arbitrary event payload.
        """
        try:
            from ..events import EventType, emit

            type_map = {
                "started": EventType.LATE_CHUNKING_STARTED,
                "file_complete": EventType.LATE_CHUNKING_FILE_COMPLETE,
                "complete": EventType.LATE_CHUNKING_COMPLETE,
                "fallback": EventType.LATE_CHUNKING_FALLBACK,
            }
            event_type = type_map.get(stage, EventType.LATE_CHUNKING_STARTED)
            emit(event_type, data={"stage": stage, **data})
        except Exception as e:
            # Event emission must never break the pipeline
            logger.debug("late chunking event emission error: %s", e)

    # ------------------------------------------------------------------
    # Hierarchical context injection (§13)
    # ------------------------------------------------------------------

    def _inject_hierarchical_context(
        self,
        chunks: list[ProcessedChunk],
        *,
        max_depth: int = 3,
    ) -> list[ProcessedChunk]:
        """Inject parent context into child chunks using hierarchical relationships.

        Builds ``HierarchicalChunk`` trees from flat chunks (grouping by file,
        linking via ``parent_class`` metadata), then prepends parent context to
        each child chunk's content.

        This implements §13.2 (Parent Context Injection) from the spec.

        Args:
            chunks: Flat list of processed chunks.
            max_depth: Maximum parent levels to include in context.

        Returns:
            Chunks with parent context prepended where applicable.
        """
        from ..models.chunks import HierarchicalChunk

        # Group chunks by source file
        file_chunks: dict[str, list[ProcessedChunk]] = {}
        for c in chunks:
            src = c.metadata.file_path or ""
            file_chunks.setdefault(src, []).append(c)

        result: list[ProcessedChunk] = []
        enriched_count = 0

        for src_file, file_group in file_chunks.items():
            # Build hierarchical relationships within this file:
            # - Chunks with parent_class → children of that class chunk
            # - Chunks without parent_class → top-level
            hier_nodes: dict[str, HierarchicalChunk] = {}
            top_level: list[HierarchicalChunk] = []

            # First pass: create HierarchicalChunk nodes
            for pc in file_group:
                hc = HierarchicalChunk(chunk=pc, depth=0)
                hier_nodes[pc.id] = hc

            # Second pass: link parent-child via parent_class metadata
            # Class chunks are identified by chunk_type containing "class"
            class_chunks: dict[str, HierarchicalChunk] = {}
            for hc in hier_nodes.values():
                if hc.metadata.chunk_type in ("class_definition", "class", "class_declaration"):
                    name = hc.metadata.name
                    if name:
                        class_chunks[name] = hc

            for hc in hier_nodes.values():
                parent_name = hc.metadata.parent_class
                if parent_name and parent_name in class_chunks:
                    parent_hc = class_chunks[parent_name]
                    hc.parent = parent_hc
                    hc.depth = parent_hc.depth + 1
                    parent_hc.children.append(hc)
                else:
                    top_level.append(hc)

            # Third pass: inject parent context into chunks that have parents
            for hc in hier_nodes.values():
                if hc.parent is not None:
                    enriched_content = hc.get_full_context(max_depth=max_depth)
                    if enriched_content != hc.content:
                        # Create new chunk with enriched content
                        enriched_chunk = ProcessedChunk(
                            id=hc.chunk.id,
                            content=enriched_content,
                            metadata=hc.chunk.metadata,
                            embedding=hc.chunk.embedding,
                            hash=None,  # Re-hash due to content change
                        )
                        enriched_chunk.metadata.extra["hierarchical_enriched"] = True
                        enriched_chunk.metadata.extra["parent_context_depth"] = hc.depth
                        result.append(enriched_chunk)
                        enriched_count += 1
                        continue
                result.append(hc.chunk)

        if enriched_count > 0:
            logger.info(
                "Hierarchical context injected into %d/%d chunks",
                enriched_count,
                len(chunks),
            )
            self._emit_hierarchical_event(
                enriched_count=enriched_count,
                total_chunks=len(chunks),
            )

        return result

    def _emit_hierarchical_event(self, **data: Any) -> None:
        """Emit a hierarchical chunking event via the event bus (§48 + §13).

        Args:
            **data: Arbitrary event payload.
        """
        try:
            from ..events import EventType, emit

            emit(EventType.HIERARCHICAL_CONTEXT_INJECTED, data=data)
        except Exception as e:
            logger.debug("Failed to emit HIERARCHICAL_CONTEXT_INJECTED event: %s", e)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def save_state(self, state_path: Path) -> None:
        """Persist index state to disk (JSON).

        Args:
            state_path: File path for state JSON.
        """
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(self._state, indent=2))
        logger.debug("Saved index state to %s", state_path)

    def load_state(self, state_path: Path) -> None:
        """Load index state from disk.

        Args:
            state_path: File path for state JSON.
        """
        if state_path.is_file():
            self._state = json.loads(state_path.read_text())
            logger.debug(
                "Loaded index state (%d files) from %s",
                len(self._state),
                state_path,
            )
