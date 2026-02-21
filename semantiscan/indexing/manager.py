# semantiscan/indexing/manager.py
"""
Index manager: orchestrates the ingestion pipeline.

Pipeline: discover files → incremental check → chunk → batch embed → store.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 15 (Indexing & Incremental Updates)
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..chunking import ChunkerProtocol, detect_language, get_chunker
from ..models.chunks import ProcessedChunk
from ..models.collections import IndexStats
from ..protocols import EmbedderProtocol, VectorStoreProtocol

logger = logging.getLogger(__name__)

# Default patterns to exclude from discovery
_DEFAULT_EXCLUDE = {
    "__pycache__",
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    "build",
    "dist",
    ".venv",
    "venv",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "*.pyc",
    "*.pyo",
    "*.egg-info",
}


class IndexManager:
    """Orchestrates the full ingestion pipeline.

    Args:
        embedder: Embedding generator.
        storage: Vector store backend.
        collection: Target collection name.
        config: Optional config dict (chunking strategy, batch size, etc.).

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
    ) -> None:
        self.embedder = embedder
        self.storage = storage
        self.collection = collection
        self.config = config or {}
        self.llm = llm
        self.embedding_cache = embedding_cache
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

        Returns:
            ``IndexStats`` with processing metrics.
        """
        start_time = time.monotonic()
        stats = IndexStats(
            collection=self.collection, mode="incremental" if incremental else "snapshot"
        )

        if force:
            incremental = False

        path = Path(path).resolve()
        if not path.is_dir():
            logger.error("Index path is not a directory: %s", path)
            stats.errors.append(f"Not a directory: {path}")
            return stats

        # Ensure collection exists
        try:
            await self.storage.create_collection(self.collection)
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

        # 3. Create chunker if not provided
        if chunker is None:
            cfg = self.config.get("chunking", {})
            strategy = cfg.get("strategy", "text")

            # §13: hierarchical_enabled overrides strategy to "hierarchical"
            if cfg.get("hierarchical_enabled", False) and strategy not in ("hierarchical",):
                strategy = "hierarchical"

            chunker = get_chunker(
                strategy=strategy,
                chunk_size=cfg.get("max_chunk_size", 1500),
                min_chunk_size=cfg.get("min_chunk_size", 50),
                overlap=cfg.get("chunk_overlap", 50),
            )

        # 4. Chunk all files
        all_chunks: list[ProcessedChunk] = []
        for i, file_path in enumerate(files):
            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
                language = detect_language(file_path) or "text"
                relative_path = str(file_path.relative_to(path))

                chunks = chunker.chunk(content, language, relative_path)
                all_chunks.extend(chunks)
                stats.files_processed += 1

                # Update content hash state
                content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
                self._state[relative_path] = content_hash

            except Exception as e:
                logger.error("Failed to chunk %s: %s", file_path, e)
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
            await self._batch_embed_and_store(all_chunks, batch_size)

        stats.duration_seconds = time.monotonic() - start_time
        logger.info(
            "Indexed %d files, %d chunks in %.1fs",
            stats.files_processed,
            stats.chunks_created,
            stats.duration_seconds,
        )
        return stats

    # ------------------------------------------------------------------
    # File discovery
    # ------------------------------------------------------------------

    def _discover_files(
        self,
        path: Path,
        exclude_patterns: list[str] | None,
        languages: list[str] | None,
    ) -> list[Path]:
        """Discover files to index, respecting exclusions.

        Args:
            path: Root directory.
            exclude_patterns: Additional patterns to exclude.
            languages: Limit to these languages.

        Returns:
            List of absolute file paths to index.
        """
        exclude = set(_DEFAULT_EXCLUDE)
        if exclude_patterns:
            exclude.update(exclude_patterns)

        # Build allowed extensions set from languages
        allowed_extensions: set | None = None
        if languages:
            from ..chunking import _get_language_map

            lang_map = _get_language_map()
            allowed_extensions = set()
            for ext, lang in lang_map.items():
                if lang in languages:
                    allowed_extensions.add(ext)

        files: list[Path] = []
        for item in path.rglob("*"):
            if not item.is_file():
                continue

            # Check exclusions
            parts = item.relative_to(path).parts
            if any(p in exclude for p in parts):
                continue

            # Check extension is known
            ext = item.suffix.lower()
            if allowed_extensions is not None:
                if ext not in allowed_extensions:
                    continue
            else:
                # Accept any file with a known extension
                from ..chunking import _get_language_map

                if ext not in _get_language_map():
                    continue

            files.append(item)

        files.sort()
        logger.debug("Discovered %d files in %s", len(files), path)
        return files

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
    # Embedding + storage
    # ------------------------------------------------------------------

    async def _batch_embed_and_store(
        self,
        chunks: list[ProcessedChunk],
        batch_size: int,
    ) -> None:
        """Embed and store chunks in batches.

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

                # Store
                await self.storage.add(
                    collection=self.collection,
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                )
                logger.debug(
                    "Stored batch %d-%d/%d",
                    start + 1,
                    min(start + batch_size, total),
                    total,
                )
            except Exception as e:
                logger.error(
                    "Batch embed/store failed for chunks %d-%d: %s",
                    start,
                    start + len(batch),
                    e,
                )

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
        except Exception:
            # Event emission must never break the pipeline
            pass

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
        except Exception:
            pass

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
