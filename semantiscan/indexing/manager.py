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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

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
        config: Optional[Dict[str, Any]] = None,
        llm: Optional[Any] = None,
        embedding_cache: Optional[Any] = None,
    ) -> None:
        self.embedder = embedder
        self.storage = storage
        self.collection = collection
        self.config = config or {}
        self.llm = llm
        self.embedding_cache = embedding_cache
        # In-memory content-hash state for incremental indexing
        self._state: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def index(
        self,
        path: Path,
        *,
        incremental: bool = True,
        force: bool = False,
        exclude_patterns: Optional[List[str]] = None,
        languages: Optional[List[str]] = None,
        batch_size: int = 100,
        chunker: Optional[ChunkerProtocol] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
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
            chunker = get_chunker(
                strategy=cfg.get("strategy", "text"),
                chunk_size=cfg.get("max_chunk_size", 1500),
                min_chunk_size=cfg.get("min_chunk_size", 50),
                overlap=cfg.get("chunk_overlap", 50),
            )

        # 4. Chunk all files
        all_chunks: List[ProcessedChunk] = []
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

        # 4b. Contextual enrichment (Phase 4, §14)
        contextual_cfg = self.config.get("chunking", {})
        contextual_enabled = contextual_cfg.get("contextual_enabled", False)
        contextual_batch_size = contextual_cfg.get("contextual_batch_size", 5)

        if contextual_enabled and self.llm is not None and all_chunks:
            try:
                from ..chunking.contextual import enrich_chunks_with_context

                # Group chunks by file for document-level context
                file_chunks: Dict[str, List[ProcessedChunk]] = {}
                for c in all_chunks:
                    src = c.metadata.file_path or ""
                    file_chunks.setdefault(src, []).append(c)

                enriched_all: List[ProcessedChunk] = []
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
        exclude_patterns: Optional[List[str]],
        languages: Optional[List[str]],
    ) -> List[Path]:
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
        allowed_extensions: Optional[set] = None
        if languages:
            from ..chunking import _get_language_map

            lang_map = _get_language_map()
            allowed_extensions = set()
            for ext, lang in lang_map.items():
                if lang in languages:
                    allowed_extensions.add(ext)

        files: List[Path] = []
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
        files: List[Path],
        root: Path,
    ) -> List[Path]:
        """Filter to only changed files based on content hash.

        Args:
            files: Candidate file list.
            root: Root directory for relative paths.

        Returns:
            Files that have changed since last indexing.
        """
        changed: List[Path] = []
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
        chunks: List[ProcessedChunk],
        batch_size: int,
    ) -> None:
        """Embed and store chunks in batches.

        Args:
            chunks: Processed chunks to embed and store.
            batch_size: Number of chunks per batch.
        """
        total = len(chunks)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.content for c in batch]
            ids = [c.id for c in batch]
            metadatas = [c.metadata.to_dict() for c in batch]

            try:
                # Phase 4: Check embedding cache (§63)
                if self.embedding_cache is not None:
                    embeddings = []
                    texts_to_embed = []
                    text_indices = []
                    for idx, text in enumerate(texts):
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
                    embeddings = await self.embedder.embed(texts)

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
