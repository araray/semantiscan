# semantiscan/core/indexing/incremental.py
"""
Incremental indexer for efficient re-indexing.

Orchestrates the full incremental indexing workflow:
1. Load or create index state
2. Discover current files
3. Detect changes
4. Process only changed files
5. Update storage (add new, remove deleted)
6. Save updated state

This provides ~100x speedup for re-indexing when only a few files change.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:
    from semantiscan.adapters.embedding import EmbeddingAdapter
    from semantiscan.adapters.storage import StorageAdapter

from semantiscan.data_models import Chunk
from semantiscan.models.indexing import ChangeSet, IndexState

from .state import IndexStateManager

logger = logging.getLogger(__name__)


@dataclass
class IncrementalIndexResult:
    """Result of an incremental indexing operation."""

    collection: str
    root_path: str
    success: bool

    # File counts
    files_indexed: int = 0
    files_skipped: int = 0
    files_deleted: int = 0
    files_failed: int = 0

    # Chunk counts
    chunks_added: int = 0
    chunks_deleted: int = 0

    # Timing
    duration_seconds: float = 0.0

    # Details
    failed_files: List[str] = field(default_factory=list)
    error_message: Optional[str] = None

    def summary(self) -> str:
        """Human-readable summary."""
        if not self.success:
            return f"Failed: {self.error_message or 'Unknown error'}"

        return (
            f"Indexed {self.files_indexed} files, "
            f"skipped {self.files_skipped} unchanged, "
            f"deleted {self.files_deleted}, "
            f"failed {self.files_failed}. "
            f"Added {self.chunks_added} chunks, deleted {self.chunks_deleted}. "
            f"Took {self.duration_seconds:.2f}s"
        )


# Type alias for chunking function
ChunkingFunction = Callable[[Path], List[Chunk]]


class IncrementalIndexer:
    """
    Incremental indexing orchestrator.

    Manages the full workflow of detecting changes and only
    processing files that need updating.

    Usage:
        indexer = IncrementalIndexer(
            state_manager=IndexStateManager(state_dir),
            embedding_adapter=embedding,
            storage_adapter=storage,
            chunking_fn=chunker.chunk_file,
        )

        result = await indexer.index(
            collection="myproject",
            root_path=Path("/path/to/project"),
            file_patterns=["**/*.py", "**/*.js"],
        )

        print(result.summary())
    """

    def __init__(
        self,
        state_manager: IndexStateManager,
        embedding_adapter: "EmbeddingAdapter",
        storage_adapter: "StorageAdapter",
        chunking_fn: ChunkingFunction,
        batch_size: int = 50,
    ):
        """
        Initialize incremental indexer.

        Args:
            state_manager: State manager for tracking indexed files
            embedding_adapter: Adapter for generating embeddings
            storage_adapter: Adapter for vector storage
            chunking_fn: Function to chunk a file -> List[Chunk]
            batch_size: Number of chunks to process per batch
        """
        self.state_manager = state_manager
        self.embedding = embedding_adapter
        self.storage = storage_adapter
        self.chunking_fn = chunking_fn
        self.batch_size = batch_size

    async def index(
        self,
        collection: str,
        root_path: Path,
        file_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
        force_full: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> IncrementalIndexResult:
        """
        Perform incremental indexing.

        Args:
            collection: Collection name
            root_path: Root directory to index
            file_patterns: Glob patterns for files to include (e.g., ["**/*.py"])
            exclude_patterns: Glob patterns to exclude
            force_full: Force full re-index (ignore state)
            progress_callback: Optional callback(current, total, message)

        Returns:
            IncrementalIndexResult with statistics
        """
        start_time = time.time()
        result = IncrementalIndexResult(
            collection=collection,
            root_path=str(root_path),
            success=False,
        )

        try:
            # Step 1: Load or create state
            state = None if force_full else self.state_manager.load_state(collection)
            if state is None:
                state = self.state_manager.create_state(collection, str(root_path))

            # Step 2: Discover current files
            current_files = self._discover_files(root_path, file_patterns, exclude_patterns)
            logger.info(f"Discovered {len(current_files)} files")

            if progress_callback:
                progress_callback(0, len(current_files), "Detecting changes...")

            # Step 3: Detect changes
            changes = self.state_manager.detect_changes(state, current_files)

            total_work = len(changes.files_to_index) + len(changes.deleted_files)
            current_work = 0

            # Step 4: Process deletions first
            if changes.deleted_files:
                all_deleted_chunks = []
                for file_path in changes.deleted_files:
                    chunk_ids = self.state_manager.remove_file_state(state, file_path)
                    all_deleted_chunks.extend(chunk_ids)
                    result.files_deleted += 1
                    current_work += 1

                    if progress_callback:
                        progress_callback(current_work, total_work, f"Removed {file_path.name}")

                # Delete chunks from storage
                if all_deleted_chunks:
                    try:
                        await self.storage.delete_async(collection, all_deleted_chunks)
                        result.chunks_deleted += len(all_deleted_chunks)
                    except Exception as e:
                        logger.error(f"Failed to delete chunks: {e}")

            # Step 5: Process new and modified files
            pending_chunks: List[Chunk] = []

            for file_path in changes.files_to_index:
                current_work += 1

                if progress_callback:
                    progress_callback(current_work, total_work, f"Processing {file_path.name}")

                try:
                    # If modified, remove old chunks first
                    if file_path in changes.modified_files:
                        old_chunk_ids = self.state_manager.get_file_chunks(state, file_path)
                        if old_chunk_ids:
                            await self.storage.delete_async(collection, old_chunk_ids)
                            result.chunks_deleted += len(old_chunk_ids)

                    # Chunk the file
                    chunks = self.chunking_fn(file_path)

                    if not chunks:
                        logger.debug(f"No chunks from {file_path}")
                        continue

                    pending_chunks.extend(chunks)

                    # Update state
                    self.state_manager.update_file_state(state, file_path, [c.id for c in chunks])
                    result.files_indexed += 1

                    # Process batch if large enough
                    if len(pending_chunks) >= self.batch_size:
                        await self._process_batch(collection, pending_chunks)
                        result.chunks_added += len(pending_chunks)
                        pending_chunks = []

                except Exception as e:
                    logger.error(f"Failed to index {file_path}: {e}")
                    result.files_failed += 1
                    result.failed_files.append(str(file_path))

            # Process remaining chunks
            if pending_chunks:
                await self._process_batch(collection, pending_chunks)
                result.chunks_added += len(pending_chunks)

            # Step 6: Update statistics
            result.files_skipped = len(changes.unchanged_files)

            # Step 7: Save state
            self.state_manager.save_state(state)

            result.success = True
            result.duration_seconds = time.time() - start_time

            logger.info(f"Incremental index complete: {result.summary()}")

        except Exception as e:
            logger.error(f"Incremental indexing failed: {e}")
            result.error_message = str(e)
            result.duration_seconds = time.time() - start_time

        return result

    def index_sync(
        self,
        collection: str,
        root_path: Path,
        file_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
        force_full: bool = False,
    ) -> IncrementalIndexResult:
        """
        Synchronous version of index().

        Note: This is less efficient than async for I/O-bound operations.
        """
        start_time = time.time()
        result = IncrementalIndexResult(
            collection=collection,
            root_path=str(root_path),
            success=False,
        )

        try:
            state = None if force_full else self.state_manager.load_state(collection)
            if state is None:
                state = self.state_manager.create_state(collection, str(root_path))

            current_files = self._discover_files(root_path, file_patterns, exclude_patterns)

            changes = self.state_manager.detect_changes(state, current_files)

            # Process deletions
            if changes.deleted_files:
                all_deleted_chunks = []
                for file_path in changes.deleted_files:
                    chunk_ids = self.state_manager.remove_file_state(state, file_path)
                    all_deleted_chunks.extend(chunk_ids)
                    result.files_deleted += 1

                if all_deleted_chunks:
                    self.storage.delete(collection, all_deleted_chunks)
                    result.chunks_deleted += len(all_deleted_chunks)

            # Process files
            pending_chunks: List[Chunk] = []

            for file_path in changes.files_to_index:
                try:
                    if file_path in changes.modified_files:
                        old_chunk_ids = self.state_manager.get_file_chunks(state, file_path)
                        if old_chunk_ids:
                            self.storage.delete(collection, old_chunk_ids)
                            result.chunks_deleted += len(old_chunk_ids)

                    chunks = self.chunking_fn(file_path)

                    if not chunks:
                        continue

                    pending_chunks.extend(chunks)
                    self.state_manager.update_file_state(state, file_path, [c.id for c in chunks])
                    result.files_indexed += 1

                    if len(pending_chunks) >= self.batch_size:
                        self._process_batch_sync(collection, pending_chunks)
                        result.chunks_added += len(pending_chunks)
                        pending_chunks = []

                except Exception as e:
                    logger.error(f"Failed to index {file_path}: {e}")
                    result.files_failed += 1
                    result.failed_files.append(str(file_path))

            if pending_chunks:
                self._process_batch_sync(collection, pending_chunks)
                result.chunks_added += len(pending_chunks)

            result.files_skipped = len(changes.unchanged_files)
            self.state_manager.save_state(state)

            result.success = True
            result.duration_seconds = time.time() - start_time

        except Exception as e:
            logger.error(f"Incremental indexing failed: {e}")
            result.error_message = str(e)
            result.duration_seconds = time.time() - start_time

        return result

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _discover_files(
        self,
        root_path: Path,
        include_patterns: Optional[List[str]],
        exclude_patterns: Optional[List[str]],
    ) -> List[Path]:
        """Discover files matching patterns."""
        root_path = Path(root_path).resolve()

        if not root_path.exists():
            logger.error(f"Root path does not exist: {root_path}")
            return []

        # Default patterns
        if not include_patterns:
            include_patterns = ["**/*"]

        default_excludes = [
            "**/__pycache__/**",
            "**/.git/**",
            "**/node_modules/**",
            "**/.venv/**",
            "**/venv/**",
            "**/.mypy_cache/**",
            "**/.pytest_cache/**",
            "**/dist/**",
            "**/build/**",
            "**/*.pyc",
            "**/*.pyo",
        ]

        if exclude_patterns:
            exclude_patterns = list(exclude_patterns) + default_excludes
        else:
            exclude_patterns = default_excludes

        files = []

        for pattern in include_patterns:
            for path in root_path.glob(pattern):
                if not path.is_file():
                    continue

                # Check excludes
                path_str = str(path)
                excluded = False

                for exclude in exclude_patterns:
                    # Handle extension patterns: **/*.ext or *.ext
                    if exclude.startswith("**/*.") or exclude.startswith("*."):
                        # Extract extension (e.g., "**/*.md" -> ".md", "*.py" -> ".py")
                        ext = exclude.rsplit("*", 1)[-1] if "*" in exclude else ""
                        if ext and path.suffix == ext:
                            excluded = True
                            break
                    # Handle directory patterns: **/dirname/** or dirname/**
                    elif "**" in exclude:
                        check = exclude.replace("**", "").replace("/", "").replace("\\", "")
                        if check and check in path_str:
                            excluded = True
                            break

                if not excluded:
                    files.append(path)

        return sorted(set(files))

    async def _process_batch(
        self,
        collection: str,
        chunks: List[Chunk],
    ) -> None:
        """Process a batch of chunks: embed and store."""
        if not chunks:
            return

        # Generate embeddings
        texts = [c.content for c in chunks]

        try:
            embeddings = await self.embedding.generate_embeddings_async(texts)
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise

        # Prepare for storage
        documents = []
        for chunk, embedding in zip(chunks, embeddings):
            documents.append(
                {
                    "id": chunk.id,
                    "document": chunk.content,
                    "embedding": embedding,
                    "metadata": chunk.metadata,
                }
            )

        # Store
        try:
            await self.storage.add_async(collection, documents)
        except Exception as e:
            logger.error(f"Failed to store chunks: {e}")
            raise

    def _process_batch_sync(
        self,
        collection: str,
        chunks: List[Chunk],
    ) -> None:
        """Synchronous version of _process_batch."""
        if not chunks:
            return

        texts = [c.content for c in chunks]
        embeddings = self.embedding.generate_embeddings(texts)

        documents = []
        for chunk, embedding in zip(chunks, embeddings):
            documents.append(
                {
                    "id": chunk.id,
                    "document": chunk.content,
                    "embedding": embedding,
                    "metadata": chunk.metadata,
                }
            )

        self.storage.add(collection, documents)
