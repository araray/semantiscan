# semantiscan/core/indexing/state.py
"""
Incremental indexing state management.

Tracks which files have been indexed and when, enabling:
- Skip unchanged files on re-index
- Detect new/modified/deleted files
- Resume interrupted indexing

State is stored as JSON files with file hashes for efficient
change detection.
"""

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from semantiscan.models.indexing import ChangeSet, FileState, IndexState

logger = logging.getLogger(__name__)

# Try to use xxhash for faster hashing if available
XXHASH_AVAILABLE = False
try:
    import xxhash

    XXHASH_AVAILABLE = True
except ImportError:
    xxhash = None
    logger.debug("xxhash not available, using sha256 for file hashing")


class IndexStateManager:
    """
    Manages incremental indexing state for collections.

    Tracks file hashes, modification times, and chunk IDs to enable
    efficient re-indexing that only processes changed files.

    State is persisted to JSON files, one per collection.

    Usage:
        manager = IndexStateManager(state_dir="~/.local/share/semantiscan/index_state")

        # Load existing state or create new
        state = manager.load_state("myproject")
        if state is None:
            state = manager.create_state("myproject", "/path/to/project")

        # Detect what needs indexing
        changes = manager.detect_changes(state, current_files)

        # After indexing files
        manager.update_file_state(state, file_path, chunk_ids)

        # Save state
        manager.save_state(state)
    """

    def __init__(self, state_dir: str):
        """
        Initialize state manager.

        Args:
            state_dir: Directory to store state files
        """
        self.state_dir = Path(state_dir).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)

        # Cache loaded states
        self._states: Dict[str, IndexState] = {}

    # -------------------------------------------------------------------------
    # State File Management
    # -------------------------------------------------------------------------

    def _get_state_file(self, collection: str) -> Path:
        """Get path to state file for a collection."""
        # Sanitize collection name for filename
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in collection)
        return self.state_dir / f"{safe_name}.json"

    def load_state(self, collection: str) -> Optional[IndexState]:
        """
        Load state for a collection from disk.

        Args:
            collection: Collection name

        Returns:
            IndexState if exists, None otherwise
        """
        # Check cache first
        if collection in self._states:
            return self._states[collection]

        state_file = self._get_state_file(collection)

        if not state_file.exists():
            logger.debug(f"No state file for collection: {collection}")
            return None

        try:
            with open(state_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            state = IndexState.from_dict(data)
            self._states[collection] = state

            logger.info(
                f"Loaded state for {collection}: "
                f"{state.file_count} files, {state.chunk_count} chunks"
            )
            return state

        except Exception as e:
            logger.error(f"Failed to load state for {collection}: {e}")
            return None

    def save_state(self, state: IndexState) -> bool:
        """
        Save state for a collection to disk.

        Args:
            state: IndexState to save

        Returns:
            True if saved successfully
        """
        state_file = self._get_state_file(state.collection)

        # Update counts and timestamp
        state.update_counts()
        state.last_indexed = datetime.now(timezone.utc).isoformat()

        try:
            data = state.to_dict()

            # Write to temp file first, then rename (atomic)
            temp_file = state_file.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            temp_file.rename(state_file)

            # Update cache
            self._states[state.collection] = state

            logger.info(
                f"Saved state for {state.collection}: "
                f"{state.file_count} files, {state.chunk_count} chunks"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to save state for {state.collection}: {e}")
            return False

    def create_state(self, collection: str, root_path: str) -> IndexState:
        """
        Create a new empty state for a collection.

        Args:
            collection: Collection name
            root_path: Root path being indexed

        Returns:
            New IndexState
        """
        state = IndexState(
            collection=collection,
            root_path=str(Path(root_path).resolve()),
            last_indexed=datetime.now(timezone.utc).isoformat(),
            file_count=0,
            chunk_count=0,
            files={},
        )

        self._states[collection] = state
        logger.info(f"Created new state for collection: {collection}")
        return state

    def delete_state(self, collection: str) -> bool:
        """
        Delete state for a collection.

        Args:
            collection: Collection name

        Returns:
            True if deleted successfully
        """
        state_file = self._get_state_file(collection)

        try:
            if state_file.exists():
                state_file.unlink()

            self._states.pop(collection, None)
            logger.info(f"Deleted state for collection: {collection}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete state for {collection}: {e}")
            return False

    def list_collections(self) -> List[str]:
        """List all collections with saved state."""
        collections = []

        for state_file in self.state_dir.glob("*.json"):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                collections.append(data.get("collection", state_file.stem))
            except Exception:
                continue

        return sorted(collections)

    # -------------------------------------------------------------------------
    # File Hashing
    # -------------------------------------------------------------------------

    def compute_hash(self, file_path: Path) -> str:
        """
        Compute content hash for a file.

        Uses xxhash if available (faster), otherwise sha256.

        Args:
            file_path: Path to file

        Returns:
            Hex digest of file content, empty string on error
        """
        try:
            if XXHASH_AVAILABLE:
                hasher = xxhash.xxh64()
            else:
                hasher = hashlib.sha256()

            with open(file_path, "rb") as f:
                # Read in 64KB chunks
                for chunk in iter(lambda: f.read(65536), b""):
                    hasher.update(chunk)

            return hasher.hexdigest()

        except Exception as e:
            logger.warning(f"Failed to hash {file_path}: {e}")
            return ""

    # -------------------------------------------------------------------------
    # Change Detection
    # -------------------------------------------------------------------------

    def detect_changes(
        self,
        state: Optional[IndexState],
        current_files: List[Path],
    ) -> ChangeSet:
        """
        Detect file changes since last index.

        Compares current files against saved state to identify:
        - New files (not in state)
        - Modified files (hash changed)
        - Deleted files (in state but not on disk)
        - Unchanged files (same hash)

        Args:
            state: Previous index state (or None for fresh index)
            current_files: List of current files to check

        Returns:
            ChangeSet with categorized files
        """
        changes = ChangeSet()

        if state is None:
            # Everything is new
            changes.new_files = list(current_files)
            logger.info(f"Fresh index: {len(changes.new_files)} files to index")
            return changes

        current_paths = {str(f.resolve()) for f in current_files}
        previous_paths = set(state.files.keys())

        # New files (in current but not in state)
        for path_str in current_paths - previous_paths:
            changes.new_files.append(Path(path_str))

        # Deleted files (in state but not in current)
        for path_str in previous_paths - current_paths:
            changes.deleted_files.append(Path(path_str))

        # Check for modifications in common files
        for path_str in current_paths & previous_paths:
            path = Path(path_str)
            prev_state = state.files[path_str]

            # Quick check: size changed?
            try:
                current_stat = path.stat()

                if current_stat.st_size != prev_state.size_bytes:
                    changes.modified_files.append(path)
                    continue

                # If size matches, check modification time
                current_mtime = datetime.fromtimestamp(current_stat.st_mtime).isoformat()
                if current_mtime == prev_state.modified_at:
                    # Same size and mtime, assume unchanged
                    changes.unchanged_files.append(path)
                    continue

                # Size matches but mtime differs, need hash check
                current_hash = self.compute_hash(path)
                if current_hash and current_hash != prev_state.content_hash:
                    changes.modified_files.append(path)
                else:
                    changes.unchanged_files.append(path)

            except Exception as e:
                # If we can't stat the file, mark as modified to be safe
                logger.warning(f"Cannot stat {path}: {e}")
                changes.modified_files.append(path)

        logger.info(f"Change detection: {changes.summary()}")
        return changes

    # -------------------------------------------------------------------------
    # State Updates
    # -------------------------------------------------------------------------

    def update_file_state(
        self,
        state: IndexState,
        file_path: Path,
        chunk_ids: List[str],
    ) -> None:
        """
        Update state after indexing a file.

        Args:
            state: IndexState to update
            file_path: Path of indexed file
            chunk_ids: IDs of chunks created from this file
        """
        path_str = str(file_path.resolve())

        try:
            stat = file_path.stat()
            content_hash = self.compute_hash(file_path)

            state.files[path_str] = FileState(
                path=path_str,
                content_hash=content_hash,
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
                indexed_at=datetime.now(timezone.utc).isoformat(),
                chunk_count=len(chunk_ids),
                chunk_ids=list(chunk_ids),
            )

        except Exception as e:
            logger.error(f"Failed to update state for {file_path}: {e}")

    def remove_file_state(
        self,
        state: IndexState,
        file_path: Path,
    ) -> List[str]:
        """
        Remove file from state and return its chunk IDs.

        Use this when a file is deleted to get the chunk IDs
        that need to be removed from storage.

        Args:
            state: IndexState to update
            file_path: Path of deleted file

        Returns:
            List of chunk IDs to delete from storage
        """
        path_str = str(file_path.resolve())

        if path_str in state.files:
            chunk_ids = state.files[path_str].chunk_ids
            del state.files[path_str]
            logger.debug(f"Removed state for {file_path}: {len(chunk_ids)} chunks")
            return chunk_ids

        # Also try without resolve (in case paths don't match exactly)
        path_str_alt = str(file_path)
        if path_str_alt in state.files:
            chunk_ids = state.files[path_str_alt].chunk_ids
            del state.files[path_str_alt]
            return chunk_ids

        return []

    def get_file_chunks(
        self,
        state: IndexState,
        file_path: Path,
    ) -> List[str]:
        """
        Get chunk IDs for a file.

        Args:
            state: IndexState to query
            file_path: Path of file

        Returns:
            List of chunk IDs (empty if file not in state)
        """
        path_str = str(file_path.resolve())

        if path_str in state.files:
            return state.files[path_str].chunk_ids

        return []

    # -------------------------------------------------------------------------
    # Statistics
    # -------------------------------------------------------------------------

    def get_stats(self, collection: str) -> Dict[str, Any]:
        """
        Get statistics for a collection.

        Args:
            collection: Collection name

        Returns:
            Dict with statistics
        """
        state = self.load_state(collection)

        if not state:
            return {"exists": False}

        # Calculate some additional stats
        extensions: Dict[str, int] = {}
        for file_state in state.files.values():
            ext = Path(file_state.path).suffix.lower() or "(no extension)"
            extensions[ext] = extensions.get(ext, 0) + 1

        return {
            "exists": True,
            "collection": state.collection,
            "root_path": state.root_path,
            "last_indexed": state.last_indexed,
            "file_count": state.file_count,
            "chunk_count": state.chunk_count,
            "state_version": state.version,
            "extensions": extensions,
        }
