# semantiscan/models/indexing.py
"""
Indexing state data models for Phase 5 incremental indexing.

Provides data structures for tracking file states and detecting
changes for efficient re-indexing operations.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


@dataclass
class FileState:
    """
    State of an indexed file for change detection.

    Tracks all information needed to determine if a file
    needs re-indexing.

    Attributes:
        path: Absolute file path
        content_hash: Hash of file content (xxhash or sha256)
        size_bytes: File size in bytes
        modified_at: File modification timestamp (ISO format)
        indexed_at: When this file was last indexed (ISO format)
        chunk_count: Number of chunks created from this file
        chunk_ids: IDs of all chunks from this file
    """

    path: str
    content_hash: str
    size_bytes: int
    modified_at: str
    indexed_at: str
    chunk_count: int
    chunk_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FileState":
        """Create from dictionary."""
        return cls(
            path=data["path"],
            content_hash=data["content_hash"],
            size_bytes=data["size_bytes"],
            modified_at=data["modified_at"],
            indexed_at=data["indexed_at"],
            chunk_count=data["chunk_count"],
            chunk_ids=data.get("chunk_ids", []),
        )

    @property
    def path_obj(self) -> Path:
        """Get path as Path object."""
        return Path(self.path)

    def is_current(self, file_path: Path) -> bool:
        """
        Check if the file on disk matches this state.

        Does a quick check based on size, then hash if needed.

        Args:
            file_path: Path to check

        Returns:
            True if file appears unchanged
        """
        try:
            stat = file_path.stat()

            # Quick size check
            if stat.st_size != self.size_bytes:
                return False

            # Modification time check (cheap but can have false positives)
            # We use this as a hint, not definitive
            mtime_str = datetime.fromtimestamp(stat.st_mtime).isoformat()
            if mtime_str == self.modified_at:
                return True

            # If size matches but mtime differs, need hash check
            # This is done by the caller with compute_hash
            return False

        except (OSError, IOError):
            return False


@dataclass
class IndexState:
    """
    Complete indexing state for a collection.

    Tracks all indexed files and aggregate statistics
    for a single collection/project.

    Attributes:
        collection: Collection name
        root_path: Root path that was indexed
        last_indexed: When last indexing completed (ISO format)
        file_count: Number of indexed files
        chunk_count: Total chunks across all files
        files: Map of file path to FileState
        version: State format version for migrations
        config_hash: Hash of chunking config (to detect config changes)
    """

    collection: str
    root_path: str
    last_indexed: str
    file_count: int
    chunk_count: int
    files: Dict[str, FileState] = field(default_factory=dict)
    version: int = 1
    config_hash: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "collection": self.collection,
            "root_path": self.root_path,
            "last_indexed": self.last_indexed,
            "file_count": self.file_count,
            "chunk_count": self.chunk_count,
            "files": {path: f.to_dict() for path, f in self.files.items()},
            "version": self.version,
            "config_hash": self.config_hash,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IndexState":
        """Create from dictionary."""
        files = {}
        for path, file_dict in data.get("files", {}).items():
            files[path] = FileState.from_dict(file_dict)

        return cls(
            collection=data["collection"],
            root_path=data["root_path"],
            last_indexed=data["last_indexed"],
            file_count=data.get("file_count", 0),
            chunk_count=data.get("chunk_count", 0),
            files=files,
            version=data.get("version", 1),
            config_hash=data.get("config_hash"),
        )

    def update_counts(self) -> None:
        """Recalculate aggregate counts from files."""
        self.file_count = len(self.files)
        self.chunk_count = sum(f.chunk_count for f in self.files.values())

    def get_all_chunk_ids(self) -> Set[str]:
        """Get set of all chunk IDs in this index."""
        ids = set()
        for file_state in self.files.values():
            ids.update(file_state.chunk_ids)
        return ids

    def get_files_by_extension(self, extension: str) -> List[FileState]:
        """Get all files with given extension."""
        return [f for f in self.files.values() if f.path.endswith(extension)]


@dataclass
class ChangeSet:
    """
    Detected changes between index state and current filesystem.

    Used to plan incremental re-indexing operations.

    Attributes:
        new_files: Files that need to be indexed (not in state)
        modified_files: Files that changed since last index
        deleted_files: Files that were indexed but no longer exist
        unchanged_files: Files that haven't changed
    """

    new_files: List[Path] = field(default_factory=list)
    modified_files: List[Path] = field(default_factory=list)
    deleted_files: List[Path] = field(default_factory=list)
    unchanged_files: List[Path] = field(default_factory=list)

    @property
    def files_to_index(self) -> List[Path]:
        """Files that need (re-)indexing."""
        return self.new_files + self.modified_files

    @property
    def has_changes(self) -> bool:
        """Whether there are any changes to process."""
        return bool(self.new_files or self.modified_files or self.deleted_files)

    @property
    def total_files(self) -> int:
        """Total files across all categories."""
        return (
            len(self.new_files)
            + len(self.modified_files)
            + len(self.deleted_files)
            + len(self.unchanged_files)
        )

    def summary(self) -> str:
        """Human-readable summary of changes."""
        parts = []
        if self.new_files:
            parts.append(f"{len(self.new_files)} new")
        if self.modified_files:
            parts.append(f"{len(self.modified_files)} modified")
        if self.deleted_files:
            parts.append(f"{len(self.deleted_files)} deleted")
        if self.unchanged_files:
            parts.append(f"{len(self.unchanged_files)} unchanged")

        if not parts:
            return "No files found"

        return ", ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "new_files": [str(p) for p in self.new_files],
            "modified_files": [str(p) for p in self.modified_files],
            "deleted_files": [str(p) for p in self.deleted_files],
            "unchanged_files": [str(p) for p in self.unchanged_files],
        }
