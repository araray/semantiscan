# semantiscan/core/git/state.py
"""
Ingestion state tracking for incremental mode.

Provides persistent state management for tracking which commits
have been ingested, enabling efficient incremental updates.

Phase 8 Implementation - UNIFIED_IMPLEMENTATION_PLAN.md Section 10
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class IngestionRecord:
    """
    Record of a single ingestion run.

    Attributes:
        commit_sha: The commit hash that was ingested.
        ingested_at: When this ingestion occurred.
        files_processed: Number of files processed.
        chunks_created: Number of chunks created.
        mode: Ingestion mode used.
        duration_seconds: How long ingestion took.
        errors: List of error messages if any.
    """

    commit_sha: str
    ingested_at: datetime
    files_processed: int = 0
    chunks_created: int = 0
    mode: str = "snapshot"
    duration_seconds: float = 0.0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "commit_sha": self.commit_sha,
            "ingested_at": self.ingested_at.isoformat(),
            "files_processed": self.files_processed,
            "chunks_created": self.chunks_created,
            "mode": self.mode,
            "duration_seconds": self.duration_seconds,
            "errors": self.errors,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IngestionRecord":
        """Create from dictionary."""
        ingested_at = data.get("ingested_at")
        if isinstance(ingested_at, str):
            ingested_at = datetime.fromisoformat(ingested_at)
        elif ingested_at is None:
            ingested_at = datetime.now(tz=timezone.utc)

        return cls(
            commit_sha=data.get("commit_sha", ""),
            ingested_at=ingested_at,
            files_processed=data.get("files_processed", 0),
            chunks_created=data.get("chunks_created", 0),
            mode=data.get("mode", "snapshot"),
            duration_seconds=data.get("duration_seconds", 0.0),
            errors=data.get("errors", []),
        )


@dataclass
class IngestionState:
    """
    Complete ingestion state for a repository.

    Tracks the full history of ingestion runs, enabling
    incremental mode to know where to resume from.

    Attributes:
        repo_path: Absolute path to the repository.
        repo_name: Name of the repository.
        last_commit_sha: The most recently ingested commit.
        last_ingestion_at: When the last ingestion occurred.
        total_files_indexed: Cumulative files indexed.
        total_chunks_indexed: Cumulative chunks indexed.
        ingestion_history: List of ingestion records.
        collection_name: Vector store collection used.
        created_at: When state was first created.
        version: State format version.
    """

    repo_path: str
    repo_name: str = ""
    last_commit_sha: Optional[str] = None
    last_ingestion_at: Optional[datetime] = None
    total_files_indexed: int = 0
    total_chunks_indexed: int = 0
    ingestion_history: List[IngestionRecord] = field(default_factory=list)
    collection_name: str = "default"
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    version: int = 1

    @property
    def has_previous_ingestion(self) -> bool:
        """Check if there's a previous ingestion to continue from."""
        return self.last_commit_sha is not None

    @property
    def last_record(self) -> Optional[IngestionRecord]:
        """Get the most recent ingestion record."""
        if self.ingestion_history:
            return self.ingestion_history[-1]
        return None

    def add_ingestion_record(self, record: IngestionRecord) -> None:
        """
        Add a new ingestion record and update state.

        Args:
            record: The IngestionRecord to add.
        """
        self.ingestion_history.append(record)
        self.last_commit_sha = record.commit_sha
        self.last_ingestion_at = record.ingested_at
        self.total_files_indexed += record.files_processed
        self.total_chunks_indexed += record.chunks_created

        # Keep only last 100 records to avoid unbounded growth
        if len(self.ingestion_history) > 100:
            self.ingestion_history = self.ingestion_history[-100:]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "repo_path": self.repo_path,
            "repo_name": self.repo_name,
            "last_commit_sha": self.last_commit_sha,
            "last_ingestion_at": (
                self.last_ingestion_at.isoformat() if self.last_ingestion_at else None
            ),
            "total_files_indexed": self.total_files_indexed,
            "total_chunks_indexed": self.total_chunks_indexed,
            "ingestion_history": [r.to_dict() for r in self.ingestion_history],
            "collection_name": self.collection_name,
            "created_at": self.created_at.isoformat(),
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IngestionState":
        """Create from dictionary."""
        last_ingestion_at = data.get("last_ingestion_at")
        if isinstance(last_ingestion_at, str):
            last_ingestion_at = datetime.fromisoformat(last_ingestion_at)

        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        elif created_at is None:
            created_at = datetime.now(tz=timezone.utc)

        history = [IngestionRecord.from_dict(r) for r in data.get("ingestion_history", [])]

        return cls(
            repo_path=data.get("repo_path", ""),
            repo_name=data.get("repo_name", ""),
            last_commit_sha=data.get("last_commit_sha"),
            last_ingestion_at=last_ingestion_at,
            total_files_indexed=data.get("total_files_indexed", 0),
            total_chunks_indexed=data.get("total_chunks_indexed", 0),
            ingestion_history=history,
            collection_name=data.get("collection_name", "default"),
            created_at=created_at,
            version=data.get("version", 1),
        )


class StateStore:
    """
    Persistent storage for ingestion state.

    Stores state in JSON files, one per repository.

    Usage:
        store = StateStore(state_dir="~/.local/share/semantiscan/state")

        # Load existing state
        state = store.load_state("/path/to/repo")

        # Update and save
        state.add_ingestion_record(record)
        store.save_state(state)
    """

    def __init__(self, state_dir: str = "~/.local/share/semantiscan/state"):
        """
        Initialize the state store.

        Args:
            state_dir: Directory for state files.
        """
        self.state_dir = Path(state_dir).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _get_state_file_path(self, repo_path: str) -> Path:
        """
        Get the state file path for a repository.

        Uses a hash of the repo path to create a unique filename.
        """
        import hashlib

        # Create a hash of the repo path for the filename
        path_hash = hashlib.sha256(repo_path.encode()).hexdigest()[:16]

        # Also include a sanitized version of repo name for readability
        repo_name = Path(repo_path).name
        safe_name = "".join(c for c in repo_name if c.isalnum() or c in "-_")[:32]

        return self.state_dir / f"{safe_name}_{path_hash}.json"

    def load_state(self, repo_path: str) -> Optional[IngestionState]:
        """
        Load state for a repository.

        Args:
            repo_path: Path to the repository.

        Returns:
            IngestionState if found, None otherwise.
        """
        state_file = self._get_state_file_path(repo_path)

        if not state_file.exists():
            logger.debug(f"No state file found at {state_file}")
            return None

        try:
            with open(state_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            state = IngestionState.from_dict(data)
            logger.debug(f"Loaded state for {repo_path}: last_commit={state.last_commit_sha}")
            return state

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse state file {state_file}: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to load state from {state_file}: {e}")
            return None

    def save_state(self, state: IngestionState) -> bool:
        """
        Save state for a repository.

        Args:
            state: The IngestionState to save.

        Returns:
            True if saved successfully, False otherwise.
        """
        state_file = self._get_state_file_path(state.repo_path)

        try:
            # Write to temp file first, then rename for atomicity
            temp_file = state_file.with_suffix(".tmp")

            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(state.to_dict(), f, indent=2)

            temp_file.rename(state_file)

            logger.debug(f"Saved state to {state_file}")
            return True

        except Exception as e:
            logger.error(f"Failed to save state to {state_file}: {e}")
            return False

    def delete_state(self, repo_path: str) -> bool:
        """
        Delete state for a repository.

        Args:
            repo_path: Path to the repository.

        Returns:
            True if deleted, False otherwise.
        """
        state_file = self._get_state_file_path(repo_path)

        if not state_file.exists():
            return True

        try:
            state_file.unlink()
            logger.debug(f"Deleted state file {state_file}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete state file {state_file}: {e}")
            return False

    def list_states(self) -> List[IngestionState]:
        """
        List all stored states.

        Returns:
            List of all IngestionState objects.
        """
        states = []

        for state_file in self.state_dir.glob("*.json"):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                states.append(IngestionState.from_dict(data))
            except Exception as e:
                logger.warning(f"Failed to load state from {state_file}: {e}")

        return states

    def get_or_create_state(
        self,
        repo_path: str,
        repo_name: Optional[str] = None,
        collection_name: str = "default",
    ) -> IngestionState:
        """
        Get existing state or create new one.

        Args:
            repo_path: Path to the repository.
            repo_name: Name of the repository.
            collection_name: Vector store collection name.

        Returns:
            Existing or new IngestionState.
        """
        state = self.load_state(repo_path)

        if state is None:
            state = IngestionState(
                repo_path=repo_path,
                repo_name=repo_name or Path(repo_path).name,
                collection_name=collection_name,
            )
            logger.debug(f"Created new state for {repo_path}")

        return state


def create_ingestion_record(
    commit_sha: str,
    files_processed: int,
    chunks_created: int,
    mode: str,
    duration_seconds: float,
    errors: Optional[List[str]] = None,
) -> IngestionRecord:
    """
    Convenience function to create an ingestion record.

    Args:
        commit_sha: The commit that was ingested.
        files_processed: Number of files processed.
        chunks_created: Number of chunks created.
        mode: Ingestion mode used.
        duration_seconds: How long ingestion took.
        errors: Optional list of error messages.

    Returns:
        New IngestionRecord instance.
    """
    return IngestionRecord(
        commit_sha=commit_sha,
        ingested_at=datetime.now(tz=timezone.utc),
        files_processed=files_processed,
        chunks_created=chunks_created,
        mode=mode,
        duration_seconds=duration_seconds,
        errors=errors or [],
    )
