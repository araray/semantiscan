# semantiscan/models/collections.py
"""
Collection and indexing statistics models for semantiscan.

These models represent the state and statistics of vector collections
and indexing operations. They are used by:
- The `index` CLI command group (status, list)
- The `stats` CLI command
- The public API (collection_info, index_codebase return values)

References:
    - SEMANTISCAN_SPECIFICATION.md Appendix D (Data Models Reference)
    - SEMANTISCAN_SPECIFICATION.md Section 38 (index command)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class CollectionInfo:
    """Information about a vector store collection.

    Returned by the collection_info() API and used by the
    `index status` CLI command.

    Attributes:
        name: Collection name (unique identifier).
        count: Number of vectors/chunks in the collection.
        embedding_dimension: Dimension of stored embeddings.
        embedding_model: Name of the embedding model used (if available).
        embedding_model_provider: Provider of the embedding model (if available).
        metadata: Collection-level metadata (creation date,
                  description, source path, etc.)
        backend: Storage backend type ("chromadb" or "pgvector").
        created_at: When the collection was created (if available).
        updated_at: When the collection was last modified (if available).
    """

    name: str = ""
    count: int = 0
    embedding_dimension: int | None = None
    embedding_model: str | None = None
    embedding_model_provider: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    backend: str = "unknown"
    created_at: datetime | None = None
    updated_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary.

        Returns:
            Dict with all fields. Datetime values are ISO-formatted.
        """
        return {
            "name": self.name,
            "count": self.count,
            "embedding_dimension": self.embedding_dimension,
            "embedding_model": self.embedding_model,
            "embedding_model_provider": self.embedding_model_provider,
            "metadata": self.metadata,
            "backend": self.backend,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    @property
    def is_empty(self) -> bool:
        """Whether the collection has zero vectors."""
        return self.count == 0


@dataclass
class IndexStats:
    """Statistics from an indexing (ingestion) operation.

    Returned by the index_codebase() API and displayed by the
    `ingest` CLI command's progress output.

    Attributes:
        collection: Target collection name.
        files_found: Total files discovered by file walker.
        files_to_process: Files that need processing (after
                          incremental filtering).
        files_processed: Files successfully processed.
        files_skipped: Files skipped (unchanged, excluded, etc.)
        files_errored: Files that failed during processing.
        chunks_created: Total chunks generated across all files.
        chunks_embedded: Chunks successfully embedded and stored.
        duration_seconds: Total pipeline duration in seconds.
        mode: Ingestion mode used (snapshot, incremental, etc.)
        errors: List of error messages for failed files.
        warnings: List of warning messages (non-fatal issues).
    """

    collection: str = ""
    files_found: int = 0
    files_to_process: int = 0
    files_processed: int = 0
    files_skipped: int = 0
    files_errored: int = 0
    chunks_created: int = 0
    chunks_embedded: int = 0
    duration_seconds: float = 0.0
    mode: str = "snapshot"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary.

        Returns:
            Dict with all fields.
        """
        return {
            "collection": self.collection,
            "files_found": self.files_found,
            "files_to_process": self.files_to_process,
            "files_processed": self.files_processed,
            "files_skipped": self.files_skipped,
            "files_errored": self.files_errored,
            "chunks_created": self.chunks_created,
            "chunks_embedded": self.chunks_embedded,
            "duration_seconds": self.duration_seconds,
            "mode": self.mode,
            "errors": self.errors,
            "warnings": self.warnings,
        }

    @property
    def success_rate(self) -> float:
        """Percentage of files processed successfully.

        Returns:
            Float between 0.0 and 100.0. Returns 100.0 if no
            files needed processing.
        """
        if self.files_to_process == 0:
            return 100.0
        return (self.files_processed / self.files_to_process) * 100.0

    @property
    def has_errors(self) -> bool:
        """Whether any errors occurred during indexing."""
        return len(self.errors) > 0 or self.files_errored > 0

    @property
    def summary(self) -> str:
        """One-line summary of the indexing operation.

        Returns:
            Human-readable summary string.
        """
        return (
            f"Indexed {self.files_processed}/{self.files_to_process} files "
            f"({self.chunks_created} chunks) into '{self.collection}' "
            f"in {self.duration_seconds:.1f}s"
        )
