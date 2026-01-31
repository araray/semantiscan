# semantiscan/core/git/__init__.py
"""
Git-aware ingestion for semantiscan.

This module provides Git integration for semantiscan, enabling:
- Multiple ingestion modes (snapshot, incremental, historical, historical_delta)
- Commit metadata attached to code chunks
- Line-level blame attribution
- Incremental state tracking for efficient updates

Phase 8 Implementation - UNIFIED_IMPLEMENTATION_PLAN.md Section 10

Usage:
    from semantiscan.core.git import (
        GitIngestor,
        IngestionMode,
        GitContext,
        GitCommit,
        BlameLine,
    )

    # Create an ingestor
    ingestor = GitIngestor(
        repo_path="/path/to/repo",
        mode=IngestionMode.INCREMENTAL,
    )

    # Ingest files with git context
    async for file_to_ingest in ingestor.ingest():
        content = file_to_ingest.content
        context = file_to_ingest.git_context
        # Process...
"""

# Modes
# Blame provider
from .blame import (
    GitBlameError,
    GitBlameProvider,
    get_blame_for_chunk,
)

# Context models
from .context import (
    BlameLine,
    FileToIngest,
    GitCommit,
    GitContext,
)

# Legacy extractor functions (for backward compatibility)
from .extractor import (
    GitExtractorError,
    checkout_ref,
    get_changed_files,
    get_commit_details,
    get_commit_history,
    get_current_commit_hash,
    is_git_repository,
    resolve_ref_to_commit,
)

# Main ingestor
from .ingestor import (
    GitIngestor,
    GitIngestorError,
    create_git_ingestor,
)
from .modes import (
    DEFAULT_INGESTION_MODE,
    IngestionMode,
    validate_mode_for_operation,
)

# State management
from .state import (
    IngestionRecord,
    IngestionState,
    StateStore,
    create_ingestion_record,
)

__all__ = [
    # Modes
    "IngestionMode",
    "DEFAULT_INGESTION_MODE",
    "validate_mode_for_operation",
    # Context
    "BlameLine",
    "GitCommit",
    "GitContext",
    "FileToIngest",
    # Blame
    "GitBlameProvider",
    "GitBlameError",
    "get_blame_for_chunk",
    # State
    "IngestionRecord",
    "IngestionState",
    "StateStore",
    "create_ingestion_record",
    # Ingestor
    "GitIngestor",
    "GitIngestorError",
    "create_git_ingestor",
    # Extractor (legacy)
    "GitExtractorError",
    "is_git_repository",
    "get_commit_details",
    "get_commit_history",
    "get_changed_files",
    "resolve_ref_to_commit",
    "checkout_ref",
    "get_current_commit_hash",
]

# Version for this module
__version__ = "0.12.0"
