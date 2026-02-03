# semantiscan/core/indexing/__init__.py
"""
Incremental indexing system for Phase 5.

This module provides:
- IndexStateManager: Track which files have been indexed
- Change detection: Identify new, modified, and deleted files
- Efficient re-indexing: Skip unchanged files

Usage:
    from semantiscan.core.indexing import IndexStateManager

    manager = IndexStateManager(state_dir="~/.local/share/semantiscan/index_state")

    # Load or create state for a collection
    state = manager.load_state("myproject")
    if state is None:
        state = manager.create_state("myproject", "/path/to/project")

    # Detect changes
    current_files = [Path(f) for f in discover_files()]
    changes = manager.detect_changes(state, current_files)

    # Index only changed files
    for file_path in changes.files_to_index:
        chunks = chunk_and_embed(file_path)
        manager.update_file_state(state, file_path, [c.id for c in chunks])

    # Handle deletions
    for file_path in changes.deleted_files:
        chunk_ids = manager.remove_file_state(state, file_path)
        delete_from_storage(chunk_ids)

    # Save state
    manager.save_state(state)
"""

from .incremental import IncrementalIndexer
from .state import IndexStateManager

__all__ = [
    "IndexStateManager",
    "IncrementalIndexer",
]
