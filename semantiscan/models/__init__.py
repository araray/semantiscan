# semantiscan/models/__init__.py
"""
Data models for semantiscan.

Organized by domain:

Phase 1 (always available):
    chunks.py      — Chunk, ProcessedChunk, ChunkMetadata, HierarchicalChunk
    queries.py     — RetrievalResult, RetrievalBatch, QueryResult, RetrievedChunk
    collections.py — CollectionInfo, IndexStats

Legacy (available when full codebase present):
    indexing.py    — FileState, IndexState, ChangeSet

The enhanced models in ``queries.py`` supersede the basic ones in the
former ``retrieval.py`` (deleted in v0.32).  The ``Chunk`` and
``RetrievedChunk`` Pydantic models were moved here from
``data_models.py`` in v0.34.0 (IP-AUDIT-0024).
"""

from __future__ import annotations

# =========================================================================
# Phase 1 models — always available
# =========================================================================
from .collections import CollectionInfo, IndexStats
from .queries import QueryResult, RetrievedChunk
from .queries import RetrievalBatch as EnhancedRetrievalBatch
from .queries import RetrievalResult as EnhancedRetrievalResult

__all__: list[str] = [
    # Phase 1 — Query models (enhanced)
    "EnhancedRetrievalResult",
    "EnhancedRetrievalBatch",
    "QueryResult",
    "RetrievedChunk",
    # Phase 1 — Collection models
    "CollectionInfo",
    "IndexStats",
]

# =========================================================================
# Legacy models — available when full codebase is present
# Each block is independently guarded so a missing module doesn't
# prevent the rest from loading.
# =========================================================================

# Chunking models
try:
    from .chunks import Chunk, ChunkMetadata, ContentType, HierarchicalChunk, ProcessedChunk, RichChunk

    __all__.extend(["Chunk", "ProcessedChunk", "ChunkMetadata", "HierarchicalChunk",
                     "ContentType", "RichChunk"])
except ImportError:
    pass

# Incremental indexing models
try:
    from .indexing import ChangeSet, FileState, IndexState

    __all__.extend(["FileState", "IndexState", "ChangeSet"])
except ImportError:
    pass

# Legacy retrieval models removed in v0.32 (IP-AUDIT-0007, 0013).
# Use semantiscan.models.queries.RetrievalResult / RetrievalBatch instead.
