# semantiscan/models/__init__.py
"""
Data models for semantiscan.

Organized by domain:

Phase 1 (always available):
    queries.py     — RetrievalResult, RetrievalBatch, QueryResult
    collections.py — CollectionInfo, IndexStats

Legacy (available when full codebase present):
    chunks.py      — ProcessedChunk, ChunkMetadata, HierarchicalChunk
    indexing.py    — FileState, IndexState, ChangeSet
    retrieval.py   — legacy RetrievalResult, RetrievalBatch

The enhanced models in ``queries.py`` supersede the basic ones in
``retrieval.py``.  Both are exported for backward compatibility,
but new code should prefer the ``queries.py`` versions (aliased
here as ``EnhancedRetrievalResult`` / ``EnhancedRetrievalBatch``).
"""

from __future__ import annotations

from typing import List

# =========================================================================
# Phase 1 models — always available
# =========================================================================
from .collections import CollectionInfo, IndexStats
from .queries import QueryResult
from .queries import RetrievalBatch as EnhancedRetrievalBatch
from .queries import RetrievalResult as EnhancedRetrievalResult

__all__: List[str] = [
    # Phase 1 — Query models (enhanced)
    "EnhancedRetrievalResult",
    "EnhancedRetrievalBatch",
    "QueryResult",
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
    from .chunks import ChunkMetadata, HierarchicalChunk, ProcessedChunk

    __all__.extend(["ProcessedChunk", "ChunkMetadata", "HierarchicalChunk"])
except ImportError:
    pass

# Incremental indexing models
try:
    from .indexing import ChangeSet, FileState, IndexState

    __all__.extend(["FileState", "IndexState", "ChangeSet"])
except ImportError:
    pass

# Legacy retrieval models (backward compat — prefer Enhanced* variants)
try:
    from .retrieval import RetrievalBatch, RetrievalResult

    __all__.extend(["RetrievalResult", "RetrievalBatch"])
except ImportError:
    pass
