# semantiscan/models/__init__.py
"""
Data models for semantiscan Phase 5.

This module provides the core data structures for:
- Tree-sitter based chunking (ProcessedChunk, ChunkMetadata)
- Advanced retrieval strategies (RetrievalResult)
- Incremental indexing state management

These models work alongside the existing Chunk and RetrievedChunk
models in data_models.py, providing more detailed metadata for
advanced features.
"""

from .chunks import ChunkMetadata, HierarchicalChunk, ProcessedChunk
from .indexing import ChangeSet, FileState, IndexState
from .retrieval import RetrievalBatch, RetrievalResult

__all__ = [
    # Chunking models
    "ProcessedChunk",
    "ChunkMetadata",
    "HierarchicalChunk",
    # Retrieval models
    "RetrievalResult",
    "RetrievalBatch",
    # Indexing models
    "FileState",
    "IndexState",
    "ChangeSet",
]
