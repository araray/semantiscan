# semantiscan/indexing/__init__.py
"""
Indexing pipeline package.

Provides:
    - ``IndexManager`` — orchestrates file discovery → chunking → embedding → storage
    - ``GitIgnoreFilter`` — git-aware file discovery with .gitignore support

References:
    - SEMANTISCAN_SPECIFICATION.md Section 15 (Indexing & Incremental Updates)
"""

from .exact import (
    ExactIndexChunk,
    ExactIndexGeneration,
    ExactIndexReceipt,
    index_exact_generation,
    verify_exact_generation,
)
from .gitignore import GitIgnoreFilter
from .manager import IndexManager
from .passages import SourcePassage

__all__ = [
    "ExactIndexChunk",
    "ExactIndexGeneration",
    "ExactIndexReceipt",
    "GitIgnoreFilter",
    "IndexManager",
    "SourcePassage",
    "index_exact_generation",
    "verify_exact_generation",
]
