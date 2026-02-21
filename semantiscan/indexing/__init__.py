# semantiscan/indexing/__init__.py
"""
Indexing pipeline package.

Provides:
    - ``IndexManager`` — orchestrates file discovery → chunking → embedding → storage
    - ``GitIgnoreFilter`` — git-aware file discovery with .gitignore support

References:
    - SEMANTISCAN_SPECIFICATION.md Section 15 (Indexing & Incremental Updates)
"""

from .gitignore import GitIgnoreFilter
from .manager import IndexManager

__all__ = ["GitIgnoreFilter", "IndexManager"]
