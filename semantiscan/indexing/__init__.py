# semantiscan/indexing/__init__.py
"""
Indexing pipeline package.

Provides:
    - ``IndexManager`` — orchestrates file discovery → chunking → embedding → storage

References:
    - SEMANTISCAN_SPECIFICATION.md Section 15 (Indexing & Incremental Updates)
"""

from .manager import IndexManager

__all__ = ["IndexManager"]
