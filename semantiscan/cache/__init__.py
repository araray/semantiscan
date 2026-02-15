# semantiscan/cache/__init__.py
"""
Caching subsystem for semantiscan.

Provides:
    - ``EmbeddingCache`` — Content-addressable SQLite cache for embeddings (§63)
    - ``QueryCache`` — TTL-based in-memory LRU cache for query results (§64)

References:
    - SEMANTISCAN_SPECIFICATION.md §63, §64
"""

from .embedding_cache import EmbeddingCache
from .query_cache import QueryCache

__all__ = ["EmbeddingCache", "QueryCache"]
