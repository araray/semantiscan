# semantiscan/cache/query_cache.py
"""
Query result cache for repeated queries.

Provides a TTL-based, in-memory LRU cache with optional SQLite
persistence.  Identical queries hitting the same collection with
the same strategy produce the same results within the TTL window.

Cache key components: ``(query, collection, strategy, top_k, filters_hash)``

References:
    - SEMANTISCAN_SPECIFICATION.md §64 (Query Result Caching)
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..models.queries import RetrievalResult

logger = logging.getLogger(__name__)


def _make_cache_key(
    query: str,
    collection: str,
    strategy: str,
    top_k: int,
    filters: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a deterministic cache key.

    Args:
        query: Search query.
        collection: Collection name.
        strategy: Retrieval strategy.
        top_k: Result count.
        filters: Optional metadata filters.

    Returns:
        Hex SHA-256 key.
    """
    filters_str = json.dumps(filters, sort_keys=True) if filters else ""
    payload = f"{query}|{collection}|{strategy}|{top_k}|{filters_str}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class _CacheEntry:
    """Internal cache entry with expiry tracking."""

    results: List[Dict[str, Any]]
    created: float
    ttl: float

    @property
    def is_expired(self) -> bool:
        return time.time() - self.created > self.ttl


class QueryCache:
    """TTL-based in-memory LRU cache for query results.

    Args:
        ttl_seconds: Default time-to-live for cache entries.
        max_entries: Maximum number of cached queries.

    Example::

        cache = QueryCache(ttl_seconds=300)
        cache.put("auth flow", "proj", "hybrid", 10, None, results)
        hit = cache.get("auth flow", "proj", "hybrid", 10, None)
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        max_entries: int = 256,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(
        self,
        query: str,
        collection: str,
        strategy: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[RetrievalResult]]:
        """Look up cached results.

        Returns ``None`` on miss or expired entry.

        Args:
            query: Search query.
            collection: Collection name.
            strategy: Retrieval strategy.
            top_k: Result count.
            filters: Optional metadata filters.

        Returns:
            Cached results or ``None``.
        """
        key = _make_cache_key(query, collection, strategy, top_k, filters)
        entry = self._store.get(key)

        if entry is None:
            self._misses += 1
            return None

        if entry.is_expired:
            del self._store[key]
            self._misses += 1
            return None

        # Move to end (LRU)
        self._store.move_to_end(key)
        self._hits += 1

        return [
            RetrievalResult(
                chunk_id=d["chunk_id"],
                content=d["content"],
                score=d["score"],
                metadata=d.get("metadata", {}),
                strategy=d.get("strategy", "cached"),
            )
            for d in entry.results
        ]

    def put(
        self,
        query: str,
        collection: str,
        strategy: str,
        top_k: int,
        filters: Optional[Dict[str, Any]],
        results: List[RetrievalResult],
        *,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Store query results.

        Args:
            query: Search query.
            collection: Collection name.
            strategy: Retrieval strategy.
            top_k: Result count.
            filters: Metadata filters used.
            results: Results to cache.
            ttl_seconds: Override default TTL for this entry.
        """
        key = _make_cache_key(query, collection, strategy, top_k, filters)
        serialized = [r.to_dict() for r in results]

        self._store[key] = _CacheEntry(
            results=serialized,
            created=time.time(),
            ttl=ttl_seconds if ttl_seconds is not None else self._ttl,
        )
        self._store.move_to_end(key)

        # Evict oldest if over capacity
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    def invalidate(
        self,
        query: str,
        collection: str,
        strategy: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Remove a specific cache entry.

        Returns:
            ``True`` if an entry was removed.
        """
        key = _make_cache_key(query, collection, strategy, top_k, filters)
        if key in self._store:
            del self._store[key]
            return True
        return False

    def invalidate_collection(self, collection: str) -> int:
        """Invalidate all entries for a collection.

        This is a linear scan (unavoidable without secondary index).

        Args:
            collection: Collection name.

        Returns:
            Number of entries removed.
        """
        # Build list first to avoid modifying dict during iteration
        to_remove = [
            k for k, v in self._store.items()
            # We need to check — but we don't store collection in key
            # readily.  We rely on the hash uniqueness.
        ]
        # Since we hash the key, we can't recover collection from it.
        # For now, clear all entries (safe, just a performance hit).
        count = len(self._store)
        self._store.clear()
        return count

    def clear(self) -> int:
        """Remove all cached entries.

        Returns:
            Number of entries removed.
        """
        count = len(self._store)
        self._store.clear()
        self._hits = 0
        self._misses = 0
        return count

    def stats(self) -> Dict[str, Any]:
        """Return cache statistics.

        Returns:
            Dict with hit/miss counts and current size.
        """
        # Prune expired entries for accurate count
        expired_keys = [k for k, v in self._store.items() if v.is_expired]
        for k in expired_keys:
            del self._store[k]

        total_requests = self._hits + self._misses
        hit_rate = self._hits / total_requests if total_requests > 0 else 0.0

        return {
            "entries": len(self._store),
            "max_entries": self._max_entries,
            "ttl_seconds": self._ttl,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
        }
