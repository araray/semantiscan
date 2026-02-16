# tests/unit/test_cache/test_query_cache.py
"""
Tests for query result cache (Phase 4, spec §64).

Covers:
    - Basic get/put cycle
    - TTL expiration
    - LRU eviction
    - Cache invalidation
    - Statistics tracking
    - Filter sensitivity
"""

from __future__ import annotations

import time

import pytest

from semantiscan.cache.query_cache import QueryCache, _make_cache_key
from semantiscan.models.queries import RetrievalResult


def _make_results(n: int = 3) -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk_id=f"c_{i}",
            content=f"content {i}",
            score=1.0 - i * 0.1,
            metadata={"file": f"f{i}.py"},
            strategy="hybrid",
        )
        for i in range(n)
    ]


class TestMakeCacheKey:
    """Tests for the cache key builder."""

    def test_deterministic(self):
        k1 = _make_cache_key("q", "col", "hybrid", 10)
        k2 = _make_cache_key("q", "col", "hybrid", 10)
        assert k1 == k2

    def test_different_query(self):
        k1 = _make_cache_key("auth", "col", "hybrid", 10)
        k2 = _make_cache_key("database", "col", "hybrid", 10)
        assert k1 != k2

    def test_different_collection(self):
        k1 = _make_cache_key("q", "col_a", "hybrid", 10)
        k2 = _make_cache_key("q", "col_b", "hybrid", 10)
        assert k1 != k2

    def test_different_strategy(self):
        k1 = _make_cache_key("q", "col", "hybrid", 10)
        k2 = _make_cache_key("q", "col", "vector", 10)
        assert k1 != k2

    def test_different_top_k(self):
        k1 = _make_cache_key("q", "col", "hybrid", 5)
        k2 = _make_cache_key("q", "col", "hybrid", 10)
        assert k1 != k2

    def test_filters_affect_key(self):
        k1 = _make_cache_key("q", "col", "hybrid", 10, {"lang": "python"})
        k2 = _make_cache_key("q", "col", "hybrid", 10, {"lang": "rust"})
        assert k1 != k2

    def test_none_filters(self):
        k1 = _make_cache_key("q", "col", "hybrid", 10, None)
        k2 = _make_cache_key("q", "col", "hybrid", 10)
        assert k1 == k2


class TestQueryCache:
    """Tests for the QueryCache class."""

    def test_miss_returns_none(self):
        cache = QueryCache(ttl_seconds=60)
        assert cache.get("q", "col", "hybrid", 10) is None

    def test_put_and_get(self):
        cache = QueryCache(ttl_seconds=60)
        results = _make_results(3)
        cache.put("q", "col", "hybrid", 10, None, results)

        hit = cache.get("q", "col", "hybrid", 10)
        assert hit is not None
        assert len(hit) == 3
        assert hit[0].chunk_id == "c_0"
        assert hit[0].content == "content 0"

    def test_ttl_expiration(self):
        cache = QueryCache(ttl_seconds=0.01)  # 10ms TTL
        results = _make_results()
        cache.put("q", "col", "hybrid", 10, None, results)

        time.sleep(0.02)  # Wait for expiration
        assert cache.get("q", "col", "hybrid", 10) is None

    def test_custom_ttl_per_entry(self):
        cache = QueryCache(ttl_seconds=60)  # Default 60s
        results = _make_results()
        cache.put(
            "q",
            "col",
            "hybrid",
            10,
            None,
            results,
            ttl_seconds=0.01,  # Override to 10ms
        )

        time.sleep(0.02)
        assert cache.get("q", "col", "hybrid", 10) is None

    def test_lru_eviction(self):
        cache = QueryCache(ttl_seconds=60, max_entries=2)
        r1 = _make_results(1)
        r2 = _make_results(2)
        r3 = _make_results(3)

        cache.put("q1", "col", "hybrid", 10, None, r1)
        cache.put("q2", "col", "hybrid", 10, None, r2)
        cache.put("q3", "col", "hybrid", 10, None, r3)

        # q1 should have been evicted (oldest, capacity=2)
        assert cache.get("q1", "col", "hybrid", 10) is None
        assert cache.get("q2", "col", "hybrid", 10) is not None
        assert cache.get("q3", "col", "hybrid", 10) is not None

    def test_invalidate(self):
        cache = QueryCache(ttl_seconds=60)
        cache.put("q", "col", "hybrid", 10, None, _make_results())
        assert cache.invalidate("q", "col", "hybrid", 10) is True
        assert cache.get("q", "col", "hybrid", 10) is None

    def test_invalidate_nonexistent(self):
        cache = QueryCache(ttl_seconds=60)
        assert cache.invalidate("nope", "col", "hybrid", 10) is False

    def test_clear(self):
        cache = QueryCache(ttl_seconds=60)
        cache.put("q1", "col", "hybrid", 10, None, _make_results())
        cache.put("q2", "col", "hybrid", 10, None, _make_results())
        removed = cache.clear()
        assert removed == 2
        assert cache.get("q1", "col", "hybrid", 10) is None
        assert cache.get("q2", "col", "hybrid", 10) is None

    def test_stats_hit_tracking(self):
        cache = QueryCache(ttl_seconds=60)
        cache.put("q", "col", "hybrid", 10, None, _make_results())

        cache.get("q", "col", "hybrid", 10)  # hit
        cache.get("q", "col", "hybrid", 10)  # hit
        cache.get("miss", "col", "hybrid", 10)  # miss

        s = cache.stats()
        assert s["hits"] == 2
        assert s["misses"] == 1
        assert s["entries"] == 1
        assert s["hit_rate"] == pytest.approx(2 / 3, rel=0.01)

    def test_filter_sensitivity(self):
        cache = QueryCache(ttl_seconds=60)
        r1 = _make_results(2)
        r2 = _make_results(3)

        cache.put("q", "col", "hybrid", 10, {"lang": "python"}, r1)
        cache.put("q", "col", "hybrid", 10, {"lang": "rust"}, r2)

        h1 = cache.get("q", "col", "hybrid", 10, {"lang": "python"})
        h2 = cache.get("q", "col", "hybrid", 10, {"lang": "rust"})
        assert h1 is not None and len(h1) == 2
        assert h2 is not None and len(h2) == 3
