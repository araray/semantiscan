# tests/unit/test_cache/test_embedding_cache.py
"""
Tests for embedding cache (Phase 4, spec §63).

Covers:
    - Basic get/put operations
    - Batch operations
    - Cache misses
    - Model-scoped invalidation
    - LRU eviction
    - Statistics
    - In-memory and file-backed modes
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from semantiscan.cache.embedding_cache import EmbeddingCache, _cache_key


class TestCacheKey:
    """Tests for the _cache_key helper."""

    def test_deterministic(self):
        """Same inputs produce same key."""
        k1 = _cache_key("hello", "model-a")
        k2 = _cache_key("hello", "model-a")
        assert k1 == k2

    def test_different_text(self):
        """Different text → different key."""
        k1 = _cache_key("hello", "model-a")
        k2 = _cache_key("world", "model-a")
        assert k1 != k2

    def test_different_model(self):
        """Different model → different key."""
        k1 = _cache_key("hello", "model-a")
        k2 = _cache_key("hello", "model-b")
        assert k1 != k2

    def test_key_is_hex_string(self):
        """Key is a valid hex SHA-256 digest."""
        key = _cache_key("test", "model")
        assert len(key) == 64
        int(key, 16)  # Should not raise


class TestEmbeddingCacheInMemory:
    """Tests for in-memory EmbeddingCache."""

    def test_miss_returns_none(self):
        cache = EmbeddingCache(":memory:")
        assert cache.get("unknown text", "model") is None

    def test_put_and_get(self):
        cache = EmbeddingCache(":memory:")
        vec = [0.1, 0.2, 0.3]
        cache.put("hello world", "model-a", vec)
        result = cache.get("hello world", "model-a")
        assert result == vec

    def test_put_overwrites(self):
        cache = EmbeddingCache(":memory:")
        cache.put("hello", "m", [1.0])
        cache.put("hello", "m", [2.0])
        assert cache.get("hello", "m") == [2.0]

    def test_different_models_isolated(self):
        cache = EmbeddingCache(":memory:")
        cache.put("text", "m1", [1.0])
        cache.put("text", "m2", [2.0])
        assert cache.get("text", "m1") == [1.0]
        assert cache.get("text", "m2") == [2.0]

    def test_get_many(self):
        cache = EmbeddingCache(":memory:")
        cache.put("a", "m", [1.0])
        cache.put("c", "m", [3.0])
        result = cache.get_many(["a", "b", "c"], "m")
        assert result[0] == [1.0]
        assert result[1] is None
        assert result[2] == [3.0]

    def test_put_many(self):
        cache = EmbeddingCache(":memory:")
        cache.put_many(
            ["x", "y", "z"],
            "m",
            [[1.0], [2.0], [3.0]],
        )
        assert cache.get("x", "m") == [1.0]
        assert cache.get("y", "m") == [2.0]
        assert cache.get("z", "m") == [3.0]

    def test_put_many_length_mismatch(self):
        cache = EmbeddingCache(":memory:")
        with pytest.raises(ValueError, match="same length"):
            cache.put_many(["a", "b"], "m", [[1.0]])

    def test_invalidate(self):
        cache = EmbeddingCache(":memory:")
        cache.put("hello", "m", [1.0])
        assert cache.invalidate("hello", "m") is True
        assert cache.get("hello", "m") is None

    def test_invalidate_nonexistent(self):
        cache = EmbeddingCache(":memory:")
        assert cache.invalidate("nope", "m") is False

    def test_invalidate_model(self):
        cache = EmbeddingCache(":memory:")
        cache.put("a", "m1", [1.0])
        cache.put("b", "m1", [2.0])
        cache.put("c", "m2", [3.0])
        removed = cache.invalidate_model("m1")
        assert removed == 2
        assert cache.get("a", "m1") is None
        assert cache.get("c", "m2") == [3.0]

    def test_clear(self):
        cache = EmbeddingCache(":memory:")
        cache.put("a", "m", [1.0])
        cache.put("b", "m", [2.0])
        removed = cache.clear()
        assert removed == 2
        assert cache.get("a", "m") is None

    def test_stats(self):
        cache = EmbeddingCache(":memory:")
        cache.put("a", "m1", [1.0])
        cache.put("b", "m1", [2.0])
        cache.put("c", "m2", [3.0])
        s = cache.stats()
        assert s["total_entries"] == 3
        assert s["models"]["m1"] == 2
        assert s["models"]["m2"] == 1

    def test_max_entries_eviction(self):
        cache = EmbeddingCache(":memory:", max_entries=3)
        for i in range(5):
            cache.put(f"text_{i}", "m", [float(i)])
        s = cache.stats()
        assert s["total_entries"] <= 3


class TestEmbeddingCacheFileBacked:
    """Tests for file-backed persistence."""

    def test_persistence_across_instances(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cache.db"

            cache1 = EmbeddingCache(db_path)
            cache1.put("hello", "m", [1.0, 2.0])
            cache1.close()

            cache2 = EmbeddingCache(db_path)
            result = cache2.get("hello", "m")
            cache2.close()

            assert result == [1.0, 2.0]

    def test_context_manager(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cache.db"
            with EmbeddingCache(db_path) as cache:
                cache.put("text", "m", [1.0])
                assert cache.get("text", "m") == [1.0]
