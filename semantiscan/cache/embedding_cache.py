# semantiscan/cache/embedding_cache.py
"""
Embedding cache for avoiding redundant embedding computations.

Uses a content-addressable approach: cache key is
``SHA-256(text + model_name)``.  Backed by SQLite for persistence.

This is especially valuable during re-indexing, incremental updates,
and development iteration where the same code chunks are embedded
repeatedly.

References:
    - SEMANTISCAN_SPECIFICATION.md §63 (Embedding Cache)
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _cache_key(text: str, model_name: str) -> str:
    """Compute deterministic cache key for a (text, model) pair.

    Args:
        text: Input text.
        model_name: Embedding model identifier.

    Returns:
        Hex SHA-256 digest.
    """
    payload = f"{model_name}::{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Content-addressable embedding cache backed by SQLite.

    Args:
        db_path: Path to the SQLite database file.
            Created (with parent dirs) if it doesn't exist.
            Use ``":memory:"`` for a volatile in-memory cache.
        max_entries: Optional cap on number of cached embeddings.
            When exceeded, oldest entries are evicted.

    Example::

        cache = EmbeddingCache("/tmp/semantiscan_embed_cache.db")
        hits = cache.get_many(["hello", "world"], model="nomic-embed-text")
        # hits = {0: None, 1: [0.1, 0.2, ...]}  if "world" was cached
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        max_entries: Optional[int] = None,
    ) -> None:
        self._db_path = str(db_path)
        self._max_entries = max_entries

        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the cache table if it doesn't exist."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                key       TEXT PRIMARY KEY,
                model     TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created   REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_cache_model ON embedding_cache(model)"
        )
        self._conn.commit()

    def get(self, text: str, model: str) -> Optional[List[float]]:
        """Look up a cached embedding.

        Args:
            text: Input text.
            model: Embedding model name.

        Returns:
            Cached embedding vector or ``None`` if miss.
        """
        key = _cache_key(text, model)
        row = self._conn.execute(
            "SELECT embedding FROM embedding_cache WHERE key = ?",
            (key,),
        ).fetchone()
        if row:
            return json.loads(row[0])
        return None

    def get_many(
        self,
        texts: List[str],
        model: str,
    ) -> Dict[int, Optional[List[float]]]:
        """Batch lookup of cached embeddings.

        Args:
            texts: Texts to look up.
            model: Embedding model name.

        Returns:
            Dict mapping index → embedding (``None`` for misses).
        """
        result: Dict[int, Optional[List[float]]] = {}
        for idx, text in enumerate(texts):
            result[idx] = self.get(text, model)
        return result

    def put(self, text: str, model: str, embedding: List[float]) -> None:
        """Store an embedding in the cache.

        If the key already exists it is silently replaced.

        Args:
            text: Input text.
            model: Embedding model name.
            embedding: Embedding vector to cache.
        """
        key = _cache_key(text, model)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO embedding_cache (key, model, embedding, created)
            VALUES (?, ?, ?, ?)
            """,
            (key, model, json.dumps(embedding), time.time()),
        )
        self._conn.commit()
        self._maybe_evict()

    def put_many(
        self,
        texts: List[str],
        model: str,
        embeddings: List[List[float]],
    ) -> None:
        """Batch insert of embeddings.

        Args:
            texts: Input texts.
            model: Embedding model name.
            embeddings: Embedding vectors (same order as *texts*).

        Raises:
            ValueError: If lengths don't match.
        """
        if len(texts) != len(embeddings):
            raise ValueError(
                f"texts ({len(texts)}) and embeddings ({len(embeddings)}) "
                "must have the same length"
            )
        now = time.time()
        rows = [
            (_cache_key(t, model), model, json.dumps(e), now)
            for t, e in zip(texts, embeddings)
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO embedding_cache (key, model, embedding, created)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()
        self._maybe_evict()

    def invalidate(self, text: str, model: str) -> bool:
        """Remove a single cache entry.

        Args:
            text: Input text.
            model: Embedding model name.

        Returns:
            ``True`` if an entry was removed.
        """
        key = _cache_key(text, model)
        cursor = self._conn.execute(
            "DELETE FROM embedding_cache WHERE key = ?", (key,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def invalidate_model(self, model: str) -> int:
        """Remove all entries for a specific model.

        Args:
            model: Embedding model name.

        Returns:
            Number of entries removed.
        """
        cursor = self._conn.execute(
            "DELETE FROM embedding_cache WHERE model = ?", (model,)
        )
        self._conn.commit()
        return cursor.rowcount

    def clear(self) -> int:
        """Remove all cached entries.

        Returns:
            Number of entries removed.
        """
        cursor = self._conn.execute("DELETE FROM embedding_cache")
        self._conn.commit()
        return cursor.rowcount

    def stats(self) -> Dict[str, int]:
        """Return cache statistics.

        Returns:
            Dict with ``total_entries`` and per-model counts.
        """
        total = self._conn.execute(
            "SELECT COUNT(*) FROM embedding_cache"
        ).fetchone()[0]
        model_counts = dict(
            self._conn.execute(
                "SELECT model, COUNT(*) FROM embedding_cache GROUP BY model"
            ).fetchall()
        )
        return {"total_entries": total, "models": model_counts}

    def _maybe_evict(self) -> None:
        """Evict oldest entries if max_entries is exceeded."""
        if self._max_entries is None:
            return
        count = self._conn.execute(
            "SELECT COUNT(*) FROM embedding_cache"
        ).fetchone()[0]
        if count > self._max_entries:
            excess = count - self._max_entries
            self._conn.execute(
                """
                DELETE FROM embedding_cache WHERE key IN (
                    SELECT key FROM embedding_cache
                    ORDER BY created ASC LIMIT ?
                )
                """,
                (excess,),
            )
            self._conn.commit()
            logger.debug("Evicted %d oldest cache entries", excess)

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self) -> "EmbeddingCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
