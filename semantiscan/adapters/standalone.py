# semantiscan/adapters/standalone.py
"""
Standalone adapters for testing and development without provider services.

These adapters implement the semantiscan protocols using in-memory
test doubles or direct backend libraries (chromadb, asyncpg+pgvector)
without provider services. Token accounting still delegates to llmcore
because llmcore owns token primitives. They are used for:

    1. Unit/integration testing (no provider services needed)
    2. Backend parity testing (verify ChromaDB == pgvector behavior)
    3. Lightweight local testing around semantiscan retrieval behavior

Adapters:
    InMemoryVectorStore   — Pure Python in-memory store (for unit tests)
    ChromaDBVectorStore   — Direct ChromaDB (requires chromadb package)
    PgVectorStore         — Direct PostgreSQL + pgvector (requires asyncpg)
    SimpleEmbedder        — Deterministic fake embedder (for tests)
    SimpleTokenizer       — llmcore-backed token estimator

References:
    - SEMANTISCAN_SPECIFICATION.md Section 28 (Backend Parity Contract)
    - SEMANTISCAN_SPECIFICATION.md Section 25 (Storage Abstraction Layer)
"""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Any

from llmcore.tokens import count_tokens as llmcore_count_tokens

from ..exceptions import (
    CollectionNotFoundError,
)

logger = logging.getLogger(__name__)


# =============================================================================
# IN-MEMORY VECTOR STORE (unit tests)
# =============================================================================


class InMemoryVectorStore:
    """Pure Python in-memory vector store for unit tests.

    Implements VectorStoreProtocol with no external dependencies.
    Uses brute-force cosine similarity for queries (not for production).

    This is the primary backend for fast unit tests that need
    storage behavior without any infrastructure.
    """

    persistence = "ephemeral"
    supports_filter_delete = True
    supports_metadata_inclusion = True

    def __init__(self) -> None:
        # collections: {name: {"metadata": {...}, "vectors": {id: {doc}}}}
        self._collections: dict[str, dict[str, Any]] = {}

    async def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add vectors to collection (upsert semantics)."""
        n = len(ids)
        if len(embeddings) != n or len(documents) != n:
            raise ValueError(
                f"Length mismatch: ids={len(ids)}, "
                f"embeddings={len(embeddings)}, documents={len(documents)}"
            )
        if metadatas is not None and len(metadatas) != n:
            raise ValueError(f"Metadata length mismatch: expected {n}, got {len(metadatas)}")

        # Auto-create collection if it doesn't exist
        if collection not in self._collections:
            self._collections[collection] = {"metadata": {}, "vectors": {}}

        vectors = self._collections[collection]["vectors"]
        for i in range(n):
            vectors[ids[i]] = {
                "id": ids[i],
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": metadatas[i] if metadatas else {},
            }

    async def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Brute-force cosine similarity search."""
        if collection not in self._collections:
            raise CollectionNotFoundError(collection)

        vectors = self._collections[collection]["vectors"]

        # Filter by metadata if provided
        candidates = list(vectors.values())
        if filters:
            candidates = [
                v for v in candidates if self._matches_filters(v.get("metadata", {}), filters)
            ]

        # Compute cosine similarity for each candidate
        scored = []
        for v in candidates:
            score = self._cosine_similarity(query_embedding, v["embedding"])
            scored.append((score, v))

        # Sort by score descending, take top_k
        scored.sort(key=lambda x: x[0], reverse=True)
        top_results = scored[:top_k]

        return [
            {
                "id": v["id"],
                "document": v["document"],
                "metadata": v["metadata"],
                "score": score,
            }
            for score, v in top_results
        ]

    async def delete(
        self,
        collection: str,
        ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Delete vectors by ID or filter."""
        if ids is None and filters is None:
            raise ValueError("At least one of ids or filters must be provided")

        if collection not in self._collections:
            return 0

        vectors = self._collections[collection]["vectors"]
        deleted = 0

        if ids:
            for doc_id in ids:
                if doc_id in vectors:
                    del vectors[doc_id]
                    deleted += 1

        if filters:
            to_delete = [
                vid
                for vid, v in vectors.items()
                if self._matches_filters(v.get("metadata", {}), filters)
            ]
            for vid in to_delete:
                del vectors[vid]
                deleted += 1

        return deleted

    async def get(
        self,
        collection: str,
        ids: list[str],
    ) -> list[dict[str, Any]]:
        """Get vectors by ID."""
        if collection not in self._collections:
            return []

        vectors = self._collections[collection]["vectors"]
        results = []
        for doc_id in ids:
            if doc_id in vectors:
                v = vectors[doc_id]
                results.append(
                    {
                        "id": v["id"],
                        "document": v["document"],
                        "metadata": v["metadata"],
                    }
                )
        return results

    async def count(self, collection: str) -> int:
        """Count vectors in collection."""
        if collection not in self._collections:
            raise CollectionNotFoundError(collection)
        return len(self._collections[collection]["vectors"])

    async def list_collections(self) -> list[str]:
        """List all collection names."""
        return sorted(self._collections.keys())

    async def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create a collection (idempotent)."""
        if name not in self._collections:
            self._collections[name] = {"metadata": metadata or {}, "vectors": {}}

    async def delete_collection(self, name: str) -> None:
        """Delete a collection (idempotent)."""
        self._collections.pop(name, None)

    async def collection_info(self, name: str) -> dict[str, Any]:
        """Get collection info."""
        if name not in self._collections:
            raise CollectionNotFoundError(name)
        coll = self._collections[name]
        return {
            "name": name,
            "count": len(coll["vectors"]),
            "metadata": coll["metadata"],
            "backend": "memory",
        }

    # -- Helpers --

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        """Check equality and explicit inclusion filters."""
        for key, value in filters.items():
            if key not in metadata:
                return False
            if isinstance(value, dict) and set(value) == {"$in"}:
                if metadata[key] not in value["$in"]:
                    return False
            elif metadata[key] != value:
                return False
        return True


# =============================================================================
# SIMPLE EMBEDDER (testing)
# =============================================================================


class SimpleEmbedder:
    """Deterministic fake embedder for testing.

    Generates embeddings by hashing text content into a fixed-dimension
    vector. This produces consistent results for the same input,
    and texts with similar prefixes will have somewhat similar embeddings.

    NOT for production use — only for testing retrieval logic
    without an actual embedding model.

    Args:
        dim: Embedding dimension to produce.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Generate deterministic hash-based embeddings.

        Args:
            texts: Texts to embed.
            model: Ignored (no model selection for fake embedder).

        Returns:
            List of embedding vectors.
        """
        if not texts:
            raise ValueError("Cannot embed empty text list")

        return [self._hash_embed(text) for text in texts]

    async def warm_up(self) -> None:
        """No-op warm-up for the deterministic in-memory embedder."""
        return None

    @property
    def dimension(self) -> int:
        """Return configured dimension."""
        return self._dim

    def _hash_embed(self, text: str) -> list[float]:
        """Create a deterministic embedding from text via SHA-256 hash.

        The hash is expanded to fill the required dimension and
        normalized to unit length.
        """
        # Hash the text
        h = hashlib.sha256(text.encode("utf-8")).digest()

        # Expand hash bytes to fill dimension
        values: list[float] = []
        idx = 0
        while len(values) < self._dim:
            # Use byte value mapped to [-1, 1]
            byte_val = h[idx % len(h)]
            values.append((byte_val / 127.5) - 1.0)
            idx += 1
            # Re-hash periodically for more entropy
            if idx % len(h) == 0 and len(values) < self._dim:
                h = hashlib.sha256(h).digest()

        values = values[: self._dim]

        # Normalize to unit vector
        norm = math.sqrt(sum(v * v for v in values))
        if norm > 0:
            values = [v / norm for v in values]

        return values


# =============================================================================
# SIMPLE TOKENIZER (testing)
# =============================================================================


class SimpleTokenizer:
    """Simple tokenizer facade for testing.

    Semantiscan does not own token accounting. This test adapter delegates
    to :mod:`llmcore.tokens`, which selects a model-aware tokenizer when
    available and otherwise uses llmcore's deterministic estimate.
    """

    def count_tokens(self, text: str) -> int:
        """Count tokens using llmcore's shared token utility.

        Args:
            text: Text to count tokens for.

        Returns:
            Estimated token count.
        """
        if not text:
            return 0
        return llmcore_count_tokens(text)
