# semantiscan/adapters/_pgvector_store.py
"""
Direct PostgreSQL + pgvector vector store adapter.

Implements VectorStoreProtocol using asyncpg for async Postgres access
and the pgvector extension for vector similarity search.

Used for:
    - Backend parity testing (confirm pgvector == ChromaDB behavior)
    - Production deployment via llmcore's StorageManager
    - Standalone mode for high-volume deployments

Schema:
    This adapter creates and manages two tables per database:
    - semantiscan_collections: Collection registry (name, metadata, timestamps)
    - semantiscan_vectors: Vectors with collection scoping

Requires:
    pip install asyncpg
    PostgreSQL server with pgvector extension installed:
        CREATE EXTENSION IF NOT EXISTS vector;

Environment:
    SEMANTISCAN_TEST_PG_URL=postgresql://user:pass@host:5432/dbname

References:
    - SEMANTISCAN_SPECIFICATION.md Section 25 (Storage Abstraction Layer)
    - SEMANTISCAN_SPECIFICATION.md Section 28 (Backend Parity Contract)
    - Storage_System_Spec_v2r0.md (pgvector as first-class citizen)
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..exceptions import CollectionNotFoundError, StorageConnectionError, StorageError

logger = logging.getLogger(__name__)


class PgVectorStore:
    """Direct PostgreSQL + pgvector vector store implementing VectorStoreProtocol.

    Uses asyncpg for all database operations. Connection pooling is
    managed internally via asyncpg's Pool.

    Args:
        dsn: PostgreSQL connection string.
             Example: "postgresql://user:pass@localhost:5432/semantiscan_test"
        pool_min_size: Minimum pool connections.
        pool_max_size: Maximum pool connections.
    """

    # SQL constants
    persistence = "persistent"
    supports_filter_delete = True
    COLLECTIONS_TABLE = "semantiscan_collections"
    VECTORS_TABLE = "semantiscan_vectors"

    def __init__(
        self,
        dsn: str,
        pool_min_size: int = 2,
        pool_max_size: int = 10,
    ) -> None:
        self._dsn = dsn
        self._pool_min = pool_min_size
        self._pool_max = pool_max_size
        self._pool = None

    async def initialize(self) -> None:
        """Initialize connection pool and create schema.

        Must be called before any other operations.

        Raises:
            StorageConnectionError: If connection or schema creation fails.
        """
        try:
            import asyncpg
        except ImportError:
            raise StorageConnectionError(
                "asyncpg package required for pgvector backend. Install with: pip install asyncpg"
            )

        try:
            self._pool = await asyncpg.create_pool(
                dsn=self._dsn,
                min_size=self._pool_min,
                max_size=self._pool_max,
            )
        except Exception as e:
            raise StorageConnectionError(
                f"Failed to connect to PostgreSQL: {e}",
                cause=e,
                details={"dsn": self._dsn.split("@")[-1]},  # hide credentials
            ) from e

        await self._create_schema()

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None

    async def _create_schema(self) -> None:
        """Create tables and indexes if they don't exist."""
        async with self._pool.acquire() as conn:
            # Ensure pgvector extension
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # Collections registry
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.COLLECTIONS_TABLE} (
                    name TEXT PRIMARY KEY,
                    metadata JSONB DEFAULT '{{}}',
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            # Vectors table — dimension is not fixed at schema time,
            # we store as vector(N) casted from real[] at insert time.
            # Using text storage for maximum flexibility; we use
            # pgvector's ::vector cast at query time.
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.VECTORS_TABLE} (
                    id TEXT NOT NULL,
                    collection TEXT NOT NULL REFERENCES {self.COLLECTIONS_TABLE}(name) ON DELETE CASCADE,
                    embedding vector,
                    document TEXT DEFAULT '',
                    metadata JSONB DEFAULT '{{}}',
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (collection, id)
                );
            """)

            # Index for fast collection-scoped queries
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_vectors_collection
                ON {self.VECTORS_TABLE} (collection);
            """)

    def _ensure_pool(self) -> None:
        """Assert pool is initialized."""
        if self._pool is None:
            raise StorageConnectionError("PgVectorStore not initialized. Call initialize() first.")

    async def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add vectors (upsert semantics)."""
        self._ensure_pool()
        n = len(ids)
        if len(embeddings) != n or len(documents) != n:
            raise ValueError(
                f"Length mismatch: ids={len(ids)}, "
                f"embeddings={len(embeddings)}, documents={len(documents)}"
            )
        if metadatas is not None and len(metadatas) != n:
            raise ValueError(f"Metadata length mismatch: expected {n}, got {len(metadatas)}")

        try:
            async with self._pool.acquire() as conn:
                # Ensure collection exists (auto-create)
                await conn.execute(
                    f"""
                    INSERT INTO {self.COLLECTIONS_TABLE} (name)
                    VALUES ($1)
                    ON CONFLICT (name) DO NOTHING;
                """,
                    collection,
                )

                # Upsert vectors in batch
                for i in range(n):
                    meta = metadatas[i] if metadatas else {}
                    embedding_str = "[" + ",".join(str(v) for v in embeddings[i]) + "]"

                    await conn.execute(
                        f"""
                        INSERT INTO {self.VECTORS_TABLE} (id, collection, embedding, document, metadata)
                        VALUES ($1, $2, $3::vector, $4, $5::jsonb)
                        ON CONFLICT (collection, id) DO UPDATE SET
                            embedding = EXCLUDED.embedding,
                            document = EXCLUDED.document,
                            metadata = EXCLUDED.metadata;
                    """,
                        ids[i],
                        collection,
                        embedding_str,
                        documents[i],
                        json.dumps(meta),
                    )

                # Update collection timestamp
                await conn.execute(
                    f"""
                    UPDATE {self.COLLECTIONS_TABLE} SET updated_at = NOW()
                    WHERE name = $1;
                """,
                    collection,
                )

        except Exception as e:
            raise StorageError(
                f"pgvector add failed: {e}",
                cause=e,
                details={"collection": collection, "count": n},
            ) from e

    async def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query similar vectors using cosine distance."""
        self._ensure_pool()

        try:
            async with self._pool.acquire() as conn:
                # Verify collection exists
                exists = await conn.fetchval(
                    f"""
                    SELECT EXISTS(SELECT 1 FROM {self.COLLECTIONS_TABLE} WHERE name = $1);
                """,
                    collection,
                )
                if not exists:
                    raise CollectionNotFoundError(collection)

                embedding_str = "[" + ",".join(str(v) for v in query_embedding) + "]"

                # Build query with optional metadata filters
                where_clauses = ["v.collection = $1"]
                params: list = [collection, embedding_str, top_k]

                if filters:
                    for i, (key, value) in enumerate(filters.items(), start=4):
                        where_clauses.append(f"v.metadata->>'{key}' = ${i}")
                        params.append(str(value))

                where_sql = " AND ".join(where_clauses)

                query_sql = f"""
                    SELECT v.id, v.document, v.metadata,
                           1 - (v.embedding <=> $2::vector) AS score
                    FROM {self.VECTORS_TABLE} v
                    WHERE {where_sql}
                    ORDER BY v.embedding <=> $2::vector
                    LIMIT $3;
                """

                rows = await conn.fetch(query_sql, *params)

                results = []
                for row in rows:
                    results.append(
                        {
                            "id": row["id"],
                            "document": row["document"],
                            "metadata": json.loads(row["metadata"])
                            if isinstance(row["metadata"], str)
                            else dict(row["metadata"]),
                            "score": float(row["score"]),
                        }
                    )

                return results

        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(
                f"pgvector query failed: {e}",
                cause=e,
                details={"collection": collection, "top_k": top_k},
            ) from e

    async def delete(
        self,
        collection: str,
        ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Delete vectors by ID or filter."""
        self._ensure_pool()

        if ids is None and filters is None:
            raise ValueError("At least one of ids or filters must be provided")

        try:
            async with self._pool.acquire() as conn:
                total_deleted = 0

                if ids:
                    result = await conn.execute(
                        f"""
                        DELETE FROM {self.VECTORS_TABLE}
                        WHERE collection = $1 AND id = ANY($2::text[]);
                    """,
                        collection,
                        ids,
                    )
                    # Parse "DELETE N" result
                    count_str = result.split()[-1]
                    total_deleted += int(count_str)

                if filters:
                    where_parts = ["collection = $1"]
                    params: list = [collection]
                    for i, (key, value) in enumerate(filters.items(), start=2):
                        where_parts.append(f"metadata->>'{key}' = ${i}")
                        params.append(str(value))

                    where_sql = " AND ".join(where_parts)
                    result = await conn.execute(
                        f"DELETE FROM {self.VECTORS_TABLE} WHERE {where_sql};",
                        *params,
                    )
                    count_str = result.split()[-1]
                    total_deleted += int(count_str)

                return total_deleted

        except Exception as e:
            raise StorageError(
                f"pgvector delete failed: {e}",
                cause=e,
                details={"collection": collection},
            ) from e

    async def get(
        self,
        collection: str,
        ids: list[str],
    ) -> list[dict[str, Any]]:
        """Get vectors by ID."""
        self._ensure_pool()

        try:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    f"""
                    SELECT id, document, metadata
                    FROM {self.VECTORS_TABLE}
                    WHERE collection = $1 AND id = ANY($2::text[]);
                """,
                    collection,
                    ids,
                )

                return [
                    {
                        "id": row["id"],
                        "document": row["document"],
                        "metadata": json.loads(row["metadata"])
                        if isinstance(row["metadata"], str)
                        else dict(row["metadata"]),
                    }
                    for row in rows
                ]

        except Exception as e:
            raise StorageError(
                f"pgvector get failed: {e}",
                cause=e,
                details={"collection": collection},
            ) from e

    async def count(self, collection: str) -> int:
        """Count vectors in collection."""
        self._ensure_pool()

        try:
            async with self._pool.acquire() as conn:
                # Check collection exists
                exists = await conn.fetchval(
                    f"""
                    SELECT EXISTS(SELECT 1 FROM {self.COLLECTIONS_TABLE} WHERE name = $1);
                """,
                    collection,
                )
                if not exists:
                    raise CollectionNotFoundError(collection)

                return await conn.fetchval(
                    f"""
                    SELECT COUNT(*) FROM {self.VECTORS_TABLE}
                    WHERE collection = $1;
                """,
                    collection,
                )

        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(f"pgvector count failed: {e}", cause=e) from e

    async def list_collections(self) -> list[str]:
        """List all collection names."""
        self._ensure_pool()

        try:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(f"""
                    SELECT name FROM {self.COLLECTIONS_TABLE}
                    ORDER BY name;
                """)
                return [row["name"] for row in rows]

        except Exception as e:
            raise StorageError(f"pgvector list collections failed: {e}", cause=e) from e

    async def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create a collection (idempotent)."""
        self._ensure_pool()

        try:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    f"""
                    INSERT INTO {self.COLLECTIONS_TABLE} (name, metadata)
                    VALUES ($1, $2::jsonb)
                    ON CONFLICT (name) DO NOTHING;
                """,
                    name,
                    json.dumps(metadata or {}),
                )

        except Exception as e:
            raise StorageError(
                f"pgvector create collection failed: {e}",
                cause=e,
                details={"collection": name},
            ) from e

    async def delete_collection(self, name: str) -> None:
        """Delete a collection and all its vectors (idempotent)."""
        self._ensure_pool()

        try:
            async with self._pool.acquire() as conn:
                # CASCADE deletes vectors via FK constraint
                await conn.execute(
                    f"""
                    DELETE FROM {self.COLLECTIONS_TABLE} WHERE name = $1;
                """,
                    name,
                )

        except Exception as e:
            raise StorageError(
                f"pgvector delete collection failed: {e}",
                cause=e,
                details={"collection": name},
            ) from e

    async def collection_info(self, name: str) -> dict[str, Any]:
        """Get collection metadata and statistics."""
        self._ensure_pool()

        try:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(
                    f"""
                    SELECT c.name, c.metadata, c.created_at, c.updated_at,
                           (SELECT COUNT(*) FROM {self.VECTORS_TABLE} v WHERE v.collection = c.name) as count
                    FROM {self.COLLECTIONS_TABLE} c
                    WHERE c.name = $1;
                """,
                    name,
                )

                if row is None:
                    raise CollectionNotFoundError(name)

                meta = row["metadata"]
                if isinstance(meta, str):
                    meta = json.loads(meta)

                return {
                    "name": row["name"],
                    "count": int(row["count"]),
                    "metadata": dict(meta) if meta else {},
                    "backend": "pgvector",
                    "created_at": row["created_at"].isoformat() if row["created_at"] else None,
                    "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
                }

        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(
                f"pgvector collection info failed: {e}",
                cause=e,
                details={"collection": name},
            ) from e
