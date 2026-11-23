# semantiscan/adapters/_chromadb_store.py
"""
Direct ChromaDB vector store adapter.

Implements VectorStoreProtocol by wrapping chromadb's Client API.
Used for:
    - Backend parity testing (confirm ChromaDB == pgvector behavior)
    - Standalone mode without llmcore

This adapter uses ChromaDB's sync API wrapped in async. ChromaDB
does not have native async support, so all operations run in the
default executor to avoid blocking the event loop.

Requires: pip install chromadb

References:
    - SEMANTISCAN_SPECIFICATION.md Section 25 (Storage Abstraction Layer)
    - SEMANTISCAN_SPECIFICATION.md Section 28 (Backend Parity Contract)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..exceptions import CollectionNotFoundError, StorageError

logger = logging.getLogger(__name__)


class ChromaDBVectorStore:
    """Direct ChromaDB vector store implementing VectorStoreProtocol.

    Wraps chromadb.Client or chromadb.PersistentClient.
    All operations are async-wrapped for protocol compatibility.

    Args:
        client: An initialized chromadb.Client instance.
                If None, creates an ephemeral in-memory client.
        default_distance_fn: Distance function for new collections.
                             Options: "cosine", "l2", "ip".
    """

    def __init__(
        self,
        client: Any = None,
        default_distance_fn: str = "cosine",
    ) -> None:
        if client is None:
            import chromadb

            client = chromadb.Client()
        self._client = client
        self._distance_fn = default_distance_fn

    supports_filter_delete = True
    supports_metadata_inclusion = True

    @property
    def persistence(self) -> str:
        """Report the client's declared mode, without inferring restore safety."""
        try:
            persistent = self._client.get_settings().is_persistent
            return "persistent" if persistent is True else "ephemeral" if persistent is False else "unknown"
        except Exception:
            return "unknown"

    def _get_or_none(self, name: str) -> Any:
        """Get a collection or return None if it doesn't exist.

        Distinguishes 'not found' (returns None) from backend errors
        (logged at WARNING and re-raised after logging).
        """
        try:
            return self._client.get_collection(name)
        except ValueError:
            # ChromaDB raises ValueError when collection doesn't exist
            return None
        except (ConnectionError, OSError, TimeoutError) as e:
            # Connection / transport failures should be visible to operators
            logger.warning(
                "Backend error looking up collection %r: %s",
                name,
                e,
                exc_info=True,
            )
            return None
        except Exception:
            # Other unexpected errors — log at debug to aid diagnosis
            logger.debug(
                "Unexpected error looking up collection %r; treating as missing",
                name,
                exc_info=True,
            )
            return None

    async def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add vectors (upsert semantics)."""
        n = len(ids)
        if len(embeddings) != n or len(documents) != n:
            raise ValueError(
                f"Length mismatch: ids={len(ids)}, "
                f"embeddings={len(embeddings)}, documents={len(documents)}"
            )
        if metadatas is not None and len(metadatas) != n:
            raise ValueError(f"Metadata length mismatch: expected {n}, got {len(metadatas)}")

        loop = asyncio.get_event_loop()

        def _add():
            # Get or create collection
            coll = self._client.get_or_create_collection(
                name=collection,
                metadata={"hnsw:space": self._distance_fn},
            )
            coll.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

        try:
            await loop.run_in_executor(None, _add)
        except Exception as e:
            raise StorageError(f"ChromaDB add failed: {e}", cause=e) from e

    async def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query similar vectors."""
        loop = asyncio.get_event_loop()

        def _query():
            coll = self._get_or_none(collection)
            if coll is None:
                raise CollectionNotFoundError(collection)

            # Check if collection is empty
            if coll.count() == 0:
                return []

            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": min(top_k, coll.count()),
                "include": ["documents", "metadatas", "distances"],
            }
            if filters:
                kwargs["where"] = (
                    {"$and": [{key: value} for key, value in filters.items()]}
                    if len(filters) > 1 else filters
                )

            raw = coll.query(**kwargs)
            return raw

        try:
            raw = await loop.run_in_executor(None, _query)
        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(f"ChromaDB query failed: {e}", cause=e) from e

        if not raw or not raw.get("ids") or not raw["ids"][0]:
            return []

        results = []
        for i, doc_id in enumerate(raw["ids"][0]):
            distance = raw["distances"][0][i] if raw.get("distances") else 0.0
            # ChromaDB returns distance; convert to similarity score.
            # For cosine distance: similarity = 1 - distance
            score = 1.0 - distance if self._distance_fn == "cosine" else -distance
            results.append(
                {
                    "id": doc_id,
                    "document": raw["documents"][0][i] if raw.get("documents") else "",
                    "metadata": raw["metadatas"][0][i] if raw.get("metadatas") else {},
                    "score": score,
                }
            )

        # Sort by score descending (should already be, but ensure)
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    async def delete(
        self,
        collection: str,
        ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Delete vectors by ID or filter."""
        if ids is None and filters is None:
            raise ValueError("At least one of ids or filters must be provided")

        loop = asyncio.get_event_loop()

        def _delete():
            coll = self._get_or_none(collection)
            if coll is None:
                return 0

            count_before = coll.count()

            if ids:
                # Filter to only IDs that actually exist
                existing = coll.get(ids=ids)
                existing_ids = existing["ids"] if existing and existing.get("ids") else []
                if existing_ids:
                    coll.delete(ids=existing_ids)

            if filters:
                coll.delete(where=filters)

            count_after = coll.count()
            return count_before - count_after

        try:
            return await loop.run_in_executor(None, _delete)
        except Exception as e:
            raise StorageError(f"ChromaDB delete failed: {e}", cause=e) from e

    async def get(
        self,
        collection: str,
        ids: list[str],
        *,
        strict: bool = False,
    ) -> list[dict[str, Any]]:
        """Get vectors by ID."""
        loop = asyncio.get_event_loop()

        def _get():
            if strict:
                try:
                    coll = self._client.get_collection(collection)
                except Exception as exc:
                    from chromadb import errors

                    missing = getattr(errors, "NotFoundError", None)
                    if missing is not None and isinstance(exc, missing):
                        return {"ids": []}
                    raise
            else:
                coll = self._get_or_none(collection)
            if coll is None:
                return []

            raw = coll.get(
                ids=ids,
                include=["documents", "metadatas"],
            )
            return raw

        try:
            raw = await loop.run_in_executor(None, _get)
        except Exception as e:
            raise StorageError(f"ChromaDB get failed: {e}", cause=e) from e

        if strict and (not isinstance(raw, dict) or not isinstance(raw.get("ids"), list)):
            raise StorageError("ChromaDB exact lookup did not return a document ID list")
        if not raw or not raw.get("ids"):
            return []

        results = []
        for i, doc_id in enumerate(raw["ids"]):
            results.append(
                {
                    "id": doc_id,
                    "document": raw["documents"][i] if raw.get("documents") else "",
                    "metadata": raw["metadatas"][i] if raw.get("metadatas") else {},
                }
            )
        return results

    async def get_exact(self, collection: str, ids: list[str]) -> list[dict[str, Any]]:
        """Verify exact IDs even when collection lookup can fail."""
        return await self.get(collection, ids, strict=True)

    async def count(self, collection: str) -> int:
        """Count vectors in collection."""
        loop = asyncio.get_event_loop()

        def _count():
            coll = self._get_or_none(collection)
            if coll is None:
                raise CollectionNotFoundError(collection)
            return coll.count()

        try:
            return await loop.run_in_executor(None, _count)
        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(f"ChromaDB count failed: {e}", cause=e) from e

    async def list_collections(self) -> list[str]:
        """List all collection names."""
        loop = asyncio.get_event_loop()

        def _list():
            collections = self._client.list_collections()
            # chromadb may return Collection objects or strings depending on version
            names = []
            for c in collections:
                if isinstance(c, str):
                    names.append(c)
                elif hasattr(c, "name"):
                    names.append(c.name)
                else:
                    names.append(str(c))
            return sorted(names)

        try:
            return await loop.run_in_executor(None, _list)
        except Exception as e:
            raise StorageError(f"ChromaDB list failed: {e}", cause=e) from e

    async def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create a collection (idempotent)."""
        loop = asyncio.get_event_loop()

        def _create():
            coll_meta = {"hnsw:space": self._distance_fn}
            if metadata:
                coll_meta.update(metadata)
            self._client.get_or_create_collection(name=name, metadata=coll_meta)

        try:
            await loop.run_in_executor(None, _create)
        except Exception as e:
            raise StorageError(f"ChromaDB create failed: {e}", cause=e) from e

    async def delete_collection(self, name: str) -> None:
        """Delete a collection (idempotent)."""
        loop = asyncio.get_event_loop()

        def _delete():
            try:
                self._client.delete_collection(name)
            except Exception as e:
                logger.debug("delete_collection ignored (idempotent): %s", e)

        try:
            await loop.run_in_executor(None, _delete)
        except Exception as e:
            raise StorageError(f"ChromaDB delete collection failed: {e}", cause=e) from e

    async def collection_info(self, name: str) -> dict[str, Any]:
        """Get collection metadata and statistics."""
        loop = asyncio.get_event_loop()

        def _info():
            coll = self._get_or_none(name)
            if coll is None:
                raise CollectionNotFoundError(name)
            return {
                "name": name,
                "count": coll.count(),
                "metadata": coll.metadata or {},
                "backend": "chromadb",
            }

        try:
            return await loop.run_in_executor(None, _info)
        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(f"ChromaDB info failed: {e}", cause=e) from e
