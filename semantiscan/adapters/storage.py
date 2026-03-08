# semantiscan/adapters/storage.py
"""
**DEPRECATED** — Use :mod:`semantiscan.adapters.llmcore_adapter` instead.

This module is retained for backward compatibility and will be removed
in **v1.0**.  New code should use ``llmcore_adapter`` or the public
:func:`semantiscan.api.retrieve` / :func:`semantiscan.api.index_codebase`
entry-points.

Storage adapter for llmcore integration.

This module provides adapter classes that allow semantiscan to use vector
storage services without tight coupling to specific implementations:

1. LLMCoreStorageAdapter - Delegates to llmcore's storage_manager
2. StandaloneStorageAdapter - Direct ChromaDB usage for standalone mode

The adapters implement StorageAdapterProtocol to ensure consistent interfaces.

Usage:
    # With llmcore (recommended)
    from semantiscan.adapters import get_storage_adapter
    adapter = get_storage_adapter(llmcore_instance=my_llmcore)
    adapter.add_documents("collection", texts, embeddings, metadata)

    # Standalone mode (requires chromadb package)
    adapter = get_storage_adapter()
    adapter.add_documents("collection", texts, embeddings, metadata)
"""

from __future__ import annotations

import warnings as _warnings

_warnings.warn(
    "semantiscan.adapters.storage is deprecated; "
    "use semantiscan.adapters.llmcore_adapter instead. "
    "This module will be removed in v1.0.",
    DeprecationWarning,
    stacklevel=2,
)

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class StorageAdapterProtocol(Protocol):
    """Protocol defining the storage adapter interface.

    All storage adapters must implement these methods to ensure
    consistent usage across different backends.
    """

    def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
        embedding_dimension: int | None = None,
    ) -> bool:
        """Create a new collection.

        Args:
            name: Collection name.
            metadata: Optional collection metadata.
            embedding_dimension: Dimension of embeddings (for validation).

        Returns:
            True if created successfully, False if already exists.
        """
        ...

    def delete_collection(self, name: str) -> bool:
        """Delete a collection.

        Args:
            name: Collection name to delete.

        Returns:
            True if deleted, False if not found.
        """
        ...

    def list_collections(self) -> list[str]:
        """List all collection names.

        Returns:
            List of collection names.
        """
        ...

    def add_documents(
        self,
        collection: str,
        texts: list[str],
        embeddings: list[list[float]],
        metadata: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]:
        """Add documents to a collection.

        Args:
            collection: Collection name.
            texts: Document texts.
            embeddings: Pre-computed embeddings.
            metadata: Optional metadata per document.
            ids: Optional document IDs (generated if not provided).

        Returns:
            List of document IDs.
        """
        ...

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query similar documents.

        Args:
            collection: Collection name.
            query_embedding: Query vector.
            top_k: Number of results to return.
            filter_metadata: Optional metadata filter.

        Returns:
            List of results with 'id', 'text', 'metadata', 'score' keys.
        """
        ...

    def delete_documents(
        self,
        collection: str,
        ids: list[str] | None = None,
        filter_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Delete documents from a collection.

        Args:
            collection: Collection name.
            ids: Optional list of IDs to delete.
            filter_metadata: Optional metadata filter for deletion.

        Returns:
            Number of documents deleted.
        """
        ...

    def get_collection_stats(self, collection: str) -> dict[str, Any]:
        """Get collection statistics.

        Args:
            collection: Collection name.

        Returns:
            Dict with 'count', 'metadata', etc.
        """
        ...


class LLMCoreStorageAdapter:
    """Storage adapter that delegates to llmcore's storage system.

    This adapter wraps llmcore's storage_manager or vector_client to provide
    vector storage operations. It handles the translation between semantiscan's
    interface and llmcore's async API.

    Attributes:
        llmcore: The llmcore instance providing storage services.
        _storage_manager: Reference to llmcore's storage manager.
    """

    def __init__(self, llmcore_instance: Any) -> None:
        """Initialize the adapter with an llmcore instance.

        Args:
            llmcore_instance: An initialized llmcore instance with storage capabilities.

        Raises:
            ValueError: If llmcore instance doesn't support storage operations.
        """
        self.llmcore = llmcore_instance
        self._storage_manager = None

        # Try to get storage manager from llmcore
        if hasattr(llmcore_instance, "storage_manager"):
            self._storage_manager = llmcore_instance.storage_manager
        elif hasattr(llmcore_instance, "get_storage_manager"):
            self._storage_manager = llmcore_instance.get_storage_manager()
        elif hasattr(llmcore_instance, "vector_client"):
            self._storage_manager = llmcore_instance.vector_client

        if self._storage_manager is None:
            logger.warning(
                "llmcore instance doesn't have storage_manager, storage operations may not work"
            )

    def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
        embedding_dimension: int | None = None,
    ) -> bool:
        """Create a collection via llmcore."""
        try:
            if hasattr(self._storage_manager, "create_collection"):
                self._storage_manager.create_collection(
                    name=name,
                    metadata=metadata,
                    dimension=embedding_dimension,
                )
                return True
            elif hasattr(self._storage_manager, "get_or_create_collection"):
                self._storage_manager.get_or_create_collection(name, metadata=metadata)
                return True
            else:
                logger.warning("Storage manager doesn't support create_collection")
                return False
        except Exception as e:
            if "already exists" in str(e).lower():
                return False
            logger.error(f"Failed to create collection {name}: {e}")
            raise

    def delete_collection(self, name: str) -> bool:
        """Delete a collection via llmcore."""
        try:
            if hasattr(self._storage_manager, "delete_collection"):
                self._storage_manager.delete_collection(name)
                return True
            else:
                logger.warning("Storage manager doesn't support delete_collection")
                return False
        except Exception as e:
            if "not found" in str(e).lower():
                return False
            logger.error(f"Failed to delete collection {name}: {e}")
            raise

    def list_collections(self) -> list[str]:
        """List all collections via llmcore."""
        try:
            if hasattr(self._storage_manager, "list_collections"):
                collections = self._storage_manager.list_collections()
                # Handle different return formats
                if collections and isinstance(collections[0], str):
                    return collections
                elif collections and hasattr(collections[0], "name"):
                    return [c.name for c in collections]
                return list(collections)
            else:
                logger.warning("Storage manager doesn't support list_collections")
                return []
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []

    def add_documents(
        self,
        collection: str,
        texts: list[str],
        embeddings: list[list[float]],
        metadata: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]:
        """Add documents via llmcore."""
        import uuid

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]

        if metadata is None:
            metadata = [{} for _ in texts]

        try:
            if hasattr(self._storage_manager, "add"):
                self._storage_manager.add(
                    collection_name=collection,
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadata,
                )
            elif hasattr(self._storage_manager, "upsert"):
                self._storage_manager.upsert(
                    collection_name=collection,
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadata,
                )
            else:
                # Try direct collection access
                coll = self._storage_manager.get_collection(collection)
                coll.add(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadata,
                )
            return ids
        except Exception as e:
            logger.error(f"Failed to add documents to {collection}: {e}")
            raise

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query similar documents via llmcore."""
        try:
            results = []

            if hasattr(self._storage_manager, "query"):
                raw_results = self._storage_manager.query(
                    collection_name=collection,
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where=filter_metadata,
                )

                # Normalize results to standard format
                if isinstance(raw_results, dict):
                    ids = raw_results.get("ids", [[]])[0]
                    documents = raw_results.get("documents", [[]])[0]
                    metadatas = raw_results.get("metadatas", [[]])[0]
                    distances = raw_results.get("distances", [[]])[0]

                    for i, doc_id in enumerate(ids):
                        results.append(
                            {
                                "id": doc_id,
                                "text": documents[i] if i < len(documents) else "",
                                "metadata": metadatas[i] if i < len(metadatas) else {},
                                "score": 1.0 - distances[i] if i < len(distances) else 0.0,
                            }
                        )
            else:
                # Try direct collection access
                coll = self._storage_manager.get_collection(collection)
                raw_results = coll.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where=filter_metadata,
                )

                ids = raw_results.get("ids", [[]])[0]
                documents = raw_results.get("documents", [[]])[0]
                metadatas = raw_results.get("metadatas", [[]])[0]
                distances = raw_results.get("distances", [[]])[0]

                for i, doc_id in enumerate(ids):
                    results.append(
                        {
                            "id": doc_id,
                            "text": documents[i] if i < len(documents) else "",
                            "metadata": metadatas[i] if i < len(metadatas) else {},
                            "score": 1.0 - distances[i] if i < len(distances) else 0.0,
                        }
                    )

            return results
        except Exception as e:
            logger.error(f"Failed to query {collection}: {e}")
            return []

    def delete_documents(
        self,
        collection: str,
        ids: list[str] | None = None,
        filter_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Delete documents via llmcore."""
        try:
            if hasattr(self._storage_manager, "delete"):
                self._storage_manager.delete(
                    collection_name=collection,
                    ids=ids,
                    where=filter_metadata,
                )
                return len(ids) if ids else 0
            else:
                coll = self._storage_manager.get_collection(collection)
                coll.delete(ids=ids, where=filter_metadata)
                return len(ids) if ids else 0
        except Exception as e:
            logger.error(f"Failed to delete documents from {collection}: {e}")
            return 0

    def get_collection_stats(self, collection: str) -> dict[str, Any]:
        """Get collection stats via llmcore."""
        try:
            if hasattr(self._storage_manager, "get_collection"):
                coll = self._storage_manager.get_collection(collection)
                return {
                    "count": coll.count() if hasattr(coll, "count") else 0,
                    "name": collection,
                    "metadata": coll.metadata if hasattr(coll, "metadata") else {},
                }
            return {"count": 0, "name": collection, "metadata": {}}
        except Exception as e:
            logger.error(f"Failed to get stats for {collection}: {e}")
            return {"count": 0, "name": collection, "metadata": {}, "error": str(e)}

    # -------------------------------------------------------------------------
    # Phase 5 Compatibility Methods (Incremental Indexer, Retrievers)
    # -------------------------------------------------------------------------

    async def query_async(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Async query interface (Phase 5 compatibility).

        Args:
            collection: Collection name.
            query_embedding: Query vector.
            top_k: Number of results.
            filter: Optional metadata filter.

        Returns:
            List of results with 'id', 'document', 'content', 'metadata', 'score'.
        """
        # Use sync method - most ChromaDB operations are sync anyway
        results = self.query(collection, query_embedding, top_k, filter)
        # Ensure 'document' and 'content' keys exist for Phase 5 compatibility
        for r in results:
            if "document" not in r and "text" in r:
                r["document"] = r["text"]
            if "content" not in r:
                r["content"] = r.get("document", r.get("text", ""))
        return results

    async def add_async(
        self,
        collection: str,
        documents: list[dict[str, Any]],
    ) -> list[str]:
        """Async add interface (Phase 5 compatibility).

        Takes a list of document dicts instead of separate lists.

        Args:
            collection: Collection name.
            documents: List of dicts with 'id', 'document', 'embedding', 'metadata'.

        Returns:
            List of document IDs.
        """
        if not documents:
            return []

        ids = [d.get("id", "") for d in documents]
        texts = [d.get("document", d.get("content", "")) for d in documents]
        embeddings = [d.get("embedding", []) for d in documents]
        metadata = [d.get("metadata", {}) for d in documents]

        return self.add_documents(collection, texts, embeddings, metadata, ids)

    async def delete_async(
        self,
        collection: str,
        ids: list[str],
    ) -> int:
        """Async delete interface (Phase 5 compatibility).

        Args:
            collection: Collection name.
            ids: List of document IDs to delete.

        Returns:
            Number of documents deleted.
        """
        return self.delete_documents(collection, ids)

    def add(
        self,
        collection: str,
        documents: list[dict[str, Any]],
    ) -> list[str]:
        """Sync add with Phase 5 document format.

        Args:
            collection: Collection name.
            documents: List of dicts with 'id', 'document', 'embedding', 'metadata'.

        Returns:
            List of document IDs.
        """
        if not documents:
            return []

        ids = [d.get("id", "") for d in documents]
        texts = [d.get("document", d.get("content", "")) for d in documents]
        embeddings = [d.get("embedding", []) for d in documents]
        metadata = [d.get("metadata", {}) for d in documents]

        return self.add_documents(collection, texts, embeddings, metadata, ids)

    def delete(
        self,
        collection: str,
        ids: list[str],
    ) -> int:
        """Sync delete (Phase 5 compatibility alias).

        Args:
            collection: Collection name.
            ids: List of document IDs to delete.

        Returns:
            Number of documents deleted.
        """
        return self.delete_documents(collection, ids)


class StandaloneStorageAdapter:
    """Storage adapter using ChromaDB directly without llmcore.

    This adapter provides vector storage using ChromaDB when llmcore
    is not available. Useful for standalone semantiscan usage.

    Attributes:
        client: ChromaDB client instance.
        persist_directory: Directory for persistent storage (optional).
    """

    def __init__(
        self,
        persist_directory: str | None = None,
        in_memory: bool = True,
    ) -> None:
        """Initialize the standalone storage adapter.

        Args:
            persist_directory: Directory for persistent storage.
            in_memory: If True and no persist_directory, use in-memory storage.

        Raises:
            ImportError: If chromadb is not installed.
        """
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as e:
            raise ImportError(
                "chromadb package required for standalone storage. "
                "Install with: pip install semantiscan[standalone]"
            ) from e

        self.persist_directory = persist_directory

        # ":memory:" is a sentinel for ephemeral storage — treat it the
        # same as in_memory=True so ChromaDB doesn't create a literal
        # ':memory:/' directory on disk.
        if persist_directory and persist_directory not in (":memory:", ""):
            settings = Settings(
                persist_directory=persist_directory,
                anonymized_telemetry=False,
            )
            self.client = chromadb.Client(settings)
        else:
            self.client = chromadb.Client()

        logger.info(
            f"Initialized standalone storage adapter "
            f"(persist={persist_directory}, in_memory={in_memory})"
        )

    def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
        embedding_dimension: int | None = None,
    ) -> bool:
        """Create a collection in ChromaDB."""
        try:
            collection_metadata = metadata or {}
            if embedding_dimension:
                collection_metadata["embedding_dimension"] = embedding_dimension

            self.client.create_collection(
                name=name,
                metadata=collection_metadata if collection_metadata else None,
            )
            return True
        except Exception as e:
            if "already exists" in str(e).lower():
                return False
            logger.error(f"Failed to create collection {name}: {e}")
            raise

    def delete_collection(self, name: str) -> bool:
        """Delete a collection from ChromaDB."""
        try:
            self.client.delete_collection(name)
            return True
        except Exception as e:
            if "does not exist" in str(e).lower() or "not found" in str(e).lower():
                return False
            logger.error(f"Failed to delete collection {name}: {e}")
            raise

    def list_collections(self) -> list[str]:
        """List all collections in ChromaDB."""
        try:
            collections = self.client.list_collections()
            return [c.name for c in collections]
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []

    def add_documents(
        self,
        collection: str,
        texts: list[str],
        embeddings: list[list[float]],
        metadata: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]:
        """Add documents to a ChromaDB collection."""
        import uuid

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]

        if metadata is None:
            metadata = [{} for _ in texts]

        try:
            coll = self.client.get_or_create_collection(collection)
            coll.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadata,
            )
            return ids
        except Exception as e:
            logger.error(f"Failed to add documents to {collection}: {e}")
            raise

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query similar documents from ChromaDB."""
        try:
            coll = self.client.get_collection(collection)
            raw_results = coll.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata,
            )

            results = []
            ids = raw_results.get("ids", [[]])[0]
            documents = raw_results.get("documents", [[]])[0]
            metadatas = raw_results.get("metadatas", [[]])[0]
            distances = raw_results.get("distances", [[]])[0]

            for i, doc_id in enumerate(ids):
                results.append(
                    {
                        "id": doc_id,
                        "text": documents[i] if i < len(documents) else "",
                        "metadata": metadatas[i] if i < len(metadatas) else {},
                        "score": 1.0 - distances[i] if i < len(distances) else 0.0,
                    }
                )

            return results
        except Exception as e:
            logger.error(f"Failed to query {collection}: {e}")
            return []

    def delete_documents(
        self,
        collection: str,
        ids: list[str] | None = None,
        filter_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Delete documents from ChromaDB collection."""
        try:
            coll = self.client.get_collection(collection)
            coll.delete(ids=ids, where=filter_metadata)
            return len(ids) if ids else 0
        except Exception as e:
            logger.error(f"Failed to delete documents from {collection}: {e}")
            return 0

    def get_collection_stats(self, collection: str) -> dict[str, Any]:
        """Get collection statistics from ChromaDB."""
        try:
            coll = self.client.get_collection(collection)
            return {
                "count": coll.count(),
                "name": collection,
                "metadata": coll.metadata or {},
            }
        except Exception as e:
            logger.error(f"Failed to get stats for {collection}: {e}")
            return {"count": 0, "name": collection, "metadata": {}, "error": str(e)}

    # -------------------------------------------------------------------------
    # Phase 5 Compatibility Methods (Incremental Indexer, Retrievers)
    # -------------------------------------------------------------------------

    async def query_async(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Async query interface (Phase 5 compatibility).

        Args:
            collection: Collection name.
            query_embedding: Query vector.
            top_k: Number of results.
            filter: Optional metadata filter.

        Returns:
            List of results with 'id', 'document', 'content', 'metadata', 'score'.
        """
        results = self.query(collection, query_embedding, top_k, filter)
        for r in results:
            if "document" not in r and "text" in r:
                r["document"] = r["text"]
            if "content" not in r:
                r["content"] = r.get("document", r.get("text", ""))
        return results

    async def add_async(
        self,
        collection: str,
        documents: list[dict[str, Any]],
    ) -> list[str]:
        """Async add interface (Phase 5 compatibility).

        Args:
            collection: Collection name.
            documents: List of dicts with 'id', 'document', 'embedding', 'metadata'.

        Returns:
            List of document IDs.
        """
        if not documents:
            return []

        ids = [d.get("id", "") for d in documents]
        texts = [d.get("document", d.get("content", "")) for d in documents]
        embeddings = [d.get("embedding", []) for d in documents]
        metadata = [d.get("metadata", {}) for d in documents]

        return self.add_documents(collection, texts, embeddings, metadata, ids)

    async def delete_async(
        self,
        collection: str,
        ids: list[str],
    ) -> int:
        """Async delete interface (Phase 5 compatibility).

        Args:
            collection: Collection name.
            ids: List of document IDs to delete.

        Returns:
            Number of documents deleted.
        """
        return self.delete_documents(collection, ids)

    def add(
        self,
        collection: str,
        documents: list[dict[str, Any]],
    ) -> list[str]:
        """Sync add with Phase 5 document format.

        Args:
            collection: Collection name.
            documents: List of dicts with 'id', 'document', 'embedding', 'metadata'.

        Returns:
            List of document IDs.
        """
        if not documents:
            return []

        ids = [d.get("id", "") for d in documents]
        texts = [d.get("document", d.get("content", "")) for d in documents]
        embeddings = [d.get("embedding", []) for d in documents]
        metadata = [d.get("metadata", {}) for d in documents]

        return self.add_documents(collection, texts, embeddings, metadata, ids)

    def delete(
        self,
        collection: str,
        ids: list[str],
    ) -> int:
        """Sync delete (Phase 5 compatibility alias).

        Args:
            collection: Collection name.
            ids: List of document IDs to delete.

        Returns:
            Number of documents deleted.
        """
        return self.delete_documents(collection, ids)


def get_storage_adapter(
    llmcore_instance: Any | None = None,
    persist_directory: str | None = None,
    in_memory: bool = True,
) -> StorageAdapterProtocol:
    """Factory function to get the appropriate storage adapter.

    Returns an LLMCoreStorageAdapter if llmcore_instance is provided,
    otherwise returns a StandaloneStorageAdapter.

    Args:
        llmcore_instance: Optional llmcore instance for delegation.
        persist_directory: Directory for persistent storage (standalone mode).
        in_memory: Use in-memory storage if no persist_directory (standalone mode).

    Returns:
        A storage adapter implementing StorageAdapterProtocol.

    Examples:
        # With llmcore
        adapter = get_storage_adapter(llmcore_instance=my_llmcore)

        # Standalone with persistence
        adapter = get_storage_adapter(persist_directory="./chroma_data")

        # Standalone in-memory
        adapter = get_storage_adapter()
    """
    if llmcore_instance is not None:
        logger.info("Using LLMCore storage adapter")
        return LLMCoreStorageAdapter(llmcore_instance)
    else:
        logger.info("Using standalone storage adapter (ChromaDB)")
        return StandaloneStorageAdapter(
            persist_directory=persist_directory,
            in_memory=in_memory,
        )
