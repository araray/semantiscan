# semantiscan/retrieval/_protocol_adapters.py
"""
Protocol adapter shims for retrieval stack unification.

These thin wrappers bridge the concrete adapter interfaces
(``EmbeddingAdapterProtocol``, ``StorageAdapterProtocol``) used by
``QueryPipeline`` to the abstract protocol interfaces
(``EmbedderProtocol``, ``VectorStoreProtocol``) used by the unified
retrieval strategies in ``semantiscan.retrieval``.

This module is an internal implementation detail of the retrieval
package and should **not** be imported by external consumers.

Why:
    Two separate adapter layers evolved during Phases 1–5:

    1. ``semantiscan.protocols`` — Async-first, used by ``api.py``
       and the Phase 1 retrieval strategies (``retrieval/``).
    2. ``semantiscan.adapters`` — Sync-first with Phase 5 compat
       methods, used by ``QueryPipeline``.

    Rather than merging the adapter layers (which would break
    downstream consumers), these shims provide O(1) delegation
    from one interface to the other.

References:
    - IP-AUDIT-0010: Dual retrieval stacks
    - SEMANTISCAN_SPECIFICATION.md Section 46 (Protocol-Based Integration)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from semantiscan.adapters.embedding import EmbeddingAdapterProtocol
    from semantiscan.adapters.storage import StorageAdapterProtocol

logger = logging.getLogger(__name__)


class EmbedderProtocolShim:
    """Wrap an ``EmbeddingAdapterProtocol`` as ``EmbedderProtocol``.

    Translates:
        ``EmbedderProtocol.embed(texts)``
        → ``EmbeddingAdapterProtocol.generate_embeddings_async(texts)``

    Args:
        adapter: Any object implementing ``EmbeddingAdapterProtocol``.
    """

    def __init__(self, adapter: EmbeddingAdapterProtocol) -> None:
        self._adapter = adapter

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Generate embeddings via the underlying adapter.

        Args:
            texts: Texts to embed.
            model: Ignored (adapter uses its configured model).

        Returns:
            List of embedding vectors, one per input text.
        """
        return await self._adapter.generate_embeddings_async(texts)

    @property
    def dimension(self) -> int:
        """Embedding vector dimension from the underlying adapter."""
        return self._adapter.dimension


class VectorStoreProtocolShim:
    """Wrap a ``StorageAdapterProtocol`` as ``VectorStoreProtocol``.

    Translates async protocol methods to the adapter's sync/async
    methods.  All ``VectorStoreProtocol`` methods are delegated to the
    underlying adapter, with async paths preferred when available.

    The only permanent gap is ``get()`` (document-by-ID retrieval) which
    is only available when the adapter exposes ``get_documents()`` — see
    IP-AUDIT-0005 for details.

    Args:
        adapter: Any object implementing ``StorageAdapterProtocol``.
    """

    def __init__(self, adapter: StorageAdapterProtocol) -> None:
        self._adapter = adapter

    async def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query similar vectors.

        Delegates to the adapter's ``query_async`` if available,
        otherwise falls back to the sync ``query`` method.

        Args:
            collection: Collection to search.
            query_embedding: Query vector.
            top_k: Maximum results.
            filters: Optional metadata filters.

        Returns:
            List of result dicts with id, document, metadata, score.
        """
        # Prefer async path
        if hasattr(self._adapter, "query_async"):
            return await self._adapter.query_async(
                collection=collection,
                query_embedding=query_embedding,
                top_k=top_k,
                filter=filters,
            )
        # Fall back to sync
        return self._adapter.query(
            collection=collection,
            query_embedding=query_embedding,
            top_k=top_k,
            filter_metadata=filters,
        )

    # ------------------------------------------------------------------
    # Lifecycle methods — delegated to the underlying adapter
    # (IP-AUDIT-0001: replaced NotImplementedError stubs)
    # ------------------------------------------------------------------

    async def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add documents via the underlying adapter.

        Prefers the async ``add_async`` path if available, otherwise
        falls back to the sync ``add_documents`` method.

        Args:
            collection: Target collection name.
            ids: Unique document IDs.
            embeddings: Embedding vectors.
            documents: Original text content.
            metadatas: Optional per-document metadata dicts.
        """
        if hasattr(self._adapter, "add_async"):
            # Build Phase-5 style document dicts for add_async
            docs = [
                {
                    "id": id_,
                    "document": doc,
                    "embedding": emb,
                    "metadata": (metadatas[i] if metadatas and i < len(metadatas) else {}),
                }
                for i, (id_, doc, emb) in enumerate(zip(ids, documents, embeddings))
            ]
            await self._adapter.add_async(collection, docs)
        else:
            self._adapter.add_documents(
                collection,
                texts=documents,
                embeddings=embeddings,
                metadata=metadatas,
                ids=ids,
            )

    async def delete(
        self,
        collection: str,
        ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Delete documents via the underlying adapter.

        Args:
            collection: Collection to delete from.
            ids: Optional list of document IDs.
            filters: Optional metadata filters.

        Returns:
            Number of documents deleted.
        """
        if hasattr(self._adapter, "delete_async") and ids is not None:
            return await self._adapter.delete_async(collection, ids)
        return self._adapter.delete_documents(collection, ids=ids, filter_metadata=filters)

    async def get(
        self,
        collection: str,
        ids: list[str],
        *,
        strict: bool = False,
    ) -> list[dict[str, Any]]:
        """Get documents by ID.

        Delegates to the adapter's ``get_documents`` (plural), falling back
        to ``get_document`` (singular, iterated) if only the latter exists.
        Raises :class:`NotImplementedError` when neither is available.

        Args:
            collection: Collection to fetch from.
            ids: Document IDs to retrieve.

        Returns:
            List of result dicts (``id``, ``document``, ``metadata``).

        Raises:
            NotImplementedError: If the backend does not support
                ID-based retrieval via either method.
        """
        # Strategy 1: plural get_documents
        if hasattr(self._adapter, "get_documents"):
            return self._adapter.get_documents(collection, ids)

        # Strategy 2: singular get_document iterated (IP-AUDIT-0005 fallback)
        if hasattr(self._adapter, "get_document"):
            results: list[dict[str, Any]] = []
            for doc_id in ids:
                try:
                    doc = self._adapter.get_document(collection, doc_id)
                    if doc is not None:
                        results.append(
                            {
                                "id": doc.get("id", doc_id) if isinstance(doc, dict) else doc_id,
                                "document": doc.get("document", "")
                                if isinstance(doc, dict)
                                else "",
                                "metadata": doc.get("metadata", {})
                                if isinstance(doc, dict)
                                else {},
                            }
                        )
                except Exception as e:
                    if strict:
                        raise
                    logger.debug("get_document(%s) failed, skipping: %s", doc_id, e)
            return results

        logger.warning(
            "get() not supported by this storage adapter (%s). "
            "Document-by-ID retrieval requires a backend that exposes "
            "get_documents() or get_document() (e.g., ChromaDB).",
            type(self._adapter).__name__,
        )
        raise NotImplementedError(
            f"The storage adapter {type(self._adapter).__name__} does not "
            f"support get_documents() or get_document(). Use a backend with "
            f"native ID-based retrieval (e.g., ChromaDB) for this operation."
        )

    async def get_exact(self, collection: str, ids: list[str]) -> list[dict[str, Any]]:
        """Read exact IDs while propagating storage failures."""
        return await self.get(collection, ids, strict=True)

    async def count(self, collection: str) -> int:
        """Count documents in a collection via adapter stats.

        Args:
            collection: Collection name.

        Returns:
            Number of documents in the collection.
        """
        stats = self._adapter.get_collection_stats(collection)
        return stats.get("count", 0)

    async def list_collections(self) -> list[str]:
        """List all collections via the underlying adapter.

        Returns:
            Sorted list of collection names.
        """
        return self._adapter.list_collections()

    async def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create a collection via the underlying adapter.

        Args:
            name: Collection name.
            metadata: Optional collection-level metadata.
        """
        self._adapter.create_collection(name, metadata=metadata)

    async def delete_collection(self, name: str) -> None:
        """Delete a collection via the underlying adapter.

        Args:
            name: Collection to delete.
        """
        self._adapter.delete_collection(name)

    async def collection_info(self, name: str) -> dict[str, Any]:
        """Get collection info via the underlying adapter.

        Args:
            name: Collection name.

        Returns:
            Dict with ``name``, ``count``, ``metadata`` keys.
        """
        stats = self._adapter.get_collection_stats(name)
        # Normalise to VectorStoreProtocol contract
        if "name" not in stats:
            stats["name"] = name
        return stats


class LLMProtocolShim:
    """Wrap an llmcore instance as ``LLMProtocol``.

    The llmcore instance's ``chat()`` method is already async and
    compatible with ``LLMProtocol``. This shim simply ensures the
    ``enable_rag=False`` contract is enforced.

    Args:
        llmcore_instance: An initialized llmcore instance.
    """

    def __init__(self, llmcore_instance: Any) -> None:
        self._llmcore = llmcore_instance

    async def chat(
        self,
        message: str,
        *,
        system: str | None = None,
        session_id: str | None = None,
        enable_rag: bool = False,
        save_session: bool = False,
        stream: bool = False,
        provider: str | None = None,
        model: str | None = None,
    ) -> str:
        """Delegate to llmcore.chat with external RAG pattern enforced.

        Args:
            message: User message content.
            system: Optional system prompt.
            session_id: Optional session ID.
            enable_rag: Always False (external RAG pattern).
            save_session: Whether to persist conversation.
            stream: Streaming mode (not used by retrieval).
            provider: Optional provider override.
            model: Optional model override.

        Returns:
            LLM response text.
        """
        kwargs: dict[str, Any] = {
            "enable_rag": False,  # Always enforce external RAG pattern
        }
        if stream:
            # Stream from llmcore and collect the full response
            kwargs["stream"] = True
            if system is not None:
                kwargs["system"] = system
            if session_id is not None:
                kwargs["session_id"] = session_id
            if save_session:
                kwargs["save_session"] = save_session
            if provider is not None:
                kwargs["provider_name"] = provider
            if model is not None:
                kwargs["model_name"] = model
            response = await self._llmcore.chat(message, **kwargs)
            if hasattr(response, "__aiter__"):
                chunks: list[str] = []
                async for chunk in response:
                    chunks.append(chunk if isinstance(chunk, str) else str(chunk))
                return "".join(chunks)
            return response if isinstance(response, str) else str(response)
        if system is not None:
            kwargs["system"] = system
        if session_id is not None:
            kwargs["session_id"] = session_id
        if save_session:
            kwargs["save_session"] = save_session
        if provider is not None:
            kwargs["provider_name"] = provider
        if model is not None:
            kwargs["model_name"] = model

        return await self._llmcore.chat(message, **kwargs)
