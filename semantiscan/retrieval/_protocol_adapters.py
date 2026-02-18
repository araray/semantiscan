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

    Translates the async protocol methods to the adapter's sync/async
    methods. Only the subset of ``VectorStoreProtocol`` methods actually
    used by the retrieval strategies (``query``) is fully implemented.
    Other methods raise ``NotImplementedError`` to signal that callers
    needing full collection lifecycle should use the real protocol impl.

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
    # Stubs for protocol completeness (not used by retrieval strategies)
    # ------------------------------------------------------------------

    async def add(self, collection, ids, embeddings, documents, metadatas=None):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for add()")

    async def delete(self, collection, ids=None, filters=None):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for delete()")

    async def get(self, collection, ids):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for get()")

    async def count(self, collection):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for count()")

    async def list_collections(self):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for list_collections()")

    async def create_collection(self, name, metadata=None):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for create_collection()")

    async def delete_collection(self, name):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for delete_collection()")

    async def collection_info(self, name):
        """Not used by retrieval strategies."""
        raise NotImplementedError("Use the real VectorStoreProtocol for collection_info()")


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
