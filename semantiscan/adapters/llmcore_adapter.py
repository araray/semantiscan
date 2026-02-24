# semantiscan/adapters/llmcore_adapter.py
"""
LLMCore adapter: bridges semantiscan protocols to llmcore's async API.

This adapter implements all four semantiscan protocols by delegating
to the corresponding llmcore subsystems:

    EmbedderProtocol  →  llmcore.EmbeddingManager
    VectorStoreProtocol  →  llmcore.StorageManager.vector_storage
    LLMProtocol  →  llmcore.chat()
    TokenizerProtocol  →  llmcore token counting utilities

Design:
    - All adapters are thin wrappers — no business logic, just translation
    - LLMCore instance is injected via constructor (no global state)
    - Graceful error translation: llmcore exceptions → semantiscan exceptions
    - Each adapter is independently instantiable for testing

Usage:
    from llmcore import LLMCore
    from semantiscan.adapters.llmcore_adapter import (
        LLMCoreEmbedderAdapter,
        LLMCoreVectorStoreAdapter,
        LLMCoreLLMAdapter,
        LLMCoreTokenizerAdapter,
        create_adapters_from_llmcore,
    )

    llm = await LLMCore.create(...)

    # Individual adapters
    embedder = LLMCoreEmbedderAdapter(llm)
    storage = LLMCoreVectorStoreAdapter(llm)

    # Or all at once
    adapters = create_adapters_from_llmcore(llm)
    embedder = adapters["embedder"]

References:
    - SEMANTISCAN_SPECIFICATION.md Section 49 (External RAG Pattern)
    - SEMANTISCAN_SPECIFICATION.md Section 50 (Embedding Operations)
    - SEMANTISCAN_SPECIFICATION.md Section 52 (Storage Operations)
    - Storage_System_Spec_v2r0.md (Integration of SemantiScan with LLMCore)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..exceptions import (
    CollectionNotFoundError,
    EmbeddingError,
    LLMError,
    StorageConnectionError,
    StorageError,
)

if TYPE_CHECKING:
    # Avoid hard dependency on llmcore at import time.
    # The actual llmcore types are only used for type hints.
    pass

logger = logging.getLogger(__name__)


# =============================================================================
# EMBEDDER ADAPTER
# =============================================================================


class LLMCoreEmbedderAdapter:
    """Implements EmbedderProtocol by delegating to llmcore's EmbeddingManager.

    This adapter calls llmcore's embedding generation methods,
    translating between semantiscan's batch-oriented embed() interface
    and llmcore's generate_embedding/generate_embeddings API.

    Args:
        llmcore_instance: An initialized LLMCore instance.
        model_override: Optional embedding model name to override
                        the default configured in llmcore.

    Raises:
        ValueError: If llmcore_instance has no embedding manager.
    """

    def __init__(
        self,
        llmcore_instance: Any,
        model_override: str | None = None,
    ) -> None:
        self._llmcore = llmcore_instance
        self._model_override = model_override

        # Validate that embedding manager is available
        if not hasattr(llmcore_instance, "_embedding_manager"):
            raise ValueError(
                "LLMCore instance does not have an embedding manager. "
                "Ensure LLMCore was created with embedding support enabled."
            )
        self._embedding_manager = llmcore_instance._embedding_manager
        self._cached_dimension: int | None = None

    async def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Generate embeddings via llmcore's EmbeddingManager.

        Args:
            texts: Texts to embed.
            model: Optional model override (takes precedence over
                   constructor-level model_override).

        Returns:
            List of embedding vectors.

        Raises:
            EmbeddingError: If embedding generation fails.
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("Cannot embed empty text list")

        # Resolve model identifier: call-site > constructor > llmcore default
        effective_model = model or self._model_override

        try:
            # llmcore's EmbeddingManager exposes generate_embeddings for batch
            embeddings = await self._embedding_manager.generate_embeddings(
                texts, model_identifier=effective_model
            )

            # Cache dimension from first successful call
            if embeddings and self._cached_dimension is None:
                self._cached_dimension = len(embeddings[0])

            return embeddings

        except Exception as e:
            logger.error(f"Embedding generation failed: {e}", exc_info=True)
            raise EmbeddingError(
                f"Failed to generate embeddings: {e}",
                cause=e,
                details={"text_count": len(texts)},
            ) from e

    @property
    def dimension(self) -> int:
        """Return embedding dimension from llmcore's embedding manager.

        Returns:
            Embedding vector dimension.

        Raises:
            EmbeddingError: If dimension cannot be determined.
        """
        # Try cached value first
        if self._cached_dimension is not None:
            return self._cached_dimension

        # Try to get from embedding manager
        if hasattr(self._embedding_manager, "dimension"):
            dim = self._embedding_manager.dimension
            if dim:
                self._cached_dimension = dim
                return dim

        # Try to get from the active model
        if hasattr(self._embedding_manager, "_active_model"):
            model = self._embedding_manager._active_model
            if hasattr(model, "dimension"):
                dim = model.dimension
                if dim:
                    self._cached_dimension = dim
                    return dim

        raise EmbeddingError(
            "Cannot determine embedding dimension. "
            "Call embed() first or configure the model explicitly."
        )


# =============================================================================
# VECTOR STORE ADAPTER
# =============================================================================


class LLMCoreVectorStoreAdapter:
    """Implements VectorStoreProtocol by delegating to llmcore's vector storage.

    This adapter wraps llmcore's StorageManager.vector_storage backend
    (ChromaDB or pgvector), translating between semantiscan's
    collection-centric interface and llmcore's ContextDocument-based API.

    The adapter handles the impedance mismatch:
    - semantiscan uses raw dicts + separate arrays (ids, embeddings, documents)
    - llmcore uses ContextDocument objects

    Args:
        llmcore_instance: An initialized LLMCore instance.

    Raises:
        StorageConnectionError: If llmcore has no storage manager or
                                vector storage is not initialized.
    """

    def __init__(self, llmcore_instance: Any) -> None:
        self._llmcore = llmcore_instance

        # Validate storage availability
        if not hasattr(llmcore_instance, "_storage_manager"):
            raise StorageConnectionError(
                "LLMCore instance does not have a storage manager. "
                "Ensure LLMCore was created with storage support."
            )
        self._storage_manager = llmcore_instance._storage_manager

    @property
    def _vector_storage(self) -> Any:
        """Get the vector storage backend (lazy access)."""
        vs = self._storage_manager.vector_storage
        if vs is None:
            raise StorageConnectionError(
                "Vector storage backend is not initialized. Check storage configuration."
            )
        return vs

    async def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add vectors to a collection via llmcore's vector storage.

        Translates to ContextDocument objects and calls
        vector_storage.add_documents().

        Raises:
            StorageError: If the add operation fails.
            ValueError: If input arrays have mismatched lengths.
        """
        # Validate input consistency
        n = len(ids)
        if len(embeddings) != n or len(documents) != n:
            raise ValueError(
                f"Input length mismatch: ids={len(ids)}, "
                f"embeddings={len(embeddings)}, documents={len(documents)}"
            )
        if metadatas is not None and len(metadatas) != n:
            raise ValueError(f"Metadata length mismatch: expected {n}, got {len(metadatas)}")

        try:
            # Import ContextDocument from llmcore
            from llmcore.models import ContextDocument

            context_docs = []
            for i in range(n):
                meta = metadatas[i] if metadatas else {}
                doc = ContextDocument(
                    id=ids[i],
                    content=documents[i],
                    embedding=embeddings[i],
                    metadata=meta,
                )
                context_docs.append(doc)

            await self._vector_storage.add_documents(context_docs, collection_name=collection)

        except ImportError:
            raise StorageError("llmcore package not found. Install with: pip install llmcore")
        except Exception as e:
            logger.error(
                f"Failed to add {n} documents to collection '{collection}': {e}",
                exc_info=True,
            )
            raise StorageError(
                f"Add documents failed: {e}",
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
        """Query similar vectors via llmcore's similarity_search.

        Returns:
            List of result dicts with id, document, metadata, score.

        Raises:
            StorageError: If query fails.
        """
        try:
            results = await self._vector_storage.similarity_search(
                query_embedding=query_embedding,
                k=top_k,
                collection_name=collection,
                filter_metadata=filters,
            )

            # Convert ContextDocument results to plain dicts
            output = []
            for doc in results:
                result_dict = {
                    "id": doc.id if hasattr(doc, "id") else "",
                    "document": doc.content if hasattr(doc, "content") else "",
                    "metadata": doc.metadata if hasattr(doc, "metadata") else {},
                    "score": doc.score if hasattr(doc, "score") else 0.0,
                }
                output.append(result_dict)

            return output

        except Exception as e:
            logger.error(
                f"Query failed on collection '{collection}': {e}",
                exc_info=True,
            )
            raise StorageError(
                f"Query failed: {e}",
                cause=e,
                details={"collection": collection, "top_k": top_k},
            ) from e

    async def delete(
        self,
        collection: str,
        ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Delete vectors from a collection.

        Returns:
            Number of documents deleted.

        Raises:
            StorageError: If deletion fails.
            ValueError: If neither ids nor filters provided.
        """
        if ids is None and filters is None:
            raise ValueError("At least one of ids or filters must be provided")

        try:
            if ids:
                result = await self._vector_storage.delete_documents(
                    document_ids=ids,
                    collection_name=collection,
                )
                # llmcore returns bool; we return count
                return len(ids) if result else 0
            else:
                # Filter-based deletion — may not be supported by all backends
                logger.warning("Filter-based deletion may not be supported by all backends")
                return 0

        except Exception as e:
            logger.error(
                f"Delete failed on collection '{collection}': {e}",
                exc_info=True,
            )
            raise StorageError(
                f"Delete failed: {e}",
                cause=e,
                details={"collection": collection, "ids": ids},
            ) from e

    async def get(
        self,
        collection: str,
        ids: list[str],
    ) -> list[dict[str, Any]]:
        """Get vectors by ID.

        Returns:
            List of result dicts. Missing IDs are skipped.

        Raises:
            StorageError: If retrieval fails.
        """
        try:
            # Try the get_documents method if available
            vs = self._vector_storage
            if hasattr(vs, "get_documents"):
                docs = await vs.get_documents(ids, collection_name=collection)
                return [
                    {
                        "id": doc.id if hasattr(doc, "id") else "",
                        "document": doc.content if hasattr(doc, "content") else "",
                        "metadata": doc.metadata if hasattr(doc, "metadata") else {},
                    }
                    for doc in docs
                ]
            else:
                # The underlying vector storage does not expose a
                # get_documents() method.  There is no reliable
                # general-purpose fallback through similarity_search
                # (ID ≠ metadata, zero-vector hacks are backend-
                # specific), so we raise explicitly rather than
                # silently returning an empty list — which would
                # cause callers to incorrectly believe the documents
                # do not exist.
                raise NotImplementedError(
                    "The current vector storage backend does not support "
                    "get_documents().  ID-based document retrieval requires a "
                    "backend that exposes this method (e.g. ChromaDB ≥ 0.4, "
                    "pgvector_enhanced).  Requested IDs: "
                    f"{ids[:5]}{'...' if len(ids) > 5 else ''}"
                )

        except NotImplementedError:
            raise  # Capability gap — propagate without wrapping.
        except Exception as e:
            raise StorageError(
                f"Get documents failed: {e}",
                cause=e,
                details={"collection": collection, "ids": ids},
            ) from e

    async def count(self, collection: str) -> int:
        """Count vectors in a collection.

        Returns:
            Number of vectors.

        Raises:
            CollectionNotFoundError: If collection doesn't exist.
        """
        try:
            info = await self.collection_info(collection)
            return info.get("count", 0)
        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(
                f"Count failed: {e}",
                cause=e,
                details={"collection": collection},
            ) from e

    async def list_collections(self) -> list[str]:
        """List all available collections.

        Returns:
            Sorted list of collection names.
        """
        try:
            vs = self._vector_storage
            # Handle different method names across backends
            if hasattr(vs, "list_collections"):
                result = await vs.list_collections()
            elif hasattr(vs, "list_collection_names"):
                result = await vs.list_collection_names()
            else:
                logger.warning("Vector storage has no list_collections method")
                return []
            return sorted(result) if result else []

        except Exception as e:
            raise StorageError(f"List collections failed: {e}", cause=e) from e

    async def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create a new collection (idempotent).

        Raises:
            StorageError: If creation fails.
        """
        try:
            vs = self._vector_storage
            if hasattr(vs, "create_collection"):
                await vs.create_collection(name, metadata=metadata)
            elif hasattr(vs, "ensure_collection"):
                await vs.ensure_collection(name)
            else:
                # Some backends auto-create on first add
                logger.debug(
                    f"Backend has no explicit create_collection; "
                    f"collection '{name}' will be created on first add."
                )

        except Exception as e:
            raise StorageError(
                f"Create collection failed: {e}",
                cause=e,
                details={"collection": name},
            ) from e

    async def delete_collection(self, name: str, *, force: bool = False) -> None:
        """Delete an entire collection (idempotent).

        Args:
            name: Collection name.
            force: If True, delete even if collection contains documents.
                   Required by pgvector backend for non-empty collections.

        Raises:
            StorageError: If deletion fails.
        """
        try:
            vs = self._vector_storage
            if hasattr(vs, "delete_collection"):
                # Pass force if the backend accepts it (pgvector does)
                import inspect

                sig = inspect.signature(vs.delete_collection)
                if "force" in sig.parameters:
                    await vs.delete_collection(name, force=force)
                else:
                    await vs.delete_collection(name)
            else:
                logger.warning(
                    f"Backend has no delete_collection; collection '{name}' cannot be deleted."
                )

        except Exception as e:
            raise StorageError(
                f"Delete collection failed: {e}",
                cause=e,
                details={"collection": name},
            ) from e

    async def collection_info(self, name: str) -> dict[str, Any]:
        """Get collection metadata and statistics.

        Returns:
            Dict with name, count, metadata, and backend fields.
            When the storage backend does not record the embedding model
            (e.g. collections created before model tracking was added),
            the current embedding configuration from llmcore is used as
            a fallback so that ``index status`` can always display the
            model name.

        Raises:
            CollectionNotFoundError: If collection doesn't exist.
        """
        try:
            # Try llmcore's get_rag_collection_info first
            if hasattr(self._llmcore, "get_rag_collection_info"):
                info = await self._llmcore.get_rag_collection_info(name)
                if info is None:
                    raise CollectionNotFoundError(name)
                # Inject backend type if not already present
                if "backend" not in info:
                    info["backend"] = self._detect_backend()
                # Supplement missing embedding model info from config.
                # Use direct assignment (not setdefault) because
                # get_rag_collection_info returns the key with value None
                # for old collections, and setdefault only acts when the
                # key is absent — not when the value is None.
                if not info.get("embedding_model"):
                    model, provider = self._resolve_embedding_model_from_config()
                    if model:
                        info["embedding_model"] = model
                    if provider:
                        info["embedding_model_provider"] = provider
                return info

            # Fallback: check if collection exists in list
            collections = await self.list_collections()
            if name not in collections:
                raise CollectionNotFoundError(name)

            model, provider = self._resolve_embedding_model_from_config()
            return {
                "name": name,
                "count": 0,
                "metadata": {},
                "backend": self._detect_backend(),
                "embedding_model": model,
                "embedding_model_provider": provider,
            }

        except CollectionNotFoundError:
            raise
        except Exception as e:
            raise StorageError(
                f"Collection info failed: {e}",
                cause=e,
                details={"collection": name},
            ) from e

    def _resolve_embedding_model_from_config(self) -> tuple[str | None, str | None]:
        """Extract the current embedding model name and provider from llmcore config.

        Returns:
            ``(model_name, provider)`` tuple; either may be ``None``.
        """
        try:
            cfg = self._llmcore.config
            model_id: str | None = cfg.get("llmcore.default_embedding_model")
            if not model_id:
                return (None, None)
            if ":" in model_id:
                parts = model_id.split(":", 1)
                return (parts[1], parts[0])
            # No prefix → sentence-transformers
            return (model_id, "sentence-transformers")
        except Exception:
            return (None, None)

    def _detect_backend(self) -> str:
        """Detect the vector storage backend type from llmcore's storage manager.

        Returns:
            Backend identifier string (e.g. 'pgvector', 'chromadb') or 'unknown'.
        """
        try:
            vs = self._storage_manager.vector_storage
            if vs is None:
                return "unknown"
            class_name = type(vs).__name__.lower()
            if "pgvector" in class_name or "postgres" in class_name:
                return "pgvector"
            if "chroma" in class_name:
                return "chromadb"
            return "unknown"
        except Exception:
            return "unknown"


# =============================================================================
# LLM ADAPTER
# =============================================================================


class LLMCoreLLMAdapter:
    """Implements LLMProtocol by delegating to llmcore.chat().

    All calls use enable_rag=False by default (external RAG pattern).

    Args:
        llmcore_instance: An initialized LLMCore instance.
        default_provider: Optional default provider override.
        default_model: Optional default model override.
    """

    def __init__(
        self,
        llmcore_instance: Any,
        default_provider: str | None = None,
        default_model: str | None = None,
    ) -> None:
        self._llmcore = llmcore_instance
        self._default_provider = default_provider
        self._default_model = default_model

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
        """Send a chat message via llmcore.

        Args:
            message: User message.
            system: Optional system prompt.
            session_id: Optional session for follow-ups.
            enable_rag: Always False for external RAG pattern.
            save_session: Whether to persist conversation.
            stream: Streaming mode (not typically used internally).
            provider: Provider override.
            model: Model override.

        Returns:
            LLM response text.

        Raises:
            LLMError: If the LLM call fails.
        """
        # IP-AUDIT-0009: streaming is not implemented — fail explicitly
        if stream:
            raise NotImplementedError(
                "Streaming is not supported by semantiscan's LLM adapter. "
                "Pass stream=False or omit the parameter."
            )

        try:
            # Build kwargs for llmcore.chat()
            kwargs: dict[str, Any] = {
                "message": message,
                "enable_rag": enable_rag,
                "save_session": save_session,
            }

            if system is not None:
                kwargs["system_message"] = system
            if session_id is not None:
                kwargs["session_id"] = session_id

            # Provider/model resolution: explicit > adapter default > llmcore default
            effective_provider = provider or self._default_provider
            effective_model = model or self._default_model
            if effective_provider:
                kwargs["provider_name"] = effective_provider
            if effective_model:
                kwargs["model_name"] = effective_model

            response = await self._llmcore.chat(**kwargs)
            return response if isinstance(response, str) else str(response)

        except Exception as e:
            logger.error(f"LLM chat failed: {e}", exc_info=True)
            raise LLMError(
                f"LLM chat failed: {e}",
                cause=e,
                details={"provider": provider, "model": model},
            ) from e


# =============================================================================
# TOKENIZER ADAPTER
# =============================================================================


class LLMCoreTokenizerAdapter:
    """Implements TokenizerProtocol using llmcore's token counting.

    Uses llmcore's token counting utilities if available,
    with a fallback to a simple word-based estimator.

    Args:
        llmcore_instance: An initialized LLMCore instance.
    """

    def __init__(self, llmcore_instance: Any) -> None:
        self._llmcore = llmcore_instance

    def count_tokens(self, text: str) -> int:
        """Count tokens using llmcore's tokenizer.

        Falls back to a word-based estimate (tokens ≈ words * 1.3)
        if no tokenizer is available.

        Args:
            text: Text to count tokens for.

        Returns:
            Token count (non-negative).
        """
        if not text:
            return 0

        try:
            # Try llmcore's count_tokens method
            if hasattr(self._llmcore, "count_tokens"):
                return self._llmcore.count_tokens(text)

            # Try context manager's token counting
            if hasattr(self._llmcore, "_context_manager"):
                cm = self._llmcore._context_manager
                if hasattr(cm, "count_tokens"):
                    return cm.count_tokens(text)

        except Exception as e:
            logger.debug(f"Token counting via llmcore failed: {e}")

        # Fallback: word-based estimate (~1.3 tokens per word for English)
        return int(len(text.split()) * 1.3)


# =============================================================================
# FACTORY FUNCTION
# =============================================================================


def create_adapters_from_llmcore(
    llmcore_instance: Any,
    *,
    embedding_model: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Create all protocol adapters from a single llmcore instance.

    This is the recommended way to initialize semantiscan's backend
    adapters when llmcore is available.

    Args:
        llmcore_instance: An initialized LLMCore instance.
        embedding_model: Optional embedding model override.
        provider: Optional LLM provider override.
        model: Optional LLM model override.

    Returns:
        Dict with keys: "embedder", "storage", "llm", "tokenizer".

    Raises:
        ValueError: If llmcore_instance is None.
    """
    if llmcore_instance is None:
        raise ValueError("llmcore_instance must not be None")

    return {
        "embedder": LLMCoreEmbedderAdapter(llmcore_instance, model_override=embedding_model),
        "storage": LLMCoreVectorStoreAdapter(llmcore_instance),
        "llm": LLMCoreLLMAdapter(llmcore_instance, default_provider=provider, default_model=model),
        "tokenizer": LLMCoreTokenizerAdapter(llmcore_instance),
    }
