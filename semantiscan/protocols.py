# semantiscan/protocols.py
"""
Protocols defining what semantiscan needs from its backends.

These protocols ensure semantiscan is testable in isolation
and can work with any compatible backend, not just llmcore.
They form the contract between semantiscan's strategy layer
and the infrastructure layer (llmcore, standalone, mocks).

Design principles:
    - All protocols are async-first (per spec P6)
    - All protocols are runtime_checkable for isinstance() support
    - Methods use explicit keyword arguments for clarity
    - Return types are concrete (not Any) wherever possible

Usage:
    # Type-check an adapter against the protocol
    def configure_retrieval(embedder: EmbedderProtocol, storage: VectorStoreProtocol):
        assert isinstance(embedder, EmbedderProtocol)
        results = await storage.query(...)

References:
    - SEMANTISCAN_SPECIFICATION.md Section 3.2 (Integration Contracts)
    - SEMANTISCAN_SPECIFICATION.md Section 46 (Protocol-Based Integration)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

# =============================================================================
# EMBEDDING PROTOCOL
# =============================================================================


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Protocol for embedding generation.

    Semantiscan uses this to generate vector embeddings for both
    documents (during indexing) and queries (during retrieval).
    The llmcore adapter implements this by delegating to
    llmcore's EmbeddingManager.

    The embed() method accepts a list of texts for efficient
    batching — even single texts should be wrapped in a list.

    Attributes:
        dimension: The dimensionality of the embedding vectors produced.
    """

    async def embed(
        self,
        texts: List[str],
        *,
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """Generate embeddings for a list of texts.

        Args:
            texts: Texts to embed. Must not be empty.
            model: Optional model override. If None, the default
                   embedding model configured in the backend is used.

        Returns:
            List of embedding vectors, one per input text.
            Each vector has length == self.dimension.

        Raises:
            EmbeddingError: If embedding generation fails.
            ValueError: If texts is empty.
        """
        ...

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension.

        This must be consistent across all calls for a given model
        configuration. Mixing dimensions in the same collection
        will cause retrieval errors.

        Returns:
            Positive integer representing vector dimensionality.
        """
        ...


# =============================================================================
# VECTOR STORE PROTOCOL
# =============================================================================


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Protocol for vector storage operations.

    This is semantiscan's primary interface for storing and retrieving
    embedded document chunks. Both ChromaDB and pgvector backends
    implement this protocol identically (per the backend parity contract).

    All operations are scoped to a named collection. Collections
    must be created before use (create_collection) or will be
    auto-created on first add() depending on the backend.

    Thread safety: Implementations must be safe for concurrent
    async access from multiple coroutines.
    """

    async def add(
        self,
        collection: str,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add vectors to a collection.

        If an ID already exists, the document is upserted (updated).

        Args:
            collection: Target collection name. Must exist or
                        be auto-created by the backend.
            ids: Unique document IDs. len(ids) == len(embeddings).
            embeddings: Embedding vectors. All must have the same dimension.
            documents: Original text content for each vector.
            metadatas: Optional metadata dicts, one per document.
                       Keys must be strings; values must be str/int/float/bool.

        Raises:
            StorageError: If the add operation fails.
            ValueError: If input arrays have mismatched lengths.
        """
        ...

    async def query(
        self,
        collection: str,
        query_embedding: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Query similar vectors by embedding distance.

        Returns results sorted by similarity (most similar first).

        Args:
            collection: Collection to search.
            query_embedding: Query vector. Must match collection dimension.
            top_k: Maximum number of results to return.
            filters: Optional metadata filters. Format depends on backend:
                     - Simple equality: {"language": "python"}
                     - Backend-specific operators may be supported.

        Returns:
            List of result dicts, each containing:
                - "id" (str): Document ID
                - "document" (str): Original text content
                - "metadata" (dict): Document metadata
                - "score" (float): Similarity score (higher = more similar)
            Ordered by descending score.

        Raises:
            StorageError: If query fails.
            CollectionNotFoundError: If collection doesn't exist.
        """
        ...

    async def delete(
        self,
        collection: str,
        ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Delete vectors from a collection.

        At least one of ids or filters must be provided.

        Args:
            collection: Collection to delete from.
            ids: Optional list of document IDs to delete.
            filters: Optional metadata filters for batch deletion.

        Returns:
            Number of documents actually deleted.

        Raises:
            StorageError: If deletion fails.
            ValueError: If neither ids nor filters provided.
        """
        ...

    async def get(
        self,
        collection: str,
        ids: List[str],
    ) -> List[Dict[str, Any]]:
        """Get vectors by their IDs.

        Args:
            collection: Collection to fetch from.
            ids: Document IDs to retrieve.

        Returns:
            List of result dicts (same format as query results,
            but without score). Missing IDs are silently skipped.

        Raises:
            StorageError: If retrieval fails.
        """
        ...

    async def count(self, collection: str) -> int:
        """Count vectors in a collection.

        Args:
            collection: Collection name.

        Returns:
            Number of vectors in the collection. Returns 0 for
            empty collections.

        Raises:
            CollectionNotFoundError: If collection doesn't exist.
        """
        ...

    async def list_collections(self) -> List[str]:
        """List all available collections.

        Returns:
            Sorted list of collection names. Empty list if no
            collections exist.
        """
        ...

    async def create_collection(
        self,
        name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Create a new collection.

        Idempotent: if collection already exists, this is a no-op.

        Args:
            name: Collection name. Must match [a-zA-Z0-9_-]+.
            metadata: Optional collection-level metadata
                      (e.g., embedding dimension, description).

        Raises:
            StorageError: If creation fails.
            ValueError: If name is invalid.
        """
        ...

    async def delete_collection(self, name: str) -> None:
        """Delete an entire collection and all its vectors.

        Idempotent: if collection doesn't exist, this is a no-op.

        Args:
            name: Collection name to delete.

        Raises:
            StorageError: If deletion fails.
        """
        ...

    async def collection_info(self, name: str) -> Dict[str, Any]:
        """Get collection metadata and statistics.

        Args:
            name: Collection name.

        Returns:
            Dict containing at minimum:
                - "name" (str): Collection name
                - "count" (int): Number of vectors
                - "metadata" (dict): Collection-level metadata
            Backend-specific fields may also be present.

        Raises:
            CollectionNotFoundError: If collection doesn't exist.
        """
        ...


# =============================================================================
# LLM PROTOCOL
# =============================================================================


@runtime_checkable
class LLMProtocol(Protocol):
    """Protocol for LLM chat/completion operations.

    Semantiscan uses this for:
    - RAG answer synthesis (ask command)
    - HyDE hypothetical document generation
    - Query rewriting and expansion
    - Contextual chunk enrichment
    - LLM-based reranking

    All calls use enable_rag=False because semantiscan controls
    its own retrieval pipeline (external RAG pattern, spec P3).
    """

    async def chat(
        self,
        message: str,
        *,
        system: Optional[str] = None,
        session_id: Optional[str] = None,
        enable_rag: bool = False,
        save_session: bool = False,
        stream: bool = False,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> str:
        """Send a chat message and get a response.

        Args:
            message: User message content.
            system: Optional system prompt override.
            session_id: Optional session ID for conversational follow-ups.
            enable_rag: Whether to enable llmcore's internal RAG.
                        Semantiscan always passes False (external RAG).
            save_session: Whether to persist the conversation.
            stream: Whether to use streaming (not used by semantiscan
                    internally, but supported for library consumers).
            provider: Optional provider override (e.g., "openai", "anthropic").
            model: Optional model override (e.g., "gpt-4o-mini").

        Returns:
            LLM response text.

        Raises:
            LLMError: If the LLM call fails.
        """
        ...


# =============================================================================
# TOKENIZER PROTOCOL
# =============================================================================


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Protocol for token counting.

    Used by semantiscan for:
    - Chunk size estimation during ingestion
    - Context window budget management during RAG
    - Prompt template token accounting
    """

    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text string.

        This is a synchronous method because token counting
        is CPU-bound and fast (no I/O needed).

        Args:
            text: Text to count tokens for. Empty string returns 0.

        Returns:
            Non-negative token count.
        """
        ...
