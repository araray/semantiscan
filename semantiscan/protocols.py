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

from typing import Any, Protocol, runtime_checkable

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
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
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

    async def warm_up(self) -> None:
        """Optionally preload heavy embedding resources before first use."""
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
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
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
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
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
        ids: list[str] | None = None,
        filters: dict[str, Any] | None = None,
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
        ids: list[str],
    ) -> list[dict[str, Any]]:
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

    async def list_collections(self) -> list[str]:
        """List all available collections.

        Returns:
            Sorted list of collection names. Empty list if no
            collections exist.
        """
        ...

    async def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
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

    async def collection_info(self, name: str) -> dict[str, Any]:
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
        system: str | None = None,
        session_id: str | None = None,
        enable_rag: bool = False,
        save_session: bool = False,
        stream: bool = False,
        provider: str | None = None,
        model: str | None = None,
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


# =============================================================================
# GRAPH STORE PROTOCOL
# =============================================================================


@runtime_checkable
class GraphStoreProtocol(Protocol):
    """Backend-agnostic graph store interface.

    Provides a unified contract for graph traversal, path-finding,
    vertex/edge management, and health checks.  Both the MetaStore-based
    graph (default) and the ArangoDB adapter (optional) implement
    this protocol.

    Implementations:
        - ``MetaStoreGraphAdapter``  — wraps MetaStoreProtocol (default)
        - ``ArangoDBAdapter``        — wraps python-arango (Phase 9B)

    All methods are async.  When a backend is synchronous (SQLite),
    the adapter wraps calls using the default executor.

    Invariants (§94.3):
        - GS-INV-1: ``traverse()`` never returns more than ``expansion_limit`` results.
        - GS-INV-2: ``traverse(direction="outgoing")`` returns only outgoing edges.
        - GS-INV-3: ``find_paths()`` returns paths sorted by hop count.
        - GS-INV-4: ``find_paths()`` detects cycles (no duplicate vertices in a path).
        - GS-INV-5: ``traverse(as_of=...)`` filters by temporal bounds.
        - GS-INV-6: ``upsert_vertex()`` is idempotent.
        - GS-INV-7: ``upsert_edge()`` is idempotent.
        - GS-INV-8: ``delete_vertex(cascade_edges=True)`` removes connected edges.
        - GS-INV-9: Both backends return dicts with identical field names.

    References:
        - Spec §94: The GraphStoreProtocol
        - Spec §96: MetaStore Graph Backend (Default)
        - Spec §97: ArangoDB Graph Backend (Optional)
    """

    async def traverse(
        self,
        entity_id: str,
        *,
        rel_types: list[str] | None = None,
        direction: str = "both",
        max_depth: int = 2,
        expansion_limit: int = 50,
        min_confidence: float = 0.0,
        as_of: str | None = None,
    ) -> list[dict[str, Any]]:
        """Traverse the graph from a seed entity.

        Returns a list of neighbor dicts, each containing:
            entity_id (str), natural_key (str), entity_type (str),
            rel_type (str), direction (str), depth (int),
            confidence (float), properties (dict).

        Args:
            entity_id:       Starting entity UUID.
            rel_types:       Edge types to follow (None = all).
            direction:       ``"outgoing"``, ``"incoming"``, or ``"both"``.
            max_depth:       Maximum traversal depth.
            expansion_limit: Maximum results to return (GS-INV-1).
            min_confidence:  Minimum edge confidence filter.
            as_of:           ISO timestamp for temporal filtering.

        Returns:
            List of neighbor dicts ordered by depth.
        """
        ...

    async def find_paths(
        self,
        source_id: str,
        target_id: str,
        *,
        max_depth: int = 5,
        rel_types: list[str] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Find shortest paths between two entities.

        Returns a list of paths, each path being a list of
        alternating vertex/edge dicts.

        Returns empty list if no path exists within max_depth.

        Args:
            source_id: Starting entity.
            target_id: Destination entity.
            max_depth: Maximum path length.
            rel_types: Optional edge type filter.

        Returns:
            List of paths (shortest first).
        """
        ...

    async def get_entity(
        self,
        entity_id: str,
        *,
        include_facts: bool = True,
        include_edges: bool = False,
    ) -> dict[str, Any] | None:
        """Retrieve a single entity with optional facts and edges.

        Returns None if entity does not exist.

        Args:
            entity_id:     Entity UUID.
            include_facts: Include resolved facts.
            include_edges: Include direct edges.

        Returns:
            Entity dict or None.
        """
        ...

    async def stats(self) -> dict[str, Any]:
        """Return aggregate graph statistics.

        Returns:
            Dict with vertex_count, edge_count, entity_types,
            edge_types, backend.
        """
        ...

    async def health(self) -> dict[str, Any]:
        """Check graph backend health.

        Returns:
            Dict with status, backend, latency_ms, details.
        """
        ...
