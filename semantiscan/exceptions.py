# semantiscan/exceptions.py
"""
Custom exception hierarchy for semantiscan (§212.1-212.3).

All semantiscan-specific exceptions inherit from SemantiscanError,
which itself inherits from Exception. This allows callers to catch
all semantiscan errors with a single except clause while still
enabling fine-grained handling.

Exception hierarchy:
    SemantiscanError
    ├── ConfigurationError      -- Config validation / loading failures
    ├── StorageError             -- Vector store operation failures
    │   ├── CollectionNotFoundError
    │   ├── CollectionExistsError
    │   └── StorageConnectionError
    ├── EmbeddingError           -- Embedding generation failures
    │   └── DimensionMismatchError
    ├── ChunkingError            -- Chunking / parsing failures
    │   └── UnsupportedLanguageError
    ├── RetrievalError           -- Retrieval pipeline failures
    │   └── NoResultsError
    ├── LLMError                 -- LLM call failures
    ├── IndexingError            -- Indexing pipeline failures
    │   └── IncrementalStateError
    ├── TemplateError            -- Prompt template failures
    ├── MetadataStoreError       -- MetaStore v2 operation failures
    │   ├── EntityNotFoundError
    │   ├── NamespaceConflictError
    │   └── MigrationError
    ├── CognitiveMemoryError     -- Cognitive memory failures (alias: MemoryError_)
    │   ├── MemoryCapacityError
    │   └── ConsolidationError
    ├── GraphError               -- Graph operation failures
    │   ├── GraphConnectionError
    │   └── CyclicDependencyError
    ├── MCPError                 -- MCP server/tool failures
    │   ├── MCPToolExecutionError
    │   └── MCPTransportError
    ├── EvaluationError          -- Evaluation/benchmark failures
    └── GitIngestionError        -- Git-specific ingestion failures

References:
    - §212.1 Exception Tree
    - §212.2 Error Code Registry
    - §212.3 v1.0 Exception Additions
"""

from __future__ import annotations

from typing import Any

# =============================================================================
# BASE EXCEPTION
# =============================================================================


class SemantiscanError(Exception):
    """Base exception for all semantiscan errors.

    All semantiscan exceptions carry a human-readable message,
    an optional error code for programmatic handling, and an
    optional details dict for context.

    Args:
        message: Human-readable error description.
        code: Optional error code string (e.g., "STORAGE_WRITE_FAILED").
        details: Optional dict with additional context.
        cause: Optional underlying exception.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.__class__.__name__
        self.details = details or {}
        self.cause = cause

    def to_dict(self) -> dict[str, Any]:
        """Serialize exception to dict for JSON output / logging.

        Returns:
            Dict with error, code, message, and details keys.
        """
        return {
            "error": self.__class__.__name__,
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.message!r}, code={self.code!r})"


# =============================================================================
# CONFIGURATION ERRORS
# =============================================================================


class ConfigurationError(SemantiscanError):
    """Raised when configuration is invalid or cannot be loaded.

    Examples:
        - Missing required config keys
        - Invalid config values
        - Config file not found
        - Schema validation failure
    """

    pass


# =============================================================================
# STORAGE ERRORS
# =============================================================================


class StorageError(SemantiscanError):
    """Base exception for vector store operation failures.

    Raised when any storage operation (add, query, delete, etc.)
    fails at the backend level.
    """

    pass


class CollectionNotFoundError(StorageError):
    """Raised when a requested collection does not exist.

    Args:
        collection_name: Name of the missing collection.
    """

    def __init__(self, collection_name: str, **kwargs: Any) -> None:
        super().__init__(
            f"Collection not found: {collection_name!r}",
            code="COLLECTION_NOT_FOUND",
            details={"collection": collection_name},
            **kwargs,
        )
        self.collection_name = collection_name


class CollectionExistsError(StorageError):
    """Raised when creating a collection that already exists (non-idempotent mode).

    Args:
        collection_name: Name of the existing collection.
    """

    def __init__(self, collection_name: str, **kwargs: Any) -> None:
        super().__init__(
            f"Collection already exists: {collection_name!r}",
            code="COLLECTION_EXISTS",
            details={"collection": collection_name},
            **kwargs,
        )
        self.collection_name = collection_name


class StorageConnectionError(StorageError):
    """Raised when the storage backend is unreachable or misconfigured.

    Examples:
        - PostgreSQL connection refused
        - ChromaDB path not writable
        - pgvector extension not installed
    """

    pass


# =============================================================================
# EMBEDDING ERRORS
# =============================================================================


class EmbeddingError(SemantiscanError):
    """Raised when embedding generation fails.

    Examples:
        - Embedding API rate limit
        - Model not found
        - Input text too long for model
    """

    pass


class DimensionMismatchError(EmbeddingError):
    """Raised when embedding dimensions don't match the collection.

    Args:
        expected: Expected dimension from the collection.
        actual: Actual dimension from the embedding.
    """

    def __init__(self, expected: int, actual: int, **kwargs: Any) -> None:
        super().__init__(
            f"Embedding dimension mismatch: expected {expected}, got {actual}",
            code="DIMENSION_MISMATCH",
            details={"expected": expected, "actual": actual},
            **kwargs,
        )
        self.expected = expected
        self.actual = actual


# =============================================================================
# CHUNKING ERRORS
# =============================================================================


class ChunkingError(SemantiscanError):
    """Raised when chunking / parsing operations fail.

    Examples:
        - Tree-sitter parse failure
        - File encoding errors
        - Chunk too large after splitting
    """

    pass


class UnsupportedLanguageError(ChunkingError):
    """Raised when no chunker is available for a file's language.

    Args:
        language: The unsupported language identifier.
        file_path: Path to the file that triggered the error.
    """

    def __init__(
        self,
        language: str,
        file_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        msg = f"Unsupported language: {language!r}"
        if file_path:
            msg += f" (file: {file_path})"
        super().__init__(
            msg,
            code="UNSUPPORTED_LANGUAGE",
            details={"language": language, "file_path": file_path},
            **kwargs,
        )
        self.language = language
        self.file_path = file_path


# =============================================================================
# RETRIEVAL ERRORS
# =============================================================================


class RetrievalError(SemantiscanError):
    """Raised when retrieval pipeline operations fail.

    Examples:
        - All retrieval strategies failed
        - Reranking failure
        - Query routing error
    """

    pass


class NoResultsError(RetrievalError):
    """Raised when retrieval returns zero results.

    This is typically not a hard error but may be raised in strict mode
    or used to signal that the query should be retried with different
    parameters.

    Args:
        query: The query that produced no results.
        strategy: The retrieval strategy used.
    """

    def __init__(
        self,
        query: str,
        strategy: str | None = None,
        **kwargs: Any,
    ) -> None:
        msg = f"No results found for query: {query!r}"
        if strategy:
            msg += f" (strategy: {strategy})"
        super().__init__(
            msg,
            code="NO_RESULTS",
            details={"query": query, "strategy": strategy},
            **kwargs,
        )
        self.query = query
        self.strategy = strategy


# =============================================================================
# LLM ERRORS
# =============================================================================


class LLMError(SemantiscanError):
    """Raised when LLM operations fail.

    Examples:
        - Provider API error
        - Rate limiting
        - Context length exceeded
        - Model not available
    """

    pass


# =============================================================================
# INDEXING ERRORS
# =============================================================================


class IndexingError(SemantiscanError):
    """Raised when indexing pipeline operations fail.

    Examples:
        - File discovery failure
        - Batch embedding failure
        - State persistence failure
    """

    pass


class IncrementalStateError(IndexingError):
    """Raised when incremental index state is corrupted or unreadable.

    Args:
        state_path: Path to the state file that caused the error.
    """

    def __init__(self, state_path: str, **kwargs: Any) -> None:
        super().__init__(
            f"Corrupted incremental index state: {state_path!r}",
            code="INCREMENTAL_STATE_ERROR",
            details={"state_path": state_path},
            **kwargs,
        )
        self.state_path = state_path


# =============================================================================
# TEMPLATE ERRORS
# =============================================================================


class TemplateError(SemantiscanError):
    """Raised when prompt template operations fail.

    Examples:
        - Template file not found
        - Missing required placeholder
        - Template syntax error
    """

    pass


# =============================================================================
# METADATA STORE ERRORS (§212.1, Phase 7A+)
# =============================================================================


class MetadataStoreError(SemantiscanError):
    """Raised when MetaStore v2 operations fail.

    Covers CRUD, migration, and namespace resolution failures
    in the MetaStore subsystem.

    Default code: ``METASTORE_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "METASTORE_ERROR")
        super().__init__(message, **kwargs)


class EntityNotFoundError(MetadataStoreError):
    """Raised when an entity lookup returns no results.

    Args:
        entity_id: The entity ID that was not found.

    Default code: ``ENTITY_NOT_FOUND``
    """

    def __init__(self, entity_id: str, **kwargs: Any) -> None:
        super().__init__(
            f"Entity not found: {entity_id!r}",
            code="ENTITY_NOT_FOUND",
            details={"entity_id": entity_id, **(kwargs.pop("details", None) or {})},
            **kwargs,
        )
        self.entity_id = entity_id


class NamespaceConflictError(MetadataStoreError):
    """Raised when namespace resolution encounters conflicting facts.

    Args:
        entity_id: The entity with conflicting facts.
        key: The fact key that conflicts.
        namespaces: The namespaces that conflict.

    Default code: ``NAMESPACE_CONFLICT``
    """

    def __init__(
        self,
        entity_id: str,
        key: str | None = None,
        namespaces: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        parts = [f"Namespace conflict for entity {entity_id!r}"]
        if key:
            parts.append(f"key={key!r}")
        if namespaces:
            parts.append(f"namespaces={namespaces!r}")
        super().__init__(
            ", ".join(parts),
            code="NAMESPACE_CONFLICT",
            details={
                "entity_id": entity_id,
                "key": key,
                "namespaces": namespaces,
                **(kwargs.pop("details", None) or {}),
            },
            **kwargs,
        )
        self.entity_id = entity_id
        self.key = key
        self.namespaces = namespaces


class MigrationError(MetadataStoreError):
    """Raised when a MetaStore schema migration fails.

    Args:
        migration_id: Identifier of the failed migration (e.g., ``"0001_init"``).

    Default code: ``MIGRATION_ERROR``
    """

    def __init__(self, migration_id: str, **kwargs: Any) -> None:
        super().__init__(
            f"Migration failed: {migration_id!r}",
            code="MIGRATION_ERROR",
            details={"migration_id": migration_id, **(kwargs.pop("details", None) or {})},
            **kwargs,
        )
        self.migration_id = migration_id


# =============================================================================
# COGNITIVE MEMORY ERRORS (§212.1, Phase 7C)
# =============================================================================


class CognitiveMemoryError(SemantiscanError):
    """Raised when cognitive memory operations fail.

    Covers working/core/episodic/semantic tier failures,
    consolidation errors, and memory service lifecycle issues.

    Default code: ``MEMORY_ERROR``

    Note:
        Named ``CognitiveMemoryError`` to avoid shadowing Python's
        built-in ``MemoryError``.  Aliased as ``MemoryError`` in
        this module's namespace for spec compliance (§212.1).
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "MEMORY_ERROR")
        super().__init__(message, **kwargs)


# Spec §212.1 alias — callers can use either name.
MemoryError_ = CognitiveMemoryError  # noqa: N818  (intentional alias)


class MemoryCapacityError(CognitiveMemoryError):
    """Raised when a memory tier exceeds its capacity.

    Args:
        tier: The tier that overflowed (e.g., ``"working"``, ``"core"``).
        current: Current item count.
        limit: Maximum allowed item count.

    Default code: ``MEMORY_CAPACITY``
    """

    def __init__(
        self,
        tier: str,
        current: int | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        parts = [f"Memory tier {tier!r} capacity exceeded"]
        if current is not None and limit is not None:
            parts.append(f"({current}/{limit})")
        super().__init__(
            " ".join(parts),
            code="MEMORY_CAPACITY",
            details={
                "tier": tier,
                "current": current,
                "limit": limit,
                **(kwargs.pop("details", None) or {}),
            },
            **kwargs,
        )
        self.tier = tier


class ConsolidationError(CognitiveMemoryError):
    """Raised when the memory consolidation pipeline fails.

    Default code: ``CONSOLIDATION_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "CONSOLIDATION_ERROR")
        super().__init__(message, **kwargs)


# =============================================================================
# GRAPH ERRORS (§212.1, Phase 9A)
# =============================================================================


class GraphError(SemantiscanError):
    """Raised when graph operations fail.

    Covers ArangoDB adapter failures, traversal errors, and
    graph construction issues.

    Default code: ``GRAPH_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "GRAPH_ERROR")
        super().__init__(message, **kwargs)


class GraphConnectionError(GraphError):
    """Raised when the graph backend (ArangoDB) is unreachable.

    Default code: ``GRAPH_CONNECTION``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "GRAPH_CONNECTION")
        super().__init__(message, **kwargs)


class CyclicDependencyError(GraphError):
    """Raised when an illegal cycle is detected in the dependency graph.

    Args:
        cycle: The detected cycle as a list of node IDs.

    Default code: ``CYCLIC_DEPENDENCY``
    """

    def __init__(
        self,
        cycle: list[str] | None = None,
        message: str | None = None,
        **kwargs: Any,
    ) -> None:
        msg = message or "Cyclic dependency detected"
        if cycle:
            msg += f": {' -> '.join(cycle)}"
        super().__init__(
            msg,
            code="CYCLIC_DEPENDENCY",
            details={"cycle": cycle, **(kwargs.pop("details", None) or {})},
            **kwargs,
        )
        self.cycle = cycle


# =============================================================================
# MCP ERRORS (§212.1, Phase 8)
# =============================================================================


class MCPError(SemantiscanError):
    """Raised when MCP server or tool operations fail.

    Default code: ``MCP_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "MCP_ERROR")
        super().__init__(message, **kwargs)


class MCPToolExecutionError(MCPError):
    """Raised when an MCP tool execution fails.

    Not to be confused with ``mcp_server.errors.MCPToolError`` which is
    a frozen dataclass for MCP-protocol error payloads.  This is the
    *exception* form for internal raise/catch patterns.

    Default code: ``MCP_TOOL_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "MCP_TOOL_ERROR")
        super().__init__(message, **kwargs)


class MCPTransportError(MCPError):
    """Raised when MCP transport (stdio/SSE) fails.

    Default code: ``MCP_TRANSPORT_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "MCP_TRANSPORT_ERROR")
        super().__init__(message, **kwargs)


# =============================================================================
# EVALUATION ERRORS (§212.1, Phase 5)
# =============================================================================


class EvaluationError(SemantiscanError):
    """Raised when evaluation or benchmark operations fail.

    Default code: ``EVALUATION_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "EVALUATION_ERROR")
        super().__init__(message, **kwargs)


# =============================================================================
# GIT INGESTION ERRORS (§212.1)
# =============================================================================


class GitIngestionError(SemantiscanError):
    """Raised when git-specific ingestion operations fail.

    Covers git clone/fetch failures, commit parsing errors, and
    git-annotated metadata extraction issues.

    Default code: ``GIT_INGESTION_ERROR``
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "GIT_INGESTION_ERROR")
        super().__init__(message, **kwargs)


# =============================================================================
# DOCUMENT EXTRACTION ERRORS (Part XVII — Rich Document Ingestion)
# =============================================================================


class ExtractionError(SemantiscanError):
    """Raised when a document extraction operation fails.

    Covers format-specific parse failures (HTML, PDF, EPUB, DJVU),
    corrupt files, unsupported encryption, and missing extractor
    dependencies.

    Args:
        message: Human-readable error description.
        format: Document format that failed (e.g., ``"pdf"``).
        source_path: Path to the file that failed extraction.

    Default code: ``EXTRACTION_ERROR``
    """

    def __init__(
        self,
        message: str,
        *,
        format: str | None = None,
        source_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        details = kwargs.pop("details", None) or {}
        if format:
            details["format"] = format
        if source_path:
            details["source_path"] = source_path
        kwargs.setdefault("code", "EXTRACTION_ERROR")
        super().__init__(message, details=details, **kwargs)
        self.format = format
        self.source_path = source_path
