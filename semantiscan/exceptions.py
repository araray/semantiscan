# semantiscan/exceptions.py
"""
Custom exception hierarchy for semantiscan.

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
    └── TemplateError            -- Prompt template failures

References:
    - SEMANTISCAN_SPECIFICATION.md Section 4 (Module Structure)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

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
        code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.__class__.__name__
        self.details = details or {}
        self.cause = cause

    def to_dict(self) -> Dict[str, Any]:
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
        file_path: Optional[str] = None,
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
        strategy: Optional[str] = None,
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
