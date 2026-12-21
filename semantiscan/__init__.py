# semantiscan/__init__.py
"""
Semantiscan — RAG-powered code intelligence engine.

A library for building Retrieval-Augmented Generation applications
over codebases.  Provides ingestion pipelines, multi-strategy
chunking, hybrid retrieval, and LLM-powered Q&A.

Public surface (Phase 1+):

    Protocols:
        EmbedderProtocol, VectorStoreProtocol, LLMProtocol,
        TokenizerProtocol

    Exceptions:
        SemantiscanError (base), ConfigurationError, StorageError,
        CollectionNotFoundError, EmbeddingError, RetrievalError,
        LLMError, IndexingError, ChunkingError, TemplateError, ...

    Data models:
        RetrievalMethod, RetrievalResult, RetrievalBatch, QueryResult,
        CollectionInfo, IndexStats

    Async API:
        list_collections, collection_info, create_collection,
        delete_collection, retrieve, ask, index_codebase

    Adapters:
        InMemoryVectorStore, SimpleEmbedder, SimpleTokenizer,
        create_adapters_from_llmcore  (when llmcore is available)

Legacy surface (pre-Phase 1, available when full codebase present):

    Pipelines:
        QueryPipeline

    Configuration:
        AppConfig, DatabaseConfig, MetadataStoreConfig,
        EmbeddingsConfig, EmbeddingModelConfig, ChunkingConfig,
        LLMConfig, LLMProviderConfig, RetrievalConfig,
        LoggingConfig, DiscoveryConfig, IngestionConfig,
        IngestionGitConfig

    Data models:
        Chunk, RetrievedChunk

Usage (Phase 1 — protocol-based):

    from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
    from semantiscan.api import retrieve

    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=128)
    batch = await retrieve("auth flow", collection="proj",
                           storage=store, embedder=embedder)

Usage (legacy — pipeline-based):

    from semantiscan import QueryPipeline, AppConfig

    config = AppConfig(**config_dict)
    query_pipeline = QueryPipeline(config)
    result = query_pipeline.run(query="How does auth work?")
"""

from __future__ import annotations

# Async API entry points
from semantiscan.api import (
    ask,
    collection_info,
    create_collection,
    delete_collection,
    index_codebase,
    index_exact_generation,
    read_exact_chunks,
    search_exact_chunks,
    verify_exact_generation,
    list_collections,
    retrieve,
)

# Builder pattern (§47)
from semantiscan.builder import IndexBuilder

# Event system (§48)
from semantiscan.events import Event, EventType, emit, event_bus, on_event

# Exception hierarchy
from semantiscan.exceptions import (
    ChunkingError,
    CognitiveMemoryError,
    CollectionExistsError,
    CollectionNotFoundError,
    ConfigurationError,
    ConsolidationError,
    CyclicDependencyError,
    DimensionMismatchError,
    EmbeddingError,
    EntityNotFoundError,
    EvaluationError,
    GitIngestionError,
    GraphConnectionError,
    GraphError,
    IncrementalStateError,
    IndexingError,
    LLMError,
    MCPError,
    MCPToolExecutionError,
    MCPTransportError,
    MemoryCapacityError,
    MetadataStoreError,
    MigrationError,
    NamespaceConflictError,
    NoResultsError,
    RetrievalError,
    SemantiscanError,
    StorageConnectionError,
    StorageError,
    TemplateError,
    UnsupportedLanguageError,
)
from semantiscan.indexing.exact import (
    ExactIndexChunk,
    ExactIndexGeneration,
    ExactIndexReceipt,
    ExactIndexSelection,
    ExactIndexSearch,
    validate_exact_manifest,
)
from semantiscan.models.collections import CollectionInfo, IndexStats

# Canonical data models
from semantiscan.models.queries import (
    QueryResult,
    RetrievalBatch,
    RetrievalMethod,
    RetrievalResult,
)

# =========================================================================
# Phase 1 — Always available (no external deps beyond pydantic)
# =========================================================================
# Protocols
from semantiscan.protocols import (
    EmbedderProtocol,
    LLMProtocol,
    TokenizerProtocol,
    VectorStoreProtocol,
)

# Version — derived from pyproject.toml at runtime via importlib.metadata.
# Falls back to a hardcoded string only when the package is not installed
# (e.g. running directly from source checkout).
try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("semantiscan")
except Exception:  # PackageNotFoundError or any lookup failure
    __version__ = "0.39.37"

# Public API — Phase 1 core (always present)
__all__: list[str] = [
    # Protocols
    "EmbedderProtocol",
    "VectorStoreProtocol",
    "LLMProtocol",
    "TokenizerProtocol",
    # Exceptions
    "SemantiscanError",
    "ConfigurationError",
    "StorageError",
    "CollectionNotFoundError",
    "CollectionExistsError",
    "StorageConnectionError",
    "EmbeddingError",
    "DimensionMismatchError",
    "ChunkingError",
    "UnsupportedLanguageError",
    "RetrievalError",
    "NoResultsError",
    "LLMError",
    "IndexingError",
    "IncrementalStateError",
    "TemplateError",
    "MetadataStoreError",
    "EntityNotFoundError",
    "NamespaceConflictError",
    "MigrationError",
    "CognitiveMemoryError",
    "MemoryCapacityError",
    "ConsolidationError",
    "GraphError",
    "GraphConnectionError",
    "CyclicDependencyError",
    "MCPError",
    "MCPToolExecutionError",
    "MCPTransportError",
    "EvaluationError",
    "GitIngestionError",
    # Data models (Phase 1)
    "RetrievalMethod",
    "RetrievalResult",
    "RetrievalBatch",
    "QueryResult",
    "CollectionInfo",
    "IndexStats",
    "ExactIndexChunk",
    "ExactIndexGeneration",
    "ExactIndexReceipt",
    "ExactIndexSelection",
    "ExactIndexSearch",
    # Async API
    "list_collections",
    "collection_info",
    "create_collection",
    "delete_collection",
    "retrieve",
    "ask",
    "index_codebase",
    "index_exact_generation",
    "read_exact_chunks",
    "search_exact_chunks",
    "validate_exact_manifest",
    "verify_exact_generation",
    # Builder pattern (§47)
    "IndexBuilder",
    # Event system (§48)
    "EventType",
    "Event",
    "on_event",
    "emit",
    "event_bus",
    # Version
    "__version__",
]

# =========================================================================
# Legacy exports — available when full codebase is present
# Graceful imports: if submodules don't exist (e.g. running Phase 1
# standalone tests), these are silently skipped.
# =========================================================================

# Pipeline classes
try:
    from semantiscan.pipelines.query import QueryPipeline

    __all__.extend(["QueryPipeline"])
except ImportError:
    pass

# Configuration models
try:
    from semantiscan.config_models import (
        AppConfig,
        ChunkingConfig,
        DatabaseConfig,
        DiscoveryConfig,
        EmbeddingModelConfig,
        EmbeddingsConfig,
        IngestionConfig,
        IngestionGitConfig,
        LLMConfig,
        LLMProviderConfig,
        LoggingConfig,
        MetadataStoreConfig,
        RetrievalConfig,
    )

    __all__.extend(
        [
            "AppConfig",
            "DatabaseConfig",
            "MetadataStoreConfig",
            "EmbeddingsConfig",
            "EmbeddingModelConfig",
            "ChunkingConfig",
            "LLMConfig",
            "LLMProviderConfig",
            "RetrievalConfig",
            "LoggingConfig",
            "DiscoveryConfig",
            "IngestionConfig",
            "IngestionGitConfig",
        ]
    )
except ImportError:
    pass

# Legacy data models
try:
    from semantiscan.models.chunks import Chunk
    from semantiscan.models.queries import RetrievedChunk

    __all__.extend(["Chunk", "RetrievedChunk"])
except ImportError:
    pass

# Phase 4: CacheConfig always available (pure config model)
from semantiscan.config_models import CacheConfig

__all__.append("CacheConfig")

# Phase 4: Cache implementation exports (§63)
try:
    from semantiscan.cache import EmbeddingCache, QueryCache

    __all__.extend(["EmbeddingCache", "QueryCache"])
except ImportError:
    pass
