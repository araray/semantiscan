# semantiscan/__init__.py
"""
Semantiscan - A RAG library for codebase querying.

This library provides ingestion and query pipelines for building
Retrieval-Augmented Generation (RAG) applications over codebases.

Usage (as a library):
    from semantiscan.config_models import AppConfig
    from semantiscan.pipelines.ingest import IngestionPipeline
    from semantiscan.pipelines.query import QueryPipeline

    # Build configuration dict (typically from llmcore)
    config_dict = {...}
    config = AppConfig(**config_dict)

    # Create and run pipelines with llmcore instance
    ingest_pipeline = IngestionPipeline(config_dict, llmcore_instance)
    ingest_pipeline.run(target_path="./my_project")

    query_pipeline = QueryPipeline(config_dict, llmcore_instance)
    result = query_pipeline.run(query="How does authentication work?")

    # Or use retrieve() for just the chunks
    chunks = query_pipeline.retrieve(query="How does authentication work?")

Phase 4 Updates:
    - Version bumped to 0.10.0
    - Added RetrievedChunk data model export
    - Enhanced API for llmchat integration
"""

# Export main pipeline classes
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.pipelines.query import QueryPipeline

# Export configuration models
from semantiscan.config_models import (
    AppConfig,
    DatabaseConfig,
    MetadataStoreConfig,
    EmbeddingsConfig,
    EmbeddingModelConfig,
    ChunkingConfig,
    LLMConfig,
    LLMProviderConfig,
    RetrievalConfig,
    LoggingConfig,
    DiscoveryConfig,
    IngestionConfig,
    IngestionGitConfig,
)

# Export data models
from semantiscan.data_models import Chunk, RetrievedChunk

# Version - bumped to 0.10.0 for Phase 4 library release
__version__ = "0.10.0"

# Define public API
__all__ = [
    # Pipelines
    "IngestionPipeline",
    "QueryPipeline",

    # Configuration Models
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

    # Data Models
    "Chunk",
    "RetrievedChunk",

    # Version
    "__version__",
]
