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

    # Create and run pipelines
    ingest_pipeline = IngestionPipeline(config)
    ingest_pipeline.run(directory_path="./my_project")

    query_pipeline = QueryPipeline(config)
    result = query_pipeline.run(query="How does authentication work?")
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
from semantiscan.data_models import Chunk

# Version
__version__ = "0.9.0"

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

    # Version
    "__version__",
]
