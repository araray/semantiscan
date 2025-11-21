# Semantiscan

**Version**: 0.9.0 (Library Mode)

Semantiscan is a **pure Python library** for Retrieval-Augmented Generation (RAG) over codebases. It provides sophisticated code parsing, chunking, embedding, and retrieval capabilities designed for integration with LLM applications.

## Important: Library Mode

⚠️ **Semantiscan is now a pure library with no CLI interface.**

This version has been refactored to integrate with `llmcore` and `llmchat` as part of a unified architecture. The standalone CLI has been removed. Configuration is now managed by the parent application through `llmcore`'s unified configuration system.

## Features

- **Advanced Chunking Engine**:
  - ANTLR-based parsing for syntax-aware code chunking
  - Format-specific parsers for YAML, JSON, TOML
  - Agnostic strategies for plain text
- **Multi-Provider Embeddings**: Support for sentence-transformers, OpenAI, Google, and more
- **Hybrid Retrieval**: Combines vector similarity with BM25 keyword search
- **Git-Aware Ingestion**: Track commit history and metadata
- **External Metadata Store**: Rich metadata storage via SQLite/PostgreSQL
- **Type-Safe Configuration**: Pydantic models for all configuration

## Installation

```bash
pip install semantiscan
```

### Optional Dependencies

```bash
# For enhanced progress bars
pip install semantiscan[extras]

# Development dependencies
pip install semantiscan[dev]
```

## Usage

### Basic Library Usage

```python
from semantiscan.config_models import AppConfig
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.pipelines.query import QueryPipeline

# 1. Build configuration (typically provided by llmcore)
config_dict = {
    "database": {
        "type": "chromadb",
        "path": "~/.llmcore/chroma_db",
        "collection_name": "my_codebase"
    },
    "embeddings": {
        "default_model": "local_minilm",
        "models": {
            "local_minilm": {
                "provider": "sentence-transformers",
                "model_name": "all-MiniLM-L6-v2",
                "device": "cpu",
                "max_request_tokens": 8000
            }
        }
    },
    # ... other configuration sections
}

# 2. Validate configuration
config = AppConfig(**config_dict)

# 3. Run ingestion
ingest_pipeline = IngestionPipeline(config)
ingest_pipeline.run(directory_path="./my_project")

# 4. Query the codebase
query_pipeline = QueryPipeline(config, config_file_path=None)
result = query_pipeline.run(
    query="How does authentication work?",
    output_format="text"
)
print(result)
```

### Integration with LLMCore

Semantiscan is designed to work with `llmcore` as the LLM backend:

```python
from llmcore.api import LLMCore
from semantiscan.config_models import AppConfig
from semantiscan.pipelines.query import QueryPipeline

# Initialize llmcore
llmcore_instance = await LLMCore.create()

# Get semantiscan config from llmcore's unified config
semantiscan_config_dict = llmcore_instance.config.get('semantiscan', {})

# Optionally override paths for unified storage
semantiscan_config_dict['database']['path'] = \
    llmcore_instance.config.get('storage.vector.path')

# Create and use pipelines
config = AppConfig(**semantiscan_config_dict)
query_pipeline = QueryPipeline(config)

# Note: Phase 2.2 will add direct llmcore integration to pipelines
# For now, pipelines handle retrieval and context building,
# while llmcore handles LLM generation
```

## Configuration

Configuration is provided via dictionary and validated with Pydantic models. See `semantiscan.config_models` for all available options.

### Configuration Sections

- **database**: Vector database settings (ChromaDB)
- **metadata_store**: External metadata storage (SQLite/PostgreSQL)
- **embeddings**: Embedding model configuration
- **chunking**: Code parsing and chunking strategies
- **ingestion**: Pipeline settings (workers, Git mode)
- **llm**: LLM provider configuration (for query rewriting, commit analysis)
- **retrieval**: Search settings (top_k, hybrid search, BM25)
- **logging**: Logging configuration
- **discovery**: File discovery settings

### Example Configuration

```python
config_dict = {
    "database": {
        "type": "chromadb",
        "path": "~/.llmcore/chroma_db",
        "collection_name": "default_semantiscan"
    },
    "metadata_store": {
        "enable": False,
        "type": "sqlite",
        "path": "~/.local/share/semantiscan/metadata.db"
    },
    "embeddings": {
        "default_model": "openai_large",
        "models": {
            "openai_large": {
                "provider": "openai",
                "model_name": "text-embedding-3-large",
                "api_key_env": "OPENAI_API_KEY",
                "max_request_tokens": 8000
            }
        }
    },
    "chunking": {
        "default_strategy": "RecursiveSplitter",
        "strategies": {
            ".py": "AntlrStrategy",
            ".java": "AntlrStrategy",
            ".yaml": "FormatStrategy"
        }
    },
    "ingestion": {
        "embedding_workers": 4,
        "batch_size": 100,
        "git": {
            "enabled": True,
            "ingestion_mode": "snapshot",
            "enable_commit_analysis": False
        }
    },
    "retrieval": {
        "top_k": 5,
        "enable_hybrid_search": True,
        "bm25_k1": 1.5,
        "bm25_b": 0.75
    }
}

config = AppConfig(**config_dict)
```

## Architecture

### Pipelines

- **IngestionPipeline**: Handles codebase ingestion, chunking, embedding, and storage
- **QueryPipeline**: Orchestrates RAG queries with retrieval and context building

### Core Components

- **ChunkingEngine**: Sophisticated multi-strategy code parser
- **EmbeddingManager**: Multi-provider embedding generation
- **Retriever**: Hybrid search with vector similarity and BM25
- **ChromaDBClient**: Vector database interface
- **MetadataStoreClient**: External metadata storage

## Phase 2 Transition Status

⚠️ **Current State**: Phase 2, Step 2.1 Complete

Semantiscan has been converted to a pure library:
- ✅ CLI removed
- ✅ Configuration loading removed
- ✅ Config models preserved for validation
- ✅ Library exports defined
- 🔄 **Pending**: LLMCore integration (Phase 2, Step 2.2)

### What's Working

- Ingestion pipeline (except LLM-based commit analysis)
- Retrieval and context building
- Hybrid search
- All chunking strategies
- Embedding generation

### What Requires Phase 2.2

- LLM-based query answering
- Query rewriting
- Commit message LLM analysis

Until Phase 2.2 is complete, the QueryPipeline will return placeholder responses when LLM generation is requested.

## API Reference

### Main Classes

#### `IngestionPipeline`

```python
class IngestionPipeline:
    def __init__(self, config: AppConfig, progress_context: Optional[Progress] = None):
        """Initialize ingestion pipeline with validated config."""

    def run(self, directory_path: str, **kwargs) -> None:
        """Run ingestion on a directory."""
```

#### `QueryPipeline`

```python
class QueryPipeline:
    def __init__(self, config: AppConfig, config_file_path: Optional[Path] = None):
        """Initialize query pipeline with validated config."""

    def run(
        self,
        query: str,
        output_format: str = "text",
        where_filter: Optional[Dict] = None,
        prompt_template_values: Optional[Dict] = None
    ) -> str:
        """Execute RAG query and return formatted result."""
```

#### `AppConfig`

```python
class AppConfig(BaseModel):
    """Root configuration model with validation."""
    database: DatabaseConfig
    metadata_store: MetadataStoreConfig
    embeddings: EmbeddingsConfig
    chunking: ChunkingConfig
    ingestion: IngestionConfig
    llm: LLMConfig
    retrieval: RetrievalConfig
    logging: LoggingConfig
    discovery: DiscoveryConfig
```

## Development

### Running Tests

```bash
pytest semantiscan/tests/
```

### Type Checking

```bash
mypy semantiscan/
```

### Linting

```bash
ruff check semantiscan/
black semantiscan/
```

## Migration from v0.8.x (CLI Version)

If you were using semantiscan's CLI:

1. **Configuration**: Configuration is now provided programmatically via dictionaries, not TOML files
2. **Ingestion**: Use `IngestionPipeline` class instead of `semantiscan ingest` command
3. **Queries**: Use `QueryPipeline` class instead of `semantiscan ask` command
4. **Integration**: Semantiscan is designed to be called from `llmchat` via `llmcore`

## License

MIT License - see LICENSE file for details

## Contributing

Semantiscan is part of the larger llmcore/llmchat ecosystem. Please coordinate changes with the overall architecture.

## Changelog

### v0.9.0 (Phase 2, Step 2.1)

- **BREAKING**: Removed CLI interface
- **BREAKING**: Removed built-in configuration loading
- **BREAKING**: Removed LLMManager (pending llmcore integration)
- **NEW**: Pure library architecture
- **NEW**: Programmatic configuration via Pydantic models
- **CHANGED**: Configuration models moved to `config_models.py`
- **CHANGED**: Exports limited to library components only

### v0.8.x

- Legacy CLI-based version (deprecated)
