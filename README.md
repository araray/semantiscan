<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/araray/semantiscan/main/assets/branding/logo_dark_semantiscan.png">
    <img src="https://raw.githubusercontent.com/araray/semantiscan/main/assets/branding/logo_light_semantiscan.png" alt="semantiscan" width="720">
  </picture>
</p>

# Semantiscan

[Project tour](https://x-y.dev/projects/semantiscan/) · [First query](https://x-y.dev/projects/semantiscan/start/) · [PyPI](https://pypi.org/project/semantiscan/) · [Releases](https://github.com/araray/semantiscan/releases)

**Version**: 0.39.37 — **Status**: alpha
**Python**: ≥ 3.11

Semantiscan is a **RAG-powered code intelligence engine** for building Retrieval-Augmented Generation applications over codebases. It provides multi-strategy chunking (ANTLR syntax-aware, tree-sitter, format-aware, text), hybrid retrieval (vector + BM25, HyDE, multi-query expansion, reranking), Git-aware indexing, code structure analysis, and LLM-powered Q&A — all through a protocol-based adapter architecture that works standalone or integrated with [llmcore](https://github.com/araray/llmcore).

---

## Architecture

Semantiscan is structured around **protocol-based adapters** that cleanly separate strategy from infrastructure.

```
┌──────────────────────────────────────────────────────────────────┐
│                        CLI (Click + Rich)                        │
│  ask · query · ingest · index · prompt · config · stats          │
│  structure · deps · eval · version                               │
└──────────────────────────────┬───────────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────────┐
│                     Public Async API (api.py)                    │
│  list_collections · collection_info · retrieve · ask             │
│  index_codebase · index_exact_generation · collection lifecycle  │
└───────┬────────────┬──────────────┬──────────────┬───────────────┘
        │            │              │              │
   Retrieval     Chunking       Indexing       Analysis
   ├ vector      ├ tree-sitter   ├ incremental  ├ structure
   ├ hybrid      ├ ANTLR         ├ git-aware    ├ symbols
   ├ HyDE        ├ format        └ batched      ├ dependencies
   ├ multi-query ├ text/md                      └ language registry
   ├ reranking   └ contextual
   └ cross-collection
        │            │              │              │
┌───────▼────────────▼──────────────▼──────────────▼──────────────┐
│                     Protocol / Adapter Layer                    │
│  EmbedderProtocol · VectorStoreProtocol · LLMProtocol           │
│  TokenizerProtocol                                              │
├─────────────────────────────┬───────────────────────────────────┤
│   LLMCore Adapters          │   Standalone Adapters             │
│   (production, multi-       │   (development, direct API        │
│    provider, caching)       │    calls, no llmcore dep)         │
└─────────────────────────────┴───────────────────────────────────┘
        │                                   │
    llmcore ← confy                  ChromaDB / OpenAI / etc.
```

**Key design rules:**

- **External RAG pattern**: semantiscan retrieves context, builds the prompt, then calls `llmcore.chat(enable_rag=False)` — never double-retrieval.
- **Protocol-based DI**: all backends are injected via protocols, enabling easy testing with mocks or swapping between llmcore and standalone adapters.
- **Configuration via confy**: when integrated with llmcore, all configuration lives in a unified `config.toml` under the `[semantiscan]` section. Standalone mode uses its own loader.

---

## Features

### Chunking Engine
- **Tree-sitter** semantic parsing — language-aware AST chunking for 100+ languages (Python, TypeScript, Rust, Go, Java, C++, …)
- **ANTLR** syntax-aware parsing — grammar-based chunking with configurable entry points (functions, classes, methods)
- **Format parsers** — structure-aware chunking for YAML, JSON, TOML, XML
- **Agnostic strategies** — RecursiveSplitter, LineSplitter for plain text, Markdown, RST, logs
- **Contextual enrichment** — Anthropic-style chunk context prefixes via LLM
- **Hierarchical chunking** — module → class → method nesting with parent context

### Retrieval Strategies
- **Vector** — dense embedding similarity search
- **Hybrid** — vector + BM25 keyword search with Reciprocal Rank Fusion (RRF)
- **HyDE** — Hypothetical Document Embeddings for improved zero-shot retrieval
- **Multi-query expansion** — LLM-generated query variants fused via RRF
- **Cross-collection** — search across multiple indexed codebases
- **Reranking** — cross-encoder and LLM-based reranking pipelines

### Indexing & Storage
- **Incremental indexing** — content-hash-based change detection, re-index only what changed
- **Exact generations** — caller-owned chunks and provenance, deterministic manifests, and read-only `verify_exact_generation(receipt, generation)` on the API facade for checking a saved receipt
- **Git-aware ingestion** — snapshot, incremental, historical, and historical-delta modes with blame, commit metadata
- **Storage backends** — ChromaDB (local dev, embedded) and pgvector (production, multi-user)
- **Embedding cache** — avoid redundant embedding computations
- **Query cache** — cache retrieval results for repeated queries

### Code Intelligence
- **Structure extraction** — module/class/method hierarchies, function signatures, decorators, docstrings
- **Symbol indexing** — cross-reference index ("find references", "find definition")
- **Dependency graph** — import analysis, cycle detection, impact assessment
- **Language registry** — extension-to-language mapping with metadata

### Evaluation Framework
- **IR metrics** — Precision@K, Recall@K, MRR, NDCG, F1@K, Average Precision, Hit Rate
- **RAGAS evaluator** — LLM-as-judge for context precision, faithfulness, answer relevance
- **Chunk quality** — heuristic scoring (information density, boundary quality, coherence, size)

### CLI
Full command-line interface built with Click and Rich:

```
semantiscan [global-options] <command> [command-options]

Commands:
  ask          RAG-powered Q&A about your codebase
  query        Raw vector similarity search
  ingest       Index a codebase or directory
  index        Manage collections (list, delete, status)
  prompt       Manage prompt templates
  config       Configuration management (show, validate, init)
  stats        Analytics and diagnostics dashboard
  structure    Code structure analysis
  deps         Dependency analysis
  eval         Evaluation framework commands
  version      Show version and dependency status

Global Options:
  --config PATH          Path to TOML configuration file
  --collection/-c TEXT   Default collection name
  --verbose/-v           Increase verbosity (repeat for more)
  --quiet/-q             Suppress non-essential output
  --json                 Emit JSON output
  --no-color             Disable coloured output
  --provider TEXT        Override LLM provider
  --model TEXT           Override LLM model
  --embedding-model TEXT Override embedding model
```

---

## Installation

Use Python 3.11 or newer in a virtual environment. The core install includes
the in-memory adapters and installs the Python libraries `namandu-confy` and
`namandu-llmcore`. Choose extras for the interfaces you use.

```sh
python -m pip install semantiscan
python -m pip install 'semantiscan[cli]'         # Rich and Click
python -m pip install 'semantiscan[cpp]'         # Tree-sitter C++ grammar
python -m pip install 'semantiscan[standalone]'  # ChromaDB, OpenAI and asyncpg
python -m pip install 'semantiscan[mcp]'         # MCP server
```

From a source checkout use `python -m pip install -e '.[dev,cpp]'` for
development. See [package metadata](https://github.com/araray/semantiscan/blob/main/pyproject.toml)
for the complete dependency list and document-processing extras.

---

## Quick Start

### 1. Protocol-Based API (recommended)

```python
import asyncio
from semantiscan.api import retrieve, ask, index_codebase, list_collections
from semantiscan.adapters.standalone import (
    InMemoryVectorStore,
    SimpleEmbedder,
    SimpleTokenizer,
)

async def main():
    # Create lightweight adapters (no external services needed)
    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=384)

    # Index a codebase
    stats = await index_codebase(
        path="./my-project",
        collection="my-project",
        storage=store,
        embedder=embedder,
    )
    print(f"Indexed {stats.chunks_created} chunks from {stats.files_processed} files")

    # Retrieve relevant context
    batch = await retrieve(
        "How does authentication work?",
        collection="my-project",
        storage=store,
        embedder=embedder,
        top_k=5,
    )
    for result in batch.results:
        print(f"  [{result.score:.3f}] {result.metadata.get('file_path', '?')}")

asyncio.run(main())
```

### 2. With llmcore (production)

```python
import asyncio
from llmcore.api import LLMCore
from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore
from semantiscan.api import ask

async def main():
    # Initialize llmcore (loads unified config.toml)
    core = await LLMCore.create()

    # Create semantiscan adapters backed by llmcore
    adapters = create_adapters_from_llmcore(core)

    # RAG Q&A — semantiscan retrieves context, then calls llmcore
    # with enable_rag=False (external RAG pattern)
    result = await ask(
        "What does the validate_token function do?",
        collection="my-project",
        storage=adapters["storage"],
        embedder=adapters["embedder"],
        llm=adapters["llm"],
    )
    print(result.answer)
    for source in result.sources:
        print(f"  Source: {source.metadata.get('file_path') or source.metadata.get('source')} (score: {source.score:.3f})")

asyncio.run(main())
```

### 3. Legacy Pipeline API

```python
from semantiscan.config_models import AppConfig
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.pipelines.query import QueryPipeline

# Configuration (typically sourced from llmcore's config.toml)
config = AppConfig(**{
    "database": {
        "type": "chromadb",
        "path": "~/.llmcore/chroma_db",
        "collection_name": "my_codebase",
    },
    "embeddings": {
        "default_model": "sentence_transformer_local",
        "models": {
            "sentence_transformer_local": {
                "provider": "sentence-transformers",
                "model_name": "all-MiniLM-L6-v2",
                "device": "cpu",
                "max_request_tokens": 8000,
            }
        },
    },
    # ... see docs/configuration_guide.md for full schema
})

# Ingest
pipeline = IngestionPipeline(config)
pipeline.run(directory_path="./my-project")

# Query
query_pipeline = QueryPipeline(config, config_file_path=None)
result = query_pipeline.run(query="How does auth work?", output_format="text")
print(result)
```

### 4. CLI

```bash
# Index a project
semantiscan ingest ./my-project -c my-project

# Ask a question
semantiscan ask "How does the database connection pool work?" -c my-project

# Raw vector search
semantiscan query "error handling" -c my-project --top-k 5 --show-context

# List collections
semantiscan index list

# Code structure analysis
semantiscan structure ./my-project --format tree

# Dependency analysis
semantiscan deps ./my-project --show-cycles
```

---

## Configuration

### With llmcore (unified)

All semantiscan settings live under `[semantiscan]` in llmcore's unified `config.toml`, managed by confy. There are no separate semantiscan config files.

```
~/.config/llmcore/config.toml
  ├── [llmcore]                    ← Core library settings
  ├── [providers.*]                ← LLM providers (OpenAI, Anthropic, Ollama, …)
  ├── [storage.vector]             ← Vector backend (chromadb / pgvector)
  ├── [embedding.*]                ← Embedding model configs
  ├── [semantiscan]                ← All semantiscan-specific config
  │   ├── [semantiscan.database]
  │   ├── [semantiscan.metadata_store]
  │   ├── [semantiscan.embeddings]
  │   ├── [semantiscan.chunking]
  │   ├── [semantiscan.ingestion]
  │   ├── [semantiscan.llm]
  │   └── [semantiscan.retrieval]  (planned)
  └── ...
```

**Loading precedence** (highest wins):

1. CLI flags (`--top-k 20`, `--provider openai`)
2. Environment variables (`LLMCORE_SEMANTISCAN__RETRIEVAL__TOP_K=20`)
3. User config file (`~/.config/llmcore/config.toml`)
4. Package defaults (`llmcore/config/default_config.toml`)

### Standalone (self-contained)

When running without llmcore, semantiscan loads configuration from:

1. Built-in defaults (in `semantiscan/config/loader.py`)
2. TOML file in current directory or `~/.config/semantiscan/`
3. Environment variables (`SEMANTISCAN_*`)
4. Runtime overrides

See [docs/configuration_guide.md](docs/configuration_guide.md) for the complete reference.

---

## Package Structure

```
semantiscan/
├── __init__.py              # Public API surface, version
├── api.py                   # High-level async API (retrieve, ask, index_codebase, …)
├── protocols.py             # EmbedderProtocol, VectorStoreProtocol, LLMProtocol, TokenizerProtocol
├── config_models.py         # Pydantic models for configuration validation
├── data_models.py           # Legacy data models (Chunk, RetrievedChunk)
├── exceptions.py            # Exception hierarchy (SemantiscanError → specific errors)
│
├── adapters/                # Backend adapter layer
│   ├── llmcore_adapter.py   # llmcore integration (production)
│   ├── standalone.py        # In-memory / direct API adapters (dev/testing)
│   ├── _chromadb_store.py   # ChromaDB VectorStoreProtocol implementation
│   ├── _pgvector_store.py   # pgvector VectorStoreProtocol implementation
│   ├── embedding.py         # Embedding adapter implementations
│   ├── llm.py               # LLM adapter implementations
│   └── storage.py           # Storage adapter factory
│
├── models/                  # Pydantic data models
│   ├── chunks.py            # ProcessedChunk, ChunkMetadata
│   ├── collections.py       # CollectionInfo, IndexStats
│   ├── queries.py           # RetrievalResult, RetrievalBatch, QueryResult
│   ├── retrieval.py         # Retrieval-specific models
│   └── indexing.py          # Indexing state models
│
├── chunking/                # Chunking strategy layer (Phase 1 / new API)
│   ├── base.py              # ChunkerProtocol
│   ├── text.py              # TextChunker (recursive, line-based)
│   └── contextual.py        # Contextual chunk enrichment via LLM
│
├── core/                    # Legacy core engine modules
│   ├── chunking/            # ChunkingEngine + strategies (ANTLR, tree-sitter, format, agnostic)
│   ├── embedding/           # EmbeddingManager
│   ├── retrieval/           # Retriever + strategies (dense, hybrid, HyDE, sparse)
│   ├── git/                 # Git integration (blame, context, extractor, modes, state)
│   ├── metadata/            # MetadataStoreClient (SQLite/PostgreSQL)
│   ├── vector_db/           # ChromaDBClient, client factory
│   ├── indexing/             # Incremental indexing, state tracking
│   └── llm/                 # LLM integration utilities
│
├── retrieval/               # Canonical retrieval layer (Phase 1+)
│   ├── base.py              # RetrieverProtocol
│   ├── vector.py            # VectorRetriever (dense similarity)
│   ├── sparse.py            # SparseRetriever (BM25)
│   ├── hybrid.py            # HybridRetriever (vector + BM25 + RRF)
│   ├── hyde.py              # HyDERetriever (hypothetical document embeddings)
│   ├── multi_query.py       # MultiQueryRetriever (query expansion)
│   ├── reranker.py          # LLMReranker, cross-encoder reranking
│   ├── fusion.py            # Reciprocal Rank Fusion
│   ├── router.py            # Strategy routing heuristics
│   ├── cross_collection.py  # Cross-collection retrieval
│   └── bm25.py              # BM25 index management
│
├── indexing/                # Protocol-based indexing (Phase 1+)
│   └── manager.py           # IndexManager (discover → check → chunk → embed → store)
│
├── analysis/                # Code intelligence
│   ├── structure.py         # StructureExtractor (module/class/method hierarchies)
│   ├── symbols.py           # Symbol indexing and cross-references
│   ├── dependencies.py      # DependencyGraph, import analysis
│   └── language_registry.py # LanguageRegistry (extension → language mapping)
│
├── evaluation/              # RAG quality assessment
│   ├── metrics.py           # IR metrics (P@K, R@K, MRR, NDCG, …)
│   ├── ragas.py             # RAGAS-inspired LLM-as-judge evaluation
│   └── chunk_quality.py     # Heuristic chunk quality scoring
│
├── cache/                   # Caching layer
│   ├── embedding_cache.py   # Embedding result cache
│   └── query_cache.py       # Query result cache
│
├── prompts/                 # Prompt template management
│   ├── builtins.py          # Built-in prompt templates
│   └── manager.py           # Template loading, validation, rendering
│
├── pipelines/               # Legacy pipeline implementations
│   ├── ingest.py            # IngestionPipeline
│   ├── ingest_processors.py # Chunk processing logic
│   ├── ingest_stats.py      # Ingestion statistics
│   ├── ingest_workers.py    # Parallel embedding workers
│   ├── query.py             # QueryPipeline
│   ├── query_formatting.py  # Output formatting
│   ├── query_prompts.py     # Prompt construction
│   └── query_utils.py       # Query utilities
│
├── config/                  # Standalone configuration loader
│   └── loader.py            # Multi-source config loading
│
├── cli/                     # Command-line interface
│   ├── __init__.py          # Click group, command registration, main()
│   ├── context.py           # GlobalContext (lazy resource initialization)
│   └── commands/            # Subcommands
│       ├── ask.py           # RAG Q&A
│       ├── query.py         # Raw vector search
│       ├── ingest.py        # Codebase indexing
│       ├── index.py         # Collection management
│       ├── prompt.py        # Template management
│       ├── config.py        # Configuration operations
│       ├── stats.py         # Analytics dashboard
│       ├── structure.py     # Code structure analysis
│       ├── deps.py          # Dependency analysis
│       └── eval.py          # Evaluation commands
│
└── utils/                   # Shared utilities
    └── file_utils.py        # File discovery, encoding detection
```

---

## Protocols

Semantiscan's core is decoupled from infrastructure via four protocols (in `protocols.py`):

| Protocol | Purpose | Key Methods |
|---|---|---|
| `EmbedderProtocol` | Embedding generation | `embed(texts) → List[List[float]]`, `dimension` |
| `VectorStoreProtocol` | Vector CRUD + search | `add(...)`, `query(...)`, `delete(...)`, `list_collections()` |
| `LLMProtocol` | Text generation | `generate(prompt, ...) → str` |
| `TokenizerProtocol` | Token counting | `count_tokens(text) → int`, `truncate(text, max) → str` |

Any object implementing these protocols can be injected — llmcore adapters, standalone adapters, in-memory mocks, or custom implementations.

---

## Embedding Models

Semantiscan supports multiple embedding providers through its adapter layer:

| Model | Dimensions | Provider | Notes |
|---|---|---|---|
| `all-MiniLM-L6-v2` | 384 | sentence-transformers | Local, free, fast |
| `text-embedding-ada-002` | 1536 | OpenAI | Legacy, widely used |
| `text-embedding-3-small` | 1536 | OpenAI | Better quality |
| `text-embedding-3-large` | 3072 | OpenAI | Best quality, higher cost |
| `nomic-embed-text` | 768 | Ollama | Local via Ollama |
| `text-embedding-004` | 768 | Google | Google Vertex/Generative AI |

**Important**: a collection is bound to one embedding model. Switching models requires re-indexing.

---

## Development

### Running Tests

```bash
# All tests
pytest

# Unit tests only
pytest tests/unit/

# Integration tests
pytest tests/integration/

# CLI tests
pytest tests/cli/

# With coverage
pytest --cov=semantiscan --cov-report=term-missing

# Skip slow / database-dependent tests
pytest -m "not slow and not requires_postgres"
```

### Code Quality

```bash
# Formatting
black semantiscan/ tests/
isort semantiscan/ tests/

# Linting
ruff check semantiscan/

# Type checking
mypy semantiscan/
```

### Building ANTLR Parsers

For ANTLR-based chunking of additional languages:

```bash
# Requires Java Runtime Environment and ANTLR4
python scripts/build_antlr_parsers.py
```

See [docs/adding_antlr4_parsers.md](docs/adding_antlr4_parsers.md) for details.

---

## Documentation

| Document | Description |
|---|---|
| [docs/configuration_guide.md](docs/configuration_guide.md) | Complete configuration reference |
| [docs/adding_antlr4_parsers.md](docs/adding_antlr4_parsers.md) | Guide to adding new ANTLR4 grammars |
| [docs/antlr_parser_build_system.md](docs/antlr_parser_build_system.md) | ANTLR build system internals |
| [docs/antlr_parser_build_usage.md](docs/antlr_parser_build_usage.md) | ANTLR parser usage reference |
| [docs/semantiscan_non-antlr_chunking_guide.md](docs/semantiscan_non-antlr_chunking_guide.md) | Non-ANTLR chunking strategies |
| [docs/template_guide.md](docs/template_guide.md) | Prompt template authoring |
| [docs/understanding_semantiscan_embeddings_and_metadata_handling.md](docs/understanding_semantiscan_embeddings_and_metadata_handling.md) | Embedding and metadata internals |

---

## Ecosystem

Semantiscan is part of a larger AI agent ecosystem:

| Project | Role |
|---|---|
| **[llmcore](https://github.com/araray/llmcore)** | Core LLM infrastructure — providers, storage, agents, embeddings, sandbox |
| **semantiscan** | RAG engine — chunking, retrieval, code intelligence, evaluation |
| **[confy](https://github.com/araray/confy)** | Unified configuration management |
| **llmchat** | Conversational interface (consumer of llmcore + semantiscan) |
| **wairu** | Autonomous agentic CLI |

---

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contributing

Semantiscan is part of the llmcore ecosystem. Please coordinate architectural changes with the broader project. Conventional commits are used for version management.
