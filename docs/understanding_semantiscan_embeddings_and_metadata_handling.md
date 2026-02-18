# Understanding Embeddings and Metadata Handling in Semantiscan

> **Applies to:** semantiscan ≥ 0.23.x

## 1. Introduction: The Foundation of Semantic Code Understanding

Semantiscan provides intelligent, context-aware answers about your codebases.
At its heart lies the concept of **embeddings** — numerical representations of
text that capture semantic meaning — combined with a sophisticated **metadata
handling** system and a **protocol-based adapter architecture** that supports
multiple backends.

This document provides an in-depth exploration of:

- How text embeddings work and why they matter for code search
- Semantiscan's embedding generation pipeline (adapters, providers, caching)
- The hybrid metadata storage approach (vector store + relational store)
- Configuration for both unified (llmcore) and standalone modes


## Table of Contents

1. [Introduction](#1-introduction-the-foundation-of-semantic-code-understanding)
2. [What are Embeddings?](#2-what-are-embeddings)
3. [Why Use Embeddings for Code Search?](#3-why-use-embeddings-for-code-search)
4. [Embedding Architecture](#4-embedding-architecture)
5. [Embedding Providers & Models](#5-embedding-providers--models)
6. [The Embedding Process](#6-the-embedding-process)
7. [Embedding Cache](#7-embedding-cache)
8. [Metadata Handling](#8-metadata-handling)
9. [Vector Store Backends](#9-vector-store-backends)
10. [Configuration](#10-configuration)


## 2. What are Embeddings?

**Embeddings are numerical representations of text in a high-dimensional vector
space.** Think of them as coordinates on a complex map where the position of each
piece of text reflects its semantic meaning.

Key properties:

- **Semantic similarity:** Texts with similar meanings have embeddings (vectors)
  that are "close" in vector space.  Closeness is typically measured by cosine
  similarity or Euclidean distance.

- **Contextual understanding:** Modern embedding models (based on Transformer
  architectures) capture deep contextual relationships, syntax, and semantics.
  A code snippet handling database connections will have a distinct embedding from
  one handling UI rendering, even if they share keywords.

- **High dimensionality:** Vectors typically have 384–3072 dimensions, depending
  on the model.  This high dimensionality encodes nuanced semantic information
  that enables precise retrieval.


## 3. Why Use Embeddings for Code Search?

Traditional code search relies on keywords or regular expressions.  Limitations:

- Misses relevant code that uses different terminology for the same concept
- Doesn't understand underlying logic or purpose
- Struggles with natural language queries

Embeddings overcome these limitations:

- **Semantic search:** Your query is embedded into the same vector space.
  The system finds code chunks whose embeddings are semantically closest to your
  query — even without exact keyword matches.

- **Contextual retrieval:** Retrieved chunks provide highly relevant context to
  the LLM, enabling accurate, grounded answers about your specific codebase.

- **Natural language understanding:** Embedding models excel at bridging natural
  language queries to code semantics.


## 4. Embedding Architecture

Semantiscan uses a **protocol-based adapter architecture** that decouples
embedding generation from specific providers or backends.

```
┌─────────────────────────────────────────────────┐
│  semantiscan.protocols.EmbedderProtocol         │
│  embed(texts) → list[list[float]]               │
│  embed_query(text) → list[float]                │
├─────────────┬───────────────────────────────────┤
│  Adapters   │                                   │
├─────────────┤                                   │
│ LLMCoreEmbedderAdapter  ← llmcore embedding API │
│ SimpleEmbedder          ← hash-based (testing)  │
│ EmbeddingManager        ← legacy (deprecated)   │
└─────────────┴───────────────────────────────────┘
```

### EmbedderProtocol

All embedding generation goes through the `EmbedderProtocol` interface
(defined in `semantiscan/protocols.py`):

```python
class EmbedderProtocol(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
```

This protocol is what all other components depend on — not a specific
implementation.

### Adapter implementations

| Adapter | Module | When to use |
|---------|--------|-------------|
| `LLMCoreEmbedderAdapter` | `semantiscan/adapters/llmcore_adapter.py` | Production with llmcore (recommended) |
| `SimpleEmbedder` | `semantiscan/adapters/standalone.py` | Testing / development (deterministic hash-based) |
| `EmbeddingManager` | `semantiscan/core/embedding/manager.py` | **Deprecated** — legacy standalone mode |

The **`LLMCoreEmbedderAdapter`** is a thin wrapper that delegates to llmcore's
`EmbeddingManager`, which handles provider routing, batching, retries, and API
key management.

The **`SimpleEmbedder`** produces deterministic embeddings from SHA-256 hashes
for testing without external dependencies.

The **legacy `EmbeddingManager`** in `core/embedding/manager.py` supports direct
provider access (SentenceTransformers, OpenAI, Ollama) for standalone deployments
that bypass llmcore.  It is maintained but not recommended for new code.


## 5. Embedding Providers & Models

Semantiscan supports multiple embedding providers through the adapter layer:

| Provider | Models | Where runs | Install |
|----------|--------|------------|---------|
| `sentence-transformers` | `all-MiniLM-L6-v2`, BGE variants, `nomic-embed-text` | Local (CPU/CUDA/MPS) | `pip install sentence-transformers` |
| `openai` | `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002` | Cloud API | `pip install openai` |
| `ollama` | `nomic-embed-text`, `mxbai-embed-large`, others | Local via Ollama | Ollama server running |

### Embedding dimensions reference

| Model | Dimensions | Provider |
|-------|-----------|----------|
| `all-MiniLM-L6-v2` | 384 | sentence-transformers |
| `nomic-embed-text-v1.5` | 768 | sentence-transformers / Ollama |
| `text-embedding-3-small` | 1536 | OpenAI |
| `text-embedding-3-large` | 3072 | OpenAI |
| `BAAI/bge-small-en-v1.5` | 384 | sentence-transformers |
| `BAAI/bge-large-en-v1.5` | 1024 | sentence-transformers |

### Prefix handling

Some models (E5, BGE) require distinct prefixes for documents vs. queries to
produce optimal embeddings:

```toml
[semantiscan.embeddings.models.bge_small]
provider = "sentence-transformers"
model_name = "BAAI/bge-small-en-v1.5"
uses_doc_query_prefixes = true
query_prefix = "Represent this sentence for searching relevant passages: "
document_prefix = ""
```

The adapter automatically prepends the appropriate prefix based on whether
`embed()` (document) or `embed_query()` (query) is called.


## 6. The Embedding Process

During ingestion, the embedding pipeline processes chunks through these stages:

### 6.1. Chunking

Source files are chunked by the `ChunkingEngine` (see the
[chunking guide](semantiscan_non-antlr_chunking_guide.md)):

- **Tree-sitter:** AST-aware for 100+ languages
- **ANTLR:** Deep grammar-based parsing for supported languages
- **Format-specific:** YAML, JSON, TOML
- **Agnostic:** Recursive text splitting, line splitting

### 6.2. Token estimation & sub-chunking

After initial chunking, the pipeline estimates token count using a tokenizer
(preferably tiktoken, configured via `tokenizer_name` or inferred from the model).
Falls back to a character-count heuristic.

If a chunk exceeds `max_request_tokens`, it's split by the `SubChunker`
(a secondary `RecursiveCharacterTextSplitter`).

### 6.3. Optional contextual enrichment

If enabled, each chunk is enriched with a short LLM-generated summary that
situates it within its parent document (see the chunking guide,
[Section 8](semantiscan_non-antlr_chunking_guide.md#8-contextual-chunk-enrichment)).

### 6.4. Embedding generation

The `EmbedderProtocol.embed()` method converts chunks to vectors.  The adapter
handles provider-specific concerns:

- **SentenceTransformers:** Batching handled by `model.encode()`
- **OpenAI:** Batches grouped to respect `max_request_tokens` limits, with retry
  logic for rate limits
- **Ollama:** Sequential embedding (batch support varies by library version)

### 6.5. Storage

Embeddings + metadata are stored in the configured vector store backend
(ChromaDB or pgvector) through the `VectorStoreProtocol` adapter.


## 7. Embedding Cache

Semantiscan includes a content-addressable embedding cache to avoid redundant
computations during re-indexing, incremental updates, and development iteration.

**Code:** `semantiscan/cache/embedding_cache.py`

### How it works

Cache keys are computed as `SHA-256(model_name + "::" + text)`, making them
deterministic and content-addressable.  The cache is backed by SQLite for
persistence across sessions.

```python
from semantiscan.cache import EmbeddingCache

cache = EmbeddingCache("/tmp/semantiscan_embed_cache.db")

# Check cache before embedding
hits = cache.get_many(["hello", "world"], model="nomic-embed-text")
# {0: None, 1: [0.1, 0.2, ...]}  — "world" was cached, "hello" was not

# Store new embeddings
cache.put("hello", [0.3, 0.4, ...], model="nomic-embed-text")
```

### Configuration

```toml
[semantiscan.embeddings]
cache_enabled = true
cache_path = "~/.cache/semantiscan/embedding_cache.db"
cache_max_entries = 100000   # Optional cap; oldest entries evicted
```

### Query result cache

A separate `QueryCache` provides TTL-based in-memory LRU caching for repeated
queries, avoiding redundant retrieval + embedding for identical queries:

```python
from semantiscan.cache import QueryCache

qcache = QueryCache(max_size=1000, default_ttl=300.0)  # 5 minutes
```

Cache key = `SHA-256(query + collection + strategy + top_k + filters)`.


## 8. Metadata Handling

An embedding vector captures semantic meaning, but needs **metadata** — information
*about* the chunk — to be useful for retrieval filtering and context enrichment.

Semantiscan uses a **hybrid metadata storage** approach.

### 8.1. Core metadata (vector store)

Essential, filterable information stored alongside embeddings in the vector
database (ChromaDB or pgvector):

| Field | Description |
|-------|-------------|
| `file_path` | Relative path from repo root |
| `repo_name` | Repository name |
| `commit_hash` | Git commit hash |
| `start_line`, `end_line` | Source location |
| `language` | Programming language / grammar name |
| `chunk_type` | e.g. `"functionDef"`, `"classDeclaration"`, `"RecursiveSplitter"` |

Storing these in the vector database enables efficient `WHERE`-clause filtering
during search (e.g., "search only in the `api-service` repository").

### 8.2. Rich metadata (relational store)

Detailed, potentially large information stored in a secondary relational database
(SQLite or PostgreSQL), linked by `chunk_id`:

| Data | Examples |
|------|----------|
| Git context | Full commit messages, author/committer names/emails, dates |
| Analysis results | LLM analysis outputs, complexity scores, lint results (JSON) |
| File history | Blame information, change frequency |

### Why separate?

- Keeps the vector index smaller and faster for core similarity search
- Avoids vector database limitations with large text fields
- Allows metadata updates without modifying the vector store
- Enables complex SQL queries on metadata

### 8.3. Metadata store configuration

```toml
[semantiscan.metadata_store]
enable = true
type = "sqlite"                     # or "postgresql"
path = ".semantiscan/metadata.db"   # SQLite path
# connection_string = "postgresql://..."  # PostgreSQL connection

[semantiscan.retrieval]
enrich_with_external_metadata = true   # Fetch rich metadata during query
```

### 8.4. How metadata flows

1. **Ingestion:** The `IngestionPipeline` extracts core metadata from chunks and
   passes it to `VectorStoreProtocol.add_chunks()`.  If the metadata store is
   enabled, rich metadata is sent to `MetadataStoreClient`.

2. **Retrieval:** The retrieval pipeline searches the vector store (with optional
   `WHERE` filtering on core metadata).  If enrichment is enabled, it fetches
   matching rich metadata from the relational store.

3. **Prompting:** Both core and enriched metadata are included in the context
   provided to the LLM, enabling source attribution and informed answers.


## 9. Vector Store Backends

Semantiscan supports two vector store backends through the `VectorStoreProtocol`:

### ChromaDB

The default backend, suitable for single-user / development deployments.

```toml
[semantiscan.database]
type = "chroma"
path = ".semantiscan/chroma_db"
collection_name = "my_project"
```

**Adapter:** `semantiscan/adapters/_chromadb_store.py` (direct) or via
`LLMCoreVectorStoreAdapter` (through llmcore).

### pgvector (PostgreSQL)

Production-grade backend for multi-user / server deployments.

```toml
[semantiscan.database]
type = "pgvector"
connection_string = "postgresql://user:pass@localhost:5432/semantiscan"
collection_name = "my_project"
```

**Adapter:** `semantiscan/adapters/_pgvector_store.py` (direct) or via
`LLMCoreVectorStoreAdapter` (through llmcore).

### Backend comparison

| Feature | ChromaDB | pgvector |
|---------|----------|----------|
| Setup | Zero (embedded) | Requires PostgreSQL + pgvector extension |
| Concurrency | Single-process | Multi-process / multi-user |
| Persistence | File-based | Database-backed |
| Filtering | `WHERE` clauses | Full SQL + `WHERE` clauses |
| Scalability | Small–medium | Medium–large |
| Best for | Development, single-user | Production, shared deployments |

Both backends implement the same `VectorStoreProtocol` interface, ensuring
feature parity and allowing seamless switching via configuration.


## 10. Configuration

### Unified mode (with llmcore)

All embedding and storage settings live in llmcore's `config.toml` under the
`[semantiscan.*]` namespace:

```toml
[semantiscan.database]
type = "chroma"
path = ".semantiscan/chroma_db"
collection_name = "my_codebase"

[semantiscan.embeddings]
default_model = "nomic"

[semantiscan.embeddings.models.nomic]
provider = "ollama"
model_name = "nomic-embed-text"
base_url = "http://localhost:11434"
max_request_tokens = 8192
device = "cpu"
```

### Standalone mode

In standalone mode, the same settings live in semantiscan's own `config.toml`
without the `semantiscan.` prefix:

```toml
[database]
type = "chroma"
path = ".semantiscan/chroma_db"

[embeddings]
default_model = "minilm"

[embeddings.models.minilm]
provider = "sentence-transformers"
model_name = "all-MiniLM-L6-v2"
device = "cpu"
```

### Key configuration parameters

| Setting | Description | Default |
|---------|-------------|---------|
| `embeddings.default_model` | Key name of the default embedding model | `"default"` |
| `embeddings.models.<key>.provider` | Provider: `sentence-transformers`, `openai`, `ollama` | — |
| `embeddings.models.<key>.model_name` | Model identifier | — |
| `embeddings.models.<key>.device` | Compute device: `cpu`, `cuda`, `mps` | `"cpu"` |
| `embeddings.models.<key>.api_key_env` | Environment variable for API key | — |
| `embeddings.models.<key>.base_url` | Base URL for Ollama or custom endpoints | — |
| `embeddings.models.<key>.max_request_tokens` | Max tokens per request / sub-chunking trigger | model default |
| `embeddings.models.<key>.tokenizer_name` | Tokenizer for token estimation | auto-detected |
| `embeddings.models.<key>.uses_doc_query_prefixes` | Enable doc/query prefix handling | `false` |
| `embeddings.models.<key>.query_prefix` | Prefix prepended to queries | `""` |
| `embeddings.models.<key>.document_prefix` | Prefix prepended to documents | `""` |
| `database.type` | Vector store backend: `chroma` or `pgvector` | `"chroma"` |
| `database.path` | ChromaDB persistence path | `".semantiscan/chroma_db"` |
| `database.connection_string` | pgvector connection string | — |
| `metadata_store.enable` | Enable rich metadata store | `false` |
| `metadata_store.type` | Metadata store type: `sqlite` or `postgresql` | `"sqlite"` |
| `retrieval.enrich_with_external_metadata` | Fetch rich metadata during queries | `false` |

### Important: Embedding-collection binding

When switching embedding models, existing collections become incompatible because
vector dimensions change.  You must either re-index with the new model or use
a new collection name.

For detailed configuration examples, see the
[Configuration Guide](configuration_guide.md).


## Source Files Reference

| Component | File |
|-----------|------|
| EmbedderProtocol | `semantiscan/protocols.py` |
| LLMCore embedding adapter | `semantiscan/adapters/llmcore_adapter.py` |
| Standalone adapters (SimpleEmbedder) | `semantiscan/adapters/standalone.py` |
| Direct ChromaDB adapter | `semantiscan/adapters/_chromadb_store.py` |
| Direct pgvector adapter | `semantiscan/adapters/_pgvector_store.py` |
| Legacy EmbeddingManager (deprecated) | `semantiscan/core/embedding/manager.py` |
| Metadata store client | `semantiscan/core/metadata/store_client.py` |
| Embedding cache | `semantiscan/cache/embedding_cache.py` |
| Query cache | `semantiscan/cache/query_cache.py` |
| Configuration models | `semantiscan/config_models.py` |
| Ingestion pipeline | `semantiscan/pipelines/ingest.py` |
