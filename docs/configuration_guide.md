# Semantiscan Configuration Guide

**Version**: 0.30.0  
**Last updated**: February 2026

This guide covers every configuration parameter for Semantiscan, the loading mechanisms, and how settings interact with [llmcore](https://github.com/araray/llmcore) and [confy](https://github.com/araray/confy).

---

## Table of Contents

1. [Configuration Architecture](#1-configuration-architecture)
2. [Loading Precedence](#2-loading-precedence)
3. [Database (Vector Store)](#3-database-vector-store)
4. [Metadata Store](#4-metadata-store)
5. [Embeddings](#5-embeddings)
6. [Chunking](#6-chunking)
7. [Ingestion](#7-ingestion)
8. [LLM (Query Answering)](#8-llm-query-answering)
9. [Retrieval](#9-retrieval)
10. [Logging](#10-logging)
11. [Discovery](#11-discovery)
12. [Environment Variables](#12-environment-variables)
13. [CLI Flag Overrides](#13-cli-flag-overrides)
14. [Migration Guide](#14-migration-guide)
15. [Validation Rules & Cross-Section Dependencies](#15-validation-rules--cross-section-dependencies)

---

## 1. Configuration Architecture

Semantiscan supports two configuration modes depending on how it is deployed.

### Unified Mode (with llmcore — recommended)

All configuration lives in llmcore's unified `config.toml`, managed by the [confy](https://github.com/araray/confy) library. Semantiscan settings are nested under the `[semantiscan]` section. There are no separate semantiscan config files.

```
~/.config/llmcore/config.toml          ← Single file, single source of truth
  ├── [llmcore]                         ← Core library settings
  ├── [logging]                         ← Unified logging
  ├── [providers.*]                     ← LLM providers (OpenAI, Anthropic, Ollama, Gemini, …)
  ├── [storage.session]                 ← Session storage (SQLite, PostgreSQL, JSON)
  ├── [storage.vector]                  ← Vector storage (chromadb, pgvector)
  ├── [embedding.*]                     ← Embedding model configs
  ├── [semantiscan]                     ← All semantiscan settings
  │   ├── [semantiscan.database]
  │   ├── [semantiscan.metadata_store]
  │   ├── [semantiscan.embeddings]
  │   ├── [semantiscan.chunking]
  │   ├── [semantiscan.ingestion]
  │   ├── [semantiscan.llm]
  │   └── (retrieval — planned for upcoming spec update)
  └── …
```

The consumer application (e.g. llmchat, wairu, or custom scripts) creates an `LLMCore` instance, and semantiscan accesses its config section via `llmcore_instance.config.semantiscan` or the adapter layer.

### Standalone Mode (without llmcore)

When running without llmcore, semantiscan delegates configuration loading to [confy](https://github.com/araray/confy) (v0.4.0+) using its `app_defaults` and `app_prefixes` features. The `config/loader.py` module provides:

1. `DEFAULT_CONFIG` — Built-in defaults for all semantiscan settings
2. `get_app_defaults()` — Returns a deep copy of defaults for confy registration
3. `validate_config()` — Validates semantiscan-specific config values
4. `load_config()` — **Deprecated shim** that delegates to confy internally

The recommended standalone loading pattern is:

```python
from confy.loader import Config
from semantiscan.config.loader import get_app_defaults

cfg = Config(
    app_defaults={"semantiscan": get_app_defaults()},
    file_paths=[("my_config.toml", "semantiscan")],   # Optional
    app_prefixes={"semantiscan": "SEMANTISCAN"},       # SEMANTISCAN_* env vars
    load_dotenv_file=True,
)
ss_config = cfg.app("semantiscan").as_dict()
```

If confy is not installed, `load_config()` falls back to returning a deep copy of `DEFAULT_CONFIG`.

Settings are validated through Pydantic models defined in `semantiscan/config_models.py` (`AppConfig` root model) regardless of loading mode.

---

## 2. Loading Precedence

Settings are applied in the following order. Higher-numbered sources override lower-numbered ones.

### Unified Mode (llmcore + confy)

| Priority | Source | Example |
|---|---|---|
| 1 (lowest) | Package defaults | `llmcore/config/default_config.toml` |
| 2 | User config file | `~/.config/llmcore/config.toml` |
| 3 | Custom config file | `LLMCore.create(config_file_path="./project.toml")` |
| 4 | Environment variables | `LLMCORE_SEMANTISCAN__DATABASE__PATH="/data/chroma"` |
| 5 (highest) | Code / CLI overrides | `--top-k 20`, `config_overrides={…}` |

### Standalone Mode

| Priority | Source | Example |
|---|---|---|
| 1 (lowest) | Built-in defaults | `DEFAULT_CONFIG` in `config/loader.py` |
| 2 | Config file | `./config.toml` or `~/.config/semantiscan/config.toml` |
| 3 | Environment variables | `SEMANTISCAN_DATABASE_PATH="/data/chroma"` |
| 4 (highest) | CLI flags / runtime overrides | `--db-path /data/chroma` |

---

## 3. Database (Vector Store)

Controls the vector database where code chunk embeddings are stored and queried.

```toml
[semantiscan.database]
type = "chromadb"                          # Vector database backend
path = "~/.llmcore/chroma_db"             # Storage path for ChromaDB
collection_name = "default_semantiscan"    # Default collection name
```

### Parameters

**`type`** — Backend type.

- Values: `"chromadb"` (currently supported), `"pgvector"` (via llmcore storage layer)
- Default: `"chromadb"`
- ChromaDB is embedded and requires zero external setup. For pgvector, configure `[storage.vector.pgvector]` in the llmcore section and use the llmcore adapter.

**`path`** — Filesystem path for ChromaDB persistent storage.

- Default: `"~/.llmcore/chroma_db"`
- Tilde (`~`) is expanded at runtime. The directory is created if it does not exist.
- For unified deployments, this should match llmcore's `[storage.vector.chromadb]` path to share a single ChromaDB instance.
- CLI flag: `--db-path <PATH>` · Env: `SEMANTISCAN_DATABASE_PATH`

**`collection_name`** — Default collection within the vector store.

- Default: `"default_semantiscan"`
- Collections isolate data. Use different names for different codebases or experiments.
- Naming convention: `{scope}_{project}[_{variant}]` (e.g. `semantiscan_myapp`, `semantiscan_myapp_v2`).
- A collection is bound to the embedding model used during ingestion. Switching models requires a new collection or re-indexing.
- Env: `SEMANTISCAN_DB_COLLECTION_NAME`

---

## 4. Metadata Store

Optional external relational database for rich metadata that is too large or structured for the vector store (Git commit info, file history, ingestion state).

```toml
[semantiscan.metadata_store]
enable = false                                      # Enable/disable
type = "sqlite"                                     # "sqlite" or "postgresql"
path = "~/.local/share/semantiscan/metadata.db"     # SQLite path
connection_string = ""                              # PostgreSQL connection string
table_name = "chunk_metadata"                       # Chunk metadata table
ingestion_log_table_name = "ingestion_log"          # Ingestion state tracking
file_history_table_name = "file_history"            # File change tracking
```

### Parameters

**`enable`** — Whether to activate the metadata store.

- Default: `false`
- Required for: Git-aware ingestion modes (`historical`, `historical_delta`, `incremental`), commit analysis, and enriching retrieval results with commit metadata.

**`type`** — Backend type.

- Values: `"sqlite"`, `"postgresql"`
- SQLite is self-contained. PostgreSQL support is available for production multi-user deployments.

**`path`** — SQLite database file path. Required when `type = "sqlite"` and `enable = true`.

**`connection_string`** — PostgreSQL connection URI. Required when `type = "postgresql"` and `enable = true`.  
Format: `postgresql://user:password@host:port/dbname`

**`table_name`** — Table for storing enriched chunk metadata (authors, commit messages, blame info).

**`ingestion_log_table_name`** — Table for tracking per-repo/branch ingestion state (commit hashes, timestamps). Enables incremental ingestion to resume where it left off.

**`file_history_table_name`** — Table for per-file change tracking in `historical_delta` mode.

---

## 5. Embeddings

Defines which embedding models are available and which one is active. Semantiscan uses these models to convert text chunks into vector representations for similarity search.

When integrated with llmcore, actual embedding generation is delegated to llmcore's `EmbeddingManager`. The settings here identify model configurations and their parameters.

```toml
[semantiscan.embeddings]
default_model = "sentence_transformer_local"    # Active model key

[semantiscan.embeddings.models.sentence_transformer_local]
provider = "sentence-transformers"
model_name = "all-MiniLM-L6-v2"
device = "cpu"                      # "cpu" | "cuda" | "mps"
max_request_tokens = 8000
base_url = ""
tokenizer_name = ""
uses_doc_query_prefixes = false
query_prefix = ""
document_prefix = ""

[semantiscan.embeddings.models.openai_ada]
provider = "openai"
model_name = "text-embedding-ada-002"
device = "cpu"
api_key_env = "OPENAI_API_KEY"
max_request_tokens = 8000
base_url = ""
tokenizer_name = "cl100k_base"
uses_doc_query_prefixes = false
query_prefix = ""
document_prefix = ""

[semantiscan.embeddings.models.openai_large]
provider = "openai"
model_name = "text-embedding-3-large"
device = "cpu"
api_key_env = "OPENAI_API_KEY"
max_request_tokens = 8000
base_url = ""
tokenizer_name = "cl100k_base"
uses_doc_query_prefixes = false
query_prefix = ""
document_prefix = ""

[semantiscan.embeddings.models.ollama_nomic]
provider = "ollama"
model_name = "nomic-embed-text:latest"
device = "cpu"
api_key_env = ""
max_request_tokens = 2048
base_url = "http://localhost:11434"
tokenizer_name = ""
uses_doc_query_prefixes = false
query_prefix = ""
document_prefix = ""
```

### Top-Level

**`default_model`** — Key referencing one of the entries in `embeddings.models.*`.

- Default: `"sentence_transformer_local"`
- Must exactly match a defined model key. Validated at startup.
- Changing this after ingestion will cause dimension mismatches unless you re-index into a new collection.
- CLI flag: `--embedding-model <KEY>` · Env: `SEMANTISCAN_EMBEDDING_MODEL`

### Per-Model Settings

**`provider`** — Backend responsible for generating embeddings.

- Values: `"sentence-transformers"` (local HuggingFace), `"openai"`, `"ollama"`, `"google"`
- Determines library dependencies, cost profile, and latency characteristics.

**`model_name`** — Identifier passed to the provider to load the correct model.

- Examples: `"all-MiniLM-L6-v2"`, `"text-embedding-3-large"`, `"nomic-embed-text:latest"`

**`device`** — Hardware target for local models (`sentence-transformers` only).

- Values: `"cpu"`, `"cuda"` (NVIDIA GPU), `"mps"` (Apple Silicon)
- Default: `"cpu"`
- GPU dramatically accelerates embedding generation for large codebases.

**`api_key_env`** — Name of the environment variable containing the API key (for cloud providers).

- Example: `"OPENAI_API_KEY"` — semantiscan reads `os.environ["OPENAI_API_KEY"]` at runtime.

**`max_request_tokens`** — Maximum token payload per embedding batch request.

- Default: `8000`
- Also serves as the threshold for sub-chunking: any initial chunk exceeding this token count is automatically split using the `SubChunker`.
- Set this to match or stay below your model's maximum input token limit.

**`base_url`** — API endpoint URL (for Ollama or custom OpenAI-compatible endpoints).

- Default: `""` (uses provider's standard endpoint)
- Ollama default: `"http://localhost:11434"`

**`tokenizer_name`** — Explicit tiktoken encoding name for accurate token counting.

- Example: `"cl100k_base"` for OpenAI models
- If empty, semantiscan falls back to heuristic estimation (chars / 4).

**`uses_doc_query_prefixes`** — Whether the model requires different text prefixes for documents vs. queries (e.g. E5, BGE models).

- If `true`, `query_prefix` and `document_prefix` are prepended automatically.

### Dimension Reference

| Model | Dimensions | Provider |
|---|---|---|
| all-MiniLM-L6-v2 | 384 | sentence-transformers |
| text-embedding-ada-002 | 1536 | OpenAI |
| text-embedding-3-small | 1536 | OpenAI |
| text-embedding-3-large | 3072 | OpenAI |
| nomic-embed-text | 768 | Ollama |
| text-embedding-004 | 768 | Google |

---

## 6. Chunking

Controls how source files are parsed and split into chunks during ingestion. Effective chunking is the foundation of RAG quality — chunks should be semantically coherent, appropriately sized, and preserve code structure boundaries.

Semantiscan supports four strategy types, selected per file extension:

| Type | Key Field | Best For | Dependencies |
|---|---|---|---|
| **ANTLR** | `grammar` + `entry_points` | Source code with available grammars | ANTLR4 + JRE |
| **Tree-sitter** | (built-in language detection) | Source code (100+ languages) | `tree-sitter-languages` |
| **Format** | `parser` | Structured data (YAML, JSON, TOML, XML) | `pyyaml`, stdlib |
| **Agnostic** | `method` | Plain text, Markdown, logs, RST | — |

```toml
[semantiscan.chunking]
default_strategy = "RecursiveSplitter"          # Fallback for unrecognized extensions

# ── ANTLR strategies (syntax-aware) ────────────────────────────────
[semantiscan.chunking.strategies.python_code]
extensions = [".py", ".pyw"]
grammar = "Python3"
entry_points = ["funcdef", "async_funcdef", "classdef", "decorated"]
parser = ""
method = ""
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.java_code]
extensions = [".java"]
grammar = "Java"
entry_points = ["methodDeclaration", "classDeclaration", "interfaceDeclaration"]
parser = ""
method = ""
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.cpp_code]
extensions = [".cpp", ".cc", ".cxx", ".hpp", ".h", ".hxx"]
grammar = "CPP14"
entry_points = ["functionDefinition", "classSpecifier"]
parser = ""
method = ""
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.go_code]
extensions = [".go"]
grammar = "Golang"
entry_points = ["functionDecl", "methodDecl", "typeSpec"]
parser = ""
method = ""
strategy_sequence = []
hybrid_content = false

# ── Format strategies (structure-aware) ────────────────────────────
[semantiscan.chunking.strategies.yaml_format]
extensions = [".yaml", ".yml"]
grammar = ""
entry_points = []
parser = "PyYAML"
method = ""
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.json_format]
extensions = [".json"]
grammar = ""
entry_points = []
parser = "json"
method = ""
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.toml_format]
extensions = [".toml"]
grammar = ""
entry_points = []
parser = "tomli"
method = ""
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.xml_format]
extensions = [".xml"]
grammar = ""
entry_points = []
parser = "xml.etree.ElementTree"
method = ""
strategy_sequence = []
hybrid_content = false

# ── Agnostic strategies (text-based) ──────────────────────────────
[semantiscan.chunking.strategies.markdown_agnostic]
extensions = [".md", ".markdown"]
grammar = ""
entry_points = []
parser = ""
method = "RecursiveSplitter"
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.text_agnostic]
extensions = [".txt"]
grammar = ""
entry_points = []
parser = ""
method = "RecursiveSplitter"
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.logs_agnostic]
extensions = [".log"]
grammar = ""
entry_points = []
parser = ""
method = "LineSplitter"
strategy_sequence = []
hybrid_content = false

[semantiscan.chunking.strategies.rst_agnostic]
extensions = [".rst"]
grammar = ""
entry_points = []
parser = ""
method = "RecursiveSplitter"
strategy_sequence = []
hybrid_content = false

# ── Chunking method parameters ────────────────────────────────────
[semantiscan.chunking.parameters.RecursiveSplitter]
chunk_size = 1000           # Target chunk size (characters)
chunk_overlap = 150         # Overlap between consecutive chunks

[semantiscan.chunking.parameters.LineSplitter]
lines_per_chunk = 50        # Lines per chunk

[semantiscan.chunking.parameters.SubChunker]
chunk_size = 500            # Size for sub-chunking oversized chunks
chunk_overlap = 50          # Overlap for sub-chunks
```

### Top-Level

**`default_strategy`** — Fallback chunking method for files whose extension does not match any defined strategy.

- Default: `"RecursiveSplitter"`
- Must reference a method name whose parameters are defined in `[chunking.parameters.*]`.

### Per-Strategy Fields

Each strategy entry under `[chunking.strategies.<name>]` requires exactly one of `grammar`, `parser`, or `method` to identify the strategy type.

**`extensions`** — List of file extensions (with leading dot) this strategy handles.

- Case-insensitive matching is applied internally.
- Overlapping extensions across strategies may lead to unpredictable behavior; keep extensions unique.

**`grammar`** — ANTLR grammar name for syntax-aware parsing.

- Requires `entry_points` to be non-empty.
- Requires ANTLR4 setup: Java Runtime, ANTLR JAR, and running `scripts/build_antlr_parsers.py` for the grammar.
- Produces high-quality semantic chunks aligned to function, class, and method boundaries.

**`entry_points`** — ANTLR parser rule names identifying chunk boundaries.

- Must match rule names in the corresponding `.g4` grammar file (case-sensitive).
- Common examples: `funcdef`, `classdef` (Python), `methodDeclaration`, `classDeclaration` (Java).

**`parser`** — Format-aware parser for structured data files.

- Values: `"PyYAML"`, `"json"`, `"tomli"`, `"xml.etree.ElementTree"`

**`method`** — Agnostic text-splitting method.

- Values: `"RecursiveSplitter"`, `"LineSplitter"`, `"WholeFile"`
- Uses parameters from the corresponding `[chunking.parameters.<method>]` section.

**`hybrid_content`** — Whether this file type may contain mixed content (e.g. Markdown with embedded code). Reserved for future use.

**`strategy_sequence`** — Ordered list of strategies to try in sequence. Reserved for advanced chaining.

### Method Parameters

**RecursiveSplitter** — Splits on semantic separators (`\n\n`, `\n`, ` `) while staying below the target size.

- `chunk_size` (default: `1000`): target chunk size in characters.
- `chunk_overlap` (default: `150`): characters duplicated between consecutive chunks for context continuity.

**LineSplitter** — Groups a fixed number of lines per chunk.

- `lines_per_chunk` (default: `50`): suitable for log files and line-oriented data.

**SubChunker** — Secondary splitter invoked automatically when any strategy produces a chunk exceeding `max_request_tokens`.

- `chunk_size` (default: `500`): target for the resulting sub-chunks. Set significantly below `max_request_tokens`.
- `chunk_overlap` (default: `50`): maintains context continuity within the split.

### Tree-sitter Chunking

In addition to the ANTLR-based strategies configured above, semantiscan includes a tree-sitter chunking engine (`semantiscan/core/chunking/strategies/treesitter.py`) that supports 100+ programming languages via the `tree-sitter-languages` package without requiring external grammar setup. Tree-sitter chunking:

- Respects AST boundaries (never splits mid-function/class)
- Associates docstrings and comments with their parent symbols
- Handles nested structures (methods within classes)
- Falls back gracefully for unsupported languages

Tree-sitter is used by the protocol-based API (`semantiscan.chunking.get_chunker()`) and can be selected via `strategy="tree_sitter"` in the Phase 1+ API. The ANTLR-based strategies defined in TOML remain available for the legacy pipeline API.

---

## 7. Ingestion

Controls the ingestion pipeline: parallel embedding, batch sizes, and Git-aware modes.

```toml
[semantiscan.ingestion]
embedding_workers = 4       # Parallel workers for embedding generation
batch_size = 100            # Chunks processed per parallel batch

[semantiscan.ingestion.git]
enabled = false                    # Enable Git-aware ingestion
default_ref = "main"               # Default branch
ingestion_mode = "snapshot"        # snapshot | historical | historical_delta | incremental
historical_start_ref = ""          # Starting ref for historical modes
enable_commit_analysis = false     # Extract commit metadata (authors, messages)
enable_commit_llm_analysis = false # Use LLM to summarize commit messages
commit_llm_provider_key = ""       # LLM provider for commit analysis
commit_llm_prompt_template = ""    # Custom prompt template for commit analysis
commit_message_filter_regex = []   # Regex patterns to exclude commits
```

### Top-Level

**`embedding_workers`** — Number of parallel workers for embedding generation.

- Default: `4`
- Increase for faster ingestion on multi-core machines. For API-based embeddings, consider rate limits.

**`batch_size`** — Number of chunks processed in each parallel batch.

- Default: `100`
- Larger batches improve throughput but increase memory usage.

### Git Settings

**`enabled`** — Activate Git-aware ingestion. Requires the target path to be a Git repository.

- Requires the metadata store to be enabled for modes other than `snapshot`.

**`ingestion_mode`** — How Git history is handled during ingestion.

| Mode | Behavior | Metadata Store Required |
|---|---|---|
| `snapshot` | Index the working tree as-is (latest files only) | No |
| `incremental` | Index only files changed since last ingestion | Yes |
| `historical` | Walk full commit history, index each state | Yes |
| `historical_delta` | Like historical but only tracks file-level diffs | Yes |

**`default_ref`** — Git branch or ref to use as the starting point.

**`enable_commit_analysis`** — Extract commit-level metadata (author, date, message) and associate it with indexed chunks.

**`enable_commit_llm_analysis`** — Use an LLM to generate summaries/analysis of commit messages. Requires `commit_llm_provider_key` to reference a valid provider in `[semantiscan.llm.providers.*]`.

---

## 8. LLM (Query Answering)

Configures the Large Language Model used for the `ask` command (answer synthesis from retrieved context) and optional features like query rewriting and commit analysis.

When integrated with llmcore, LLM calls are delegated to llmcore's provider system (with `enable_rag=False` for the external RAG pattern). The settings here specify which provider configuration to use.

```toml
[semantiscan.llm]
default_provider = "ollama_llama3"
prompt_template_path = ""
enable_query_rewriting = false
query_rewrite_provider_key = ""
show_sources_in_text = true
tokenizer_name = ""
context_buffer = 200

[semantiscan.llm.providers.ollama_llama3]
provider = "ollama"
model_name = "llama3:8b"
base_url = "http://localhost:11434"
api_key_env = ""
tokenizer_name = ""
context_buffer = 250
[semantiscan.llm.providers.ollama_llama3.parameters]
temperature = 0.5
num_ctx = 4096
top_p = 0.9
```

### Top-Level

**`default_provider`** — Key referencing an entry in `llm.providers.*`.

- Default: `"ollama_llama3"` (prioritizes local execution, no API costs)
- CLI flag: `--llm-provider <KEY>` · Env: `SEMANTISCAN_LLM_PROVIDER`

**`prompt_template_path`** — Path to a custom Jinja2/TOML prompt template file. If empty, the built-in template is used. See [docs/template_guide.md](template_guide.md).

**`enable_query_rewriting`** — Rewrite the user's query before retrieval using an LLM. Can improve retrieval quality by expanding or reformulating vague queries.

**`query_rewrite_provider_key`** — Provider key for query rewriting (separate from the answering provider). If empty, uses `default_provider`.

**`show_sources_in_text`** — Include source file paths and line numbers in the generated answer text.

**`tokenizer_name`** — Tiktoken encoding for prompt token counting. Used to truncate context to fit the LLM's context window.

**`context_buffer`** — Safety margin (in tokens) subtracted from the LLM's context window limit when assembling the prompt. Prevents truncation errors from token-counting inaccuracies.

- Default: `200`

### Per-Provider Settings

**`provider`** — Backend type. Values: `"ollama"`, `"openai"`.

**`model_name`** — Model identifier passed to the provider API.

**`base_url`** — API endpoint (Ollama or custom OpenAI-compatible).

**`api_key_env`** — Environment variable name containing the API key.

**`parameters`** — Provider-specific generation parameters:

- `temperature` (float, 0.0–1.0+): controls randomness. Lower = more focused.
- `num_ctx` (int, Ollama): context window size in tokens.
- `max_tokens` (int, OpenAI): maximum generated response tokens.
- `top_p` (float): nucleus sampling threshold.

---

## 9. Retrieval

Controls how relevant chunks are found and ranked during queries. Settings below are validated by `AppConfig` → `RetrievalConfig`.

```toml
# (In standalone config_models.py / legacy pipeline config)
[retrieval]
top_k = 7                         # Max chunks to retrieve
enable_hybrid_search = false      # Combine vector + BM25
bm25_k1 = 1.5                    # BM25 term frequency scaling
bm25_b = 0.75                    # BM25 document length normalization
```

### Parameters

**`top_k`** — Number of candidate chunks retrieved before context-window truncation.

- Default: `7`
- Higher values increase recall but may exceed LLM context limits.
- CLI flag: `--top-k <N>` · Env: `SEMANTISCAN_RETRIEVAL_TOP_K`

**`enable_hybrid_search`** — Augment vector similarity with BM25 keyword scoring.

- Default: `false`
- When enabled, both a vector search and a BM25 search are performed, and results are fused via Reciprocal Rank Fusion (RRF).
- Requires the `rank-bm25` library (included in core dependencies).
- Particularly helpful for queries containing specific identifiers, variable names, or acronyms.
- CLI flag: `--hybrid-search` / `--no-hybrid-search`

**`bm25_k1`** — BM25 term frequency saturation parameter.

- Default: `1.5` (standard IR value)
- Higher values give more weight to repeated terms.

**`bm25_b`** — BM25 document length normalization.

- Default: `0.75`
- `0` = no length penalty, `1` = full normalization.

### Advanced Retrieval (Protocol-Based API)

The protocol-based retrieval layer (`semantiscan/retrieval/`) supports additional strategies configured programmatically:

| Strategy | Class | Description |
|---|---|---|
| `"vector"` / `"dense"` | `VectorRetriever` | Embedding similarity search |
| `"sparse"` | `SparseRetriever` | BM25 keyword scoring |
| `"hybrid"` | `HybridRetriever` | Vector + BM25 with RRF |
| `"hyde"` | `HyDERetriever` | Hypothetical Document Embeddings |
| `"multi_query"` | `MultiQueryRetriever` | LLM query expansion + RRF fusion |

Strategies are created via `semantiscan.retrieval.get_retriever(strategy, ...)` and can be composed with reranking (`LLMReranker`, cross-encoder) and cross-collection search.

---

## 10. Logging

Logging is handled by llmcore's unified logging system (`llmcore.logging_config`), which provides consistent behavior across all ecosystem components.

### Unified Logging Configuration

```toml
[logging]
console_enabled = false                    # Console handler created but silent by default
console_level = "WARNING"                  # Level when console is enabled
console_format = "%(levelname)s - %(message)s"
file_enabled = true                        # Write to log files
file_level = "DEBUG"                       # Capture everything in file
file_directory = "~/.local/share/llmcore/logs"
file_mode = "per_run"                      # "per_run" or "single" (with rotation)
file_name_pattern = "{app}_{timestamp:%Y%m%d_%H%M%S}.log"
file_single_name = "{app}.log"             # Used when file_mode = "single"
file_format = "%(asctime)s [%(levelname)-8s] %(name)-30s - %(message)s (%(filename)s:%(lineno)d)"
rotation_max_bytes = 10485760              # 10 MB (file_mode="single" only)
rotation_backup_count = 5                  # Keep 5 rotated backups
display_min_level = "INFO"                 # Minimum level for display=True messages

[logging.components]
semantiscan = "INFO"    # DEBUG | INFO | WARNING | ERROR | CRITICAL
llmcore = "INFO"
confy = "WARNING"
urllib3 = "WARNING"
```

### Display Filter

When `console_enabled = false` (the default), the console handler still exists but only passes through log records that carry `extra={"display": True}`. This lets operational messages reach the user in "silent" mode while normal debug/info chatter stays file-only.

Use `log_display()` to emit display-tagged messages:

```python
from llmcore.logging_config import log_display
import logging

logger = logging.getLogger("semantiscan.indexing")
log_display(logger, logging.INFO, "Indexing %d files in %s", count, path)
```

The `display_min_level` setting controls the minimum level for display=True messages — a DEBUG record with display=True won't show on console if `display_min_level` is INFO.

### File Modes

**`per_run`** (default): Creates a new timestamped log file each invocation. Good for development and debugging individual runs.

**`single`**: Uses a persistent log file with automatic rotation via `RotatingFileHandler`. When the file exceeds `rotation_max_bytes`, it's renamed (`.1`, `.2`, etc.) and a fresh file is started. Good for long-running services and production deployments.

### Per-Component Log Levels

The `[logging.components]` section allows fine-grained control over individual logger levels without affecting other components:

```toml
[logging.components]
semantiscan = "DEBUG"    # Verbose semantiscan logging
llmcore = "WARNING"      # Quiet llmcore
httpx = "ERROR"          # Suppress HTTP client noise
```

---

## 11. Discovery

Controls how semantiscan discovers files during the `ingest` command.

```toml
[discovery]
use_gitignore = true
excluded_dirs = ["__pycache__", "node_modules", "build", "dist", "venv", ".venv"]
excluded_files = []
```

**`use_gitignore`** — Respect `.gitignore` patterns during file discovery.

- Default: `true`
- Requires the `gitignore-parser` library (included in core dependencies).
- Prevents accidental ingestion of build artifacts, dependencies, and secrets.

**`excluded_dirs`** — Directory names to skip globally (name-only matching, not full path).

- Applied in addition to `.gitignore` rules.

**`excluded_files`** — File names to skip globally.

- Useful for patterns not covered by `.gitignore` (e.g. `.DS_Store`, `config.local`).

---

## 12. Environment Variables

### Unified Mode (llmcore + confy)

All `[semantiscan]` settings can be overridden using environment variables with the `LLMCORE_` prefix. Use double underscores (`__`) to represent TOML nesting:

```bash
# Database
export LLMCORE_SEMANTISCAN__DATABASE__PATH="/data/chroma"
export LLMCORE_SEMANTISCAN__DATABASE__COLLECTION_NAME="my_project"

# Embeddings
export LLMCORE_SEMANTISCAN__EMBEDDINGS__DEFAULT_MODEL="openai_large"

# Ingestion
export LLMCORE_SEMANTISCAN__INGESTION__EMBEDDING_WORKERS="8"
export LLMCORE_SEMANTISCAN__INGESTION__BATCH_SIZE="200"

# Retrieval
export LLMCORE_SEMANTISCAN__RETRIEVAL__TOP_K="15"

# API keys (standard names, also recognized by llmcore)
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="..."
```

### Standalone Mode (confy app_prefixes)

When using confy with `app_prefixes={"semantiscan": "SEMANTISCAN"}`, environment variables use the `SEMANTISCAN_` prefix with double underscores (`__`) for nested keys:

```bash
export SEMANTISCAN_DATABASE__PATH="/data/chroma"
export SEMANTISCAN_DATABASE__COLLECTION_NAME="my_project"
export SEMANTISCAN_EMBEDDINGS__DEFAULT_MODEL="openai_large"
export SEMANTISCAN_RETRIEVAL__TOP_K="15"
export SEMANTISCAN_CHUNKING__CHUNK_SIZE="2000"
export SEMANTISCAN_INGESTION__BATCH_SIZE="200"
```

Both `LLMCORE_SEMANTISCAN__*` (primary prefix) and `SEMANTISCAN_*` (app prefix) work simultaneously. The primary prefix takes precedence when both set the same key.

---

## 13. CLI Flag Overrides

The CLI provides flags that override all other configuration sources for the current run:

| Flag | Affects | Example |
|---|---|---|
| `--config <PATH>` | Config file | `--config ./project.toml` |
| `--collection/-c <NAME>` | Active collection | `-c my_project` |
| `--db-path <PATH>` | Database path | `--db-path /data/chroma` |
| `--embedding-model <KEY>` | Embedding model | `--embedding-model openai_large` |
| `--provider <KEY>` | LLM provider override | `--provider openai` |
| `--model <NAME>` | LLM model override | `--model gpt-4o` |
| `--top-k <N>` | Retrieval top-k | `--top-k 20` |
| `--hybrid-search` | Enable hybrid search | `--hybrid-search` |
| `--verbose/-v` | Console verbosity | `-vv` (DEBUG level) |
| `--quiet/-q` | Suppress output | `--quiet` |
| `--json` | JSON output format | `--json` |
| `--no-color` | Disable colour output | `--no-color` |

---

## 14. Migration Guide

### From Pre-0.9 (Standalone CLI) to 0.23.x

1. **Configuration location**: Move settings from standalone `semantiscan/config.toml` to llmcore's `~/.config/llmcore/config.toml` under the `[semantiscan]` prefix:

   ```toml
   # Old: semantiscan/config.toml
   [database]
   path = "/my/path"

   # New: ~/.config/llmcore/config.toml
   [semantiscan.database]
   path = "/my/path"
   ```

2. **CLI restored**: The CLI has been re-added in v0.23.x. Install with `pip install semantiscan[cli]`.

3. **ANTLR still supported**: ANTLR grammars continue to work alongside the new tree-sitter support. Tree-sitter requires no external setup.

4. **Async API**: The new public API (`semantiscan.api`) is async-first. Synchronous wrappers (`retrieve_sync`, `ask_sync`, `index_codebase_sync`) are available.

5. **Protocol adapters**: LLM, embedding, and storage backends are now injected via protocols. Use `create_adapters_from_llmcore()` for llmcore integration or standalone adapters for independent use.

6. **Embeddings path**: Ensure `[semantiscan.database.path]` matches llmcore's `[storage.vector.chromadb.path]` to share a single ChromaDB instance.

### From 0.9.x (Library-Only) to 0.23.x

1. **CLI re-added**: `semantiscan ingest`, `semantiscan ask`, etc. are available again.
2. **New commands**: `structure`, `deps`, `eval`, `stats`, `prompt` are new or restored.
3. **No breaking changes** to `IngestionPipeline` and `QueryPipeline` APIs — they still accept `AppConfig`.
4. **New API surface**: `semantiscan.api` module with `retrieve()`, `ask()`, `index_codebase()`, etc.

### From 0.29.x to 0.30.x (Config Delegation to confy)

The internal config loading pipeline has been replaced by delegation to [confy](https://github.com/araray/confy) v0.4.0. This is largely transparent to users, but affects code that directly imported internal loader functions.

**What changed:**

| Function | Status | Replacement |
|---|---|---|
| `load_config()` | **Deprecated** — emits `DeprecationWarning` | Use `confy.Config(app_defaults={"semantiscan": get_app_defaults()})` |
| `merge_configs()` | **Removed** | Use `confy.loader.deep_merge()` |
| `load_from_toml()` | **Removed** | Use `confy.Config(file_path=...)` |
| `load_from_env()` | **Removed** | Use `confy.Config(app_prefixes={"semantiscan": "SEMANTISCAN"})` |
| `expand_path()` | **Removed** | Use `os.path.expanduser()` / `Path.expanduser()` |
| `DEFAULT_CONFIG` | **Unchanged** | Same dict, same location |
| `validate_config()` | **Unchanged** | Same function, same behavior |
| `get_app_defaults()` | **New** | Returns deep copy of `DEFAULT_CONFIG` for confy registration |
| `get_default_config()` | **New** | Alias for `get_app_defaults()` |
| `find_config_file()` | **Unchanged** | Still available for CLI diagnostics |

**Migration for `load_config()` callers:**

```python
# BEFORE (deprecated):
from semantiscan.config.loader import load_config
config = load_config(config_file="my.toml", overrides={"chunking": {"chunk_size": 2000}})
chunk_size = config["chunking"]["chunk_size"]

# AFTER (recommended):
from confy.loader import Config
from semantiscan.config.loader import get_app_defaults
cfg = Config(
    app_defaults={"semantiscan": get_app_defaults()},
    file_paths=[("my.toml", "semantiscan")],
    app_prefixes={"semantiscan": "SEMANTISCAN"},
)
chunk_size = cfg.app("semantiscan").chunking.chunk_size
```

The deprecated `load_config()` shim will be removed in v1.0.

---

## 15. Validation Rules & Cross-Section Dependencies

Semantiscan validates configuration at startup. The following rules are enforced:

### Existence Checks
- `embeddings.default_model` must match a key in `embeddings.models.*`.
- `llm.default_provider` must match a key in `llm.providers.*`.

### Conditional Requirements
- `metadata_store.enable = true` with `type = "sqlite"` → `path` must be non-empty.
- `metadata_store.enable = true` with `type = "postgresql"` → `connection_string` must be non-empty.
- `ingestion.git.ingestion_mode` in `{historical, historical_delta, incremental}` → `metadata_store.enable` must be `true`.
- `ingestion.git.enable_commit_llm_analysis = true` → `commit_llm_provider_key` must reference a valid provider.

### Embedding-Collection Binding
- A collection is bound to the embedding model (and its dimension) used during ingestion. Querying a collection with a different model will produce incorrect results or errors. Switching models requires re-indexing into a new collection.

### Weights Constraint (Planned Retrieval Config)
- `retrieval.hybrid.semantic_weight + keyword_weight` must equal `1.0`.
