# Semantiscan v0.31.0 — Usage Guide

## Quick Start

```bash
# Index a codebase
semantiscan ingest ./my-project

# Ask a question (RAG-powered)
semantiscan ask "How does the authentication system work?"

# Retrieve relevant chunks (no LLM synthesis)
semantiscan query "JWT token validation"
```

## New in v0.24.0

### Template Variables (`--set`, `--values-file`)

Pass template variables to customize prompt assembly during `ask` queries.

**Inline variables** with `--set` (repeatable):

```bash
semantiscan ask "Explain the error handling" \
  --set language=python \
  --set framework=fastapi
```

**From a file** with `--values-file` (TOML or JSON):

```toml
# vars.toml
language = "python"
framework = "fastapi"
template = "code_review"   # use a named prompt template
```

```bash
semantiscan ask "Review this module" --values-file vars.toml
```

When both `--set` and `--values-file` are provided, `--set` values
take precedence (override file values).

### Query Rewriting (`--rewrite-query`)

Let the LLM rewrite your query for better retrieval before searching:

```bash
semantiscan ask "how does auth work" --rewrite-query
# Internally rewrites → "python authentication JWT middleware handler"
# Then uses the rewritten query for vector search
```

Disable explicitly:

```bash
semantiscan ask "exact phrase search" --no-rewrite-query
```

### Repository Name Override (`--repo-name`)

Override the repository name stored in chunk metadata:

```bash
semantiscan ingest ./my-project --repo-name my-library-v2
```

Useful when:
- Ingesting from a build directory where the folder name is generic
- Re-ingesting with a different logical name
- Cross-referencing chunks from multiple repositories

### Contextual Enrichment (`--contextual`)

Enable LLM-based contextual enrichment during ingestion.  Each chunk
is annotated with additional context about its role in the codebase:

```bash
semantiscan ingest ./my-project --contextual
```

Requires an LLM to be configured.  See [Configuration](#configuration).

## Python API

### Basic RAG Query

```python
from semantiscan.api import ask, ask_sync

# Async
result = await ask(
    "How does the auth middleware work?",
    collection="my-project",
    storage=my_storage,
    embedder=my_embedder,
    llm=my_llm,
)
print(result.answer)
print(f"Sources: {result.source_count}")

# Sync wrapper
result = ask_sync("same question", collection="my-project", ...)
```

### Template Variables (API)

```python
result = await ask(
    "Explain the error handling",
    collection="my-project",
    storage=storage, embedder=embedder, llm=llm,
    template_vars={
        "language": "python",
        "framework": "fastapi",
        "template": "code_review",  # optional: named template
    },
)
```

### Query Rewriting (API)

```python
result = await ask(
    "how does auth work",
    collection="my-project",
    storage=storage, embedder=embedder, llm=llm,
    rewrite_query=True,  # LLM rewrites query before retrieval
)
```

### Data Models

v0.24.0 consolidates retrieval data models into `semantiscan.models.queries`:

```python
from semantiscan.models.queries import (
    RetrievalMethod,   # Enum: VECTOR, DENSE, SPARSE, HYBRID, HYDE, ...
    RetrievalResult,   # Single chunk with score + metadata
    RetrievalBatch,    # Batch with aggregate operations
    QueryResult,       # Full RAG answer
)

# Construct from raw backend results
result = RetrievalResult.from_raw_result(
    {"id": "chunk_1", "document": "code here", "distance": 0.3},
    method="dense",
)

# Construct from serialized dict (handles legacy field names)
result = RetrievalResult.from_dict({
    "id": "chunk_1",          # legacy: maps to chunk_id
    "document": "code",       # legacy: maps to content
    "retrieval_method": "hybrid",  # legacy: maps to strategy
})

# Format for LLM context
context = result.to_context_string()
# → "[Source: main.py:10-15, relevance: 0.85]\ndef hello(): pass"

# Batch operations
batch = RetrievalBatch(results=[r1, r2, r3], query="test")
print(batch.avg_score)                        # Average relevance
print(batch.top_result.source_file)           # Best match file
filtered = batch.filter_by_score(0.8)         # Score threshold
deduped = batch.deduplicate(by="content")     # Remove duplicates
context = batch.to_context_string(max_results=5)  # LLM context
```

> **Migration note:** `semantiscan.models.retrieval` is deprecated.
> New code should import from `semantiscan.models.queries`.
> The legacy module will be removed in v1.0.

## Configuration

Semantiscan reads configuration from `~/.config/semantiscan/config.toml`
(or `$SEMANTISCAN_CONFIG`).  Key sections:

```toml
[storage]
backend = "chromadb"          # or "pgvector"
persist_directory = "~/.local/share/semantiscan/db"

[embedding]
provider = "openai"
model = "text-embedding-3-small"

[llm]
provider = "anthropic"
model = "claude-sonnet-4-20250514"
enable_query_rewriting = false   # default for --rewrite-query

[indexing]
batch_size = 100
supported_extensions = [".py", ".js", ".ts", ".go", ".rs", ".java"]
```

Initialize a default config:

```bash
semantiscan config init
semantiscan config show
semantiscan config validate
```

### Inspecting the Full Configuration Tree

The `config tree` command displays the **complete merged configuration** as the
system sees it — both llmcore and semantiscan defaults, user config files, and
environment variable overrides — without initializing any LLM providers:

```bash
# Full tree (TOML-formatted, syntax-highlighted)
semantiscan config tree

# Filter to a single top-level section
semantiscan config tree --section llmcore
semantiscan config tree --section semantiscan
semantiscan config tree --section providers
semantiscan config tree --section logging

# JSON output (machine-readable, pipe-friendly)
semantiscan config tree --json
semantiscan config tree --json --section agents

# Flat dot-notation key=value pairs (grep-friendly)
semantiscan config tree --flat
semantiscan config tree --flat --section semantiscan

# Show which sources were loaded and their precedence
semantiscan config tree --sources

# Combine: see how a custom config file changes the tree
semantiscan config tree --config /path/to/custom.toml --sources
```

**Note:** `config show` displays only the semantiscan section (as used by the
CLI context), while `config tree` displays the entire unified configuration
across all namespaces.

## Common Workflows

### Index and Query a Project

```bash
# 1. Index
semantiscan ingest ~/projects/my-app -c my-app

# 2. Query (retrieval only)
semantiscan query "database connection pool" -c my-app --top-k 5

# 3. Ask (full RAG)
semantiscan ask "How is the database connection pool configured?" -c my-app

# 4. Ask with JSON output
semantiscan ask "List all API endpoints" -c my-app --json
```

### Multi-Language Project with Filters

```bash
# Index only Python and TypeScript
semantiscan ingest ./monorepo --languages python,typescript

# Exclude test directories
semantiscan ingest ./project --exclude "tests,__pycache__,node_modules"
```

### Incremental Updates

```bash
# First ingestion
semantiscan ingest ./project -c myproject --mode snapshot

# After code changes — only re-index modified files
semantiscan ingest ./project -c myproject --mode incremental
```

### Git History Ingestion

```bash
# Index the current snapshot + git blame metadata
semantiscan ingest ./project --mode historical

# Delta mode: only commits since last ingestion
semantiscan ingest ./project --mode historical_delta
```

### Dry Run

```bash
# Preview what would be indexed
semantiscan ingest ./project --dry-run
```

## Retrieval Strategies

```bash
# Vector similarity (default)
semantiscan ask "auth flow" --strategy vector

# BM25 keyword search
semantiscan ask "authenticate user" --strategy sparse

# Hybrid (vector + BM25 fusion)
semantiscan ask "JWT validation" --strategy hybrid
```

## Index Management

```bash
# List all collections
semantiscan index list

# Collection statistics
semantiscan index status my-collection

# Delete a collection
semantiscan index delete my-collection

# Export index metadata
semantiscan index export my-collection -o export.json

# Compact storage
semantiscan index compact my-collection
```
