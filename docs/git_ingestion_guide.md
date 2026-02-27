# Git-Aware Ingestion Guide

**Version**: 0.34.0
**Last updated**: February 2026

Semantiscan supports four Git-aware ingestion modes that combine code indexing
with rich commit metadata, blame information, and historical context.  This
enables queries like *"What changed in the auth module recently?"* or
*"Show me code written by Alice in the payment system."*

---

## Table of Contents

1. [Overview](#1-overview)
2. [Ingestion Modes](#2-ingestion-modes)
3. [CLI Usage](#3-cli-usage)
4. [Library API Usage](#4-library-api-usage)
5. [Git Metadata Fields](#5-git-metadata-fields)
6. [Blame Enrichment](#6-blame-enrichment)
7. [Incremental State Tracking](#7-incremental-state-tracking)
8. [Configuration Reference](#8-configuration-reference)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Overview

When semantiscan indexes a Git repository, it can go beyond a simple
directory scan by leveraging commit history, authorship, and file change
information.  The ingestion mode controls _how_ the repository is traversed
and _what_ metadata is attached to each indexed chunk.

The entry points are:

- **CLI**: `semantiscan ingest <path> --mode <mode>`
- **Library**: `await semantiscan.api.index_codebase(path, mode=...)`

Both delegate to `IndexManager`, which coordinates file discovery, chunking,
embedding, storage, and optional LLM analysis.

### When to use Git-aware ingestion

| Scenario | Recommended mode |
|----------|-----------------|
| First-time indexing of a project | `snapshot` (default) |
| Regular CI/CD re-indexing | `incremental` |
| Auditing the full history of a repo | `historical` |
| Tracking what changed per commit efficiently | `historical_delta` |

---

## 2. Ingestion Modes

### 2.1 `snapshot` (default)

Index **all tracked files** at a specific Git ref (HEAD by default).  This is
equivalent to a plain directory index but with Git metadata attached to each
chunk.

- **Best for**: Initial indexing, fresh rebuilds.
- **Performance**: O(n) where n = total tracked files.
- **Metadata**: Attaches current HEAD commit info to every chunk.

### 2.2 `incremental`

Index **only files that changed** since the last ingestion run.  Requires a
prior run to have established a state file (see §7).

- **Best for**: Regular updates, CI/CD pipelines.
- **Performance**: O(m) where m = number of changed files since last run.
- **Pre-requisite**: A prior `snapshot` (or any mode) must have run to
  establish the baseline commit in the state file.

### 2.3 `historical`

Index **all files at every commit** in a given range.  Each commit produces a
full snapshot of its tracked files.

- **Best for**: Comprehensive repository history analysis.
- **Performance**: O(c × n) where c = commits in range, n = average files
  per commit.
- **⚠ Warning**: Very slow for large repositories.  Consider
  `historical_delta` instead.
- **Requires**: At least `--end-ref` (defaults to HEAD if omitted).

### 2.4 `historical_delta`

Index **only changed files at each commit** in a range.  This is the most
efficient historical mode — it captures the same commit-level context as
`historical` but skips unchanged files.

- **Best for**: Efficient historical analysis with commit context.
- **Performance**: O(c × m) where c = commits, m = average changes per commit.
- **Requires**: At least `--end-ref`.

---

## 3. CLI Usage

### Basic snapshot (default)

```bash
# Index current HEAD
semantiscan ingest ./my-project --collection my-project

# Force re-index even if files haven't changed
semantiscan ingest ./my-project -c my-project --force
```

### Incremental updates

```bash
# First run establishes the baseline
semantiscan ingest ./my-project -c my-project --mode snapshot

# Subsequent runs only process changes
semantiscan ingest ./my-project -c my-project --mode incremental
```

### Historical analysis

```bash
# Index all commits from v1.0 to HEAD
semantiscan ingest ./my-project -c my-project \
    --mode historical_delta \
    --start-ref v1.0 \
    --end-ref HEAD

# Index full history of a specific range
semantiscan ingest ./my-project -c my-project \
    --mode historical \
    --start-ref abc1234 \
    --end-ref def5678
```

### With blame enrichment

```bash
# Attach line-level authorship to each chunk
semantiscan ingest ./my-project -c my-project --enable-blame
```

### Full-featured example

```bash
semantiscan ingest ./my-project \
    --collection my-project \
    --mode historical_delta \
    --start-ref v2.0 \
    --end-ref HEAD \
    --enable-blame \
    --enable-llm-analysis \
    --llm-provider openai \
    --llm-model gpt-4o-mini \
    --repo-name my-project
```

### All CLI options for `ingest`

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `PATH` | argument | (required) | Path to the repository directory |
| `--collection`, `-c` | string | directory name | Target vector store collection |
| `--mode`, `-m` | choice | `snapshot` | Ingestion mode: `snapshot`, `incremental`, `historical`, `historical_delta` |
| `--force`, `-f` | flag | false | Force re-index even if unchanged |
| `--start-ref` | string | none | Start Git ref for historical modes |
| `--end-ref` | string | none | End Git ref for historical modes (default: HEAD) |
| `--enable-blame` | flag | false | Collect `git blame` information |
| `--repo-name` | string | auto-detect | Override repository name in metadata |
| `--languages` | string | all | Comma-separated language filter |
| `--exclude` | string | none | Additional exclude patterns |
| `--batch-size` | int | config default | Embedding batch size |
| `--dry-run` | flag | false | Show what would be indexed |
| `--enable-llm-analysis` | flag | false | Run LLM commit analysis (Phase 3) |
| `--llm-provider` | string | config default | LLM provider for analysis |
| `--llm-model` | string | config default | LLM model for analysis |

---

## 4. Library API Usage

### Basic snapshot

```python
import asyncio
from semantiscan import index_codebase
from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

store = InMemoryVectorStore()
embedder = SimpleEmbedder(dim=384)

stats = asyncio.run(index_codebase(
    path="./my-project",
    collection="my-project",
    storage=store,
    embedder=embedder,
    mode="snapshot",
))

print(f"Indexed {stats.chunks_stored} chunks from {stats.files_processed} files")
```

### Incremental update

```python
stats = await index_codebase(
    path="./my-project",
    collection="my-project",
    storage=store,
    embedder=embedder,
    mode="incremental",
)
```

### Historical delta with metadata store

```python
stats = await index_codebase(
    path="./my-project",
    collection="my-project",
    storage=store,
    embedder=embedder,
    mode="historical_delta",
    start_ref="v1.0",
    end_ref="HEAD",
    enable_blame=True,
    metadata_db_path="./metadata.db",  # SQLite metadata store
)
```

### With LLM commit analysis

```python
stats = await index_codebase(
    path="./my-project",
    collection="my-project",
    storage=store,
    embedder=embedder,
    mode="historical_delta",
    start_ref="v2.0",
    end_ref="HEAD",
    enable_commit_llm_analysis=True,
    commit_llm_provider="openai",
    commit_llm_model="gpt-4o-mini",
    metadata_db_path="./metadata.db",
)
```

### Function signature

```python
async def index_codebase(
    path: str,
    *,
    collection: str,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    mode: str = "snapshot",
    force: bool = False,
    config: dict[str, Any] | None = None,
    progress_callback: Any | None = None,
    llm: Any | None = None,
    embedding_cache: Any | None = None,
    start_ref: str | None = None,
    end_ref: str | None = None,
    enable_blame: bool = False,
    metadata_db_path: str | None = None,
    enable_commit_llm_analysis: bool = False,
    commit_llm_provider: str | None = None,
    commit_llm_model: str | None = None,
    prompt_manager: Any | None = None,
) -> IndexStats:
```

---

## 5. Git Metadata Fields

When Git-aware ingestion is active, each indexed chunk's `ChunkMetadata`
is enriched with the following fields:

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `commit_sha` | `str` | Short commit hash (8 chars) | `"a1b2c3d4"` |
| `commit_author` | `str` | Author name | `"Alice Smith"` |
| `commit_date` | `str` | Author date (ISO 8601) | `"2026-01-15T14:30:00+00:00"` |
| `commit_message` | `str` | Commit message (max 200 chars) | `"fix: resolve auth timeout"` |
| `file_status` | `str` | How the file changed in this commit | `"M"` (Modified) |
| `git_branch` | `str` | Branch name at time of ingestion | `"main"` |
| `git_repo_name` | `str` | Repository name | `"my-project"` |

### File status codes

These match the output of `git diff-tree`:

| Code | Meaning |
|------|---------|
| `A` | Added (new file) |
| `M` | Modified |
| `D` | Deleted |
| `R` | Renamed |

### Accessing metadata programmatically

```python
from semantiscan.models.chunks import ChunkMetadata

# After ingestion, metadata is stored in the vector store.
# During processing, access via:
metadata = ChunkMetadata(file_path="auth.py", language="python")
metadata.apply_git_context(git_context)  # Populates all 7 fields

print(metadata.commit_sha)       # "a1b2c3d4"
print(metadata.commit_author)    # "Alice Smith"
print(metadata.file_status)      # "M"
```

---

## 6. Blame Enrichment

When `--enable-blame` is passed, semantiscan runs `git blame` on each file
and attaches **line-level authorship** to chunks.  This enables queries like
*"Who wrote the authentication logic?"*.

### What is stored

For each file, the `BlameProvider` collects:

| Field | Description |
|-------|-------------|
| `line_number` | 1-indexed line number |
| `commit_sha` | Short hash of the commit that introduced this line |
| `author` | Author name |
| `author_email` | Author email |
| `author_date` | When the line was authored |

A summary is attached to each chunk's metadata:
- `git_blame_authors_count` — number of unique authors in the chunk

### Performance note

Blame enrichment runs `git blame` for each file, which can be slow on large
repositories.  It is most useful for:
- Small-to-medium repos where authorship matters for retrieval
- Targeted historical analysis of specific subsystems

---

## 7. Incremental State Tracking

In `incremental` mode, semantiscan tracks which commit was last indexed so
that subsequent runs only process changes.

### How it works

1. After a successful ingestion, an `IngestionState` object is saved as a
   JSON file (typically `.semantiscan_state.json` in the repo root).
2. The state records:
   - `last_commit_sha` — the most recently indexed commit
   - `ingested_at` — timestamp of the run
   - `files_processed` / `chunks_created` — summary stats
3. On the next `incremental` run, semantiscan computes
   `git diff --name-status <last_commit>..HEAD` and only processes the
   resulting files.

### First run requirement

If no state file exists, `incremental` mode will fail with an error message:

```
INCREMENTAL mode requires an existing state file.
Run SNAPSHOT mode first to establish baseline.
```

Run `--mode snapshot` first to create the initial state.

---

## 8. Configuration Reference

Git ingestion settings can be provided via the TOML configuration file
under the `[ingestion.git]` section, or passed directly as function
parameters.

### TOML configuration

```toml
[ingestion]
# Default ingestion mode
mode = "snapshot"

[ingestion.git]
# Enable blame enrichment by default
enable_blame = false

# LLM commit analysis
enable_commit_llm_analysis = false
commit_llm_provider = ""        # e.g. "openai"
commit_llm_model = ""           # e.g. "gpt-4o-mini"
commit_llm_prompt_template = "" # custom prompt template name

[metadata_store]
# Enable the SQLite metadata store for rich provenance
enable = false
db_path = ""  # e.g. "./metadata.db"
```

### CLI flags override config

CLI flags take precedence over TOML settings.  For example,
`--enable-blame` overrides `ingestion.git.enable_blame = false`.

---

## 9. Troubleshooting

### "Not a git repository"

The path passed to `ingest` must be inside a Git repository (contains a
`.git` directory).  For non-Git directories, use `--mode snapshot` which
falls back to a plain directory scan.

### "INCREMENTAL mode requires an existing state file"

Run `--mode snapshot` first to establish the baseline.

### Historical mode is very slow

Use `historical_delta` instead of `historical`.  The delta variant only
processes files that changed in each commit, which is dramatically faster
for repositories with many files.

### Blame data is missing

Ensure `--enable-blame` is passed and that the Git repository has history
(blame requires at least one commit).  Shallow clones (`git clone --depth 1`)
may produce incomplete blame data.

### Metadata not appearing in queries

Verify that:
1. The vector store backend supports metadata storage (ChromaDB and
   pgvector both do).
2. The metadata fields are not being stripped by a custom embedding
   pipeline.
3. If using `--metadata-db-path`, the SQLite file is accessible and
   writable.
