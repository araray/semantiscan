# LLM Enrichment Guide

**Version**: 0.34.0
**Last updated**: February 2026

Semantiscan can use LLM-powered analysis to enrich indexed content with
structured summaries, commit categorisation, and chunk annotations.  This
guide covers the two enrichment subsystems: **CommitAnalyzer** for
git-commit-level analysis and **ChunkAnnotator** for per-chunk summaries.

---

## Table of Contents

1. [Overview](#1-overview)
2. [CommitAnalyzer](#2-commitanalyzer)
3. [ChunkAnnotator](#3-chunkannotator)
4. [Enabling LLM Analysis](#4-enabling-llm-analysis)
5. [Provider Configuration](#5-provider-configuration)
6. [Custom Prompt Templates](#6-custom-prompt-templates)
7. [Caching Behaviour](#7-caching-behaviour)
8. [Rate Limiting and Retry](#8-rate-limiting-and-retry)
9. [Cost Estimation](#9-cost-estimation)
10. [Configuration Reference](#10-configuration-reference)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Overview

LLM enrichment is **always opt-in** — it never runs unless explicitly
enabled via CLI flags or configuration.  This is by design: LLM calls
add latency, cost, and external API dependencies that not every workflow
requires.

### Architecture

```
Ingestion pipeline
  → IndexManager processes files and commits
    → CommitAnalyzer (if enable_commit_llm_analysis=True)
       → Analyses each unique commit via LLM
       → Stores analysis in metadata store
    → ChunkAnnotator (if contextual=True)
       → Annotates chunks via LLM
       → Stores annotations alongside chunk content
```

Both analysers:
- Accept any `LLMProtocol`-compliant backend (llmcore adapters, standalone)
- Use `PromptManager` templates for prompt rendering
- Cache results in memory and optionally in the metadata store
- Follow the **external RAG pattern** — all LLM calls use `enable_rag=False`

### Module location

The enrichment system lives in `semantiscan/core/llm/commentator.py` and
is integrated into `IndexManager` at `semantiscan/indexing/manager.py`.

---

## 2. CommitAnalyzer

Analyses git commit messages and diffs to produce structured summaries.

### What it produces

Each `CommitAnalysisResult` contains:

| Field | Type | Description |
|-------|------|-------------|
| `commit_sha` | `str` | Short commit hash (8 chars) |
| `analysis` | `str` | LLM-generated summary of the commit |
| `category` | `str` | Classification: `bugfix`, `feature`, `refactor`, `docs`, `chore`, `test`, `config` |
| `duration_ms` | `float` | LLM call duration |
| `from_cache` | `bool` | Whether served from cache |
| `error` | `str` | Error message if analysis failed |

### How it works

1. For each unique commit in the ingestion batch, `CommitAnalyzer` builds a
   prompt containing the commit message, author, date, and list of changed
   files.
2. The prompt is rendered via `PromptManager` using the `commit_enrichment`
   template.
3. The LLM response is parsed for structured output (analysis text +
   category).
4. Successful results are cached in memory and optionally persisted to the
   metadata store.

### Standalone usage

```python
from semantiscan.core.llm.commentator import CommitAnalyzer
from semantiscan.core.git.context import GitCommit

analyzer = CommitAnalyzer(
    llm=llm_instance,
    provider="openai",
    model="gpt-4o-mini",
)

commit = GitCommit(
    sha="a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0",
    author="Alice",
    author_email="alice@example.com",
    author_date=datetime.now(),
    committer="Alice",
    committer_email="alice@example.com",
    committer_date=datetime.now(),
    message="fix: resolve race condition in auth token refresh",
)

result = await analyzer.analyze(
    commit,
    changed_files=["src/auth/token.py", "src/auth/session.py"],
)

if result.ok:
    print(result.analysis)   # "This commit fixes a race condition..."
    print(result.category)   # "bugfix"
```

---

## 3. ChunkAnnotator

Generates per-chunk LLM summaries (1–2 sentences) designed to improve
semantic search recall.  These annotations can be stored alongside chunk
content.

### What it produces

Each `ChunkAnnotationResult` contains:

| Field | Type | Description |
|-------|------|-------------|
| `chunk_id` | `str` | The chunk's unique identifier |
| `annotation` | `str` | LLM-generated summary (1–2 sentences) |
| `duration_ms` | `float` | LLM call duration |
| `from_cache` | `bool` | Whether served from cache |
| `error` | `str` | Error message if annotation failed |

### How it works

1. For each chunk, `ChunkAnnotator` builds a prompt containing the chunk
   content, file path, language, and chunk type.
2. The prompt is rendered via `PromptManager` using the `chunk_annotation`
   template.
3. The LLM generates a concise summary of the chunk's purpose.
4. Results are cached by chunk ID.

### Standalone usage

```python
from semantiscan.core.llm.commentator import ChunkAnnotator

annotator = ChunkAnnotator(
    llm=llm_instance,
    provider="openai",
    model="gpt-4o-mini",
)

result = await annotator.annotate(chunk)
if result.ok:
    print(result.annotation)  # "Handles OAuth token refresh with mutex"
```

---

## 4. Enabling LLM Analysis

### Via CLI

```bash
# Commit analysis during ingestion
semantiscan ingest ./my-project -c my-project \
    --mode historical_delta \
    --start-ref v1.0 --end-ref HEAD \
    --enable-llm-analysis \
    --llm-provider openai \
    --llm-model gpt-4o-mini

# Contextual chunk enrichment
semantiscan ingest ./my-project -c my-project --contextual
```

### Via library API

```python
stats = await index_codebase(
    path="./my-project",
    collection="my-project",
    storage=store,
    embedder=embedder,
    mode="historical_delta",
    start_ref="v1.0",
    end_ref="HEAD",
    enable_commit_llm_analysis=True,
    commit_llm_provider="openai",
    commit_llm_model="gpt-4o-mini",
    metadata_db_path="./metadata.db",
)
```

### Via configuration

```toml
[ingestion.git]
enable_commit_llm_analysis = true
commit_llm_provider = "openai"
commit_llm_model = "gpt-4o-mini"
```

---

## 5. Provider Configuration

LLM enrichment uses the same `LLMProtocol` interface as the rest of
semantiscan.  The provider can be:

- **llmcore adapters** (recommended): Any provider supported by llmcore
  (OpenAI, Anthropic, Google, DeepSeek, Ollama, etc.)
- **Standalone adapter**: The built-in `StandaloneLLMAdapter` (limited)

### Overriding the provider

You can override the LLM provider and model specifically for enrichment
without changing the main query-answering provider:

```bash
# Main queries use Anthropic; commit analysis uses cheaper OpenAI model
semantiscan ingest ./my-project -c my-project \
    --enable-llm-analysis \
    --llm-provider openai \
    --llm-model gpt-4o-mini
```

This is useful for cost optimization — commit analysis typically works well
with smaller, cheaper models.

---

## 6. Custom Prompt Templates

Both analysers use `PromptManager` for template rendering.  You can
override the default prompts by creating custom templates.

### Default template names

| Analyser | Template name | Purpose |
|----------|---------------|---------|
| CommitAnalyzer | `commit_enrichment` | Commit analysis prompt |
| ChunkAnnotator | `chunk_annotation` | Chunk summary prompt |

### Creating a custom template

Create a TOML file in your prompt template directory:

```toml
# prompts/commit_enrichment.toml
[template]
name = "commit_enrichment"
version = "1.0"

system_prompt = """You are a code reviewer analysing git commits.
Classify each commit and provide a brief structured summary."""

user_prompt = """Commit: {commit_sha}
Author: {commit_author}
Date: {commit_date}
Message: {commit_message}
Changed files: {changed_files}

Provide:
1. A 2-3 sentence summary of the changes
2. Category: bugfix|feature|refactor|docs|chore|test|config"""
```

### Built-in template variables

The following variables are automatically available in enrichment templates:

| Variable | Source | Description |
|----------|--------|-------------|
| `{commit_sha}` | GitCommit | Short commit hash |
| `{commit_author}` | GitCommit | Author name |
| `{commit_date}` | GitCommit | Author date (ISO) |
| `{commit_message}` | GitCommit | Full commit message |
| `{changed_files}` | IndexManager | Comma-separated file paths |
| `{current_date}` | Built-in | Today's date |
| `{repo_name}` | Config / auto | Repository name |

---

## 7. Caching Behaviour

### In-memory cache

Both analysers maintain an in-memory dictionary cache keyed by commit SHA
or chunk ID.  This prevents redundant LLM calls within a single ingestion
run.

### Metadata store persistence

When a metadata store is configured (`metadata_db_path`), commit analysis
results are persisted to the `chunk_metadata` SQLite table.  On subsequent
runs, the `IndexManager` can check the metadata store before invoking the
LLM.

```
1st run: commit abc123 → LLM call → cache + persist
2nd run: commit abc123 → metadata store hit → skip LLM call
```

This makes incremental re-analysis efficient — only new commits trigger
LLM calls.

---

## 8. Rate Limiting and Retry

Both analysers include built-in rate limiting and retry logic.

### Parameters

| Parameter | CommitAnalyzer default | ChunkAnnotator default |
|-----------|----------------------|----------------------|
| `max_retries` | 2 | 1 |
| `retry_delay` | 1.0s | 0.5s |
| `rate_limit_delay` | 0.1s | 0.05s |

### Retry strategy

- Retries use exponential backoff: `delay * 2^attempt`
- Only transient errors trigger retries (network timeouts, rate limits)
- Permanent errors (invalid prompt, auth failure) are not retried
- Failed analyses are logged but never crash the pipeline

### Rate limiting

A minimum delay (`rate_limit_delay`) is enforced between consecutive LLM
calls to avoid hitting provider rate limits.  This is particularly important
when processing many commits in historical modes.

---

## 9. Cost Estimation

LLM enrichment has direct cost implications.  Here are rough guidelines:

### Per-commit analysis

Using GPT-4o-mini (~$0.15/1M input tokens):

| Repo size | Commits | Estimated cost |
|-----------|---------|---------------|
| Small (< 100 commits) | 100 | ~$0.01–0.03 |
| Medium (< 1000 commits) | 1000 | ~$0.10–0.30 |
| Large (< 10K commits) | 10000 | ~$1.00–3.00 |

### Per-chunk annotation

Chunk annotation is more expensive because there are typically many more
chunks than commits:

| Chunk count | Estimated cost (GPT-4o-mini) |
|-------------|------------------------------|
| 1,000 | ~$0.05–0.15 |
| 10,000 | ~$0.50–1.50 |
| 100,000 | ~$5.00–15.00 |

### Cost mitigation strategies

1. **Use cheaper models**: `gpt-4o-mini` or `claude-haiku` for enrichment
2. **Historical delta mode**: Analyse only changed files, not full snapshots
3. **Caching**: Enable metadata store to persist results across runs
4. **Selective analysis**: Only enable for specific commit ranges (`--start-ref`)

---

## 10. Configuration Reference

### TOML configuration

```toml
[ingestion.git]
# Enable LLM-powered commit analysis during ingestion
enable_commit_llm_analysis = false

# LLM provider for commit analysis (overrides default)
commit_llm_provider = ""

# LLM model for commit analysis (overrides default)
commit_llm_model = ""

# Custom prompt template name for commit analysis
commit_llm_prompt_template = ""

[metadata_store]
# Required for persistent caching of LLM analysis results
enable = false
db_path = ""
```

### CLI flags

| Flag | Description |
|------|-------------|
| `--enable-llm-analysis` | Enable commit analysis during ingestion |
| `--llm-provider <name>` | Override LLM provider |
| `--llm-model <name>` | Override LLM model |
| `--contextual` | Enable chunk annotation during ingestion |

### Environment variables

LLM provider API keys should be set via environment variables as configured
in your llmcore setup (e.g., `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).

---

## 11. Troubleshooting

### "LLM not available" errors

Ensure that either llmcore is installed with a configured provider, or
provide explicit `--llm-provider` and `--llm-model` flags.

### Analysis results are empty

Check the LLM provider logs for errors.  Common causes:
- Invalid API key
- Rate limit exceeded (reduce batch size or increase `rate_limit_delay`)
- Model not available for the specified provider

### Analyses not persisting across runs

Verify that `metadata_db_path` is set and the SQLite file is writable.
Without the metadata store, analyses only exist in memory during the
current run.

### High costs

Use the cost estimation guidelines in §9 to plan your budget.  Key
mitigations: use `historical_delta` mode, enable caching, choose
cheaper models.

### Graceful degradation

LLM enrichment is designed to never crash the ingestion pipeline.  If an
LLM call fails, the error is logged and that commit/chunk is skipped.
The rest of the ingestion proceeds normally.
