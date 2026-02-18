# Reranking Guide

> **Applies to:** semantiscan ≥ 0.23.8

Reranking is a post-retrieval refinement step that re-scores candidate chunks
using a more expensive but more accurate model.  Instead of relying solely on
embedding cosine similarity, a reranker reads the **(query, document)** pair
jointly and produces a fine-grained relevance score.

In practice, reranking consistently improves retrieval precision by 10–30 %
(measured by nDCG@10) for a negligible increase in latency.

---

## Table of Contents

1. [Quick Start](#1-quick-start)
2. [How Reranking Works](#2-how-reranking-works)
3. [Local Cross-Encoder Models](#3-local-cross-encoder-models)
   - 3.1 [Installing the dependency](#31-installing-the-dependency)
   - 3.2 [Available models](#32-available-models)
   - 3.3 [Automatic download (online)](#33-automatic-download-online)
   - 3.4 [Pre-downloading for offline use](#34-pre-downloading-for-offline-use)
   - 3.5 [Using models from a local directory](#35-using-models-from-a-local-directory)
4. [FlashRank (CPU-only, no PyTorch)](#4-flashrank-cpu-only-no-pytorch)
5. [Cloud / API Reranking Providers](#5-cloud--api-reranking-providers)
   - 5.1 [Cohere Rerank](#51-cohere-rerank)
   - 5.2 [Voyage AI](#52-voyage-ai)
   - 5.3 [Google Vertex AI Ranking API](#53-google-vertex-ai-ranking-api)
   - 5.4 [Jina Reranker](#54-jina-reranker)
   - 5.5 [OpenAI / Anthropic / Gemini (LLM-as-judge)](#55-openai--anthropic--gemini-llm-as-judge)
6. [Self-Hosted Reranking with vLLM or TEI](#6-self-hosted-reranking-with-vllm-or-tei)
7. [Configuration Reference](#7-configuration-reference)
8. [Choosing a Reranking Strategy](#8-choosing-a-reranking-strategy)
9. [Troubleshooting](#9-troubleshooting)
10. [References](#10-references)

---

## 1. Quick Start

The fastest path to reranking is a single flag:

```bash
# Install the local cross-encoder backend
pip install sentence-transformers

# Use it
semantiscan ask 'How does authentication work?' -c my_project --rerank
```

On first run the default model (`cross-encoder/ms-marco-MiniLM-L-12-v2`,
~33 MB) downloads automatically to `~/.cache/huggingface/hub/`.  Subsequent
runs load from cache.

To use a specific model:

```bash
semantiscan ask 'Explain the database schema' -c my_project \
  --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2
```

`--rerank-model` implies `--rerank`, so the flag is optional when a model is
specified.

The same options work with the `query` command:

```bash
semantiscan query 'rate limiting' -c my_project --rerank -k 20
```

---

## 2. How Reranking Works

Semantiscan's retrieval pipeline has two stages:

```
┌──────────┐     ┌────────────┐     ┌──────────┐     ┌───────────┐
│  Query   │────►│  Retrieve  │────►│ Rerank   │────►│  LLM      │
│          │     │  (top_k=N) │     │ (top_k=K)│     │ Synthesis │
└──────────┘     └────────────┘     └──────────┘     └───────────┘
                   fast, broad        slow, precise
```

**Stage 1 — Retrieval** (vector, hybrid, HyDE, multi-query) casts a wide
net, returning many candidates cheaply via embedding similarity and/or BM25
keyword scoring.

**Stage 2 — Reranking** takes the candidate set and re-scores each (query,
chunk) pair using a cross-encoder or LLM judge.  Cross-encoders process both
inputs jointly through all transformer layers, producing much more accurate
relevance judgments than independent embedding comparison.  The reranked
top-K results are passed to the LLM for synthesis.

Semantiscan currently supports three reranking strategies, selected
automatically based on available dependencies:

| Priority | Strategy                | Requires                                | Speed   | Quality |
|----------|-------------------------|-----------------------------------------|---------|---------|
| 1        | Cross-encoder           | `sentence-transformers`                 | Fast    | High    |
| 2        | LLM-as-judge            | Any configured LLM provider             | Slow    | Highest |
| 3        | Score normalization     | Nothing (always available)              | Instant | Low     |

When `--rerank` is passed, the system tries strategy 1, falls back to 2 if
`sentence-transformers` is unavailable but an LLM is configured, and finally
falls back to 3.

---

## 3. Local Cross-Encoder Models

Local cross-encoder models are the recommended default.  They run inference
on-device (CPU or GPU), require no API keys, have no per-query cost, and
add only 50–200 ms of latency.

### 3.1 Installing the dependency

```bash
# Full install (includes PyTorch with CUDA support if available)
pip install sentence-transformers

# CPU-only install (smaller, ~500 MB instead of ~2 GB)
pip install sentence-transformers \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

Verify:

```bash
python -c "from sentence_transformers import CrossEncoder; print('OK')"
```

### 3.2 Available models

All models below are from HuggingFace Hub and work with `--rerank-model`:

#### Recommended for code retrieval

| Model ID | Size | Load Time | Latency (20 docs) | Notes |
|---|---|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 22 MB | ~1 s | ~50 ms | **Best default** — fast, small, good quality |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | 33 MB | ~1.5 s | ~80 ms | Slightly better nDCG, 50% slower |
| `mixedbread-ai/mxbai-rerank-xsmall-v1` | 4 MB | <1 s | ~30 ms | Ultra-light, good for CI/testing |
| `mixedbread-ai/mxbai-rerank-base-v1` | 110 MB | ~2 s | ~120 ms | Strong all-around performer |

#### Higher quality (larger models)

| Model ID | Size | Load Time | Latency (20 docs) | Notes |
|---|---|---|---|---|
| `BAAI/bge-reranker-base` | 110 MB | ~2 s | ~120 ms | Good balance, English-focused |
| `BAAI/bge-reranker-large` | 335 MB | ~4 s | ~250 ms | Higher quality than base |
| `BAAI/bge-reranker-v2-m3` | 568 MB | ~6 s | ~350 ms | Best quality, multilingual (100+ languages) |
| `jinaai/jina-reranker-v2-base-multilingual` | 278 MB | ~3 s | ~200 ms | 8K context, multilingual |

#### Ultra-light (minimal resource environments)

| Model ID | Size | Latency (20 docs) | Notes |
|---|---|---|---|
| `cross-encoder/ms-marco-TinyBERT-L-2-v2` | 4 MB | ~20 ms | Fastest possible, lower quality |
| `mixedbread-ai/mxbai-rerank-xsmall-v1` | 4 MB | ~30 ms | Slightly better than TinyBERT |

> **Note on code retrieval:** There is no widely-adopted code-specific
> cross-encoder model as of early 2026.  The MS-MARCO–trained models
> generalize well to code because they learn query-document relevance
> patterns (not domain-specific semantics).  In benchmarks on code Q&A,
> `ms-marco-MiniLM-L-6-v2` performs within 5% of models 10× its size.

### 3.3 Automatic download (online)

By default, when you pass a HuggingFace model ID to `--rerank-model`,
`sentence-transformers` handles downloading and caching transparently:

```bash
# First run: downloads ~22 MB to ~/.cache/huggingface/hub/
semantiscan ask 'query' -c coll --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2

# Subsequent runs: loads from cache, no network needed
semantiscan ask 'query' -c coll --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2
```

The cache location is `~/.cache/huggingface/hub/` by default.  Override it
with:

```bash
export HF_HOME=/path/to/custom/cache
```

### 3.4 Pre-downloading for offline use

For air-gapped servers, Docker images, or CI environments, download the model
ahead of time:

**Option A — Using `huggingface-cli`:**

```bash
pip install huggingface-hub

# Download to HF cache (default location)
huggingface-cli download cross-encoder/ms-marco-MiniLM-L-6-v2

# Download to a specific directory
huggingface-cli download cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --local-dir /opt/models/reranker-minilm-l6
```

**Option B — Using Python directly:**

```python
from sentence_transformers import CrossEncoder

# Downloads and caches to ~/.cache/huggingface/hub/
model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Model ready")
```

**Option C — Using `git clone` (full repo with git-lfs):**

```bash
sudo apt install git-lfs   # or: brew install git-lfs
git lfs install
git clone https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2 \
  /opt/models/reranker-minilm-l6
```

### 3.5 Using models from a local directory

If you already have model files in a directory (from any of the methods
above, or from a colleague, a shared drive, etc.), pass the **absolute path**
as the model name:

```bash
# CLI — point to the local directory
semantiscan ask 'query' -c my_coll \
  --rerank-model /opt/models/reranker-minilm-l6
```

Or in the TOML configuration:

```toml
[retrieval]
rerank = true
rerank_model = "/opt/models/reranker-minilm-l6"
```

The directory must contain the standard HuggingFace model files.  At minimum,
a cross-encoder model directory looks like:

```
/opt/models/reranker-minilm-l6/
├── config.json              # Model architecture config
├── tokenizer.json           # Tokenizer definition
├── tokenizer_config.json    # Tokenizer settings
├── special_tokens_map.json  # Special token mappings
├── vocab.txt                # Vocabulary (for BERT-based models)
└── model.safetensors        # Model weights (or pytorch_model.bin)
```

> **Tip:** If you downloaded using `huggingface-cli download` without
> `--local-dir`, the files are in the HF cache as symlinked snapshots.
> Find the path with:
> ```bash
> python -c "from huggingface_hub import snapshot_download; \
>   print(snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2'))"
> ```

---

## 4. FlashRank (CPU-only, no PyTorch)

If you cannot or do not want to install PyTorch, **FlashRank** provides
ONNX-based cross-encoder reranking with zero heavy dependencies:

```bash
pip install flashrank
```

FlashRank is not directly integrated into semantiscan's `--rerank` pipeline
yet, but can be used programmatically:

```python
from flashrank import Ranker, RerankRequest

ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

request = RerankRequest(
    query="How does authentication work?",
    passages=[
        {"text": chunk.content, "meta": {"id": chunk.chunk_id}}
        for chunk in retrieval_results
    ],
)
results = ranker.rerank(request)
```

FlashRank models (~4–22 MB) download automatically on first use.  Supported
models include:

| FlashRank Model Name | Size | Notes |
|---|---|---|
| `ms-marco-TinyBERT-L-2-v2` | ~4 MB | Nano — fastest |
| `ms-marco-MiniLM-L-12-v2` | ~22 MB | Default — balanced |
| `ms-marco-MultiBERT-L-12` | ~34 MB | Multilingual |
| `rank-T5-flan` | ~110 MB | Listwise T5-based |

> **Future:** FlashRank integration into the `--rerank` flag is planned.
> Track progress in the issue tracker.

---

## 5. Cloud / API Reranking Providers

Cloud reranking APIs offload inference entirely.  They are the right choice
when you want zero local dependencies, need multilingual or specialized
models, or operate at scale where managed infrastructure matters.

> **Important:** Cloud reranking providers are **not** directly integrated
> into semantiscan's `--rerank` flag today.  The current built-in path uses
> local cross-encoders or the LLM-as-judge fallback.  The information below
> is for reference and future integration planning.  You can use these APIs
> in custom pipelines via the semantiscan Python API.

### 5.1 Cohere Rerank

Cohere offers a dedicated reranking API — the most mature cloud reranking
service available.

| Model | Context | Languages | Pricing |
|---|---|---|---|
| `rerank-v3.5` | 4096 tokens/doc | 100+ | $2.00 / 1K searches |

A "search" is one query with up to 100 documents.  Documents exceeding 500
tokens are auto-chunked (each chunk counts as a separate document).

```bash
pip install cohere
export CO_API_KEY="your-key"
```

```python
import cohere

co = cohere.ClientV2(api_key="your-key")

response = co.rerank(
    model="rerank-v3.5",
    query="How does authentication work?",
    documents=[chunk.content for chunk in results],
    top_n=5,
)

for result in response.results:
    print(f"Index: {result.index}, Score: {result.relevance_score:.4f}")
```

**Strengths:** Highest quality cloud reranker, handles complex/reasoning
queries, multilingual, supports semi-structured data (tables, JSON, code).
Free trial API key available (rate-limited).

**Reference:** https://docs.cohere.com/docs/rerank

### 5.2 Voyage AI

Voyage AI (now part of MongoDB) provides dedicated reranking models with
instruction-following capabilities.

| Model | Context | Languages | Pricing |
|---|---|---|---|
| `rerank-2.5` | 32K tokens | 100+ | $0.05 / 1M tokens |
| `rerank-2.5-lite` | 32K tokens | 100+ | $0.02 / 1M tokens |

First 200M tokens free per account.

```bash
pip install voyageai
export VOYAGE_API_KEY="your-key"
```

```python
import voyageai

vo = voyageai.Client()

reranking = vo.rerank(
    query="How does authentication work?",
    documents=[chunk.content for chunk in results],
    model="rerank-2.5",
    top_k=5,
)

for r in reranking.results:
    print(f"Index: {r.index}, Score: {r.relevance_score:.4f}")
```

**Strengths:** Instruction-following (you can steer relevance criteria with
natural language), excellent benchmark scores, generous free tier, code
search capabilities.  Rerank-2.5 outperforms Cohere Rerank v3.5 by ~8% on
standard benchmarks.

**Reference:** https://docs.voyageai.com/docs/reranker

### 5.3 Google Vertex AI Ranking API

Google offers a dedicated semantic ranking API within Vertex AI / Discovery
Engine.

| Model | Context | Pricing |
|---|---|---|
| `semantic-ranker-default-004` | 1024 tokens/record | Pay-per-use (GCP billing) |
| `semantic-ranker-fast-004` | 1024 tokens/record | Pay-per-use (GCP billing) |

```bash
pip install google-cloud-discoveryengine
```

```python
from google.cloud import discoveryengine_v1 as discoveryengine

client = discoveryengine.RankServiceClient()

request = discoveryengine.RankRequest(
    ranking_config=f"projects/{project}/locations/global/rankingConfigs/default_ranking_config",
    model="semantic-ranker-default@latest",
    query="How does authentication work?",
    records=[
        discoveryengine.RankingRecord(
            id=str(i),
            content=chunk.content,
        )
        for i, chunk in enumerate(results)
    ],
)

response = client.rank(request=request)
for record in response.records:
    print(f"ID: {record.id}, Score: {record.score:.4f}")
```

**Strengths:** State-of-the-art nDCG@5 on BEIR benchmarks, lowest latency
among cloud APIs (2× faster than competitors), supports up to 200K tokens
per request for long-context reranking.  Integrates natively with Vertex AI
RAG Engine.

**Reference:** https://cloud.google.com/generative-ai-app-builder/docs/ranking

### 5.4 Jina Reranker

Jina AI provides a reranking API with code search and function-calling
support, making it well-suited for code retrieval use cases.

| Model | Context | Pricing |
|---|---|---|
| `jina-reranker-v2-base-multilingual` | 8K tokens | Pay-per-use |

```bash
pip install requests
export JINA_API_KEY="your-key"
```

```python
import requests

response = requests.post(
    "https://api.jina.ai/v1/rerank",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    },
    json={
        "model": "jina-reranker-v2-base-multilingual",
        "query": "How does authentication work?",
        "documents": [chunk.content for chunk in results],
        "top_n": 5,
    },
)
```

**Strengths:** Explicitly trained for code search and agentic RAG, 100+
language support, function-calling awareness.  The local HuggingFace model
(`jinaai/jina-reranker-v2-base-multilingual`) can also be used with
`--rerank-model` via `sentence-transformers`.

**Reference:** https://jina.ai/reranker/

### 5.5 OpenAI / Anthropic / Gemini (LLM-as-judge)

None of these providers offer a **dedicated** reranking API endpoint.
However, semantiscan's built-in **LLM-as-judge** reranker uses your
configured LLM provider to score relevance.  This is the automatic fallback
when `sentence-transformers` is not installed but an LLM is available.

The LLM-as-judge approach prompts the model to rate each (query, chunk) pair
on a 0–10 relevance scale.  It is the most expensive and slowest option, but
produces the highest-quality relevance judgments.

```bash
# No extra dependencies — uses your configured LLM provider
semantiscan ask 'query' -c my_coll --rerank
# If sentence-transformers is NOT installed, falls back to LLM-as-judge
# using your default provider (e.g., DeepSeek, OpenAI, etc.)
```

| Provider | Typical Model | Cost per 20-doc rerank | Latency |
|---|---|---|---|
| DeepSeek | deepseek-chat | ~$0.001 | ~2–5 s |
| OpenAI | gpt-4o-mini | ~$0.005 | ~3–8 s |
| Anthropic | claude-sonnet-4-5 | ~$0.01 | ~3–8 s |
| Google | gemini-2.0-flash | ~$0.002 | ~2–5 s |

> **When to use LLM-as-judge:** When you need the absolute best relevance
> judgments for high-stakes queries, or when you cannot install
> `sentence-transformers` in your environment.  For routine use, local
> cross-encoders are faster and cheaper.

---

## 6. Self-Hosted Reranking with vLLM or TEI

For teams that want API-style reranking without sending data to external
providers, you can self-host reranking models using:

### vLLM (Cohere-compatible API)

vLLM can serve cross-encoder models with a Cohere-compatible `/rerank`
endpoint:

```bash
pip install vllm

# Serve a reranker
vllm serve BAAI/bge-reranker-base --task score

# Test it
curl http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-reranker-base",
    "query": "How does auth work?",
    "documents": ["Auth uses JWT tokens...", "The database schema..."]
  }'
```

### HuggingFace Text Embeddings Inference (TEI)

```bash
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-embeddings-inference:latest \
  --model-id BAAI/bge-reranker-base

curl http://localhost:8080/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does auth work?",
    "texts": ["Auth uses JWT tokens...", "The database schema..."]
  }'
```

Both options let you keep data on-premises while using a simple HTTP API.

---

## 7. Configuration Reference

### CLI flags

| Flag | Description |
|---|---|
| `--rerank` | Enable reranking (uses best available strategy) |
| `--rerank-model MODEL` | Specify model (HuggingFace ID or local path); implies `--rerank` |

### TOML configuration (`semantiscan.toml` or `--config` path)

```toml
[retrieval]
# Enable reranking by default for all queries
rerank = true

# Cross-encoder model — HuggingFace ID or absolute local path
# When omitted, defaults to "cross-encoder/ms-marco-MiniLM-L-12-v2"
rerank_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

### Precedence

Settings are resolved in order (highest priority first):

1. CLI flags (`--rerank`, `--rerank-model`)
2. TOML configuration file (`[retrieval]` section)
3. Built-in defaults (`rerank = false`, model = `cross-encoder/ms-marco-MiniLM-L-12-v2`)

### Environment variable for HuggingFace cache

```bash
# Override where models are cached
export HF_HOME=/opt/hf-cache

# Use a specific HuggingFace token for private models
export HF_TOKEN=hf_xxxxxxx
```

---

## 8. Choosing a Reranking Strategy

### Decision tree

```
Need reranking?
│
├─ Low latency, no API cost, offline?
│  └─ Install sentence-transformers
│     ├─ Minimal resources? → mxbai-rerank-xsmall-v1 (4 MB)
│     ├─ Balanced?          → ms-marco-MiniLM-L-6-v2 (22 MB)  ← START HERE
│     └─ Best local quality?→ bge-reranker-v2-m3 (568 MB)
│
├─ Cannot install PyTorch?
│  └─ Use FlashRank (ONNX, CPU, no Torch)
│
├─ Want managed API, best quality?
│  ├─ Voyage AI rerank-2.5 (best benchmarks, generous free tier)
│  ├─ Cohere rerank-v3.5 (most mature, handles complex docs)
│  └─ Google Vertex AI semantic-ranker-default-004 (lowest latency)
│
└─ No extra deps at all?
   └─ LLM-as-judge (automatic fallback, uses your configured LLM)
```

### Comparison matrix

| Criterion | Local Cross-Encoder | FlashRank | Cloud API (Cohere/Voyage) | LLM-as-Judge |
|---|---|---|---|---|
| **Quality** | High | Good | Highest | Highest |
| **Latency** | 50–350 ms | 20–80 ms | 100–500 ms (network) | 2–8 s |
| **Cost** | $0 (compute only) | $0 (compute only) | $0.02–2.00/1K queries | LLM token cost |
| **Privacy** | Full (on-device) | Full (on-device) | Data sent to provider | Data sent to provider |
| **Dependencies** | PyTorch + sentence-transformers | flashrank (light) | HTTP client only | None (uses configured LLM) |
| **GPU needed?** | No (CPU works) | No | No | No |
| **Offline?** | Yes (after download) | Yes (after download) | No | No |

---

## 9. Troubleshooting

### `None is not a local folder and is not a valid model identifier`

**Cause:** `--rerank` was used without `--rerank-model` and the config file
has `rerank_model = None` (or doesn't set it).  Fixed in semantiscan ≥ 0.23.8
— the default model is now applied correctly when `None` is passed.

**Fix:** Update semantiscan, or explicitly set the model:
```bash
semantiscan ask 'query' -c coll --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2
```

### `sentence-transformers not installed; cross-encoder reranking unavailable`

**Cause:** `sentence-transformers` is not in the Python environment.

**Fix:**
```bash
pip install sentence-transformers
```

If you cannot install it, the system falls back to LLM-as-judge (if an LLM
is configured) or score normalization.

### Model download fails / timeout

**Cause:** Network restrictions, proxy, or HuggingFace Hub unreachable.

**Fix:** Pre-download the model on a machine with internet access and copy
it to the target machine:
```bash
# On a machine with internet
huggingface-cli download cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --local-dir ./reranker-model

# Copy to target
scp -r ./reranker-model target:/opt/models/reranker

# On target, use local path
semantiscan ask 'query' -c coll --rerank-model /opt/models/reranker
```

### Slow reranking

Cross-encoder reranking on CPU typically takes 50–350 ms for 20 documents,
depending on model size.  If reranking adds noticeable latency:

- Switch to a smaller model (`mxbai-rerank-xsmall-v1`, `TinyBERT-L-2`)
- Reduce the number of candidates being reranked by lowering `--top-k`
- If you have a GPU, `sentence-transformers` uses it automatically when
  CUDA is available

### `CUDA out of memory`

The reranker model loads onto GPU by default if CUDA is available.  If your
GPU is already occupied by other models:

```bash
# Force CPU for the reranker
export CUDA_VISIBLE_DEVICES=""
semantiscan ask 'query' -c coll --rerank
```

---

## 10. References

1. HuggingFace `sentence-transformers` documentation:
   https://www.sbert.net/docs/cross_encoder/usage/usage.html

2. MS-MARCO Cross-Encoder models:
   https://huggingface.co/cross-encoder

3. BAAI BGE Reranker models:
   https://huggingface.co/BAAI/bge-reranker-v2-m3

4. MixedBread MXBai Reranker:
   https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v1

5. Jina Reranker v2:
   https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual

6. FlashRank:
   https://github.com/PrithivirajDamodaran/FlashRank

7. `rerankers` unified library (Answer.AI):
   https://github.com/AnswerDotAI/rerankers

8. Cohere Rerank API:
   https://docs.cohere.com/docs/rerank

9. Voyage AI Reranker:
   https://docs.voyageai.com/docs/reranker

10. Google Vertex AI Ranking API:
    https://cloud.google.com/generative-ai-app-builder/docs/ranking

11. Jina Reranker API:
    https://jina.ai/reranker/

12. vLLM reranker serving:
    https://docs.vllm.ai/en/stable/serving/openai_compatible_server/

13. HuggingFace Text Embeddings Inference (TEI):
    https://github.com/huggingface/text-embeddings-inference

14. SEMANTISCAN_SPECIFICATION.md §23 — Reranking Pipeline

15. Clavié, B. (2024). "rerankers: A Lightweight Python Library to Unify
    Ranking Methods." arXiv:2408.17344.
