# SemantiscanAPI Reference

> **Version:** 0.39.34 | **Spec:** §152–167

The `SemantiscanAPI` class is the primary programmatic entry point to Semantiscan. It wraps all retrieval, indexing, memory, metadata, and graph operations behind a unified async interface.

## Quick Start

```python
from semantiscan.api import SemantiscanAPI

async with SemantiscanAPI.from_config("config.toml") as api:
    # Index a codebase
    await api.index_codebase("/path/to/project")

    # Retrieve relevant chunks
    batch = await api.retrieve("authentication flow", top_k=5)
    for r in batch.results:
        print(f"{r.source_file}:{r.start_line} — {r.score:.3f}")

    # Ask a question with LLM synthesis
    answer = await api.ask("How does user login work?")
    print(answer.answer)
```

## Construction

| Factory | Description |
|---------|-------------|
| `SemantiscanAPI(storage, embedder, llm, meta_store, memory_service, graph_store, config)` | Direct construction with injected dependencies. |
| `SemantiscanAPI.from_config(path_or_dict)` | Build from a TOML config file or dict. |

All dependencies are optional; unavailable subsystems raise descriptive errors when their methods are called.

## Collection Management

| Method | Signature | Returns |
|--------|-----------|---------|
| `list_collections()` | `async def list_collections() → list[str]` | Collection names. |
| `collection_info(name)` | `async def collection_info(name: str) → CollectionInfo` | Count, metadata, status. |
| `create_collection(name, metadata)` | `async def create_collection(name: str, metadata: dict | None) → None` | — |
| `delete_collection(name)` | `async def delete_collection(name: str) → None` | — |

## Retrieval

| Method | Description |
|--------|-------------|
| `retrieve(query, collection, top_k, strategy, filters)` | Hybrid/vector/keyword retrieval. Returns `RetrievalBatch`. |
| `ask(question, collection, top_k, strategy, system_prompt)` | Retrieval + LLM synthesis. Returns `AskResult`. |
| `get_context_for_query(query, collection, top_k, strategy, max_tokens)` | Returns formatted context string for prompt injection. |

**Strategies:** `"vector"`, `"hybrid"`, `"hyde"`, `"multi_query"`, `"bm25"`.

## Indexing

| Method | Description |
|--------|-------------|
| `index_codebase(path, collection, git_mode, branch, incremental)` | Index files from a directory or git repository. |
| `index_exact_generation(collection, generation, batch_size=100)` | Create or idempotently verify caller-owned exact chunks and return an `ExactIndexReceipt`. |

**Git modes:** `"snapshot"`, `"changed"`, `"staged"`, `"historical"`, `"branch_diff"`.

Exact-generation indexing is for provenance-sensitive derived indexes. It
preserves stable IDs, exact documents, and caller metadata, but its receipt is
an API-custody seal rather than a claim that the vector backend is immutable.
See [Exact-generation indexing](exact_generation_indexing_guide.md).

## Cognitive Memory (§86–105)

| Method | Description |
|--------|-------------|
| `memory_add(text, tier, kind, importance, tags, links)` | Store a memory item. |
| `memory_search(query, tier, kind, top_k)` | Search memories by semantic similarity. |
| `memory_get(entity_id)` | Retrieve a memory item by ID. |
| `memory_link(source_id, target_id, relation)` | Create a link between memory items. |
| `memory_forget(entity_id)` | Mark a memory item as forgotten. |
| `memory_consolidate()` | Run sleep-time consolidation (decay sweep). |

## MetaStore v2 (§54–85)

| Method | Description |
|--------|-------------|
| `metadata_patch(patch_json)` | Apply an idempotent metadata patch. Returns `run_id`. |
| `metadata_facts(entity_id)` | Get namespace-resolved facts for an entity. |
| `metadata_traverse(entity_id, rel_types, depth, limit)` | Traverse entity relationships. |
| `metadata_search_entities(query, entity_type, limit)` | Search entities by text. |

## Graph (§106–120)

| Method | Description |
|--------|-------------|
| `graph_traverse(entity_uri, depth, rel_types, limit)` | Traverse the knowledge graph (ArangoDB or MetaStore fallback). |

## Lifecycle

| Method | Description |
|--------|-------------|
| `health()` | Returns subsystem status dict. |
| `close()` | Gracefully shut down all backends. |

`SemantiscanAPI` supports the async context manager protocol (`async with`).

## Error Handling

All methods raise exceptions from `semantiscan.exceptions`:

| Exception | Exit Code | Meaning |
|-----------|-----------|---------|
| `ConfigurationError` | 3 | Invalid config. |
| `StorageError` | 4 | Vector store failure. |
| `RetrievalError` | 5 | Retrieval pipeline failure. |
| `IndexingError` | 6 | Indexing failure. |
| `MetadataStoreError` | 8 | MetaStore operation failure. |
| `CognitiveMemoryError` | 9 | Memory system failure. |

All exceptions inherit from `SemantiscanError` and support `to_dict()` serialization.
