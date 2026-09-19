# Cognitive Memory System Guide

> **Version:** 0.39.34 | **Spec:** §86–105

Semantiscan implements a four-tier cognitive memory system inspired by human memory architecture. It enables AI agents and human users to persist, search, link, and consolidate knowledge across sessions.

## Architecture

The memory system follows a four-tier hierarchy:

```
┌─────────────────────────────────────────────┐
│              Working Memory                 │  Short-lived, session-scoped
│        (active context buffer)              │  Auto-expires after session
├─────────────────────────────────────────────┤
│              Core Memory                    │  Persistent key facts
│        (identity, preferences)              │  Manually curated
├─────────────────────────────────────────────┤
│            Episodic Memory                  │  Event sequences
│      (conversations, interactions)          │  Consolidation-eligible
├─────────────────────────────────────────────┤
│            Semantic Memory                  │  Distilled knowledge
│       (concepts, relationships)             │  Long-term stable
└─────────────────────────────────────────────┘
```

### Tier Properties

| Tier | Lifetime | Capacity | Promotion Target |
|------|----------|----------|-----------------|
| `working` | Session | Bounded buffer | → `episodic` |
| `core` | Permanent | Unlimited | — |
| `episodic` | Medium-term | Decay-managed | → `semantic` |
| `semantic` | Long-term | Unlimited | — |

## Usage

### CLI

```bash
# Add a memory
semantiscan memory add "User prefers Python type hints" --tier core --kind preference

# Search memories
semantiscan memory search "coding preferences" --top-k 5

# Run consolidation (decay sweep)
semantiscan memory consolidate

# Forget a memory
semantiscan memory forget <entity-id>
```

### Python API

```python
async with SemantiscanAPI.from_config("config.toml") as api:
    # Store a memory
    await api.memory_add(
        text="Project uses FastAPI for the web layer",
        tier="core",
        kind="fact",
        importance=0.9,
        tags=["architecture", "web"],
    )

    # Search by semantic similarity
    results = await api.memory_search(
        query="web framework",
        tier="core",
        top_k=3,
    )

    # Link related memories
    await api.memory_link(
        source_id="mem-1",
        target_id="mem-2",
        relation="RELATED_TO",
    )

    # Run sleep-time consolidation
    await api.memory_consolidate()
```

### MCP Tools

The memory system is accessible via MCP tools: `memory_add`, `memory_search`, `memory_forget`.

## Memory Kinds

| Kind | Description | Example |
|------|-------------|---------|
| `fact` | Factual statement | "Project uses PostgreSQL 15" |
| `preference` | User or agent preference | "Prefer concise responses" |
| `observation` | Observed pattern | "User typically works on auth module" |
| `instruction` | Directive or rule | "Always run tests before committing" |
| `note` | General note | "Discussed migration strategy on 2024-01-15" |

## Consolidation

Sleep-time consolidation runs periodically to manage memory health:

### Decay Sweep (v1.0)

Episodic memories lose importance over time via exponential decay:

```
importance_new = importance * exp(-decay_rate * age_days)
```

Memories below the minimum importance threshold are candidates for garbage collection.

### Future Consolidation Phases (post-v1.0)

- **Episodic clustering:** Group related episodic memories into coherent narratives.
- **Semantic distillation:** Extract stable facts from episodic clusters and promote to semantic tier.
- **Promotion/demotion:** Move memories between tiers based on access patterns and importance.

## Configuration

```toml
[memory]
enabled = true
default_tier = "episodic"
working_memory_capacity = 50
decay_rate = 0.01
min_importance = 0.1
consolidation_interval_hours = 24
```

| Key | Default | Description |
|-----|---------|-------------|
| `enabled` | `true` | Enable the memory subsystem. |
| `default_tier` | `"episodic"` | Default tier for new memories. |
| `working_memory_capacity` | `50` | Max items in working memory buffer. |
| `decay_rate` | `0.01` | Exponential decay rate per day. |
| `min_importance` | `0.1` | Minimum importance before GC eligibility. |
| `consolidation_interval_hours` | `24` | Hours between consolidation runs. |

## Storage

Memory items are stored in the MetaStore v2 schema:

- **Entities:** Each memory is a MetaStore entity with `type = "memory"`.
- **Facts:** Memory text, tier, kind, importance, tags, tenant/workspace scope,
  summary, evidence, visibility, timestamps, and custom metadata are stored as
  namespace-resolved facts. These generic facts carry the complete
  `MemoryItem` contract without a memory-specific schema migration.
- **Edges:** Memory links are MetaStore edges with relationship types.
- **Events:** Memory operations emit events to the MetaStore event log.

Both SQLite and PostgreSQL backends are supported with full parity.
Content-hash deduplication and searches are isolated by both `tenant_id` and
`workspace_id`; identical text may therefore exist independently in different
scopes. Vector retrieval uses a scope-specific collection and metadata filter,
and hydrated results are scope-checked before they are returned.

## Error Handling

Memory-specific exceptions:

| Exception | Description |
|-----------|-------------|
| `CognitiveMemoryError` | Base class for all memory errors. |
| `MemoryCapacityError` | Working memory buffer overflow. |
| `ConsolidationError` | Consolidation pipeline failure. |

All map to CLI exit code `9`.
