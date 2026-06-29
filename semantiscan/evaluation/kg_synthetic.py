"""Synthetic benchmark generation from the knowledge graph."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .benchmarks import BenchmarkCase, BenchmarkSuite

_DEFAULT_ENTITY_TYPES = ["function", "class", "method", "module", "file", "chunk", "concept"]
_DEFAULT_REL_TYPES = ["DEFINES", "CALLS", "IMPORTS", "CONTAINS", "REFERENCES"]
_RELATION_PROMPTS = {
    "CALLS": "What does {source} call?",
    "IMPORTS": "What does {source} import?",
    "DEFINES": "What does {source} define?",
    "CONTAINS": "What is contained in {source}?",
    "REFERENCES": "What does {source} reference?",
}
_TOKEN_SPLIT_RE = re.compile(r"[/:\s.-]+")


@dataclass(frozen=True)
class KGBenchmarkGenerationConfig:
    """Configuration for KG-driven benchmark generation."""

    entity_types: list[str] = field(default_factory=lambda: list(_DEFAULT_ENTITY_TYPES))
    rel_types: list[str] = field(default_factory=lambda: list(_DEFAULT_REL_TYPES))
    max_entities: int = 25
    neighbors_per_entity: int = 3
    max_cases: int = 100
    include_entity_cases: bool = True
    include_relation_cases: bool = True
    default_strategy: str = "sota"
    default_top_k: int = 10


async def generate_kg_benchmark_suite(
    meta_store: Any,
    *,
    name: str = "kg-synthetic",
    description: str = "Synthetic benchmark cases generated from the knowledge graph.",
    config: KGBenchmarkGenerationConfig | None = None,
    as_of: str | None = None,
) -> BenchmarkSuite:
    """Generate a retrieval benchmark suite from MetaStore graph entities.

    The generated suite is deterministic and uses only graph structure plus
    resolved facts. It is intended for regression testing retrieval against
    facts already present in the knowledge graph, not for creating novel
    question/answer pairs with an LLM.
    """
    cfg = config or KGBenchmarkGenerationConfig()
    entities = await _collect_entities(meta_store, cfg)
    resolved_facts = await _resolved_facts(meta_store, [e["entity_id"] for e in entities], as_of)

    suite = BenchmarkSuite(
        name=name,
        description=description,
        default_strategy=cfg.default_strategy,
        default_top_k=cfg.default_top_k,
    )

    seen_queries: set[str] = set()

    if cfg.include_entity_cases:
        for entity in entities:
            if len(suite.cases) >= cfg.max_cases:
                break
            case = _entity_case(entity, resolved_facts.get(entity["entity_id"], {}))
            if case.query not in seen_queries:
                suite.add_case(case)
                seen_queries.add(case.query)

    if cfg.include_relation_cases and len(suite.cases) < cfg.max_cases:
        for entity in entities:
            if len(suite.cases) >= cfg.max_cases:
                break
            neighbors = await _traverse(meta_store, entity["entity_id"], cfg, as_of)
            for neighbor in neighbors[: max(cfg.neighbors_per_entity, 0)]:
                if len(suite.cases) >= cfg.max_cases:
                    break
                case = _relation_case(entity, _normalize_entity(neighbor))
                if case.query not in seen_queries:
                    suite.add_case(case)
                    seen_queries.add(case.query)

    return suite


async def _collect_entities(
    meta_store: Any,
    cfg: KGBenchmarkGenerationConfig,
) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    seen: set[str] = set()

    if not hasattr(meta_store, "search_entities"):
        return entities

    per_type_limit = max(cfg.max_entities, 1)
    for entity_type in cfg.entity_types:
        if len(entities) >= cfg.max_entities:
            break
        rows = await meta_store.search_entities(entity_type=entity_type, limit=per_type_limit)
        if not rows:
            continue
        for row in rows:
            entity = _normalize_entity(row)
            entity_id = entity.get("entity_id")
            if not entity_id or entity_id in seen:
                continue
            seen.add(entity_id)
            entities.append(entity)
            if len(entities) >= cfg.max_entities:
                break

    return entities


async def _resolved_facts(
    meta_store: Any,
    entity_ids: list[str],
    as_of: str | None,
) -> dict[str, dict[str, Any]]:
    if not entity_ids or not hasattr(meta_store, "get_resolved_facts"):
        return {}
    try:
        result = await meta_store.get_resolved_facts(entity_ids, as_of=as_of)
    except TypeError:
        result = await meta_store.get_resolved_facts(entity_ids)
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}


async def _traverse(
    meta_store: Any,
    entity_id: str,
    cfg: KGBenchmarkGenerationConfig,
    as_of: str | None,
) -> list[dict[str, Any]]:
    if not hasattr(meta_store, "traverse"):
        return []
    try:
        results = await meta_store.traverse(
            entity_id,
            rel_types=cfg.rel_types or None,
            depth=1,
            direction="outgoing",
            limit=max(cfg.neighbors_per_entity, 1),
        )
        return results or []
    except TypeError:
        # GraphStore adapters use max_depth/expansion_limit naming.
        try:
            results = await meta_store.traverse(
                entity_id,
                rel_types=cfg.rel_types or None,
                max_depth=1,
                direction="outgoing",
                expansion_limit=max(cfg.neighbors_per_entity, 1),
                as_of=as_of,
            )
            return results or []
        except Exception:
            return []
    except Exception:
        return []


def _entity_case(entity: dict[str, Any], facts: dict[str, Any]) -> BenchmarkCase:
    label = _entity_label(entity)
    entity_type = entity.get("entity_type", "entity")
    query = f"Where is {label} defined?"
    return BenchmarkCase(
        query=query,
        relevant_ids=_relevant_ids(entity),
        relevant_patterns=_relevant_patterns(entity, facts),
        description=f"KG entity lookup for {entity_type} {label}",
        tags=["kg", "synthetic", "entity", str(entity_type)],
    )


def _relation_case(source: dict[str, Any], neighbor: dict[str, Any]) -> BenchmarkCase:
    source_label = _entity_label(source)
    target_label = _entity_label(neighbor)
    rel_type = str(neighbor.get("rel_type") or "RELATED_TO")
    template = _RELATION_PROMPTS.get(rel_type, "What is related to {source}?")
    return BenchmarkCase(
        query=template.format(source=source_label),
        relevant_ids=_relevant_ids(neighbor),
        relevant_patterns=list(dict.fromkeys(_relevant_patterns(neighbor, {}) + [target_label])),
        description=f"KG relation {source_label} -[{rel_type}]-> {target_label}",
        tags=["kg", "synthetic", "relation", rel_type],
    )


def _normalize_entity(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    if hasattr(row, "model_dump"):
        dumped = row.model_dump()
        return dict(dumped) if isinstance(dumped, dict) else {}
    return {
        "entity_id": str(getattr(row, "entity_id", "")),
        "entity_type": str(getattr(row, "entity_type", "")),
        "natural_key": str(getattr(row, "natural_key", "")),
        "pid": getattr(row, "pid", None),
    }


def _entity_label(entity: dict[str, Any]) -> str:
    for key in ("display_name", "name", "symbol_name"):
        value = entity.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    natural_key = str(entity.get("natural_key") or entity.get("entity_id") or "entity")
    tokens = [token for token in _TOKEN_SPLIT_RE.split(natural_key) if token]
    return tokens[-1] if tokens else natural_key


def _relevant_ids(entity: dict[str, Any]) -> set[str]:
    values = {
        entity.get("chunk_id"),
        entity.get("entity_id"),
        entity.get("natural_key"),
        entity.get("pid"),
    }
    return {str(value) for value in values if value}


def _relevant_patterns(entity: dict[str, Any], facts: dict[str, Any]) -> list[str]:
    patterns: list[str] = []
    for value in (_entity_label(entity), entity.get("natural_key"), entity.get("entity_type")):
        if isinstance(value, str) and value.strip():
            patterns.append(value.strip())

    for value in facts.values():
        if isinstance(value, str) and value.strip():
            patterns.append(value.strip())
        elif isinstance(value, int | float | bool):
            patterns.append(str(value))

    return list(dict.fromkeys(patterns))


__all__ = [
    "KGBenchmarkGenerationConfig",
    "generate_kg_benchmark_suite",
]
