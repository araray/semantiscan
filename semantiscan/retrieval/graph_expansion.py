# semantiscan/retrieval/graph_expansion.py
"""
Graph-Enhanced Vector Search — Pattern 1 (§100.2, §74).

Expands vector retrieval results by traversing the knowledge graph to
discover structurally related chunks.  This is the default graph
retrieval mode when ``graph.enabled = true``.

Flow:
    1. Vector search → top-K seed chunks.
    2. For each seed chunk (up to ``max_seed_chunks``):
       a. Resolve ``chunk_id`` → ``entity_id`` via ``meta_chunks``.
       b. Traverse graph (1–2 hops, filtered by edge type + confidence).
       c. For each graph neighbor with associated chunks:
          - Create a ``RetrievalResult`` with ``score = seed.score × decay^depth``.
    3. Combine: original seeds + graph-expanded results.
    4. Sort by score, deduplicate, limit to ``final_k``.

Graceful degradation:
    - If ``graph_store`` is ``None`` → returns results unchanged.
    - If traversal fails for a seed → skip that seed, log warning.
    - If chunk→entity resolution fails → skip, log debug.

References:
    - Spec §74:    Graph-Enhanced Retrieval Integration
    - Spec §100.2: Pattern 1 — Graph-Enhanced Vector Search
    - Spec §40.2:  SOTA O axis

"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from ..events import EventType, emit
from ..models.queries import RetrievalResult

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================


@dataclass
class GraphExpansionConfig:
    """Configuration for graph-enhanced retrieval expansion (§74.3).

    Loaded from ``[semantiscan.retrieval.graph_expansion]`` or from the
    ``[semantiscan.graph.traversal]`` section when used through the SOTA
    pipeline.

    Attributes:
        enabled:            Master switch for graph expansion.
        max_seed_chunks:    Maximum number of seed results to expand.
        max_depth:          Graph traversal depth per seed.
        max_graph_results:  Cap on graph-expanded results appended.
        edge_types:         Edge types to follow during traversal.
        direction:          Traversal direction (``outgoing``, ``incoming``, ``both``).
        graph_score_decay:  Score multiplier per hop (``seed.score × decay^depth``).
        min_confidence:     Minimum edge confidence threshold.
        as_of:              ISO timestamp for temporal filtering (Pattern 5).
    """

    enabled: bool = True
    max_seed_chunks: int = 5
    max_depth: int = 2
    max_graph_results: int = 10
    edge_types: list[str] = field(
        default_factory=lambda: ["DEFINES", "CALLS", "IMPORTS", "CONTAINS"]
    )
    direction: str = "both"
    graph_score_decay: float = 0.7
    min_confidence: float = 0.5
    as_of: str | None = None

    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any]) -> GraphExpansionConfig:
        """Build from a flat config dict (e.g. TOML section).

        Accepts both ``retrieval.graph`` keys and ``graph.traversal``
        keys, mapping them to the canonical field names.

        Args:
            cfg: Configuration dictionary.

        Returns:
            Populated ``GraphExpansionConfig``.
        """
        _default_edge_types = ["DEFINES", "CALLS", "IMPORTS", "CONTAINS"]
        return cls(
            enabled=cfg.get("enabled", True),
            max_seed_chunks=cfg.get("max_seed_chunks", 5),
            max_depth=cfg.get("max_depth", cfg.get("max_hops", 2)),
            max_graph_results=cfg.get("max_graph_results", 10),
            edge_types=cfg.get("edge_types", _default_edge_types),
            direction=cfg.get("direction", "both"),
            graph_score_decay=cfg.get(
                "graph_score_decay",
                cfg.get("weight_decay_per_hop", 0.7),
            ),
            min_confidence=cfg.get("min_confidence", 0.5),
            as_of=cfg.get("as_of"),
        )


# =============================================================================
# GRAPH-ENHANCED VECTOR SEARCH (PATTERN 1)
# =============================================================================


async def expand_results_with_graph(
    results: list[RetrievalResult],
    graph_store: Any,  # GraphStoreProtocol
    config: GraphExpansionConfig,
    *,
    meta_store: Any | None = None,
) -> list[RetrievalResult]:
    """Expand retrieval results using graph neighbor traversal.

    For each seed result, traverses the knowledge graph to find
    related chunks that may provide additional context.  Each
    graph-expanded result has ``source="graph"`` in its metadata.

    Args:
        results:     Initial retrieval results (seed chunks).
        graph_store: ``GraphStoreProtocol`` implementation for traversal.
        config:      Expansion configuration.
        meta_store:  ``MetaStoreProtocol`` implementation for chunk→entity
                     resolution.  When ``None``, falls back to using
                     ``chunk_id`` metadata or ``graph_store.get_entity()``.

    Returns:
        Combined result list: original seeds + graph-expanded results,
        sorted by score.  Graph-expanded results are capped at
        ``config.max_graph_results``.
    """
    if not config.enabled or not results:
        return results

    if graph_store is None:
        emit(
            EventType.GRAPH_FALLBACK_ACTIVATED,
            source="graph_expansion.expand_results_with_graph",
            data={"reason": "graph_store is None"},
        )
        return results

    start = time.monotonic()

    seed_chunk_ids = {r.chunk_id for r in results}
    expanded_chunk_ids = set(seed_chunk_ids)
    graph_results: list[RetrievalResult] = []

    # Batch-resolve chunk→entity mappings if MetaStore is available
    entity_map = await _resolve_chunk_entities(
        [r.chunk_id for r in results[: config.max_seed_chunks]],
        meta_store=meta_store,
        results=results[: config.max_seed_chunks],
    )

    seeds_processed = 0

    for seed in results[: config.max_seed_chunks]:
        entity_id = entity_map.get(seed.chunk_id)
        if not entity_id:
            logger.debug(
                "No entity mapping for chunk_id=%s; skipping graph expansion",
                seed.chunk_id,
            )
            continue

        try:
            neighbors = await graph_store.traverse(
                entity_id,
                rel_types=config.edge_types or None,
                direction=config.direction,
                max_depth=config.max_depth,
                expansion_limit=config.max_graph_results * 2,  # over-fetch
                min_confidence=config.min_confidence,
                as_of=config.as_of,
            )
        except Exception:
            logger.warning(
                "Graph traversal failed for seed entity_id=%s (chunk_id=%s)",
                entity_id,
                seed.chunk_id,
                exc_info=True,
            )
            continue

        seeds_processed += 1

        for neighbor in neighbors:
            neighbor_entity_id = neighbor.get("entity_id", "")
            if not neighbor_entity_id:
                continue

            # Find chunk(s) associated with this neighbor entity
            neighbor_chunks = await _find_chunks_for_entity(
                neighbor_entity_id,
                meta_store=meta_store,
                neighbor_data=neighbor,
            )

            for nchunk in neighbor_chunks:
                chunk_id = nchunk.get("chunk_id", "")
                if not chunk_id or chunk_id in expanded_chunk_ids:
                    continue

                expanded_chunk_ids.add(chunk_id)
                depth = neighbor.get("depth", 1)
                decayed_score = seed.score * (config.graph_score_decay**depth)

                graph_results.append(
                    RetrievalResult(
                        chunk_id=chunk_id,
                        content=nchunk.get("content", neighbor.get("content", "")),
                        score=decayed_score,
                        metadata={
                            **nchunk,
                            "source": "graph",
                            "graph_depth": depth,
                            "graph_rel_type": neighbor.get("rel_type", ""),
                            "graph_direction": neighbor.get("direction", ""),
                            "graph_entity_id": neighbor_entity_id,
                            "seed_chunk_id": seed.chunk_id,
                        },
                        strategy="graph_expansion",
                    )
                )

        # Early exit if we've collected enough
        if len(graph_results) >= config.max_graph_results:
            break

    # Sort graph results by score, cap, combine
    graph_results.sort(key=lambda r: r.score, reverse=True)
    graph_results = graph_results[: config.max_graph_results]

    combined = list(results) + graph_results
    elapsed_ms = (time.monotonic() - start) * 1000

    emit(
        EventType.GRAPH_TRAVERSE_COMPLETED,
        source="graph_expansion.expand_results_with_graph",
        data={
            "seeds_processed": seeds_processed,
            "graph_results_added": len(graph_results),
            "total_results": len(combined),
        },
        duration_ms=elapsed_ms,
    )

    logger.debug(
        "Graph expansion: seeds=%d processed=%d graph_added=%d elapsed=%.1fms",
        len(results),
        seeds_processed,
        len(graph_results),
        elapsed_ms,
    )

    return combined


# =============================================================================
# CHUNK ↔ ENTITY RESOLUTION HELPERS
# =============================================================================


async def _resolve_chunk_entities(
    chunk_ids: list[str],
    *,
    meta_store: Any | None,
    results: list[RetrievalResult],
) -> dict[str, str]:
    """Resolve chunk IDs to their associated entity IDs.

    Resolution strategy (priority order):
        1. MetaStore ``get_resolved_chunk_metadata()`` — batch lookup via
           ``meta_chunks`` table (most reliable).
        2. Result ``metadata["entity_id"]`` — if the vector store stored
           the entity_id at indexing time.
        3. Chunk ID used as entity ID — last resort for flat graphs.

    Args:
        chunk_ids:   List of chunk IDs to resolve.
        meta_store:  Optional MetaStoreProtocol for DB lookup.
        results:     Retrieval results (for metadata fallback).

    Returns:
        ``{chunk_id: entity_id}`` mapping.
    """
    entity_map: dict[str, str] = {}

    # Strategy 1: batch MetaStore lookup
    if meta_store is not None and hasattr(meta_store, "get_resolved_chunk_metadata"):
        try:
            chunk_meta = await meta_store.get_resolved_chunk_metadata(chunk_ids)
            for cid, meta in chunk_meta.items():
                eid = meta.get("chunk_entity_id") or meta.get("entity_id")
                if eid:
                    entity_map[cid] = eid
        except Exception:
            logger.debug(
                "MetaStore chunk metadata lookup failed; using fallbacks",
                exc_info=True,
            )

    # Strategy 2: metadata fallback for unresolved chunks
    for r in results:
        if r.chunk_id not in entity_map:
            eid = r.metadata.get("entity_id") or r.metadata.get("chunk_entity_id")
            if eid:
                entity_map[r.chunk_id] = eid

    # Strategy 3: use chunk_id as entity_id (last resort)
    for cid in chunk_ids:
        if cid not in entity_map:
            entity_map[cid] = cid

    return entity_map


async def _find_chunks_for_entity(
    entity_id: str,
    *,
    meta_store: Any | None,
    neighbor_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Find vector-store chunks associated with a graph entity.

    Resolution strategy:
        1. MetaStore ``search_entities()`` for chunk-type entities
           linked to this entity.
        2. Neighbor data may contain ``content`` directly (e.g., from
           ArangoDB documents).
        3. Return the entity_id as a synthetic chunk mapping.

    Args:
        entity_id:     Entity UUID.
        meta_store:    Optional MetaStoreProtocol.
        neighbor_data: Neighbor dict from graph traversal.

    Returns:
        List of chunk dicts with at minimum ``chunk_id`` and
        optionally ``content``.
    """
    # Strategy 1: MetaStore chunk lookup
    if meta_store is not None and hasattr(meta_store, "search_entities"):
        try:
            # Check if entity is itself a chunk-type entity
            entity = await meta_store.get_entity(entity_id)
            if entity and entity.get("entity_type") == "chunk":
                # The entity IS a chunk — its entity_id maps to a chunk_id
                # via the natural_key which often contains the chunk_id
                nk = entity.get("natural_key", "")
                return [
                    {
                        "chunk_id": nk if nk else entity_id,
                        "content": neighbor_data.get("content", ""),
                        "entity_id": entity_id,
                    }
                ]
        except Exception:
            logger.debug("Entity lookup for %s failed", entity_id, exc_info=True)

    # Strategy 2: use content from neighbor traversal data
    content = neighbor_data.get("content", "")
    if content:
        return [
            {
                "chunk_id": entity_id,
                "content": content,
                "entity_id": entity_id,
            }
        ]

    # Strategy 3: synthetic chunk mapping (entity_id → chunk_id)
    return [
        {
            "chunk_id": entity_id,
            "content": neighbor_data.get("content_preview", ""),
            "entity_id": entity_id,
        }
    ]
