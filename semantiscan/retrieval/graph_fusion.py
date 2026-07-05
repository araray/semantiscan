# semantiscan/retrieval/graph_fusion.py
"""
Parallel Pipeline Fusion — Pattern 2 (§100.3).

Runs two independent retrieval pipelines — vector similarity and graph
traversal — then merges results via Reciprocal Rank Fusion (§33).

Flow:
    1. Vector pipeline: pre-computed vector results (already available).
    2. Graph pipeline: seed entities → multi-hop traversal → content extraction.
    3. RRF merge: reciprocal_rank_fusion([vector_ranked, graph_ranked]).
    4. Deduplicate, sort by fused score, limit.

When to use:
    Complex queries where both semantic similarity and structural
    relationships provide independent signals.  More expensive than
    Pattern 1 (two full retrieval passes) but captures results that
    Pattern 1 misses when graph seeds and vector seeds differ.

Graceful degradation:
    - If ``graph_store`` is ``None`` → returns vector_results unchanged.
    - If all graph traversals fail → returns vector_results unchanged.
    - If no ``seed_entity_ids`` → returns vector_results unchanged.

References:
    - Spec §100.3: Pattern 2 — Parallel Pipeline Fusion
    - Spec §33:    Reciprocal Rank Fusion
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from ..events import EventType, emit
from ..models.queries import RetrievalResult
from .fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


# =============================================================================
# PARALLEL GRAPH FUSION (PATTERN 2)
# =============================================================================


async def parallel_graph_fusion(
    query: str,
    *,
    vector_results: list[RetrievalResult],
    graph_store: Any,  # GraphStoreProtocol
    seed_entity_ids: list[str],
    max_depth: int = 2,
    rel_types: list[str] | None = None,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    graph_weight: float = 0.7,
    max_results: int = 20,
    min_confidence: float = 0.0,
    as_of: str | None = None,
) -> list[RetrievalResult]:
    """Execute parallel vector + graph retrieval with RRF fusion.

    Runs graph traversal independently from vector search, then merges
    both ranked lists via Reciprocal Rank Fusion.

    Args:
        query:            The original search query (for logging/diagnostics).
        vector_results:   Pre-computed vector retrieval results.
        graph_store:      ``GraphStoreProtocol`` implementation.
        seed_entity_ids:  Entity IDs to use as graph traversal seeds.
            These may come from entity extraction on the query,
            or from the top vector results' entity_id metadata.
        max_depth:        Maximum graph traversal depth.
        rel_types:        Edge types to follow (``None`` = all).
        rrf_k:            RRF smoothing constant (default 60).
        vector_weight:    Weight multiplier for vector scores in fusion.
        graph_weight:     Weight multiplier for graph scores in fusion.
        max_results:      Maximum results after fusion.
        min_confidence:   Minimum edge confidence for graph traversal.
        as_of:            ISO timestamp for temporal filtering (Pattern 5).

    Returns:
        Fused and deduplicated result list, sorted by combined RRF score.
    """
    if graph_store is None or not seed_entity_ids:
        emit(
            EventType.GRAPH_FALLBACK_ACTIVATED,
            source="graph_fusion.parallel_graph_fusion",
            data={
                "reason": "no graph_store" if graph_store is None else "no seed entities",
            },
        )
        return vector_results[:max_results]

    start = time.monotonic()
    vector_aliases = _vector_entity_aliases(vector_results)

    # Pipeline 2: Graph traversal results
    graph_results: list[RetrievalResult] = []
    seeds_traversed = 0

    # Traverse all seeds concurrently (capped at 4); a failed seed is skipped
    # without failing the batch.  Results are assembled sequentially below in
    # seed order so ranking and metadata are identical to the sequential path.
    semaphore = asyncio.Semaphore(4)
    failed = object()  # sentinel: distinguishes failure from any traversal result

    async def _traverse_one(seed_id: str) -> Any:
        async with semaphore:
            try:
                return await graph_store.traverse(
                    seed_id,
                    max_depth=max_depth,
                    rel_types=rel_types,
                    expansion_limit=50,
                    min_confidence=min_confidence,
                    as_of=as_of,
                )
            except Exception:
                logger.warning(
                    "Graph traversal failed for seed %s in parallel fusion",
                    seed_id,
                    exc_info=True,
                )
                return failed

    traversals = await asyncio.gather(*[_traverse_one(s) for s in seed_entity_ids])

    for seed_id, neighbors in zip(seed_entity_ids, traversals, strict=True):
        if neighbors is failed:
            continue

        seeds_traversed += 1

        for rank_pos, neighbor in enumerate(neighbors):
            content = neighbor.get("content", "")
            content_preview = neighbor.get("content_preview", "")
            entity_id = neighbor.get("entity_id", "")

            if not entity_id:
                continue

            # Rank-based scoring within graph pipeline
            rank_score = 1.0 / (rank_pos + 1)
            natural_key = neighbor.get("natural_key", "")
            canonical_chunk_id = vector_aliases.get(entity_id) or vector_aliases.get(natural_key)
            canonical_chunk_id = canonical_chunk_id or entity_id

            graph_results.append(
                RetrievalResult(
                    chunk_id=canonical_chunk_id,
                    content=content or content_preview,
                    score=rank_score,
                    metadata={
                        "source": "graph",
                        "graph_depth": neighbor.get("depth", 1),
                        "graph_rel_type": neighbor.get("rel_type", ""),
                        "graph_seed_id": seed_id,
                        "graph_entity_id": entity_id,
                        "entity_type": neighbor.get("entity_type", ""),
                        "natural_key": natural_key,
                    },
                    strategy="graph_traversal",
                )
            )

    # If no graph results were obtained, return vector-only
    if not graph_results:
        emit(
            EventType.GRAPH_FALLBACK_ACTIVATED,
            source="graph_fusion.parallel_graph_fusion",
            data={"reason": "no graph results from traversal"},
        )
        return vector_results[:max_results]

    # RRF fusion
    fused = reciprocal_rank_fusion(
        vector_results,
        graph_results,
        k=rrf_k,
        weights=[vector_weight, graph_weight],
        strategy_name="parallel_fusion",
    )
    fused = _merge_fusion_source_metadata(fused, vector_results, graph_results)

    fused = fused[:max_results]

    elapsed_ms = (time.monotonic() - start) * 1000

    emit(
        EventType.GRAPH_TRAVERSE_COMPLETED,
        source="graph_fusion.parallel_graph_fusion",
        data={
            "seeds_traversed": seeds_traversed,
            "vector_count": len(vector_results),
            "graph_count": len(graph_results),
            "fused_count": len(fused),
        },
        duration_ms=elapsed_ms,
    )

    logger.debug(
        "Parallel fusion: vector=%d graph=%d fused=%d elapsed=%.1fms",
        len(vector_results),
        len(graph_results),
        len(fused),
        elapsed_ms,
    )

    return fused


def _vector_entity_aliases(vector_results: list[RetrievalResult]) -> dict[str, str]:
    """Map vector result entity identifiers to their canonical chunk IDs."""
    aliases: dict[str, str] = {}
    for result in vector_results:
        for key in (
            result.chunk_id,
            result.metadata.get("entity_id"),
            result.metadata.get("chunk_entity_id"),
            result.metadata.get("metastore_entity_id"),
            result.metadata.get("graph_entity_id"),
            result.metadata.get("natural_key"),
        ):
            if key:
                aliases.setdefault(str(key), result.chunk_id)
    return aliases


def _merge_fusion_source_metadata(
    fused: list[RetrievalResult],
    vector_results: list[RetrievalResult],
    graph_results: list[RetrievalResult],
) -> list[RetrievalResult]:
    """Annotate fused results with vector/graph source contributions."""
    vector_by_id = {result.chunk_id: result for result in vector_results}
    graph_by_id: dict[str, list[RetrievalResult]] = {}
    for result in graph_results:
        graph_by_id.setdefault(result.chunk_id, []).append(result)

    annotated: list[RetrievalResult] = []
    for result in fused:
        metadata = dict(result.metadata)
        sources: list[str] = []

        vector_result = vector_by_id.get(result.chunk_id)
        if vector_result is not None:
            sources.append("vector")
            metadata.setdefault("vector_score", vector_result.score)
            metadata.setdefault("vector_strategy", vector_result.strategy)

        matching_graph = graph_by_id.get(result.chunk_id, [])
        if matching_graph:
            sources.append("graph")
            metadata["graph_score"] = max(item.score for item in matching_graph)
            metadata["graph_rel_types"] = [
                item.metadata.get("graph_rel_type", "")
                for item in matching_graph
                if item.metadata.get("graph_rel_type")
            ]
            metadata["graph_entity_ids"] = [
                item.metadata.get("graph_entity_id", item.chunk_id) for item in matching_graph
            ]
            first_graph = matching_graph[0]
            for key in (
                "graph_depth",
                "graph_rel_type",
                "graph_seed_id",
                "graph_entity_id",
                "entity_type",
                "natural_key",
            ):
                if key in first_graph.metadata:
                    metadata.setdefault(key, first_graph.metadata[key])

        if sources:
            metadata["fusion_sources"] = sources
            metadata["source"] = "hybrid" if len(sources) > 1 else sources[0]

        annotated.append(
            RetrievalResult(
                chunk_id=result.chunk_id,
                content=result.content,
                score=result.score,
                metadata=metadata,
                strategy=result.strategy,
            )
        )

    return annotated
