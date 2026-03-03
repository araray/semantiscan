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

    # Pipeline 2: Graph traversal results
    graph_results: list[RetrievalResult] = []
    seeds_traversed = 0

    for seed_id in seed_entity_ids:
        try:
            neighbors = await graph_store.traverse(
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

            graph_results.append(
                RetrievalResult(
                    chunk_id=entity_id,
                    content=content or content_preview,
                    score=rank_score,
                    metadata={
                        "source": "graph",
                        "graph_depth": neighbor.get("depth", 1),
                        "graph_rel_type": neighbor.get("rel_type", ""),
                        "graph_seed_id": seed_id,
                        "entity_type": neighbor.get("entity_type", ""),
                        "natural_key": neighbor.get("natural_key", ""),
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
