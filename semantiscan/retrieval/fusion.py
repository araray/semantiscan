# semantiscan/retrieval/fusion.py
"""
Reciprocal Rank Fusion (RRF) for merging ranked result lists.

RRF is a simple, parameter-free method for combining rankings from
multiple retrieval strategies.  The constant *k=60* is the standard
value from the original paper.

Reference:
    Cormack, Clarke & Butt, "Reciprocal Rank Fusion outperforms
    Condorcet and individual Rank Learning Methods", SIGIR 2009.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 19.3 (HybridRetriever / RRF)
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..models.queries import RetrievalResult


def reciprocal_rank_fusion(
    *ranked_lists: List[RetrievalResult],
    k: int = 60,
    weights: Optional[List[float]] = None,
    strategy_name: str = "rrf",
) -> List[RetrievalResult]:
    """Merge multiple ranked result lists via RRF.

    ``RRF(d) = Σ  weight_i / (k + rank_i(d))``  across all lists.

    Args:
        *ranked_lists: One or more ranked lists of ``RetrievalResult``.
            Each list is assumed to be ordered by *descending* relevance.
        k: Fusion constant (default 60).  Higher values give less weight
            to top positions.
        weights: Optional per-list weights.  If *None*, all lists weighted
            equally (1.0).  Length must match number of lists.
        strategy_name: Strategy label assigned to fused results.

    Returns:
        Merged list of ``RetrievalResult`` sorted by fused score (descending).
    """
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError(
            f"weights length ({len(weights)}) must match number of "
            f"ranked_lists ({len(ranked_lists)})"
        )

    effective_weights = weights or [1.0] * len(ranked_lists)

    scores: Dict[str, float] = {}
    content_map: Dict[str, RetrievalResult] = {}

    for list_idx, result_list in enumerate(ranked_lists):
        w = effective_weights[list_idx]
        for rank, result in enumerate(result_list):
            rrf_score = w / (k + rank + 1)
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + rrf_score
            # Keep the richest result (first seen wins for content/metadata)
            if result.chunk_id not in content_map:
                content_map[result.chunk_id] = result

    # Sort by fused score descending
    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    fused: List[RetrievalResult] = []
    for chunk_id in sorted_ids:
        source = content_map[chunk_id]
        fused.append(
            RetrievalResult(
                chunk_id=chunk_id,
                content=source.content,
                score=scores[chunk_id],
                metadata=source.metadata,
                strategy=strategy_name,
            )
        )

    return fused
