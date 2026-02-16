# semantiscan/evaluation/metrics.py
"""
Retrieval quality metrics.

Standard Information Retrieval (IR) metrics for evaluating retrieval
quality.  All functions are pure and stateless — they operate on
pre-computed relevance labels and can be composed freely.

Metrics provided:

- **Precision@K**: Fraction of top-k results that are relevant.
- **Recall@K**: Fraction of all relevant documents found in top-k.
- **MRR** (Mean Reciprocal Rank): 1/rank of the first relevant result.
- **NDCG@K** (Normalised Discounted Cumulative Gain): Ranking quality
  weighted by graded relevance and position discount.
- **F1@K**: Harmonic mean of precision and recall at k.
- **Average Precision**: Precision averaged over recall points.
- **Hit Rate@K**: Whether at least one relevant result appears in top-k.

Usage::

    from semantiscan.evaluation.metrics import precision_at_k, ndcg_at_k

    relevant = [True, False, True, False, True]
    print(precision_at_k(relevant, k=3))  # 0.667
    print(ndcg_at_k([3, 0, 2, 0, 1], k=5))

References:
    - SEMANTISCAN_SPECIFICATION.md §55 (Retrieval Quality Metrics)
    - Manning, Raghavan & Schütze, *Introduction to Information Retrieval*
"""

from __future__ import annotations

import math

__all__ = [
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "average_precision",
    "hit_rate_at_k",
]


def precision_at_k(relevant: list[bool], k: int) -> float:
    """Precision@K: fraction of top-k results that are relevant.

    Args:
        relevant: Boolean relevance labels for the ranked result list.
        k: Cut-off position (1-based).

    Returns:
        Precision in ``[0, 1]``.  Returns ``0.0`` if *k* ≤ 0.
    """
    if k <= 0:
        return 0.0
    top_k = relevant[:k]
    return sum(top_k) / k


def recall_at_k(relevant: list[bool], total_relevant: int, k: int) -> float:
    """Recall@K: fraction of all relevant docs found in top-k.

    Args:
        relevant: Boolean relevance labels for the ranked result list.
        total_relevant: Total number of relevant documents in the corpus.
        k: Cut-off position (1-based).

    Returns:
        Recall in ``[0, 1]``.  Returns ``0.0`` if *total_relevant* ≤ 0.
    """
    if total_relevant <= 0:
        return 0.0
    top_k = relevant[:k]
    return sum(top_k) / total_relevant


def f1_at_k(relevant: list[bool], total_relevant: int, k: int) -> float:
    """F1@K: harmonic mean of precision and recall at k.

    Args:
        relevant: Boolean relevance labels for the ranked result list.
        total_relevant: Total number of relevant documents in the corpus.
        k: Cut-off position (1-based).

    Returns:
        F1 score in ``[0, 1]``.
    """
    p = precision_at_k(relevant, k)
    r = recall_at_k(relevant, total_relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def mean_reciprocal_rank(relevant: list[bool]) -> float:
    """MRR: 1 / rank of the first relevant result.

    Args:
        relevant: Boolean relevance labels in ranked order.

    Returns:
        Reciprocal rank in ``(0, 1]``, or ``0.0`` if no relevant result.
    """
    for i, is_relevant in enumerate(relevant):
        if is_relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(relevance_scores: list[float], k: int) -> float:
    """NDCG@K: normalised discounted cumulative gain.

    Measures how well the ranking matches the ideal ordering
    when relevance is graded (not just binary).

    Args:
        relevance_scores: Graded relevance scores for the ranked list
            (higher = more relevant).
        k: Cut-off position (1-based).

    Returns:
        NDCG in ``[0, 1]``.  Returns ``0.0`` if ideal DCG is zero
        (all scores are zero).
    """
    if k <= 0:
        return 0.0

    def _dcg(scores: list[float], n: int) -> float:
        return sum(s / math.log2(i + 2) for i, s in enumerate(scores[:n]))

    actual = _dcg(relevance_scores, k)
    ideal = _dcg(sorted(relevance_scores, reverse=True), k)
    return actual / ideal if ideal > 0 else 0.0


def average_precision(relevant: list[bool]) -> float:
    """Average Precision (AP): precision averaged over recall points.

    Computes the mean of precision values at each position where a
    relevant document is found.  This is the building block of MAP
    (Mean Average Precision).

    Args:
        relevant: Boolean relevance labels in ranked order.

    Returns:
        AP in ``[0, 1]``, or ``0.0`` if no relevant results.
    """
    hits = 0
    precision_sum = 0.0
    for i, is_relevant in enumerate(relevant):
        if is_relevant:
            hits += 1
            precision_sum += hits / (i + 1)
    return precision_sum / hits if hits > 0 else 0.0


def hit_rate_at_k(relevant: list[bool], k: int) -> float:
    """Hit Rate@K: whether at least one relevant result is in top-k.

    This is a binary metric: ``1.0`` if any of the top-k results
    are relevant, ``0.0`` otherwise.  Useful for evaluating the
    "did the system find anything useful?" question.

    Args:
        relevant: Boolean relevance labels in ranked order.
        k: Cut-off position (1-based).

    Returns:
        ``1.0`` if any top-k result is relevant, else ``0.0``.
    """
    if k <= 0:
        return 0.0
    return 1.0 if any(relevant[:k]) else 0.0
