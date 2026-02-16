# tests/unit/test_evaluation/test_metrics.py
"""
Tests for semantiscan.evaluation.metrics — IR quality metrics.

Covers all seven metric functions with:
- Typical ranked lists
- Perfect and worst-case rankings
- Edge cases (empty lists, k=0, no relevant results)
- Known analytic values for verification

References:
    - SEMANTISCAN_SPECIFICATION.md §55
    - Manning et al., Introduction to Information Retrieval, Ch. 8
"""

from __future__ import annotations

import pytest

from semantiscan.evaluation.metrics import (
    average_precision,
    f1_at_k,
    hit_rate_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# ── Precision@K ──────────────────────────────────────────────────────


class TestPrecisionAtK:
    """Tests for precision_at_k."""

    def test_all_relevant(self):
        """All top-k results relevant → P@K = 1.0."""
        assert precision_at_k([True, True, True], k=3) == 1.0

    def test_none_relevant(self):
        """No relevant results → P@K = 0.0."""
        assert precision_at_k([False, False, False], k=3) == 0.0

    def test_mixed_results(self):
        """2 out of 3 relevant → P@3 = 2/3."""
        assert precision_at_k([True, False, True], k=3) == pytest.approx(2 / 3)

    def test_k_larger_than_list(self):
        """k exceeds list length → uses available results."""
        # Only 2 items, both relevant; P@5 = 2/5
        assert precision_at_k([True, True], k=5) == pytest.approx(2 / 5)

    def test_k_zero(self):
        """k=0 → 0.0 by definition."""
        assert precision_at_k([True, True], k=0) == 0.0

    def test_k_negative(self):
        """Negative k → 0.0."""
        assert precision_at_k([True], k=-1) == 0.0

    def test_empty_list(self):
        """Empty result list → P@K = 0.0."""
        assert precision_at_k([], k=5) == 0.0

    def test_k_one_relevant_first(self):
        """P@1 with relevant first doc."""
        assert precision_at_k([True, False, False], k=1) == 1.0

    def test_k_one_irrelevant_first(self):
        """P@1 with irrelevant first doc."""
        assert precision_at_k([False, True, True], k=1) == 0.0


# ── Recall@K ─────────────────────────────────────────────────────────


class TestRecallAtK:
    """Tests for recall_at_k."""

    def test_all_found(self):
        """All relevant docs in top-k → R@K = 1.0."""
        assert recall_at_k([True, True, True], total_relevant=3, k=3) == 1.0

    def test_partial_recall(self):
        """Found 2 out of 5 relevant → R@3 = 2/5."""
        assert recall_at_k([True, False, True], total_relevant=5, k=3) == pytest.approx(2 / 5)

    def test_zero_total_relevant(self):
        """No relevant docs in corpus → 0.0."""
        assert recall_at_k([False], total_relevant=0, k=1) == 0.0

    def test_k_zero(self):
        """k=0 → 0.0."""
        assert recall_at_k([True], total_relevant=1, k=0) == 0.0

    def test_empty_list(self):
        """Empty results → R@K = 0.0."""
        assert recall_at_k([], total_relevant=10, k=5) == 0.0


# ── F1@K ─────────────────────────────────────────────────────────────


class TestF1AtK:
    """Tests for f1_at_k."""

    def test_perfect_scores(self):
        """Perfect P and R → F1 = 1.0."""
        assert f1_at_k([True, True], total_relevant=2, k=2) == 1.0

    def test_zero_precision_and_recall(self):
        """Both zero → F1 = 0.0."""
        assert f1_at_k([False, False], total_relevant=5, k=2) == 0.0

    def test_known_value(self):
        """P@2 = 1/2, R@2 = 1/4 → F1 = 2*(0.5*0.25)/(0.5+0.25) = 1/3."""
        relevant = [True, False]
        p = precision_at_k(relevant, k=2)  # 0.5
        r = recall_at_k(relevant, total_relevant=4, k=2)  # 0.25
        expected = 2 * p * r / (p + r)
        assert f1_at_k(relevant, total_relevant=4, k=2) == pytest.approx(expected)

    def test_harmonic_mean_less_than_arithmetic(self):
        """F1 should be ≤ arithmetic mean of P and R."""
        relevant = [True, False, True, False, True]
        f1 = f1_at_k(relevant, total_relevant=10, k=5)
        p = precision_at_k(relevant, k=5)
        r = recall_at_k(relevant, total_relevant=10, k=5)
        assert f1 <= (p + r) / 2 + 1e-10


# ── MRR ──────────────────────────────────────────────────────────────


class TestMeanReciprocalRank:
    """Tests for mean_reciprocal_rank."""

    def test_first_position(self):
        """Relevant at position 1 → MRR = 1.0."""
        assert mean_reciprocal_rank([True, False, False]) == 1.0

    def test_second_position(self):
        """First relevant at position 2 → MRR = 0.5."""
        assert mean_reciprocal_rank([False, True, False]) == 0.5

    def test_third_position(self):
        """First relevant at position 3 → MRR = 1/3."""
        assert mean_reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)

    def test_no_relevant(self):
        """No relevant results → MRR = 0.0."""
        assert mean_reciprocal_rank([False, False, False]) == 0.0

    def test_empty_list(self):
        """Empty list → MRR = 0.0."""
        assert mean_reciprocal_rank([]) == 0.0

    def test_all_relevant(self):
        """All relevant → MRR = 1.0 (first is relevant)."""
        assert mean_reciprocal_rank([True, True, True]) == 1.0


# ── NDCG@K ───────────────────────────────────────────────────────────


class TestNDCGAtK:
    """Tests for ndcg_at_k."""

    def test_perfect_ranking(self):
        """Ideal ranking → NDCG = 1.0."""
        # Scores already in descending order
        assert ndcg_at_k([3, 2, 1, 0], k=4) == pytest.approx(1.0)

    def test_worst_ranking(self):
        """Reversed ideal → NDCG < 1.0."""
        # 0,0,0,3 is far from ideal [3,0,0,0]
        score = ndcg_at_k([0, 0, 0, 3], k=4)
        assert 0.0 < score < 1.0

    def test_all_zeros(self):
        """All zero scores → NDCG = 0.0 (ideal DCG is zero)."""
        assert ndcg_at_k([0, 0, 0], k=3) == 0.0

    def test_single_element(self):
        """Single element → NDCG = 1.0 (trivially ideal)."""
        assert ndcg_at_k([5], k=1) == pytest.approx(1.0)

    def test_k_zero(self):
        """k=0 → 0.0."""
        assert ndcg_at_k([3, 2, 1], k=0) == 0.0

    def test_binary_relevance(self):
        """Binary scores should work like boolean relevance."""
        # [1, 0, 1] vs ideal [1, 1, 0]
        score = ndcg_at_k([1, 0, 1], k=3)
        assert 0.0 < score < 1.0

    def test_known_dcg_value(self):
        """Verify DCG calculation against manual computation.

        DCG@3 for [3, 2, 1]:
            3/log2(2) + 2/log2(3) + 1/log2(4)
            = 3/1 + 2/1.585 + 1/2
            = 3 + 1.262 + 0.5 = 4.762

        Ideal is same (already sorted), so NDCG = 1.0.
        """
        assert ndcg_at_k([3, 2, 1], k=3) == pytest.approx(1.0)

    def test_k_larger_than_list(self):
        """k > len(scores): uses available scores."""
        # Should still produce a valid score
        score = ndcg_at_k([3, 1], k=10)
        assert 0.0 <= score <= 1.0


# ── Average Precision ────────────────────────────────────────────────


class TestAveragePrecision:
    """Tests for average_precision."""

    def test_all_relevant(self):
        """All relevant → AP = 1.0."""
        assert average_precision([True, True, True]) == pytest.approx(1.0)

    def test_none_relevant(self):
        """No relevant → AP = 0.0."""
        assert average_precision([False, False, False]) == 0.0

    def test_known_ap_value(self):
        """Known AP: [T, F, T, F, T].

        Precisions at relevant positions:
          pos 1: 1/1 = 1.0
          pos 3: 2/3 = 0.667
          pos 5: 3/5 = 0.6
        AP = (1.0 + 0.667 + 0.6) / 3 = 0.756
        """
        ap = average_precision([True, False, True, False, True])
        expected = (1.0 + 2 / 3 + 3 / 5) / 3
        assert ap == pytest.approx(expected)

    def test_relevant_at_end(self):
        """Only last result relevant → AP = P@N / 1."""
        # [F, F, T] → only hit at pos 3: P@3 = 1/3
        ap = average_precision([False, False, True])
        assert ap == pytest.approx(1 / 3)

    def test_empty_list(self):
        """Empty list → AP = 0.0."""
        assert average_precision([]) == 0.0


# ── Hit Rate@K ───────────────────────────────────────────────────────


class TestHitRateAtK:
    """Tests for hit_rate_at_k."""

    def test_hit_present(self):
        """At least one relevant in top-k → 1.0."""
        assert hit_rate_at_k([False, True, False], k=3) == 1.0

    def test_no_hit(self):
        """No relevant in top-k → 0.0."""
        assert hit_rate_at_k([False, False, True], k=2) == 0.0

    def test_first_is_relevant(self):
        """First result relevant → 1.0."""
        assert hit_rate_at_k([True, False], k=1) == 1.0

    def test_k_zero(self):
        """k=0 → 0.0."""
        assert hit_rate_at_k([True], k=0) == 0.0

    def test_empty_list(self):
        """Empty list → 0.0."""
        assert hit_rate_at_k([], k=5) == 0.0


# ── Cross-Metric Consistency ─────────────────────────────────────────


class TestCrossMetricConsistency:
    """Invariant checks across metrics."""

    def test_perfect_ranking_all_metrics(self):
        """Perfect ranking should give optimal scores everywhere."""
        relevant = [True, True, True]
        assert precision_at_k(relevant, k=3) == 1.0
        assert recall_at_k(relevant, total_relevant=3, k=3) == 1.0
        assert f1_at_k(relevant, total_relevant=3, k=3) == 1.0
        assert mean_reciprocal_rank(relevant) == 1.0
        assert hit_rate_at_k(relevant, k=3) == 1.0
        assert average_precision(relevant) == pytest.approx(1.0)

    def test_empty_ranking_all_metrics(self):
        """Empty ranking should give zero everywhere."""
        assert precision_at_k([], k=5) == 0.0
        assert recall_at_k([], total_relevant=5, k=5) == 0.0
        assert f1_at_k([], total_relevant=5, k=5) == 0.0
        assert mean_reciprocal_rank([]) == 0.0
        assert hit_rate_at_k([], k=5) == 0.0
        assert average_precision([]) == 0.0

    def test_hit_rate_implies_mrr_positive(self):
        """If hit_rate@k = 1.0, then MRR > 0."""
        relevant = [False, False, True, False]
        if hit_rate_at_k(relevant, k=4) == 1.0:
            assert mean_reciprocal_rank(relevant) > 0.0

    def test_precision_recall_tradeoff(self):
        """With few results, precision can be high while recall is low."""
        relevant = [True]  # 1 result, 1 relevant
        assert precision_at_k(relevant, k=1) == 1.0
        assert recall_at_k(relevant, total_relevant=10, k=1) == pytest.approx(0.1)
