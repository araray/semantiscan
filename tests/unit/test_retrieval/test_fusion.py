# tests/unit/test_retrieval/test_fusion.py
"""Unit tests for Reciprocal Rank Fusion.

Tests cover:
- Basic fusion of two lists
- Weighted fusion
- Deduplication across lists
- Strategy label assignment
- Edge cases: single list, empty lists, mismatched weights
"""

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.fusion import reciprocal_rank_fusion


def _make_result(chunk_id: str, score: float = 0.5, strategy: str = "test") -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        content=f"content_{chunk_id}",
        score=score,
        metadata={"file": f"{chunk_id}.py"},
        strategy=strategy,
    )


# =========================================================================
# Basic Fusion
# =========================================================================


class TestBasicFusion:
    """Core RRF algorithm correctness."""

    def test_single_list(self):
        results = [_make_result("a"), _make_result("b")]
        fused = reciprocal_rank_fusion(results)

        assert len(fused) == 2
        # a is rank 0, b is rank 1 — a should score higher
        assert fused[0].chunk_id == "a"
        assert fused[1].chunk_id == "b"

    def test_two_lists_same_order(self):
        list1 = [_make_result("a"), _make_result("b")]
        list2 = [_make_result("a"), _make_result("b")]
        fused = reciprocal_rank_fusion(list1, list2)

        assert fused[0].chunk_id == "a"
        assert fused[1].chunk_id == "b"
        # a appears at rank 0 in both lists: 1/(60+1) + 1/(60+1) = 2/(61)
        expected_a = 2.0 / 61.0
        assert abs(fused[0].score - expected_a) < 1e-9

    def test_two_lists_reversed_order(self):
        list1 = [_make_result("a"), _make_result("b")]
        list2 = [_make_result("b"), _make_result("a")]
        fused = reciprocal_rank_fusion(list1, list2)

        # Both items appear once at rank 0 and once at rank 1
        # Same total score — alphabetical tiebreak depends on dict iteration
        assert len(fused) == 2
        assert abs(fused[0].score - fused[1].score) < 1e-9

    def test_disjoint_lists(self):
        list1 = [_make_result("a"), _make_result("b")]
        list2 = [_make_result("c"), _make_result("d")]
        fused = reciprocal_rank_fusion(list1, list2)

        assert len(fused) == 4
        chunk_ids = {r.chunk_id for r in fused}
        assert chunk_ids == {"a", "b", "c", "d"}

    def test_strategy_label(self):
        results = [_make_result("a")]
        fused = reciprocal_rank_fusion(results, strategy_name="my_fusion")

        assert fused[0].strategy == "my_fusion"


# =========================================================================
# Weights
# =========================================================================


class TestWeightedFusion:
    """Verify weight parameter affects scoring."""

    def test_weighted_boosting(self):
        list1 = [_make_result("a")]
        list2 = [_make_result("b")]
        fused = reciprocal_rank_fusion(
            list1,
            list2,
            weights=[2.0, 1.0],
        )

        # a gets weight 2.0, b gets weight 1.0
        scores = {r.chunk_id: r.score for r in fused}
        assert scores["a"] > scores["b"]

    def test_zero_weight_suppresses(self):
        list1 = [_make_result("a")]
        list2 = [_make_result("b")]
        fused = reciprocal_rank_fusion(
            list1,
            list2,
            weights=[1.0, 0.0],
        )

        scores = {r.chunk_id: r.score for r in fused}
        assert scores["b"] == 0.0
        assert scores["a"] > 0.0

    def test_mismatched_weights_raises(self):
        list1 = [_make_result("a")]
        with pytest.raises(ValueError, match="weights length"):
            reciprocal_rank_fusion(list1, weights=[1.0, 2.0])


# =========================================================================
# Deduplication
# =========================================================================


class TestDeduplication:
    """Items appearing in multiple lists should be merged, not duplicated."""

    def test_overlapping_items_merged(self):
        list1 = [_make_result("shared"), _make_result("only_1")]
        list2 = [_make_result("only_2"), _make_result("shared")]
        fused = reciprocal_rank_fusion(list1, list2)

        chunk_ids = [r.chunk_id for r in fused]
        assert chunk_ids.count("shared") == 1

    def test_merged_item_gets_higher_score(self):
        list1 = [_make_result("shared")]
        list2 = [_make_result("shared")]
        list3 = [_make_result("unique")]

        fused = reciprocal_rank_fusion(list1, list2, list3)
        scores = {r.chunk_id: r.score for r in fused}

        # shared appears in 2 lists at rank 0: 2/(60+1)
        # unique appears in 1 list at rank 0: 1/(60+1)
        assert scores["shared"] > scores["unique"]


# =========================================================================
# Edge Cases
# =========================================================================


class TestEdgeCases:
    """Empty inputs, custom k, etc."""

    def test_empty_list(self):
        fused = reciprocal_rank_fusion([])
        assert fused == []

    def test_no_lists(self):
        fused = reciprocal_rank_fusion()
        assert fused == []

    def test_custom_k(self):
        results = [_make_result("a")]
        fused_k10 = reciprocal_rank_fusion(results, k=10)
        fused_k100 = reciprocal_rank_fusion(results, k=100)

        # Lower k → higher score for top rank
        assert fused_k10[0].score > fused_k100[0].score

    def test_content_preserved_from_first_seen(self):
        r1 = _make_result("x")
        r1_copy = RetrievalResult(
            chunk_id="x",
            content="different_content",
            score=0.1,
            metadata={"other": True},
            strategy="alt",
        )
        fused = reciprocal_rank_fusion([r1], [r1_copy])

        assert fused[0].content == "content_x"  # First-seen wins
