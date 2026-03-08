# tests/unit/test_crag_hooks.py
"""Tests for CRAG architectural hooks (spec §176.2).

These hooks are v1.0 stubs — tested for correct signatures,
return types, and stub behaviour.  A v1.1 CRAG implementation
will extend these tests with actual contradiction detection.
"""

from __future__ import annotations

import pytest

from semantiscan.retrieval.crag import (
    KNOWLEDGE_GAP_THRESHOLD,
    ConfidenceSignal,
    ContradictionReport,
    assess_retrieval_confidence,
    detect_contradiction,
    detect_knowledge_gap,
)

# =========================================================================
# §176.2.1 — Retrieval Confidence Signal
# =========================================================================


class TestAssessRetrievalConfidence:
    """Tests for assess_retrieval_confidence()."""

    def test_empty_scores_returns_zero_confidence(self) -> None:
        signal = assess_retrieval_confidence([])
        assert signal.score == 0.0
        assert signal.top1_score == 0.0
        assert signal.score_dropoff == 0.0
        assert signal.result_count == 0

    def test_single_score(self) -> None:
        signal = assess_retrieval_confidence([0.85])
        assert signal.score == 0.85
        assert signal.top1_score == 0.85
        assert signal.score_dropoff == 0.0
        assert signal.result_count == 1

    def test_multiple_scores_sorted_descending(self) -> None:
        signal = assess_retrieval_confidence([0.9, 0.7, 0.3, 0.1])
        assert signal.top1_score == 0.9
        assert signal.score_dropoff == pytest.approx(0.2)
        assert signal.result_count == 4

    def test_identical_scores_zero_dropoff(self) -> None:
        signal = assess_retrieval_confidence([0.5, 0.5, 0.5])
        assert signal.score_dropoff == 0.0

    def test_confidence_signal_is_frozen(self) -> None:
        signal = assess_retrieval_confidence([0.8])
        with pytest.raises(AttributeError):
            signal.score = 0.5  # type: ignore[misc]

    def test_high_scores_yield_high_confidence(self) -> None:
        signal = assess_retrieval_confidence([0.95, 0.9])
        assert signal.score >= 0.9

    def test_low_scores_yield_low_confidence(self) -> None:
        signal = assess_retrieval_confidence([0.1, 0.05])
        assert signal.score <= 0.2


# =========================================================================
# Knowledge Gap Detection
# =========================================================================


class TestDetectKnowledgeGap:
    """Tests for detect_knowledge_gap()."""

    def test_low_confidence_triggers_gap(self) -> None:
        signal = ConfidenceSignal(score=0.1, top1_score=0.1, score_dropoff=0.0, result_count=1)
        assert detect_knowledge_gap(signal) is True

    def test_high_confidence_no_gap(self) -> None:
        signal = ConfidenceSignal(score=0.9, top1_score=0.9, score_dropoff=0.2, result_count=5)
        assert detect_knowledge_gap(signal) is False

    def test_custom_threshold(self) -> None:
        signal = ConfidenceSignal(score=0.5, top1_score=0.5, score_dropoff=0.1, result_count=3)
        # Above default threshold (0.3) but below custom
        assert detect_knowledge_gap(signal, threshold=0.6) is True
        assert detect_knowledge_gap(signal, threshold=0.4) is False

    def test_default_threshold_matches_constant(self) -> None:
        signal = ConfidenceSignal(
            score=KNOWLEDGE_GAP_THRESHOLD - 0.01,
            top1_score=0.29,
            score_dropoff=0.0,
            result_count=1,
        )
        assert detect_knowledge_gap(signal) is True

    def test_zero_results_is_gap(self) -> None:
        signal = assess_retrieval_confidence([])
        assert detect_knowledge_gap(signal) is True


# =========================================================================
# §176.2.2 — Belief Revision / Contradiction Detection
# =========================================================================


class TestDetectContradiction:
    """Tests for detect_contradiction() value-comparison heuristic."""

    def test_detects_value_mismatch(self) -> None:
        """Detects contradiction when existing and new values differ."""
        result = detect_contradiction(
            existing_facts=[{"key": "role", "value_json": "engineer", "is_current": True}],
            new_fact={"key": "role", "value_json": "manager"},
            entity_id="person:alice",
        )
        assert result is not None
        assert result.entity_id == "person:alice"
        assert result.confidence > 0.0
        assert "role" in result.evidence

    def test_no_contradiction_same_value(self) -> None:
        """No contradiction when values match."""
        result = detect_contradiction(
            existing_facts=[{"key": "role", "value_json": "engineer", "is_current": True}],
            new_fact={"key": "role", "value_json": "engineer"},
            entity_id="person:alice",
        )
        assert result is None

    def test_empty_existing_facts(self) -> None:
        result = detect_contradiction(
            existing_facts=[],
            new_fact={"key": "name", "value_json": "Alice"},
            entity_id="person:1",
        )
        assert result is None

    def test_contradiction_report_structure(self) -> None:
        """ContradictionReport can be constructed correctly."""
        report = ContradictionReport(
            existing_fact={"key": "status", "value_json": "active"},
            new_fact={"key": "status", "value_json": "archived"},
            entity_id="project:123",
            confidence=0.95,
            evidence="Status changed from active to archived",
        )
        assert report.entity_id == "project:123"
        assert report.confidence == 0.95
        assert report.existing_fact["value_json"] == "active"
        assert report.new_fact["value_json"] == "archived"

    def test_contradiction_report_is_frozen(self) -> None:
        report = ContradictionReport(existing_fact={}, new_fact={}, entity_id="e1")
        with pytest.raises(AttributeError):
            report.entity_id = "e2"  # type: ignore[misc]
