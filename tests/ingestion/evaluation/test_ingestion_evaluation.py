# tests/ingestion/evaluation/test_ingestion_evaluation.py
"""
Tests for the ingestion evaluation suite.

Covers:
    - Extraction Fidelity:
        - Text accuracy: char accuracy (Levenshtein), word F1, edge cases
        - Block type accuracy: matching, confusion, length mismatch
        - Metadata completeness: present/missing/incorrect, value matching
        - Composite assessment: weighted overall, issue detection
    - Chunk Structural Quality:
        - Equation preservation: balanced/unbalanced LaTeX
        - Table preservation: intact tables, split tables, orphan separators
        - Size compliance: under/over/within budget, custom counter
        - Composite structural quality: weighted scoring
    - Evaluation Runner:
        - Single fixture evaluation, pass/fail gate
        - Fixture file loading (JSON)
        - Threshold overrides from fixture
        - Multiple fixture evaluation
        - Report summary and to_dict serialization

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §20 (Evaluation & QA)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from semantiscan.ingestion.evaluation.extraction_fidelity import (
    ExtractionFidelityResult,
    TextAccuracyResult,
    BlockTypeAccuracyResult,
    MetadataCompletenessResult,
    assess_text_accuracy,
    assess_block_type_accuracy,
    assess_metadata_completeness,
    assess_extraction_fidelity,
    _levenshtein_distance,
    _normalize_text,
    _tokenize_words,
)
from semantiscan.ingestion.evaluation.chunk_quality_ingest import (
    ChunkStructuralResult,
    assess_equation_preservation,
    assess_table_preservation,
    assess_size_compliance,
    assess_chunk_structural_quality,
    _estimate_tokens,
)
from semantiscan.ingestion.evaluation.evaluation_runner import (
    IngestionEvaluationConfig,
    IngestionEvaluationReport,
    IngestionEvaluationRunner,
)


# =====================================================================
# EXTRACTION FIDELITY — Text Accuracy
# =====================================================================


class TestLevenshteinDistance:
    """Tests for the Levenshtein edit distance function."""

    def test_identical_strings(self):
        assert _levenshtein_distance("abc", "abc") == 0

    def test_empty_strings(self):
        assert _levenshtein_distance("", "") == 0

    def test_one_empty(self):
        assert _levenshtein_distance("abc", "") == 3
        assert _levenshtein_distance("", "xyz") == 3

    def test_single_substitution(self):
        assert _levenshtein_distance("cat", "car") == 1

    def test_single_insertion(self):
        assert _levenshtein_distance("cat", "cats") == 1

    def test_single_deletion(self):
        assert _levenshtein_distance("cats", "cat") == 1

    def test_completely_different(self):
        assert _levenshtein_distance("abc", "xyz") == 3

    def test_symmetric(self):
        d1 = _levenshtein_distance("kitten", "sitting")
        d2 = _levenshtein_distance("sitting", "kitten")
        assert d1 == d2


class TestNormalizeText:
    """Tests for text normalization."""

    def test_lowercases(self):
        assert _normalize_text("Hello WORLD") == "hello world"

    def test_collapses_whitespace(self):
        assert _normalize_text("a  b\n\nc") == "a b c"

    def test_strips(self):
        assert _normalize_text("  hello  ") == "hello"

    def test_nfkc(self):
        # NFKC normalizes ﬁ ligature to fi
        assert _normalize_text("\ufb01") == "fi"


class TestTextAccuracy:
    """Tests for assess_text_accuracy."""

    def test_identical_text(self):
        result = assess_text_accuracy("Hello world", "Hello world")
        assert result.char_accuracy == 1.0
        assert result.word_f1 == 1.0

    def test_completely_different(self):
        result = assess_text_accuracy("aaaa", "zzzz")
        assert result.char_accuracy < 0.5
        assert result.word_f1 == 0.0

    def test_both_empty(self):
        result = assess_text_accuracy("", "")
        assert result.char_accuracy == 1.0
        assert result.word_f1 == 1.0

    def test_extracted_empty(self):
        result = assess_text_accuracy("", "expected text")
        assert result.char_accuracy == 0.0
        assert result.word_f1 == 0.0
        assert result.extracted_length == 0

    def test_expected_empty(self):
        result = assess_text_accuracy("extracted text", "")
        assert result.char_accuracy == 0.0
        assert result.expected_length == 0

    def test_partial_match(self):
        result = assess_text_accuracy(
            "The quick brown fox",
            "The quick brown dog",
        )
        assert 0.5 < result.char_accuracy < 1.0
        assert 0.5 < result.word_f1 < 1.0

    def test_word_f1_precision_recall(self):
        result = assess_text_accuracy("a b c d", "a b c")
        # Recall should be 1.0 (all expected words found)
        assert result.word_recall == 1.0
        # Precision < 1.0 (extra word 'd')
        assert result.word_precision < 1.0

    def test_case_insensitive_char(self):
        """Char accuracy is case-insensitive via normalization."""
        result = assess_text_accuracy("HELLO", "hello")
        assert result.char_accuracy == 1.0

    def test_whitespace_tolerance_word_f1(self):
        """Word F1 tolerates whitespace differences."""
        result = assess_text_accuracy("hello   world", "hello world")
        assert result.word_f1 == 1.0

    def test_to_dict(self):
        result = assess_text_accuracy("abc", "abc")
        d = result.to_dict()
        assert "char_accuracy" in d
        assert "word_f1" in d
        assert d["char_accuracy"] == 1.0


# =====================================================================
# EXTRACTION FIDELITY — Block Type Accuracy
# =====================================================================


class TestBlockTypeAccuracy:
    """Tests for assess_block_type_accuracy."""

    def test_perfect_match(self):
        result = assess_block_type_accuracy(
            ["paragraph", "heading", "code"],
            ["paragraph", "heading", "code"],
        )
        assert result.accuracy == 1.0
        assert result.correct_blocks == 3

    def test_all_wrong(self):
        result = assess_block_type_accuracy(
            ["paragraph", "paragraph"],
            ["heading", "code"],
        )
        assert result.accuracy == 0.0
        assert result.confusion == {("heading", "paragraph"): 1, ("code", "paragraph"): 1}

    def test_both_empty(self):
        result = assess_block_type_accuracy([], [])
        assert result.accuracy == 1.0

    def test_extra_extracted(self):
        """Extra extracted blocks count as errors."""
        result = assess_block_type_accuracy(
            ["paragraph", "heading", "code"],
            ["paragraph", "heading"],
        )
        assert result.total_blocks == 3
        assert result.correct_blocks == 2

    def test_missing_extracted(self):
        """Missing extracted blocks count as errors."""
        result = assess_block_type_accuracy(
            ["paragraph"],
            ["paragraph", "heading"],
        )
        assert result.total_blocks == 2
        assert result.correct_blocks == 1

    def test_case_insensitive(self):
        result = assess_block_type_accuracy(
            ["PARAGRAPH"], ["paragraph"],
        )
        assert result.accuracy == 1.0

    def test_to_dict(self):
        result = assess_block_type_accuracy(["heading"], ["paragraph"])
        d = result.to_dict()
        assert "accuracy" in d
        assert "confusion" in d
        assert "paragraph->heading" in d["confusion"]


# =====================================================================
# EXTRACTION FIDELITY — Metadata Completeness
# =====================================================================


class TestMetadataCompleteness:
    """Tests for assess_metadata_completeness."""

    def test_all_present_and_correct(self):
        result = assess_metadata_completeness(
            {"title": "Test", "language_primary": "en"},
            {"title": "Test", "language_primary": "en"},
        )
        assert result.completeness == 1.0
        assert result.fields_correct == 2

    def test_missing_field(self):
        result = assess_metadata_completeness(
            {"title": "Test"},
            {"title": "Test", "language_primary": "en"},
        )
        assert result.completeness == 0.5
        assert "language_primary" in result.missing_fields

    def test_incorrect_field(self):
        result = assess_metadata_completeness(
            {"title": "Wrong Title"},
            {"title": "Correct Title"},
        )
        assert result.completeness == 0.0
        assert "title" in result.incorrect_fields

    def test_empty_expected(self):
        result = assess_metadata_completeness({"title": "Test"}, {})
        assert result.completeness == 1.0

    def test_empty_extracted(self):
        result = assess_metadata_completeness({}, {"title": "Test"})
        assert result.completeness == 0.0

    def test_case_insensitive_string_match(self):
        result = assess_metadata_completeness(
            {"title": "TEST DOCUMENT"},
            {"title": "test document"},
        )
        assert result.completeness == 1.0

    def test_list_containment(self):
        """Extracted list must contain all expected items."""
        result = assess_metadata_completeness(
            {"authors": ["Alice", "Bob", "Charlie"]},
            {"authors": ["Alice", "Bob"]},
        )
        assert result.completeness == 1.0

    def test_list_missing_item(self):
        result = assess_metadata_completeness(
            {"authors": ["Alice"]},
            {"authors": ["Alice", "Bob"]},
        )
        assert result.completeness == 0.0  # not all expected in extracted

    def test_none_value_treated_as_missing(self):
        result = assess_metadata_completeness(
            {"title": None},
            {"title": "Test"},
        )
        assert "title" in result.missing_fields

    def test_empty_string_treated_as_missing(self):
        result = assess_metadata_completeness(
            {"title": ""},
            {"title": "Test"},
        )
        assert "title" in result.missing_fields

    def test_to_dict(self):
        result = assess_metadata_completeness(
            {"title": "X"}, {"title": "Y"},
        )
        d = result.to_dict()
        assert "completeness" in d
        assert "missing_fields" in d
        assert "incorrect_fields" in d


# =====================================================================
# EXTRACTION FIDELITY — Composite
# =====================================================================


class TestExtractionFidelity:
    """Tests for assess_extraction_fidelity composite function."""

    def test_perfect_score(self):
        result = assess_extraction_fidelity(
            extracted_text="Hello world",
            expected_text="Hello world",
            extracted_block_types=["paragraph"],
            expected_block_types=["paragraph"],
            extracted_metadata={"title": "Test"},
            expected_metadata={"title": "Test"},
        )
        assert result.overall == 1.0
        assert len(result.issues) == 0

    def test_low_text_accuracy_issues(self):
        result = assess_extraction_fidelity(
            extracted_text="xxxxxxxx",
            expected_text="Hello world",
        )
        assert result.overall < 0.8
        assert any("text char accuracy" in i.lower() for i in result.issues)

    def test_custom_weights(self):
        result = assess_extraction_fidelity(
            extracted_text="Hello world",
            expected_text="Hello world",
            weight_text=1.0,
            weight_block_type=0.0,
            weight_metadata=0.0,
        )
        assert result.overall == 1.0

    def test_all_empty(self):
        result = assess_extraction_fidelity()
        assert result.overall >= 0.0

    def test_to_dict(self):
        result = assess_extraction_fidelity(
            extracted_text="a", expected_text="b",
        )
        d = result.to_dict()
        assert "text_accuracy" in d
        assert "block_type_accuracy" in d
        assert "metadata_completeness" in d
        assert "overall" in d


# =====================================================================
# CHUNK QUALITY — Equation Preservation
# =====================================================================


class TestEquationPreservation:
    """Tests for assess_equation_preservation."""

    def test_no_equations(self):
        ok, issues = assess_equation_preservation("Just plain text here.")
        assert ok is True
        assert len(issues) == 0

    def test_balanced_display_math(self):
        ok, issues = assess_equation_preservation("Before $$E=mc^2$$ after")
        assert ok is True

    def test_unbalanced_display_math(self):
        ok, issues = assess_equation_preservation("Before $$E=mc^2 after")
        assert ok is False
        assert len(issues) > 0

    def test_balanced_begin_end(self):
        text = r"\begin{equation} x=1 \end{equation}"
        ok, issues = assess_equation_preservation(text)
        assert ok is True

    def test_unbalanced_begin_no_end(self):
        text = r"\begin{equation} x=1"
        ok, issues = assess_equation_preservation(text)
        assert ok is False

    def test_unbalanced_end_no_begin(self):
        text = r"x=1 \end{equation}"
        ok, issues = assess_equation_preservation(text)
        assert ok is False

    def test_empty_text(self):
        ok, issues = assess_equation_preservation("")
        assert ok is True

    def test_align_environment(self):
        text = r"\begin{align} a &= b \\ c &= d \end{align}"
        ok, issues = assess_equation_preservation(text)
        assert ok is True

    def test_orphaned_align_end(self):
        text = r"a &= b \\ c &= d \end{align}"
        ok, issues = assess_equation_preservation(text)
        assert ok is False


# =====================================================================
# CHUNK QUALITY — Table Preservation
# =====================================================================


class TestTablePreservation:
    """Tests for assess_table_preservation."""

    def test_no_tables(self):
        ok, issues = assess_table_preservation("Just plain text.")
        assert ok is True

    def test_complete_table(self):
        text = (
            "| Col A | Col B |\n"
            "|-------|-------|\n"
            "| val1  | val2  |\n"
            "| val3  | val4  |"
        )
        ok, issues = assess_table_preservation(text)
        assert ok is True

    def test_orphan_separator_at_start(self):
        """Separator at chunk start indicates header was split off."""
        text = (
            "|-------|-------|\n"
            "| val1  | val2  |\n"
            "| val3  | val4  |"
        )
        ok, issues = assess_table_preservation(text)
        assert ok is False
        assert any("separator at chunk start" in i.lower() for i in issues)

    def test_incomplete_row(self):
        text = "| Col A | Col B\n| val1  | val2  |"
        ok, issues = assess_table_preservation(text)
        assert ok is False

    def test_empty_text(self):
        ok, issues = assess_table_preservation("")
        assert ok is True


# =====================================================================
# CHUNK QUALITY — Size Compliance
# =====================================================================


class TestSizeCompliance:
    """Tests for assess_size_compliance."""

    def test_within_budget(self):
        text = " ".join(["word"] * 100)  # ~130 estimated tokens
        ok, count, issues = assess_size_compliance(
            text, min_tokens=50, max_tokens=500,
        )
        assert ok is True
        assert count > 0
        assert len(issues) == 0

    def test_under_minimum(self):
        ok, count, issues = assess_size_compliance(
            "tiny", min_tokens=50, max_tokens=500,
        )
        assert ok is False
        assert any("under minimum" in i.lower() for i in issues)

    def test_over_maximum(self):
        text = " ".join(["word"] * 1000)
        ok, count, issues = assess_size_compliance(
            text, min_tokens=50, max_tokens=100,
        )
        assert ok is False
        assert any("over maximum" in i.lower() for i in issues)

    def test_empty_text(self):
        ok, count, issues = assess_size_compliance("")
        assert ok is False
        assert count == 0

    def test_custom_token_counter(self):
        ok, count, issues = assess_size_compliance(
            "test", min_tokens=1, max_tokens=100,
            token_counter=lambda t: 50,
        )
        assert ok is True
        assert count == 50


class TestEstimateTokens:
    """Tests for the token estimation heuristic."""

    def test_empty(self):
        assert _estimate_tokens("") == 0

    def test_single_word(self):
        assert _estimate_tokens("hello") >= 1

    def test_multiple_words(self):
        tokens = _estimate_tokens("the quick brown fox")
        assert tokens >= 4


# =====================================================================
# CHUNK QUALITY — Composite Structural
# =====================================================================


class TestChunkStructuralQuality:
    """Tests for assess_chunk_structural_quality."""

    def test_perfect_chunk(self):
        text = " ".join(["word"] * 100)  # within budget, no equations/tables
        result = assess_chunk_structural_quality(
            text,
            heading_path="Chapter 1 > Section 2",
            min_tokens=10,
            max_tokens=500,
        )
        assert result.overall == 1.0
        assert result.equation_preserved is True
        assert result.table_preserved is True
        assert result.size_compliant is True
        assert result.heading_path_present is True

    def test_missing_heading_path(self):
        text = " ".join(["word"] * 100)
        result = assess_chunk_structural_quality(
            text, heading_path=None, min_tokens=10, max_tokens=500,
        )
        assert result.heading_path_present is False
        assert result.overall < 1.0

    def test_broken_equation(self):
        result = assess_chunk_structural_quality(
            "Before $$E=mc^2 after",
            heading_path="Ch 1",
            min_tokens=1, max_tokens=500,
        )
        assert result.equation_preserved is False
        assert result.overall < 1.0

    def test_to_dict(self):
        result = assess_chunk_structural_quality(
            "some text", heading_path="H", min_tokens=1, max_tokens=100,
        )
        d = result.to_dict()
        assert "equation_preserved" in d
        assert "table_preserved" in d
        assert "overall" in d

    def test_all_bad(self):
        """Empty text with no heading: size and heading fail, equations/tables vacuously pass."""
        result = assess_chunk_structural_quality(
            "",
            heading_path=None,
            min_tokens=50, max_tokens=500,
        )
        # Empty text: eq/table are vacuously preserved (True), but
        # size_compliant=False and heading_path_present=False
        assert result.size_compliant is False
        assert result.heading_path_present is False
        assert result.overall < 0.6


# =====================================================================
# EVALUATION RUNNER — Config
# =====================================================================


class TestIngestionEvaluationConfig:
    """Tests for IngestionEvaluationConfig."""

    def test_defaults(self):
        cfg = IngestionEvaluationConfig()
        assert cfg.min_text_char_accuracy == 0.8
        assert cfg.min_word_f1 == 0.7
        assert cfg.chunk_min_tokens == 50
        assert cfg.chunk_max_tokens == 1000

    def test_from_dict(self):
        cfg = IngestionEvaluationConfig.from_dict({
            "min_text_char_accuracy": 0.9,
            "chunk_max_tokens": 2000,
            "unknown_key": "ignored",
        })
        assert cfg.min_text_char_accuracy == 0.9
        assert cfg.chunk_max_tokens == 2000

    def test_from_dict_empty(self):
        cfg = IngestionEvaluationConfig.from_dict({})
        assert cfg.min_text_char_accuracy == 0.8  # default


# =====================================================================
# EVALUATION RUNNER — Report
# =====================================================================


class TestIngestionEvaluationReport:
    """Tests for IngestionEvaluationReport."""

    def test_vacuous_pass(self):
        """Zero stages run → vacuously True."""
        report = IngestionEvaluationReport(stages_run=0)
        assert report.passed is True

    def test_passed_with_good_results(self):
        from semantiscan.ingestion.evaluation.extraction_fidelity import (
            ExtractionFidelityResult,
            TextAccuracyResult,
            BlockTypeAccuracyResult,
            MetadataCompletenessResult,
        )
        report = IngestionEvaluationReport(
            stages_run=1,
            extraction_fidelity=ExtractionFidelityResult(
                text_accuracy=TextAccuracyResult(
                    char_accuracy=0.95, word_f1=0.9,
                ),
                block_type_accuracy=BlockTypeAccuracyResult(accuracy=0.85),
                metadata_completeness=MetadataCompletenessResult(completeness=0.8),
            ),
        )
        assert report.passed is True

    def test_failed_text_accuracy(self):
        from semantiscan.ingestion.evaluation.extraction_fidelity import (
            ExtractionFidelityResult,
            TextAccuracyResult,
            BlockTypeAccuracyResult,
            MetadataCompletenessResult,
        )
        report = IngestionEvaluationReport(
            stages_run=1,
            extraction_fidelity=ExtractionFidelityResult(
                text_accuracy=TextAccuracyResult(
                    char_accuracy=0.5, word_f1=0.9,  # below 0.8 threshold
                ),
                block_type_accuracy=BlockTypeAccuracyResult(accuracy=0.85),
                metadata_completeness=MetadataCompletenessResult(completeness=0.8),
            ),
        )
        assert report.passed is False

    def test_summary(self):
        report = IngestionEvaluationReport(
            fixture_name="test_fixture",
            stages_run=1,
            duration_ms=42.5,
        )
        summary = report.summary()
        assert "test_fixture" in summary
        assert "42.5" in summary

    def test_to_dict(self):
        report = IngestionEvaluationReport(
            fixture_name="test",
            stages_run=1,
            duration_ms=10.0,
            issues=["issue1"],
        )
        d = report.to_dict()
        assert d["fixture_name"] == "test"
        assert d["stages_run"] == 1
        assert "issue1" in d["issues"]


# =====================================================================
# EVALUATION RUNNER — Runner
# =====================================================================


class TestIngestionEvaluationRunner:
    """Tests for IngestionEvaluationRunner."""

    def test_evaluate_fixture_extraction_fidelity(self):
        """Runner evaluates extraction fidelity when expected_text present."""
        runner = IngestionEvaluationRunner()
        fixture = {
            "name": "basic_test",
            "expected_text": "Hello world",
            "extracted_text": "Hello world",
            "expected_block_types": ["paragraph"],
            "extracted_block_types": ["paragraph"],
            "expected_metadata": {"title": "Test"},
            "extracted_metadata": {"title": "Test"},
        }
        report = runner.evaluate_fixture(fixture)
        assert report.passed is True
        assert report.stages_run >= 1
        assert report.extraction_fidelity is not None
        assert report.extraction_fidelity.text_accuracy.char_accuracy == 1.0

    def test_evaluate_fixture_chunk_quality(self):
        """Runner evaluates chunk quality when chunks present."""
        runner = IngestionEvaluationRunner(
            config=IngestionEvaluationConfig(
                run_extraction_fidelity=False,
                chunk_min_tokens=1,
                chunk_max_tokens=500,
            ),
        )
        fixture = {
            "name": "chunk_test",
            "chunks": [
                {"text": " ".join(["word"] * 50), "heading_path": "Ch 1"},
                {"text": " ".join(["word"] * 60), "heading_path": "Ch 2"},
            ],
        }
        report = runner.evaluate_fixture(fixture)
        assert report.passed is True
        assert report.stages_run >= 1
        assert len(report.chunk_results) == 2

    def test_evaluate_fixture_with_threshold_override(self):
        """Fixture-level thresholds override runner defaults."""
        runner = IngestionEvaluationRunner()
        fixture = {
            "name": "strict_test",
            "expected_text": "Hello",
            "extracted_text": "Helo",  # ~80% accuracy
            "thresholds": {
                "min_text_char_accuracy": 0.99,  # Very strict
            },
        }
        report = runner.evaluate_fixture(fixture)
        assert report.passed is False

    def test_evaluate_fixture_file(self, tmp_path):
        """Runner loads and evaluates a JSON fixture file."""
        fixture = {
            "name": "file_test",
            "expected_text": "The quick brown fox",
            "extracted_text": "The quick brown fox",
        }
        fixture_file = tmp_path / "test_fixture.json"
        fixture_file.write_text(json.dumps(fixture))

        runner = IngestionEvaluationRunner()
        report = runner.evaluate_fixture_file(fixture_file)
        assert report.passed is True
        assert report.fixture_name == "file_test"

    def test_evaluate_fixture_file_auto_name(self, tmp_path):
        """Fixture file without 'name' key uses stem as name."""
        fixture = {
            "expected_text": "test",
            "extracted_text": "test",
        }
        fixture_file = tmp_path / "my_golden_test.json"
        fixture_file.write_text(json.dumps(fixture))

        runner = IngestionEvaluationRunner()
        report = runner.evaluate_fixture_file(fixture_file)
        assert report.fixture_name == "my_golden_test"

    def test_evaluate_multiple(self):
        """Multiple fixtures all evaluated."""
        runner = IngestionEvaluationRunner()
        fixtures = [
            {"name": "f1", "expected_text": "a", "extracted_text": "a"},
            {"name": "f2", "expected_text": "b", "extracted_text": "b"},
        ]
        reports = runner.evaluate_multiple(fixtures)
        assert len(reports) == 2
        assert all(r.passed for r in reports)

    def test_all_passed_true(self):
        """all_passed returns True when all reports pass."""
        runner = IngestionEvaluationRunner()
        fixtures = [
            {"name": "f1", "expected_text": "a", "extracted_text": "a"},
        ]
        reports = runner.evaluate_multiple(fixtures)
        assert runner.all_passed(reports) is True

    def test_all_passed_false_when_one_fails(self):
        """all_passed returns False when any report fails."""
        runner = IngestionEvaluationRunner()
        fixtures = [
            {"name": "f1", "expected_text": "a", "extracted_text": "a"},
            {
                "name": "f2",
                "expected_text": "aaaa bbbb cccc",
                "extracted_text": "xxxx yyyy zzzz",
                "thresholds": {"min_text_char_accuracy": 0.99},
            },
        ]
        reports = runner.evaluate_multiple(fixtures)
        assert runner.all_passed(reports) is False

    def test_all_passed_false_on_empty(self):
        runner = IngestionEvaluationRunner()
        assert runner.all_passed([]) is False

    def test_no_stages_run(self):
        """No applicable data → no stages run."""
        runner = IngestionEvaluationRunner(
            config=IngestionEvaluationConfig(
                run_extraction_fidelity=False,
                run_chunk_quality=False,
            ),
        )
        report = runner.evaluate_fixture({"name": "empty"})
        assert report.stages_run == 0

    def test_duration_positive(self):
        runner = IngestionEvaluationRunner()
        report = runner.evaluate_fixture({
            "name": "timed",
            "expected_text": "a" * 1000,
            "extracted_text": "b" * 1000,
        })
        assert report.duration_ms >= 0

    def test_report_issues_aggregated(self):
        """Issues from sub-assessments are aggregated in report."""
        runner = IngestionEvaluationRunner()
        report = runner.evaluate_fixture({
            "name": "issues_test",
            "expected_text": "expected text content here",
            "extracted_text": "x",  # very different
        })
        assert len(report.issues) > 0
