# tests/unit/test_evaluation/test_benchmarks_extended.py
"""Extended benchmark tests to reach ≥50 benchmark test target (P1-5).

Covers:
    - BenchmarkReport: passed/failed properties, summary, to_dict
    - BenchmarkSuite: add_case, construction
    - QualityThresholds: edge cases, defaults
    - CaseResult: construction, field defaults
    - BenchmarkCase: extended relevance scenarios
"""

from __future__ import annotations

from semantiscan.evaluation.benchmarks import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkSuite,
    CaseResult,
    QualityThresholds,
)

# =========================================================================
# QualityThresholds
# =========================================================================


class TestQualityThresholdsExtended:
    """Extended tests for QualityThresholds."""

    def test_default_thresholds(self) -> None:
        t = QualityThresholds()
        assert t.mrr_min == 0.7
        assert t.ndcg_at_10_min == 0.6
        assert t.precision_at_5_min == 0.4
        assert t.hit_rate_at_5_min == 0.8

    def test_custom_thresholds(self) -> None:
        t = QualityThresholds(
            mrr_min=0.5,
            ndcg_at_10_min=0.5,
            precision_at_5_min=0.3,
            hit_rate_at_5_min=0.6,
        )
        assert t.mrr_min == 0.5
        assert t.ndcg_at_10_min == 0.5

    def test_zero_thresholds_everything_passes(self) -> None:
        t = QualityThresholds(
            mrr_min=0.0,
            ndcg_at_10_min=0.0,
            precision_at_5_min=0.0,
            hit_rate_at_5_min=0.0,
        )
        report = BenchmarkReport(suite_name="test", thresholds=t)
        assert report.passed is True

    def test_max_thresholds_nothing_passes(self) -> None:
        t = QualityThresholds(
            mrr_min=1.0,
            ndcg_at_10_min=1.0,
            precision_at_5_min=1.0,
            hit_rate_at_5_min=1.0,
        )
        report = BenchmarkReport(suite_name="test", thresholds=t)
        assert report.passed is False


# =========================================================================
# BenchmarkSuite
# =========================================================================


class TestBenchmarkSuiteExtended:
    """Extended tests for BenchmarkSuite."""

    def test_empty_suite(self) -> None:
        suite = BenchmarkSuite(name="empty")
        assert len(suite.cases) == 0

    def test_add_case(self) -> None:
        suite = BenchmarkSuite(name="test")
        case = BenchmarkCase(query="test query", relevant_ids={"c1"})
        suite.add_case(case)
        assert len(suite.cases) == 1
        assert suite.cases[0].query == "test query"

    def test_add_multiple_cases(self) -> None:
        suite = BenchmarkSuite(name="multi")
        for i in range(5):
            suite.add_case(BenchmarkCase(query=f"query {i}"))
        assert len(suite.cases) == 5

    def test_default_strategy(self) -> None:
        suite = BenchmarkSuite(name="test")
        assert suite.default_strategy == "vector"

    def test_custom_strategy(self) -> None:
        suite = BenchmarkSuite(name="test", default_strategy="hybrid")
        assert suite.default_strategy == "hybrid"

    def test_default_top_k(self) -> None:
        suite = BenchmarkSuite(name="test")
        assert suite.default_top_k == 10

    def test_suite_with_description(self) -> None:
        suite = BenchmarkSuite(name="test", description="A test suite")
        assert suite.description == "A test suite"


# =========================================================================
# CaseResult
# =========================================================================


class TestCaseResultExtended:
    """Extended tests for CaseResult."""

    def test_default_metrics(self) -> None:
        case = BenchmarkCase(query="test")
        result = CaseResult(case=case)
        assert result.mrr == 0.0
        assert result.precision_at_5 == 0.0
        assert result.ndcg_at_10 == 0.0
        assert result.hit_rate_at_5 == 0.0
        assert result.recall_at_10 == 0.0
        assert result.duration_ms == 0.0
        assert result.result_count == 0

    def test_populated_result(self) -> None:
        case = BenchmarkCase(query="test")
        result = CaseResult(
            case=case,
            mrr=0.5,
            precision_at_5=0.4,
            ndcg_at_10=0.6,
            hit_rate_at_5=1.0,
            recall_at_10=0.8,
            duration_ms=42.5,
            result_count=10,
        )
        assert result.mrr == 0.5
        assert result.duration_ms == 42.5

    def test_relevant_flags_default_empty(self) -> None:
        case = BenchmarkCase(query="test")
        result = CaseResult(case=case)
        assert result.relevant_flags == []

    def test_relevant_flags_populated(self) -> None:
        case = BenchmarkCase(query="test")
        result = CaseResult(
            case=case,
            relevant_flags=[True, False, True, False, False],
        )
        assert sum(result.relevant_flags) == 2


# =========================================================================
# BenchmarkReport
# =========================================================================


class TestBenchmarkReportExtended:
    """Extended tests for BenchmarkReport."""

    def _make_report(self, **kwargs) -> BenchmarkReport:
        defaults = {
            "suite_name": "test",
            "aggregate_mrr": 0.8,
            "aggregate_ndcg": 0.7,
            "aggregate_precision": 0.5,
            "aggregate_hit_rate": 0.9,
            "aggregate_recall": 0.6,
        }
        defaults.update(kwargs)
        return BenchmarkReport(**defaults)

    def test_passed_all_above_threshold(self) -> None:
        report = self._make_report()
        assert report.passed is True

    def test_failed_mrr_below(self) -> None:
        report = self._make_report(aggregate_mrr=0.5)
        assert report.passed is False

    def test_failed_ndcg_below(self) -> None:
        report = self._make_report(aggregate_ndcg=0.3)
        assert report.passed is False

    def test_failed_precision_below(self) -> None:
        report = self._make_report(aggregate_precision=0.2)
        assert report.passed is False

    def test_failed_hit_rate_below(self) -> None:
        report = self._make_report(aggregate_hit_rate=0.5)
        assert report.passed is False

    def test_failed_thresholds_lists_failures(self) -> None:
        report = self._make_report(aggregate_mrr=0.3, aggregate_ndcg=0.2)
        failed = report.failed_thresholds
        assert len(failed) == 2
        assert any("MRR" in f for f in failed)
        assert any("NDCG" in f for f in failed)

    def test_no_failed_thresholds_when_passing(self) -> None:
        report = self._make_report()
        assert report.failed_thresholds == []

    def test_case_count_empty(self) -> None:
        report = self._make_report()
        assert report.case_count == 0

    def test_case_count_with_results(self) -> None:
        case = BenchmarkCase(query="test")
        result = CaseResult(case=case, mrr=0.5)
        report = self._make_report(case_results=[result, result])
        assert report.case_count == 2

    def test_summary_contains_suite_name(self) -> None:
        report = self._make_report(suite_name="my-suite")
        summary = report.summary()
        assert "my-suite" in summary

    def test_summary_contains_passed_status(self) -> None:
        report = self._make_report()
        assert "PASSED" in report.summary()

    def test_summary_contains_failed_status(self) -> None:
        report = self._make_report(aggregate_mrr=0.1)
        assert "FAILED" in report.summary()

    def test_summary_lists_failed_thresholds(self) -> None:
        report = self._make_report(aggregate_mrr=0.1)
        summary = report.summary()
        assert "Failed thresholds" in summary
        assert "MRR" in summary

    def test_to_dict_structure(self) -> None:
        report = self._make_report(total_duration_ms=100.0)
        d = report.to_dict()
        assert d["suite_name"] == "test"
        assert d["passed"] is True
        assert d["case_count"] == 0
        assert d["total_duration_ms"] == 100.0
        assert "aggregate" in d
        assert "thresholds" in d

    def test_to_dict_aggregate_keys(self) -> None:
        report = self._make_report()
        agg = report.to_dict()["aggregate"]
        assert "mrr" in agg
        assert "ndcg_at_10" in agg
        assert "precision_at_5" in agg
        assert "hit_rate_at_5" in agg
        assert "recall_at_10" in agg

    def test_to_dict_thresholds_keys(self) -> None:
        report = self._make_report()
        t = report.to_dict()["thresholds"]
        assert "mrr_min" in t
        assert "ndcg_at_10_min" in t

    def test_to_dict_with_case_results(self) -> None:
        case = BenchmarkCase(query="how does auth work?", description="Auth query")
        result = CaseResult(case=case, mrr=0.8, precision_at_5=0.6, result_count=10)
        report = self._make_report(case_results=[result])
        d = report.to_dict()
        assert len(d["case_results"]) == 1
        assert d["case_results"][0]["query"] == "how does auth work?"
        assert d["case_results"][0]["mrr"] == 0.8


# =========================================================================
# BenchmarkCase extended
# =========================================================================


class TestBenchmarkCaseExtended:
    """Extended tests for BenchmarkCase relevance judgment."""

    def test_no_relevance_criteria_nothing_relevant(self) -> None:
        case = BenchmarkCase(query="test")
        assert case.is_relevant("any_id", "any content") is False

    def test_empty_relevant_ids_falls_through_to_patterns(self) -> None:
        case = BenchmarkCase(
            query="test",
            relevant_ids=set(),
            relevant_patterns=["auth"],
        )
        assert case.is_relevant("x", "auth module") is True

    def test_multiple_patterns_any_match(self) -> None:
        case = BenchmarkCase(
            query="test",
            relevant_patterns=["alpha", "beta", "gamma"],
        )
        assert case.is_relevant("x", "the beta function") is True
        assert case.is_relevant("x", "the delta function") is False

    def test_description_field(self) -> None:
        case = BenchmarkCase(query="test", description="A test case for authentication queries")
        assert "authentication" in case.description
