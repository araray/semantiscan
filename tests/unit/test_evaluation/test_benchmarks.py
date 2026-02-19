# tests/unit/test_evaluation/test_benchmarks.py
"""
Tests for the benchmark suite framework (§57).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 57 (End-to-End Pipeline Testing)
    - SEMANTISCAN_SPECIFICATION.md Section 72 (Phase 6: Evaluation)
"""

from __future__ import annotations

import pytest

from semantiscan.evaluation.benchmarks import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkSuite,
    CaseResult,
    QualityThresholds,
)

# =============================================================================
# BENCHMARK CASE
# =============================================================================


class TestBenchmarkCase:
    """Tests for the BenchmarkCase data model."""

    def test_relevance_by_id(self):
        """A chunk is relevant if its ID matches."""
        case = BenchmarkCase(query="test", relevant_ids={"c1", "c2"})
        assert case.is_relevant("c1", "any content") is True
        assert case.is_relevant("c3", "any content") is False

    def test_relevance_by_pattern(self):
        """A chunk is relevant if its content matches a pattern."""
        case = BenchmarkCase(
            query="test",
            relevant_patterns=["authentication", "login"],
        )
        assert case.is_relevant("x", "the authentication module handles login") is True
        assert case.is_relevant("x", "database connection pool") is False

    def test_relevance_pattern_case_insensitive(self):
        """Pattern matching is case-insensitive."""
        case = BenchmarkCase(query="test", relevant_patterns=["Auth"])
        assert case.is_relevant("x", "AUTHENTICATION flow") is True

    def test_relevance_both_id_and_pattern(self):
        """Both ID and pattern can make a chunk relevant."""
        case = BenchmarkCase(
            query="test",
            relevant_ids={"c1"},
            relevant_patterns=["database"],
        )
        assert case.is_relevant("c1", "anything") is True
        assert case.is_relevant("c99", "database config") is True
        assert case.is_relevant("c99", "unrelated") is False

    def test_total_relevant_from_ids(self):
        """total_relevant uses ID count when available."""
        case = BenchmarkCase(query="test", relevant_ids={"a", "b", "c"})
        assert case.total_relevant == 3

    def test_total_relevant_from_patterns(self):
        """total_relevant uses pattern count when no IDs."""
        case = BenchmarkCase(query="test", relevant_patterns=["auth", "login"])
        assert case.total_relevant == 2

    def test_total_relevant_empty(self):
        """total_relevant is at least 1 when patterns are empty."""
        case = BenchmarkCase(query="test")
        assert case.total_relevant == 1

    def test_defaults(self):
        """Default values are sensible."""
        case = BenchmarkCase(query="test")
        assert case.relevant_ids == set()
        assert case.relevant_patterns == []
        assert case.description == ""
        assert case.strategy is None
        assert case.top_k is None
        assert case.tags == []


# =============================================================================
# QUALITY THRESHOLDS
# =============================================================================


class TestQualityThresholds:
    """Tests for the QualityThresholds data model."""

    def test_defaults(self):
        """Default thresholds are sensible."""
        t = QualityThresholds()
        assert t.mrr_min == 0.7
        assert t.ndcg_at_10_min == 0.6
        assert t.precision_at_5_min == 0.4
        assert t.hit_rate_at_5_min == 0.8

    def test_custom_thresholds(self):
        """Custom thresholds are preserved."""
        t = QualityThresholds(mrr_min=0.5, ndcg_at_10_min=0.3)
        assert t.mrr_min == 0.5
        assert t.ndcg_at_10_min == 0.3


# =============================================================================
# BENCHMARK SUITE
# =============================================================================


class TestBenchmarkSuite:
    """Tests for the BenchmarkSuite data model."""

    def test_add_case(self):
        """Can add cases to a suite."""
        suite = BenchmarkSuite(name="test-suite")
        suite.add_case(BenchmarkCase(query="q1"))
        suite.add_case(BenchmarkCase(query="q2"))
        assert len(suite.cases) == 2

    def test_defaults(self):
        """Suite defaults are sensible."""
        suite = BenchmarkSuite(name="s")
        assert suite.default_strategy == "vector"
        assert suite.default_top_k == 10
        assert isinstance(suite.thresholds, QualityThresholds)


# =============================================================================
# BENCHMARK REPORT
# =============================================================================


class TestBenchmarkReport:
    """Tests for the BenchmarkReport data model."""

    def test_passed_all_above_threshold(self):
        """Report passes when all metrics exceed thresholds."""
        report = BenchmarkReport(
            suite_name="test",
            aggregate_mrr=0.8,
            aggregate_ndcg=0.7,
            aggregate_precision=0.5,
            aggregate_hit_rate=0.9,
        )
        assert report.passed is True

    def test_failed_mrr_below(self):
        """Report fails when MRR is below threshold."""
        report = BenchmarkReport(
            suite_name="test",
            aggregate_mrr=0.3,  # below 0.7
            aggregate_ndcg=0.7,
            aggregate_precision=0.5,
            aggregate_hit_rate=0.9,
        )
        assert report.passed is False
        assert any("MRR" in f for f in report.failed_thresholds)

    def test_failed_multiple_thresholds(self):
        """Report tracks multiple failed thresholds."""
        report = BenchmarkReport(
            suite_name="test",
            aggregate_mrr=0.1,
            aggregate_ndcg=0.1,
            aggregate_precision=0.1,
            aggregate_hit_rate=0.1,
        )
        assert report.passed is False
        assert len(report.failed_thresholds) == 4

    def test_summary_contains_metrics(self):
        """Summary string includes all metric values."""
        report = BenchmarkReport(
            suite_name="my-suite",
            aggregate_mrr=0.8,
            aggregate_ndcg=0.7,
            aggregate_precision=0.5,
            aggregate_hit_rate=0.9,
            case_results=[CaseResult(case=BenchmarkCase(query="q1"))],
        )
        summary = report.summary()
        assert "my-suite" in summary
        assert "PASSED" in summary
        assert "0.800" in summary  # MRR
        assert "Cases: 1" in summary

    def test_to_dict_serializable(self):
        """to_dict() returns a JSON-compatible dict."""
        import json

        report = BenchmarkReport(
            suite_name="test",
            case_results=[
                CaseResult(
                    case=BenchmarkCase(query="q1", description="test case"),
                    mrr=0.5,
                    precision_at_5=0.4,
                )
            ],
        )
        d = report.to_dict()
        dumped = json.dumps(d)
        assert len(dumped) > 0
        assert d["suite_name"] == "test"
        assert d["case_count"] == 1

    def test_custom_thresholds(self):
        """Custom thresholds are used for pass/fail."""
        lenient = QualityThresholds(
            mrr_min=0.1,
            ndcg_at_10_min=0.1,
            precision_at_5_min=0.1,
            hit_rate_at_5_min=0.1,
        )
        report = BenchmarkReport(
            suite_name="test",
            aggregate_mrr=0.2,
            aggregate_ndcg=0.2,
            aggregate_precision=0.2,
            aggregate_hit_rate=0.2,
            thresholds=lenient,
        )
        assert report.passed is True

    def test_case_count(self):
        """case_count property works."""
        report = BenchmarkReport(
            suite_name="test",
            case_results=[
                CaseResult(case=BenchmarkCase(query="q1")),
                CaseResult(case=BenchmarkCase(query="q2")),
            ],
        )
        assert report.case_count == 2


# =============================================================================
# BENCHMARK RUNNER
# =============================================================================


class TestBenchmarkRunner:
    """Tests for the BenchmarkRunner execution engine."""

    @pytest.fixture
    def populated_storage(self):
        """Create an InMemoryVectorStore with test data."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

        store = InMemoryVectorStore()
        embedder = SimpleEmbedder(dim=8)
        return store, embedder

    @pytest.mark.asyncio
    async def test_run_empty_suite(self, populated_storage):
        """Running an empty suite produces a report with no cases."""
        store, embedder = populated_storage
        await store.create_collection("test")

        suite = BenchmarkSuite(name="empty", cases=[])
        runner = BenchmarkRunner(storage=store, embedder=embedder)
        report = await runner.run(suite, collection="test")

        assert report.case_count == 0
        assert report.suite_name == "empty"

    @pytest.mark.asyncio
    async def test_run_with_data(self, populated_storage):
        """Running a suite against populated storage produces metrics."""
        store, embedder = populated_storage
        await store.create_collection("proj")

        # Index some test chunks
        embs = await embedder.embed(["def authenticate(user, password): pass"])
        await store.add(
            "proj",
            ids=["auth_01"],
            embeddings=embs,
            documents=["def authenticate(user, password): pass"],
            metadatas=[
                {
                    "file_path": "auth.py",
                    "start_line": 1,
                    "end_line": 1,
                    "language": "python",
                }
            ],
        )

        suite = BenchmarkSuite(
            name="auth-test",
            cases=[
                BenchmarkCase(
                    query="authentication",
                    relevant_ids={"auth_01"},
                    description="Find auth function",
                ),
            ],
        )

        runner = BenchmarkRunner(storage=store, embedder=embedder)
        report = await runner.run(suite, collection="proj")

        assert report.case_count == 1
        assert report.total_duration_ms > 0
        # Metrics should be computed (values depend on embedding similarity)
        assert isinstance(report.aggregate_mrr, float)
        assert isinstance(report.aggregate_ndcg, float)

    @pytest.mark.asyncio
    async def test_handles_retrieval_error(self, populated_storage):
        """Runner handles errors in individual cases gracefully."""
        store, embedder = populated_storage
        # Don't create the collection — query will fail

        suite = BenchmarkSuite(
            name="error-test",
            cases=[
                BenchmarkCase(
                    query="test",
                    relevant_ids={"c1"},
                ),
            ],
        )

        runner = BenchmarkRunner(storage=store, embedder=embedder)
        report = await runner.run(suite, collection="nonexistent")

        assert report.case_count == 1
        # Failed case should have zero metrics
        cr = report.case_results[0]
        assert cr.mrr == 0.0

    @pytest.mark.asyncio
    async def test_per_case_strategy_override(self, populated_storage):
        """Cases can override the suite default strategy."""
        store, embedder = populated_storage
        await store.create_collection("proj")

        suite = BenchmarkSuite(
            name="strategy-test",
            default_strategy="vector",
            cases=[
                BenchmarkCase(
                    query="test",
                    strategy="hybrid",  # Override
                    relevant_patterns=["test"],
                ),
            ],
        )

        runner = BenchmarkRunner(storage=store, embedder=embedder)
        # This should not crash even though hybrid fallback
        # may not be fully available — runner catches errors
        report = await runner.run(suite, collection="proj")
        assert report.case_count == 1
