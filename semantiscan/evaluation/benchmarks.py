# semantiscan/evaluation/benchmarks.py
"""
Benchmark suite for retrieval quality regression testing (§57).

Provides a framework for defining benchmark test cases (query + expected
relevant chunks), running them against the retrieval pipeline, and
computing aggregate quality metrics.

Design:
    - **BenchmarkCase**: A single test case with a query and expected
      relevant chunk IDs / content patterns.
    - **BenchmarkSuite**: A collection of test cases with configurable
      quality thresholds.
    - **BenchmarkRunner**: Executes the suite against a live storage backend
      and produces a detailed :class:`BenchmarkReport`.
    - **BenchmarkReport**: Aggregated metrics with per-case breakdowns,
      pass/fail verdicts, and diagnostic output.

Thresholds (configurable, default):
    - MRR ≥ 0.7
    - NDCG@10 ≥ 0.6
    - Precision@5 ≥ 0.4
    - Hit Rate@5 ≥ 0.8

Usage::

    from semantiscan.evaluation.benchmarks import (
        BenchmarkCase, BenchmarkSuite, BenchmarkRunner,
    )

    suite = BenchmarkSuite(
        name="auth-module",
        cases=[
            BenchmarkCase(
                query="How does authentication work?",
                relevant_ids={"chunk_auth_01", "chunk_auth_02"},
            ),
            BenchmarkCase(
                query="Where is the database connection configured?",
                relevant_patterns=["database", "connection", "config"],
            ),
        ],
    )

    runner = BenchmarkRunner(storage=store, embedder=embedder)
    report = await runner.run(suite, collection="my-project")
    print(report.summary())
    assert report.passed

References:
    - SEMANTISCAN_SPECIFICATION.md Section 57 (End-to-End Pipeline Testing)
    - SEMANTISCAN_SPECIFICATION.md Section 72 (Phase 6: Evaluation)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

logger = logging.getLogger(__name__)


# =============================================================================
# BENCHMARK CASE
# =============================================================================


@dataclass
class BenchmarkCase:
    """A single benchmark test case.

    A case defines a query and the expected relevant results. Relevance
    can be specified by exact chunk IDs, content patterns (substrings
    that must appear in relevant chunks), or both.

    Attributes:
        query: The test query to run.
        relevant_ids: Set of chunk IDs that are considered relevant.
        relevant_patterns: List of substring patterns — a chunk is
                           considered relevant if it contains any of these.
        description: Human-readable description of what this tests.
        strategy: Retrieval strategy to use (overrides suite default).
        top_k: Number of results to retrieve (overrides suite default).
        tags: Optional tags for filtering/grouping results.
    """

    query: str
    relevant_ids: set[str] = field(default_factory=set)
    relevant_patterns: list[str] = field(default_factory=list)
    description: str = ""
    strategy: str | None = None
    top_k: int | None = None
    tags: list[str] = field(default_factory=list)

    def is_relevant(self, chunk_id: str, content: str) -> bool:
        """Check if a retrieved chunk is relevant to this case.

        A chunk is relevant if:
        - Its ID is in ``relevant_ids``, OR
        - Its content contains any of the ``relevant_patterns``.

        Args:
            chunk_id: The chunk's identifier.
            content: The chunk's text content.

        Returns:
            True if the chunk is relevant.
        """
        if chunk_id in self.relevant_ids:
            return True
        content_lower = content.lower()
        return any(p.lower() in content_lower for p in self.relevant_patterns)

    @property
    def total_relevant(self) -> int:
        """Estimated total number of relevant documents.

        Uses the number of specified IDs, or 1 if only patterns are given
        (since we can't know the true count without running the query).
        """
        if self.relevant_ids:
            return len(self.relevant_ids)
        return max(1, len(self.relevant_patterns))


# =============================================================================
# QUALITY THRESHOLDS
# =============================================================================


@dataclass
class QualityThresholds:
    """Configurable quality thresholds for pass/fail determination.

    All thresholds are in [0, 1].  The benchmark passes only if all
    aggregate metrics meet their respective thresholds.

    Attributes:
        mrr_min: Minimum acceptable Mean Reciprocal Rank.
        ndcg_at_10_min: Minimum acceptable NDCG@10.
        precision_at_5_min: Minimum acceptable Precision@5.
        hit_rate_at_5_min: Minimum acceptable Hit Rate@5.
    """

    mrr_min: float = 0.7
    ndcg_at_10_min: float = 0.6
    precision_at_5_min: float = 0.4
    hit_rate_at_5_min: float = 0.8


# =============================================================================
# BENCHMARK SUITE
# =============================================================================


@dataclass
class BenchmarkSuite:
    """A collection of benchmark test cases.

    Attributes:
        name: Suite name (for reports).
        cases: List of benchmark cases.
        default_strategy: Default retrieval strategy for all cases.
        default_top_k: Default top-k for all cases.
        thresholds: Quality thresholds for pass/fail.
        description: Optional suite description.
    """

    name: str
    cases: list[BenchmarkCase] = field(default_factory=list)
    default_strategy: str = "vector"
    default_top_k: int = 10
    thresholds: QualityThresholds = field(default_factory=QualityThresholds)
    description: str = ""

    def add_case(self, case: BenchmarkCase) -> None:
        """Append a case to the suite."""
        self.cases.append(case)


# =============================================================================
# PER-CASE RESULT
# =============================================================================


@dataclass
class CaseResult:
    """Result of running a single benchmark case.

    Attributes:
        case: The original benchmark case.
        relevant_flags: Boolean list — True for each retrieved result that
                        was judged relevant.
        relevance_scores: Graded relevance scores (1.0 for relevant, 0.0 else).
        mrr: Mean Reciprocal Rank for this case.
        precision_at_5: Precision@5 for this case.
        ndcg_at_10: NDCG@10 for this case.
        hit_rate_at_5: Hit Rate@5 for this case.
        recall_at_10: Recall@10 for this case.
        duration_ms: Time taken for the retrieval.
        result_count: Number of results returned.
    """

    case: BenchmarkCase
    relevant_flags: list[bool] = field(default_factory=list)
    relevance_scores: list[float] = field(default_factory=list)
    mrr: float = 0.0
    precision_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    hit_rate_at_5: float = 0.0
    recall_at_10: float = 0.0
    duration_ms: float = 0.0
    result_count: int = 0


# =============================================================================
# BENCHMARK REPORT
# =============================================================================


@dataclass
class BenchmarkReport:
    """Aggregated results from running a benchmark suite.

    Attributes:
        suite_name: Name of the suite that was run.
        case_results: Per-case result details.
        aggregate_mrr: Mean MRR across all cases.
        aggregate_ndcg: Mean NDCG@10 across all cases.
        aggregate_precision: Mean Precision@5 across all cases.
        aggregate_hit_rate: Mean Hit Rate@5 across all cases.
        aggregate_recall: Mean Recall@10 across all cases.
        total_duration_ms: Total time for the entire suite.
        thresholds: Thresholds used for pass/fail.
    """

    suite_name: str
    case_results: list[CaseResult] = field(default_factory=list)
    aggregate_mrr: float = 0.0
    aggregate_ndcg: float = 0.0
    aggregate_precision: float = 0.0
    aggregate_hit_rate: float = 0.0
    aggregate_recall: float = 0.0
    total_duration_ms: float = 0.0
    thresholds: QualityThresholds = field(default_factory=QualityThresholds)

    @property
    def passed(self) -> bool:
        """Whether the benchmark suite passed all quality thresholds."""
        return (
            self.aggregate_mrr >= self.thresholds.mrr_min
            and self.aggregate_ndcg >= self.thresholds.ndcg_at_10_min
            and self.aggregate_precision >= self.thresholds.precision_at_5_min
            and self.aggregate_hit_rate >= self.thresholds.hit_rate_at_5_min
        )

    @property
    def case_count(self) -> int:
        """Number of cases in the report."""
        return len(self.case_results)

    @property
    def failed_thresholds(self) -> list[str]:
        """List of threshold names that failed."""
        failed: list[str] = []
        if self.aggregate_mrr < self.thresholds.mrr_min:
            failed.append(f"MRR: {self.aggregate_mrr:.3f} < {self.thresholds.mrr_min}")
        if self.aggregate_ndcg < self.thresholds.ndcg_at_10_min:
            failed.append(f"NDCG@10: {self.aggregate_ndcg:.3f} < {self.thresholds.ndcg_at_10_min}")
        if self.aggregate_precision < self.thresholds.precision_at_5_min:
            failed.append(
                f"P@5: {self.aggregate_precision:.3f} < {self.thresholds.precision_at_5_min}"
            )
        if self.aggregate_hit_rate < self.thresholds.hit_rate_at_5_min:
            failed.append(
                f"HitRate@5: {self.aggregate_hit_rate:.3f} < {self.thresholds.hit_rate_at_5_min}"
            )
        return failed

    def summary(self) -> str:
        """Generate a human-readable summary string.

        Returns:
            Multi-line summary with aggregate metrics and pass/fail verdict.
        """
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        lines = [
            f"Benchmark Report: {self.suite_name}",
            f"  Status: {status}",
            f"  Cases: {self.case_count}",
            f"  Duration: {self.total_duration_ms:.0f}ms",
            "",
            "  Aggregate Metrics:",
            f"    MRR:         {self.aggregate_mrr:.3f}  (threshold: {self.thresholds.mrr_min})",
            f"    NDCG@10:     {self.aggregate_ndcg:.3f}  (threshold: {self.thresholds.ndcg_at_10_min})",
            f"    Precision@5: {self.aggregate_precision:.3f}  (threshold: {self.thresholds.precision_at_5_min})",
            f"    Hit Rate@5:  {self.aggregate_hit_rate:.3f}  (threshold: {self.thresholds.hit_rate_at_5_min})",
            f"    Recall@10:   {self.aggregate_recall:.3f}",
        ]

        if self.failed_thresholds:
            lines.append("")
            lines.append("  Failed thresholds:")
            for ft in self.failed_thresholds:
                lines.append(f"    - {ft}")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "suite_name": self.suite_name,
            "passed": self.passed,
            "case_count": self.case_count,
            "total_duration_ms": self.total_duration_ms,
            "aggregate": {
                "mrr": self.aggregate_mrr,
                "ndcg_at_10": self.aggregate_ndcg,
                "precision_at_5": self.aggregate_precision,
                "hit_rate_at_5": self.aggregate_hit_rate,
                "recall_at_10": self.aggregate_recall,
            },
            "thresholds": {
                "mrr_min": self.thresholds.mrr_min,
                "ndcg_at_10_min": self.thresholds.ndcg_at_10_min,
                "precision_at_5_min": self.thresholds.precision_at_5_min,
                "hit_rate_at_5_min": self.thresholds.hit_rate_at_5_min,
            },
            "case_results": [
                {
                    "query": cr.case.query,
                    "description": cr.case.description,
                    "mrr": cr.mrr,
                    "precision_at_5": cr.precision_at_5,
                    "ndcg_at_10": cr.ndcg_at_10,
                    "hit_rate_at_5": cr.hit_rate_at_5,
                    "recall_at_10": cr.recall_at_10,
                    "result_count": cr.result_count,
                    "duration_ms": cr.duration_ms,
                }
                for cr in self.case_results
            ],
        }


# =============================================================================
# BENCHMARK RUNNER
# =============================================================================


class BenchmarkRunner:
    """Executes a benchmark suite against a live retrieval backend.

    Args:
        storage: Vector store backend.
        embedder: Embedding generator.
        llm: Optional LLM for strategies that require it (HyDE, multi_query).

    Example::

        runner = BenchmarkRunner(storage=store, embedder=embedder)
        report = await runner.run(suite, collection="my-project")
        assert report.passed
    """

    def __init__(
        self,
        storage: Any,
        embedder: Any,
        llm: Any | None = None,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.llm = llm

    async def run(
        self,
        suite: BenchmarkSuite,
        *,
        collection: str,
    ) -> BenchmarkReport:
        """Run all cases in a benchmark suite.

        Args:
            suite: The benchmark suite to execute.
            collection: Collection to run against.

        Returns:
            :class:`BenchmarkReport` with aggregate and per-case metrics.
        """
        from ..api import retrieve

        suite_start = time.monotonic()
        case_results: list[CaseResult] = []

        for case in suite.cases:
            strategy = case.strategy or suite.default_strategy
            top_k = case.top_k or suite.default_top_k

            case_start = time.monotonic()
            try:
                batch = await retrieve(
                    case.query,
                    collection=collection,
                    storage=self.storage,
                    embedder=self.embedder,
                    top_k=top_k,
                    strategy=strategy,
                    llm=self.llm,
                )

                # Judge relevance for each result
                relevant_flags = [case.is_relevant(r.chunk_id, r.content) for r in batch.results]
                relevance_scores = [1.0 if r else 0.0 for r in relevant_flags]

                case_duration = (time.monotonic() - case_start) * 1000

                cr = CaseResult(
                    case=case,
                    relevant_flags=relevant_flags,
                    relevance_scores=relevance_scores,
                    mrr=mean_reciprocal_rank(relevant_flags),
                    precision_at_5=precision_at_k(relevant_flags, 5),
                    ndcg_at_10=ndcg_at_k(relevance_scores, 10),
                    hit_rate_at_5=hit_rate_at_k(relevant_flags, 5),
                    recall_at_10=recall_at_k(relevant_flags, case.total_relevant, 10),
                    duration_ms=case_duration,
                    result_count=len(batch.results),
                )
                case_results.append(cr)

            except Exception as e:
                logger.warning("Benchmark case failed: %s — %s", case.query, e)
                case_duration = (time.monotonic() - case_start) * 1000
                case_results.append(CaseResult(case=case, duration_ms=case_duration))

        total_duration = (time.monotonic() - suite_start) * 1000

        # Compute aggregate metrics (mean across cases)
        n = len(case_results) or 1
        report = BenchmarkReport(
            suite_name=suite.name,
            case_results=case_results,
            aggregate_mrr=sum(cr.mrr for cr in case_results) / n,
            aggregate_ndcg=sum(cr.ndcg_at_10 for cr in case_results) / n,
            aggregate_precision=sum(cr.precision_at_5 for cr in case_results) / n,
            aggregate_hit_rate=sum(cr.hit_rate_at_5 for cr in case_results) / n,
            aggregate_recall=sum(cr.recall_at_10 for cr in case_results) / n,
            total_duration_ms=total_duration,
            thresholds=suite.thresholds,
        )

        logger.info(
            "Benchmark %s: %s (MRR=%.3f, NDCG=%.3f, P@5=%.3f)",
            suite.name,
            "PASSED" if report.passed else "FAILED",
            report.aggregate_mrr,
            report.aggregate_ndcg,
            report.aggregate_precision,
        )

        return report
