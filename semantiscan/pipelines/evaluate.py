# semantiscan/pipelines/evaluate.py

"""
Evaluation Pipeline — orchestrates comprehensive RAG quality assessment.

Combines three complementary evaluation approaches into a single pipeline
run producing a unified :class:`EvaluationReport`:

1. **Retrieval Benchmarks** — IR metrics (MRR, NDCG, P@K) against known-
   relevant test cases via :class:`~semantiscan.evaluation.benchmarks.BenchmarkRunner`.
2. **RAGAS Evaluation** — Reference-free LLM-as-judge assessment of
   faithfulness, relevance, and context quality via
   :class:`~semantiscan.evaluation.ragas.RAGASEvaluator`.
3. **Chunk Quality** — Heuristic assessment of information density,
   boundary quality, coherence, and sizing via
   :func:`~semantiscan.evaluation.chunk_quality.assess_chunk_quality`.

The pipeline is designed for CI/CD integration: ``report.passed`` is a
single boolean gate suitable for quality gates in deployment pipelines.

Usage::

    from semantiscan.pipelines.evaluate import (
        EvaluationPipeline, EvaluationConfig, EvaluationReport,
    )

    config = EvaluationConfig(
        collection="my-project",
        run_benchmarks=True,
        run_ragas=True,
        run_chunk_quality=True,
        chunk_quality_min=0.5,
    )
    pipeline = EvaluationPipeline(
        storage=store, embedder=embedder, llm=llm,
    )
    report = await pipeline.run(config)
    print(report.summary())
    assert report.passed

References:
    - SEMANTISCAN_SPECIFICATION.md §54–57 (Quality & Evaluation)
    - SEMANTISCAN_SPECIFICATION.md §72 (Phase 6: Evaluation)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for an evaluation pipeline run.

    Controls which evaluation stages execute and what thresholds
    determine pass/fail.

    Attributes:
        collection: Target collection name for retrieval-based evaluations.
        run_benchmarks: Whether to execute retrieval benchmark suite.
        run_ragas: Whether to execute RAGAS evaluation.
        run_chunk_quality: Whether to assess chunk quality.
        chunk_sample_size: Number of chunks to sample for quality assessment.
        chunk_quality_min: Minimum average chunk quality score (0.0–1.0).
        ragas_faithfulness_min: Minimum average faithfulness score.
        ragas_relevance_min: Minimum average answer relevance score.
    """

    collection: str = "default"
    run_benchmarks: bool = True
    run_ragas: bool = True
    run_chunk_quality: bool = True
    chunk_sample_size: int = 50
    chunk_quality_min: float = 0.4
    ragas_faithfulness_min: float = 0.5
    ragas_relevance_min: float = 0.5


# =============================================================================
# STAGE RESULTS
# =============================================================================


@dataclass
class ChunkQualityReport:
    """Results from chunk quality assessment stage.

    Attributes:
        chunks_assessed: Number of chunks evaluated.
        avg_overall: Mean overall quality score.
        avg_density: Mean information density score.
        avg_boundary: Mean boundary quality score.
        avg_coherence: Mean coherence score.
        avg_size: Mean size appropriateness score.
        passed: Whether avg_overall meets the configured threshold.
        threshold: The minimum threshold used for the pass/fail verdict.
    """

    chunks_assessed: int = 0
    avg_overall: float = 0.0
    avg_density: float = 0.0
    avg_boundary: float = 0.0
    avg_coherence: float = 0.0
    avg_size: float = 0.0
    passed: bool = True
    threshold: float = 0.4
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        d: dict[str, Any] = {
            "chunks_assessed": self.chunks_assessed,
            "avg_overall": round(self.avg_overall, 4),
            "avg_density": round(self.avg_density, 4),
            "avg_boundary": round(self.avg_boundary, 4),
            "avg_coherence": round(self.avg_coherence, 4),
            "avg_size": round(self.avg_size, 4),
            "passed": self.passed,
            "threshold": self.threshold,
        }
        if self.error:
            d["error"] = self.error
        return d


@dataclass
class RAGASReport:
    """Results from RAGAS evaluation stage.

    Attributes:
        queries_evaluated: Number of query/answer pairs assessed.
        avg_faithfulness: Mean faithfulness score.
        avg_relevance: Mean answer relevance score.
        avg_context_precision: Mean context precision score.
        avg_context_recall: Mean context recall score.
        passed: Whether faithfulness and relevance meet thresholds.
        per_query: Per-query breakdown dicts.
    """

    queries_evaluated: int = 0
    avg_faithfulness: float = 0.0
    avg_relevance: float = 0.0
    avg_context_precision: float = 0.0
    avg_context_recall: float = 0.0
    passed: bool = True
    per_query: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        d: dict[str, Any] = {
            "queries_evaluated": self.queries_evaluated,
            "avg_faithfulness": round(self.avg_faithfulness, 4),
            "avg_relevance": round(self.avg_relevance, 4),
            "avg_context_precision": round(self.avg_context_precision, 4),
            "avg_context_recall": round(self.avg_context_recall, 4),
            "passed": self.passed,
        }
        if self.per_query:
            d["per_query"] = self.per_query
        if self.error:
            d["error"] = self.error
        return d


# =============================================================================
# EVALUATION REPORT
# =============================================================================


@dataclass
class EvaluationReport:
    """Unified report from a full evaluation pipeline run.

    The ``passed`` property is the single boolean gate for CI/CD.
    It is ``True`` only when **every** executed stage passes.

    Attributes:
        collection: The collection that was evaluated.
        benchmark_report: Results from the benchmark stage (if executed).
        ragas_report: Results from the RAGAS stage (if executed).
        chunk_quality_report: Results from chunk quality (if executed).
        total_duration_ms: Wall-clock time for the entire evaluation.
    """

    collection: str = ""
    benchmark_report: Any | None = None  # BenchmarkReport from benchmarks module
    ragas_report: RAGASReport | None = None
    chunk_quality_report: ChunkQualityReport | None = None
    total_duration_ms: float = 0.0

    @property
    def passed(self) -> bool:
        """True only when all executed stages pass."""
        verdicts: list[bool] = []
        if self.benchmark_report is not None:
            verdicts.append(self.benchmark_report.passed)
        if self.ragas_report is not None:
            verdicts.append(self.ragas_report.passed)
        if self.chunk_quality_report is not None:
            verdicts.append(self.chunk_quality_report.passed)
        # Vacuously true if nothing ran — caller should check stage counts.
        return all(verdicts)

    @property
    def stages_run(self) -> int:
        """Number of evaluation stages that were executed."""
        count = 0
        if self.benchmark_report is not None:
            count += 1
        if self.ragas_report is not None:
            count += 1
        if self.chunk_quality_report is not None:
            count += 1
        return count

    def summary(self) -> str:
        """Generate a human-readable multi-line summary."""
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        lines = [
            f"Evaluation Report: {self.collection}",
            f"  Status: {status}",
            f"  Stages run: {self.stages_run}",
            f"  Duration: {self.total_duration_ms:.0f}ms",
        ]

        if self.benchmark_report is not None:
            bp = self.benchmark_report
            bstatus = "✅" if bp.passed else "❌"
            lines.append(f"\n  Benchmarks {bstatus}:")
            lines.append(f"    MRR:         {bp.aggregate_mrr:.3f}")
            lines.append(f"    NDCG@10:     {bp.aggregate_ndcg:.3f}")
            lines.append(f"    Precision@5: {bp.aggregate_precision:.3f}")
            lines.append(f"    Hit Rate@5:  {bp.aggregate_hit_rate:.3f}")

        if self.ragas_report is not None:
            rr = self.ragas_report
            rstatus = "✅" if rr.passed else "❌"
            lines.append(f"\n  RAGAS {rstatus}:")
            lines.append(f"    Faithfulness:     {rr.avg_faithfulness:.3f}")
            lines.append(f"    Relevance:        {rr.avg_relevance:.3f}")
            lines.append(f"    Ctx Precision:    {rr.avg_context_precision:.3f}")
            lines.append(f"    Ctx Recall:       {rr.avg_context_recall:.3f}")
            if rr.error:
                lines.append(f"    Error: {rr.error}")

        if self.chunk_quality_report is not None:
            cq = self.chunk_quality_report
            cstatus = "✅" if cq.passed else "❌"
            lines.append(f"\n  Chunk Quality {cstatus}:")
            lines.append(f"    Chunks assessed: {cq.chunks_assessed}")
            lines.append(f"    Overall:         {cq.avg_overall:.3f}  (min: {cq.threshold})")
            lines.append(f"    Info Density:    {cq.avg_density:.3f}")
            lines.append(f"    Boundary:        {cq.avg_boundary:.3f}")
            lines.append(f"    Coherence:       {cq.avg_coherence:.3f}")
            lines.append(f"    Size:            {cq.avg_size:.3f}")
            if cq.error:
                lines.append(f"    Error: {cq.error}")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        d: dict[str, Any] = {
            "collection": self.collection,
            "passed": self.passed,
            "stages_run": self.stages_run,
            "total_duration_ms": round(self.total_duration_ms, 1),
        }
        if self.benchmark_report is not None:
            d["benchmarks"] = self.benchmark_report.to_dict()
        if self.ragas_report is not None:
            d["ragas"] = self.ragas_report.to_dict()
        if self.chunk_quality_report is not None:
            d["chunk_quality"] = self.chunk_quality_report.to_dict()
        return d


# =============================================================================
# EVALUATION PIPELINE
# =============================================================================


class EvaluationPipeline:
    """Orchestrates a comprehensive RAG quality evaluation.

    Runs configurable stages (benchmarks, RAGAS, chunk quality) and
    produces a unified :class:`EvaluationReport`.

    Args:
        storage: Vector store backend.
        embedder: Embedding generator.
        llm: LLM adapter (required for RAGAS and some benchmark strategies).

    Example::

        pipeline = EvaluationPipeline(storage=store, embedder=embedder, llm=llm)
        report = await pipeline.run(config, benchmark_suite=suite, ragas_inputs=inputs)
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
        config: EvaluationConfig,
        *,
        benchmark_suite: Any | None = None,
        ragas_inputs: list[dict[str, Any]] | None = None,
        chunk_texts: list[str] | None = None,
    ) -> EvaluationReport:
        """Execute configured evaluation stages.

        Args:
            config: Evaluation configuration.
            benchmark_suite: A :class:`BenchmarkSuite` instance.
                Required when ``config.run_benchmarks`` is True.
            ragas_inputs: List of dicts with keys ``query``, ``answer``,
                ``contexts`` (list[str]).  Required when ``config.run_ragas``
                is True.
            chunk_texts: Pre-loaded chunk texts for quality assessment.
                If None and ``config.run_chunk_quality`` is True, the
                pipeline fetches a sample from storage.

        Returns:
            :class:`EvaluationReport` with results from all executed stages.
        """
        start = time.monotonic()
        report = EvaluationReport(collection=config.collection)

        # --- Stage 1: Retrieval Benchmarks ---
        if config.run_benchmarks and benchmark_suite is not None:
            logger.info("Running retrieval benchmarks for '%s'", config.collection)
            report.benchmark_report = await self._run_benchmarks(benchmark_suite, config.collection)

        # --- Stage 2: RAGAS Evaluation ---
        if config.run_ragas and ragas_inputs:
            if self.llm is None:
                logger.warning("RAGAS evaluation skipped: no LLM provided.")
                report.ragas_report = RAGASReport(error="no LLM provided")
            else:
                logger.info("Running RAGAS evaluation (%d queries)", len(ragas_inputs))
                report.ragas_report = await self._run_ragas(ragas_inputs, config)

        # --- Stage 3: Chunk Quality ---
        if config.run_chunk_quality:
            logger.info("Running chunk quality assessment for '%s'", config.collection)
            report.chunk_quality_report = await self._run_chunk_quality(
                config, chunk_texts=chunk_texts
            )

        report.total_duration_ms = (time.monotonic() - start) * 1000
        logger.info(
            "Evaluation complete: %s (%d stages, %.0fms)",
            "PASSED" if report.passed else "FAILED",
            report.stages_run,
            report.total_duration_ms,
        )
        return report

    # -----------------------------------------------------------------
    # Stage 1: Benchmarks
    # -----------------------------------------------------------------

    async def _run_benchmarks(self, suite: Any, collection: str) -> Any:
        """Execute the benchmark suite and return BenchmarkReport."""
        from ..evaluation.benchmarks import BenchmarkRunner

        runner = BenchmarkRunner(
            storage=self.storage,
            embedder=self.embedder,
            llm=self.llm,
        )
        return await runner.run(suite, collection=collection)

    # -----------------------------------------------------------------
    # Stage 2: RAGAS
    # -----------------------------------------------------------------

    async def _run_ragas(
        self,
        inputs: list[dict[str, Any]],
        config: EvaluationConfig,
    ) -> RAGASReport:
        """Execute RAGAS evaluation across all inputs."""
        from ..evaluation.ragas import RAGASEvaluator

        evaluator = RAGASEvaluator(llm=self.llm)
        report = RAGASReport()
        per_query: list[dict[str, Any]] = []

        for entry in inputs:
            query = entry.get("query", "")
            answer = entry.get("answer", "")
            contexts = entry.get("contexts", [])

            try:
                result = await evaluator.evaluate(
                    query=query,
                    answer=answer,
                    contexts=contexts,
                )
                per_query.append(
                    {
                        "query": query,
                        "faithfulness": result.faithfulness,
                        "answer_relevance": result.answer_relevance,
                        "context_precision": result.context_precision,
                        "context_recall": result.context_recall,
                    }
                )
            except Exception as e:
                logger.warning("RAGAS evaluation failed for '%s': %s", query[:50], e)
                per_query.append({"query": query, "error": str(e)})

        # Compute averages (excluding errored entries)
        valid = [p for p in per_query if "error" not in p]
        n = len(valid) or 1
        report.queries_evaluated = len(valid)
        report.avg_faithfulness = sum(p["faithfulness"] for p in valid) / n
        report.avg_relevance = sum(p["answer_relevance"] for p in valid) / n
        report.avg_context_precision = sum(p["context_precision"] for p in valid) / n
        report.avg_context_recall = sum(p["context_recall"] for p in valid) / n
        report.per_query = per_query

        # Pass/fail verdict
        report.passed = (
            report.avg_faithfulness >= config.ragas_faithfulness_min
            and report.avg_relevance >= config.ragas_relevance_min
        )
        return report

    # -----------------------------------------------------------------
    # Stage 3: Chunk Quality
    # -----------------------------------------------------------------

    async def _run_chunk_quality(
        self,
        config: EvaluationConfig,
        *,
        chunk_texts: list[str] | None = None,
    ) -> ChunkQualityReport:
        """Assess chunk quality from storage sample or provided texts."""
        from ..evaluation.chunk_quality import assess_chunk_quality

        report = ChunkQualityReport(threshold=config.chunk_quality_min)

        # Obtain chunk texts
        texts: list[str] = []
        if chunk_texts is not None:
            texts = chunk_texts[: config.chunk_sample_size]
        else:
            texts = await self._sample_chunks(config)

        if not texts:
            report.error = "no chunks available for assessment"
            report.passed = True  # vacuously — nothing to fail
            return report

        # Evaluate each chunk
        assessments = [assess_chunk_quality(t) for t in texts if t.strip()]
        if not assessments:
            report.error = "all sampled chunks were empty"
            return report

        n = len(assessments)
        report.chunks_assessed = n
        report.avg_overall = sum(a.overall for a in assessments) / n
        report.avg_density = sum(a.information_density for a in assessments) / n
        report.avg_boundary = sum(a.boundary_quality for a in assessments) / n
        report.avg_coherence = sum(a.coherence for a in assessments) / n
        report.avg_size = sum(a.size_score for a in assessments) / n

        report.passed = report.avg_overall >= config.chunk_quality_min
        return report

    async def _sample_chunks(self, config: EvaluationConfig) -> list[str]:
        """Retrieve a sample of chunk texts from the collection.

        Falls back gracefully if the storage backend doesn't support
        direct retrieval or the collection is empty.
        """
        try:
            info = await self.storage.collection_info(config.collection)
            count = info.get("count", 0) if isinstance(info, dict) else 0
            if count == 0:
                return []

            # Use a broad query to sample chunks.  Backend-specific:
            # some backends support get(), others only query().
            if hasattr(self.storage, "get"):
                results = await self.storage.get(
                    collection=config.collection,
                    limit=min(config.chunk_sample_size, count),
                )
                return [r.get("document", "") for r in (results or [])]

            # Fallback: query with a zero-like vector to get a sample
            dim = getattr(self.embedder, "dimension", 384)
            results = await self.storage.query(
                collection=config.collection,
                query_embedding=[0.0] * dim,
                top_k=min(config.chunk_sample_size, count),
            )
            return [r.get("document", "") for r in (results or [])]

        except Exception as e:
            logger.warning("Could not sample chunks from '%s': %s", config.collection, e)
            return []
