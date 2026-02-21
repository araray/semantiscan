# tests/unit/test_pipelines/test_evaluate.py

"""
Unit tests for :mod:`semantiscan.pipelines.evaluate`.

Tests the evaluation pipeline orchestrator — verifying correct wiring
of benchmark, RAGAS, and chunk quality stages, report aggregation,
pass/fail logic, and error handling.

References:
    - SEMANTISCAN_SPECIFICATION.md §54–57 (Quality & Evaluation)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from semantiscan.pipelines.evaluate import (
    ChunkQualityReport,
    EvaluationConfig,
    EvaluationPipeline,
    EvaluationReport,
    RAGASReport,
)

# ─── Mock Components ─────────────────────────────────────────────────


class _MockEmbedder:
    """Minimal embedder that returns fixed-dimension vectors."""

    dimension: int = 4

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4]] * len(texts)


class _MockStorage:
    """Mock storage with configurable collection_info and query results."""

    def __init__(
        self,
        *,
        info: dict[str, Any] | None = None,
        query_results: list[dict[str, Any]] | None = None,
    ) -> None:
        self._info = info or {"count": 0}
        self._query_results = query_results or []

    async def collection_info(self, name: str) -> dict[str, Any]:
        return self._info

    async def query(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict | None = None,
    ) -> list[dict[str, Any]]:
        return self._query_results[:top_k]


class _MockLLM:
    """Mock LLM that returns canned judge responses."""

    def __init__(self, response: str = '{"result": []}') -> None:
        self._response = response

    async def chat(
        self,
        message: str,
        *,
        system: str | None = None,
        enable_rag: bool = False,
        **kwargs: Any,
    ) -> str:
        return self._response


# Minimal mock BenchmarkReport to avoid importing the real one
@dataclass
class _MockBenchmarkReport:
    passed: bool = True
    aggregate_mrr: float = 0.8
    aggregate_ndcg: float = 0.7
    aggregate_precision: float = 0.6
    aggregate_hit_rate: float = 0.9
    aggregate_recall: float = 0.5
    case_count: int = 3
    total_duration_ms: float = 100.0
    failed_thresholds: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "aggregate_mrr": self.aggregate_mrr}


# =============================================================================
# EvaluationConfig Tests
# =============================================================================


class TestEvaluationConfig:
    """Test EvaluationConfig defaults and immutability."""

    def test_defaults(self):
        cfg = EvaluationConfig()
        assert cfg.collection == "default"
        assert cfg.run_benchmarks is True
        assert cfg.run_ragas is True
        assert cfg.run_chunk_quality is True
        assert cfg.chunk_sample_size == 50
        assert cfg.chunk_quality_min == 0.4

    def test_custom_values(self):
        cfg = EvaluationConfig(
            collection="my-proj",
            run_ragas=False,
            chunk_quality_min=0.7,
        )
        assert cfg.collection == "my-proj"
        assert cfg.run_ragas is False
        assert cfg.chunk_quality_min == 0.7

    def test_frozen(self):
        cfg = EvaluationConfig()
        with pytest.raises(AttributeError):
            cfg.collection = "other"  # type: ignore[misc]


# =============================================================================
# Report Tests
# =============================================================================


class TestChunkQualityReport:
    """Test ChunkQualityReport dataclass."""

    def test_defaults(self):
        r = ChunkQualityReport()
        assert r.chunks_assessed == 0
        assert r.passed is True
        assert r.error is None

    def test_to_dict(self):
        r = ChunkQualityReport(chunks_assessed=10, avg_overall=0.65, threshold=0.5)
        d = r.to_dict()
        assert d["chunks_assessed"] == 10
        assert d["avg_overall"] == 0.65
        assert d["threshold"] == 0.5
        assert "error" not in d

    def test_to_dict_with_error(self):
        r = ChunkQualityReport(error="storage unavailable")
        d = r.to_dict()
        assert d["error"] == "storage unavailable"


class TestRAGASReport:
    """Test RAGASReport dataclass."""

    def test_defaults(self):
        r = RAGASReport()
        assert r.queries_evaluated == 0
        assert r.passed is True
        assert r.per_query == []

    def test_to_dict(self):
        r = RAGASReport(queries_evaluated=3, avg_faithfulness=0.8, avg_relevance=0.7)
        d = r.to_dict()
        assert d["queries_evaluated"] == 3
        assert d["avg_faithfulness"] == 0.8
        assert "per_query" not in d  # empty list omitted


class TestEvaluationReport:
    """Test the unified EvaluationReport."""

    def test_no_stages_vacuously_passed(self):
        r = EvaluationReport(collection="test")
        assert r.passed is True
        assert r.stages_run == 0

    def test_all_stages_pass(self):
        r = EvaluationReport(
            collection="test",
            benchmark_report=_MockBenchmarkReport(passed=True),
            ragas_report=RAGASReport(passed=True),
            chunk_quality_report=ChunkQualityReport(passed=True),
        )
        assert r.passed is True
        assert r.stages_run == 3

    def test_benchmark_fails_cascades(self):
        r = EvaluationReport(
            collection="test",
            benchmark_report=_MockBenchmarkReport(passed=False),
            ragas_report=RAGASReport(passed=True),
        )
        assert r.passed is False

    def test_ragas_fails_cascades(self):
        r = EvaluationReport(
            collection="test",
            ragas_report=RAGASReport(passed=False),
        )
        assert r.passed is False

    def test_chunk_quality_fails_cascades(self):
        r = EvaluationReport(
            collection="test",
            chunk_quality_report=ChunkQualityReport(passed=False),
        )
        assert r.passed is False

    def test_summary_contains_status(self):
        r = EvaluationReport(collection="my-proj")
        s = r.summary()
        assert "my-proj" in s
        assert "PASSED" in s

    def test_summary_failed(self):
        r = EvaluationReport(
            collection="x",
            ragas_report=RAGASReport(passed=False, avg_faithfulness=0.1),
        )
        s = r.summary()
        assert "FAILED" in s
        assert "Faithfulness" in s

    def test_to_dict(self):
        r = EvaluationReport(
            collection="proj",
            ragas_report=RAGASReport(passed=True, queries_evaluated=2),
            total_duration_ms=123.456,
        )
        d = r.to_dict()
        assert d["collection"] == "proj"
        assert d["passed"] is True
        assert d["stages_run"] == 1
        assert d["total_duration_ms"] == 123.5
        assert "ragas" in d
        assert "benchmarks" not in d

    def test_summary_with_all_stages(self):
        r = EvaluationReport(
            collection="full",
            benchmark_report=_MockBenchmarkReport(passed=True),
            ragas_report=RAGASReport(passed=True, avg_faithfulness=0.9, avg_relevance=0.85),
            chunk_quality_report=ChunkQualityReport(
                passed=True, chunks_assessed=50, avg_overall=0.72
            ),
        )
        s = r.summary()
        assert "Benchmarks" in s
        assert "RAGAS" in s
        assert "Chunk Quality" in s
        assert "3" in s  # stages_run

    def test_summary_shows_chunk_error(self):
        r = EvaluationReport(
            collection="err",
            chunk_quality_report=ChunkQualityReport(error="storage unreachable"),
        )
        s = r.summary()
        assert "storage unreachable" in s

    def test_summary_shows_ragas_error(self):
        r = EvaluationReport(
            collection="err",
            ragas_report=RAGASReport(error="no LLM"),
        )
        s = r.summary()
        assert "no LLM" in s


# =============================================================================
# Pipeline Execution Tests
# =============================================================================


class TestEvaluationPipelineChunkQuality:
    """Test the chunk quality stage of the pipeline."""

    @pytest.mark.asyncio
    async def test_with_provided_texts(self):
        """Chunk quality runs on provided texts without storage access."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=False,
            run_chunk_quality=True,
            chunk_quality_min=0.1,
        )
        texts = [
            "def hello():\n    '''Say hello.'''\n    print('hello world')\n",
            "class UserService:\n    '''Manages user operations.'''\n    def get(self, id): ...\n",
        ]
        report = await pipeline.run(config, chunk_texts=texts)
        assert report.chunk_quality_report is not None
        assert report.chunk_quality_report.chunks_assessed == 2
        assert report.chunk_quality_report.avg_overall > 0
        assert report.stages_run == 1

    @pytest.mark.asyncio
    async def test_empty_texts(self):
        """Empty chunk texts produces a report with error."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=False,
            run_chunk_quality=True,
        )
        report = await pipeline.run(config, chunk_texts=[])
        cq = report.chunk_quality_report
        assert cq is not None
        assert cq.chunks_assessed == 0
        assert cq.error is not None

    @pytest.mark.asyncio
    async def test_chunk_quality_threshold_pass(self):
        """Chunks above threshold produce passed=True."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=False,
            chunk_quality_min=0.0,  # Very low threshold
        )
        texts = ["def f(x):\n    return x * 2\n"]
        report = await pipeline.run(config, chunk_texts=texts)
        assert report.chunk_quality_report is not None
        assert report.chunk_quality_report.passed is True
        assert report.passed is True

    @pytest.mark.asyncio
    async def test_chunk_quality_threshold_fail(self):
        """Chunks below threshold produce passed=False."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=False,
            chunk_quality_min=0.999,  # Impossibly high threshold
        )
        texts = ["x = 1\n"]
        report = await pipeline.run(config, chunk_texts=texts)
        assert report.chunk_quality_report is not None
        assert report.chunk_quality_report.passed is False
        assert report.passed is False

    @pytest.mark.asyncio
    async def test_storage_sample_fallback(self):
        """When no texts are provided, pipeline samples from storage."""
        store = _MockStorage(
            info={"count": 2},
            query_results=[
                {"document": "def foo(): pass\n"},
                {"document": "class Bar: ...\n"},
            ],
        )
        pipeline = EvaluationPipeline(storage=store, embedder=_MockEmbedder())
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=False,
            chunk_quality_min=0.0,
        )
        report = await pipeline.run(config)
        cq = report.chunk_quality_report
        assert cq is not None
        assert cq.chunks_assessed == 2


class TestEvaluationPipelineRAGAS:
    """Test the RAGAS stage of the pipeline."""

    @pytest.mark.asyncio
    async def test_ragas_skipped_without_llm(self):
        """RAGAS skips gracefully when no LLM is provided."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
            llm=None,
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=True,
            run_chunk_quality=False,
        )
        inputs = [{"query": "test?", "answer": "yes", "contexts": ["ctx"]}]
        report = await pipeline.run(config, ragas_inputs=inputs)
        assert report.ragas_report is not None
        assert report.ragas_report.error == "no LLM provided"

    @pytest.mark.asyncio
    async def test_ragas_skipped_without_inputs(self):
        """RAGAS doesn't run when no inputs are provided."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
            llm=_MockLLM(),
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=True,
            run_chunk_quality=False,
        )
        report = await pipeline.run(config, ragas_inputs=None)
        assert report.ragas_report is None
        assert report.stages_run == 0


class TestEvaluationPipelineOrchestration:
    """Test overall pipeline orchestration and timing."""

    @pytest.mark.asyncio
    async def test_no_stages_configured(self):
        """Pipeline runs zero stages when all disabled."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=False,
            run_chunk_quality=False,
        )
        report = await pipeline.run(config)
        assert report.stages_run == 0
        assert report.passed is True  # vacuously true
        assert report.total_duration_ms >= 0

    @pytest.mark.asyncio
    async def test_duration_tracked(self):
        """Pipeline records total duration."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
        )
        config = EvaluationConfig(
            run_benchmarks=False,
            run_ragas=False,
            run_chunk_quality=True,
        )
        report = await pipeline.run(config, chunk_texts=["def f(): pass\n"])
        assert report.total_duration_ms > 0

    @pytest.mark.asyncio
    async def test_collection_in_report(self):
        """Report includes the target collection name."""
        pipeline = EvaluationPipeline(
            storage=_MockStorage(),
            embedder=_MockEmbedder(),
        )
        config = EvaluationConfig(
            collection="my-project",
            run_benchmarks=False,
            run_ragas=False,
            run_chunk_quality=False,
        )
        report = await pipeline.run(config)
        assert report.collection == "my-project"


class TestEvaluationPipelinePackageImports:
    """Test that EvaluationPipeline is importable from the package."""

    def test_import_from_pipelines(self):
        from semantiscan.pipelines import (
            ChunkQualityReport,
            EvaluationConfig,
            EvaluationPipeline,
            EvaluationReport,
            RAGASReport,
        )

        assert EvaluationPipeline is not None
        assert EvaluationConfig is not None
        assert EvaluationReport is not None
        assert ChunkQualityReport is not None
        assert RAGASReport is not None
