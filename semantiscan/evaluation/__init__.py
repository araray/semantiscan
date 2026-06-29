# semantiscan/evaluation/__init__.py
"""
Evaluation framework for RAG quality assessment.

Provides three complementary evaluation tools:

- **IR Metrics** (:mod:`~semantiscan.evaluation.metrics`):
  Standard information retrieval metrics (P@K, R@K, MRR, NDCG, F1@K,
  Average Precision, Hit Rate@K).  Pure functions, no external deps.

- **RAGAS Evaluator** (:mod:`~semantiscan.evaluation.ragas`):
  Reference-free RAG quality assessment using LLM-as-judge.  Measures
  context precision, context recall, faithfulness, and answer relevance.

- **Chunk Quality** (:mod:`~semantiscan.evaluation.chunk_quality`):
  Heuristic chunk quality scoring along four dimensions: information
  density, boundary quality, coherence, and size appropriateness.

Usage::

    from semantiscan.evaluation import (
        precision_at_k, ndcg_at_k,       # IR metrics
        RAGASEvaluator,                   # LLM-based evaluation
        assess_chunk_quality,             # Chunk heuristics
    )

References:
    - SEMANTISCAN_SPECIFICATION.md §54–57 (Quality & Evaluation)
    - SEMANTISCAN_SPECIFICATION.md §72 (Phase 6: Evaluation)
"""

from __future__ import annotations

# ── Benchmarks ──────────────────────────────────────────────────────
from .benchmarks import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkSuite,
    CaseResult,
    QualityThresholds,
)

# ── Chunk Quality ──────────────────────────────────────────────────
from .chunk_quality import (
    ChunkQualityResult,
    assess_boundary_quality,
    assess_chunk_quality,
    assess_coherence,
    assess_information_density,
    assess_size_appropriateness,
)
from .kg_synthetic import KGBenchmarkGenerationConfig, generate_kg_benchmark_suite

# ── IR Metrics ──────────────────────────────────────────────────────
from .metrics import (
    average_precision,
    f1_at_k,
    hit_rate_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# ── RAGAS Evaluator ────────────────────────────────────────────────
from .ragas import RAGASEvaluator, RAGASResult

__all__ = [
    # Benchmarks
    "BenchmarkCase",
    "BenchmarkSuite",
    "BenchmarkRunner",
    "BenchmarkReport",
    "CaseResult",
    "QualityThresholds",
    "KGBenchmarkGenerationConfig",
    "generate_kg_benchmark_suite",
    # IR metrics
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "average_precision",
    "hit_rate_at_k",
    # RAGAS
    "RAGASResult",
    "RAGASEvaluator",
    # Chunk quality
    "ChunkQualityResult",
    "assess_chunk_quality",
    "assess_information_density",
    "assess_boundary_quality",
    "assess_coherence",
    "assess_size_appropriateness",
]
