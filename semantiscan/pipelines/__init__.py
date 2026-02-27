# semantiscan/pipelines/__init__.py
"""
Semantiscan Pipeline Modules.

This package contains the high-level pipeline orchestrators for:
- Query: RAG-based code search and question answering
- Evaluate: Comprehensive RAG quality assessment

.. deprecated:: 0.34.0
   ``IngestionPipeline`` is deprecated.  Use :func:`semantiscan.api.index_codebase`
   instead.  The class remains importable from ``semantiscan.pipelines.ingest``
   (with a deprecation warning) and will be removed in v0.36.0.
"""

from semantiscan.pipelines.evaluate import (
    ChunkQualityReport,
    EvaluationConfig,
    EvaluationPipeline,
    EvaluationReport,
    RAGASReport,
)
from semantiscan.pipelines.query import QueryPipeline

__all__ = [
    "QueryPipeline",
    "EvaluationPipeline",
    "EvaluationConfig",
    "EvaluationReport",
    "ChunkQualityReport",
    "RAGASReport",
]
