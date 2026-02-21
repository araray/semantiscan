# semantiscan/pipelines/__init__.py
"""
Semantiscan Pipeline Modules.

This package contains the high-level pipeline orchestrators for:
- Ingestion: Processing and embedding code repositories
- Query: RAG-based code search and question answering
- Evaluate: Comprehensive RAG quality assessment
"""

from semantiscan.pipelines.evaluate import (
    ChunkQualityReport,
    EvaluationConfig,
    EvaluationPipeline,
    EvaluationReport,
    RAGASReport,
)
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.pipelines.query import QueryPipeline

__all__ = [
    "QueryPipeline",
    "IngestionPipeline",
    "EvaluationPipeline",
    "EvaluationConfig",
    "EvaluationReport",
    "ChunkQualityReport",
    "RAGASReport",
]
