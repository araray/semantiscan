# semantiscan/pipelines/__init__.py
"""
Semantiscan Pipeline Modules.

This package contains the high-level pipeline orchestrators for:
- Ingestion: Processing and embedding code repositories
- Query: RAG-based code search and question answering
"""

from semantiscan.pipelines.query import QueryPipeline
from semantiscan.pipelines.ingest import IngestionPipeline

__all__ = [
    "QueryPipeline",
    "IngestionPipeline",
]
