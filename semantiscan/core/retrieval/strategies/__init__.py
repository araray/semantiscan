# semantiscan/core/retrieval/strategies/__init__.py
"""
Retrieval strategies for Phase 5.

This module provides various retrieval strategies:
- DenseRetriever: Pure vector similarity search
- SparseRetriever: BM25-based keyword search
- HybridRetriever: Dense + Sparse fusion with RRF
- HyDERetriever: Hypothetical Document Embeddings
- MultiQueryRetriever: Query expansion with multiple variations

Usage:
    from semantiscan.core.retrieval.strategies import HyDERetriever

    retriever = HyDERetriever(config, embedding, llm, storage)
    results = await retriever.retrieve(query, collection, top_k=10)
"""

from .dense import DenseRetriever
from .hybrid import HybridRetriever
from .hyde import HyDERetriever, MultiQueryRetriever
from .sparse import SparseRetriever

__all__ = [
    "DenseRetriever",
    "SparseRetriever",
    "HybridRetriever",
    "HyDERetriever",
    "MultiQueryRetriever",
]
