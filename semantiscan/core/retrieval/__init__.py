# semantiscan/core/retrieval/__init__.py
"""
Core retrieval engine (Phase 5 implementation).

This is the more feature-complete retrieval stack used by
``QueryPipeline``.  See also ``semantiscan.retrieval`` for the
Phase 1 stack used by ``api.retrieve()``.

Re-exports:
    Retriever, RerankerBase, CrossEncoderReranker, LLMReranker,
    ScoreNormalizationReranker
"""

from .reranker import (
    CrossEncoderReranker,
    LLMReranker,
    RerankerBase,
    ScoreNormalizationReranker,
)
from .retriever import Retriever

__all__ = [
    "Retriever",
    "RerankerBase",
    "CrossEncoderReranker",
    "LLMReranker",
    "ScoreNormalizationReranker",
]
