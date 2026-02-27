# semantiscan/core/llm/__init__.py
"""
Core LLM utilities for semantiscan.

This package provides semantiscan-specific LLM utilities that operate
on top of the adapter layer (``semantiscan.adapters.llmcore_adapter``
and ``semantiscan.adapters.llm``).

Modules:
    commentator
        LLM-powered code enrichment: commit analysis and chunk
        annotation.  See :mod:`semantiscan.core.llm.commentator`.

If you need raw LLM access, use the adapter layer::

    from semantiscan.adapters.llm import LLMAdapterProtocol

References:
    - SEMANTISCAN_SPECIFICATION.md §49–51 (llmcore Integration)
    - semantiscan_feature_revival_plan.md §3 (Phase 3)
"""

from .commentator import (
    ChunkAnnotationResult,
    ChunkAnnotator,
    CommentatorStats,
    CommitAnalysisResult,
    CommitAnalyzer,
)

__all__ = [
    "CommitAnalyzer",
    "CommitAnalysisResult",
    "ChunkAnnotator",
    "ChunkAnnotationResult",
    "CommentatorStats",
]
