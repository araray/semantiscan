# semantiscan/core/retrieval/__init__.py
"""
**DEPRECATED** — Use :mod:`semantiscan.retrieval` and
:func:`semantiscan.api.retrieve` instead.

Core retrieval engine (Phase 5 implementation).
This module will be removed in **v1.0**.

This is the more feature-complete retrieval stack used by
``QueryPipeline``.  See also ``semantiscan.retrieval`` for the
Phase 1 stack used by ``api.retrieve()``.

Re-exports:
    Retriever, RerankerBase, CrossEncoderReranker, LLMReranker,
    ScoreNormalizationReranker
"""

import warnings as _warnings

_warnings.warn(
    "semantiscan.core.retrieval is deprecated; "
    "use semantiscan.retrieval and semantiscan.api.retrieve() instead. "
    "This module will be removed in v1.0.",
    DeprecationWarning,
    stacklevel=2,
)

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
