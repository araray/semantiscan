# semantiscan/adapters/__init__.py
"""
Adapter layer bridging semantiscan protocols to concrete backends.

Public adapters (always available):
    standalone.py — Test doubles with no external dependencies.
        InMemoryVectorStore    — In-memory vector store (reference impl).
        SimpleEmbedder         — Deterministic hash-based embeddings.
        SimpleTokenizer        — Word-count token estimator.

Public adapters (require llmcore):
    llmcore_adapter.py — Production bridge to llmcore's async API.
        LLMCoreEmbedderAdapter      — wraps llmcore embedding manager
        LLMCoreVectorStoreAdapter   — wraps llmcore storage manager
        LLMCoreLLMAdapter           — wraps llmcore.chat()
        LLMCoreTokenizerAdapter     — wraps llmcore token counting
        create_adapters_from_llmcore — factory returning all four

Internal adapters (prefixed with ``_``, optional deps):
    _chromadb_store.py — Direct ChromaDB adapter (requires chromadb).
    _pgvector_store.py — Direct pgvector adapter (requires asyncpg).

These are used primarily for backend parity testing and standalone
deployments that bypass llmcore.
"""

from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger(__name__)

# =========================================================================
# Standalone adapters — always available (pure Python, no deps)
# =========================================================================
from .standalone import InMemoryVectorStore, SimpleEmbedder, SimpleTokenizer

__all__: list[str] = [
    "InMemoryVectorStore",
    "SimpleEmbedder",
    "SimpleTokenizer",
]

# =========================================================================
# llmcore adapters — available when llmcore is installed
# =========================================================================

try:
    from .llmcore_adapter import (
        LLMCoreEmbedderAdapter,
        LLMCoreLLMAdapter,
        LLMCoreTokenizerAdapter,
        LLMCoreVectorStoreAdapter,
        create_adapters_from_llmcore,
    )

    __all__.extend(
        [
            "LLMCoreEmbedderAdapter",
            "LLMCoreVectorStoreAdapter",
            "LLMCoreLLMAdapter",
            "LLMCoreTokenizerAdapter",
            "create_adapters_from_llmcore",
        ]
    )
except ImportError:
    logger.debug(
        "llmcore not installed; LLMCore* adapters unavailable. Install llmcore for production use."
    )

# =========================================================================
# Direct backend adapters — available when their deps are installed
# Not in __all__ by default (prefixed with _), but importable on demand:
#
#   from semantiscan.adapters._chromadb_store import ChromaDBVectorStore
#   from semantiscan.adapters._pgvector_store import PgVectorStore
# =========================================================================
