# semantiscan/adapters/__init__.py
"""
Adapter layer bridging semantiscan protocols to concrete backends.

Public adapters (always available):
    standalone.py — Test doubles with no provider-service dependencies.
        InMemoryVectorStore    — In-memory vector store (reference impl).
        SimpleEmbedder         — Deterministic hash-based embeddings.
        SimpleTokenizer        — Thin facade over llmcore token estimation.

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
from pathlib import Path

logger = logging.getLogger(__name__)

# =========================================================================
# Standalone adapters — always available without provider services
# =========================================================================
from .standalone import InMemoryVectorStore, SimpleEmbedder, SimpleTokenizer  # noqa: E402

__all__: list[str] = [
    "InMemoryVectorStore",
    "SimpleEmbedder",
    "SimpleTokenizer",
    "open_local_chroma",
]

# =========================================================================
# llmcore adapters — available when llmcore is installed
# =========================================================================

try:
    from .llmcore_adapter import (  # noqa: F401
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
        "llmcore not installed; LLMCore* adapters unavailable. Install namandu-llmcore for production use."
    )

# =========================================================================
# Direct backend adapters — available when their deps are installed
# Not in __all__ by default (prefixed with _), but importable on demand:
#
#   from semantiscan.adapters._chromadb_store import ChromaDBVectorStore
#   from semantiscan.adapters._pgvector_store import PgVectorStore
# =========================================================================


def open_local_chroma(directory: str | Path):
    """Open an existing local Chroma store through the protocol adapter."""
    import chromadb
    from chromadb.config import Settings

    from ._chromadb_store import ChromaDBVectorStore

    directory = Path(directory).resolve(strict=True)
    if not (directory / "chroma.sqlite3").is_file():
        raise ValueError("Expected an existing persistent Chroma store")
    client = chromadb.PersistentClient(
        path=str(directory), settings=Settings(anonymized_telemetry=False)
    )
    return ChromaDBVectorStore(client=client)
