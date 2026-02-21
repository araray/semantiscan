# tests/unit/test_embedding_model_fallback.py
"""
Tests for embedding model display fallback in LLMCoreVectorStoreAdapter.

When the pgvector collection was created without recording the embedding
model name, the adapter should fall back to reading the current embedding
model from the llmcore configuration so that ``index status`` can
display it.

References:
    - Audit report v0.26.0: "Embedding model display" section
    - semantiscan/adapters/llmcore_adapter.py
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest

from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter
from semantiscan.api import collection_info

# =============================================================================
# HELPER: Mock LLMCore instance
# =============================================================================


def _make_llmcore_mock(
    *,
    collection_info_dict: dict[str, Any],
    default_embedding_model: str | None = None,
) -> MagicMock:
    """Create a mock llmcore instance with controllable collection_info response.

    Args:
        collection_info_dict: Dict to return from get_rag_collection_info.
        default_embedding_model: Value for llmcore.default_embedding_model config.
    """
    mock = MagicMock()

    # Storage manager with vector_storage
    mock._storage_manager = MagicMock()
    mock._storage_manager.vector_storage = MagicMock()

    # get_rag_collection_info
    mock.get_rag_collection_info = AsyncMock(return_value=collection_info_dict)

    # Config object
    config = MagicMock()

    def _config_get(key: str, default=None):
        if key == "llmcore.default_embedding_model":
            return default_embedding_model
        return default

    config.get = _config_get
    mock.config = config

    return mock


# =============================================================================
# TESTS
# =============================================================================


class TestEmbeddingModelConfigFallback:
    """Adapter supplements embedding model from config when DB lacks it."""

    @pytest.mark.asyncio
    async def test_db_has_model_info_uses_db_value(self):
        """When DB stores embedding model, use the DB value (no override)."""
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "proj",
                "count": 100,
                "embedding_model": "text-embedding-3-small",
                "embedding_model_provider": "openai",
                "embedding_dimension": 1536,
                "backend": "pgvector",
                "metadata": {},
            },
            default_embedding_model="openai:text-embedding-3-large",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("proj")
        # DB value should be used, NOT the config value
        assert info["embedding_model"] == "text-embedding-3-small"
        assert info["embedding_model_provider"] == "openai"

    @pytest.mark.asyncio
    async def test_db_missing_model_falls_back_to_config_openai(self):
        """When DB has no embedding model, fall back to config (OpenAI format)."""
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "proj",
                "count": 100,
                "embedding_dimension": 1536,
                "backend": "pgvector",
                "metadata": {},
                # No embedding_model or embedding_model_provider
            },
            default_embedding_model="openai:text-embedding-3-small",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("proj")
        assert info["embedding_model"] == "text-embedding-3-small"
        assert info["embedding_model_provider"] == "openai"

    @pytest.mark.asyncio
    async def test_db_missing_model_falls_back_to_config_st(self):
        """Sentence-transformer model (no prefix) is inferred correctly."""
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "proj",
                "count": 50,
                "backend": "pgvector",
                "metadata": {},
            },
            default_embedding_model="all-MiniLM-L6-v2",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("proj")
        assert info["embedding_model"] == "all-MiniLM-L6-v2"
        assert info["embedding_model_provider"] == "sentence-transformers"

    @pytest.mark.asyncio
    async def test_db_missing_model_no_config_leaves_none(self):
        """When both DB and config have no model info, field stays absent."""
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "proj",
                "count": 0,
                "backend": "pgvector",
                "metadata": {},
            },
            default_embedding_model=None,
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("proj")
        assert info.get("embedding_model") is None

    @pytest.mark.asyncio
    async def test_db_has_empty_string_model_falls_back(self):
        """Empty string in DB for embedding_model triggers fallback."""
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "proj",
                "count": 10,
                "embedding_model": "",  # empty string is falsy
                "backend": "pgvector",
                "metadata": {},
            },
            default_embedding_model="openai:text-embedding-3-small",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("proj")
        assert info["embedding_model"] == "text-embedding-3-small"

    @pytest.mark.asyncio
    async def test_db_has_none_model_value_falls_back(self):
        """Key present with None value (pgvector NULL) triggers fallback.

        Regression test: ``setdefault`` ignores the fallback when the key
        exists, even with a ``None`` value.  Direct assignment is required.
        """
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "all_codebases",
                "count": 1147,
                "embedding_model": None,  # key present, value NULL
                "embedding_model_provider": None,  # key present, value NULL
                "embedding_dimension": 1536,
                "backend": "pgvector",
                "metadata": {},
            },
            default_embedding_model="openai:text-embedding-3-small",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("all_codebases")
        assert info["embedding_model"] == "text-embedding-3-small"
        assert info["embedding_model_provider"] == "openai"

    @pytest.mark.asyncio
    async def test_ollama_provider_format(self):
        """Provider:model format for Ollama."""
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "proj",
                "count": 10,
                "backend": "pgvector",
                "metadata": {},
            },
            default_embedding_model="ollama:nomic-embed-text",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("proj")
        assert info["embedding_model"] == "nomic-embed-text"
        assert info["embedding_model_provider"] == "ollama"

    @pytest.mark.asyncio
    async def test_config_error_is_swallowed(self):
        """If config access raises, gracefully return None for model info."""
        llm = _make_llmcore_mock(
            collection_info_dict={
                "name": "proj",
                "count": 10,
                "backend": "pgvector",
                "metadata": {},
            },
        )
        # Make config.get raise
        llm.config.get = MagicMock(side_effect=AttributeError("no config"))

        adapter = LLMCoreVectorStoreAdapter(llm)
        info = await adapter.collection_info("proj")
        # Should not raise, just have None
        assert info.get("embedding_model") is None


class TestResolveEmbeddingModelFromConfig:
    """Direct tests for _resolve_embedding_model_from_config."""

    def test_colon_format(self):
        llm = _make_llmcore_mock(
            collection_info_dict={},
            default_embedding_model="google:models/embedding-001",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        model, provider = adapter._resolve_embedding_model_from_config()
        assert model == "models/embedding-001"
        assert provider == "google"

    def test_no_colon_implies_st(self):
        llm = _make_llmcore_mock(
            collection_info_dict={},
            default_embedding_model="BAAI/bge-small-en",
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        model, provider = adapter._resolve_embedding_model_from_config()
        assert model == "BAAI/bge-small-en"
        assert provider == "sentence-transformers"

    def test_none_config_returns_none_tuple(self):
        llm = _make_llmcore_mock(
            collection_info_dict={},
            default_embedding_model=None,
        )
        adapter = LLMCoreVectorStoreAdapter(llm)
        model, provider = adapter._resolve_embedding_model_from_config()
        assert model is None
        assert provider is None
