# tests/fixes/test_embedding_adapter_fix.py
# test_embedding_adapter_fix.py
"""
Tests verifying that LLMCoreEmbedderAdapter.embed() correctly forwards
model_override to EmbeddingManager.generate_embeddings().

Validates fix for: model_override silently ignored, causing wrong
embedding provider selection.
"""

import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from semantiscan.adapters.llmcore_adapter import LLMCoreEmbedderAdapter


def _make_llmcore_mock(embedding_return=None):
    """Create a mock LLMCore instance with a mock EmbeddingManager."""
    mock = MagicMock()
    mock._embedding_manager = MagicMock()
    mock._embedding_manager.generate_embeddings = AsyncMock(
        return_value=embedding_return or [[0.1, 0.2, 0.3]]
    )
    return mock


class TestEmbeddingAdapterModelOverride:
    """Verify model_override is forwarded to generate_embeddings."""

    @pytest.mark.asyncio
    async def test_constructor_model_override_forwarded(self):
        """model_override from constructor should be passed as model_identifier."""
        llmcore = _make_llmcore_mock()
        adapter = LLMCoreEmbedderAdapter(llmcore, model_override="openai:text-embedding-3-small")

        await adapter.embed(["hello world"])

        llmcore._embedding_manager.generate_embeddings.assert_called_once_with(
            ["hello world"], model_identifier="openai:text-embedding-3-small"
        )

    @pytest.mark.asyncio
    async def test_call_site_model_overrides_constructor(self):
        """model= at call site should take precedence over constructor model_override."""
        llmcore = _make_llmcore_mock()
        adapter = LLMCoreEmbedderAdapter(llmcore, model_override="openai:text-embedding-3-small")

        await adapter.embed(["hello"], model="openai:text-embedding-3-large")

        llmcore._embedding_manager.generate_embeddings.assert_called_once_with(
            ["hello"], model_identifier="openai:text-embedding-3-large"
        )

    @pytest.mark.asyncio
    async def test_no_override_passes_none(self):
        """Without any override, model_identifier should be None (use llmcore default)."""
        llmcore = _make_llmcore_mock()
        adapter = LLMCoreEmbedderAdapter(llmcore)

        await adapter.embed(["test"])

        llmcore._embedding_manager.generate_embeddings.assert_called_once_with(
            ["test"], model_identifier=None
        )

    @pytest.mark.asyncio
    async def test_dimension_cached_after_embed(self):
        """Dimension should be cached from first successful embed call."""
        llmcore = _make_llmcore_mock(embedding_return=[[0.1, 0.2, 0.3, 0.4, 0.5]])
        adapter = LLMCoreEmbedderAdapter(llmcore)

        await adapter.embed(["test"])

        assert adapter._cached_dimension == 5

    @pytest.mark.asyncio
    async def test_empty_texts_raises(self):
        """Empty text list should raise ValueError before calling llmcore."""
        llmcore = _make_llmcore_mock()
        adapter = LLMCoreEmbedderAdapter(llmcore)

        with pytest.raises(ValueError, match="Cannot embed empty"):
            await adapter.embed([])

        llmcore._embedding_manager.generate_embeddings.assert_not_called()

    @pytest.mark.asyncio
    async def test_embedding_error_propagated(self):
        """Errors from EmbeddingManager should be wrapped in EmbeddingError."""
        from semantiscan.exceptions import EmbeddingError

        llmcore = _make_llmcore_mock()
        llmcore._embedding_manager.generate_embeddings = AsyncMock(
            side_effect=RuntimeError("API key invalid")
        )
        adapter = LLMCoreEmbedderAdapter(llmcore)

        with pytest.raises(EmbeddingError, match="Failed to generate embeddings"):
            await adapter.embed(["test"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
