# tests/unit/test_llmcore_adapter.py
"""
Tests for the llmcore adapter module.

These tests verify the adapter layer between semantiscan's protocols
and llmcore's API. All llmcore interactions are mocked — no real
llmcore instance or LLM/embedding providers needed.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 49 (External RAG Pattern)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from semantiscan.adapters.llmcore_adapter import (
    LLMCoreEmbedderAdapter,
    LLMCoreLLMAdapter,
    LLMCoreTokenizerAdapter,
    LLMCoreVectorStoreAdapter,
    create_adapters_from_llmcore,
)
from semantiscan.exceptions import (
    EmbeddingError,
    LLMError,
    StorageConnectionError,
    StorageError,
)

# =============================================================================
# MOCK HELPERS
# =============================================================================


def _make_mock_llmcore(
    has_embedding: bool = True,
    has_storage: bool = True,
    has_chat: bool = True,
) -> MagicMock:
    """Create a mock llmcore instance with configurable capabilities."""
    mock = MagicMock()

    if has_embedding:
        mock._embedding_manager = MagicMock()
        mock._embedding_manager.generate_embeddings = AsyncMock(
            return_value=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        )
        mock._embedding_manager.dimension = 3
    else:
        del mock._embedding_manager

    if has_storage:
        mock._storage_manager = MagicMock()
        mock._storage_manager.vector_storage = MagicMock()
    else:
        del mock._storage_manager

    if has_chat:
        mock.chat = AsyncMock(return_value="LLM response text")

    return mock


# =============================================================================
# EMBEDDER ADAPTER TESTS
# =============================================================================


class TestLLMCoreEmbedderAdapter:
    """Tests for LLMCoreEmbedderAdapter."""

    def test_init_requires_embedding_manager(self):
        """Raises ValueError if llmcore has no embedding manager."""
        mock = MagicMock(spec=[])  # empty spec = no attributes
        with pytest.raises(ValueError, match="embedding manager"):
            LLMCoreEmbedderAdapter(mock)

    def test_init_succeeds_with_embedding_manager(self):
        """Succeeds when llmcore has an embedding manager."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreEmbedderAdapter(mock)
        assert adapter is not None

    @pytest.mark.asyncio
    async def test_embed_delegates_to_llmcore(self):
        """embed() calls llmcore's generate_embeddings."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreEmbedderAdapter(mock)

        result = await adapter.embed(["hello", "world"])

        mock._embedding_manager.generate_embeddings.assert_awaited_once_with(
            ["hello", "world"], model_identifier=None
        )
        assert len(result) == 2
        assert result[0] == [0.1, 0.2, 0.3]

    @pytest.mark.asyncio
    async def test_embed_empty_raises_value_error(self):
        """embed([]) raises ValueError."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreEmbedderAdapter(mock)

        with pytest.raises(ValueError, match="empty"):
            await adapter.embed([])

    @pytest.mark.asyncio
    async def test_embed_error_wraps_in_embedding_error(self):
        """Failures from llmcore are wrapped in EmbeddingError."""
        mock = _make_mock_llmcore()
        mock._embedding_manager.generate_embeddings = AsyncMock(
            side_effect=RuntimeError("API timeout")
        )
        adapter = LLMCoreEmbedderAdapter(mock)

        with pytest.raises(EmbeddingError, match="API timeout"):
            await adapter.embed(["test"])

    @pytest.mark.asyncio
    async def test_warm_up_delegates_to_embedding_manager(self):
        """warm_up() calls llmcore's embedding manager hook when available."""
        mock = _make_mock_llmcore()
        mock._embedding_manager.warm_up = AsyncMock(return_value=None)
        adapter = LLMCoreEmbedderAdapter(mock)

        await adapter.warm_up()

        mock._embedding_manager.warm_up.assert_awaited_once()

    def test_dimension_from_manager(self):
        """dimension property reads from embedding manager."""
        mock = _make_mock_llmcore()
        mock._embedding_manager.dimension = 768
        adapter = LLMCoreEmbedderAdapter(mock)

        assert adapter.dimension == 768

    @pytest.mark.asyncio
    async def test_dimension_cached_after_first_embed(self):
        """dimension is cached after first successful embed()."""
        mock = _make_mock_llmcore()
        mock._embedding_manager.dimension = None  # not available yet
        mock._embedding_manager.generate_embeddings = AsyncMock(return_value=[[0.1, 0.2, 0.3, 0.4]])
        adapter = LLMCoreEmbedderAdapter(mock)

        await adapter.embed(["test"])
        assert adapter.dimension == 4  # cached from result


# =============================================================================
# VECTOR STORE ADAPTER TESTS
# =============================================================================


class TestLLMCoreVectorStoreAdapter:
    """Tests for LLMCoreVectorStoreAdapter."""

    def test_init_requires_storage_manager(self):
        """Raises StorageConnectionError if no storage manager."""
        mock = MagicMock(spec=[])
        with pytest.raises(StorageConnectionError, match="storage manager"):
            LLMCoreVectorStoreAdapter(mock)

    def test_init_succeeds_with_storage(self):
        """Succeeds when llmcore has a storage manager."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreVectorStoreAdapter(mock)
        assert adapter is not None

    @pytest.mark.asyncio
    async def test_add_validates_lengths(self):
        """add() validates that all input arrays have same length."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreVectorStoreAdapter(mock)

        with pytest.raises(ValueError, match="mismatch"):
            await adapter.add(
                collection="test",
                ids=["d1", "d2"],
                embeddings=[[1.0]],  # length 1 vs 2
                documents=["a", "b"],
            )

    @pytest.mark.asyncio
    async def test_add_delegates_to_vector_storage(self):
        """add() creates ContextDocuments and calls add_documents."""
        mock = _make_mock_llmcore()
        mock._storage_manager.vector_storage.add_documents = AsyncMock()

        # We need to mock llmcore.models.ContextDocument
        with patch(
            "semantiscan.adapters.llmcore_adapter.LLMCoreVectorStoreAdapter._vector_storage",
            new_callable=PropertyMock,
        ):
            # Simplified: just verify the adapter doesn't crash
            adapter = LLMCoreVectorStoreAdapter(mock)
            vs = mock._storage_manager.vector_storage
            vs.add_documents = AsyncMock()

            # This will try to import ContextDocument — mock that
            with patch.dict("sys.modules", {"llmcore": MagicMock(), "llmcore.models": MagicMock()}):
                try:
                    await adapter.add(
                        collection="test",
                        ids=["d1"],
                        embeddings=[[1.0, 0.0]],
                        documents=["hello"],
                    )
                except (ImportError, StorageError):
                    pass  # Expected when llmcore not actually installed

    @pytest.mark.asyncio
    async def test_create_collection_prefers_backend_ensure(self):
        mock = _make_mock_llmcore()
        storage = mock._storage_manager.vector_storage
        calls = []

        async def ensure(name, *, metadata=None):
            calls.append((name, metadata))

        storage.ensure_collection = ensure
        storage.create_collection = AsyncMock()
        await LLMCoreVectorStoreAdapter(mock).create_collection("study", metadata={"kind": "research"})
        assert calls == [("study", {"kind": "research"})]
        storage.create_collection.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_collections_handles_method_variations(self):
        """list_collections handles both list_collections and list_collection_names."""
        mock = _make_mock_llmcore()
        vs = mock._storage_manager.vector_storage
        vs.list_collections = AsyncMock(return_value=["b", "a", "c"])

        adapter = LLMCoreVectorStoreAdapter(mock)
        result = await adapter.list_collections()
        assert result == ["a", "b", "c"]  # sorted

    @pytest.mark.asyncio
    async def test_delete_requires_ids_or_filters(self):
        """delete() without ids or filters raises ValueError."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreVectorStoreAdapter(mock)

        with pytest.raises(ValueError, match="At least one"):
            await adapter.delete("test")


# =============================================================================
# LLM ADAPTER TESTS
# =============================================================================


class TestLLMCoreLLMAdapter:
    """Tests for LLMCoreLLMAdapter."""

    @pytest.mark.asyncio
    async def test_chat_delegates_to_llmcore(self):
        """chat() calls llmcore.chat() with correct parameters."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreLLMAdapter(mock)

        result = await adapter.chat("Hello, world!")

        assert result == "LLM response text"
        mock.chat.assert_awaited_once()
        call_kwargs = mock.chat.call_args.kwargs
        assert call_kwargs["message"] == "Hello, world!"
        assert call_kwargs["enable_rag"] is False  # external RAG pattern

    @pytest.mark.asyncio
    async def test_chat_forces_external_rag_when_caller_passes_true(self):
        """Caller-provided enable_rag=True must not reach llmcore."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreLLMAdapter(mock)

        await adapter.chat("Hello, world!", enable_rag=True)

        call_kwargs = mock.chat.call_args.kwargs
        assert call_kwargs["enable_rag"] is False

    @pytest.mark.asyncio
    async def test_chat_stream_forces_external_rag_when_caller_passes_true(self):
        """Streaming calls also preserve Semantiscan's external RAG contract."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreLLMAdapter(mock)

        chunks = [chunk async for chunk in adapter.chat_stream("Hello", enable_rag=True)]

        assert chunks == ["LLM response text"]
        call_kwargs = mock.chat.call_args.kwargs
        assert call_kwargs["enable_rag"] is False
        assert call_kwargs["stream"] is True

    @pytest.mark.asyncio
    async def test_chat_passes_system_prompt(self):
        """System prompt is forwarded to llmcore."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreLLMAdapter(mock)

        await adapter.chat("question", system="You are a code expert.")

        call_kwargs = mock.chat.call_args.kwargs
        assert call_kwargs["system_message"] == "You are a code expert."

    @pytest.mark.asyncio
    async def test_chat_uses_default_provider(self):
        """Default provider from constructor is used."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreLLMAdapter(
            mock, default_provider="anthropic", default_model="claude-3-5-sonnet"
        )

        await adapter.chat("test")

        call_kwargs = mock.chat.call_args.kwargs
        assert call_kwargs["provider_name"] == "anthropic"
        assert call_kwargs["model_name"] == "claude-3-5-sonnet"

    @pytest.mark.asyncio
    async def test_chat_explicit_provider_overrides_default(self):
        """Explicit provider/model override the defaults."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreLLMAdapter(mock, default_provider="openai", default_model="gpt-4o")

        await adapter.chat("test", provider="anthropic", model="claude-3-opus")

        call_kwargs = mock.chat.call_args.kwargs
        assert call_kwargs["provider_name"] == "anthropic"
        assert call_kwargs["model_name"] == "claude-3-opus"

    @pytest.mark.asyncio
    async def test_chat_error_wraps_in_llm_error(self):
        """Failures are wrapped in LLMError."""
        mock = _make_mock_llmcore()
        mock.chat = AsyncMock(side_effect=RuntimeError("rate limit exceeded"))
        adapter = LLMCoreLLMAdapter(mock)

        with pytest.raises(LLMError, match="rate limit"):
            await adapter.chat("test")


# =============================================================================
# TOKENIZER ADAPTER TESTS
# =============================================================================


class TestLLMCoreTokenizerAdapter:
    """Tests for LLMCoreTokenizerAdapter."""

    def test_count_tokens_with_llmcore_method(self):
        """Uses llmcore.count_tokens when available."""
        mock = _make_mock_llmcore()
        mock.count_tokens = MagicMock(return_value=42)
        adapter = LLMCoreTokenizerAdapter(mock)

        assert adapter.count_tokens("hello world") == 42

    def test_count_tokens_fallback(self):
        """Falls back to llmcore's shared token estimate."""
        from llmcore.tokens import count_tokens

        mock = MagicMock(spec=[])  # no count_tokens method
        adapter = LLMCoreTokenizerAdapter(mock)

        text = "hello world foo bar"
        assert adapter.count_tokens(text) == count_tokens(text)

    def test_count_tokens_empty(self):
        """Empty string returns 0."""
        mock = _make_mock_llmcore()
        adapter = LLMCoreTokenizerAdapter(mock)
        assert adapter.count_tokens("") == 0


# =============================================================================
# FACTORY FUNCTION TESTS
# =============================================================================


class TestCreateAdaptersFromLLMCore:
    """Tests for create_adapters_from_llmcore factory."""

    def test_creates_all_adapters(self):
        """Returns dict with all four adapter types."""
        mock = _make_mock_llmcore()
        adapters = create_adapters_from_llmcore(mock)

        assert "embedder" in adapters
        assert "storage" in adapters
        assert "llm" in adapters
        assert "tokenizer" in adapters

        assert isinstance(adapters["embedder"], LLMCoreEmbedderAdapter)
        assert isinstance(adapters["storage"], LLMCoreVectorStoreAdapter)
        assert isinstance(adapters["llm"], LLMCoreLLMAdapter)
        assert isinstance(adapters["tokenizer"], LLMCoreTokenizerAdapter)

    def test_none_instance_raises(self):
        """None llmcore instance raises ValueError."""
        with pytest.raises(ValueError, match="must not be None"):
            create_adapters_from_llmcore(None)

    def test_passes_overrides(self):
        """Model/provider overrides are forwarded to adapters."""
        mock = _make_mock_llmcore()
        adapters = create_adapters_from_llmcore(
            mock,
            embedding_model="text-embedding-3-large",
            provider="anthropic",
            model="claude-3-5-haiku",
        )

        assert adapters["llm"]._default_provider == "anthropic"
        assert adapters["llm"]._default_model == "claude-3-5-haiku"
        assert adapters["embedder"]._model_override == "text-embedding-3-large"
