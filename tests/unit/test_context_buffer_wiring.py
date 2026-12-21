# tests/unit/test_context_buffer_wiring.py
"""
Verify ``context_buffer`` and ``max_context_tokens`` wiring (IP-AUDIT-0002).

Ensures:
- ``context_buffer`` exists in DEFAULT_CONFIG and LLMProviderConfig.
- ``api.ask()`` accepts ``context_buffer`` and ``max_context_tokens`` parameters.
- When ``max_context_tokens`` is set, context is truncated.
- When ``max_context_tokens`` is *None* (default), all chunks are included.

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0002
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def mock_storage():
    """Return a mock VectorStoreProtocol."""
    store = AsyncMock()
    store.query = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_embedder():
    """Return a mock EmbedderProtocol."""
    embedder = AsyncMock()
    embedder.embed = AsyncMock(return_value=[0.1] * 128)
    embedder.embed_batch = AsyncMock(return_value=[[0.1] * 128])
    return embedder


@pytest.fixture
def mock_llm():
    """Return a mock LLMProtocol."""
    llm = AsyncMock()
    llm.chat = AsyncMock(return_value="Test answer")
    return llm


class TestContextBufferConfig:
    """Verify context_buffer exists in both config locations."""

    def test_in_default_config(self):
        """context_buffer is present in DEFAULT_CONFIG.llm."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        assert "context_buffer" in DEFAULT_CONFIG["llm"]
        assert DEFAULT_CONFIG["llm"]["context_buffer"] == 200

    def test_max_context_tokens_in_default_config(self):
        """max_context_tokens is present in DEFAULT_CONFIG.llm."""
        from semantiscan.config.loader import DEFAULT_CONFIG

        assert "max_context_tokens" in DEFAULT_CONFIG["llm"]
        assert DEFAULT_CONFIG["llm"]["max_context_tokens"] == 0  # 0 = no limit

    def test_in_llm_provider_config(self):
        """context_buffer is present in LLMProviderConfig."""
        from semantiscan.config_models import LLMProviderConfig

        assert "context_buffer" in LLMProviderConfig.model_fields
        # Default value
        cfg = LLMProviderConfig(provider="test", model_name="test")
        assert cfg.context_buffer == 200

    def test_context_buffer_validation(self):
        """context_buffer rejects negative values."""
        from pydantic import ValidationError

        from semantiscan.config_models import LLMProviderConfig

        with pytest.raises(ValidationError):
            LLMProviderConfig(provider="test", model_name="test", context_buffer=-1)


class TestAskContextTruncation:
    """Verify api.ask() respects context_buffer and max_context_tokens."""

    @pytest.mark.asyncio
    async def test_ask_accepts_context_buffer_param(self, mock_storage, mock_embedder, mock_llm):
        """api.ask() accepts context_buffer without error."""
        from semantiscan.api import ask

        result = await ask(
            "test question",
            collection="test",
            storage=mock_storage,
            embedder=mock_embedder,
            llm=mock_llm,
            context_buffer=100,
        )
        assert result is not None
        assert result.answer == "No relevant code found for your question."

    @pytest.mark.asyncio
    async def test_ask_accepts_max_context_tokens_param(
        self, mock_storage, mock_embedder, mock_llm
    ):
        """api.ask() accepts max_context_tokens without error."""
        from semantiscan.api import ask

        result = await ask(
            "test question",
            collection="test",
            storage=mock_storage,
            embedder=mock_embedder,
            llm=mock_llm,
            max_context_tokens=4000,
            context_buffer=200,
        )
        assert result is not None

    @pytest.mark.asyncio
    async def test_truncation_when_budget_set(self, mock_embedder, mock_llm):
        """When max_context_tokens is set, context is truncated."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from semantiscan.api import ask
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        mock_storage = AsyncMock()

        # Chunks 0-1: short content that fits; chunks 2-4: huge that won't fit
        small_content = "abc"  # 3 chars = 3 tokens with SimpleNamespace(count_tokens=len)
        big_content = "x" * 10000  # 10000 tokens — far exceeds budget

        fake_results = []
        for i in range(5):
            content = small_content if i < 2 else big_content
            fake_results.append(
                RetrievalResult(
                    chunk_id=f"chunk_{i}",
                    content=content,
                    score=0.9 - i * 0.1,
                    metadata={
                        "file_path": f"file_{i}.py",
                        "start_line": 1,
                        "end_line": 50,
                    },
                )
            )
        fake_batch = RetrievalBatch(
            results=fake_results,
            query="test",
            total_found=5,
        )

        with patch("semantiscan.api.retrieve", return_value=fake_batch):
            result = await ask(
                "test question",
                collection="test",
                storage=mock_storage,
                embedder=mock_embedder,
                llm=mock_llm,
                max_context_tokens=60,
                context_buffer=10,
                tokenizer=SimpleNamespace(count_tokens=len),
            )

        # LLM should have been called (small chunks fit)
        mock_llm.chat.assert_called_once()
        # Only the two small chunks should be included
        source_ids = [s["chunk_id"] for s in result.sources]
        assert source_ids == ["chunk_0", "chunk_1"]

    @pytest.mark.asyncio
    async def test_no_synthesis_when_all_blocks_exceed_budget(self, mock_embedder, mock_llm):
        """When every chunk exceeds the budget, no LLM synthesis is called."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from semantiscan.api import ask
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        mock_storage = AsyncMock()

        # All chunks are very large — none will fit in a tiny budget
        big_content = "x" * 10000

        fake_results = [
            RetrievalResult(
                chunk_id=f"chunk_{i}",
                content=big_content,
                score=0.9 - i * 0.1,
                metadata={
                    "file_path": f"file_{i}.py",
                    "start_line": 1,
                    "end_line": 50,
                },
            )
            for i in range(3)
        ]
        fake_batch = RetrievalBatch(
            results=fake_results,
            query="test",
            total_found=3,
        )

        with patch("semantiscan.api.retrieve", return_value=fake_batch):
            result = await ask(
                "test question",
                collection="test",
                storage=mock_storage,
                embedder=mock_embedder,
                llm=mock_llm,
                max_context_tokens=100,  # Tiny budget — nothing fits
                context_buffer=10,
                tokenizer=SimpleNamespace(count_tokens=len),
            )

        # LLM should NOT have been called
        mock_llm.chat.assert_not_called()
        # Sources should be empty
        assert result.sources == []
        # Original retrieval results preserved
        assert result.retrieval_results == fake_batch
        # Useful context budget message in answer
        assert "context budget" in result.answer.lower()
        # Original question and strategy preserved
        assert result.query == "test question"
        # Duration is recorded
        assert result.duration_ms is not None

    @pytest.mark.asyncio
    async def test_no_truncation_when_budget_none(self, mock_embedder, mock_llm):
        """When max_context_tokens is None, all chunks are included."""
        from unittest.mock import patch

        from semantiscan.api import ask
        from semantiscan.models.queries import RetrievalBatch, RetrievalResult

        mock_storage = AsyncMock()

        fake_results = [
            RetrievalResult(
                chunk_id=f"chunk_{i}",
                content="short content",
                score=0.9 - i * 0.1,
                metadata={
                    "file_path": f"file_{i}.py",
                    "start_line": 1,
                    "end_line": 10,
                },
            )
            for i in range(5)
        ]
        fake_batch = RetrievalBatch(
            results=fake_results,
            query="test",
            total_found=5,
        )

        with patch("semantiscan.api.retrieve", return_value=fake_batch):
            result = await ask(
                "test question",
                collection="test",
                storage=mock_storage,
                embedder=mock_embedder,
                llm=mock_llm,
                # max_context_tokens not set → no truncation
            )

        assert len(result.sources) == 5
