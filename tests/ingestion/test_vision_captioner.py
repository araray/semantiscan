# tests/ingestion/test_vision_captioner.py
"""
Tests for the vision captioner module (Phase 5).

Covers:
    - has_llmcore() availability detection
    - PlaceholderVisionCaptioner (always available)
    - LlmcoreVisionCaptioner (mocked — llmcore may not be installed)
    - _guess_mime_type() magic byte detection
    - create_vision_captioner() factory cascade
    - CaptionResult structure

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.2, §7.5
    - V-XVII-12, V-XVII-31
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.vision_captioner import (
    LlmcoreVisionCaptioner,
    PlaceholderVisionCaptioner,
    _guess_mime_type,
    create_vision_captioner,
    has_llmcore,
)
from semantiscan.ingestion.protocols import CaptionResult


# ---------------------------------------------------------------------------
# has_llmcore
# ---------------------------------------------------------------------------


class TestHasLlmcore:
    """Tests for llmcore availability detection."""

    def test_returns_bool(self):
        assert isinstance(has_llmcore(), bool)


# ---------------------------------------------------------------------------
# _guess_mime_type
# ---------------------------------------------------------------------------


class TestGuessMimeType:
    """Tests for MIME type detection from magic bytes."""

    def test_png(self):
        # PNG magic: \x89PNG
        data = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        assert _guess_mime_type(data) == "image/png"

    def test_jpeg(self):
        data = b"\xff\xd8\xff\xe0" + b"\x00" * 100
        assert _guess_mime_type(data) == "image/jpeg"

    def test_gif87a(self):
        data = b"GIF87a" + b"\x00" * 100
        assert _guess_mime_type(data) == "image/gif"

    def test_gif89a(self):
        data = b"GIF89a" + b"\x00" * 100
        assert _guess_mime_type(data) == "image/gif"

    def test_webp(self):
        data = b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 100
        assert _guess_mime_type(data) == "image/webp"

    def test_unknown_defaults_to_png(self):
        data = b"\x00\x01\x02\x03" + b"\x00" * 100
        assert _guess_mime_type(data) == "image/png"

    def test_empty_bytes(self):
        assert _guess_mime_type(b"") == "image/png"


# ---------------------------------------------------------------------------
# PlaceholderVisionCaptioner
# ---------------------------------------------------------------------------


class TestPlaceholderVisionCaptioner:
    """Tests for the placeholder (no-VLM) captioner."""

    @pytest.mark.asyncio
    async def test_returns_placeholder(self):
        captioner = PlaceholderVisionCaptioner()
        result = await captioner.caption(b"\x00" * 1024)
        assert "[Image:" in result.caption
        assert "no VLM" in result.caption

    @pytest.mark.asyncio
    async def test_zero_confidence(self):
        captioner = PlaceholderVisionCaptioner()
        result = await captioner.caption(b"\x00" * 512)
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_model_is_placeholder(self):
        captioner = PlaceholderVisionCaptioner()
        result = await captioner.caption(b"\x00" * 100)
        assert result.model == "placeholder"

    @pytest.mark.asyncio
    async def test_size_in_caption(self):
        """Caption includes approximate size in KB."""
        data = b"\x00" * 2048  # 2 KB
        captioner = PlaceholderVisionCaptioner()
        result = await captioner.caption(data)
        assert "2.0 KB" in result.caption

    @pytest.mark.asyncio
    async def test_ignores_prompt(self):
        """Placeholder ignores the prompt parameter."""
        captioner = PlaceholderVisionCaptioner()
        result = await captioner.caption(
            b"\x00" * 100, prompt="Describe this image."
        )
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_ignores_config(self):
        """Placeholder ignores the config parameter."""
        captioner = PlaceholderVisionCaptioner()
        result = await captioner.caption(
            b"\x00" * 100, config={"key": "value"}
        )
        assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# LlmcoreVisionCaptioner
# ---------------------------------------------------------------------------


class TestLlmcoreVisionCaptioner:
    """Tests for the llmcore VLM adapter (mocked)."""

    def test_raises_without_llmcore(self):
        """Constructor raises when llmcore not available."""
        if has_llmcore():
            pytest.skip("llmcore is installed")
        with pytest.raises(RuntimeError, match="llmcore is not installed"):
            LlmcoreVisionCaptioner(model="test-model")

    @pytest.mark.asyncio
    async def test_caption_with_mock_client(self):
        """Mocked llmcore client produces CaptionResult."""
        if has_llmcore():
            pytest.skip("Integration test — skip in unit tests")

        with patch(
            "semantiscan.ingestion.enrichment.vision_captioner._HAS_LLMCORE",
            True,
        ):
            captioner = LlmcoreVisionCaptioner.__new__(LlmcoreVisionCaptioner)
            captioner._model = "test-model"
            captioner._provider = "test"
            captioner._llmcore_config = {}
            captioner._default_prompt = "Describe this."

            mock_response = MagicMock()
            mock_response.content = "A photo of a cat sitting on a table."

            mock_client = AsyncMock()
            mock_client.chat = AsyncMock(return_value=mock_response)
            captioner._client = mock_client

            result = await captioner.caption(b"\x89PNG" + b"\x00" * 100)
            assert result.caption == "A photo of a cat sitting on a table."
            assert result.confidence == 0.75
            assert result.model == "test-model"

    @pytest.mark.asyncio
    async def test_caption_failure_returns_empty(self):
        """Failed VLM call returns empty caption with zero confidence."""
        if has_llmcore():
            pytest.skip("Integration test")

        with patch(
            "semantiscan.ingestion.enrichment.vision_captioner._HAS_LLMCORE",
            True,
        ):
            captioner = LlmcoreVisionCaptioner.__new__(LlmcoreVisionCaptioner)
            captioner._model = "test-model"
            captioner._provider = "test"
            captioner._llmcore_config = {}
            captioner._default_prompt = "Describe."

            mock_client = AsyncMock()
            mock_client.chat = AsyncMock(side_effect=Exception("API error"))
            captioner._client = mock_client

            result = await captioner.caption(b"\x89PNG" + b"\x00" * 100)
            assert result.caption == ""
            assert result.confidence == 0.0

    def test_default_prompt(self):
        assert "Describe" in LlmcoreVisionCaptioner.DEFAULT_PROMPT


# ---------------------------------------------------------------------------
# create_vision_captioner factory
# ---------------------------------------------------------------------------


class TestCreateVisionCaptioner:
    """Tests for the factory function."""

    def test_no_model_returns_placeholder(self):
        """Without a model name, returns placeholder."""
        result = create_vision_captioner()
        assert isinstance(result, PlaceholderVisionCaptioner)

    def test_model_without_llmcore_returns_placeholder(self):
        """Model specified but llmcore missing → placeholder."""
        if has_llmcore():
            pytest.skip("llmcore is installed")
        result = create_vision_captioner(model="gpt-4o")
        assert isinstance(result, PlaceholderVisionCaptioner)

    def test_never_returns_none(self):
        """Factory always returns something (placeholder fallback)."""
        result = create_vision_captioner()
        assert result is not None

    def test_empty_model_returns_placeholder(self):
        result = create_vision_captioner(model="")
        assert isinstance(result, PlaceholderVisionCaptioner)


# ---------------------------------------------------------------------------
# CaptionResult structure
# ---------------------------------------------------------------------------


class TestCaptionResult:
    """Tests for CaptionResult dataclass."""

    def test_defaults(self):
        r = CaptionResult(caption="test")
        assert r.caption == "test"
        assert r.confidence == 0.0
        assert r.model == ""

    def test_full_construction(self):
        r = CaptionResult(caption="A dog", confidence=0.9, model="blip2")
        assert r.model == "blip2"
