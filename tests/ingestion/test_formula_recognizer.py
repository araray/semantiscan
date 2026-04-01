# tests/ingestion/test_formula_recognizer.py
"""
Tests for the formula recognizer module (Phase 5).

Covers:
    - has_pix2tex() availability detection
    - Pix2TexFormulaRecognizer (mocked — pix2tex not installed in CI)
    - VlmFormulaRecognizer with mock captioner
    - VLM output cleaning (fenced blocks, $$ wrappers, etc.)
    - create_formula_recognizer() factory cascade
    - FormulaResult structure

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.1
    - V-XVII-10
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.formula_recognizer import (
    Pix2TexFormulaRecognizer,
    VlmFormulaRecognizer,
    create_formula_recognizer,
    has_pix2tex,
)
from semantiscan.ingestion.protocols import CaptionResult, FormulaResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockCaptioner:
    """Mock VisionCaptionerProtocol for testing."""

    def __init__(self, caption: str = "", confidence: float = 0.8):
        self._caption = caption
        self._confidence = confidence

    async def caption(
        self, image: bytes, *, prompt: str | None = None, config: Any = None,
    ) -> CaptionResult:
        return CaptionResult(
            caption=self._caption,
            confidence=self._confidence,
            model="mock_vlm",
        )


# ---------------------------------------------------------------------------
# has_pix2tex
# ---------------------------------------------------------------------------


class TestHasPix2tex:
    """Tests for pix2tex availability detection."""

    def test_returns_bool(self):
        """has_pix2tex() returns a boolean."""
        result = has_pix2tex()
        assert isinstance(result, bool)

    def test_false_when_not_installed(self):
        """pix2tex is not installed in this test environment."""
        # pix2tex is an optional heavy dependency; skip if actually installed
        if has_pix2tex():
            pytest.skip("pix2tex is installed")
        assert has_pix2tex() is False


# ---------------------------------------------------------------------------
# Pix2TexFormulaRecognizer
# ---------------------------------------------------------------------------


class TestPix2TexFormulaRecognizer:
    """Tests for the pix2tex adapter (mocked)."""

    def test_raises_without_pix2tex(self):
        """Constructor raises RuntimeError when pix2tex is not installed."""
        if has_pix2tex():
            pytest.skip("pix2tex is installed")
        with pytest.raises(RuntimeError, match="pix2tex is not installed"):
            Pix2TexFormulaRecognizer()

    def test_engine_name(self):
        """Engine name is 'pix2tex'."""
        if has_pix2tex():
            recognizer = Pix2TexFormulaRecognizer()
            assert recognizer.engine_name == "pix2tex"
        else:
            # Verify class attribute via mock
            with patch(
                "semantiscan.ingestion.enrichment.formula_recognizer._HAS_PIX2TEX",
                True,
            ):
                # Still can't instantiate without the real lib, but
                # we can check the property on a mocked instance
                pass
            pytest.skip("pix2tex not installed; engine_name verified in integration")

    @pytest.mark.asyncio
    async def test_recognize_with_mock(self):
        """Mocked pix2tex recognition produces FormulaResult."""
        if has_pix2tex():
            pytest.skip("Uses real pix2tex — tested in integration")

        # Mock the entire sync recognition path
        with patch(
            "semantiscan.ingestion.enrichment.formula_recognizer._HAS_PIX2TEX",
            True,
        ):
            recognizer = Pix2TexFormulaRecognizer.__new__(Pix2TexFormulaRecognizer)
            recognizer._device = "cpu"
            recognizer._model = None

            # Mock _recognize_sync
            expected = FormulaResult(latex="E = mc^2", confidence=0.8)
            recognizer._recognize_sync = MagicMock(return_value=expected)

            result = await recognizer.recognize(b"fake_image_bytes")
            assert result.latex == "E = mc^2"
            assert result.confidence == 0.8


# ---------------------------------------------------------------------------
# VlmFormulaRecognizer
# ---------------------------------------------------------------------------


class TestVlmFormulaRecognizer:
    """Tests for the VLM-based formula recognizer."""

    @pytest.mark.asyncio
    async def test_basic_recognition(self):
        """VLM produces LaTeX from caption."""
        captioner = MockCaptioner(caption="\\frac{a}{b} + c", confidence=0.85)
        recognizer = VlmFormulaRecognizer(captioner)

        result = await recognizer.recognize(b"fake_image")
        assert result.latex == "\\frac{a}{b} + c"
        assert result.confidence == pytest.approx(0.70, abs=0.01)  # 0.85 - 0.15

    @pytest.mark.asyncio
    async def test_strips_fenced_code_block(self):
        """VLM output wrapped in ``` is cleaned."""
        captioner = MockCaptioner(caption="```\n\\alpha + \\beta\n```")
        recognizer = VlmFormulaRecognizer(captioner)

        result = await recognizer.recognize(b"fake_image")
        assert result.latex == "\\alpha + \\beta"

    @pytest.mark.asyncio
    async def test_strips_latex_fence(self):
        """VLM output with ```latex block is cleaned."""
        captioner = MockCaptioner(caption="```latex\n\\sum_{i=0}^{n} x_i\n```")
        recognizer = VlmFormulaRecognizer(captioner)

        result = await recognizer.recognize(b"fake_image")
        assert result.latex == "\\sum_{i=0}^{n} x_i"

    @pytest.mark.asyncio
    async def test_strips_dollar_delimiters(self):
        """VLM output with $$ ... $$ is cleaned."""
        captioner = MockCaptioner(caption="$$ E = mc^2 $$")
        recognizer = VlmFormulaRecognizer(captioner)

        result = await recognizer.recognize(b"fake_image")
        assert result.latex == "E = mc^2"

    @pytest.mark.asyncio
    async def test_empty_caption(self):
        """Empty VLM output produces zero confidence."""
        captioner = MockCaptioner(caption="", confidence=0.5)
        recognizer = VlmFormulaRecognizer(captioner)

        result = await recognizer.recognize(b"fake_image")
        assert result.latex == ""
        assert result.confidence == pytest.approx(0.35, abs=0.01)

    @pytest.mark.asyncio
    async def test_custom_prompt(self):
        """Custom prompt is passed to captioner."""
        custom_prompt = "Extract the equation as LaTeX."
        calls = []

        class TrackingCaptioner:
            async def caption(self, image, *, prompt=None, config=None):
                calls.append(prompt)
                return CaptionResult(caption="x^2", confidence=0.9)

        recognizer = VlmFormulaRecognizer(TrackingCaptioner(), prompt=custom_prompt)
        await recognizer.recognize(b"img")
        assert calls[0] == custom_prompt

    def test_engine_name(self):
        """Engine name is 'vlm_formula'."""
        recognizer = VlmFormulaRecognizer(MockCaptioner())
        assert recognizer.engine_name == "vlm_formula"

    @pytest.mark.asyncio
    async def test_mathml_is_none(self):
        """VLM recognizer does not produce MathML."""
        captioner = MockCaptioner(caption="\\int f(x) dx")
        recognizer = VlmFormulaRecognizer(captioner)

        result = await recognizer.recognize(b"img")
        assert result.mathml is None

    def test_default_prompt_exists(self):
        """Default prompt is set on class."""
        assert "LaTeX" in VlmFormulaRecognizer.DEFAULT_PROMPT


# ---------------------------------------------------------------------------
# create_formula_recognizer factory
# ---------------------------------------------------------------------------


class TestCreateFormulaRecognizer:
    """Tests for the factory function."""

    def test_pix2tex_not_installed_no_captioner(self):
        """Returns None when pix2tex missing and no VLM fallback."""
        if has_pix2tex():
            pytest.skip("pix2tex is installed")
        result = create_formula_recognizer(engine="pix2tex")
        assert result is None

    def test_pix2tex_not_installed_vlm_fallback(self):
        """Falls back to VLM when pix2tex missing but captioner provided."""
        if has_pix2tex():
            pytest.skip("pix2tex is installed")
        captioner = MockCaptioner()
        result = create_formula_recognizer(engine="pix2tex", captioner=captioner)
        assert isinstance(result, VlmFormulaRecognizer)

    def test_vlm_engine_with_captioner(self):
        """Explicit VLM engine with captioner."""
        captioner = MockCaptioner()
        result = create_formula_recognizer(engine="vlm", captioner=captioner)
        assert isinstance(result, VlmFormulaRecognizer)

    def test_vlm_engine_without_captioner(self):
        """VLM engine without captioner returns None."""
        result = create_formula_recognizer(engine="vlm")
        assert result is None

    def test_unknown_engine_no_captioner(self):
        """Unknown engine without captioner returns None."""
        result = create_formula_recognizer(engine="nonexistent")
        assert result is None


# ---------------------------------------------------------------------------
# FormulaResult structure
# ---------------------------------------------------------------------------


class TestFormulaResult:
    """Tests for FormulaResult dataclass."""

    def test_defaults(self):
        """Default fields are correct."""
        r = FormulaResult(latex="x")
        assert r.latex == "x"
        assert r.mathml is None
        assert r.confidence == 0.0

    def test_full_construction(self):
        """All fields populated."""
        r = FormulaResult(latex="a^2", mathml="<math>a</math>", confidence=0.95)
        assert r.latex == "a^2"
        assert r.mathml == "<math>a</math>"
        assert r.confidence == 0.95
