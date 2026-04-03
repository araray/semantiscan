# tests/ingestion/test_ocr_engines.py
"""
Tests for :mod:`semantiscan.ingestion.enrichment.ocr_engines`.

Covers:
    - TesseractOcrEngine: construction, sync OCR, async OCR, language mapping,
      error handling, config overrides, word boxes
    - EasyOcrEngine: construction, lazy reader init, error handling
    - Factory: create_ocr_engine dispatching
    - Protocol compliance: isinstance(engine, OcrEngineProtocol)
    - Graceful degradation: bad images, empty results

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1
"""

from __future__ import annotations

import asyncio
import io
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.ocr_engines import (
    EasyOcrEngine,
    TesseractOcrEngine,
    _bcp47_to_tesseract,
    create_ocr_engine,
    has_easyocr,
    has_tesseract,
)
from semantiscan.ingestion.protocols import OcrEngineProtocol, OcrResult

# We need PIL for creating test images
PILImage = pytest.importorskip("PIL.Image")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_white_png(width: int = 100, height: int = 50) -> bytes:
    """Create a minimal white PNG image as bytes."""
    img = PILImage.new("RGB", (width, height), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_text_image(text: str = "Hello World", width: int = 300, height: int = 50) -> bytes:
    """Create a PNG image with text rendered on it."""
    img = PILImage.new("RGB", (width, height), color="white")
    # We don't need actual text rendering for mock tests;
    # for real Tesseract tests, a white image will return empty text
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# BCP47 → Tesseract language mapping
# ---------------------------------------------------------------------------


class TestBcp47ToTesseract:
    """Tests for _bcp47_to_tesseract helper."""

    def test_none_returns_eng(self) -> None:
        assert _bcp47_to_tesseract(None) == "eng"

    def test_empty_list_returns_eng(self) -> None:
        assert _bcp47_to_tesseract([]) == "eng"

    def test_single_english(self) -> None:
        assert _bcp47_to_tesseract(["en"]) == "eng"

    def test_single_german(self) -> None:
        assert _bcp47_to_tesseract(["de"]) == "deu"

    def test_multiple_languages(self) -> None:
        result = _bcp47_to_tesseract(["en", "de", "fr"])
        assert result == "eng+deu+fra"

    def test_chinese_simplified(self) -> None:
        assert _bcp47_to_tesseract(["zh"]) == "chi_sim"

    def test_chinese_traditional(self) -> None:
        assert _bcp47_to_tesseract(["zh-Hant"]) == "chi_tra"

    def test_unknown_code_passthrough(self) -> None:
        result = _bcp47_to_tesseract(["xyz"])
        assert result == "xyz"

    def test_region_subtag_stripped(self) -> None:
        # "en-US" → base "en" → "eng"
        result = _bcp47_to_tesseract(["en-US"])
        assert result == "eng"

    def test_japanese(self) -> None:
        assert _bcp47_to_tesseract(["ja"]) == "jpn"

    def test_russian(self) -> None:
        assert _bcp47_to_tesseract(["ru"]) == "rus"

    def test_arabic(self) -> None:
        assert _bcp47_to_tesseract(["ar"]) == "ara"


# ---------------------------------------------------------------------------
# TesseractOcrEngine
# ---------------------------------------------------------------------------


class TestTesseractOcrEngine:
    """Tests for TesseractOcrEngine."""

    def test_construction(self) -> None:
        """Engine constructs with default parameters."""
        engine = TesseractOcrEngine()
        assert engine.engine_name == "tesseract"

    def test_construction_custom_languages(self) -> None:
        """Engine accepts custom default languages."""
        engine = TesseractOcrEngine(default_languages=["de", "fr"])
        assert engine._default_languages == ["de", "fr"]

    def test_engine_name(self) -> None:
        engine = TesseractOcrEngine()
        assert engine.engine_name == "tesseract"

    def test_protocol_compliance(self) -> None:
        """TesseractOcrEngine satisfies OcrEngineProtocol."""
        engine = TesseractOcrEngine()
        assert isinstance(engine, OcrEngineProtocol)

    def test_ocr_white_image_returns_empty(self) -> None:
        """OCR on a white image returns empty text."""
        engine = TesseractOcrEngine()
        result = asyncio.run(
            engine.ocr(_make_white_png())
        )
        assert isinstance(result, OcrResult)
        assert result.text.strip() == ""

    def test_ocr_returns_ocr_result(self) -> None:
        """OCR returns an OcrResult instance."""
        engine = TesseractOcrEngine()
        result = asyncio.run(
            engine.ocr(_make_white_png())
        )
        assert isinstance(result, OcrResult)
        assert isinstance(result.confidence, float)
        assert 0.0 <= result.confidence <= 1.0

    def test_ocr_with_language_override(self) -> None:
        """OCR accepts per-call language override."""
        engine = TesseractOcrEngine()
        result = asyncio.run(
            engine.ocr(_make_white_png(), languages=["en"])
        )
        assert isinstance(result, OcrResult)

    def test_ocr_with_config_psm(self) -> None:
        """OCR accepts PSM config override."""
        engine = TesseractOcrEngine()
        result = asyncio.run(
            engine.ocr(_make_white_png(), config={"psm": 6})
        )
        assert isinstance(result, OcrResult)

    def test_ocr_bad_image_returns_empty(self) -> None:
        """OCR on invalid bytes returns empty result (no crash)."""
        engine = TesseractOcrEngine()
        result = asyncio.run(
            engine.ocr(b"not-an-image")
        )
        assert isinstance(result, OcrResult)
        assert result.text == ""
        assert result.confidence == 0.0

    def test_sync_ocr_bad_image(self) -> None:
        """Sync OCR on bad bytes returns empty result."""
        engine = TesseractOcrEngine()
        result = engine._ocr_sync(b"bad-bytes", "eng", {})
        assert result.text == ""
        assert result.confidence == 0.0

    def test_word_boxes_are_tuples(self) -> None:
        """Word boxes, if any, are 6-tuples (word, x0, y0, x1, y1, conf)."""
        engine = TesseractOcrEngine()
        result = asyncio.run(
            engine.ocr(_make_white_png())
        )
        for wb in result.word_boxes:
            assert len(wb) == 6
            assert isinstance(wb[0], str)
            assert all(isinstance(v, float) for v in wb[1:])

    @patch("semantiscan.ingestion.enrichment.ocr_engines.pytesseract")
    def test_ocr_uses_correct_lang_string(self, mock_tess: MagicMock) -> None:
        """OCR passes correctly mapped language string to Tesseract."""
        mock_tess.Output.DICT = "dict"
        mock_tess.image_to_data.return_value = {
            "text": ["hello"],
            "conf": [95.0],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
            "left": [10],
            "top": [10],
            "width": [50],
            "height": [20],
        }

        engine = TesseractOcrEngine()
        result = engine._ocr_sync(_make_white_png(), "deu+fra", {})

        mock_tess.image_to_data.assert_called_once()
        call_kwargs = mock_tess.image_to_data.call_args
        assert call_kwargs[1]["lang"] == "deu+fra"

    @patch("semantiscan.ingestion.enrichment.ocr_engines.pytesseract")
    def test_ocr_parses_multiword_output(self, mock_tess: MagicMock) -> None:
        """OCR correctly assembles multi-word output."""
        mock_tess.Output.DICT = "dict"
        mock_tess.image_to_data.return_value = {
            "text": ["Hello", "World"],
            "conf": [90.0, 85.0],
            "block_num": [1, 1],
            "par_num": [1, 1],
            "line_num": [1, 1],
            "left": [10, 80],
            "top": [10, 10],
            "width": [60, 60],
            "height": [20, 20],
        }

        engine = TesseractOcrEngine()
        result = engine._ocr_sync(_make_white_png(), "eng", {})

        assert "Hello" in result.text
        assert "World" in result.text
        assert len(result.word_boxes) == 2
        assert result.confidence > 0.0

    @patch("semantiscan.ingestion.enrichment.ocr_engines.pytesseract")
    def test_ocr_line_break_detection(self, mock_tess: MagicMock) -> None:
        """OCR inserts newlines between lines, double-newlines between paragraphs."""
        mock_tess.Output.DICT = "dict"
        mock_tess.image_to_data.return_value = {
            "text": ["line1", "line2", "para2"],
            "conf": [90.0, 90.0, 90.0],
            "block_num": [1, 1, 2],
            "par_num": [1, 1, 1],
            "line_num": [1, 2, 1],
            "left": [10, 10, 10],
            "top": [10, 30, 60],
            "width": [50, 50, 50],
            "height": [15, 15, 15],
        }

        engine = TesseractOcrEngine()
        result = engine._ocr_sync(_make_white_png(), "eng", {})

        assert "line1\nline2" in result.text
        assert "\n\npara2" in result.text

    @patch("semantiscan.ingestion.enrichment.ocr_engines.pytesseract")
    def test_ocr_skips_negative_confidence(self, mock_tess: MagicMock) -> None:
        """OCR skips entries with negative confidence (Tesseract empty markers)."""
        mock_tess.Output.DICT = "dict"
        mock_tess.image_to_data.return_value = {
            "text": ["", "Hello", ""],
            "conf": [-1, 90.0, -1],
            "block_num": [1, 1, 1],
            "par_num": [1, 1, 1],
            "line_num": [1, 1, 1],
            "left": [0, 10, 0],
            "top": [0, 10, 0],
            "width": [0, 50, 0],
            "height": [0, 20, 0],
        }

        engine = TesseractOcrEngine()
        result = engine._ocr_sync(_make_white_png(), "eng", {})

        assert result.text == "Hello"
        assert len(result.word_boxes) == 1

    @patch("semantiscan.ingestion.enrichment.ocr_engines.pytesseract")
    def test_ocr_exception_returns_empty(self, mock_tess: MagicMock) -> None:
        """OCR engine exception returns empty result instead of crashing."""
        mock_tess.Output.DICT = "dict"
        mock_tess.image_to_data.side_effect = RuntimeError("tesseract crashed")

        engine = TesseractOcrEngine()
        result = engine._ocr_sync(_make_white_png(), "eng", {})

        assert result.text == ""
        assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# TesseractOcrEngine — missing dependency
# ---------------------------------------------------------------------------


class TestTesseractMissingDep:
    """Tests for TesseractOcrEngine when pytesseract is unavailable."""

    def test_raises_runtime_error_if_no_pytesseract(self) -> None:
        """Construction fails with helpful message if pytesseract missing."""
        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._HAS_TESSERACT",
            False,
        ):
            with pytest.raises(RuntimeError, match="pytesseract"):
                TesseractOcrEngine()


# ---------------------------------------------------------------------------
# EasyOcrEngine (mocked — easyocr may not be installed)
# ---------------------------------------------------------------------------


class TestEasyOcrEngine:
    """Tests for EasyOcrEngine with mocked easyocr dependency."""

    def test_raises_if_no_easyocr(self) -> None:
        """Construction fails with helpful message if easyocr missing."""
        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR",
            False,
        ):
            with pytest.raises(RuntimeError, match="easyocr"):
                EasyOcrEngine()

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_construction(self, mock_easyocr: MagicMock) -> None:
        """Engine constructs with default parameters."""
        engine = EasyOcrEngine()
        assert engine.engine_name == "easyocr"
        assert engine._reader is None  # Lazy init

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_protocol_compliance(self, mock_easyocr: MagicMock) -> None:
        """EasyOcrEngine satisfies OcrEngineProtocol."""
        engine = EasyOcrEngine()
        assert isinstance(engine, OcrEngineProtocol)

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_lazy_reader_creation(self, mock_easyocr: MagicMock) -> None:
        """Reader is created lazily on first OCR call."""
        mock_reader = MagicMock()
        mock_reader.readtext.return_value = []
        mock_easyocr.Reader.return_value = mock_reader

        engine = EasyOcrEngine()
        assert engine._reader is None

        result = engine._ocr_sync(_make_white_png(), ["en"], {})
        assert engine._reader is not None
        mock_easyocr.Reader.assert_called_once()

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_ocr_parses_results(self, mock_easyocr: MagicMock) -> None:
        """OCR correctly parses EasyOCR result format."""
        mock_reader = MagicMock()
        # EasyOCR returns: [(bbox_quad, text, confidence), ...]
        mock_reader.readtext.return_value = [
            ([[10, 10], [100, 10], [100, 30], [10, 30]], "Hello World", 0.92),
        ]
        mock_easyocr.Reader.return_value = mock_reader

        engine = EasyOcrEngine()
        result = engine._ocr_sync(_make_white_png(), ["en"], {})

        assert "Hello World" in result.text
        assert result.confidence > 0.0
        assert len(result.word_boxes) == 1

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_ocr_empty_results(self, mock_easyocr: MagicMock) -> None:
        """OCR handles empty results gracefully."""
        mock_reader = MagicMock()
        mock_reader.readtext.return_value = []
        mock_easyocr.Reader.return_value = mock_reader

        engine = EasyOcrEngine()
        result = engine._ocr_sync(_make_white_png(), ["en"], {})

        assert result.text == ""
        assert result.confidence == 0.0

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_reader_recreated_for_different_languages(
        self, mock_easyocr: MagicMock
    ) -> None:
        """Reader is recreated when languages change."""
        mock_reader = MagicMock()
        mock_reader.readtext.return_value = []
        mock_easyocr.Reader.return_value = mock_reader

        engine = EasyOcrEngine()
        engine._ocr_sync(_make_white_png(), ["en"], {})
        assert mock_easyocr.Reader.call_count == 1

        engine._ocr_sync(_make_white_png(), ["de", "fr"], {})
        assert mock_easyocr.Reader.call_count == 2

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_reader_reused_for_same_languages(
        self, mock_easyocr: MagicMock
    ) -> None:
        """Reader is reused when same languages are requested."""
        mock_reader = MagicMock()
        mock_reader.readtext.return_value = []
        mock_easyocr.Reader.return_value = mock_reader

        engine = EasyOcrEngine()
        engine._ocr_sync(_make_white_png(), ["en"], {})
        engine._ocr_sync(_make_white_png(), ["en"], {})
        assert mock_easyocr.Reader.call_count == 1

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_ocr_exception_returns_empty(self, mock_easyocr: MagicMock) -> None:
        """OCR engine exception returns empty result."""
        mock_reader = MagicMock()
        mock_reader.readtext.side_effect = RuntimeError("easyocr crashed")
        mock_easyocr.Reader.return_value = mock_reader

        engine = EasyOcrEngine()
        result = engine._ocr_sync(_make_white_png(), ["en"], {})

        assert result.text == ""
        assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestCreateOcrEngine:
    """Tests for create_ocr_engine factory."""

    def test_creates_tesseract(self) -> None:
        engine = create_ocr_engine("tesseract")
        assert isinstance(engine, TesseractOcrEngine)

    def test_creates_tesseract_case_insensitive(self) -> None:
        engine = create_ocr_engine("Tesseract")
        assert isinstance(engine, TesseractOcrEngine)

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_creates_easyocr(self, mock_easyocr: MagicMock) -> None:
        engine = create_ocr_engine("easyocr")
        assert isinstance(engine, EasyOcrEngine)

    @patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_EASYOCR", True)
    @patch("semantiscan.ingestion.enrichment.ocr_engines._easyocr_mod", create=True)
    def test_creates_easyocr_alt_name(self, mock_easyocr: MagicMock) -> None:
        engine = create_ocr_engine("easy_ocr")
        assert isinstance(engine, EasyOcrEngine)

    def test_unknown_engine_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown OCR engine"):
            create_ocr_engine("nonexistent_engine")

    def test_paddleocr_raises_runtime_without_dep(self) -> None:
        """PaddleOCR is a known engine but raises RuntimeError without paddleocr installed."""
        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
            False,
        ):
            with pytest.raises(RuntimeError, match="paddleocr is required"):
                create_ocr_engine("paddleocr")


# ---------------------------------------------------------------------------
# Availability checkers
# ---------------------------------------------------------------------------


class TestAvailabilityCheckers:
    """Tests for has_tesseract / has_easyocr."""

    def test_has_tesseract_returns_bool(self) -> None:
        assert isinstance(has_tesseract(), bool)

    def test_has_easyocr_returns_bool(self) -> None:
        assert isinstance(has_easyocr(), bool)
