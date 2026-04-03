# tests/ingestion/test_paddleocr_engine.py
"""
Tests for :class:`~semantiscan.ingestion.enrichment.ocr_engines.PaddleOcrEngine`.

Mocking strategy:
    PaddleOCR is imported lazily inside ``_get_engine()`` (not at module
    top level) to avoid the ~10-30s PaddlePaddle framework init.  Tests
    inject a mock ``paddleocr`` module via ``patch.dict(sys.modules)`` so
    the lazy ``from paddleocr import PaddleOCR`` resolves to a mock class.

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.ingestion.protocols import OcrEngineProtocol, OcrResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _paddleocr_available(mock_cls=None):
    """Context manager: makes PaddleOCR appear installed via sys.modules."""
    mock_mod = MagicMock()
    if mock_cls is None:
        mock_cls = MagicMock()
    mock_mod.PaddleOCR = mock_cls
    with patch.dict(sys.modules, {"paddleocr": mock_mod}):
        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
            True,
        ):
            yield mock_cls


def _paddle_result_entry(
    text: str, conf: float,
    x0: float = 10, y0: float = 20, x1: float = 100, y1: float = 40,
):
    """Build a single PaddleOCR result entry: [bbox_quad, (text, conf)]."""
    bbox = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return [bbox, (text, conf)]


# ---------------------------------------------------------------------------
# has_paddleocr
# ---------------------------------------------------------------------------


class TestHasPaddleocr:
    def test_returns_bool(self):
        from semantiscan.ingestion.enrichment.ocr_engines import has_paddleocr
        assert isinstance(has_paddleocr(), bool)

    def test_reflects_spec_availability(self):
        from semantiscan.ingestion.enrichment.ocr_engines import has_paddleocr
        assert has_paddleocr() in (True, False)


# ---------------------------------------------------------------------------
# _bcp47_to_paddleocr
# ---------------------------------------------------------------------------


class TestBcp47ToPaddleocr:
    def test_english(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["en"]) == "en"

    def test_chinese_simplified(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["zh"]) == "ch"

    def test_chinese_traditional(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["zh-Hant"]) == "chinese_cht"

    def test_japanese(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["ja"]) == "japan"

    def test_korean(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["ko"]) == "korean"

    def test_german(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["de"]) == "german"

    def test_french(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["fr"]) == "french"

    def test_none_defaults_to_en(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(None) == "en"

    def test_empty_defaults_to_en(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr([]) == "en"

    def test_uses_first_recognized(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["ja", "en"]) == "japan"

    def test_unknown_code_passthrough(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["xx_unknown"]) == "xx_unknown"

    def test_region_subtag_stripped(self):
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["de-AT"]) == "german"


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestPaddleOcrEngineConstruction:
    def test_raises_without_paddleocr(self):
        with patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR", False):
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            with pytest.raises(RuntimeError, match="paddleocr is required"):
                PaddleOcrEngine()

    def test_constructs_with_mock_paddleocr(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            assert PaddleOcrEngine().engine_name == "paddleocr"

    def test_default_languages(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            assert PaddleOcrEngine()._default_languages == ["en"]

    def test_custom_languages(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            assert PaddleOcrEngine(default_languages=["zh", "en"])._default_languages == ["zh", "en"]

    def test_gpu_and_angle_params(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine(use_gpu=True, use_angle_cls=False)
            assert engine._use_gpu is True
            assert engine._use_angle_cls is False


# ---------------------------------------------------------------------------
# Lazy Engine Init
# ---------------------------------------------------------------------------


class TestLazyEngineInit:
    def test_engine_not_created_on_init(self):
        mock_cls = MagicMock()
        with _paddleocr_available(mock_cls):
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            assert engine._engine is None
            mock_cls.assert_not_called()

    def test_engine_created_on_first_get(self):
        mock_cls = MagicMock()
        with _paddleocr_available(mock_cls):
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            engine._get_engine("en")
            mock_cls.assert_called_once_with(
                use_angle_cls=True, lang="en", use_gpu=False, show_log=False,
            )

    def test_engine_reused_for_same_lang(self):
        mock_cls = MagicMock()
        with _paddleocr_available(mock_cls):
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            engine._get_engine("en")
            engine._get_engine("en")
            assert mock_cls.call_count == 1

    def test_engine_recreated_for_different_lang(self):
        mock_cls = MagicMock()
        with _paddleocr_available(mock_cls):
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            engine._get_engine("en")
            engine._get_engine("ch")
            assert mock_cls.call_count == 2


# ---------------------------------------------------------------------------
# Sync OCR (engine pre-injected, bypasses _get_engine)
# ---------------------------------------------------------------------------


class TestOcrSync:
    def _make_engine(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            mock_ocr = MagicMock()
            engine._engine = mock_ocr
            engine._engine_lang = "en"
            return engine, mock_ocr

    def test_parses_standard_result(self):
        engine, mock_ocr = self._make_engine()
        mock_ocr.ocr.return_value = [[
            _paddle_result_entry("Hello", 0.95), _paddle_result_entry("World", 0.87),
        ]]
        result = engine._ocr_sync(b"fake", "en", {})
        assert "Hello" in result.text and "World" in result.text
        assert len(result.word_boxes) == 2

    def test_empty_result(self):
        engine, m = self._make_engine()
        m.ocr.return_value = [[]]
        assert engine._ocr_sync(b"x", "en", {}).text == ""

    def test_none_result(self):
        engine, m = self._make_engine()
        m.ocr.return_value = None
        assert engine._ocr_sync(b"x", "en", {}).text == ""

    def test_ocr_exception_returns_empty(self):
        engine, m = self._make_engine()
        m.ocr.side_effect = RuntimeError("GPU OOM")
        assert engine._ocr_sync(b"x", "en", {}).text == ""

    def test_malformed_entry_skipped(self):
        engine, m = self._make_engine()
        m.ocr.return_value = [[
            _paddle_result_entry("Valid", 0.9), [None, None], [],
            _paddle_result_entry("Also valid", 0.85),
        ]]
        result = engine._ocr_sync(b"x", "en", {})
        assert "Valid" in result.text and "Also valid" in result.text
        assert len(result.word_boxes) == 2

    def test_word_boxes_have_correct_format(self):
        engine, m = self._make_engine()
        m.ocr.return_value = [[_paddle_result_entry("Test", 0.92, 10, 20, 100, 40)]]
        word, x0, y0, x1, y1, conf = engine._ocr_sync(b"x", "en", {}).word_boxes[0]
        assert (word, x0, y0, x1, y1, conf) == ("Test", 10, 20, 100, 40, 0.92)

    def test_confidence_average(self):
        engine, m = self._make_engine()
        m.ocr.return_value = [[_paddle_result_entry("A", 1.0), _paddle_result_entry("B", 0.5)]]
        assert engine._ocr_sync(b"x", "en", {}).confidence == 0.75

    def test_init_failure_returns_empty(self):
        mock_cls = MagicMock(side_effect=RuntimeError("Model download failed"))
        with _paddleocr_available(mock_cls):
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            assert engine._ocr_sync(b"x", "en", {}).text == ""

    def test_text_newline_joined(self):
        engine, m = self._make_engine()
        m.ocr.return_value = [[
            _paddle_result_entry("Line one", 0.9), _paddle_result_entry("Line two", 0.9),
        ]]
        assert engine._ocr_sync(b"x", "en", {}).text == "Line one\nLine two"


# ---------------------------------------------------------------------------
# Async OCR
# ---------------------------------------------------------------------------


class TestAsyncOcr:
    @pytest.mark.asyncio
    async def test_async_ocr_returns_result(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            mock_ocr = MagicMock()
            engine._engine = mock_ocr
            engine._engine_lang = "en"
            mock_ocr.ocr.return_value = [[_paddle_result_entry("Async test", 0.88)]]
            result = await engine.ocr(b"fake")
            assert isinstance(result, OcrResult) and "Async test" in result.text

    @pytest.mark.asyncio
    async def test_async_ocr_passes_languages(self):
        mock_cls = MagicMock()
        mock_cls.return_value.ocr.return_value = [[]]
        with _paddleocr_available(mock_cls):
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            engine = PaddleOcrEngine()
            await engine.ocr(b"fake", languages=["zh"])
            assert mock_cls.call_args.kwargs["lang"] == "ch"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestFactory:
    def test_paddleocr_name(self):
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR", False):
            with pytest.raises(RuntimeError, match="paddleocr is required"):
                create_ocr_engine("paddleocr")

    def test_paddle_alias(self):
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR", False):
            with pytest.raises(RuntimeError, match="paddleocr is required"):
                create_ocr_engine("paddle")

    def test_paddle_ocr_alias(self):
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with patch("semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR", False):
            with pytest.raises(RuntimeError, match="paddleocr is required"):
                create_ocr_engine("paddle_ocr")

    def test_unknown_engine(self):
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with pytest.raises(ValueError, match="Unknown OCR engine"):
            create_ocr_engine("nonexistent_engine")

    def test_error_message_includes_paddleocr(self):
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with pytest.raises(ValueError, match="paddleocr"):
            create_ocr_engine("nonexistent_engine")

    def test_factory_with_mocked_paddleocr(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine, create_ocr_engine
            assert isinstance(create_ocr_engine("paddleocr"), PaddleOcrEngine)


# ---------------------------------------------------------------------------
# Protocol Compliance
# ---------------------------------------------------------------------------


class TestProtocolCompliance:
    def test_engine_name_property(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            assert PaddleOcrEngine().engine_name == "paddleocr"

    def test_has_ocr_method(self):
        with _paddleocr_available():
            from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
            assert asyncio.iscoroutinefunction(PaddleOcrEngine().ocr)
