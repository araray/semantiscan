# tests/ingestion/test_paddleocr_engine.py
"""
Tests for :class:`~semantiscan.ingestion.enrichment.ocr_engines.PaddleOcrEngine`.

Covers:
    - Availability detection (has_paddleocr)
    - BCP47 → PaddleOCR language mapping (_bcp47_to_paddleocr)
    - Construction: missing dep raises, default languages, GPU/angle params
    - Lazy engine init: creates on first call, reuses on same lang, recreates on diff
    - Sync OCR: parses PaddleOCR result format (bbox quad + (text, conf))
    - Async OCR: thread executor delegation, language passthrough
    - Error handling: init failure, OCR failure, empty results, malformed entries
    - Factory: create_ocr_engine("paddleocr") dispatching + aliases
    - Protocol compliance: isinstance(engine, OcrEngineProtocol)

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from typing import Any
from unittest.mock import MagicMock, patch, call

import pytest

from semantiscan.ingestion.protocols import OcrEngineProtocol, OcrResult


# ---------------------------------------------------------------------------
# Helpers: mock PaddleOCR module
# ---------------------------------------------------------------------------


def _make_mock_paddleocr_module():
    """Build a mock paddleocr module with a PaddleOCR class."""
    mod = MagicMock()
    mock_cls = MagicMock()
    mod.PaddleOCR = mock_cls
    return mod, mock_cls


def _paddle_result_entry(
    text: str, conf: float,
    x0: float = 10, y0: float = 20, x1: float = 100, y1: float = 40,
):
    """Build a single PaddleOCR result entry: [bbox_quad, (text, conf)]."""
    bbox = [
        [x0, y0], [x1, y0], [x1, y1], [x0, y1],
    ]
    return [bbox, (text, conf)]


# ---------------------------------------------------------------------------
# has_paddleocr
# ---------------------------------------------------------------------------


class TestHasPaddleocr:
    """Tests for has_paddleocr() availability detection."""

    def test_returns_bool(self):
        """has_paddleocr returns a bool."""
        from semantiscan.ingestion.enrichment.ocr_engines import has_paddleocr
        assert isinstance(has_paddleocr(), bool)

    def test_false_when_not_installed(self):
        """Without paddleocr installed, returns False."""
        from semantiscan.ingestion.enrichment.ocr_engines import has_paddleocr
        # In test environment, paddleocr is not installed
        assert has_paddleocr() is False


# ---------------------------------------------------------------------------
# _bcp47_to_paddleocr
# ---------------------------------------------------------------------------


class TestBcp47ToPaddleocr:
    """Tests for BCP47 → PaddleOCR language code conversion."""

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
        """When multiple codes given, uses first recognized one."""
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["ja", "en"]) == "japan"

    def test_unknown_code_passthrough(self):
        """Unknown codes are passed through as-is."""
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["xx_unknown"]) == "xx_unknown"

    def test_region_subtag_stripped(self):
        """Region subtag is stripped to match base language."""
        from semantiscan.ingestion.enrichment.ocr_engines import _bcp47_to_paddleocr
        assert _bcp47_to_paddleocr(["de-AT"]) == "german"


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestPaddleOcrEngineConstruction:
    """Tests for PaddleOcrEngine construction."""

    def test_raises_without_paddleocr(self):
        """Raises RuntimeError if paddleocr is not installed."""
        from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine

        # paddleocr is not installed in test environment
        with pytest.raises(RuntimeError, match="paddleocr is required"):
            PaddleOcrEngine()

    def test_constructs_with_mock_paddleocr(self):
        """Constructs successfully when paddleocr is mocked as available."""
        mock_mod, mock_cls = _make_mock_paddleocr_module()

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine()
                    assert engine.engine_name == "paddleocr"

    def test_default_languages(self):
        """Default languages is ['en']."""
        mock_mod, mock_cls = _make_mock_paddleocr_module()

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine()
                    assert engine._default_languages == ["en"]

    def test_custom_languages(self):
        """Custom default languages are stored."""
        mock_mod, mock_cls = _make_mock_paddleocr_module()

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine(default_languages=["zh", "en"])
                    assert engine._default_languages == ["zh", "en"]

    def test_gpu_and_angle_params(self):
        """GPU and angle_cls params are stored."""
        mock_mod, mock_cls = _make_mock_paddleocr_module()

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine(use_gpu=True, use_angle_cls=False)
                    assert engine._use_gpu is True
                    assert engine._use_angle_cls is False


# ---------------------------------------------------------------------------
# Lazy Engine Init
# ---------------------------------------------------------------------------


class TestLazyEngineInit:
    """Tests for lazy PaddleOCR engine initialization."""

    def _make_engine(self, mock_cls):
        """Helper to build a PaddleOcrEngine with mock deps."""
        mock_mod = MagicMock()
        mock_mod.PaddleOCR = mock_cls

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    return PaddleOcrEngine()

    def test_engine_not_created_on_init(self):
        """Engine is not created during __init__."""
        mock_cls = MagicMock()
        engine = self._make_engine(mock_cls)
        assert engine._engine is None
        mock_cls.assert_not_called()

    def test_engine_created_on_first_get(self):
        """Engine is created on first _get_engine call."""
        mock_cls = MagicMock()
        engine = self._make_engine(mock_cls)

        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
            mock_cls,
        ):
            result = engine._get_engine("en")
            mock_cls.assert_called_once_with(
                use_angle_cls=True,
                lang="en",
                use_gpu=False,
                show_log=False,
            )

    def test_engine_reused_for_same_lang(self):
        """Same language reuses the cached engine."""
        mock_cls = MagicMock()
        engine = self._make_engine(mock_cls)

        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
            mock_cls,
        ):
            engine._get_engine("en")
            engine._get_engine("en")
            assert mock_cls.call_count == 1

    def test_engine_recreated_for_different_lang(self):
        """Different language creates a new engine."""
        mock_cls = MagicMock()
        engine = self._make_engine(mock_cls)

        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
            mock_cls,
        ):
            engine._get_engine("en")
            engine._get_engine("ch")
            assert mock_cls.call_count == 2


# ---------------------------------------------------------------------------
# Sync OCR
# ---------------------------------------------------------------------------


class TestOcrSync:
    """Tests for PaddleOcrEngine._ocr_sync."""

    def _make_engine_with_mock(self):
        """Build engine with a controllable mock OCR."""
        mock_cls = MagicMock()
        mock_mod = MagicMock()
        mock_mod.PaddleOCR = mock_cls

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine()
                    # Inject a pre-built mock engine
                    mock_ocr = MagicMock()
                    engine._engine = mock_ocr
                    engine._engine_lang = "en"
                    return engine, mock_ocr

    def test_parses_standard_result(self):
        """Parses standard PaddleOCR output format."""
        engine, mock_ocr = self._make_engine_with_mock()

        mock_ocr.ocr.return_value = [[
            _paddle_result_entry("Hello", 0.95, 10, 20, 100, 40),
            _paddle_result_entry("World", 0.87, 10, 50, 100, 70),
        ]]

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert isinstance(result, OcrResult)
        assert "Hello" in result.text
        assert "World" in result.text
        assert 0.87 <= result.confidence <= 0.95
        assert len(result.word_boxes) == 2

    def test_empty_result(self):
        """Empty PaddleOCR output returns empty OcrResult."""
        engine, mock_ocr = self._make_engine_with_mock()
        mock_ocr.ocr.return_value = [[]]

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert result.text == ""
        assert result.confidence == 0.0

    def test_none_result(self):
        """None PaddleOCR output returns empty OcrResult."""
        engine, mock_ocr = self._make_engine_with_mock()
        mock_ocr.ocr.return_value = None

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert result.text == ""
        assert result.confidence == 0.0

    def test_ocr_exception_returns_empty(self):
        """OCR engine exception returns empty OcrResult gracefully."""
        engine, mock_ocr = self._make_engine_with_mock()
        mock_ocr.ocr.side_effect = RuntimeError("GPU OOM")

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert result.text == ""
        assert result.confidence == 0.0

    def test_malformed_entry_skipped(self):
        """Malformed entries are skipped without crashing."""
        engine, mock_ocr = self._make_engine_with_mock()

        mock_ocr.ocr.return_value = [[
            _paddle_result_entry("Valid", 0.90),
            [None, None],  # malformed
            [],  # empty
            _paddle_result_entry("Also valid", 0.85),
        ]]

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert "Valid" in result.text
        assert "Also valid" in result.text
        assert len(result.word_boxes) == 2

    def test_word_boxes_have_correct_format(self):
        """Word boxes are (text, x0, y0, x1, y1, conf) tuples."""
        engine, mock_ocr = self._make_engine_with_mock()

        mock_ocr.ocr.return_value = [[
            _paddle_result_entry("Test", 0.92, 10.0, 20.0, 100.0, 40.0),
        ]]

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert len(result.word_boxes) == 1
        word, x0, y0, x1, y1, conf = result.word_boxes[0]
        assert word == "Test"
        assert x0 == 10.0
        assert y0 == 20.0
        assert x1 == 100.0
        assert y1 == 40.0
        assert conf == 0.92

    def test_confidence_average(self):
        """Confidence is the average of all entry confidences."""
        engine, mock_ocr = self._make_engine_with_mock()

        mock_ocr.ocr.return_value = [[
            _paddle_result_entry("A", 1.0),
            _paddle_result_entry("B", 0.5),
        ]]

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert result.confidence == 0.75

    def test_init_failure_returns_empty(self):
        """Engine init failure returns empty OcrResult."""
        mock_cls = MagicMock()
        mock_mod = MagicMock()
        mock_mod.PaddleOCR = mock_cls

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    mock_cls.side_effect = RuntimeError("Model download failed")
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine()
                    engine._engine = None
                    engine._engine_lang = None
                    result = engine._ocr_sync(b"fake", "en", {})
                    assert result.text == ""

    def test_text_newline_joined(self):
        """Multi-entry results are newline-joined."""
        engine, mock_ocr = self._make_engine_with_mock()

        mock_ocr.ocr.return_value = [[
            _paddle_result_entry("Line one", 0.9),
            _paddle_result_entry("Line two", 0.9),
        ]]

        result = engine._ocr_sync(b"fake_png", "en", {})
        assert "Line one\nLine two" == result.text


# ---------------------------------------------------------------------------
# Async OCR
# ---------------------------------------------------------------------------


class TestAsyncOcr:
    """Tests for PaddleOcrEngine.ocr async method."""

    def _make_engine_with_mock(self):
        """Build engine with a controllable mock OCR."""
        mock_cls = MagicMock()
        mock_mod = MagicMock()
        mock_mod.PaddleOCR = mock_cls

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine()
                    mock_ocr = MagicMock()
                    engine._engine = mock_ocr
                    engine._engine_lang = "en"
                    return engine, mock_ocr

    @pytest.mark.asyncio
    async def test_async_ocr_returns_result(self):
        """Async ocr() returns OcrResult."""
        engine, mock_ocr = self._make_engine_with_mock()
        mock_ocr.ocr.return_value = [[
            _paddle_result_entry("Async test", 0.88),
        ]]

        result = await engine.ocr(b"fake_img")
        assert isinstance(result, OcrResult)
        assert "Async test" in result.text

    @pytest.mark.asyncio
    async def test_async_ocr_passes_languages(self):
        """Languages are converted and passed to the engine."""
        engine, mock_ocr = self._make_engine_with_mock()
        mock_ocr.ocr.return_value = [[]]

        # Reset engine so _get_engine is called with the right lang
        engine._engine = None
        engine._engine_lang = None

        with patch(
            "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
        ) as new_cls:
            new_cls.return_value = mock_ocr
            await engine.ocr(b"fake_img", languages=["zh"])
            new_cls.assert_called_once()
            assert new_cls.call_args.kwargs["lang"] == "ch"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestFactory:
    """Tests for create_ocr_engine with PaddleOCR."""

    def test_paddleocr_name(self):
        """create_ocr_engine('paddleocr') routes correctly."""
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with pytest.raises(RuntimeError, match="paddleocr is required"):
            create_ocr_engine("paddleocr")

    def test_paddle_alias(self):
        """create_ocr_engine('paddle') routes correctly."""
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with pytest.raises(RuntimeError, match="paddleocr is required"):
            create_ocr_engine("paddle")

    def test_paddle_ocr_alias(self):
        """create_ocr_engine('paddle_ocr') routes correctly."""
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with pytest.raises(RuntimeError, match="paddleocr is required"):
            create_ocr_engine("paddle_ocr")

    def test_unknown_engine(self):
        """Unknown engine name raises ValueError."""
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with pytest.raises(ValueError, match="Unknown OCR engine"):
            create_ocr_engine("nonexistent_engine")

    def test_error_message_includes_paddleocr(self):
        """Error message for unknown engine lists paddleocr."""
        from semantiscan.ingestion.enrichment.ocr_engines import create_ocr_engine
        with pytest.raises(ValueError, match="paddleocr"):
            create_ocr_engine("nonexistent_engine")

    def test_factory_with_mocked_paddleocr(self):
        """Factory creates PaddleOcrEngine when paddleocr is mocked."""
        mock_mod, mock_cls = _make_mock_paddleocr_module()

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import (
                        PaddleOcrEngine,
                        create_ocr_engine,
                    )
                    engine = create_ocr_engine("paddleocr")
                    assert isinstance(engine, PaddleOcrEngine)


# ---------------------------------------------------------------------------
# Protocol Compliance
# ---------------------------------------------------------------------------


class TestProtocolCompliance:
    """Tests for OcrEngineProtocol compliance."""

    def test_engine_name_property(self):
        """engine_name returns 'paddleocr'."""
        mock_mod, mock_cls = _make_mock_paddleocr_module()

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine()
                    assert engine.engine_name == "paddleocr"

    def test_has_ocr_method(self):
        """Engine has async ocr() method."""
        mock_mod, mock_cls = _make_mock_paddleocr_module()

        with patch.dict(sys.modules, {"paddleocr": mock_mod}):
            with patch(
                "semantiscan.ingestion.enrichment.ocr_engines._HAS_PADDLEOCR",
                True,
            ):
                with patch(
                    "semantiscan.ingestion.enrichment.ocr_engines._PaddleOCR",
                    mock_cls,
                ):
                    from semantiscan.ingestion.enrichment.ocr_engines import PaddleOcrEngine
                    engine = PaddleOcrEngine()
                    assert hasattr(engine, "ocr")
                    assert asyncio.iscoroutinefunction(engine.ocr)
