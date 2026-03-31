# tests/ingestion/test_language_detector.py
"""
Tests for :mod:`semantiscan.ingestion.enrichment.language_detector`.

Covers:
    - CharRangeLanguageDetector: Latin, Cyrillic, CJK, Arabic, mixed scripts
    - LangdetectLanguageDetector: English, German, French, short text, errors
    - FastTextLanguageDetector: model resolution, missing model, mocked inference
    - Factory: create_language_detector dispatching
    - Protocol compliance: isinstance(detector, LanguageIdentifierProtocol)
    - Edge cases: empty text, whitespace-only, very short text

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §8.1
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.language_detector import (
    CharRangeLanguageDetector,
    LangdetectLanguageDetector,
    create_language_detector,
    has_fasttext,
    has_langdetect,
)
from semantiscan.ingestion.protocols import LanguageIdentifierProtocol, LanguageResult


# ---------------------------------------------------------------------------
# CharRangeLanguageDetector (zero-dependency)
# ---------------------------------------------------------------------------


class TestCharRangeLanguageDetector:
    """Tests for the zero-dependency Unicode script heuristic detector."""

    def setup_method(self) -> None:
        self.detector = CharRangeLanguageDetector()

    def test_protocol_compliance(self) -> None:
        """CharRangeLanguageDetector satisfies LanguageIdentifierProtocol."""
        assert isinstance(self.detector, LanguageIdentifierProtocol)

    def test_latin_text_returns_en(self) -> None:
        """Latin script text returns 'en' as default Latin language."""
        result = asyncio.run(
            self.detector.identify(
                "This is a sample of English text for testing language detection"
            )
        )
        assert result.language == "en"
        assert result.confidence > 0.0
        assert result.confidence <= 0.5  # Capped at 0.5

    def test_cyrillic_text_returns_ru(self) -> None:
        """Cyrillic script text returns 'ru'."""
        result = asyncio.run(
            self.detector.identify(
                "Это пример текста на русском языке для тестирования определения языка"
            )
        )
        assert result.language == "ru"
        assert result.confidence > 0.0

    def test_greek_text_returns_el(self) -> None:
        """Greek script text returns 'el'."""
        result = asyncio.run(
            self.detector.identify(
                "Αυτό είναι ένα δείγμα ελληνικού κειμένου για δοκιμή"
            )
        )
        assert result.language == "el"

    def test_arabic_text_returns_ar(self) -> None:
        """Arabic script text returns 'ar'."""
        result = asyncio.run(
            self.detector.identify(
                "هذا نموذج من النص العربي لاختبار الكشف عن اللغة"
            )
        )
        assert result.language == "ar"

    def test_cjk_text_returns_zh(self) -> None:
        """CJK (Chinese) text returns 'zh'."""
        result = asyncio.run(
            self.detector.identify(
                "这是一个中文文本示例，用于测试语言检测功能的准确性"
            )
        )
        assert result.language == "zh"

    def test_korean_text_returns_ko(self) -> None:
        """Hangul text returns 'ko'."""
        result = asyncio.run(
            self.detector.identify(
                "이것은 언어 감지 테스트를 위한 한국어 텍스트 샘플입니다"
            )
        )
        assert result.language == "ko"

    def test_japanese_hiragana_returns_ja(self) -> None:
        """Hiragana text returns 'ja'."""
        result = asyncio.run(
            self.detector.identify(
                "これはひらがなのテキストです。ことばをしらべます"
            )
        )
        # Should detect hiragana or katakana → ja
        assert result.language == "ja"

    def test_devanagari_returns_hi(self) -> None:
        """Devanagari script text returns 'hi'."""
        result = asyncio.run(
            self.detector.identify(
                "यह हिंदी भाषा के परीक्षण के लिए एक नमूना पाठ है"
            )
        )
        assert result.language == "hi"

    def test_thai_returns_th(self) -> None:
        """Thai script text returns 'th'."""
        result = asyncio.run(
            self.detector.identify(
                "นี่คือตัวอย่างข้อความภาษาไทยสำหรับทดสอบการตรวจจับภาษา"
            )
        )
        assert result.language == "th"

    def test_short_text_returns_undetermined(self) -> None:
        """Text shorter than minimum length returns 'und'."""
        result = asyncio.run(
            self.detector.identify("Hi")
        )
        assert result.language == "und"
        assert result.confidence == 0.0

    def test_empty_text_returns_undetermined(self) -> None:
        """Empty text returns 'und'."""
        result = asyncio.run(
            self.detector.identify("")
        )
        assert result.language == "und"

    def test_whitespace_only_returns_undetermined(self) -> None:
        """Whitespace-only text returns 'und'."""
        result = asyncio.run(
            self.detector.identify("   \n\t  ")
        )
        assert result.language == "und"

    def test_numbers_only_returns_undetermined(self) -> None:
        """Numbers-only text returns 'und' (no letter chars)."""
        result = asyncio.run(
            self.detector.identify("12345678901234567890123456")
        )
        assert result.language == "und"

    def test_confidence_capped_at_half(self) -> None:
        """Confidence is capped at 0.5 for heuristic detector."""
        result = asyncio.run(
            self.detector.identify(
                "A long sample of English text to ensure high script fraction"
            )
        )
        assert result.confidence <= 0.5

    def test_alternatives_populated(self) -> None:
        """Mixed-script text populates alternatives."""
        # Mix Latin and Cyrillic
        result = asyncio.run(
            self.detector.identify(
                "This is English text mixed with русский текст для тестирования"
            )
        )
        assert isinstance(result.alternatives, list)

    def test_result_type(self) -> None:
        """identify() returns LanguageResult."""
        result = asyncio.run(
            self.detector.identify(
                "A sample of text for testing the detector output type"
            )
        )
        assert isinstance(result, LanguageResult)
        assert isinstance(result.language, str)
        assert isinstance(result.confidence, float)
        assert isinstance(result.alternatives, list)


# ---------------------------------------------------------------------------
# LangdetectLanguageDetector
# ---------------------------------------------------------------------------


class TestLangdetectLanguageDetector:
    """Tests for the langdetect-based detector."""

    def setup_method(self) -> None:
        if not has_langdetect():
            pytest.skip("langdetect not installed")
        self.detector = LangdetectLanguageDetector()

    def test_protocol_compliance(self) -> None:
        assert isinstance(self.detector, LanguageIdentifierProtocol)

    def test_english_text(self) -> None:
        result = asyncio.run(
            self.detector.identify(
                "This is a sample of English text for testing language detection"
            )
        )
        assert result.language == "en"
        assert result.confidence > 0.5

    def test_german_text(self) -> None:
        result = asyncio.run(
            self.detector.identify(
                "Dies ist ein Beispieltext auf Deutsch zur Spracherkennung"
            )
        )
        assert result.language == "de"

    def test_french_text(self) -> None:
        result = asyncio.run(
            self.detector.identify(
                "Ceci est un exemple de texte en français pour tester la détection de langue"
            )
        )
        assert result.language == "fr"

    def test_portuguese_text(self) -> None:
        result = asyncio.run(
            self.detector.identify(
                "Este é um exemplo de texto em português para teste de detecção de idioma"
            )
        )
        assert result.language == "pt"

    def test_short_text_returns_undetermined(self) -> None:
        result = asyncio.run(
            self.detector.identify("Hi")
        )
        assert result.language == "und"

    def test_empty_text(self) -> None:
        result = asyncio.run(
            self.detector.identify("")
        )
        assert result.language == "und"

    def test_alternatives_present(self) -> None:
        result = asyncio.run(
            self.detector.identify(
                "This is a longer text sample to check that alternative language "
                "detection results are properly returned in the output structure"
            )
        )
        assert isinstance(result.alternatives, list)

    def test_missing_dependency_raises(self) -> None:
        with patch(
            "semantiscan.ingestion.enrichment.language_detector._HAS_LANGDETECT",
            False,
        ):
            with pytest.raises(RuntimeError, match="langdetect"):
                LangdetectLanguageDetector()


# ---------------------------------------------------------------------------
# FastTextLanguageDetector (mocked — model file not available)
# ---------------------------------------------------------------------------


class TestFastTextLanguageDetector:
    """Tests for FastTextLanguageDetector with mocked dependencies."""

    def test_missing_fasttext_raises(self) -> None:
        """Construction fails if fasttext library is missing."""
        with patch(
            "semantiscan.ingestion.enrichment.language_detector._HAS_FASTTEXT",
            False,
        ):
            from semantiscan.ingestion.enrichment.language_detector import (
                FastTextLanguageDetector,
            )
            with pytest.raises(RuntimeError, match="fasttext"):
                FastTextLanguageDetector(model_path="/tmp/fake-model.bin")

    def test_missing_model_file_raises(self) -> None:
        """Construction fails if model file doesn't exist."""
        if not has_fasttext():
            pytest.skip("fasttext not installed")
        from semantiscan.ingestion.enrichment.language_detector import (
            FastTextLanguageDetector,
        )
        with pytest.raises(FileNotFoundError):
            FastTextLanguageDetector(model_path="/nonexistent/lid.176.bin")

    @patch("semantiscan.ingestion.enrichment.language_detector._HAS_FASTTEXT", True)
    @patch("semantiscan.ingestion.enrichment.language_detector._fasttext_mod", create=True)
    def test_sync_identify_parses_labels(self, mock_ft: MagicMock) -> None:
        """Sync identify correctly strips __label__ prefix from fastText output."""
        mock_model = MagicMock()
        mock_model.predict.return_value = (
            ["__label__en", "__label__de", "__label__fr"],
            [0.95, 0.03, 0.01],
        )
        mock_ft.load_model.return_value = mock_model

        from semantiscan.ingestion.enrichment.language_detector import (
            FastTextLanguageDetector,
        )

        # Provide a "model_path" that we pretend exists
        with patch.object(Path, "is_file", return_value=True):
            detector = FastTextLanguageDetector(model_path="/fake/lid.176.bin")

        result = detector._identify_sync(
            "This is a test of English text for language identification", 3
        )

        assert result.language == "en"
        assert result.confidence > 0.9
        assert len(result.alternatives) == 2
        assert result.alternatives[0][0] == "de"

    @patch("semantiscan.ingestion.enrichment.language_detector._HAS_FASTTEXT", True)
    @patch("semantiscan.ingestion.enrichment.language_detector._fasttext_mod", create=True)
    def test_sync_identify_short_text_returns_und(self, mock_ft: MagicMock) -> None:
        """Short text returns 'und' without calling the model."""
        from semantiscan.ingestion.enrichment.language_detector import (
            FastTextLanguageDetector,
        )

        with patch.object(Path, "is_file", return_value=True):
            detector = FastTextLanguageDetector(model_path="/fake/lid.176.bin")

        result = detector._identify_sync("Hi", 3)
        assert result.language == "und"
        assert result.confidence == 0.0

    @patch("semantiscan.ingestion.enrichment.language_detector._HAS_FASTTEXT", True)
    @patch("semantiscan.ingestion.enrichment.language_detector._fasttext_mod", create=True)
    def test_sync_identify_empty_labels(self, mock_ft: MagicMock) -> None:
        """Empty model output returns 'und'."""
        mock_model = MagicMock()
        mock_model.predict.return_value = ([], [])
        mock_ft.load_model.return_value = mock_model

        from semantiscan.ingestion.enrichment.language_detector import (
            FastTextLanguageDetector,
        )

        with patch.object(Path, "is_file", return_value=True):
            detector = FastTextLanguageDetector(model_path="/fake/lid.176.bin")

        result = detector._identify_sync("Some text that yields no labels  ", 3)
        assert result.language == "und"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestCreateLanguageDetector:
    """Tests for create_language_detector factory."""

    def test_creates_charrange(self) -> None:
        detector = create_language_detector("charrange")
        assert isinstance(detector, CharRangeLanguageDetector)

    def test_creates_charrange_alt_name(self) -> None:
        detector = create_language_detector("heuristic")
        assert isinstance(detector, CharRangeLanguageDetector)

    def test_creates_langdetect(self) -> None:
        if not has_langdetect():
            pytest.skip("langdetect not installed")
        detector = create_language_detector("langdetect")
        assert isinstance(detector, LangdetectLanguageDetector)

    def test_unknown_engine_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown language detector"):
            create_language_detector("polyglot")

    def test_creates_fasttext_raises_without_model(self) -> None:
        """fasttext factory raises if model file is missing."""
        if not has_fasttext():
            pytest.skip("fasttext not installed")
        with pytest.raises(FileNotFoundError):
            create_language_detector("fasttext", model_path="/nonexistent.bin")


# ---------------------------------------------------------------------------
# Availability checkers
# ---------------------------------------------------------------------------


class TestLanguageDetectorAvailability:
    """Tests for has_fasttext / has_langdetect."""

    def test_has_fasttext_returns_bool(self) -> None:
        assert isinstance(has_fasttext(), bool)

    def test_has_langdetect_returns_bool(self) -> None:
        assert isinstance(has_langdetect(), bool)
