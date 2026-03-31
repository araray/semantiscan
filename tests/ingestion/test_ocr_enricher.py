# tests/ingestion/test_ocr_enricher.py
"""
Tests for :mod:`semantiscan.ingestion.enrichment.ocr_enricher`.

Covers:
    - enrich_with_ocr: PDF scanned page OCR, non-PDF format fallback,
      block updating, page confidence tracking, error handling
    - enrich_with_language_detection: per-block LID, document-level
      aggregation, short text skipping, pre-set language preservation
    - Graceful degradation: missing source file, PyMuPDF unavailable,
      OCR engine failures

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1, §8.1, §18.1, §19
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.ocr_enricher import (
    enrich_with_language_detection,
    enrich_with_ocr,
)
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
    PageInfo,
    SourceLocation,
)
from semantiscan.ingestion.protocols import LanguageResult, OcrResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_doc_ir(
    *,
    format: DocumentFormat = DocumentFormat.PDF,
    pages: list[PageInfo] | None = None,
    blocks: list[Block] | None = None,
) -> DocumentIR:
    """Create a minimal DocumentIR for testing."""
    return DocumentIR(
        doc_id="test-doc-001",
        source_path="/tmp/test.pdf",
        format=format,
        content_hash="abc123",
        pages=pages or [],
        blocks=blocks or [],
    )


def _make_scanned_page(page_idx: int) -> PageInfo:
    """Create a scanned PageInfo (has_text_layer=False)."""
    return PageInfo(
        page_index=page_idx,
        width=612.0,
        height=792.0,
        has_text_layer=False,
    )


def _make_digital_page(page_idx: int) -> PageInfo:
    """Create a digital text PageInfo."""
    return PageInfo(
        page_index=page_idx,
        width=612.0,
        height=792.0,
        has_text_layer=True,
    )


def _make_ocr_block(page_idx: int) -> Block:
    """Create a placeholder block needing OCR."""
    return Block(
        block_id=f"pdf-p{page_idx:04d}-b0000",
        block_type=BlockType.PARAGRAPH,
        text="",
        confidence=0.0,
        loc=SourceLocation(page_index=page_idx),
        properties={"needs_ocr": True},
    )


def _make_text_block(block_id: str, text: str, lang: str | None = None) -> Block:
    """Create a text block for LID testing."""
    return Block(
        block_id=block_id,
        block_type=BlockType.PARAGRAPH,
        text=text,
        language=lang,
    )


class MockOcrEngine:
    """Mock OCR engine for testing."""

    def __init__(
        self,
        text: str = "OCR extracted text",
        confidence: float = 0.85,
        should_fail: bool = False,
    ) -> None:
        self._text = text
        self._confidence = confidence
        self._should_fail = should_fail

    @property
    def engine_name(self) -> str:
        return "mock_ocr"

    async def ocr(
        self,
        image: bytes,
        *,
        languages: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> OcrResult:
        if self._should_fail:
            raise RuntimeError("Mock OCR failure")
        return OcrResult(
            text=self._text,
            confidence=self._confidence,
        )


class MockLanguageDetector:
    """Mock language detector for testing."""

    def __init__(
        self,
        language: str = "en",
        confidence: float = 0.95,
        should_fail: bool = False,
    ) -> None:
        self._language = language
        self._confidence = confidence
        self._should_fail = should_fail

    async def identify(
        self,
        text: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> LanguageResult:
        if self._should_fail:
            raise RuntimeError("Mock LID failure")
        return LanguageResult(
            language=self._language,
            confidence=self._confidence,
        )


# ---------------------------------------------------------------------------
# enrich_with_ocr — PDF pages
# ---------------------------------------------------------------------------


class TestEnrichWithOcrPdf:
    """Tests for OCR enrichment on PDF DocumentIR."""

    def test_no_scanned_pages_noop(self) -> None:
        """No scanned pages → no OCR performed."""
        doc = _make_doc_ir(
            pages=[_make_digital_page(0), _make_digital_page(1)],
        )
        engine = MockOcrEngine()
        stats = asyncio.run(
            enrich_with_ocr(doc, engine)
        )
        assert stats["pages_ocrd"] == 0
        assert stats["blocks_updated"] == 0

    @patch("semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF", False)
    def test_no_pymupdf_warns(self) -> None:
        """Missing PyMuPDF emits warning, doesn't crash."""
        doc = _make_doc_ir(
            pages=[_make_scanned_page(0)],
        )
        engine = MockOcrEngine()
        stats = asyncio.run(
            enrich_with_ocr(doc, engine)
        )
        assert stats["pages_ocrd"] == 0
        assert any("PyMuPDF" in w for w in doc.extraction_warnings)

    def test_missing_source_file_warns(self) -> None:
        """Missing source file emits warning."""
        doc = _make_doc_ir(
            pages=[_make_scanned_page(0)],
        )
        doc.source_path = "/nonexistent/fake.pdf"
        engine = MockOcrEngine()
        stats = asyncio.run(
            enrich_with_ocr(doc, engine, source_path="/nonexistent/fake.pdf")
        )
        assert stats["pages_ocrd"] == 0
        assert any("not found" in w for w in doc.extraction_warnings)

    @patch.object(Path, "is_file", return_value=True)
    @patch("semantiscan.ingestion.enrichment.ocr_enricher.fitz")
    @patch("semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF", True)
    def test_ocr_updates_placeholder_blocks(self, mock_fitz: MagicMock, mock_is_file: MagicMock) -> None:
        """OCR text replaces placeholder block text."""
        # Setup mock PDF document
        mock_page = MagicMock()
        mock_pixmap = MagicMock()
        mock_pixmap.tobytes.return_value = b"fake-png-bytes"
        mock_page.get_pixmap.return_value = mock_pixmap
        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix = MagicMock()

        placeholder = _make_ocr_block(0)
        doc = _make_doc_ir(
            pages=[_make_scanned_page(0)],
            blocks=[placeholder],
        )

        engine = MockOcrEngine(text="Recognized text from scan", confidence=0.88)
        stats = asyncio.run(
            enrich_with_ocr(doc, engine, source_path=Path("/tmp/test.pdf"))
        )

        assert stats["pages_ocrd"] == 1
        assert stats["blocks_updated"] == 1
        assert placeholder.text == "Recognized text from scan"
        assert placeholder.confidence == 0.88
        assert placeholder.properties.get("ocr_engine") == "mock_ocr"
        assert "needs_ocr" not in placeholder.properties

    @patch.object(Path, "is_file", return_value=True)
    @patch("semantiscan.ingestion.enrichment.ocr_enricher.fitz")
    @patch("semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF", True)
    def test_ocr_updates_page_info(self, mock_fitz: MagicMock, mock_is_file: MagicMock) -> None:
        """OCR updates PageInfo.has_text_layer and ocr_confidence."""
        mock_page = MagicMock()
        mock_pixmap = MagicMock()
        mock_pixmap.tobytes.return_value = b"fake-png-bytes"
        mock_page.get_pixmap.return_value = mock_pixmap
        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix = MagicMock()

        page_info = _make_scanned_page(0)
        placeholder = _make_ocr_block(0)
        doc = _make_doc_ir(pages=[page_info], blocks=[placeholder])

        engine = MockOcrEngine(confidence=0.92)
        asyncio.run(
            enrich_with_ocr(doc, engine, source_path=Path("/tmp/test.pdf"))
        )

        assert page_info.has_text_layer is True
        assert page_info.ocr_confidence == 0.92

    @patch.object(Path, "is_file", return_value=True)
    @patch("semantiscan.ingestion.enrichment.ocr_enricher.fitz")
    @patch("semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF", True)
    def test_low_confidence_warning(self, mock_fitz: MagicMock, mock_is_file: MagicMock) -> None:
        """Low OCR confidence emits extraction warning."""
        mock_page = MagicMock()
        mock_pixmap = MagicMock()
        mock_pixmap.tobytes.return_value = b"fake-png-bytes"
        mock_page.get_pixmap.return_value = mock_pixmap
        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix = MagicMock()

        doc = _make_doc_ir(
            pages=[_make_scanned_page(0)],
            blocks=[_make_ocr_block(0)],
        )

        engine = MockOcrEngine(confidence=0.15)  # Below threshold
        stats = asyncio.run(
            enrich_with_ocr(doc, engine, source_path=Path("/tmp/test.pdf"))
        )

        assert stats["low_confidence_pages"] == 1
        assert any("low confidence" in w for w in doc.extraction_warnings)

    @patch.object(Path, "is_file", return_value=True)
    @patch("semantiscan.ingestion.enrichment.ocr_enricher.fitz")
    @patch("semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF", True)
    def test_ocr_engine_failure_continues(self, mock_fitz: MagicMock, mock_is_file: MagicMock) -> None:
        """OCR engine failure on one page doesn't abort others."""
        mock_page = MagicMock()
        mock_pixmap = MagicMock()
        mock_pixmap.tobytes.return_value = b"fake-png-bytes"
        mock_page.get_pixmap.return_value = mock_pixmap
        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=2)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix = MagicMock()

        doc = _make_doc_ir(
            pages=[_make_scanned_page(0), _make_scanned_page(1)],
            blocks=[_make_ocr_block(0), _make_ocr_block(1)],
        )

        engine = MockOcrEngine(should_fail=True)
        stats = asyncio.run(
            enrich_with_ocr(doc, engine, source_path=Path("/tmp/test.pdf"))
        )

        assert stats["errors"] == 2
        assert stats["pages_ocrd"] == 0

    @patch("semantiscan.ingestion.enrichment.ocr_enricher.fitz")
    @patch("semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF", True)
    def test_stats_have_duration(self, mock_fitz: MagicMock) -> None:
        """Stats dict includes duration_ms."""
        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=0)
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix = MagicMock()

        doc = _make_doc_ir(pages=[])
        engine = MockOcrEngine()
        stats = asyncio.run(
            enrich_with_ocr(doc, engine)
        )
        assert "duration_ms" in stats
        assert isinstance(stats["duration_ms"], float)

    @patch.object(Path, "is_file", return_value=True)
    @patch("semantiscan.ingestion.enrichment.ocr_enricher.fitz")
    @patch("semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF", True)
    def test_extraction_stats_updated(self, mock_fitz: MagicMock, mock_is_file: MagicMock) -> None:
        """doc_ir.extraction_stats is updated with OCR metadata."""
        mock_page = MagicMock()
        mock_pixmap = MagicMock()
        mock_pixmap.tobytes.return_value = b"fake-png-bytes"
        mock_page.get_pixmap.return_value = mock_pixmap
        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix = MagicMock()

        doc = _make_doc_ir(
            pages=[_make_scanned_page(0)],
            blocks=[_make_ocr_block(0)],
        )
        engine = MockOcrEngine()
        asyncio.run(
            enrich_with_ocr(doc, engine, source_path=Path("/tmp/test.pdf"))
        )

        assert doc.extraction_stats["ocr_engine"] == "mock_ocr"
        assert doc.extraction_stats["ocr_pages"] == 1


# ---------------------------------------------------------------------------
# enrich_with_ocr — non-PDF formats
# ---------------------------------------------------------------------------


class TestEnrichWithOcrNonPdf:
    """Tests for OCR enrichment on non-PDF formats."""

    def test_non_pdf_with_marked_blocks_warns(self) -> None:
        """Non-PDF documents with needs_ocr blocks emit a warning."""
        block = Block(
            block_id="djvu-p0000-b0000",
            block_type=BlockType.PARAGRAPH,
            text="",
            properties={"needs_ocr": True},
        )
        doc = _make_doc_ir(format=DocumentFormat.DJVU, blocks=[block])
        engine = MockOcrEngine()
        stats = asyncio.run(
            enrich_with_ocr(doc, engine)
        )
        assert stats["pages_ocrd"] == 0
        assert any("rasterization" in w for w in doc.extraction_warnings)

    def test_non_pdf_no_marked_blocks_noop(self) -> None:
        """Non-PDF with no needs_ocr blocks is a noop."""
        block = _make_text_block("b1", "Some text")
        doc = _make_doc_ir(format=DocumentFormat.HTML, blocks=[block])
        engine = MockOcrEngine()
        stats = asyncio.run(
            enrich_with_ocr(doc, engine)
        )
        assert stats["pages_ocrd"] == 0
        assert stats["blocks_updated"] == 0


# ---------------------------------------------------------------------------
# enrich_with_language_detection
# ---------------------------------------------------------------------------


class TestEnrichWithLanguageDetection:
    """Tests for language detection enrichment."""

    def test_detects_language_on_blocks(self) -> None:
        """LID sets block.language on text blocks."""
        blocks = [
            _make_text_block("b1", "This is a sample of English text for language detection testing purposes"),
            _make_text_block("b2", "Dies ist ein Beispieltext auf Deutsch für Spracherkennung testen"),
        ]
        doc = _make_doc_ir(blocks=blocks)

        detector = MockLanguageDetector(language="en")
        stats = asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        assert stats["blocks_detected"] == 2
        assert blocks[0].language == "en"
        assert blocks[1].language == "en"

    def test_skips_short_blocks(self) -> None:
        """Blocks shorter than min_text_length are skipped."""
        blocks = [
            _make_text_block("b1", "Hi"),  # Too short
            _make_text_block("b2", "This is a longer text that should be analyzed"),
        ]
        doc = _make_doc_ir(blocks=blocks)

        detector = MockLanguageDetector()
        stats = asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        assert stats["blocks_skipped"] >= 1
        assert blocks[0].language is None

    def test_preserves_preset_language(self) -> None:
        """Blocks with language already set are not re-detected."""
        block = _make_text_block("b1", "This is text with preset language", lang="fr")
        doc = _make_doc_ir(blocks=[block])

        detector = MockLanguageDetector(language="en")
        stats = asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        # Should not overwrite the preset "fr"
        assert block.language == "fr"

    def test_sets_document_primary_language(self) -> None:
        """Aggregates block languages to set doc_ir.language_primary."""
        blocks = [
            _make_text_block("b1", "English text sample for testing language aggregation"),
            _make_text_block("b2", "Another English text for majority vote calculation"),
        ]
        doc = _make_doc_ir(blocks=blocks)
        assert doc.language_primary is None

        detector = MockLanguageDetector(language="en")
        asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        assert doc.language_primary == "en"
        assert doc.catalog.language_primary == "en"

    def test_does_not_overwrite_existing_primary(self) -> None:
        """If doc_ir.language_primary is already set, don't overwrite."""
        blocks = [
            _make_text_block("b1", "Text block for testing with preset doc language"),
        ]
        doc = _make_doc_ir(blocks=blocks)
        doc.language_primary = "pt"

        detector = MockLanguageDetector(language="en")
        asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        assert doc.language_primary == "pt"  # Unchanged

    def test_lid_failure_continues(self) -> None:
        """LID failure on one block doesn't abort others."""
        blocks = [
            _make_text_block("b1", "First block of text that is long enough to detect"),
            _make_text_block("b2", "Second block of text that is also long enough here"),
        ]
        doc = _make_doc_ir(blocks=blocks)

        detector = MockLanguageDetector(should_fail=True)
        stats = asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        # Both blocks fail, but no exception raised
        assert stats["blocks_detected"] == 0

    def test_stats_have_duration(self) -> None:
        """Stats dict includes duration_ms."""
        doc = _make_doc_ir(blocks=[])
        detector = MockLanguageDetector()
        stats = asyncio.run(
            enrich_with_language_detection(doc, detector)
        )
        assert "duration_ms" in stats
        assert isinstance(stats["duration_ms"], float)

    def test_languages_found_in_stats(self) -> None:
        """Stats include a languages_found counter."""
        blocks = [
            _make_text_block("b1", "Text block one long enough for language detection tests"),
            _make_text_block("b2", "Text block two also long enough for detection testing"),
        ]
        doc = _make_doc_ir(blocks=blocks)

        detector = MockLanguageDetector(language="en")
        stats = asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        assert "en" in stats["languages_found"]

    def test_empty_doc_noop(self) -> None:
        """Empty document is a noop."""
        doc = _make_doc_ir(blocks=[])
        detector = MockLanguageDetector()
        stats = asyncio.run(
            enrich_with_language_detection(doc, detector)
        )
        assert stats["blocks_detected"] == 0

    def test_lid_confidence_stored_in_properties(self) -> None:
        """LID confidence is stored in block.properties."""
        blocks = [
            _make_text_block("b1", "A longer text block for testing LID confidence storage property"),
        ]
        doc = _make_doc_ir(blocks=blocks)

        detector = MockLanguageDetector(language="en", confidence=0.97)
        asyncio.run(
            enrich_with_language_detection(doc, detector)
        )

        assert blocks[0].properties["lid_confidence"] == 0.97
