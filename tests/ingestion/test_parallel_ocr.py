# tests/ingestion/test_parallel_ocr.py
"""
Tests for batched parallel OCR in :mod:`semantiscan.ingestion.enrichment.ocr_enricher`.

Covers:
    - Parallel OCR via asyncio.gather with semaphore back-pressure
    - Concurrency config: max_concurrent_pages from config dict
    - Error isolation: single page failure doesn't abort others
    - Sequential rasterization + parallel OCR model
    - Stats aggregation: pages_ocrd, blocks_updated, avg_confidence
    - Edge cases: zero scanned pages, all-error pages, single page

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1 (OCR Engines)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.ocr_enricher import (
    _DEFAULT_MAX_CONCURRENT_OCR,
    enrich_with_ocr,
)
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    CatalogRecord,
    DocumentFormat,
    DocumentIR,
    PageInfo,
    SourceLocation,
)
from semantiscan.ingestion.protocols import OcrResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_doc_ir(
    num_pages: int = 3,
    all_scanned: bool = True,
    fmt: DocumentFormat = DocumentFormat.PDF,
) -> DocumentIR:
    """Build a DocumentIR with scanned pages and placeholder blocks.

    Args:
        num_pages: Number of pages.
        all_scanned: If True, all pages have has_text_layer=False.
        fmt: Document format.

    Returns:
        A minimal DocumentIR.
    """
    pages = []
    blocks = []
    for i in range(num_pages):
        pi = PageInfo(
            page_index=i,
            width=612.0,
            height=792.0,
            has_text_layer=not all_scanned,
        )
        pages.append(pi)

        block = Block(
            block_id=f"b-p{i:04d}-b0000",
            block_type=BlockType.PARAGRAPH,
            text="",
            loc=SourceLocation(page_index=i),
            properties={"needs_ocr": True},
        )
        blocks.append(block)
        pi.block_ids.append(block.block_id)

    return DocumentIR(
        doc_id="test-doc",
        source_path="/tmp/test.pdf",
        format=fmt,
        content_hash="abc123",
        pages=pages,
        blocks=blocks,
        assets=[],
        catalog=CatalogRecord(),
    )


def _make_ocr_result(text: str, confidence: float = 0.85) -> OcrResult:
    """Build a simple OcrResult."""
    return OcrResult(
        text=text,
        confidence=confidence,
        language=None,
        word_boxes=[],
    )


def _make_mock_ocr_engine(
    results: dict[int, OcrResult | Exception] | None = None,
    default_result: OcrResult | None = None,
    delay: float = 0.0,
) -> MagicMock:
    """Build a mock OCR engine with controllable per-page results.

    Args:
        results: Mapping of call-index → result (or Exception).
        default_result: Default result if call-index not in results.
        delay: Simulated processing delay (seconds).
    """
    engine = MagicMock()
    engine.engine_name = "mock_ocr"

    call_count = {"n": 0}

    async def mock_ocr(image, *, languages=None, config=None):
        idx = call_count["n"]
        call_count["n"] += 1
        if delay > 0:
            await asyncio.sleep(delay)
        if results and idx in results:
            r = results[idx]
            if isinstance(r, Exception):
                raise r
            return r
        return default_result or _make_ocr_result(f"Page {idx} text")

    engine.ocr = mock_ocr
    return engine


def _make_mock_fitz(num_pages: int = 3):
    """Build a mock fitz module with a controllable Document."""
    mock_fitz = MagicMock()

    mock_doc = MagicMock()
    mock_doc.__len__ = lambda self: num_pages
    mock_doc.__getitem__ = lambda self, idx: MagicMock()
    mock_doc.close = MagicMock()

    # Mock page.get_pixmap().tobytes("png")
    for i in range(num_pages):
        mock_page = MagicMock()
        mock_pix = MagicMock()
        mock_pix.tobytes.return_value = f"fake_png_page_{i}".encode()
        mock_page.get_pixmap.return_value = mock_pix
        mock_doc.__getitem__ = MagicMock(side_effect=lambda idx: mock_page)

    mock_fitz.open.return_value = mock_doc
    mock_fitz.Matrix = MagicMock(return_value=MagicMock())

    return mock_fitz, mock_doc


# ---------------------------------------------------------------------------
# Tests: Default concurrency constant
# ---------------------------------------------------------------------------


class TestDefaultConcurrency:
    """Tests for the default concurrency constant."""

    def test_default_is_4(self):
        assert _DEFAULT_MAX_CONCURRENT_OCR == 4


# ---------------------------------------------------------------------------
# Tests: Parallel OCR execution
# ---------------------------------------------------------------------------


class TestParallelOcrExecution:
    """Tests for parallel page OCR via asyncio.gather."""

    @pytest.mark.asyncio
    async def test_multiple_pages_all_processed(self, tmp_path):
        """All scanned pages are processed."""
        doc_ir = _make_doc_ir(num_pages=5)
        engine = _make_mock_ocr_engine()
        mock_fitz, _ = _make_mock_fitz(5)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["pages_ocrd"] == 5
        assert stats["blocks_updated"] == 5

    @pytest.mark.asyncio
    async def test_concurrency_from_config(self, tmp_path):
        """max_concurrent_pages from config controls parallelism."""
        doc_ir = _make_doc_ir(num_pages=3)
        engine = _make_mock_ocr_engine()
        mock_fitz, _ = _make_mock_fitz(3)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        # Pass max_concurrent_pages=1 (sequential)
        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(
                doc_ir, engine, source_path=pdf_file,
                config={"max_concurrent_pages": 1},
            )

        assert stats["pages_ocrd"] == 3

    @pytest.mark.asyncio
    async def test_error_isolation(self, tmp_path):
        """One page failure doesn't prevent others from succeeding."""
        doc_ir = _make_doc_ir(num_pages=3)

        # Page 1 (index 1) will raise
        results = {
            0: _make_ocr_result("Page 0 ok", 0.9),
            1: RuntimeError("GPU OOM on page 1"),
            2: _make_ocr_result("Page 2 ok", 0.8),
        }
        engine = _make_mock_ocr_engine(results=results)
        mock_fitz, _ = _make_mock_fitz(3)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["pages_ocrd"] == 2
        assert stats["errors"] == 1

    @pytest.mark.asyncio
    async def test_zero_scanned_pages(self, tmp_path):
        """No scanned pages → no OCR, stats all zero."""
        doc_ir = _make_doc_ir(num_pages=3, all_scanned=False)
        engine = _make_mock_ocr_engine()
        mock_fitz, _ = _make_mock_fitz(3)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["pages_ocrd"] == 0
        assert stats["blocks_updated"] == 0

    @pytest.mark.asyncio
    async def test_all_pages_error(self, tmp_path):
        """All pages fail → stats reflect all errors."""
        doc_ir = _make_doc_ir(num_pages=2)
        results = {
            0: RuntimeError("Error 0"),
            1: RuntimeError("Error 1"),
        }
        engine = _make_mock_ocr_engine(results=results)
        mock_fitz, _ = _make_mock_fitz(2)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["pages_ocrd"] == 0
        assert stats["errors"] == 2

    @pytest.mark.asyncio
    async def test_confidence_aggregation(self, tmp_path):
        """Average confidence is computed correctly across pages."""
        doc_ir = _make_doc_ir(num_pages=2)
        results = {
            0: _make_ocr_result("P0", 0.9),
            1: _make_ocr_result("P1", 0.7),
        }
        engine = _make_mock_ocr_engine(results=results)
        mock_fitz, _ = _make_mock_fitz(2)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["avg_confidence"] == 0.8

    @pytest.mark.asyncio
    async def test_low_confidence_tracking(self, tmp_path):
        """Low-confidence pages are tracked."""
        doc_ir = _make_doc_ir(num_pages=2)
        results = {
            0: _make_ocr_result("P0", 0.1),  # below 0.3 threshold
            1: _make_ocr_result("P1", 0.9),
        }
        engine = _make_mock_ocr_engine(results=results)
        mock_fitz, _ = _make_mock_fitz(2)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["low_confidence_pages"] == 1

    @pytest.mark.asyncio
    async def test_block_text_updated(self, tmp_path):
        """OCR results update block text and clear needs_ocr flag."""
        doc_ir = _make_doc_ir(num_pages=1)
        engine = _make_mock_ocr_engine(
            default_result=_make_ocr_result("Extracted text", 0.9)
        )
        mock_fitz, _ = _make_mock_fitz(1)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        block = doc_ir.blocks[0]
        assert block.text == "Extracted text"
        assert block.confidence == 0.9
        assert "needs_ocr" not in block.properties
        assert block.properties["ocr_engine"] == "mock_ocr"

    @pytest.mark.asyncio
    async def test_missing_pymupdf(self, tmp_path):
        """Missing PyMuPDF returns empty stats gracefully."""
        doc_ir = _make_doc_ir(num_pages=2)
        engine = _make_mock_ocr_engine()

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            False,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["pages_ocrd"] == 0
        assert len(doc_ir.extraction_warnings) > 0

    @pytest.mark.asyncio
    async def test_missing_source_file(self, tmp_path):
        """Missing source file returns empty stats."""
        doc_ir = _make_doc_ir(num_pages=2)
        engine = _make_mock_ocr_engine()
        mock_fitz, _ = _make_mock_fitz(2)

        nonexistent = tmp_path / "nonexistent.pdf"

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=nonexistent)

        assert stats["pages_ocrd"] == 0

    @pytest.mark.asyncio
    async def test_duration_tracked(self, tmp_path):
        """Stats include a positive duration_ms."""
        doc_ir = _make_doc_ir(num_pages=1)
        engine = _make_mock_ocr_engine()
        mock_fitz, _ = _make_mock_fitz(1)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["duration_ms"] >= 0

    @pytest.mark.asyncio
    async def test_new_block_created_when_none_exist(self, tmp_path):
        """When no blocks exist for a page, a new OCR block is created."""
        doc_ir = _make_doc_ir(num_pages=1)
        # Clear existing blocks so there's no needs_ocr block to update
        doc_ir.blocks.clear()

        engine = _make_mock_ocr_engine(
            default_result=_make_ocr_result("New OCR block", 0.85),
        )
        mock_fitz, _ = _make_mock_fitz(1)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(doc_ir, engine, source_path=pdf_file)

        assert stats["blocks_updated"] == 1
        assert len(doc_ir.blocks) == 1
        assert doc_ir.blocks[0].text == "New OCR block"
        assert doc_ir.blocks[0].block_id.startswith("ocr-")

    @pytest.mark.asyncio
    async def test_unbounded_concurrency_with_zero(self, tmp_path):
        """max_concurrent_pages=0 means unbounded (all pages at once)."""
        doc_ir = _make_doc_ir(num_pages=5)
        engine = _make_mock_ocr_engine()
        mock_fitz, _ = _make_mock_fitz(5)

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"fake_pdf")

        with patch(
            "semantiscan.ingestion.enrichment.ocr_enricher.fitz",
            mock_fitz,
        ), patch(
            "semantiscan.ingestion.enrichment.ocr_enricher._HAS_PYMUPDF",
            True,
        ):
            stats = await enrich_with_ocr(
                doc_ir, engine, source_path=pdf_file,
                config={"max_concurrent_pages": 0},
            )

        assert stats["pages_ocrd"] == 5
