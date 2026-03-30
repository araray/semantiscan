# tests/ingestion/test_pdf_extractor.py
"""
Tests for :class:`PdfExtractor` — PDF → DocumentIR extraction.

Covers:
    - Metadata extraction (title, author, subject, keywords, dates)
    - Block extraction from digital-text pages
    - Multi-column detection and interleaving
    - Header/footer suppression across pages
    - Heading classification heuristics
    - Image extraction from pages
    - Outline/TOC extraction and heading reinforcement
    - Encrypted PDF rejection
    - Scanned page detection (hybrid mode)
    - Edge cases: empty pages, single page, no text
    - Protocol compliance (DocumentExtractorProtocol)

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5.2
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

import pytest

from semantiscan.exceptions import ExtractionError
from semantiscan.ingestion.extractors.pdf_extractor import (
    PdfExtractor,
    _build_catalog_from_metadata,
    _classify_block_type,
    _detect_columns,
    _detect_headers_footers,
    _extract_toc_blocks,
    _interleave_columns,
    _normalize_hf_text,
)
from semantiscan.ingestion.models import (
    AssetKind,
    BlockType,
    DocumentFormat,
)

# Ensure fitz is available (required for this test module)
fitz = pytest.importorskip("fitz")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _create_pdf(
    pages: list[list[tuple[tuple[float, float], str, float]]],
    *,
    metadata: dict[str, str] | None = None,
    toc: list[list] | None = None,
    page_size: tuple[float, float] = (595.0, 842.0),
) -> Path:
    """Create a synthetic PDF for testing.

    Args:
        pages: List of pages, each page a list of
            ``((x, y), text, fontsize)`` tuples.
        metadata: Optional PDF metadata dict.
        toc: Optional TOC entries ``[[level, title, page_num], ...]``.
        page_size: Page dimensions ``(width, height)`` in points.

    Returns:
        Path to the created temp PDF file.
    """
    doc = fitz.open()
    w, h = page_size

    for page_texts in pages:
        page = doc.new_page(width=w, height=h)
        for entry in page_texts:
            if not entry:
                continue
            (x, y), text, fontsize = entry
            page.insert_text((x, y), text, fontsize=fontsize)

    if metadata:
        doc.set_metadata(metadata)

    if toc:
        doc.set_toc(toc)

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    doc.save(tmp.name)
    doc.close()
    tmp.close()
    return Path(tmp.name)


def _create_simple_pdf(
    text: str = "Hello World. This is a test paragraph with enough content to exceed the density threshold for digital text detection.",
    **kw,
) -> Path:
    """Create a single-page PDF with some text."""
    return _create_pdf(
        pages=[[((72, 100), text, 11)]],
        **kw,
    )


def _extract(path: Path, **config_overrides) -> Any:
    """Shortcut: run PdfExtractor.extract() synchronously."""
    extractor = PdfExtractor()
    config = {}
    if config_overrides:
        config["pdf"] = config_overrides
    return _run(extractor.extract(path, config=config))


# ===========================================================================
# Protocol & basic structure
# ===========================================================================


class TestPdfExtractorProtocol:
    """Protocol compliance tests."""

    def test_supported_formats(self):
        ext = PdfExtractor()
        assert ext.supported_formats == [DocumentFormat.PDF]

    def test_extract_returns_document_ir(self):
        path = _create_simple_pdf()
        ir = _extract(path)
        assert ir.format == DocumentFormat.PDF
        assert ir.source_path == str(path)
        assert ir.content_hash
        assert ir.doc_id.startswith("pdf:")

    def test_missing_file_raises(self):
        with pytest.raises(ExtractionError, match="not found"):
            _extract(Path("/nonexistent/file.pdf"))

    def test_pymupdf_dependency_check(self, monkeypatch):
        """If PyMuPDF is missing, constructor raises."""
        import semantiscan.ingestion.extractors.pdf_extractor as mod
        monkeypatch.setattr(mod, "_HAS_PYMUPDF", False)
        with pytest.raises(ExtractionError, match="PyMuPDF"):
            PdfExtractor()


# ===========================================================================
# Metadata
# ===========================================================================


class TestPdfMetadata:
    """Metadata extraction from PDF document properties."""

    def test_title_from_metadata(self):
        path = _create_simple_pdf(metadata={"title": "My Document"})
        ir = _extract(path)
        assert ir.catalog.title == "My Document"

    def test_author_from_metadata(self):
        path = _create_simple_pdf(metadata={"author": "Jane Doe, John Smith"})
        ir = _extract(path)
        assert ir.catalog.authors == ["Jane Doe", "John Smith"]

    def test_keywords_from_metadata(self):
        path = _create_simple_pdf(metadata={"keywords": "ai, ml, nlp"})
        ir = _extract(path)
        assert ir.catalog.keywords == ["ai", "ml", "nlp"]

    def test_subject_becomes_abstract(self):
        path = _create_simple_pdf(metadata={"subject": "About AI"})
        ir = _extract(path)
        assert ir.catalog.abstract == "About AI"

    def test_creation_date_parsing(self):
        path = _create_simple_pdf(metadata={"creationDate": "D:20240115"})
        ir = _extract(path)
        assert ir.catalog.published_date == "2024-01-15"

    def test_empty_metadata_graceful(self):
        path = _create_simple_pdf()
        ir = _extract(path)
        assert ir.catalog.work_type == "document"

    def test_page_count_in_catalog(self):
        path = _create_pdf(pages=[
            [((72, 100), "Page 1", 11)],
            [((72, 100), "Page 2", 11)],
        ])
        ir = _extract(path)
        assert ir.catalog.page_count == 2


# ===========================================================================
# Block extraction
# ===========================================================================


class TestPdfBlockExtraction:
    """Digital-text track block extraction."""

    def test_single_block(self):
        path = _create_simple_pdf("This is a paragraph of text with enough content to pass the density threshold.")
        ir = _extract(path)
        blocks = [b for b in ir.blocks if b.text]
        assert len(blocks) >= 1

    def test_multiple_blocks(self):
        path = _create_pdf(pages=[[
            ((72, 100), "First block with enough content to exceed the text density threshold here.", 11),
            ((72, 200), "Second block also containing sufficient text for proper extraction.", 11),
            ((72, 300), "Third block carries additional content for the density measurement.", 11),
        ]])
        ir = _extract(path)
        text_blocks = [b for b in ir.blocks if b.text]
        assert len(text_blocks) >= 3

    def test_block_provenance_has_page_index(self):
        path = _create_simple_pdf()
        ir = _extract(path)
        for b in ir.blocks:
            if b.text:
                assert b.loc.page_index == 0

    def test_block_provenance_has_bbox(self):
        path = _create_simple_pdf()
        ir = _extract(path)
        text_blocks = [b for b in ir.blocks if b.text]
        assert text_blocks
        assert text_blocks[0].loc.bbox is not None
        x0, y0, x1, y1 = text_blocks[0].loc.bbox
        assert x0 < x1
        assert y0 < y1

    def test_multi_page_blocks(self):
        path = _create_pdf(pages=[
            [((72, 100), "Content on page zero with enough text to pass the density threshold for detection.", 11)],
            [((72, 100), "Content on page one also with sufficient text length for the density check system.", 11)],
        ])
        ir = _extract(path)
        page0_blocks = [b for b in ir.blocks if b.loc.page_index == 0 and b.text]
        page1_blocks = [b for b in ir.blocks if b.loc.page_index == 1 and b.text]
        assert page0_blocks
        assert page1_blocks

    def test_block_ids_unique(self):
        path = _create_pdf(pages=[
            [((72, 100), "Block A.", 11), ((72, 200), "Block B.", 11)],
            [((72, 100), "Block C.", 11)],
        ])
        ir = _extract(path)
        ids = [b.block_id for b in ir.blocks]
        assert len(ids) == len(set(ids))


# ===========================================================================
# Page info
# ===========================================================================


class TestPdfPageInfo:
    """PageInfo extraction and hybrid mode."""

    def test_page_info_populated(self):
        path = _create_pdf(pages=[
            [((72, 100), "Text here.", 11)],
        ])
        ir = _extract(path)
        assert len(ir.pages) == 1
        pi = ir.pages[0]
        assert pi.page_index == 0
        assert pi.width > 0
        assert pi.height > 0

    def test_digital_page_has_text_layer(self):
        path = _create_simple_pdf("Some text content for the page that is long enough to exceed the density threshold for detection.")
        ir = _extract(path)
        assert ir.pages[0].has_text_layer is True

    def test_empty_page_marked_no_text(self):
        """A page with no text should be marked has_text_layer=False."""
        path = _create_pdf(pages=[[]])
        ir = _extract(path)
        assert ir.pages[0].has_text_layer is False

    def test_hybrid_stats(self):
        path = _create_pdf(pages=[
            [((72, 100), "This page has sufficient text content for detection and exceeds threshold.", 11)],
            [],  # empty page — no text
        ])
        ir = _extract(path)
        stats = ir.extraction_stats
        assert stats["total_pages"] == 2
        assert stats["digital_pages"] >= 1

    def test_scanned_page_warning(self):
        path = _create_pdf(pages=[[]])
        ir = _extract(path)
        assert any("low text density" in w for w in ir.extraction_warnings)

    def test_scanned_page_needs_ocr_property(self):
        path = _create_pdf(pages=[[]])
        ir = _extract(path)
        ocr_blocks = [b for b in ir.blocks if b.properties.get("needs_ocr")]
        assert len(ocr_blocks) >= 1


# ===========================================================================
# Multi-column detection
# ===========================================================================


class TestMultiColumnDetection:
    """Multi-column layout detection unit tests."""

    def test_single_column(self):
        # All blocks centered
        blocks = [
            (200, 100, 400, 120, "Line 1\n", 0, 0),
            (200, 130, 400, 150, "Line 2\n", 1, 0),
            (200, 160, 400, 180, "Line 3\n", 2, 0),
            (200, 190, 400, 210, "Line 4\n", 3, 0),
        ]
        ncols, conf, groups = _detect_columns(blocks, 600.0)
        assert ncols == 1

    def test_two_columns_detected(self):
        # Left column (x ~ 50-250) and right column (x ~ 350-550)
        blocks = [
            (50, 100, 250, 120, "Left 1\n", 0, 0),
            (50, 130, 250, 150, "Left 2\n", 1, 0),
            (350, 100, 550, 120, "Right 1\n", 2, 0),
            (350, 130, 550, 150, "Right 2\n", 3, 0),
        ]
        ncols, conf, groups = _detect_columns(blocks, 600.0)
        assert ncols == 2
        assert len(groups) == 2
        assert conf > 0

    def test_interleave_columns_reads_left_first(self):
        left = [
            (50, 100, 250, 120, "Left 1\n", 0, 0),
            (50, 130, 250, 150, "Left 2\n", 1, 0),
        ]
        right = [
            (350, 100, 550, 120, "Right 1\n", 2, 0),
            (350, 130, 550, 150, "Right 2\n", 3, 0),
        ]
        result = _interleave_columns([left, right])
        assert result[0][4].startswith("Left 1")
        assert result[-1][4].startswith("Right 2")

    def test_too_few_blocks_returns_single_col(self):
        blocks = [
            (50, 100, 250, 120, "A\n", 0, 0),
            (350, 100, 550, 120, "B\n", 1, 0),
        ]
        ncols, conf, groups = _detect_columns(blocks, 600.0)
        assert ncols == 1  # < _COLUMN_MIN_BLOCKS

    def test_detect_columns_disabled(self):
        path = _create_pdf(pages=[[
            ((50, 100), "Left column text here.", 10),
            ((350, 100), "Right column text here.", 10),
            ((50, 130), "More left text here please.", 10),
            ((350, 130), "More right text here please.", 10),
        ]])
        ir = _extract(path, detect_columns=False)
        # Should still work, just no column_count in props
        for b in ir.blocks:
            assert "column_count" not in b.properties


# ===========================================================================
# Header/footer suppression
# ===========================================================================


class TestHeaderFooterSuppression:
    """Cross-page header/footer detection and tagging."""

    def test_detect_header_pattern(self):
        """Repeated text at top of pages should be detected."""
        page_blocks = {}
        for i in range(5):
            page_blocks[i] = [
                (72, 30, 200, 50, "My Document Title\n", 0, 0),
                (72, 200, 500, 220, f"Page {i} content.\n", 1, 0),
            ]
        page_heights = {i: 842.0 for i in range(5)}
        headers, footers = _detect_headers_footers(page_blocks, page_heights)
        assert "My Document Title" in headers

    def test_detect_footer_pattern(self):
        """Repeated text at bottom should be detected as footer."""
        page_blocks = {}
        for i in range(5):
            page_blocks[i] = [
                (72, 100, 500, 120, f"Content page {i}\n", 0, 0),
                (250, 790, 350, 810, f"{i + 1}\n", 1, 0),
            ]
        page_heights = {i: 842.0 for i in range(5)}
        headers, footers = _detect_headers_footers(page_blocks, page_heights)
        # Page numbers should be detected
        assert "<PAGE_NUM>" in footers or len(footers) > 0

    def test_too_few_pages_skips_detection(self):
        page_blocks = {
            0: [(72, 30, 200, 50, "Header\n", 0, 0)],
            1: [(72, 30, 200, 50, "Header\n", 0, 0)],
        }
        page_heights = {0: 842.0, 1: 842.0}
        headers, footers = _detect_headers_footers(page_blocks, page_heights)
        assert not headers
        assert not footers

    def test_header_blocks_tagged_page_header(self):
        """In full extraction, header text should get PAGE_HEADER type."""
        pages = []
        for i in range(5):
            pages.append([
                ((200, 40), "Running Header Text", 9),
                ((72, 200), f"Content paragraph {i} with enough chars to exceed density.", 11),
            ])
        path = _create_pdf(pages=pages)
        ir = _extract(path)
        header_blocks = [b for b in ir.blocks if b.block_type == BlockType.PAGE_HEADER]
        # Should detect at least some headers
        assert len(header_blocks) >= 2

    def test_suppress_disabled(self):
        pages = []
        for i in range(5):
            pages.append([
                ((200, 40), "Running Header Text", 9),
                ((72, 200), f"Content paragraph {i} enough text to exceed threshold.", 11),
            ])
        path = _create_pdf(pages=pages)
        ir = _extract(path, suppress_headers_footers=False)
        header_blocks = [b for b in ir.blocks if b.block_type == BlockType.PAGE_HEADER]
        assert len(header_blocks) == 0

    def test_normalize_hf_text_strips_page_numbers(self):
        assert _normalize_hf_text("  42  ") == "<PAGE_NUM>"
        assert _normalize_hf_text("Running Title") == "Running Title"


# ===========================================================================
# Heading classification
# ===========================================================================


class TestHeadingClassification:
    """Block type classification heuristics."""

    def test_centered_short_text_is_heading(self):
        bt = _classify_block_type(
            "Introduction",
            (200, 100, 400, 130),
            600.0,
        )
        assert bt == BlockType.HEADING

    def test_numbered_section_is_heading(self):
        bt = _classify_block_type(
            "1.2.3 Methods and Results",
            (72, 100, 500, 130),
            600.0,
        )
        assert bt == BlockType.HEADING

    def test_chapter_heading(self):
        bt = _classify_block_type(
            "Chapter 5",
            (200, 100, 400, 130),
            600.0,
        )
        assert bt == BlockType.HEADING

    def test_long_text_is_paragraph(self):
        bt = _classify_block_type(
            "This is a long paragraph of text that goes on for quite a while "
            "and certainly does not look like a heading to anyone reading it.",
            (72, 100, 520, 180),
            600.0,
        )
        assert bt == BlockType.PARAGRAPH

    def test_header_flag_overrides(self):
        bt = _classify_block_type(
            "Running Title",
            (200, 30, 400, 50),
            600.0,
            is_header=True,
        )
        assert bt == BlockType.PAGE_HEADER

    def test_footer_flag_overrides(self):
        bt = _classify_block_type(
            "Page 42",
            (250, 800, 350, 820),
            600.0,
            is_footer=True,
        )
        assert bt == BlockType.PAGE_FOOTER


# ===========================================================================
# Image extraction
# ===========================================================================


class TestPdfImageExtraction:
    """Embedded image extraction."""

    def test_extract_images_flag(self):
        """With extract_images=False, no assets should be returned."""
        path = _create_simple_pdf()
        ir = _extract(path, extract_images=False)
        assert ir.extraction_stats["asset_count"] == 0

    def test_image_assets_have_xref(self):
        """Images (if present) should have xref in properties."""
        # Create PDF with embedded image
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Text with image", fontsize=11)
        # Insert a small 1x1 red pixel as image
        import struct
        # Minimal PNG: 1x1 red pixel
        img_bytes = _create_tiny_png()
        rect = fitz.Rect(72, 200, 172, 300)
        page.insert_image(rect, stream=img_bytes)
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        doc.save(tmp.name)
        doc.close()
        tmp.close()

        ir = _extract(Path(tmp.name))
        if ir.assets:
            assert ir.assets[0].kind == AssetKind.IMAGE
            assert "xref" in ir.assets[0].properties


# ===========================================================================
# Outline / TOC
# ===========================================================================


class TestPdfToc:
    """PDF outline/TOC extraction and heading reinforcement."""

    def test_toc_entries_extracted(self):
        toc = [
            [1, "Chapter 1", 1],
            [2, "Section 1.1", 1],
            [1, "Chapter 2", 2],
        ]
        blocks = _extract_toc_blocks(toc, 3)
        assert len(blocks) == 3
        assert blocks[0].block_type == BlockType.TOC_ENTRY
        assert blocks[0].text == "Chapter 1"
        assert blocks[0].level == 1

    def test_toc_page_index_zero_based(self):
        toc = [[1, "Intro", 3]]
        blocks = _extract_toc_blocks(toc, 5)
        assert blocks[0].loc.page_index == 2  # 3 - 1

    def test_toc_reinforces_heading(self):
        """Paragraph text matching TOC title should be upgraded to HEADING."""
        pages = [
            [((200, 100), "Introduction", 14),
             ((72, 200), "This is the introduction paragraph with enough text.", 11)],
        ]
        toc = [[1, "Introduction", 1]]
        path = _create_pdf(pages=pages, toc=toc)
        ir = _extract(path)
        intro_blocks = [
            b for b in ir.blocks
            if b.text.strip() == "Introduction"
        ]
        assert intro_blocks
        assert intro_blocks[0].block_type == BlockType.HEADING
        assert intro_blocks[0].properties.get("toc_reinforced") is True

    def test_empty_toc_no_crash(self):
        path = _create_simple_pdf()
        ir = _extract(path)
        assert ir.extraction_stats["toc_entries"] == 0


# ===========================================================================
# Encryption
# ===========================================================================


class TestPdfEncryption:
    """Encrypted PDF handling."""

    def test_encrypted_pdf_raises(self):
        """An encrypted PDF should raise ExtractionError."""
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Secret content", fontsize=11)
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        # PyMuPDF encryption
        doc.save(
            tmp.name,
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw="user123",
            owner_pw="owner456",
        )
        doc.close()
        tmp.close()

        with pytest.raises(ExtractionError, match="encrypted"):
            _extract(Path(tmp.name))


# ===========================================================================
# Extraction stats
# ===========================================================================


class TestPdfExtractionStats:
    """Extraction statistics and diagnostics."""

    def test_stats_populated(self):
        path = _create_pdf(pages=[
            [((72, 100), "Page 1 content with sufficient text for density.", 11)],
            [((72, 100), "Page 2 content with sufficient text for density.", 11)],
        ])
        ir = _extract(path)
        stats = ir.extraction_stats
        assert stats["total_pages"] == 2
        assert "block_count" in stats
        assert "asset_count" in stats
        assert "digital_pages" in stats
        assert "scanned_pages" in stats

    def test_content_hash_deterministic(self):
        path = _create_simple_pdf("Deterministic content.")
        ir1 = _extract(path)
        ir2 = _extract(path)
        assert ir1.content_hash == ir2.content_hash


# ===========================================================================
# Catalog metadata unit tests
# ===========================================================================


class TestBuildCatalogFromMetadata:
    """Unit tests for _build_catalog_from_metadata."""

    def test_basic_fields(self):
        meta = {
            "title": "Test Title",
            "author": "Alice, Bob",
            "keywords": "a, b, c",
        }
        cat = _build_catalog_from_metadata(meta)
        assert cat.title == "Test Title"
        assert cat.authors == ["Alice", "Bob"]
        assert cat.keywords == ["a", "b", "c"]

    def test_empty_metadata(self):
        cat = _build_catalog_from_metadata({})
        assert cat.title is None
        assert cat.authors == []

    def test_date_parsing_full(self):
        cat = _build_catalog_from_metadata({"creationDate": "D:20230601120000"})
        assert cat.published_date == "2023-06-01"

    def test_date_parsing_year_only(self):
        cat = _build_catalog_from_metadata({"creationDate": "D:2023"})
        assert cat.published_date == "2023"

    def test_provenance_weak_confidence(self):
        cat = _build_catalog_from_metadata({"title": "Foo"})
        assert cat.provenance["title"]["confidence"] == 0.5


# ===========================================================================
# Config overrides
# ===========================================================================


class TestPdfConfigOverrides:
    """Config-driven behavior switches."""

    def test_custom_text_density_threshold(self):
        """A very high threshold should mark all pages as scanned."""
        path = _create_simple_pdf("Short.")
        ir = _extract(path, text_density_threshold=999999)
        assert ir.pages[0].has_text_layer is False

    def test_low_threshold_marks_as_digital(self):
        path = _create_simple_pdf("X")
        ir = _extract(path, text_density_threshold=0)
        assert ir.pages[0].has_text_layer is True


# ---------------------------------------------------------------------------
# Tiny PNG helper (1x1 red pixel) — for image insertion tests
# ---------------------------------------------------------------------------


def _create_tiny_png() -> bytes:
    """Create a minimal valid 1x1 red pixel PNG."""
    import io
    import struct
    import zlib

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        c = chunk_type + data
        crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + c + crc

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_data = b"\x00\xff\x00\x00"  # filter byte + RGB
    idat = zlib.compress(raw_data)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
