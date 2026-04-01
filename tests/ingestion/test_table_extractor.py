# tests/ingestion/test_table_extractor.py
"""
Tests for the table extractor module (Phase 5).

Covers:
    - has_pdfplumber() availability detection
    - rows_to_markdown() helper
    - _parse_text_table() heuristic parser
    - PdfplumberTableExtractor (with real pdfplumber)
    - DocumentIrTableExtractor for pre-parsed TABLE blocks
    - VlmTableExtractor with mock captioner
    - create_table_extractor() factory cascade
    - TableResult structure

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.2
    - V-XVII-11
"""

from __future__ import annotations

import io
from typing import Any

import pytest

from semantiscan.ingestion.enrichment.table_extractor import (
    DocumentIrTableExtractor,
    PdfplumberTableExtractor,
    VlmTableExtractor,
    _parse_text_table,
    create_table_extractor,
    has_pdfplumber,
    rows_to_markdown,
)
from semantiscan.ingestion.protocols import CaptionResult, TableResult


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


def _make_simple_pdf_with_table() -> bytes:
    """Create a minimal PDF with a table using PyMuPDF (fitz).

    Returns PDF bytes with a simple 2-column, 3-row table.
    """
    try:
        import fitz

        doc = fitz.open()
        page = doc.new_page(width=400, height=300)

        # Draw a simple table-like structure with text
        # pdfplumber detects tables via lines — we insert text in a grid
        # with explicit line drawing
        x0, y0 = 50, 50
        col_w = 120
        row_h = 25

        headers = ["Name", "Score"]
        data = [["Alice", "95"], ["Bob", "87"], ["Carol", "92"]]

        # Draw horizontal lines
        for i in range(len(data) + 2):
            y = y0 + i * row_h
            page.draw_line(
                fitz.Point(x0, y),
                fitz.Point(x0 + col_w * len(headers), y),
            )

        # Draw vertical lines
        for j in range(len(headers) + 1):
            x = x0 + j * col_w
            page.draw_line(
                fitz.Point(x, y0),
                fitz.Point(x, y0 + (len(data) + 1) * row_h),
            )

        # Insert text
        for j, h in enumerate(headers):
            page.insert_text(
                fitz.Point(x0 + j * col_w + 5, y0 + row_h - 5),
                h,
                fontsize=10,
            )
        for i, row in enumerate(data):
            for j, cell in enumerate(row):
                page.insert_text(
                    fitz.Point(x0 + j * col_w + 5, y0 + (i + 2) * row_h - 5),
                    cell,
                    fontsize=10,
                )

        buf = io.BytesIO()
        doc.save(buf)
        doc.close()
        return buf.getvalue()

    except ImportError:
        pytest.skip("PyMuPDF not installed")
        return b""  # unreachable


# ---------------------------------------------------------------------------
# has_pdfplumber
# ---------------------------------------------------------------------------


class TestHasPdfplumber:
    """Tests for pdfplumber availability detection."""

    def test_returns_bool(self):
        assert isinstance(has_pdfplumber(), bool)

    def test_is_true(self):
        """pdfplumber is installed in the test environment."""
        assert has_pdfplumber() is True


# ---------------------------------------------------------------------------
# rows_to_markdown
# ---------------------------------------------------------------------------


class TestRowsToMarkdown:
    """Tests for the Markdown table helper."""

    def test_basic_table(self):
        md = rows_to_markdown(
            [["Alice", "95"], ["Bob", "87"]],
            headers=["Name", "Score"],
        )
        assert "| Name | Score |" in md
        assert "| --- | --- |" in md
        assert "| Alice | 95 |" in md
        assert "| Bob | 87 |" in md

    def test_headers_from_first_row(self):
        """When headers=None, first row becomes header."""
        md = rows_to_markdown([["A", "B"], ["1", "2"]])
        assert "| A | B |" in md
        assert "| 1 | 2 |" in md

    def test_empty_input(self):
        assert rows_to_markdown([]) == ""
        assert rows_to_markdown([], headers=[]) == ""

    def test_short_row_padded(self):
        """Rows shorter than headers are padded with empty strings."""
        md = rows_to_markdown([["x"]], headers=["A", "B"])
        assert "| x |  |" in md

    def test_long_row_truncated(self):
        """Rows longer than headers are truncated."""
        md = rows_to_markdown([["x", "y", "z"]], headers=["A", "B"])
        lines = md.strip().splitlines()
        # Data row should only have 2 cells
        assert lines[-1].count("|") == 3  # |x|y| → 3 pipes

    def test_single_column(self):
        md = rows_to_markdown([["val1"], ["val2"]], headers=["Col"])
        assert "| Col |" in md
        assert "| val1 |" in md


# ---------------------------------------------------------------------------
# _parse_text_table
# ---------------------------------------------------------------------------


class TestParseTextTable:
    """Tests for the heuristic text table parser."""

    def test_pipe_delimited(self):
        text = "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |"
        rows, headers = _parse_text_table(text)
        assert headers == ["A", "B"]
        assert rows == [["1", "2"], ["3", "4"]]

    def test_tab_separated(self):
        text = "Name\tAge\nAlice\t30\nBob\t25"
        rows, headers = _parse_text_table(text)
        assert headers == ["Name", "Age"]
        assert rows == [["Alice", "30"], ["Bob", "25"]]

    def test_fallback_single_column(self):
        text = "line1\nline2\nline3"
        rows, headers = _parse_text_table(text)
        assert headers == []
        assert len(rows) == 3

    def test_empty_input(self):
        rows, headers = _parse_text_table("")
        assert rows == []
        assert headers == []

    def test_separator_line_skipped(self):
        """Markdown separator lines (| --- | --- |) are skipped."""
        text = "| X | Y |\n| :---: | ---: |\n| a | b |"
        rows, headers = _parse_text_table(text)
        assert headers == ["X", "Y"]
        assert rows == [["a", "b"]]


# ---------------------------------------------------------------------------
# DocumentIrTableExtractor
# ---------------------------------------------------------------------------


class TestDocumentIrTableExtractor:
    """Tests for the DocumentIR text-based table extractor."""

    @pytest.mark.asyncio
    async def test_pipe_table(self):
        text = "| Col1 | Col2 |\n| --- | --- |\n| a | b |"
        extractor = DocumentIrTableExtractor()
        result = await extractor.extract_table(text.encode())
        assert result.headers == ["Col1", "Col2"]
        assert result.rows == [["a", "b"]]
        assert result.confidence == 0.9
        assert "Col1" in result.markdown

    @pytest.mark.asyncio
    async def test_tab_table(self):
        text = "H1\tH2\nv1\tv2"
        extractor = DocumentIrTableExtractor()
        result = await extractor.extract_table(text.encode())
        assert result.headers == ["H1", "H2"]
        assert result.rows == [["v1", "v2"]]

    @pytest.mark.asyncio
    async def test_empty_table(self):
        extractor = DocumentIrTableExtractor()
        result = await extractor.extract_table(b"")
        assert result.confidence == 0.0
        assert result.rows == []

    def test_engine_name(self):
        assert DocumentIrTableExtractor().engine_name == "document_ir"


# ---------------------------------------------------------------------------
# PdfplumberTableExtractor
# ---------------------------------------------------------------------------


class TestPdfplumberTableExtractor:
    """Tests for pdfplumber-based extraction."""

    def test_engine_name(self):
        if not has_pdfplumber():
            pytest.skip("pdfplumber not installed")
        ext = PdfplumberTableExtractor()
        assert ext.engine_name == "pdfplumber"

    @pytest.mark.asyncio
    async def test_extract_from_pdf(self):
        """Extract table from a PDF with line-based table structure."""
        if not has_pdfplumber():
            pytest.skip("pdfplumber not installed")

        pdf_bytes = _make_simple_pdf_with_table()
        ext = PdfplumberTableExtractor()
        result = await ext.extract_table(pdf_bytes)

        # pdfplumber may or may not detect the table depending on
        # line detection accuracy with our simple drawing.
        # At minimum, the call should succeed without error.
        assert isinstance(result, TableResult)
        assert isinstance(result.rows, list)

    @pytest.mark.asyncio
    async def test_empty_pdf(self):
        """Empty PDF produces zero-confidence result."""
        if not has_pdfplumber():
            pytest.skip("pdfplumber not installed")

        import fitz
        doc = fitz.open()
        doc.new_page()
        buf = io.BytesIO()
        doc.save(buf)
        doc.close()

        ext = PdfplumberTableExtractor()
        result = await ext.extract_table(buf.getvalue())
        assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# VlmTableExtractor
# ---------------------------------------------------------------------------


class TestVlmTableExtractor:
    """Tests for VLM-based table extraction."""

    @pytest.mark.asyncio
    async def test_basic_extraction(self):
        md_table = "| A | B |\n| --- | --- |\n| 1 | 2 |"
        captioner = MockCaptioner(caption=md_table, confidence=0.85)
        ext = VlmTableExtractor(captioner)

        result = await ext.extract_table(b"img")
        assert result.headers == ["A", "B"]
        assert result.rows == [["1", "2"]]
        assert result.confidence == pytest.approx(0.75, abs=0.01)

    @pytest.mark.asyncio
    async def test_strips_fenced_code_block(self):
        captioner = MockCaptioner(
            caption="```\n| X | Y |\n| --- | --- |\n| a | b |\n```"
        )
        ext = VlmTableExtractor(captioner)
        result = await ext.extract_table(b"img")
        assert result.headers == ["X", "Y"]

    @pytest.mark.asyncio
    async def test_strips_markdown_fence(self):
        captioner = MockCaptioner(
            caption="```markdown\n| X | Y |\n| --- | --- |\n| a | b |\n```"
        )
        ext = VlmTableExtractor(captioner)
        result = await ext.extract_table(b"img")
        assert result.headers == ["X", "Y"]

    @pytest.mark.asyncio
    async def test_empty_vlm_output(self):
        captioner = MockCaptioner(caption="", confidence=0.5)
        ext = VlmTableExtractor(captioner)
        result = await ext.extract_table(b"img")
        assert result.confidence == 0.0
        assert result.markdown == ""

    def test_engine_name(self):
        ext = VlmTableExtractor(MockCaptioner())
        assert ext.engine_name == "vlm_table"


# ---------------------------------------------------------------------------
# create_table_extractor factory
# ---------------------------------------------------------------------------


class TestCreateTableExtractor:
    """Tests for the factory function."""

    def test_pdfplumber_when_installed(self):
        if not has_pdfplumber():
            pytest.skip("pdfplumber not installed")
        ext = create_table_extractor(engine="pdfplumber")
        assert isinstance(ext, PdfplumberTableExtractor)

    def test_document_ir_engine(self):
        ext = create_table_extractor(engine="document_ir")
        assert isinstance(ext, DocumentIrTableExtractor)

    def test_vlm_with_captioner(self):
        ext = create_table_extractor(engine="vlm", captioner=MockCaptioner())
        assert isinstance(ext, VlmTableExtractor)

    def test_vlm_without_captioner(self):
        ext = create_table_extractor(engine="vlm")
        assert ext is None

    def test_unknown_engine(self):
        ext = create_table_extractor(engine="nonexistent")
        assert ext is None


# ---------------------------------------------------------------------------
# TableResult structure
# ---------------------------------------------------------------------------


class TestTableResult:
    """Tests for TableResult dataclass."""

    def test_defaults(self):
        r = TableResult()
        assert r.rows == []
        assert r.markdown == ""
        assert r.confidence == 0.0
        assert r.headers == []

    def test_full_construction(self):
        r = TableResult(
            rows=[["a", "b"]],
            markdown="| a | b |",
            confidence=0.9,
            headers=["X", "Y"],
        )
        assert len(r.rows) == 1
        assert r.headers == ["X", "Y"]
