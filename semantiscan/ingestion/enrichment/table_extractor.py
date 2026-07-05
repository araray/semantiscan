# semantiscan/ingestion/enrichment/table_extractor.py
"""
Table extraction adapters for structured tabular data.

Implements :class:`~semantiscan.ingestion.protocols.TableExtractorProtocol`
with two concrete engines:

- **PdfplumberTableExtractor** (P0): Wraps ``pdfplumber`` for text-based
  PDF table extraction using line/whitespace structure.  Rule-based,
  no ML required.  MIT licensed.

- **VlmTableExtractor** (fallback): Delegates table extraction to a
  :class:`~semantiscan.ingestion.protocols.VisionCaptionerProtocol`
  with a table-extraction prompt.  Handles image-based tables.

Additionally provides:

- **DocumentIrTableExtractor**: Extracts structured data from DocumentIR
  ``TABLE`` blocks that already have text content (from HTML ``<table>``
  parsing or PDF text tables).  No image processing needed.

All engines are **optional dependencies** — import failure is handled
gracefully.  The factory function :func:`create_table_extractor` selects
the appropriate engine based on configuration and availability.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.2 (Table Extraction)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md Appendix A (Model Matrix)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
from functools import partial
from typing import Any

from semantiscan.ingestion.protocols import CaptionResult, TableResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

try:
    # Availability probe only — the extractor imports pdfplumber lazily.
    import pdfplumber as _pdfplumber_mod  # noqa: F401

    _HAS_PDFPLUMBER = True
except ImportError:
    _HAS_PDFPLUMBER = False


def has_pdfplumber() -> bool:
    """Return True if pdfplumber is importable."""
    return _HAS_PDFPLUMBER


# ---------------------------------------------------------------------------
# Markdown table helpers
# ---------------------------------------------------------------------------


def rows_to_markdown(rows: list[list[str]], headers: list[str] | None = None) -> str:
    """Convert a list of rows to a Markdown table.

    Args:
        rows: Table data as list of lists of strings.
        headers: Optional header row.  If ``None``, the first row
            of *rows* is treated as the header.

    Returns:
        Markdown table string.
    """
    if not rows and not headers:
        return ""

    if headers is None and rows:
        headers = rows[0]
        rows = rows[1:]
    elif headers is None:
        headers = []

    if not headers:
        return ""

    # Build header row
    header_line = "| " + " | ".join(str(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"

    lines = [header_line, sep_line]
    for row in rows:
        # Pad or truncate row to match header length
        padded = list(row) + [""] * max(0, len(headers) - len(row))
        line = "| " + " | ".join(str(c) for c in padded[: len(headers)]) + " |"
        lines.append(line)

    return "\n".join(lines)


def _parse_text_table(text: str) -> tuple[list[list[str]], list[str]]:
    """Heuristic parser for text-based tables from DocumentIR blocks.

    Handles pipe-delimited tables, tab-separated tables, and whitespace-
    aligned tables.  This is a best-effort parser for pre-extracted text.

    Args:
        text: Raw table text from a DocumentIR TABLE block.

    Returns:
        Tuple of ``(rows, headers)`` where *headers* may be empty.
    """
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return [], []

    # Pipe-delimited? (Markdown table format)
    if "|" in lines[0]:
        rows = []
        for line in lines:
            # Skip separator lines (| --- | --- |)
            stripped = line.strip()
            if re.match(r"^\|[\s\-:|]+\|$", stripped):
                continue
            cells = [c.strip() for c in stripped.split("|")]
            # Remove empty edge cells from leading/trailing pipes
            if cells and not cells[0]:
                cells = cells[1:]
            if cells and not cells[-1]:
                cells = cells[:-1]
            if cells:
                rows.append(cells)
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        return data_rows, headers

    # Tab-separated?
    if "\t" in lines[0]:
        rows = [line.split("\t") for line in lines]
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        return data_rows, headers

    # Fallback: treat each line as a single-cell row
    rows = [[line.strip()] for line in lines]
    return rows, []


# ---------------------------------------------------------------------------
# pdfplumber adapter
# ---------------------------------------------------------------------------


class PdfplumberTableExtractor:
    """pdfplumber-based table extractor for text-based PDF pages.

    Extracts tables using pdfplumber's line/whitespace-based detection.
    The input is raw **PDF page bytes** (a single page rendered or the
    full PDF), not just an image.

    For image-based tables (scanned docs), use :class:`VlmTableExtractor`.

    Args:
        table_settings: pdfplumber ``Table`` settings dict.  See pdfplumber
            docs for options like ``snap_tolerance``, ``join_tolerance``.

    Raises:
        RuntimeError: If pdfplumber is not installed.
    """

    def __init__(self, *, table_settings: dict[str, Any] | None = None) -> None:
        if not _HAS_PDFPLUMBER:
            raise RuntimeError(
                "pdfplumber is not installed. "
                "Install with: pip install pdfplumber"
            )
        self._table_settings = table_settings or {}

    def _extract_sync(
        self, pdf_bytes: bytes, config: dict[str, Any] | None = None,
    ) -> TableResult:
        """Synchronous table extraction (runs in thread)."""
        import pdfplumber

        all_rows: list[list[str]] = []
        headers: list[str] = []

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables(self._table_settings)
                for table in tables:
                    if not table:
                        continue
                    for i, row in enumerate(table):
                        cleaned = [str(c).strip() if c else "" for c in row]
                        if i == 0 and not headers:
                            headers = cleaned
                        else:
                            all_rows.append(cleaned)

        if not all_rows and not headers:
            return TableResult(confidence=0.0)

        md = rows_to_markdown(all_rows, headers)
        confidence = 0.85 if all_rows else 0.0

        return TableResult(
            rows=all_rows,
            markdown=md,
            confidence=confidence,
            headers=headers,
        )

    async def extract_table(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> TableResult:
        """Extract tables from PDF page bytes.

        Despite the parameter name ``image`` (per protocol), this engine
        expects **PDF bytes** (a single page or full document).

        Args:
            image: PDF bytes.
            config: Optional configuration overrides.

        Returns:
            :class:`TableResult` with structured rows and Markdown.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(self._extract_sync, image, config)
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "pdfplumber"


# ---------------------------------------------------------------------------
# DocumentIR TABLE block extractor (no image processing needed)
# ---------------------------------------------------------------------------


class DocumentIrTableExtractor:
    """Extract structured data from pre-parsed DocumentIR TABLE blocks.

    When the format extractor has already parsed ``<table>`` elements
    (HTML, EPUB) into text blocks of type ``TABLE``, this class parses
    the text into structured rows.  No image processing or external
    dependencies required.
    """

    async def extract_table(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> TableResult:
        """Extract a table from text content.

        Despite the parameter name ``image`` (per protocol), this
        engine expects **UTF-8 text bytes** of a pre-extracted table.

        Args:
            image: UTF-8 encoded table text.
            config: Optional configuration.

        Returns:
            :class:`TableResult` with parsed rows and Markdown.
        """
        text = image.decode("utf-8", errors="replace")
        rows, headers = _parse_text_table(text)

        if not rows and not headers:
            return TableResult(confidence=0.0)

        md = rows_to_markdown(rows, headers)
        return TableResult(
            rows=rows,
            markdown=md,
            confidence=0.9,
            headers=headers,
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "document_ir"


# ---------------------------------------------------------------------------
# VLM fallback adapter
# ---------------------------------------------------------------------------


class VlmTableExtractor:
    """VLM-based table extractor (for image-based/scanned tables).

    Delegates to a VisionCaptionerProtocol with a table-extraction prompt.

    Args:
        captioner: A VisionCaptionerProtocol-compatible instance.
        prompt: The prompt to guide table extraction.
    """

    DEFAULT_PROMPT = (
        "Extract the table from this image. "
        "Return the data as a Markdown table with header row and "
        "separator line. Do not include any explanation, just the table."
    )

    def __init__(
        self,
        captioner: Any,
        *,
        prompt: str | None = None,
    ) -> None:
        self._captioner = captioner
        self._prompt = prompt or self.DEFAULT_PROMPT

    async def extract_table(
        self,
        image: bytes,
        *,
        config: dict[str, Any] | None = None,
    ) -> TableResult:
        """Extract a table from an image via VLM.

        Args:
            image: Raw image bytes.
            config: Optional configuration.

        Returns:
            :class:`TableResult` with parsed VLM output.
        """
        result: CaptionResult = await self._captioner.caption(
            image, prompt=self._prompt,
        )

        md_text = result.caption.strip()

        # Strip fenced code blocks
        if md_text.startswith("```") and md_text.endswith("```"):
            md_text = md_text[3:-3].strip()
        if md_text.startswith("markdown\n"):
            md_text = md_text[9:].strip()

        # Parse the Markdown table back to rows
        rows, headers = _parse_text_table(md_text)
        confidence = max(0.0, result.confidence - 0.1) if rows else 0.0

        return TableResult(
            rows=rows,
            markdown=md_text if rows else "",
            confidence=confidence,
            headers=headers,
        )

    @property
    def engine_name(self) -> str:
        """Name of the underlying engine."""
        return "vlm_table"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_table_extractor(
    *,
    engine: str = "pdfplumber",
    captioner: Any | None = None,
    table_settings: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> PdfplumberTableExtractor | VlmTableExtractor | DocumentIrTableExtractor | None:
    """Create a table extractor based on configuration and availability.

    Selection cascade:
        1. ``"pdfplumber"`` and pdfplumber installed → PdfplumberTableExtractor.
        2. ``"vlm"`` and captioner provided → VlmTableExtractor.
        3. ``"document_ir"`` → DocumentIrTableExtractor (always available).
        4. pdfplumber requested but missing, try VLM fallback.
        5. Otherwise → ``None``.

    Args:
        engine: Desired engine name.
        captioner: VisionCaptionerProtocol instance for VLM fallback.
        table_settings: pdfplumber-specific settings.
        config: Additional configuration.

    Returns:
        A table extractor instance, or ``None`` if unavailable.
    """
    if engine == "pdfplumber" and _HAS_PDFPLUMBER:
        logger.info("Using pdfplumber table extractor")
        return PdfplumberTableExtractor(table_settings=table_settings)

    if engine == "document_ir":
        logger.info("Using DocumentIR text table extractor")
        return DocumentIrTableExtractor()

    if engine == "vlm" and captioner is not None:
        logger.info("Using VLM table extractor")
        return VlmTableExtractor(captioner)

    # Fallback: pdfplumber missing, try VLM
    if engine == "pdfplumber" and not _HAS_PDFPLUMBER and captioner is not None:
        logger.warning(
            "pdfplumber not installed; falling back to VLM table extraction"
        )
        return VlmTableExtractor(captioner)

    if not _HAS_PDFPLUMBER:
        logger.info(
            "Table extraction unavailable — pdfplumber not installed "
            "and no VLM captioner configured"
        )
    return None
