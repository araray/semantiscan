# semantiscan/ingestion/extractors/pdf_extractor.py
"""
PDF document extractor — PyMuPDF-based extraction into DocumentIR.

Implements ``DocumentExtractorProtocol`` for PDF documents using a
**dual-track pipeline** selected automatically per page based on text
density:

- **Digital-text track** (§5.2.1): ``page.get_text("blocks")`` with bbox
  provenance, multi-column detection, header/footer suppression.
- **Scanned/image-only track** (§5.2.2): marks pages as
  ``has_text_layer=False`` for Phase 2 OCR enrichment.  Does not perform
  OCR itself — that is handled by the enrichment stage.
- **Hybrid mode** (§5.2.3): per-page track selection is the default.

Features:
    - Block extraction with bounding-box provenance (SourceLocation).
    - Multi-column detection via x-center clustering with confidence score.
    - Header/footer suppression: repeated short strings at consistent
      y-ranges tagged as ``PAGE_HEADER`` / ``PAGE_FOOTER``.
    - Metadata from ``Document.metadata`` → CatalogRecord (weak evidence).
    - Outline/TOC from ``doc.get_toc()`` → ``TOC_ENTRY`` blocks.
    - Embedded image extraction → Asset with ``kind=IMAGE``.
    - Encryption detection: fail-fast with ``ExtractionError``.

Security:
    - Encrypted PDFs are rejected (§21.1).
    - No JavaScript execution.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5.2 (PDF Extraction)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §21.1 (Input Validation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import logging
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from semantiscan.exceptions import ExtractionError
from semantiscan.ingestion.models import (
    Asset,
    AssetDerived,
    AssetKind,
    Block,
    BlockType,
    CatalogRecord,
    DocumentFormat,
    DocumentIR,
    PageInfo,
    SourceLocation,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency: PyMuPDF
# ---------------------------------------------------------------------------
try:
    import fitz

    _HAS_PYMUPDF = True
except ImportError:  # pragma: no cover
    _HAS_PYMUPDF = False

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

# Minimum average characters per page to consider the page as digital-text.
# §5.2.1: "configurable threshold, default: >50 chars per page average"
_DEFAULT_TEXT_DENSITY_THRESHOLD = 50

# Maximum length of candidate header/footer strings.
_HEADER_FOOTER_MAX_LEN = 120

# Minimum fraction of pages a string must repeat on to be header/footer.
_HEADER_FOOTER_MIN_PAGE_FRACTION = 0.3

# Y-range tolerance (in points) for header/footer consistency.
_HEADER_FOOTER_Y_TOLERANCE = 10.0

# Multi-column: minimum gap between column centers (in points) to count
# as separate columns.
_COLUMN_MIN_GAP = 50.0

# Multi-column: minimum blocks to attempt column detection on a page.
_COLUMN_MIN_BLOCKS = 4

# ---------------------------------------------------------------------------
# Helpers: deterministic IDs
# ---------------------------------------------------------------------------


def _block_id(page_idx: int, block_idx: int) -> str:
    """Generate a deterministic block ID."""
    return f"pdf-p{page_idx:04d}-b{block_idx:04d}"


def _asset_id(page_idx: int, img_idx: int) -> str:
    """Generate a deterministic asset ID."""
    return f"pdf-asset-p{page_idx:04d}-i{img_idx:04d}"


def _toc_block_id(idx: int) -> str:
    """Generate a deterministic TOC entry block ID."""
    return f"pdf-toc-{idx:04d}"


# ---------------------------------------------------------------------------
# Helpers: multi-column detection
# ---------------------------------------------------------------------------


def _detect_columns(
    text_blocks: list[tuple],
    page_width: float,
) -> tuple[int, float, list[list[tuple]]]:
    """Detect multi-column layout by clustering block x-centers.

    Uses a simple gap-based algorithm: sort blocks by x-center, look
    for gaps > ``_COLUMN_MIN_GAP``.

    Args:
        text_blocks: Raw PyMuPDF block tuples ``(x0, y0, x1, y1, text, ...)``.
        page_width: Width of the page in points.

    Returns:
        Tuple of ``(num_columns, confidence, column_groups)`` where
        ``column_groups`` is a list of lists of block tuples, one per
        detected column (left-to-right).  Confidence is in ``[0.0, 1.0]``.
    """
    if len(text_blocks) < _COLUMN_MIN_BLOCKS:
        return 1, 1.0, [text_blocks]

    # Compute x-center for each block
    centers = []
    for b in text_blocks:
        x0, y0, x1, y1 = b[:4]
        centers.append((x0 + x1) / 2.0)

    # Sort by x-center and find gaps
    indexed = sorted(enumerate(centers), key=lambda ic: ic[1])
    sorted_centers = [c for _, c in indexed]

    # Find significant gaps
    gaps: list[tuple[int, float]] = []
    for i in range(1, len(sorted_centers)):
        gap = sorted_centers[i] - sorted_centers[i - 1]
        if gap > _COLUMN_MIN_GAP:
            gaps.append((i, gap))

    if not gaps:
        return 1, 1.0, [text_blocks]

    # Split into column groups
    num_cols = len(gaps) + 1

    # Assign each block to a column based on its x-center
    # Compute column boundary thresholds from gap midpoints
    boundaries: list[float] = []
    for gap_pos, _ in gaps:
        mid = (sorted_centers[gap_pos - 1] + sorted_centers[gap_pos]) / 2.0
        boundaries.append(mid)

    column_groups: list[list[tuple]] = [[] for _ in range(num_cols)]
    for b in text_blocks:
        x_center = (b[0] + b[2]) / 2.0
        col = 0
        for boundary in boundaries:
            if x_center > boundary:
                col += 1
            else:
                break
        column_groups[col].append(b)

    # Sort each column group by y-position (top to bottom)
    for grp in column_groups:
        grp.sort(key=lambda bl: bl[1])  # sort by y0

    # Confidence: based on column separation clarity
    # Higher gap relative to page width → higher confidence
    avg_gap = statistics.mean(g for _, g in gaps)
    confidence = min(1.0, avg_gap / (page_width * 0.15))

    return num_cols, round(confidence, 3), column_groups


def _interleave_columns(column_groups: list[list[tuple]]) -> list[tuple]:
    """Interleave multi-column blocks into reading order.

    For each column group, blocks are already sorted top-to-bottom.
    We read left-column fully, then right-column fully (standard
    Western reading order).  More sophisticated interleaving (e.g.,
    row-by-row across columns) is deferred to Phase 5 / Docling.
    """
    result: list[tuple] = []
    for grp in column_groups:
        result.extend(grp)
    return result


# ---------------------------------------------------------------------------
# Helpers: header/footer detection
# ---------------------------------------------------------------------------


def _detect_headers_footers(
    page_blocks: dict[int, list[tuple]],
    page_heights: dict[int, float],
) -> tuple[set[str], set[str]]:
    """Detect repeated header/footer strings across pages.

    Scans for short text strings that appear at consistent y-positions
    on a significant fraction of pages.

    Args:
        page_blocks: Mapping of page_index → list of raw block tuples.
        page_heights: Mapping of page_index → page height in points.

    Returns:
        Tuple of ``(header_texts, footer_texts)`` — sets of normalized
        text strings identified as headers/footers.
    """
    num_pages = len(page_blocks)
    if num_pages < 3:
        # Too few pages for reliable detection
        return set(), set()

    min_occurrences = max(2, int(num_pages * _HEADER_FOOTER_MIN_PAGE_FRACTION))

    # Collect candidate strings with their y-positions and page indices.
    # Key: normalized text → list of (page_idx, y_center, is_top_region)
    candidates: dict[str, list[tuple[int, float, bool]]] = defaultdict(list)

    for page_idx, blocks in page_blocks.items():
        page_h = page_heights.get(page_idx, 842.0)
        for b in blocks:
            x0, y0, x1, y1 = b[:4]
            text = b[4].strip() if len(b) > 4 else ""
            # Only short text
            if not text or len(text) > _HEADER_FOOTER_MAX_LEN:
                continue
            # Normalize: strip page numbers (common pattern)
            normalized = re.sub(r"^\d+\s*$", "<PAGE_NUM>", text.strip())
            normalized = re.sub(r"\s+", " ", normalized).strip()
            if not normalized:
                continue
            y_center = (y0 + y1) / 2.0
            is_top = y_center < page_h * 0.12
            is_bottom = y_center > page_h * 0.88
            if is_top or is_bottom:
                candidates[normalized].append((page_idx, y_center, is_top))

    header_texts: set[str] = set()
    footer_texts: set[str] = set()

    for text, occurrences in candidates.items():
        if len(occurrences) < min_occurrences:
            continue

        # Check y-position consistency
        y_positions = [y for _, y, _ in occurrences]
        if len(y_positions) >= 2:
            y_range = max(y_positions) - min(y_positions)
            if y_range > _HEADER_FOOTER_Y_TOLERANCE:
                continue

        # Classify as header or footer
        top_count = sum(1 for _, _, is_top in occurrences if is_top)
        if top_count > len(occurrences) / 2:
            header_texts.add(text)
        else:
            footer_texts.add(text)

    return header_texts, footer_texts


def _normalize_hf_text(text: str) -> str:
    """Normalize text for header/footer matching."""
    normalized = re.sub(r"^\d+\s*$", "<PAGE_NUM>", text.strip())
    return re.sub(r"\s+", " ", normalized).strip()


# ---------------------------------------------------------------------------
# Helpers: metadata & outline
# ---------------------------------------------------------------------------


def _build_catalog_from_metadata(meta: dict[str, str]) -> CatalogRecord:
    """Build CatalogRecord from PDF metadata dict.

    PDF metadata is notoriously unreliable — treat as weak evidence.
    """
    catalog = CatalogRecord()
    provenance: dict[str, dict[str, Any]] = {}

    if title := (meta.get("title") or "").strip():
        catalog.title = title
        provenance["title"] = {"source": "pdf:metadata", "confidence": 0.5}

    if author := (meta.get("author") or "").strip():
        catalog.authors = [a.strip() for a in author.split(",") if a.strip()]
        provenance["authors"] = {"source": "pdf:metadata", "confidence": 0.5}

    if subject := (meta.get("subject") or "").strip():
        catalog.abstract = subject
        provenance["abstract"] = {"source": "pdf:metadata:subject", "confidence": 0.3}

    if keywords := (meta.get("keywords") or "").strip():
        catalog.keywords = [k.strip() for k in keywords.split(",") if k.strip()]
        provenance["keywords"] = {"source": "pdf:metadata", "confidence": 0.5}

    if creation_date := (meta.get("creationDate") or "").strip():
        # PDF dates are D:YYYYMMDDHHmmSS format — extract what we can
        m = re.match(r"D:(\d{4})(\d{2})?(\d{2})?", creation_date)
        if m:
            parts = [m.group(1)]
            if m.group(2):
                parts.append(m.group(2))
            if m.group(3):
                parts.append(m.group(3))
            catalog.published_date = "-".join(parts)
            provenance["published_date"] = {"source": "pdf:metadata:creationDate"}

    catalog.work_type = "document"
    catalog.provenance = provenance
    return catalog


def _extract_toc_blocks(toc: list[list], total_pages: int) -> list[Block]:
    """Convert PDF outline/TOC to TOC_ENTRY blocks.

    PyMuPDF ``doc.get_toc()`` returns ``[[level, title, page_num], ...]``.

    Args:
        toc: List of ``[level, title, page_num]`` entries.
        total_pages: Total page count (for validation).

    Returns:
        List of TOC_ENTRY blocks.
    """
    blocks: list[Block] = []
    for idx, entry in enumerate(toc):
        if len(entry) < 3:
            continue
        level, title, page_num = entry[0], str(entry[1]).strip(), entry[2]
        if not title:
            continue
        # page_num is 1-based in PyMuPDF TOC; convert to 0-based
        page_idx = max(0, page_num - 1) if isinstance(page_num, int) else None
        blocks.append(Block(
            block_id=_toc_block_id(idx),
            block_type=BlockType.TOC_ENTRY,
            text=title,
            level=int(level) if isinstance(level, (int, float)) else 1,
            loc=SourceLocation(page_index=page_idx),
            properties={"toc_page": page_num},
        ))
    return blocks


# ---------------------------------------------------------------------------
# Helpers: block classification
# ---------------------------------------------------------------------------

# Heuristic patterns for block type classification
_HEADING_PATTERN = re.compile(
    r"^(?:\d+\.)+\s+\S|"              # "1.2.3 Title"
    r"^(?:Chapter|Section|Part)\s+\d",  # "Chapter 1"
    re.IGNORECASE,
)


def _classify_block_type(
    text: str,
    bbox: tuple[float, float, float, float],
    page_width: float,
    *,
    is_header: bool = False,
    is_footer: bool = False,
) -> BlockType:
    """Heuristic block type classification for PDF text blocks.

    Without font metadata (which requires dict-mode extraction), we
    rely on position, text patterns, and length heuristics.

    Args:
        text: Block text content.
        bbox: Block bounding box ``(x0, y0, x1, y1)``.
        page_width: Page width for centering heuristic.
        is_header: True if identified as page header.
        is_footer: True if identified as page footer.

    Returns:
        Best-guess BlockType.
    """
    if is_header:
        return BlockType.PAGE_HEADER
    if is_footer:
        return BlockType.PAGE_FOOTER

    stripped = text.strip()

    # Short centered text → possible heading
    x0, y0, x1, y1 = bbox
    block_width = x1 - x0
    block_center = (x0 + x1) / 2.0
    page_center = page_width / 2.0
    is_centered = abs(block_center - page_center) < page_width * 0.1

    # Very short, centered → heading candidate
    if len(stripped) < 80 and is_centered and not stripped.endswith("."):
        return BlockType.HEADING

    # Numbered section pattern
    if _HEADING_PATTERN.match(stripped) and len(stripped) < 120:
        return BlockType.HEADING

    # Default
    return BlockType.PARAGRAPH


# ---------------------------------------------------------------------------
# PDF Extractor class
# ---------------------------------------------------------------------------


class PdfExtractor:
    """PyMuPDF-based PDF extractor producing DocumentIR.

    Implements :class:`DocumentExtractorProtocol`.

    The extractor operates in **hybrid mode** by default: each page's text
    density is evaluated independently, and the appropriate track (digital
    or scanned) is selected per-page.

    Args:
        text_density_threshold: Minimum average characters per page to
            consider a page as digital-text.  Default: 50.

    Raises:
        ExtractionError: If PyMuPDF is not installed.
    """

    def __init__(
        self,
        text_density_threshold: int = _DEFAULT_TEXT_DENSITY_THRESHOLD,
    ) -> None:
        if not _HAS_PYMUPDF:
            raise ExtractionError(
                "PyMuPDF is required for PDF extraction. "
                "Install with: pip install PyMuPDF",
                format="pdf",
            )
        self._text_density_threshold = text_density_threshold

    @property
    def supported_formats(self) -> list[DocumentFormat]:
        """Formats this extractor can handle."""
        return [DocumentFormat.PDF]

    async def extract(
        self,
        path: Path,
        *,
        config: dict[str, Any] | None = None,
    ) -> DocumentIR:
        """Parse a PDF file and produce DocumentIR.

        Args:
            path: Path to the PDF file.
            config: Optional extraction configuration overrides.
                Supports:
                - ``pdf.text_density_threshold`` (int): chars/page threshold.
                - ``pdf.extract_images`` (bool): extract embedded images
                  (default True).
                - ``pdf.detect_columns`` (bool): enable multi-column
                  detection (default True).
                - ``pdf.suppress_headers_footers`` (bool): detect and tag
                  headers/footers (default True).

        Returns:
            Populated DocumentIR.

        Raises:
            ExtractionError: If the file cannot be read, is encrypted,
                or cannot be parsed.
        """
        config = config or {}
        pdf_config = config.get("pdf", {})
        text_threshold = pdf_config.get(
            "text_density_threshold", self._text_density_threshold,
        )
        extract_images = pdf_config.get("extract_images", True)
        detect_cols = pdf_config.get("detect_columns", True)
        suppress_hf = pdf_config.get("suppress_headers_footers", True)

        # --- Read file ---
        path = Path(path)
        if not path.exists():
            raise ExtractionError(
                f"PDF file not found: {path}",
                format="pdf",
                source_path=str(path),
            )

        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ExtractionError(
                f"Cannot read PDF file: {exc}",
                format="pdf",
                source_path=str(path),
                cause=exc,
            ) from exc

        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        # --- Open with PyMuPDF ---
        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise ExtractionError(
                f"PyMuPDF cannot open file: {exc}",
                format="pdf",
                source_path=str(path),
                cause=exc,
            ) from exc

        try:
            return self._extract_from_doc(
                doc,
                source_path=str(path),
                content_hash=content_hash,
                text_threshold=text_threshold,
                extract_images=extract_images,
                detect_cols=detect_cols,
                suppress_hf=suppress_hf,
            )
        finally:
            doc.close()

    def _extract_from_doc(
        self,
        doc: Any,  # fitz.Document
        *,
        source_path: str,
        content_hash: str,
        text_threshold: int,
        extract_images: bool,
        detect_cols: bool,
        suppress_hf: bool,
    ) -> DocumentIR:
        """Core extraction logic operating on an open fitz.Document.

        Separated from ``extract()`` for testability.
        """
        # --- Encryption check (§21.1) ---
        if doc.is_encrypted:
            raise ExtractionError(
                "PDF is encrypted. Decryption is required before extraction.",
                format="pdf",
                source_path=source_path,
            )

        num_pages = len(doc)
        warnings: list[str] = []

        # --- Metadata ---
        catalog = _build_catalog_from_metadata(doc.metadata or {})
        catalog.page_count = num_pages

        # --- Outline / TOC ---
        toc = doc.get_toc() or []
        toc_blocks = _extract_toc_blocks(toc, num_pages)

        # ================================================================
        # Pass 1: collect raw blocks per page + page metadata
        # ================================================================
        raw_page_blocks: dict[int, list[tuple]] = {}
        page_heights: dict[int, float] = {}
        page_widths: dict[int, float] = {}
        page_infos: list[PageInfo] = []
        page_text_lengths: dict[int, int] = {}

        for page_idx in range(num_pages):
            page = doc[page_idx]
            rect = page.rect
            page_widths[page_idx] = rect.width
            page_heights[page_idx] = rect.height

            # Get raw text for density check
            raw_text = page.get_text("text") or ""
            page_text_lengths[page_idx] = len(raw_text.strip())

            has_text = page_text_lengths[page_idx] >= text_threshold

            page_infos.append(PageInfo(
                page_index=page_idx,
                width=rect.width,
                height=rect.height,
                has_text_layer=has_text,
            ))

            if has_text:
                # Digital track: extract blocks with sort=True
                blocks = page.get_text("blocks", sort=True)
                # Filter to text blocks only (type 0 = text, 1 = image)
                text_blocks = [b for b in blocks if b[6] == 0]
                raw_page_blocks[page_idx] = text_blocks
            else:
                raw_page_blocks[page_idx] = []
                warnings.append(
                    f"Page {page_idx}: low text density "
                    f"({page_text_lengths[page_idx]} chars < {text_threshold}), "
                    f"marked for OCR"
                )

        # ================================================================
        # Pass 2: header/footer detection (cross-page)
        # ================================================================
        header_texts: set[str] = set()
        footer_texts: set[str] = set()

        if suppress_hf and num_pages >= 3:
            header_texts, footer_texts = _detect_headers_footers(
                raw_page_blocks, page_heights,
            )
            if header_texts or footer_texts:
                logger.debug(
                    "Detected %d header patterns, %d footer patterns",
                    len(header_texts), len(footer_texts),
                )

        # ================================================================
        # Pass 3: per-page block extraction with classification
        # ================================================================
        all_blocks: list[Block] = []
        all_assets: list[Asset] = []
        global_block_idx = 0

        for page_idx in range(num_pages):
            page_w = page_widths[page_idx]
            page_h = page_heights[page_idx]
            page_block_ids: list[str] = []

            text_blocks = raw_page_blocks.get(page_idx, [])

            if not text_blocks:
                # Scanned page — no text blocks to process.
                # Add a placeholder block for the page.
                bid = _block_id(page_idx, 0)
                all_blocks.append(Block(
                    block_id=bid,
                    block_type=BlockType.PARAGRAPH,
                    text="",
                    loc=SourceLocation(page_index=page_idx),
                    confidence=0.0,
                    properties={"needs_ocr": True},
                ))
                page_block_ids.append(bid)
                page_infos[page_idx].block_ids = page_block_ids

                # Extract images for scanned pages (useful for OCR)
                if extract_images:
                    page = doc[page_idx]
                    page_assets = self._extract_page_images(
                        page, page_idx, len(all_assets),
                    )
                    all_assets.extend(page_assets)
                continue

            # --- Multi-column detection ---
            if detect_cols:
                num_cols, col_confidence, column_groups = _detect_columns(
                    text_blocks, page_w,
                )
                if num_cols > 1:
                    text_blocks = _interleave_columns(column_groups)
                    logger.debug(
                        "Page %d: %d columns detected (confidence %.2f)",
                        page_idx, num_cols, col_confidence,
                    )
            else:
                num_cols = 1
                col_confidence = 1.0

            # --- Process text blocks ---
            block_idx_on_page = 0
            for raw_block in text_blocks:
                x0, y0, x1, y1 = raw_block[:4]
                text = raw_block[4] if len(raw_block) > 4 else ""
                text = text.rstrip("\n").strip()

                if not text:
                    continue

                # Header/footer classification
                normalized = _normalize_hf_text(text)
                is_header = normalized in header_texts
                is_footer = normalized in footer_texts

                block_type = _classify_block_type(
                    text,
                    (x0, y0, x1, y1),
                    page_w,
                    is_header=is_header,
                    is_footer=is_footer,
                )

                # Heading level heuristic from font size would require
                # dict-mode extraction.  For now, heading blocks get
                # level=1 (will be reinforced by TOC in Phase 4).
                level = 1 if block_type == BlockType.HEADING else 0

                bid = _block_id(page_idx, block_idx_on_page)
                props: dict[str, Any] = {}
                if num_cols > 1:
                    props["column_count"] = num_cols
                    props["column_confidence"] = col_confidence

                all_blocks.append(Block(
                    block_id=bid,
                    block_type=block_type,
                    text=text,
                    level=level,
                    loc=SourceLocation(
                        page_index=page_idx,
                        bbox=(x0, y0, x1, y1),
                    ),
                    properties=props,
                ))
                page_block_ids.append(bid)
                block_idx_on_page += 1

            page_infos[page_idx].block_ids = page_block_ids

            # --- Image extraction ---
            if extract_images:
                page = doc[page_idx]
                page_assets = self._extract_page_images(
                    page, page_idx, len(all_assets),
                )
                all_assets.extend(page_assets)

        # ================================================================
        # Build heading hierarchy from TOC entries
        # ================================================================
        # The TOC provides authoritative heading structure.  We use it
        # to upgrade PARAGRAPH blocks that match TOC titles to HEADING.
        toc_title_set: dict[str, int] = {}
        for tb in toc_blocks:
            key = tb.text.strip().lower()
            toc_title_set[key] = tb.level

        for block in all_blocks:
            if block.block_type == BlockType.PARAGRAPH:
                key = block.text.strip().lower()
                if key in toc_title_set:
                    block.block_type = BlockType.HEADING
                    block.level = toc_title_set[key]
                    block.properties["toc_reinforced"] = True

        # ================================================================
        # Build DocumentIR
        # ================================================================
        doc_id = f"pdf:{content_hash[:16]}"

        # Compute stats
        digital_pages = sum(1 for pi in page_infos if pi.has_text_layer)
        scanned_pages = num_pages - digital_pages

        doc_ir = DocumentIR(
            doc_id=doc_id,
            source_path=source_path,
            format=DocumentFormat.PDF,
            content_hash=content_hash,
            language_primary=catalog.language_primary,
            catalog=catalog,
            blocks=all_blocks,  # flat for PDF; hierarchy built in normalizer
            assets=all_assets,
            pages=page_infos,
            extraction_warnings=warnings,
            extraction_stats={
                "total_pages": num_pages,
                "digital_pages": digital_pages,
                "scanned_pages": scanned_pages,
                "block_count": len(all_blocks),
                "asset_count": len(all_assets),
                "toc_entries": len(toc_blocks),
                "header_patterns": len(header_texts),
                "footer_patterns": len(footer_texts),
            },
        )

        logger.info(
            "PDF extraction complete: %s (%d pages, %d blocks, %d assets, "
            "%d digital / %d scanned)",
            source_path,
            num_pages,
            len(all_blocks),
            len(all_assets),
            digital_pages,
            scanned_pages,
        )

        return doc_ir

    @staticmethod
    def _extract_page_images(
        page: Any,  # fitz.Page
        page_idx: int,
        asset_offset: int,
    ) -> list[Asset]:
        """Extract embedded images from a PDF page.

        Args:
            page: A fitz.Page object.
            page_idx: 0-based page index.
            asset_offset: Offset for asset ID generation (to maintain
                uniqueness across pages).

        Returns:
            List of Asset objects for extracted images.
        """
        assets: list[Asset] = []
        try:
            images = page.get_images(full=True)
        except Exception:
            # Some pages may fail image extraction
            return assets

        for img_idx, img_info in enumerate(images):
            # img_info is a tuple: (xref, smask, width, height, bpc, cs, alt, name, filter, referencer)
            xref = img_info[0]
            width = img_info[2] if len(img_info) > 2 else 0
            height = img_info[3] if len(img_info) > 3 else 0

            # Determine MIME type from color space / filter
            img_filter = img_info[8] if len(img_info) > 8 else ""
            if isinstance(img_filter, str) and "JPEG" in img_filter.upper():
                mime = "image/jpeg"
            else:
                mime = "image/png"

            aid = _asset_id(page_idx, asset_offset + img_idx)
            assets.append(Asset(
                asset_id=aid,
                kind=AssetKind.IMAGE,
                mime_type=mime,
                loc=SourceLocation(page_index=page_idx),
                properties={
                    "xref": xref,
                    "width": width,
                    "height": height,
                },
            ))

        return assets
