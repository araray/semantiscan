# semantiscan/ingestion/enrichment/ocr_enricher.py
"""
OCR & Language enrichment step for DocumentIR.

Implements the OCR and language-identification portions of **Stage 4:
ENRICH** in the rich document ingestion pipeline.  Given a DocumentIR
produced by a format-specific extractor, this module:

1. **OCR scanned pages:** Finds pages/blocks marked ``needs_ocr=True``
   (set by PDF/DJVU extractors during Phase 1), rasterizes them via
   PyMuPDF's ``page.get_pixmap()``, and runs the configured OCR engine.
   Pages are processed **concurrently** up to ``max_concurrent_pages``
   (default 4) using ``asyncio.gather()`` with a bounded semaphore.
   Results update block text, confidence, and provenance.

2. **Per-block language identification:** Runs the configured LID engine
   on every text block (≥20 chars) and sets ``block.language`` with the
   detected BCP47 tag.  Aggregates block-level results to set
   ``doc_ir.language_primary`` if not already populated.

3. **Per-page OCR confidence tracking:** Updates ``PageInfo.ocr_confidence``
   for each OCR'd page, enabling downstream confidence-driven reprocessing.

Design principles:
    - **Fail-partial, not fail-total (DC-6):** A single OCR failure does
      not abort the entire document.  Errors are logged and accumulated
      in ``doc_ir.extraction_warnings``.
    - **Engine-agnostic:** Works with any ``OcrEngineProtocol`` and
      ``LanguageIdentifierProtocol`` implementation.
    - **Async-first:** All I/O-bound operations (OCR, LID model inference)
      run via async/await.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §6.1 (OCR Engines)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §8.1 (Language ID)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §18.1 (Events)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
    PageInfo,
    SourceLocation,
)
from semantiscan.ingestion.protocols import (
    LanguageIdentifierProtocol,
    OcrEngineProtocol,
    OcrResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional dependency: PyMuPDF for page rasterization
# ---------------------------------------------------------------------------
try:
    import fitz

    _HAS_PYMUPDF = True
except ImportError:
    _HAS_PYMUPDF = False


# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

# Minimum OCR confidence below which the result is flagged as low-quality.
_DEFAULT_OCR_CONFIDENCE_THRESHOLD = 0.3

# DPI for page rasterization (higher = better OCR, slower).
_DEFAULT_RASTERIZE_DPI = 300

# Minimum text length for language detection.
_MIN_LID_TEXT_LENGTH = 20

# Default maximum concurrent OCR pages (0 = sequential).
# Can be overridden via config["max_concurrent_pages"].
_DEFAULT_MAX_CONCURRENT_OCR = 4


# ---------------------------------------------------------------------------
# OCR Enrichment
# ---------------------------------------------------------------------------


async def enrich_with_ocr(
    doc_ir: DocumentIR,
    ocr_engine: OcrEngineProtocol,
    *,
    source_path: str | Path | None = None,
    languages: list[str] | None = None,
    dpi: int = _DEFAULT_RASTERIZE_DPI,
    confidence_threshold: float = _DEFAULT_OCR_CONFIDENCE_THRESHOLD,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run OCR on scanned pages/blocks in a DocumentIR.

    For PDF documents, scanned pages are rasterized via PyMuPDF and
    passed to the OCR engine.  For other formats, blocks with
    ``needs_ocr=True`` in their properties are processed individually.

    Args:
        doc_ir: The DocumentIR to enrich (modified in-place).
        ocr_engine: OCR engine implementing ``OcrEngineProtocol``.
        source_path: Path to the original document file (needed for
            PDF page rasterization).  If None, falls back to
            ``doc_ir.source_path``.
        languages: BCP47 language hints for OCR.
        dpi: Resolution for page rasterization.
        confidence_threshold: Below this, results are flagged as
            low-confidence in ``extraction_warnings``.
        config: Additional OCR engine configuration.

    Returns:
        Stats dict with keys: ``pages_ocrd``, ``blocks_updated``,
        ``avg_confidence``, ``low_confidence_pages``, ``errors``,
        ``duration_ms``.
    """
    start_time = time.monotonic()
    stats: dict[str, Any] = {
        "pages_ocrd": 0,
        "blocks_updated": 0,
        "avg_confidence": 0.0,
        "low_confidence_pages": 0,
        "errors": 0,
        "duration_ms": 0.0,
    }

    # Resolve source path for rasterization
    src = Path(source_path) if source_path else Path(doc_ir.source_path)

    if doc_ir.format == DocumentFormat.PDF:
        stats = await _ocr_pdf_pages(
            doc_ir, ocr_engine, src, languages, dpi,
            confidence_threshold, config or {},
        )
    else:
        # For non-PDF formats: process blocks marked needs_ocr
        stats = await _ocr_marked_blocks(
            doc_ir, ocr_engine, languages, confidence_threshold, config or {},
        )

    stats["duration_ms"] = round((time.monotonic() - start_time) * 1000, 1)

    # Update extraction_stats
    doc_ir.extraction_stats["ocr_pages"] = stats["pages_ocrd"]
    doc_ir.extraction_stats["ocr_blocks_updated"] = stats["blocks_updated"]
    doc_ir.extraction_stats["ocr_avg_confidence"] = stats["avg_confidence"]
    doc_ir.extraction_stats["ocr_engine"] = ocr_engine.engine_name

    logger.info(
        "OCR enrichment complete: %d pages, %d blocks updated, "
        "avg confidence %.3f, %d errors (%.1f ms)",
        stats["pages_ocrd"],
        stats["blocks_updated"],
        stats["avg_confidence"],
        stats["errors"],
        stats["duration_ms"],
    )

    return stats


async def _ocr_pdf_pages(
    doc_ir: DocumentIR,
    ocr_engine: OcrEngineProtocol,
    source_path: Path,
    languages: list[str] | None,
    dpi: int,
    confidence_threshold: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """OCR scanned pages in a PDF DocumentIR.

    Rasterizes pages using PyMuPDF's ``page.get_pixmap()`` and runs
    OCR on each scanned page.  Pages are processed concurrently up
    to ``max_concurrent_pages`` (from config, default 4) using
    ``asyncio.gather()`` with a semaphore for back-pressure.

    Concurrency model:
        - Page rasterization is sequential (PyMuPDF ``fitz.Document``
          is not thread-safe), so all images are rasterized first.
        - OCR calls (which internally run in thread executors) are
          dispatched concurrently with a bounded semaphore.
        - Block updates are applied sequentially after all OCR
          completes to avoid mutation races on ``doc_ir``.

    Args:
        doc_ir: PDF DocumentIR to enrich.
        ocr_engine: OCR engine to use.
        source_path: Path to the PDF file.
        languages: BCP47 language hints.
        dpi: Rasterization resolution.
        confidence_threshold: Low-confidence threshold.
        config: Engine config.

    Returns:
        Stats dict.
    """
    stats: dict[str, Any] = {
        "pages_ocrd": 0,
        "blocks_updated": 0,
        "avg_confidence": 0.0,
        "low_confidence_pages": 0,
        "errors": 0,
    }

    if not _HAS_PYMUPDF:
        logger.warning(
            "PyMuPDF not available — cannot rasterize PDF pages for OCR"
        )
        doc_ir.extraction_warnings.append(
            "OCR skipped: PyMuPDF not available for page rasterization"
        )
        return stats

    if not source_path.is_file():
        logger.warning("PDF source file not found for OCR: %s", source_path)
        doc_ir.extraction_warnings.append(
            f"OCR skipped: source file not found: {source_path}"
        )
        return stats

    # Find scanned pages (has_text_layer=False)
    scanned_pages: list[PageInfo] = [
        pi for pi in doc_ir.pages if not pi.has_text_layer
    ]
    if not scanned_pages:
        logger.debug("No scanned pages to OCR in %s", source_path)
        return stats

    # Build block index: page_index → list of blocks on that page
    page_block_map: dict[int, list[Block]] = {}
    for block in doc_ir.all_blocks():
        if block.loc.page_index is not None:
            page_block_map.setdefault(block.loc.page_index, []).append(block)

    # --- Phase 1: Rasterize all scanned pages (sequential, fitz not thread-safe) ---
    rasterized: list[tuple[PageInfo, int, bytes]] = []  # (page_info, page_idx, img_bytes)

    try:
        doc = fitz.open(str(source_path))
    except Exception as exc:
        logger.warning("Failed to open PDF for OCR rasterization: %s", exc)
        stats["errors"] += 1
        return stats

    try:
        for page_info in scanned_pages:
            pidx = page_info.page_index
            if pidx >= len(doc):
                continue

            try:
                page = doc[pidx]
                zoom = dpi / 72.0  # PyMuPDF default is 72 DPI
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat)
                img_bytes = pix.tobytes("png")
                rasterized.append((page_info, pidx, img_bytes))
            except Exception as exc:
                logger.warning("Failed to rasterize page %d: %s", pidx, exc)
                stats["errors"] += 1
                doc_ir.extraction_warnings.append(
                    f"OCR: failed to rasterize page {pidx}: {exc}"
                )
    finally:
        doc.close()

    if not rasterized:
        return stats

    # --- Phase 2: Run OCR concurrently with bounded parallelism ---
    max_concurrent = config.get("max_concurrent_pages", _DEFAULT_MAX_CONCURRENT_OCR)
    if max_concurrent <= 0:
        max_concurrent = len(rasterized)  # unbounded

    semaphore = asyncio.Semaphore(max_concurrent)

    async def _ocr_one(img_data: bytes, pidx: int) -> tuple[int, OcrResult | None]:
        """OCR a single page under semaphore control."""
        async with semaphore:
            try:
                result = await ocr_engine.ocr(
                    img_data,
                    languages=languages,
                    config=config,
                )
                return (pidx, result)
            except Exception as exc:
                logger.warning("OCR failed on page %d: %s", pidx, exc)
                return (pidx, None)

    tasks = [
        _ocr_one(img_bytes, pidx)
        for (_page_info, pidx, img_bytes) in rasterized
    ]
    ocr_results = await asyncio.gather(*tasks)

    # --- Phase 3: Apply results (sequential, mutates doc_ir) ---
    # Build a quick lookup from rasterized list for page_info access
    pidx_to_page_info = {pidx: pi for (pi, pidx, _) in rasterized}

    confidences: list[float] = []

    for pidx, result in ocr_results:
        if result is None:
            stats["errors"] += 1
            doc_ir.extraction_warnings.append(
                f"OCR: engine error on page {pidx}"
            )
            continue

        page_info = pidx_to_page_info[pidx]
        stats["pages_ocrd"] += 1
        confidences.append(result.confidence)

        # Update page info
        page_info.has_text_layer = True  # Now has OCR text
        page_info.ocr_confidence = result.confidence

        if result.confidence < confidence_threshold:
            stats["low_confidence_pages"] += 1
            doc_ir.extraction_warnings.append(
                f"OCR: low confidence ({result.confidence:.3f}) on page {pidx}"
            )

        # Update blocks on this page
        page_blocks = page_block_map.get(pidx, [])
        if page_blocks and result.text:
            for block in page_blocks:
                if block.properties.get("needs_ocr"):
                    block.text = result.text
                    block.confidence = result.confidence
                    block.properties["ocr_engine"] = ocr_engine.engine_name
                    block.properties["ocr_confidence"] = result.confidence
                    block.properties.pop("needs_ocr", None)
                    stats["blocks_updated"] += 1
        elif result.text:
            new_block = Block(
                block_id=f"ocr-p{pidx:04d}-b0000",
                block_type=BlockType.PARAGRAPH,
                text=result.text,
                loc=SourceLocation(page_index=pidx),
                confidence=result.confidence,
                properties={
                    "ocr_engine": ocr_engine.engine_name,
                    "ocr_confidence": result.confidence,
                },
            )
            doc_ir.blocks.append(new_block)
            page_info.block_ids.append(new_block.block_id)
            stats["blocks_updated"] += 1

    stats["avg_confidence"] = (
        round(sum(confidences) / len(confidences), 4)
        if confidences
        else 0.0
    )

    return stats


async def _ocr_marked_blocks(
    doc_ir: DocumentIR,
    ocr_engine: OcrEngineProtocol,
    languages: list[str] | None,
    confidence_threshold: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """OCR blocks marked with ``needs_ocr=True`` (non-PDF formats).

    For DJVU and other formats where scanned content is flagged at the
    block level rather than page level.

    Args:
        doc_ir: DocumentIR to enrich.
        ocr_engine: OCR engine to use.
        languages: BCP47 language hints.
        confidence_threshold: Low-confidence threshold.
        config: Engine config.

    Returns:
        Stats dict.
    """
    stats: dict[str, Any] = {
        "pages_ocrd": 0,
        "blocks_updated": 0,
        "avg_confidence": 0.0,
        "low_confidence_pages": 0,
        "errors": 0,
    }

    # For non-PDF formats, OCR integration is limited without
    # rasterization capability.  This handles cases where image
    # bytes are available in asset references.
    marked_blocks = [
        b for b in doc_ir.all_blocks()
        if b.properties.get("needs_ocr")
    ]

    if not marked_blocks:
        return stats

    logger.info(
        "Found %d blocks marked for OCR in %s document",
        len(marked_blocks),
        doc_ir.format.value,
    )

    # For now, log that OCR integration for non-PDF scanned content
    # requires the page rasterization path (Phase 2+ DJVU upgrade).
    doc_ir.extraction_warnings.append(
        f"OCR: {len(marked_blocks)} blocks need OCR but rasterization "
        f"not available for {doc_ir.format.value} format. "
        f"Full support requires python-djvulibre (Phase 2+)."
    )

    return stats


# ---------------------------------------------------------------------------
# Language Identification Enrichment
# ---------------------------------------------------------------------------


async def enrich_with_language_detection(
    doc_ir: DocumentIR,
    language_detector: LanguageIdentifierProtocol,
    *,
    min_text_length: int = _MIN_LID_TEXT_LENGTH,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run language identification on blocks in a DocumentIR.

    Sets ``block.language`` on each text block with ≥ ``min_text_length``
    characters.  Aggregates results to set ``doc_ir.language_primary``
    if not already populated from metadata.

    Args:
        doc_ir: The DocumentIR to enrich (modified in-place).
        language_detector: LID engine implementing
            ``LanguageIdentifierProtocol``.
        min_text_length: Minimum text length for reliable detection.
        config: Additional LID engine configuration.

    Returns:
        Stats dict with keys: ``blocks_detected``, ``languages_found``,
        ``primary_language``, ``duration_ms``.
    """
    start_time = time.monotonic()
    stats: dict[str, Any] = {
        "blocks_detected": 0,
        "blocks_skipped": 0,
        "languages_found": {},
        "primary_language": doc_ir.language_primary,
        "duration_ms": 0.0,
    }

    lang_counter: Counter[str] = Counter()
    all_blocks = doc_ir.all_blocks()

    for block in all_blocks:
        text = block.text.strip()
        if len(text) < min_text_length:
            stats["blocks_skipped"] += 1
            continue

        # Skip blocks that already have language set (from metadata)
        if block.language:
            lang_counter[block.language] += 1
            continue

        try:
            result = await language_detector.identify(text, config=config)
        except Exception as exc:
            logger.debug("LID failed for block %s: %s", block.block_id, exc)
            continue

        if result.language and result.language != "und":
            block.language = result.language
            block.properties["lid_confidence"] = result.confidence
            lang_counter[result.language] += 1
            stats["blocks_detected"] += 1

    # Aggregate: set document-level primary language if not set
    if lang_counter and not doc_ir.language_primary:
        primary, count = lang_counter.most_common(1)[0]
        doc_ir.language_primary = primary
        doc_ir.catalog.language_primary = primary

        # Build full language list
        all_langs = sorted(lang_counter.keys())
        if all_langs and not doc_ir.catalog.languages:
            doc_ir.catalog.languages = all_langs

    stats["primary_language"] = doc_ir.language_primary
    stats["languages_found"] = dict(lang_counter)
    stats["duration_ms"] = round((time.monotonic() - start_time) * 1000, 1)

    logger.info(
        "Language detection complete: %d blocks detected, primary=%s, "
        "languages=%s (%.1f ms)",
        stats["blocks_detected"],
        stats["primary_language"],
        stats["languages_found"],
        stats["duration_ms"],
    )

    return stats
