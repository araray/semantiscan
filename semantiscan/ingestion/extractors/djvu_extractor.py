# semantiscan/ingestion/extractors/djvu_extractor.py
"""
DJVU document extractor — stub with graceful degradation.

Implements ``DocumentExtractorProtocol`` for DJVU documents.  DJVU is
common for scanned books and legacy archives (particularly prevalent in
Eastern European, Russian, and historical mathematical collections).

Extraction strategy (degradation cascade):

1. ``python-djvulibre`` bindings → direct text + image extraction
2. ``djvutxt`` / ``ddjvu`` CLI tools → subprocess-based extraction
3. Neither available → emit warning, report install instructions

This Phase 1 implementation provides:
- Dependency detection and helpful error messages
- File validation (magic bytes)
- Subprocess-based text extraction via ``djvutxt`` (if on PATH)
- Stub for ``python-djvulibre`` (Phase 2: OCR integration)

Full OCR integration for scanned DJVU pages is deferred to Phase 2.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5.4 (DJVU Extraction)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from semantiscan.exceptions import ExtractionError
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
    PageInfo,
    SourceLocation,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dependency detection
# ---------------------------------------------------------------------------

def _has_python_djvulibre() -> bool:
    """Check if python-djvulibre bindings are importable."""
    try:
        import djvu  # noqa: F401
        return True
    except ImportError:
        return False


def _has_djvutxt() -> bool:
    """Check if ``djvutxt`` CLI tool is on PATH."""
    return shutil.which("djvutxt") is not None


def _has_ddjvu() -> bool:
    """Check if ``ddjvu`` CLI tool is on PATH."""
    return shutil.which("ddjvu") is not None


# DJVU magic bytes: "AT&T"
_DJVU_MAGIC = b"AT&T"


def _validate_djvu_magic(path: Path) -> None:
    """Validate file has DJVU magic bytes.

    Raises:
        ExtractionError: If magic bytes don't match.
    """
    try:
        with open(path, "rb") as f:
            header = f.read(4)
    except OSError as exc:
        raise ExtractionError(
            f"Cannot read DJVU file: {exc}",
            format="djvu",
            source_path=str(path),
            cause=exc,
        ) from exc

    if header != _DJVU_MAGIC:
        raise ExtractionError(
            f"Invalid DJVU file (bad magic bytes): {path}",
            format="djvu",
            source_path=str(path),
        )


# ---------------------------------------------------------------------------
# Subprocess-based text extraction
# ---------------------------------------------------------------------------

def _extract_text_via_djvutxt(path: Path) -> str:
    """Extract text from a DJVU file using the ``djvutxt`` CLI tool.

    Args:
        path: Path to the DJVU file.

    Returns:
        Extracted text.

    Raises:
        ExtractionError: If the subprocess fails.
    """
    try:
        result = subprocess.run(
            ["djvutxt", str(path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            raise ExtractionError(
                f"djvutxt failed (exit {result.returncode}): {result.stderr.strip()}",
                format="djvu",
                source_path=str(path),
            )
        return result.stdout
    except FileNotFoundError:
        raise ExtractionError(
            "djvutxt not found on PATH",
            format="djvu",
            source_path=str(path),
        )
    except subprocess.TimeoutExpired:
        raise ExtractionError(
            "djvutxt timed out (120s)",
            format="djvu",
            source_path=str(path),
        )


def _extract_page_count_via_djvused(path: Path) -> int | None:
    """Get DJVU page count via ``djvused -e n``."""
    djvused = shutil.which("djvused")
    if not djvused:
        return None
    try:
        result = subprocess.run(
            ["djvused", str(path), "-e", "n"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
    except (ValueError, subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


# ---------------------------------------------------------------------------
# DJVU Extractor class
# ---------------------------------------------------------------------------

# Install instructions for user-facing messages
_INSTALL_INSTRUCTIONS = (
    "DJVU extraction requires one of:\n"
    "  1. python-djvulibre: pip install python-djvulibre\n"
    "  2. DjVuLibre CLI tools: apt install djvulibre-bin (Debian/Ubuntu)\n"
    "     or brew install djvulibre (macOS)"
)


class DjvuExtractor:
    """DJVU document extractor with graceful degradation.

    Implements :class:`DocumentExtractorProtocol`.

    Attempts extraction in this order:

    1. ``python-djvulibre`` Python bindings (highest fidelity).
    2. ``djvutxt`` CLI tool (subprocess fallback).
    3. If neither available, raises :class:`ExtractionError` with
       helpful install instructions.

    Args:
        prefer_text_layer: If True (default), attempt hidden text layer
            before falling back to OCR.  Matches config
            ``document.djvu.prefer_text_layer``.
    """

    def __init__(self, prefer_text_layer: bool = True) -> None:
        self._prefer_text_layer = prefer_text_layer
        self._has_bindings = _has_python_djvulibre()
        self._has_cli = _has_djvutxt()

    @property
    def supported_formats(self) -> list[DocumentFormat]:
        """Formats this extractor can handle."""
        return [DocumentFormat.DJVU]

    @property
    def is_available(self) -> bool:
        """Return True if at least one extraction backend is available."""
        return self._has_bindings or self._has_cli

    @property
    def backend(self) -> str:
        """Return the name of the active backend."""
        if self._has_bindings:
            return "python-djvulibre"
        if self._has_cli:
            return "djvutxt"
        return "none"

    async def extract(
        self,
        path: Path,
        *,
        config: dict[str, Any] | None = None,
    ) -> DocumentIR:
        """Parse a DJVU file and produce DocumentIR.

        Args:
            path: Path to the DJVU file.
            config: Optional extraction configuration overrides.

        Returns:
            Populated DocumentIR.

        Raises:
            ExtractionError: If no extraction backend is available,
                or if the file is invalid.
        """
        path = Path(path)
        config = config or {}

        # --- Validate ---
        if not path.exists():
            raise ExtractionError(
                f"DJVU file not found: {path}",
                format="djvu",
                source_path=str(path),
            )

        _validate_djvu_magic(path)

        # --- Check availability ---
        if not self.is_available:
            raise ExtractionError(
                f"No DJVU extraction backend available.\n{_INSTALL_INSTRUCTIONS}",
                format="djvu",
                source_path=str(path),
            )

        # --- Content hash ---
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ExtractionError(
                f"Cannot read DJVU file: {exc}",
                format="djvu",
                source_path=str(path),
                cause=exc,
            ) from exc

        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        # --- Extract text ---
        warnings: list[str] = []
        text = ""

        if self._has_bindings:
            # TODO Phase 2: implement python-djvulibre extraction with
            # per-page text, bounding boxes, and image rasterization.
            logger.info("python-djvulibre detected but full support deferred to Phase 2")
            warnings.append("python-djvulibre: full support deferred to Phase 2")
            # Fall through to CLI
            if self._has_cli:
                text = _extract_text_via_djvutxt(path)
            else:
                warnings.append("djvutxt CLI not available; extraction incomplete")
        elif self._has_cli:
            text = _extract_text_via_djvutxt(path)

        # --- Get page count ---
        page_count = _extract_page_count_via_djvused(path)

        # --- Build blocks ---
        blocks: list[Block] = []
        pages: list[PageInfo] = []

        if text.strip():
            # Split text by form feeds (page separators) if present
            page_texts = text.split("\f") if "\f" in text else [text]

            for page_idx, page_text in enumerate(page_texts):
                page_text = page_text.strip()
                if not page_text:
                    continue

                # Split into paragraphs (double newline)
                paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
                page_block_ids: list[str] = []

                for para_idx, para in enumerate(paragraphs):
                    bid = f"djvu-p{page_idx}-b{para_idx}"
                    blocks.append(Block(
                        block_id=bid,
                        block_type=BlockType.PARAGRAPH,
                        text=para,
                        loc=SourceLocation(page_index=page_idx),
                    ))
                    page_block_ids.append(bid)

                pages.append(PageInfo(
                    page_index=page_idx,
                    has_text_layer=True,
                    block_ids=page_block_ids,
                ))
        else:
            warnings.append(
                "No text extracted from DJVU file (may be image-only). "
                "OCR will be attempted in the enrichment stage."
            )
            # Create page stubs for OCR (Phase 2)
            if page_count:
                for i in range(page_count):
                    pages.append(PageInfo(
                        page_index=i,
                        has_text_layer=False,
                    ))

        # --- Build DocumentIR ---
        doc_id = f"djvu:{content_hash[:16]}"

        doc_ir = DocumentIR(
            doc_id=doc_id,
            source_path=str(path),
            format=DocumentFormat.DJVU,
            content_hash=content_hash,
            blocks=blocks,
            pages=pages,
            extraction_warnings=warnings,
            extraction_stats={
                "block_count": len(blocks),
                "page_count": len(pages),
                "backend": self.backend,
                "text_length": len(text),
            },
        )

        if page_count:
            doc_ir.catalog.page_count = page_count

        logger.info(
            "DJVU extraction complete: %s (%d blocks, %d pages, backend=%s)",
            path,
            len(blocks),
            len(pages),
            self.backend,
        )

        return doc_ir
