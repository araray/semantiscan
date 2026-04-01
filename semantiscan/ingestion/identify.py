# semantiscan/ingestion/identify.py
"""
Stage 1: IDENTIFY — Format identification, content hashing, DRM detection.

This module implements the first stage of the rich document ingestion
pipeline.  It classifies a file by MIME type and extension, computes a
SHA-256 content hash for incremental indexing, and performs fail-fast
checks for encryption/DRM.

The output is a :class:`FormatInfo` dataclass consumed by all downstream
stages.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §3 (Pipeline Stage 1)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §25 (Content Hashing)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import DocumentFormat

logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS
# =============================================================================

#: File extensions that the rich document ingestor handles.
#: When the ``IndexManager`` encounters a file with one of these extensions,
#: it delegates to ``RichDocumentIngestor`` instead of the code-oriented
#: chunking pipeline.
RICH_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({
    ".pdf", ".epub", ".html", ".htm", ".xhtml", ".djvu",
})

#: Extension → DocumentFormat mapping.
_EXT_TO_FORMAT: dict[str, DocumentFormat] = {
    ".html": DocumentFormat.HTML,
    ".htm": DocumentFormat.HTML,
    ".xhtml": DocumentFormat.HTML,
    ".pdf": DocumentFormat.PDF,
    ".epub": DocumentFormat.EPUB,
    ".djvu": DocumentFormat.DJVU,
}

#: MIME type → DocumentFormat mapping (fallback when extension is ambiguous).
_MIME_TO_FORMAT: dict[str, DocumentFormat] = {
    "text/html": DocumentFormat.HTML,
    "application/xhtml+xml": DocumentFormat.HTML,
    "application/pdf": DocumentFormat.PDF,
    "application/epub+zip": DocumentFormat.EPUB,
    "image/vnd.djvu": DocumentFormat.DJVU,
    "image/x-djvu": DocumentFormat.DJVU,
}

#: Hash read buffer size (64 KiB).
_HASH_BUF_SIZE = 65536


# =============================================================================
# DATA MODEL
# =============================================================================


@dataclass
class FormatInfo:
    """Result of the IDENTIFY stage.

    Attributes:
        format: Detected document format.
        content_hash: SHA-256 hex digest of the file contents.
        file_size: File size in bytes.
        is_encrypted: True if the document is encrypted/DRM-protected.
        needs_ocr_hint: True if the document likely needs OCR
            (e.g., image-only PDF).
        mime_type: Detected MIME type.
        source_path: Original file path.
        diagnostics: Diagnostic messages collected during identification.
    """

    format: DocumentFormat
    content_hash: str
    file_size: int = 0
    is_encrypted: bool = False
    needs_ocr_hint: bool = False
    mime_type: str = ""
    source_path: str = ""
    diagnostics: list[str] = field(default_factory=list)


# =============================================================================
# FUNCTIONS
# =============================================================================


def compute_content_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of file contents.

    Reads the file in 64 KiB chunks to support large files without
    loading them entirely into memory.

    Args:
        path: Path to the file.

    Returns:
        Lowercase hex SHA-256 digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_HASH_BUF_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def detect_format(path: Path) -> DocumentFormat | None:
    """Detect document format from file extension and MIME type.

    Priority: extension mapping first, then MIME fallback.

    Args:
        path: Path to the file.

    Returns:
        Detected :class:`DocumentFormat`, or ``None`` if unrecognised.
    """
    ext = path.suffix.lower()
    fmt = _EXT_TO_FORMAT.get(ext)
    if fmt is not None:
        return fmt

    # Fallback: MIME sniffing via mimetypes module
    mime, _ = mimetypes.guess_type(str(path))
    if mime:
        fmt = _MIME_TO_FORMAT.get(mime)
        if fmt is not None:
            return fmt

    return None


def _check_pdf_encryption(path: Path) -> tuple[bool, bool]:
    """Check if a PDF is encrypted and if it likely needs OCR.

    Returns:
        ``(is_encrypted, needs_ocr_hint)``
    """
    is_encrypted = False
    needs_ocr = False

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        try:
            is_encrypted = doc.is_encrypted
            # Heuristic: if the first few text pages have very little text,
            # the PDF is likely scanned/image-based.
            if not is_encrypted and doc.page_count > 0:
                sample_pages = min(3, doc.page_count)
                total_chars = 0
                for i in range(sample_pages):
                    page = doc[i]
                    text = page.get_text("text")
                    total_chars += len(text.strip())
                # Less than 50 chars per sampled page → likely scanned
                if total_chars < (50 * sample_pages):
                    needs_ocr = True
        finally:
            doc.close()
    except ImportError:
        logger.debug("PyMuPDF not available; skipping PDF encryption check")
    except Exception as e:
        logger.debug("PDF inspection failed: %s", e)

    return is_encrypted, needs_ocr


def _check_epub_drm(path: Path) -> bool:
    """Check if an EPUB has DRM (Adobe ADEPT / Apple FairPlay).

    Heuristic: look for ``encryption.xml`` in the EPUB zip.
    """
    try:
        import zipfile

        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if "META-INF/encryption.xml" in names:
                enc_xml = zf.read("META-INF/encryption.xml").decode("utf-8", errors="replace")
                # Adobe ADEPT DRM or other encryption markers
                if "EncryptedData" in enc_xml:
                    return True
    except Exception as e:
        logger.debug("EPUB DRM check failed: %s", e)
    return False


def identify(
    path: Path,
    *,
    config: dict[str, Any] | None = None,
) -> FormatInfo:
    """Run the IDENTIFY stage on a document file.

    Performs:
      1. Format classification (extension + MIME).
      2. Content hash computation (SHA-256).
      3. Encryption/DRM detection (fail-fast).
      4. OCR-need heuristic (for PDFs).

    Args:
        path: Path to the document file.
        config: Optional configuration overrides.

    Returns:
        :class:`FormatInfo` with all identification results.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not supported.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    # 1. Detect format
    fmt = detect_format(path)
    if fmt is None:
        raise ValueError(
            f"Unsupported document format: {path.suffix!r}. "
            f"Supported extensions: {sorted(RICH_DOCUMENT_EXTENSIONS)}"
        )

    # 2. Content hash
    content_hash = compute_content_hash(path)

    # 3. File size
    file_size = path.stat().st_size

    # 4. MIME type
    mime, _ = mimetypes.guess_type(str(path))

    info = FormatInfo(
        format=fmt,
        content_hash=content_hash,
        file_size=file_size,
        mime_type=mime or "",
        source_path=str(path),
    )

    # 5. Format-specific checks
    diagnostics: list[str] = []

    if fmt == DocumentFormat.PDF:
        is_encrypted, needs_ocr = _check_pdf_encryption(path)
        info.is_encrypted = is_encrypted
        info.needs_ocr_hint = needs_ocr
        if is_encrypted:
            diagnostics.append("PDF is encrypted/DRM-protected")
        if needs_ocr:
            diagnostics.append("PDF appears scanned; OCR recommended")

    elif fmt == DocumentFormat.EPUB:
        if _check_epub_drm(path):
            info.is_encrypted = True
            diagnostics.append("EPUB has DRM encryption")

    info.diagnostics = diagnostics

    logger.info(
        "IDENTIFY: %s → format=%s, hash=%s, size=%d, encrypted=%s, ocr_hint=%s",
        path.name,
        fmt.value,
        content_hash[:12],
        file_size,
        info.is_encrypted,
        info.needs_ocr_hint,
    )

    return info


def is_rich_document(path: Path) -> bool:
    """Check if a file path has a rich document extension.

    Args:
        path: Path to check.

    Returns:
        True if the file extension is in :data:`RICH_DOCUMENT_EXTENSIONS`.
    """
    return path.suffix.lower() in RICH_DOCUMENT_EXTENSIONS
