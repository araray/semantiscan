# tests/ingestion/test_identify.py
"""
Tests for Stage 1: IDENTIFY — format detection, hashing, DRM check.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §3 (Pipeline Stage 1)

Test count: 22 tests
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from semantiscan.ingestion.identify import (
    RICH_DOCUMENT_EXTENSIONS,
    FormatInfo,
    compute_content_hash,
    detect_format,
    identify,
    is_rich_document,
)
from semantiscan.ingestion.models import DocumentFormat


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def html_file(tmp_path: Path) -> Path:
    """Create a minimal HTML file."""
    p = tmp_path / "test.html"
    p.write_text("<html><body><p>Hello world</p></body></html>", encoding="utf-8")
    return p


@pytest.fixture
def pdf_file(tmp_path: Path) -> Path:
    """Create a minimal PDF file (just enough for hashing/format detection)."""
    p = tmp_path / "test.pdf"
    # Minimal PDF structure — not a valid PDF for PyMuPDF, but enough
    # for format detection and hashing.
    p.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n")
    return p


@pytest.fixture
def epub_file(tmp_path: Path) -> Path:
    """Create a minimal EPUB file (zip with mimetype)."""
    import zipfile

    p = tmp_path / "test.epub"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml", "<container/>")
    return p


@pytest.fixture
def djvu_file(tmp_path: Path) -> Path:
    """Create a minimal DJVU placeholder file."""
    p = tmp_path / "test.djvu"
    p.write_bytes(b"AT&TFORM\x00\x00\x00\x10DJVUINFO\x00\x00\x00\x04\x00\x00\x00\x00")
    return p


@pytest.fixture
def txt_file(tmp_path: Path) -> Path:
    """Create a plain text file (unsupported by rich ingestor)."""
    p = tmp_path / "readme.txt"
    p.write_text("Just a text file", encoding="utf-8")
    return p


# =============================================================================
# TESTS: is_rich_document
# =============================================================================


class TestIsRichDocument:
    """Tests for the is_rich_document() predicate."""

    @pytest.mark.parametrize("ext", [".pdf", ".epub", ".html", ".htm", ".xhtml", ".djvu"])
    def test_supported_extensions(self, ext: str, tmp_path: Path) -> None:
        """All supported extensions are recognized."""
        p = tmp_path / f"doc{ext}"
        p.touch()
        assert is_rich_document(p) is True

    @pytest.mark.parametrize("ext", [".py", ".txt", ".md", ".csv", ".json", ".yaml"])
    def test_unsupported_extensions(self, ext: str, tmp_path: Path) -> None:
        """Non-document extensions are rejected."""
        p = tmp_path / f"doc{ext}"
        p.touch()
        assert is_rich_document(p) is False

    def test_case_insensitive(self, tmp_path: Path) -> None:
        """Extension check is case-insensitive (via suffix.lower())."""
        p = tmp_path / "doc.PDF"
        p.touch()
        assert is_rich_document(p) is True


# =============================================================================
# TESTS: RICH_DOCUMENT_EXTENSIONS
# =============================================================================


class TestRichDocumentExtensions:
    """Tests for the RICH_DOCUMENT_EXTENSIONS constant."""

    def test_contains_all_formats(self) -> None:
        """All expected extensions are present."""
        expected = {".pdf", ".epub", ".html", ".htm", ".xhtml", ".djvu"}
        assert expected == RICH_DOCUMENT_EXTENSIONS

    def test_is_frozenset(self) -> None:
        """Extensions set is immutable."""
        assert isinstance(RICH_DOCUMENT_EXTENSIONS, frozenset)


# =============================================================================
# TESTS: detect_format
# =============================================================================


class TestDetectFormat:
    """Tests for format detection."""

    def test_html(self, html_file: Path) -> None:
        assert detect_format(html_file) == DocumentFormat.HTML

    def test_pdf(self, pdf_file: Path) -> None:
        assert detect_format(pdf_file) == DocumentFormat.PDF

    def test_epub(self, epub_file: Path) -> None:
        assert detect_format(epub_file) == DocumentFormat.EPUB

    def test_djvu(self, djvu_file: Path) -> None:
        assert detect_format(djvu_file) == DocumentFormat.DJVU

    def test_htm(self, tmp_path: Path) -> None:
        p = tmp_path / "page.htm"
        p.write_text("<html/>", encoding="utf-8")
        assert detect_format(p) == DocumentFormat.HTML

    def test_unknown_extension(self, txt_file: Path) -> None:
        assert detect_format(txt_file) is None


# =============================================================================
# TESTS: compute_content_hash
# =============================================================================


class TestComputeContentHash:
    """Tests for SHA-256 content hashing."""

    def test_deterministic(self, html_file: Path) -> None:
        """Same file → same hash."""
        h1 = compute_content_hash(html_file)
        h2 = compute_content_hash(html_file)
        assert h1 == h2

    def test_correct_sha256(self, tmp_path: Path) -> None:
        """Hash matches stdlib hashlib directly."""
        p = tmp_path / "data.bin"
        data = b"test content for hashing"
        p.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        assert compute_content_hash(p) == expected

    def test_different_content_different_hash(self, tmp_path: Path) -> None:
        """Different content → different hash."""
        p1 = tmp_path / "a.txt"
        p2 = tmp_path / "b.txt"
        p1.write_text("content A", encoding="utf-8")
        p2.write_text("content B", encoding="utf-8")
        assert compute_content_hash(p1) != compute_content_hash(p2)


# =============================================================================
# TESTS: identify
# =============================================================================


class TestIdentify:
    """Tests for the full IDENTIFY stage."""

    def test_html_identification(self, html_file: Path) -> None:
        """HTML file is correctly identified."""
        info = identify(html_file)
        assert isinstance(info, FormatInfo)
        assert info.format == DocumentFormat.HTML
        assert info.content_hash
        assert info.file_size > 0
        assert not info.is_encrypted
        assert str(html_file) == info.source_path

    def test_file_not_found(self, tmp_path: Path) -> None:
        """Missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            identify(tmp_path / "nonexistent.pdf")

    def test_unsupported_format(self, txt_file: Path) -> None:
        """Unsupported format raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported document format"):
            identify(txt_file)

    def test_epub_without_drm(self, epub_file: Path) -> None:
        """Clean EPUB is not flagged as encrypted."""
        info = identify(epub_file)
        assert info.format == DocumentFormat.EPUB
        assert not info.is_encrypted

    def test_epub_with_drm(self, tmp_path: Path) -> None:
        """EPUB with encryption.xml is flagged as encrypted."""
        import zipfile

        p = tmp_path / "drm.epub"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip")
            zf.writestr(
                "META-INF/encryption.xml",
                '<encryption><EncryptedData/></encryption>',
            )
        info = identify(p)
        assert info.is_encrypted is True
        assert any("DRM" in d for d in info.diagnostics)

    def test_format_info_fields(self, html_file: Path) -> None:
        """FormatInfo has all expected fields populated."""
        info = identify(html_file)
        assert info.mime_type  # Should be "text/html" or similar
        assert info.content_hash
        assert info.file_size > 0
        assert isinstance(info.diagnostics, list)
