# tests/ingestion/test_djvu_extractor.py
"""
Tests for :class:`DjvuExtractor` — DJVU extraction with graceful degradation.

Uses mocking for external dependencies (djvutxt, python-djvulibre) since
they are not expected to be available in the test environment.

Covers:
    - Dependency detection
    - File validation (magic bytes)
    - Subprocess-based text extraction (mocked)
    - Graceful degradation when no backend available
    - Page splitting and block construction
    - Error handling

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5.4
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.exceptions import ExtractionError
from semantiscan.ingestion.extractors.djvu_extractor import (
    DjvuExtractor,
    _DJVU_MAGIC,
    _extract_page_count_via_djvused,
    _extract_text_via_djvutxt,
    _has_ddjvu,
    _has_djvutxt,
    _has_python_djvulibre,
    _validate_djvu_magic,
)
from semantiscan.ingestion.models import BlockType, DocumentFormat


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _make_djvu_file(tmp_path: Path, content: bytes = b"") -> Path:
    """Create a minimal fake DJVU file with valid magic bytes."""
    fpath = tmp_path / "test.djvu"
    fpath.write_bytes(_DJVU_MAGIC + content)
    return fpath


# =========================================================================
# Dependency detection
# =========================================================================


class TestDependencyDetection:
    """Test backend availability detection."""

    def test_has_python_djvulibre_false(self):
        """python-djvulibre is typically not available in test env."""
        # This may be True or False depending on environment;
        # we just verify it returns a bool
        result = _has_python_djvulibre()
        assert isinstance(result, bool)

    def test_has_djvutxt_returns_bool(self):
        result = _has_djvutxt()
        assert isinstance(result, bool)

    def test_has_ddjvu_returns_bool(self):
        result = _has_ddjvu()
        assert isinstance(result, bool)

    @patch("shutil.which", return_value="/usr/bin/djvutxt")
    def test_has_djvutxt_when_on_path(self, mock_which):
        from semantiscan.ingestion.extractors import djvu_extractor
        assert djvu_extractor._has_djvutxt()

    @patch("shutil.which", return_value=None)
    def test_has_djvutxt_when_not_on_path(self, mock_which):
        from semantiscan.ingestion.extractors import djvu_extractor
        assert not djvu_extractor._has_djvutxt()


# =========================================================================
# Protocol conformance
# =========================================================================


class TestDjvuExtractorProtocol:
    """Protocol and instantiation tests."""

    def test_supported_formats(self):
        ext = DjvuExtractor()
        assert ext.supported_formats == [DocumentFormat.DJVU]

    def test_runtime_checkable(self):
        from semantiscan.ingestion.protocols import DocumentExtractorProtocol

        ext = DjvuExtractor()
        assert isinstance(ext, DocumentExtractorProtocol)

    def test_is_available_property(self):
        ext = DjvuExtractor()
        assert isinstance(ext.is_available, bool)

    def test_backend_property(self):
        ext = DjvuExtractor()
        assert ext.backend in ("python-djvulibre", "djvutxt", "none")


# =========================================================================
# File validation
# =========================================================================


class TestFileValidation:
    """Test DJVU magic byte validation."""

    def test_valid_magic(self, tmp_path):
        fpath = _make_djvu_file(tmp_path)
        _validate_djvu_magic(fpath)  # Should not raise

    def test_invalid_magic(self, tmp_path):
        fpath = tmp_path / "bad.djvu"
        fpath.write_bytes(b"PDF-1.4")
        with pytest.raises(ExtractionError, match="Invalid DJVU"):
            _validate_djvu_magic(fpath)

    def test_file_not_readable(self):
        with pytest.raises(ExtractionError, match="Cannot read"):
            _validate_djvu_magic(Path("/nonexistent/file.djvu"))

    def test_file_not_found(self):
        ext = DjvuExtractor()
        with pytest.raises(ExtractionError, match="not found"):
            _run(ext.extract(Path("/nonexistent/file.djvu")))


# =========================================================================
# Extraction with mocked djvutxt
# =========================================================================


class TestDjvutxtExtraction:
    """Test extraction via mocked djvutxt subprocess."""

    @patch("subprocess.run")
    def test_successful_extraction(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Page 1 text.\n\nParagraph 2.\f\nPage 2 text.",
            stderr="",
        )
        text = _extract_text_via_djvutxt(Path("/fake/file.djvu"))
        assert "Page 1 text." in text
        assert "Page 2 text." in text
        mock_run.assert_called_once()

    @patch("subprocess.run")
    def test_failed_extraction(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=1,
            stdout="",
            stderr="Error: corrupt file",
        )
        with pytest.raises(ExtractionError, match="djvutxt failed"):
            _extract_text_via_djvutxt(Path("/fake/file.djvu"))

    @patch("subprocess.run", side_effect=FileNotFoundError)
    def test_djvutxt_not_found(self, mock_run):
        with pytest.raises(ExtractionError, match="not found"):
            _extract_text_via_djvutxt(Path("/fake/file.djvu"))

    @patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="djvutxt", timeout=120))
    def test_timeout(self, mock_run):
        with pytest.raises(ExtractionError, match="timed out"):
            _extract_text_via_djvutxt(Path("/fake/file.djvu"))


# =========================================================================
# Page count via djvused
# =========================================================================


class TestPageCount:
    """Test page count extraction via djvused."""

    @patch("shutil.which", return_value="/usr/bin/djvused")
    @patch("subprocess.run")
    def test_page_count_success(self, mock_run, mock_which):
        mock_run.return_value = MagicMock(returncode=0, stdout="42\n", stderr="")
        count = _extract_page_count_via_djvused(Path("/fake/file.djvu"))
        assert count == 42

    @patch("shutil.which", return_value=None)
    def test_page_count_no_djvused(self, mock_which):
        count = _extract_page_count_via_djvused(Path("/fake/file.djvu"))
        assert count is None

    @patch("shutil.which", return_value="/usr/bin/djvused")
    @patch("subprocess.run")
    def test_page_count_failure(self, mock_run, mock_which):
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error")
        count = _extract_page_count_via_djvused(Path("/fake/file.djvu"))
        assert count is None


# =========================================================================
# Full extraction pipeline (mocked)
# =========================================================================


class TestFullExtraction:
    """Test the full extract() flow with mocked backends."""

    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_text_via_djvutxt")
    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_page_count_via_djvused")
    def test_extract_with_cli(self, mock_page_count, mock_djvutxt, tmp_path):
        mock_djvutxt.return_value = "First paragraph.\n\nSecond paragraph."
        mock_page_count.return_value = 1

        fpath = _make_djvu_file(tmp_path, b"\x00" * 100)
        ext = DjvuExtractor()
        ext._has_cli = True
        ext._has_bindings = False
        ir = _run(ext.extract(fpath))

        assert ir.format == DocumentFormat.DJVU
        assert ir.doc_id.startswith("djvu:")
        assert len(ir.content_hash) == 64
        # Should have blocks
        assert len(ir.blocks) >= 2
        assert ir.blocks[0].block_type == BlockType.PARAGRAPH
        assert "First paragraph" in ir.blocks[0].text
        # Stats
        assert ir.extraction_stats["backend"] == "djvutxt"

    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_text_via_djvutxt")
    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_page_count_via_djvused")
    def test_extract_multipage(self, mock_page_count, mock_djvutxt, tmp_path):
        """Test extraction with form-feed page separators."""
        mock_djvutxt.return_value = "Page 1 text.\f\nPage 2 text."
        mock_page_count.return_value = 2

        fpath = _make_djvu_file(tmp_path, b"\x00" * 50)
        ext = DjvuExtractor()
        ext._has_cli = True
        ext._has_bindings = False
        ir = _run(ext.extract(fpath))

        assert len(ir.pages) == 2
        assert ir.pages[0].page_index == 0
        assert ir.pages[0].has_text_layer is True
        assert ir.pages[1].page_index == 1
        # Blocks should have page_index in location
        assert ir.blocks[0].loc.page_index == 0

    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_text_via_djvutxt")
    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_page_count_via_djvused")
    def test_extract_empty_text(self, mock_page_count, mock_djvutxt, tmp_path):
        """Empty text: image-only DJVU with warning."""
        mock_djvutxt.return_value = ""
        mock_page_count.return_value = 5

        fpath = _make_djvu_file(tmp_path, b"\x00" * 50)
        ext = DjvuExtractor()
        ext._has_cli = True
        ext._has_bindings = False
        ir = _run(ext.extract(fpath))

        assert len(ir.blocks) == 0
        assert len(ir.pages) == 5
        assert all(not p.has_text_layer for p in ir.pages)
        assert any("image-only" in w for w in ir.extraction_warnings)

    def test_no_backend_available(self, tmp_path):
        fpath = _make_djvu_file(tmp_path)
        ext = DjvuExtractor()
        ext._has_bindings = False
        ext._has_cli = False
        with pytest.raises(ExtractionError, match="No DJVU extraction backend"):
            _run(ext.extract(fpath))

    def test_invalid_magic_rejected(self, tmp_path):
        fpath = tmp_path / "bad.djvu"
        fpath.write_bytes(b"NOT DJVU")
        ext = DjvuExtractor()
        ext._has_cli = True
        with pytest.raises(ExtractionError, match="Invalid DJVU"):
            _run(ext.extract(fpath))

    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_text_via_djvutxt")
    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_page_count_via_djvused")
    def test_catalog_page_count_set(self, mock_page_count, mock_djvutxt, tmp_path):
        mock_djvutxt.return_value = "Text."
        mock_page_count.return_value = 10

        fpath = _make_djvu_file(tmp_path, b"\x00" * 50)
        ext = DjvuExtractor()
        ext._has_cli = True
        ext._has_bindings = False
        ir = _run(ext.extract(fpath))

        assert ir.catalog.page_count == 10


# =========================================================================
# ExtractionError tests
# =========================================================================


class TestExtractionError:
    """Test the ExtractionError exception."""

    def test_basic_attributes(self):
        err = ExtractionError("test error", format="pdf", source_path="/foo.pdf")
        assert err.message == "test error"
        assert err.format == "pdf"
        assert err.source_path == "/foo.pdf"
        assert err.code == "EXTRACTION_ERROR"

    def test_to_dict(self):
        err = ExtractionError("test", format="html")
        d = err.to_dict()
        assert d["error"] == "ExtractionError"
        assert d["details"]["format"] == "html"

    def test_with_cause(self):
        original = OSError("disk error")
        err = ExtractionError("wrapped", cause=original)
        assert err.cause is original

    def test_custom_code(self):
        err = ExtractionError("test", code="CUSTOM_CODE")
        assert err.code == "CUSTOM_CODE"


# =========================================================================
# Graceful degradation messaging
# =========================================================================


class TestGracefulDegradation:
    """Test user-facing degradation messages."""

    def test_install_instructions_in_error(self, tmp_path):
        fpath = _make_djvu_file(tmp_path)
        ext = DjvuExtractor()
        ext._has_bindings = False
        ext._has_cli = False
        with pytest.raises(ExtractionError) as exc_info:
            _run(ext.extract(fpath))
        msg = str(exc_info.value)
        assert "pip install" in msg or "apt install" in msg

    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_text_via_djvutxt")
    @patch("semantiscan.ingestion.extractors.djvu_extractor._extract_page_count_via_djvused")
    def test_bindings_deferred_warning(self, mock_pc, mock_txt, tmp_path):
        """When python-djvulibre is detected but full support is Phase 2."""
        mock_txt.return_value = "Some text."
        mock_pc.return_value = None

        fpath = _make_djvu_file(tmp_path, b"\x00" * 50)
        ext = DjvuExtractor()
        ext._has_bindings = True
        ext._has_cli = True
        ir = _run(ext.extract(fpath))

        assert any("Phase 2" in w for w in ir.extraction_warnings)
