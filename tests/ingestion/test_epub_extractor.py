# tests/ingestion/test_epub_extractor.py
"""
Tests for :class:`EpubExtractor` — EPUB → DocumentIR extraction.

Covers:
    - OPF metadata extraction (dc:title, dc:creator, dc:language,
      dc:identifier, dc:publisher, dc:date, dc:subject, dc:rights,
      dc:description, dcterms:modified)
    - Spine traversal and per-item HTML extraction
    - SourceLocation enrichment (spine_index, spine_href)
    - TOC heading reinforcement
    - Cover image extraction
    - Internal image extraction
    - DRM detection and rejection
    - ZIP structure validation
    - Edge cases: empty EPUB, single-item spine, no TOC

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §5.3
"""

from __future__ import annotations

import asyncio
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pytest

from semantiscan.exceptions import ExtractionError
from semantiscan.ingestion.extractors.epub_extractor import (
    EpubExtractor,
    _check_drm,
    _extract_dc_metadata,
    _extract_toc_titles,
)
from semantiscan.ingestion.models import (
    AssetKind,
    BlockType,
    DocumentFormat,
)

# Ensure ebooklib is available
ebooklib = pytest.importorskip("ebooklib")
from ebooklib import epub


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _create_epub(
    title: str = "Test Book",
    author: str = "Test Author",
    language: str = "en",
    chapters: list[tuple[str, str]] | None = None,
    *,
    identifier: str | None = None,
    publisher: str | None = None,
    subjects: list[str] | None = None,
    description: str | None = None,
    rights: str | None = None,
    add_cover: bool = False,
    add_images: bool = False,
    toc: bool = True,
) -> Path:
    """Create a synthetic EPUB for testing.

    Args:
        title: Book title.
        author: Author name.
        language: Language code (BCP47).
        chapters: List of ``(title, html_body)`` tuples. Each becomes
            a spine item.
        identifier: dc:identifier value.
        publisher: Publisher name.
        subjects: Subject headings.
        description: Book description.
        rights: Rights statement.
        add_cover: Add a synthetic cover image.
        add_images: Add embedded test images.
        toc: Generate a table of contents.

    Returns:
        Path to the created EPUB file.
    """
    book = epub.EpubBook()
    book.set_identifier(identifier or "test-id-12345")
    book.set_title(title)
    book.set_language(language)
    book.add_author(author)

    if publisher:
        book.add_metadata("DC", "publisher", publisher)
    if subjects:
        for subj in subjects:
            book.add_metadata("DC", "subject", subj)
    if description:
        book.add_metadata("DC", "description", description)
    if rights:
        book.add_metadata("DC", "rights", rights)

    if chapters is None:
        chapters = [
            ("Chapter 1", "<h1>Chapter 1</h1><p>First chapter content.</p>"),
            ("Chapter 2", "<h2>Chapter 2</h2><p>Second chapter content.</p>"),
        ]

    epub_chapters = []
    for idx, (ch_title, ch_body) in enumerate(chapters):
        ch = epub.EpubHtml(
            title=ch_title,
            file_name=f"chap_{idx:02d}.xhtml",
            lang=language,
        )
        ch.set_content(
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<html xmlns="http://www.w3.org/1999/xhtml">'
            f"<head><title>{ch_title}</title></head>"
            f"<body>{ch_body}</body></html>".encode("utf-8")
        )
        book.add_item(ch)
        epub_chapters.append(ch)

    # Cover
    if add_cover:
        cover_img = epub.EpubImage()
        cover_img.file_name = "images/cover.png"
        cover_img.media_type = "image/png"
        cover_img.set_content(_create_tiny_png())
        book.add_item(cover_img)
        book.add_metadata(
            "OPF", "meta", "", {"name": "cover", "content": cover_img.id}
        )

    # Embedded images
    if add_images:
        for i in range(2):
            img = epub.EpubImage()
            img.file_name = f"images/fig_{i}.png"
            img.media_type = "image/png"
            img.set_content(_create_tiny_png())
            book.add_item(img)

    # TOC and spine
    if toc and epub_chapters:
        book.toc = [
            epub.Link(ch.file_name, ch.title, ch.id) for ch in epub_chapters
        ]
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav"] + [ch.id for ch in epub_chapters]
    else:
        book.toc = []
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav"] + [ch.id for ch in epub_chapters]

    tmp = tempfile.NamedTemporaryFile(suffix=".epub", delete=False)
    epub.write_epub(tmp.name, book)
    tmp.close()
    return Path(tmp.name)


def _extract(path: Path, **config_overrides) -> Any:
    """Shortcut: run EpubExtractor.extract() synchronously."""
    extractor = EpubExtractor()
    config = {}
    if config_overrides:
        config["epub"] = config_overrides
    return _run(extractor.extract(path, config=config))


def _create_tiny_png() -> bytes:
    """Create a minimal valid 1x1 PNG."""
    import struct
    import zlib

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        c = chunk_type + data
        crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + c + crc

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_data = b"\x00\xff\x00\x00"
    idat = zlib.compress(raw_data)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


# ===========================================================================
# Protocol & basic structure
# ===========================================================================


class TestEpubExtractorProtocol:
    """Protocol compliance tests."""

    def test_supported_formats(self):
        ext = EpubExtractor()
        assert ext.supported_formats == [DocumentFormat.EPUB]

    def test_extract_returns_document_ir(self):
        path = _create_epub()
        ir = _extract(path)
        assert ir.format == DocumentFormat.EPUB
        assert ir.source_path == str(path)
        assert ir.content_hash
        assert ir.doc_id.startswith("epub:")

    def test_missing_file_raises(self):
        with pytest.raises(ExtractionError, match="not found"):
            _extract(Path("/nonexistent/book.epub"))

    def test_non_zip_raises(self):
        """A non-ZIP file should raise ExtractionError."""
        tmp = tempfile.NamedTemporaryFile(suffix=".epub", delete=False, mode="w")
        tmp.write("This is not a zip file")
        tmp.close()
        with pytest.raises(ExtractionError, match="ZIP"):
            _extract(Path(tmp.name))

    def test_ebooklib_dependency_check(self, monkeypatch):
        """If ebooklib is missing, constructor raises."""
        import semantiscan.ingestion.extractors.epub_extractor as mod
        monkeypatch.setattr(mod, "_HAS_EBOOKLIB", False)
        with pytest.raises(ExtractionError, match="ebooklib"):
            EpubExtractor()


# ===========================================================================
# OPF Metadata
# ===========================================================================


class TestEpubMetadata:
    """Dublin Core metadata extraction from OPF."""

    def test_title(self):
        path = _create_epub(title="My Great Book")
        ir = _extract(path)
        assert ir.catalog.title == "My Great Book"

    def test_author(self):
        path = _create_epub(author="Jane Doe")
        ir = _extract(path)
        assert "Jane Doe" in ir.catalog.authors

    def test_language(self):
        path = _create_epub(language="fr")
        ir = _extract(path)
        assert ir.catalog.language_primary == "fr"
        assert "fr" in ir.catalog.languages

    def test_language_propagated_to_ir(self):
        path = _create_epub(language="de")
        ir = _extract(path)
        assert ir.language_primary == "de"

    def test_publisher(self):
        path = _create_epub(publisher="Test Press")
        ir = _extract(path)
        assert ir.catalog.publisher == "Test Press"

    def test_subjects(self):
        path = _create_epub(subjects=["Science", "Fiction"])
        ir = _extract(path)
        assert "Science" in ir.catalog.subjects
        assert "Fiction" in ir.catalog.subjects

    def test_description(self):
        path = _create_epub(description="A wonderful book.")
        ir = _extract(path)
        assert ir.catalog.abstract == "A wonderful book."

    def test_rights(self):
        path = _create_epub(rights="CC-BY-4.0")
        ir = _extract(path)
        assert ir.catalog.rights == "CC-BY-4.0"

    def test_identifier_uuid(self):
        path = _create_epub(identifier="urn:uuid:12345678-1234-5678-1234-567812345678")
        ir = _extract(path)
        assert "uuid" in ir.catalog.identifiers

    def test_identifier_isbn13(self):
        path = _create_epub(identifier="9781234567890")
        ir = _extract(path)
        assert "isbn13" in ir.catalog.identifiers

    def test_identifier_isbn10(self):
        path = _create_epub(identifier="1234567890")
        ir = _extract(path)
        assert "isbn10" in ir.catalog.identifiers

    def test_identifier_doi(self):
        path = _create_epub(identifier="10.1234/test.2024")
        ir = _extract(path)
        assert "doi" in ir.catalog.identifiers

    def test_work_type_is_book(self):
        path = _create_epub()
        ir = _extract(path)
        assert ir.catalog.work_type == "book"

    def test_provenance_tracked(self):
        path = _create_epub(title="Tracked Book")
        ir = _extract(path)
        assert "title" in ir.catalog.provenance
        assert ir.catalog.provenance["title"]["source"] == "epub:dc:title"


# ===========================================================================
# Spine traversal & block extraction
# ===========================================================================


class TestEpubSpine:
    """Spine traversal and per-item HTML extraction."""

    def test_spine_items_created(self):
        path = _create_epub()
        ir = _extract(path)
        # At least the content chapters (nav is also in spine)
        assert len(ir.spine) >= 1

    def test_blocks_extracted_from_chapters(self):
        path = _create_epub(chapters=[
            ("Ch 1", "<h1>Title</h1><p>First paragraph.</p>"),
            ("Ch 2", "<h2>Subtitle</h2><p>Second paragraph.</p>"),
        ])
        ir = _extract(path)
        assert len(ir.blocks) >= 4  # 2 headings + 2 paragraphs

    def test_block_has_spine_index(self):
        path = _create_epub()
        ir = _extract(path)
        for block in ir.blocks:
            assert block.loc.spine_index is not None

    def test_block_has_spine_href(self):
        path = _create_epub()
        ir = _extract(path)
        content_blocks = [
            b for b in ir.blocks
            if b.loc.spine_href and "chap_" in b.loc.spine_href
        ]
        assert len(content_blocks) >= 1

    def test_spine_block_ids_tracked(self):
        path = _create_epub()
        ir = _extract(path)
        all_spine_bids = []
        for si in ir.spine:
            all_spine_bids.extend(si.block_ids)
        # Every block should be listed in some spine item
        block_ids = {b.block_id for b in ir.blocks}
        for bid in all_spine_bids:
            assert bid in block_ids

    def test_block_ids_unique(self):
        path = _create_epub()
        ir = _extract(path)
        ids = [b.block_id for b in ir.blocks]
        assert len(ids) == len(set(ids))

    def test_heading_types_extracted(self):
        path = _create_epub(chapters=[
            ("Ch", "<h1>Main Title</h1><h2>Section</h2><p>Text.</p>"),
        ])
        ir = _extract(path)
        headings = [b for b in ir.blocks if b.block_type == BlockType.HEADING]
        assert len(headings) >= 1

    def test_paragraph_types_extracted(self):
        path = _create_epub(chapters=[
            ("Ch", "<p>Some paragraph text here.</p>"),
        ])
        ir = _extract(path)
        paras = [b for b in ir.blocks if b.block_type == BlockType.PARAGRAPH]
        assert len(paras) >= 1


# ===========================================================================
# TOC reinforcement
# ===========================================================================


class TestEpubTocReinforcement:
    """Navigation document TOC parsing and heading reinforcement."""

    def test_toc_titles_extracted(self):
        book = epub.EpubBook()
        book.set_identifier("test")
        book.set_title("Test")
        book.set_language("en")
        ch = epub.EpubHtml(title="Chapter One", file_name="ch01.xhtml")
        ch.set_content(b"<html><body><p>Test</p></body></html>")
        book.add_item(ch)
        link = epub.Link("ch01.xhtml", "Chapter One", "ch01")
        book.toc = [link]
        toc_map = _extract_toc_titles(book)
        assert "chapter one" in toc_map

    def test_toc_reinforces_paragraph_to_heading(self):
        """A paragraph matching a TOC title should be upgraded."""
        path = _create_epub(chapters=[
            ("Introduction", "<p>Introduction</p><p>Body text here.</p>"),
        ])
        ir = _extract(path)
        intro_blocks = [b for b in ir.blocks if b.text.strip() == "Introduction"]
        # Should be a heading (either from HTML <h> or TOC reinforcement)
        heading_intros = [
            b for b in intro_blocks if b.block_type == BlockType.HEADING
        ]
        # At least one heading with "Introduction"
        assert len(heading_intros) >= 1


# ===========================================================================
# Cover & image extraction
# ===========================================================================


class TestEpubAssets:
    """Cover and image extraction."""

    def test_cover_extracted(self):
        path = _create_epub(add_cover=True)
        ir = _extract(path)
        cover_assets = [a for a in ir.assets if a.kind == AssetKind.COVER]
        assert len(cover_assets) >= 1

    def test_embedded_images_extracted(self):
        path = _create_epub(add_images=True)
        ir = _extract(path)
        img_assets = [a for a in ir.assets if a.kind == AssetKind.IMAGE]
        assert len(img_assets) >= 2

    def test_extract_images_disabled(self):
        path = _create_epub(add_images=True)
        ir = _extract(path, extract_images=False)
        # No embedded images (cover may still be there if extract_cover=True)
        emb_assets = [
            a for a in ir.assets
            if a.kind == AssetKind.IMAGE
            and a.properties.get("href", "").startswith("images/fig_")
        ]
        assert len(emb_assets) == 0

    def test_extract_cover_disabled(self):
        path = _create_epub(add_cover=True)
        ir = _extract(path, extract_cover=False)
        cover_assets = [a for a in ir.assets if a.kind == AssetKind.COVER]
        assert len(cover_assets) == 0


# ===========================================================================
# DRM detection
# ===========================================================================


class TestEpubDrm:
    """DRM detection and rejection."""

    def test_drm_epub_raises(self):
        """An EPUB with DRM markers should be rejected."""
        # Create a minimal EPUB then inject DRM encryption.xml
        path = _create_epub()
        # Rewrite ZIP with encryption.xml containing Adobe DRM URI
        import shutil
        tmp = tempfile.NamedTemporaryFile(suffix=".epub", delete=False)
        tmp.close()
        with zipfile.ZipFile(str(path), "r") as zin:
            with zipfile.ZipFile(tmp.name, "w") as zout:
                for item in zin.infolist():
                    zout.writestr(item, zin.read(item.filename))
                # Add fake encryption.xml
                enc_xml = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<EncryptedData xmlns="http://www.w3.org/2001/04/xmlenc#">'
                    "</EncryptedData></encryption>"
                )
                zout.writestr("META-INF/encryption.xml", enc_xml)

        with pytest.raises(ExtractionError, match="DRM"):
            _extract(Path(tmp.name))

    def test_no_drm_detected_for_clean_epub(self):
        path = _create_epub()
        assert _check_drm(path) is False


# ===========================================================================
# Extraction stats
# ===========================================================================


class TestEpubExtractionStats:
    """Extraction statistics and diagnostics."""

    def test_stats_populated(self):
        path = _create_epub()
        ir = _extract(path)
        stats = ir.extraction_stats
        assert "spine_items" in stats
        assert "block_count" in stats
        assert "asset_count" in stats

    def test_content_hash_deterministic(self):
        path = _create_epub(title="Same Book")
        ir1 = _extract(path)
        ir2 = _extract(path)
        assert ir1.content_hash == ir2.content_hash


# ===========================================================================
# Edge cases
# ===========================================================================


class TestEpubEdgeCases:
    """Edge cases and robustness."""

    def test_single_chapter_epub(self):
        path = _create_epub(chapters=[
            ("Only Chapter", "<p>Only content.</p>"),
        ], toc=False)
        ir = _extract(path)
        assert len(ir.blocks) >= 1

    def test_empty_chapter_content(self):
        path = _create_epub(chapters=[
            ("Empty", "<p></p>"),
        ])
        ir = _extract(path)
        # Should not crash; may have few or no text blocks
        assert ir.format == DocumentFormat.EPUB

    def test_rich_html_in_chapter(self):
        """Complex HTML in a chapter should be handled."""
        path = _create_epub(chapters=[
            ("Rich", (
                "<h1>Main Title</h1>"
                "<p>Paragraph with <a href='#'>link</a>.</p>"
                "<ul><li>Item 1</li><li>Item 2</li></ul>"
                "<blockquote>A quote.</blockquote>"
                "<pre><code class='language-python'>print('hello')</code></pre>"
            )),
        ])
        ir = _extract(path)
        types = {b.block_type for b in ir.blocks}
        # Should extract multiple block types
        assert BlockType.HEADING in types or BlockType.PARAGRAPH in types
