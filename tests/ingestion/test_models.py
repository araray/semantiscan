# tests/ingestion/test_models.py
"""
Unit tests for the DocumentIR data model (§4.1).

Covers all dataclasses, enumerations, convenience methods, and
serialization behavior defined in ``semantiscan.ingestion.models``.

Test target: ~45 tests.
"""

from __future__ import annotations

import pytest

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
    SpineItem,
)


# =============================================================================
# ENUM TESTS
# =============================================================================


class TestDocumentFormat:
    """Tests for DocumentFormat enum."""

    def test_all_values_present(self):
        assert set(DocumentFormat) == {
            DocumentFormat.HTML, DocumentFormat.PDF,
            DocumentFormat.EPUB, DocumentFormat.DJVU,
        }

    def test_string_values(self):
        assert DocumentFormat.HTML.value == "html"
        assert DocumentFormat.PDF.value == "pdf"
        assert DocumentFormat.EPUB.value == "epub"
        assert DocumentFormat.DJVU.value == "djvu"

    def test_str_enum_behavior(self):
        """DocumentFormat is a str enum — can be compared as string."""
        assert DocumentFormat.PDF == "pdf"
        assert str(DocumentFormat.HTML.value) == "html"

    def test_from_string(self):
        assert DocumentFormat("html") == DocumentFormat.HTML
        assert DocumentFormat("pdf") == DocumentFormat.PDF


class TestBlockType:
    """Tests for BlockType enum."""

    def test_core_types_present(self):
        core = {
            "heading", "paragraph", "list_item", "table", "code",
            "quote", "caption", "equation", "footnote", "reference",
        }
        actual = {bt.value for bt in BlockType}
        assert core.issubset(actual)

    def test_domain_specific_types(self):
        assert BlockType.STANZA.value == "stanza"
        assert BlockType.DIALOGUE.value == "dialogue"
        assert BlockType.ABSTRACT.value == "abstract"

    def test_structural_types(self):
        assert BlockType.PAGE_HEADER.value == "page_header"
        assert BlockType.PAGE_FOOTER.value == "page_footer"
        assert BlockType.FRONTMATTER.value == "frontmatter"
        assert BlockType.BACKMATTER.value == "backmatter"
        assert BlockType.TOC_ENTRY.value == "toc_entry"

    def test_unknown_fallback(self):
        assert BlockType.UNKNOWN.value == "unknown"

    def test_str_enum_behavior(self):
        assert BlockType.HEADING == "heading"


class TestAssetKind:
    """Tests for AssetKind enum."""

    def test_all_values_present(self):
        expected = {
            "image", "chart", "diagram", "formula_image", "cover",
            "vector_drawing", "table_image", "chemical_structure",
        }
        actual = {ak.value for ak in AssetKind}
        assert expected == actual


# =============================================================================
# SOURCE LOCATION TESTS
# =============================================================================


class TestSourceLocation:
    """Tests for SourceLocation dataclass."""

    def test_default_is_empty(self):
        loc = SourceLocation()
        assert loc.is_empty()

    def test_pdf_location(self):
        loc = SourceLocation(page_index=5, bbox=(72.0, 150.0, 540.0, 300.0))
        assert not loc.is_empty()
        assert loc.page_index == 5
        assert loc.bbox == (72.0, 150.0, 540.0, 300.0)

    def test_html_location(self):
        loc = SourceLocation(dom_path="body > div:nth-child(2) > p", char_offset=1234)
        assert not loc.is_empty()
        assert loc.dom_path == "body > div:nth-child(2) > p"

    def test_epub_location(self):
        loc = SourceLocation(spine_index=3, spine_href="chapter03.xhtml")
        assert not loc.is_empty()
        assert loc.spine_index == 3

    def test_generic_location(self):
        loc = SourceLocation(line_start=10, line_end=25)
        assert not loc.is_empty()

    def test_mixed_format_location(self):
        """Cross-format provenance (EPUB item → HTML DOM path)."""
        loc = SourceLocation(
            spine_index=2, spine_href="ch02.xhtml",
            dom_path="body > section > p:nth-child(3)",
        )
        assert not loc.is_empty()


# =============================================================================
# BLOCK TESTS
# =============================================================================


class TestBlock:
    """Tests for Block dataclass."""

    def test_minimal_block(self):
        b = Block(block_id="b1", block_type=BlockType.PARAGRAPH, text="Hello world")
        assert b.block_id == "b1"
        assert b.block_type == BlockType.PARAGRAPH
        assert b.text == "Hello world"
        assert b.confidence == 1.0
        assert b.is_leaf

    def test_heading_with_level(self):
        b = Block(block_id="h1", block_type=BlockType.HEADING, text="Chapter 1", level=1)
        assert b.level == 1

    def test_block_tree(self):
        child1 = Block(block_id="p1", block_type=BlockType.PARAGRAPH, text="Paragraph 1")
        child2 = Block(block_id="p2", block_type=BlockType.PARAGRAPH, text="Paragraph 2")
        parent = Block(
            block_id="h1", block_type=BlockType.HEADING,
            text="Section", level=1, children=[child1, child2],
        )
        assert not parent.is_leaf
        assert len(parent.children) == 2

    def test_walk_preorder(self):
        grandchild = Block(block_id="gc1", block_type=BlockType.PARAGRAPH, text="GC")
        child = Block(
            block_id="c1", block_type=BlockType.HEADING,
            text="Child", children=[grandchild],
        )
        root = Block(
            block_id="r", block_type=BlockType.HEADING,
            text="Root", children=[child],
        )
        walked = root.walk()
        assert [b.block_id for b in walked] == ["r", "c1", "gc1"]

    def test_leaf_text(self):
        p1 = Block(block_id="p1", block_type=BlockType.PARAGRAPH, text="Hello")
        p2 = Block(block_id="p2", block_type=BlockType.PARAGRAPH, text="World")
        section = Block(
            block_id="s1", block_type=BlockType.HEADING,
            text="",  # branch with no own text
            children=[p1, p2],
        )
        assert section.leaf_text() == "Hello\nWorld"
        assert section.leaf_text(separator=" ") == "Hello World"

    def test_block_with_asset_refs(self):
        b = Block(
            block_id="fig1", block_type=BlockType.CAPTION,
            text="Figure 1: Architecture", asset_refs=["img_001"],
        )
        assert b.asset_refs == ["img_001"]

    def test_block_with_properties(self):
        b = Block(
            block_id="nav", block_type=BlockType.SIDEBAR,
            text="Navigation", properties={"is_boilerplate": True},
        )
        assert b.properties["is_boilerplate"] is True

    def test_block_with_language(self):
        b = Block(block_id="b1", block_type=BlockType.PARAGRAPH, text="Olá", language="pt")
        assert b.language == "pt"


# =============================================================================
# ASSET TESTS
# =============================================================================


class TestAssetDerived:
    """Tests for AssetDerived dataclass."""

    def test_default_empty(self):
        d = AssetDerived()
        assert d.ocr_text is None
        assert d.confidence == 0.0

    def test_ocr_derived(self):
        d = AssetDerived(ocr_text="Detected text", confidence=0.85)
        assert d.ocr_text == "Detected text"

    def test_formula_derived(self):
        d = AssetDerived(latex=r"E = mc^2", confidence=0.95)
        assert d.latex == r"E = mc^2"

    def test_chemistry_derived(self):
        d = AssetDerived(smiles="CCO", iupac_name="ethanol", confidence=0.9)
        assert d.smiles == "CCO"

    def test_structured_table(self):
        rows = [["Name", "Value"], ["x", "1"], ["y", "2"]]
        d = AssetDerived(structured_table=rows, confidence=0.8)
        assert len(d.structured_table) == 3


class TestAsset:
    """Tests for Asset dataclass."""

    def test_minimal_asset(self):
        a = Asset(asset_id="a1", kind=AssetKind.IMAGE)
        assert a.asset_id == "a1"
        assert a.kind == AssetKind.IMAGE
        assert a.mime_type == "application/octet-stream"
        assert not a.has_derived_text

    def test_asset_with_blob_ref(self):
        a = Asset(
            asset_id="a2", kind=AssetKind.IMAGE,
            mime_type="image/png",
            bytes_ref="blob://abc123def456.png",
            size_bytes=4096,
        )
        assert a.bytes_ref == "blob://abc123def456.png"
        assert a.size_bytes == 4096

    def test_has_derived_text(self):
        a = Asset(
            asset_id="a3", kind=AssetKind.IMAGE,
            derived=AssetDerived(caption="Figure 1"),
        )
        assert a.has_derived_text

    def test_best_text_priority(self):
        """Caption has higher priority than ocr_text."""
        a = Asset(
            asset_id="a4", kind=AssetKind.IMAGE,
            derived=AssetDerived(
                caption="Figure caption",
                ocr_text="OCR detected",
                alt_text="Alt description",
            ),
        )
        assert a.best_text() == "Figure caption"

    def test_best_text_fallback(self):
        a = Asset(
            asset_id="a5", kind=AssetKind.IMAGE,
            derived=AssetDerived(alt_text="Alt only"),
        )
        assert a.best_text() == "Alt only"

    def test_best_text_empty(self):
        a = Asset(asset_id="a6", kind=AssetKind.IMAGE)
        assert a.best_text() == ""


# =============================================================================
# PAGE & SPINE TESTS
# =============================================================================


class TestPageInfo:
    """Tests for PageInfo dataclass."""

    def test_basic_page(self):
        p = PageInfo(page_index=0, width=612.0, height=792.0)
        assert p.page_index == 0
        assert p.has_text_layer

    def test_scanned_page(self):
        p = PageInfo(page_index=5, has_text_layer=False, ocr_confidence=0.72)
        assert not p.has_text_layer
        assert p.ocr_confidence == 0.72


class TestSpineItem:
    """Tests for SpineItem dataclass."""

    def test_basic_spine_item(self):
        s = SpineItem(spine_index=0, href="cover.xhtml")
        assert s.spine_index == 0
        assert s.media_type == "application/xhtml+xml"

    def test_spine_item_with_properties(self):
        s = SpineItem(
            spine_index=3, href="chapter03.xhtml",
            properties={"scripted": True}, block_ids=["b1", "b2"],
        )
        assert s.properties["scripted"] is True
        assert len(s.block_ids) == 2


# =============================================================================
# CATALOG RECORD TESTS
# =============================================================================


class TestCatalogRecord:
    """Tests for CatalogRecord dataclass."""

    def test_empty_catalog(self):
        c = CatalogRecord()
        assert c.title is None
        assert not c.has_strong_identifier

    def test_catalog_with_doi(self):
        c = CatalogRecord(
            title="Test Paper",
            identifiers={"doi": "10.1234/test.2024"},
        )
        assert c.has_identifier("doi")
        assert c.has_strong_identifier

    def test_catalog_with_isbn(self):
        c = CatalogRecord(identifiers={"isbn13": "9780123456789"})
        assert c.has_strong_identifier

    def test_catalog_without_strong_id(self):
        c = CatalogRecord(title="Some Title", keywords=["ai", "ml"])
        assert not c.has_strong_identifier

    def test_catalog_provenance(self):
        c = CatalogRecord(
            title="Test",
            provenance={
                "title": {
                    "source": "pdf_metadata",
                    "confidence": 0.9,
                    "evidence": "PDF /Title field",
                },
            },
        )
        assert c.provenance["title"]["source"] == "pdf_metadata"


# =============================================================================
# DOCUMENT IR TESTS
# =============================================================================


class TestDocumentIR:
    """Tests for DocumentIR dataclass."""

    @pytest.fixture
    def sample_ir(self) -> DocumentIR:
        """Build a sample DocumentIR for testing."""
        p1 = Block(block_id="p1", block_type=BlockType.PARAGRAPH, text="Paragraph one.")
        p2 = Block(block_id="p2", block_type=BlockType.PARAGRAPH, text="Paragraph two.")
        eq = Block(block_id="eq1", block_type=BlockType.EQUATION, text="E = mc^2")
        h1 = Block(
            block_id="h1", block_type=BlockType.HEADING,
            text="Introduction", level=1, children=[p1, p2, eq],
        )
        img = Asset(
            asset_id="img1", kind=AssetKind.IMAGE,
            mime_type="image/png", size_bytes=1024,
            derived=AssetDerived(caption="Figure 1"),
        )
        return DocumentIR(
            doc_id="test_doc_abc123",
            source_path="/path/to/test.pdf",
            format=DocumentFormat.PDF,
            content_hash="a" * 64,
            language_primary="en",
            catalog=CatalogRecord(title="Test Document"),
            blocks=[h1],
            assets=[img],
            pages=[
                PageInfo(page_index=0, width=612, height=792),
                PageInfo(page_index=1, width=612, height=792),
            ],
        )

    def test_block_count(self, sample_ir: DocumentIR):
        # h1 + p1 + p2 + eq = 4
        assert sample_ir.block_count == 4

    def test_asset_count(self, sample_ir: DocumentIR):
        assert sample_ir.asset_count == 1

    def test_page_count(self, sample_ir: DocumentIR):
        assert sample_ir.page_count == 2

    def test_all_blocks(self, sample_ir: DocumentIR):
        blocks = sample_ir.all_blocks()
        ids = [b.block_id for b in blocks]
        assert ids == ["h1", "p1", "p2", "eq1"]

    def test_blocks_by_type(self, sample_ir: DocumentIR):
        paragraphs = sample_ir.blocks_by_type(BlockType.PARAGRAPH)
        assert len(paragraphs) == 2

        equations = sample_ir.blocks_by_type(BlockType.EQUATION)
        assert len(equations) == 1

    def test_asset_by_id(self, sample_ir: DocumentIR):
        found = sample_ir.asset_by_id("img1")
        assert found is not None
        assert found.kind == AssetKind.IMAGE

        not_found = sample_ir.asset_by_id("nonexistent")
        assert not_found is None

    def test_leaf_text(self, sample_ir: DocumentIR):
        text = sample_ir.leaf_text()
        assert "Paragraph one." in text
        assert "Paragraph two." in text
        assert "E = mc^2" in text

    def test_to_dict(self, sample_ir: DocumentIR):
        d = sample_ir.to_dict()
        assert isinstance(d, dict)
        assert d["doc_id"] == "test_doc_abc123"
        assert d["format"] == "pdf"
        assert len(d["blocks"]) == 1
        assert len(d["assets"]) == 1

    def test_empty_ir(self):
        ir = DocumentIR(
            doc_id="empty", source_path="/empty",
            format=DocumentFormat.HTML, content_hash="b" * 64,
        )
        assert ir.block_count == 0
        assert ir.asset_count == 0
        assert ir.leaf_text() == ""

    def test_extraction_diagnostics(self):
        ir = DocumentIR(
            doc_id="warn", source_path="/warn.pdf",
            format=DocumentFormat.PDF, content_hash="c" * 64,
            extraction_warnings=["Low text density on page 3"],
            extraction_stats={"pages_processed": 10, "ocr_pages": 1},
        )
        assert len(ir.extraction_warnings) == 1
        assert ir.extraction_stats["ocr_pages"] == 1
