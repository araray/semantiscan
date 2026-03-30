# tests/ingestion/test_normalize.py
"""
Tests for :func:`normalize` — DocumentIR → Semantic Markdown + ProvenanceMap.

Covers:
    - Block type rendering (heading, paragraph, list, code, quote,
      table, equation, footnote, caption, stanza, unknown)
    - Provenance map construction and lookup
    - Boilerplate suppression
    - Asset rendering (figures with derived text)
    - Edge cases (empty IR, blocks without text, deeply nested)
    - Integration with HtmlExtractor output

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §9 (Normalization)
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
    SourceLocation,
)
from semantiscan.ingestion.normalize import (
    NormalizationResult,
    ProvenanceMap,
    ProvenanceSpan,
    normalize,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ir(
    blocks: list[Block] | None = None,
    assets: list[Asset] | None = None,
) -> DocumentIR:
    """Create a minimal DocumentIR for testing."""
    return DocumentIR(
        doc_id="test:abc123",
        source_path="/test/doc.html",
        format=DocumentFormat.HTML,
        content_hash="0" * 64,
        blocks=blocks or [],
        assets=assets or [],
    )


def _block(
    bid: str,
    btype: BlockType,
    text: str = "",
    level: int = 0,
    children: list[Block] | None = None,
    props: dict | None = None,
    asset_refs: list[str] | None = None,
    loc: SourceLocation | None = None,
) -> Block:
    """Create a Block with sensible defaults."""
    return Block(
        block_id=bid,
        block_type=btype,
        text=text,
        level=level,
        children=children or [],
        properties=props or {},
        asset_refs=asset_refs or [],
        loc=loc or SourceLocation(),
    )


# =========================================================================
# ProvenanceMap unit tests
# =========================================================================


class TestProvenanceMap:
    """Test ProvenanceMap data structure."""

    def test_empty_map(self):
        pm = ProvenanceMap()
        assert len(pm) == 0
        assert pm.lookup(0) is None

    def test_add_and_lookup(self):
        pm = ProvenanceMap()
        loc = SourceLocation(dom_path="body > p")
        pm.add(0, 10, "b0", loc)
        span = pm.lookup(5)
        assert span is not None
        assert span.block_id == "b0"
        assert span.text_start == 0
        assert span.text_end == 10

    def test_lookup_exact_boundary(self):
        pm = ProvenanceMap()
        loc = SourceLocation()
        pm.add(0, 10, "b0", loc)
        # Start is inclusive
        assert pm.lookup(0) is not None
        # End is exclusive
        assert pm.lookup(10) is None

    def test_lookup_miss(self):
        pm = ProvenanceMap()
        pm.add(10, 20, "b0", SourceLocation())
        assert pm.lookup(5) is None
        assert pm.lookup(25) is None

    def test_spans_for_block(self):
        pm = ProvenanceMap()
        pm.add(0, 10, "b0", SourceLocation())
        pm.add(10, 20, "b1", SourceLocation())
        pm.add(20, 30, "b0", SourceLocation())
        result = pm.spans_for_block("b0")
        assert len(result) == 2
        assert result[0].text_start == 0
        assert result[1].text_start == 20

    def test_spans_for_nonexistent_block(self):
        pm = ProvenanceMap()
        pm.add(0, 10, "b0", SourceLocation())
        assert pm.spans_for_block("nope") == []


# =========================================================================
# Block rendering tests
# =========================================================================


class TestBlockRendering:
    """Test rendering of individual block types."""

    def test_heading_levels(self):
        for level in range(1, 7):
            ir = _make_ir([_block(f"h{level}", BlockType.HEADING, "Title", level=level)])
            result = normalize(ir)
            expected_prefix = "#" * level + " "
            assert result.text.startswith(expected_prefix)

    def test_heading_clamped(self):
        """Heading levels > 6 should be clamped to 6."""
        ir = _make_ir([_block("h9", BlockType.HEADING, "Deep", level=9)])
        result = normalize(ir)
        assert result.text.startswith("######")

    def test_paragraph(self):
        ir = _make_ir([_block("p0", BlockType.PARAGRAPH, "Hello world.")])
        result = normalize(ir)
        assert "Hello world." in result.text
        assert result.text.endswith("\n")

    def test_list_item(self):
        ir = _make_ir([_block("li0", BlockType.LIST_ITEM, "Item 1")])
        result = normalize(ir)
        assert "- Item 1" in result.text

    def test_list_item_nested(self):
        ir = _make_ir([_block("li0", BlockType.LIST_ITEM, "Nested", level=2)])
        result = normalize(ir)
        assert "    - Nested" in result.text  # 2 * 2 spaces

    def test_code_block(self):
        ir = _make_ir([
            _block("c0", BlockType.CODE, "print('hi')", props={"language": "python"})
        ])
        result = normalize(ir)
        assert "```python" in result.text
        assert "print('hi')" in result.text
        assert result.text.count("```") == 2

    def test_code_block_no_language(self):
        ir = _make_ir([_block("c0", BlockType.CODE, "echo hello")])
        result = normalize(ir)
        assert result.text.startswith("```\n")

    def test_quote(self):
        ir = _make_ir([_block("q0", BlockType.QUOTE, "A wise saying.")])
        result = normalize(ir)
        assert "> A wise saying." in result.text

    def test_quote_multiline(self):
        ir = _make_ir([_block("q0", BlockType.QUOTE, "Line 1\nLine 2")])
        result = normalize(ir)
        assert "> Line 1" in result.text
        assert "> Line 2" in result.text

    def test_table_markdown(self):
        md_table = "| A | B |\n| --- | --- |\n| 1 | 2 |"
        ir = _make_ir([_block("t0", BlockType.TABLE, md_table)])
        result = normalize(ir)
        assert "| A | B |" in result.text

    def test_table_non_markdown(self):
        ir = _make_ir([
            _block("t0", BlockType.TABLE, "plain text table", props={"rows": 3, "cols": 2})
        ])
        result = normalize(ir)
        assert "[TABLE: 3×2]" in result.text
        assert "plain text table" in result.text

    def test_equation_latex(self):
        ir = _make_ir([_block("eq0", BlockType.EQUATION, "E = mc^2")])
        result = normalize(ir)
        assert "$$ E = mc^2 $$" in result.text

    def test_equation_mathml(self):
        ir = _make_ir([
            _block("eq0", BlockType.EQUATION, "<math><mi>x</mi></math>",
                   props={"format": "mathml"})
        ])
        result = normalize(ir)
        assert "[EQUATION format=mathml]" in result.text
        assert "<math>" in result.text
        assert "[/EQUATION]" in result.text

    def test_footnote(self):
        ir = _make_ir([_block("fn0", BlockType.FOOTNOTE, "See reference 1.")])
        result = normalize(ir)
        assert "[^fn0]: See reference 1." in result.text

    def test_footnote_with_ref_property(self):
        ir = _make_ir([
            _block("fn0", BlockType.FOOTNOTE, "Note text.", props={"ref": "42"})
        ])
        result = normalize(ir)
        assert "[^42]: Note text." in result.text

    def test_caption(self):
        ir = _make_ir([_block("cap0", BlockType.CAPTION, "Figure 1: Results")])
        result = normalize(ir)
        assert "*Figure 1: Results*" in result.text

    def test_stanza(self):
        ir = _make_ir([_block("st0", BlockType.STANZA, "Roses are red\nViolets are blue")])
        result = normalize(ir)
        assert "Roses are red\nViolets are blue" in result.text

    def test_unknown_block(self):
        ir = _make_ir([_block("u0", BlockType.UNKNOWN, "Some text")])
        result = normalize(ir)
        assert "Some text" in result.text

    def test_empty_unknown_block(self):
        ir = _make_ir([_block("u0", BlockType.UNKNOWN, "")])
        result = normalize(ir)
        assert result.text.strip() == ""

    def test_page_header_suppressed_by_default(self):
        ir = _make_ir([
            _block("ph0", BlockType.PAGE_HEADER, "Page 1"),
            _block("p0", BlockType.PARAGRAPH, "Content"),
        ])
        result = normalize(ir)
        assert "Page 1" not in result.text
        assert "Content" in result.text

    def test_page_header_included_when_requested(self):
        ir = _make_ir([_block("ph0", BlockType.PAGE_HEADER, "Page 1")])
        result = normalize(ir, include_page_headers=True)
        assert "Page 1" in result.text

    def test_dialogue_renders_like_paragraph(self):
        ir = _make_ir([_block("d0", BlockType.DIALOGUE, '"Hello," she said.')])
        result = normalize(ir)
        assert '"Hello," she said.' in result.text

    def test_toc_entry_renders_like_list_item(self):
        ir = _make_ir([_block("toc0", BlockType.TOC_ENTRY, "Chapter 1")])
        result = normalize(ir)
        assert "- Chapter 1" in result.text


# =========================================================================
# Boilerplate handling
# =========================================================================


class TestBoilerplateHandling:
    """Test boilerplate suppression/inclusion."""

    def test_boilerplate_suppressed_by_default(self):
        ir = _make_ir([
            _block("bp0", BlockType.PARAGRAPH, "Cookie notice",
                   props={"is_boilerplate": True}),
            _block("p0", BlockType.PARAGRAPH, "Real content"),
        ])
        result = normalize(ir)
        assert "Cookie notice" not in result.text
        assert "Real content" in result.text

    def test_boilerplate_included_when_requested(self):
        ir = _make_ir([
            _block("bp0", BlockType.PARAGRAPH, "Cookie notice",
                   props={"is_boilerplate": True}),
            _block("p0", BlockType.PARAGRAPH, "Real content"),
        ])
        result = normalize(ir, include_boilerplate=True)
        assert "Cookie notice" in result.text
        assert "Real content" in result.text

    def test_boilerplate_children_suppressed(self):
        """Children of a boilerplate heading should also be suppressed."""
        ir = _make_ir([
            _block("h0", BlockType.HEADING, "Nav Menu", level=2,
                   props={"is_boilerplate": True},
                   children=[
                       _block("li0", BlockType.LIST_ITEM, "Home",
                              props={"is_boilerplate": True}),
                       _block("li1", BlockType.LIST_ITEM, "About",
                              props={"is_boilerplate": True}),
                   ]),
            _block("p0", BlockType.PARAGRAPH, "Real content"),
        ])
        result = normalize(ir)
        assert "Nav Menu" not in result.text
        assert "Home" not in result.text
        assert "Real content" in result.text


# =========================================================================
# Asset rendering
# =========================================================================


class TestAssetRendering:
    """Test figure/image asset rendering in Semantic Markdown."""

    def test_asset_with_caption(self):
        asset = Asset(
            asset_id="img0",
            kind=AssetKind.IMAGE,
            derived=AssetDerived(caption="Figure 1: Results"),
        )
        ir = _make_ir(
            blocks=[_block("cap0", BlockType.CAPTION, "Figure 1: Results",
                           asset_refs=["img0"])],
            assets=[asset],
        )
        result = normalize(ir)
        assert "![Figure: Figure 1: Results](asset:img0)" in result.text

    def test_asset_with_ocr_text(self):
        asset = Asset(
            asset_id="img0",
            kind=AssetKind.IMAGE,
            derived=AssetDerived(
                alt_text="Chart",
                ocr_text="OCR extracted text",
            ),
        )
        ir = _make_ir(
            blocks=[_block("p0", BlockType.PARAGRAPH, "See figure.",
                           asset_refs=["img0"])],
            assets=[asset],
        )
        result = normalize(ir)
        assert "<!-- Figure OCR: OCR extracted text -->" in result.text

    def test_asset_with_description(self):
        asset = Asset(
            asset_id="img0",
            kind=AssetKind.IMAGE,
            derived=AssetDerived(
                alt_text="Diagram",
                description="A flow diagram showing data pipeline",
            ),
        )
        ir = _make_ir(
            blocks=[_block("p0", BlockType.PARAGRAPH, "Below.",
                           asset_refs=["img0"])],
            assets=[asset],
        )
        result = normalize(ir)
        assert "<!-- Figure description:" in result.text

    def test_asset_with_latex(self):
        asset = Asset(
            asset_id="eq0",
            kind=AssetKind.FORMULA_IMAGE,
            derived=AssetDerived(latex="E = mc^2"),
        )
        ir = _make_ir(
            blocks=[_block("p0", BlockType.PARAGRAPH, "Equation below.",
                           asset_refs=["eq0"])],
            assets=[asset],
        )
        result = normalize(ir)
        assert "$$ E = mc^2 $$" in result.text

    def test_asset_with_smiles(self):
        asset = Asset(
            asset_id="chem0",
            kind=AssetKind.CHEMICAL_STRUCTURE,
            derived=AssetDerived(
                smiles="CCO",
                iupac_name="Ethanol",
            ),
        )
        ir = _make_ir(
            blocks=[_block("p0", BlockType.PARAGRAPH, "Structure:",
                           asset_refs=["chem0"])],
            assets=[asset],
        )
        result = normalize(ir)
        assert "[CHEMICAL asset:chem0]" in result.text
        assert "SMILES: CCO" in result.text
        assert "IUPAC: Ethanol" in result.text
        assert "[/CHEMICAL]" in result.text

    def test_unreferenced_asset_appended(self):
        """Assets not referenced by any block are appended at the end."""
        asset = Asset(
            asset_id="orphan0",
            kind=AssetKind.IMAGE,
            derived=AssetDerived(caption="Orphan figure"),
        )
        ir = _make_ir(
            blocks=[_block("p0", BlockType.PARAGRAPH, "No refs here.")],
            assets=[asset],
        )
        result = normalize(ir)
        assert "![Figure: Orphan figure](asset:orphan0)" in result.text

    def test_asset_without_derived_text_skipped(self):
        """Assets with no derived text should not appear in output."""
        asset = Asset(
            asset_id="empty0",
            kind=AssetKind.IMAGE,
        )
        ir = _make_ir(
            blocks=[_block("p0", BlockType.PARAGRAPH, "Text.")],
            assets=[asset],
        )
        result = normalize(ir)
        assert "asset:empty0" not in result.text

    def test_assets_disabled(self):
        asset = Asset(
            asset_id="img0",
            kind=AssetKind.IMAGE,
            derived=AssetDerived(caption="Should not appear"),
        )
        ir = _make_ir(
            blocks=[_block("p0", BlockType.PARAGRAPH, "Text.",
                           asset_refs=["img0"])],
            assets=[asset],
        )
        result = normalize(ir, include_assets=False)
        assert "asset:img0" not in result.text

    def test_duplicate_asset_ref_only_rendered_once(self):
        asset = Asset(
            asset_id="img0",
            kind=AssetKind.IMAGE,
            derived=AssetDerived(caption="Figure"),
        )
        ir = _make_ir(
            blocks=[
                _block("p0", BlockType.PARAGRAPH, "See fig.", asset_refs=["img0"]),
                _block("p1", BlockType.PARAGRAPH, "Again fig.", asset_refs=["img0"]),
            ],
            assets=[asset],
        )
        result = normalize(ir)
        assert result.text.count("asset:img0") == 1


# =========================================================================
# Provenance tracking
# =========================================================================


class TestProvenanceTracking:
    """Test provenance map construction during normalization."""

    def test_provenance_spans_created(self):
        ir = _make_ir([
            _block("p0", BlockType.PARAGRAPH, "Hello"),
            _block("p1", BlockType.PARAGRAPH, "World"),
        ])
        result = normalize(ir)
        assert len(result.provenance) >= 2

    def test_provenance_lookup(self):
        loc = SourceLocation(dom_path="body > p")
        ir = _make_ir([_block("p0", BlockType.PARAGRAPH, "Hello", loc=loc)])
        result = normalize(ir)
        span = result.provenance.lookup(0)
        assert span is not None
        assert span.block_id == "p0"
        assert span.loc.dom_path == "body > p"

    def test_provenance_spans_cover_text(self):
        ir = _make_ir([
            _block("h1", BlockType.HEADING, "Title", level=1),
            _block("p0", BlockType.PARAGRAPH, "Body text."),
        ])
        result = normalize(ir)
        # Every character within a provenance span should map to a block.
        # The trailing newline added by normalize() may not be covered,
        # so we check that the spans are contiguous and cover meaningful text.
        assert len(result.provenance) >= 2
        # First span starts at 0
        assert result.provenance.spans[0].text_start == 0
        # Spans are ordered and contiguous
        for i in range(1, len(result.provenance.spans)):
            prev = result.provenance.spans[i - 1]
            curr = result.provenance.spans[i]
            assert curr.text_start == prev.text_end


# =========================================================================
# Edge cases
# =========================================================================


class TestEdgeCases:
    """Test edge cases and unusual inputs."""

    def test_empty_document_ir(self):
        ir = _make_ir()
        result = normalize(ir)
        assert result.text == ""
        assert len(result.provenance) == 0

    def test_deeply_nested_hierarchy(self):
        """Blocks nested 3 levels deep via heading hierarchy."""
        inner = _block("p0", BlockType.PARAGRAPH, "Deep text")
        h3 = _block("h3", BlockType.HEADING, "Sub-sub", level=3, children=[inner])
        h2 = _block("h2", BlockType.HEADING, "Sub", level=2, children=[h3])
        h1 = _block("h1", BlockType.HEADING, "Top", level=1, children=[h2])
        ir = _make_ir([h1])
        result = normalize(ir)
        assert "# Top" in result.text
        assert "## Sub" in result.text
        assert "### Sub-sub" in result.text
        assert "Deep text" in result.text

    def test_stats_in_result(self):
        ir = _make_ir([
            _block("h1", BlockType.HEADING, "Title", level=1),
            _block("p0", BlockType.PARAGRAPH, "Text"),
        ])
        result = normalize(ir)
        assert result.stats["total_chars"] > 0
        assert result.stats["provenance_spans"] >= 2
        assert "heading" in result.stats["block_type_counts"]
        assert "paragraph" in result.stats["block_type_counts"]


# =========================================================================
# Integration: HTML → normalize round-trip
# =========================================================================


class TestHtmlNormalizeIntegration:
    """Test HTML extraction → normalization pipeline."""

    def test_html_to_semantic_markdown(self):
        from semantiscan.ingestion.extractors.html_extractor import HtmlExtractor

        html = """
        <html lang="en">
        <head><title>Test Doc</title></head>
        <body>
            <h1>Main Title</h1>
            <p>Introduction paragraph.</p>
            <h2>Section 1</h2>
            <p>Section content.</p>
            <blockquote>A famous quote.</blockquote>
            <pre><code class="language-python">x = 42</code></pre>
        </body>
        </html>
        """
        ext = HtmlExtractor()
        ir = ext.extract_from_string(html)
        result = normalize(ir)

        assert "# Main Title" in result.text
        assert "Introduction paragraph." in result.text
        assert "## Section 1" in result.text
        assert "> A famous quote." in result.text
        assert "```python" in result.text
        assert "x = 42" in result.text

        # Provenance should be populated
        assert len(result.provenance) > 0

    def test_html_boilerplate_suppressed_in_normalization(self):
        from semantiscan.ingestion.extractors.html_extractor import HtmlExtractor

        html = """
        <body>
            <nav><a href="/">Home</a></nav>
            <p>Real content.</p>
            <footer><p>© Copyright</p></footer>
        </body>
        """
        ext = HtmlExtractor()
        ir = ext.extract_from_string(html)
        result = normalize(ir)

        assert "Real content." in result.text
        # Boilerplate should be suppressed
        assert "Home" not in result.text
