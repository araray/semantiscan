# tests/ingestion/test_joint_context_chunker.py
"""
Tests for semantiscan.ingestion.chunking.joint_context.

Covers (V-XVII-17):
    - Figure descriptions fused into text chunks
    - Asset derived text rendering
    - Unfused assets get standalone chunks
    - Figure reference detection
    - Heading boundaries
    - Empty/no-asset documents
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.chunking.base import ChunkBudget
from semantiscan.ingestion.chunking.joint_context import (
    chunk_joint_context,
    _render_asset_context,
    _has_figure_reference,
)
from semantiscan.ingestion.models import (
    Asset,
    AssetDerived,
    AssetKind,
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
)
from semantiscan.models.chunks import RichChunk


def _doc(blocks: list[Block], assets: list[Asset] | None = None) -> DocumentIR:
    return DocumentIR(
        doc_id="test-joint",
        source_path="/test/report.pdf",
        format=DocumentFormat.PDF,
        content_hash="joint12345ab",
        blocks=blocks,
        assets=assets or [],
    )


def _b(bt: BlockType, text: str, level: int = 0, bid: str = "", asset_refs: list[str] | None = None) -> Block:
    return Block(
        block_id=bid or f"b-{id(text)}",
        block_type=bt, text=text, level=level,
        asset_refs=asset_refs or [],
    )


def _asset(aid: str, caption: str = "", description: str = "", ocr_text: str = "") -> Asset:
    return Asset(
        asset_id=aid,
        kind=AssetKind.IMAGE,
        mime_type="image/png",
        bytes_ref=f"blob:{aid}",
        derived=AssetDerived(
            caption=caption,
            description=description,
            ocr_text=ocr_text,
        ),
    )


# =============================================================================
# ASSET TEXT RENDERING
# =============================================================================


class TestAssetContextRendering:
    """_render_asset_context() for various derived text types."""

    def test_caption_only(self):
        asset = _asset("a1", caption="Figure 1: Network architecture")
        text = _render_asset_context(asset)
        assert "Figure 1" in text
        assert "[Figure:" in text

    def test_description(self):
        asset = _asset("a1", description="A neural network diagram")
        text = _render_asset_context(asset)
        assert "neural network" in text
        assert "[Description:" in text

    def test_caption_and_description(self):
        asset = _asset("a1", caption="Fig 1", description="A chart showing sales data")
        text = _render_asset_context(asset)
        assert "Fig 1" in text
        assert "chart" in text

    def test_no_derived_text(self):
        asset = Asset(
            asset_id="a1",
            kind=AssetKind.IMAGE,
            mime_type="image/png",
            bytes_ref="blob:a1",
            derived=AssetDerived(),
        )
        text = _render_asset_context(asset)
        assert text == ""  # No derived text → empty


# =============================================================================
# FIGURE REFERENCE DETECTION
# =============================================================================


class TestFigureReferenceDetection:
    """_has_figure_reference() text pattern matching."""

    @pytest.mark.parametrize("text", [
        "As shown in Figure 3, the results are clear.",
        "See Fig. 2a for details.",
        "The chart 5 illustrates the trend.",
        "Refer to Table 1.2 for data.",
        "The diagram 4 explains the architecture.",
    ])
    def test_detects_references(self, text):
        assert _has_figure_reference(text) is True

    @pytest.mark.parametrize("text", [
        "This is a regular sentence.",
        "The quick brown fox jumps.",
        "No visual references here at all.",
    ])
    def test_no_false_positives(self, text):
        assert _has_figure_reference(text) is False


# =============================================================================
# JOINT CONTEXT CHUNKING (V-XVII-17)
# =============================================================================


class TestJointContextChunking:
    """V-XVII-17: Joint context fuses figure descriptions into text chunks."""

    def test_asset_fused_into_referencing_text(self):
        """Text block with asset_ref gets asset text included."""
        asset = _asset("fig1", caption="Figure 1: Revenue trends")
        doc = _doc(
            blocks=[
                _b(BlockType.HEADING, "Results", level=1),
                _b(BlockType.PARAGRAPH, "As shown in Figure 1, revenue increased.",
                   asset_refs=["fig1"]),
            ],
            assets=[asset],
        )
        chunks = chunk_joint_context(doc)
        assert len(chunks) >= 1
        # The chunk should contain both the text and the figure description
        combined = chunks[0].content
        assert "revenue increased" in combined
        assert "Revenue trends" in combined

    def test_unfused_assets_get_own_chunks(self):
        """Assets not referenced get standalone chunks."""
        asset = _asset("standalone", caption="Unreferenced figure")
        doc = _doc(
            blocks=[
                _b(BlockType.PARAGRAPH, "Some text without figure references."),
            ],
            assets=[asset],
        )
        chunks = chunk_joint_context(doc)
        assert len(chunks) >= 2  # Text chunk + standalone asset chunk
        all_text = " ".join(c.content for c in chunks)
        assert "Unreferenced figure" in all_text

    def test_no_assets(self):
        """Document without assets behaves like section chunking."""
        doc = _doc(blocks=[
            _b(BlockType.HEADING, "Title", level=1),
            _b(BlockType.PARAGRAPH, "Content."),
        ])
        chunks = chunk_joint_context(doc)
        assert len(chunks) >= 1

    def test_heading_boundaries(self):
        doc = _doc(blocks=[
            _b(BlockType.HEADING, "Section A", level=1),
            _b(BlockType.PARAGRAPH, "Content A with enough words. " * 5),
            _b(BlockType.HEADING, "Section B", level=1),
            _b(BlockType.PARAGRAPH, "Content B with enough words. " * 5),
        ])
        budget = ChunkBudget(min_tokens=10)
        chunks = chunk_joint_context(doc, budget=budget)
        assert len(chunks) >= 2

    def test_empty_document(self):
        doc = _doc([])
        assert chunk_joint_context(doc) == []

    def test_strategy_name(self):
        doc = _doc([_b(BlockType.PARAGRAPH, "Some text.")])
        chunks = chunk_joint_context(doc)
        assert chunks[0].provenance["chunking_strategy"] == "joint_context"

    def test_multiple_assets_fused(self):
        """Multiple assets referenced from the same block."""
        assets = [
            _asset("fig1", caption="Figure 1"),
            _asset("fig2", caption="Figure 2"),
        ]
        doc = _doc(
            blocks=[
                _b(BlockType.PARAGRAPH, "See Figure 1 and Figure 2.",
                   asset_refs=["fig1", "fig2"]),
            ],
            assets=assets,
        )
        chunks = chunk_joint_context(doc)
        combined = " ".join(c.content for c in chunks)
        assert "Figure 1" in combined
        assert "Figure 2" in combined

    def test_returns_rich_chunks(self):
        doc = _doc([_b(BlockType.PARAGRAPH, "Text.")])
        chunks = chunk_joint_context(doc)
        for c in chunks:
            assert isinstance(c, RichChunk)
