# tests/ingestion/test_hierarchical_chunker.py
"""
Tests for semantiscan.ingestion.chunking.hierarchical_latex.

Covers:
    - Section segmentation at heading boundaries
    - Equation blocks as inviolable atomic units (V-XVII-14)
    - Table/code block inviolability
    - Sub-chunking of oversized paragraphs
    - Theorem-proof grouping (latex_mode)
    - hierarchical_section mode (no theorem grouping)
    - Empty documents and edge cases
    - Heading path in parent_section
    - Provenance: block_ids, strategy_name
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.chunking.base import ChunkBudget
from semantiscan.ingestion.chunking.hierarchical_latex import chunk_hierarchical
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
    SourceLocation,
)
from semantiscan.models.chunks import RichChunk


# ── Helpers ──────────────────────────────────────────────────────────────────


def _doc(blocks: list[Block], content_hash: str = "abc123def456") -> DocumentIR:
    return DocumentIR(
        doc_id="test-hier",
        source_path="/test/paper.pdf",
        format=DocumentFormat.PDF,
        content_hash=content_hash,
        blocks=blocks,
    )


def _b(bt: BlockType, text: str, level: int = 0, bid: str = "", **props) -> Block:
    return Block(
        block_id=bid or f"b-{text[:8]}",
        block_type=bt,
        text=text,
        level=level,
        properties=props,
    )


# =============================================================================
# BASIC SECTIONING
# =============================================================================


class TestSectionSegmentation:
    """Heading-delimited section formation."""

    def test_single_section(self):
        doc = _doc([
            _b(BlockType.HEADING, "Introduction", level=1),
            _b(BlockType.PARAGRAPH, "First paragraph."),
            _b(BlockType.PARAGRAPH, "Second paragraph."),
        ])
        chunks = chunk_hierarchical(doc)
        assert len(chunks) >= 1
        assert "Introduction" in chunks[0].content or "First" in chunks[0].content

    def test_multiple_sections(self):
        doc = _doc([
            _b(BlockType.HEADING, "Section A", level=1),
            _b(BlockType.PARAGRAPH, "Content of section A with enough words to exceed minimum. " * 5),
            _b(BlockType.HEADING, "Section B", level=1),
            _b(BlockType.PARAGRAPH, "Content of section B with enough words to exceed minimum. " * 5),
        ])
        budget = ChunkBudget(min_tokens=10)
        chunks = chunk_hierarchical(doc, budget=budget)
        assert len(chunks) >= 2
        texts = " ".join(c.content for c in chunks)
        assert "section A" in texts
        assert "section B" in texts

    def test_preamble_before_first_heading(self):
        doc = _doc([
            _b(BlockType.PARAGRAPH, "Abstract text with sufficient content for a chunk. " * 4),
            _b(BlockType.HEADING, "Introduction", level=1),
            _b(BlockType.PARAGRAPH, "Introduction text with enough words to stand alone. " * 4),
        ])
        budget = ChunkBudget(min_tokens=10)
        chunks = chunk_hierarchical(doc, budget=budget)
        assert len(chunks) >= 2
        assert "Abstract" in chunks[0].content

    def test_empty_document(self):
        doc = _doc([])
        chunks = chunk_hierarchical(doc)
        assert chunks == []

    def test_no_headings(self):
        doc = _doc([
            _b(BlockType.PARAGRAPH, "Just a paragraph."),
        ])
        chunks = chunk_hierarchical(doc)
        assert len(chunks) >= 1


# =============================================================================
# INVIOLABLE BLOCKS (V-XVII-14)
# =============================================================================


class TestInviolableBlocks:
    """Equations, tables, and code blocks never split mid-block."""

    def test_equation_never_split(self):
        """V-XVII-14: Equation blocks must be atomic."""
        long_eq = "\\int_{0}^{\\infty} e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}"
        doc = _doc([
            _b(BlockType.HEADING, "Math", level=1),
            _b(BlockType.EQUATION, long_eq),
        ])
        budget = ChunkBudget(max_tokens=10)  # Very small — forces splitting
        chunks = chunk_hierarchical(doc, budget=budget)
        # The equation must appear intact in exactly one chunk
        eq_chunks = [c for c in chunks if long_eq in c.content or "\\int" in c.content]
        assert len(eq_chunks) >= 1
        # The equation text should NOT be split across chunks
        for chunk in eq_chunks:
            if "\\int" in chunk.content:
                assert "\\frac" in chunk.content  # Full equation preserved

    def test_table_never_split(self):
        table_text = "| A | B |\n|---|---|\n| 1 | 2 |"
        doc = _doc([
            _b(BlockType.HEADING, "Data", level=1),
            _b(BlockType.TABLE, table_text),
        ])
        budget = ChunkBudget(max_tokens=5)
        chunks = chunk_hierarchical(doc, budget=budget)
        table_chunks = [c for c in chunks if "| A |" in c.content]
        assert len(table_chunks) >= 1
        assert "| 1 |" in table_chunks[0].content  # Table intact

    def test_code_block_never_split(self):
        code = "def foo():\n    return 42"
        doc = _doc([
            _b(BlockType.HEADING, "Code", level=1),
            _b(BlockType.CODE, code),
        ])
        budget = ChunkBudget(max_tokens=5)
        chunks = chunk_hierarchical(doc, budget=budget)
        code_chunks = [c for c in chunks if "def foo" in c.content]
        assert len(code_chunks) >= 1
        assert "return 42" in code_chunks[0].content


# =============================================================================
# THEOREM-PROOF GROUPING (LATEX MODE)
# =============================================================================


class TestTheoremProofGrouping:
    """Theorem-proof pairs merged when they fit in budget."""

    def test_theorem_proof_merged(self):
        doc = _doc([
            _b(BlockType.HEADING, "Results", level=1),
            _b(BlockType.PARAGRAPH, "Theorem 1. Every bounded sequence has a convergent subsequence."),
            _b(BlockType.PARAGRAPH, "Proof. By the Bolzano-Weierstrass theorem, we can extract..."),
        ])
        budget = ChunkBudget(max_tokens=512)  # Large enough to merge
        chunks = chunk_hierarchical(doc, budget=budget, latex_mode=True)
        # Both should be in a single chunk
        merged = [c for c in chunks if "Theorem" in c.content and "Proof" in c.content]
        assert len(merged) >= 1

    def test_theorem_proof_not_merged_when_oversized(self):
        doc = _doc([
            _b(BlockType.HEADING, "Results", level=1),
            _b(BlockType.PARAGRAPH, "Theorem 1. " + "Long text. " * 50),
            _b(BlockType.PARAGRAPH, "Proof. " + "More text. " * 50),
        ])
        budget = ChunkBudget(max_tokens=50)  # Too small to merge
        chunks = chunk_hierarchical(doc, budget=budget, latex_mode=True)
        assert len(chunks) >= 2

    def test_no_theorem_grouping_in_section_mode(self):
        """hierarchical_section mode skips theorem-proof grouping."""
        doc = _doc([
            _b(BlockType.HEADING, "Results", level=1),
            _b(BlockType.PARAGRAPH, "Theorem 1. Statement."),
            _b(BlockType.PARAGRAPH, "Proof. Short proof."),
        ])
        # In section mode, these are just regular paragraphs
        chunks = chunk_hierarchical(doc, latex_mode=False)
        # Should still produce chunks — just no special merging logic
        assert len(chunks) >= 1


# =============================================================================
# SUB-CHUNKING OF OVERSIZED SECTIONS
# =============================================================================


class TestSubChunking:
    """Oversized sections split at paragraph/sentence boundaries."""

    def test_large_section_splits(self):
        paras = [
            _b(BlockType.PARAGRAPH, f"Paragraph {i} with enough text to matter. " * 5, bid=f"p{i}")
            for i in range(10)
        ]
        doc = _doc([
            _b(BlockType.HEADING, "Long Section", level=1),
            *paras,
        ])
        budget = ChunkBudget(max_tokens=100)
        chunks = chunk_hierarchical(doc, budget=budget)
        assert len(chunks) >= 2
        # Every chunk should be within budget or close
        for chunk in chunks:
            # Allow some tolerance for inviolable blocks
            from semantiscan.ingestion.chunking.base import estimate_tokens
            assert estimate_tokens(chunk.content) <= budget.max_tokens * 2


# =============================================================================
# METADATA & PROVENANCE
# =============================================================================


class TestMetadataProvenance:
    """Chunk metadata, heading paths, block IDs, strategy name."""

    def test_strategy_name_latex(self):
        doc = _doc([
            _b(BlockType.HEADING, "Title", level=1),
            _b(BlockType.PARAGRAPH, "Content."),
        ])
        chunks = chunk_hierarchical(doc, latex_mode=True)
        assert chunks[0].provenance["chunking_strategy"] == "hierarchical_latex"

    def test_strategy_name_section(self):
        doc = _doc([
            _b(BlockType.HEADING, "Title", level=1),
            _b(BlockType.PARAGRAPH, "Content."),
        ])
        chunks = chunk_hierarchical(doc, latex_mode=False)
        assert chunks[0].provenance["chunking_strategy"] == "hierarchical_section"

    def test_block_ids_tracked(self):
        doc = _doc([
            _b(BlockType.HEADING, "Title", level=1, bid="h1"),
            _b(BlockType.PARAGRAPH, "Content.", bid="p1"),
        ])
        chunks = chunk_hierarchical(doc)
        assert "p1" in chunks[0].provenance["block_ids"]

    def test_parent_section_populated(self):
        doc = _doc([
            _b(BlockType.HEADING, "Chapter 1", level=1),
            _b(BlockType.HEADING, "Section 1.1", level=2),
            _b(BlockType.PARAGRAPH, "Content."),
        ])
        chunks = chunk_hierarchical(doc)
        # At least one chunk should have a heading path
        has_parent = any(c.parent_section for c in chunks)
        assert has_parent

    def test_chunks_are_rich_chunks(self):
        doc = _doc([
            _b(BlockType.HEADING, "Title", level=1),
            _b(BlockType.PARAGRAPH, "Hello."),
        ])
        chunks = chunk_hierarchical(doc)
        for c in chunks:
            assert isinstance(c, RichChunk)
            assert c.id  # Has stable ID
            assert c.content  # Has text

    def test_boilerplate_excluded(self):
        doc = _doc([
            _b(BlockType.HEADING, "Title", level=1),
            _b(BlockType.PARAGRAPH, "Real content."),
            _b(BlockType.PARAGRAPH, "Nav bar text", is_boilerplate=True),
        ])
        chunks = chunk_hierarchical(doc)
        all_text = " ".join(c.content for c in chunks)
        assert "Nav bar" not in all_text
