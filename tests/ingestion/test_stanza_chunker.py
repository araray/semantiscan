# tests/ingestion/test_stanza_chunker.py
"""
Tests for semantiscan.ingestion.chunking.stanza_aware.

Covers (V-XVII-16):
    - Stanza boundary preservation
    - Line break preservation within stanzas
    - Poem grouping by heading
    - Oversized poems split at stanza boundaries
    - Non-stanza blocks (epigraphs, footnotes)
    - Empty stanzas and edge cases
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.chunking.base import ChunkBudget
from semantiscan.ingestion.chunking.stanza_aware import chunk_stanza_aware
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
)
from semantiscan.models.chunks import RichChunk


def _doc(blocks: list[Block]) -> DocumentIR:
    return DocumentIR(
        doc_id="test-poetry",
        source_path="/test/poems.epub",
        format=DocumentFormat.EPUB,
        content_hash="poem123456ab",
        blocks=blocks,
    )


def _b(bt: BlockType, text: str, level: int = 0, bid: str = "") -> Block:
    return Block(block_id=bid or f"b-{id(text)}", block_type=bt, text=text, level=level)


class TestStanzaBoundaryPreservation:
    """V-XVII-16: Stanza-aware chunker preserves poetry formatting."""

    def test_single_poem_single_chunk(self):
        doc = _doc([
            _b(BlockType.HEADING, "The Road Not Taken", level=1),
            _b(BlockType.STANZA, "Two roads diverged in a yellow wood,\nAnd sorry I could not travel both"),
            _b(BlockType.STANZA, "I shall be telling this with a sigh\nSomewhere ages and ages hence"),
        ])
        chunks = chunk_stanza_aware(doc)
        assert len(chunks) >= 1
        # Both stanzas in a single chunk
        assert "Two roads" in chunks[0].content
        assert "sigh" in chunks[0].content

    def test_line_breaks_preserved(self):
        doc = _doc([
            _b(BlockType.STANZA, "Line one\nLine two\nLine three"),
        ])
        chunks = chunk_stanza_aware(doc)
        assert len(chunks) >= 1
        assert "\n" in chunks[0].content
        assert "Line one\nLine two\nLine three" in chunks[0].content

    def test_stanza_separation_preserved(self):
        doc = _doc([
            _b(BlockType.STANZA, "First stanza here"),
            _b(BlockType.STANZA, "Second stanza here"),
        ])
        chunks = chunk_stanza_aware(doc)
        assert len(chunks) >= 1
        # Stanzas separated by double newline
        assert "\n\n" in chunks[0].content

    def test_oversized_poem_splits_at_stanza_boundary(self):
        stanzas = [
            _b(BlockType.STANZA, f"Unique stanza number {i} with poetry words here. " * 10, bid=f"s{i}")
            for i in range(5)
        ]
        doc = _doc([
            _b(BlockType.HEADING, "Long Poem", level=1),
            *stanzas,
        ])
        budget = ChunkBudget(max_tokens=60, min_tokens=10)
        chunks = chunk_stanza_aware(doc, budget=budget)
        assert len(chunks) >= 2
        # Each stanza's unique marker should appear in exactly one chunk
        # (never split across two chunks)
        for i in range(5):
            marker = f"Unique stanza number {i}"
            containing = [c for c in chunks if marker in c.content]
            assert len(containing) == 1, (
                f"Stanza {i} found in {len(containing)} chunks — expected 1"
            )


class TestPoemGrouping:
    """Heading-based poem grouping."""

    def test_multiple_poems(self):
        doc = _doc([
            _b(BlockType.HEADING, "Poem 1", level=1),
            _b(BlockType.STANZA, "First poem stanza with enough words. " * 4),
            _b(BlockType.HEADING, "Poem 2", level=1),
            _b(BlockType.STANZA, "Second poem stanza with enough words. " * 4),
        ])
        budget = ChunkBudget(min_tokens=10)
        chunks = chunk_stanza_aware(doc, budget=budget)
        assert len(chunks) >= 2

    def test_poem_title_in_parent_section(self):
        doc = _doc([
            _b(BlockType.HEADING, "My Poem Title", level=1),
            _b(BlockType.STANZA, "Roses are red"),
        ])
        chunks = chunk_stanza_aware(doc)
        assert len(chunks) >= 1
        assert chunks[0].parent_section == "My Poem Title"


class TestStanzaEdgeCases:
    """Edge cases."""

    def test_empty_document(self):
        doc = _doc([])
        assert chunk_stanza_aware(doc) == []

    def test_no_stanzas(self):
        doc = _doc([
            _b(BlockType.PARAGRAPH, "Just prose."),
        ])
        chunks = chunk_stanza_aware(doc)
        # Paragraph handled as non-stanza content
        assert len(chunks) >= 1

    def test_strategy_name(self):
        doc = _doc([
            _b(BlockType.STANZA, "A line of verse"),
        ])
        chunks = chunk_stanza_aware(doc)
        assert chunks[0].provenance["chunking_strategy"] == "stanza_aware"

    def test_returns_rich_chunks(self):
        doc = _doc([
            _b(BlockType.STANZA, "Verse line here"),
        ])
        chunks = chunk_stanza_aware(doc)
        for c in chunks:
            assert isinstance(c, RichChunk)

    def test_boilerplate_excluded(self):
        doc = _doc([
            _b(BlockType.STANZA, "Real verse"),
            Block(
                block_id="bp", block_type=BlockType.PARAGRAPH,
                text="Copyright notice", properties={"is_boilerplate": True},
            ),
        ])
        chunks = chunk_stanza_aware(doc)
        all_text = " ".join(c.content for c in chunks)
        assert "Copyright" not in all_text
