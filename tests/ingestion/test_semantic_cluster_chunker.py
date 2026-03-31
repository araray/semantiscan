# tests/ingestion/test_semantic_cluster_chunker.py
"""
Tests for semantiscan.ingestion.chunking.semantic_cluster.

Covers (V-XVII-15):
    - Paragraph-based fallback (no embedding model)
    - Mocked embedding model for topic boundary detection
    - Heading as hard boundary
    - Empty document / single sentence
    - Strategy name and provenance
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from semantiscan.ingestion.chunking.base import ChunkBudget
from semantiscan.ingestion.chunking.semantic_cluster import (
    chunk_semantic_cluster,
    _chunk_by_paragraphs,
    _detect_topic_boundaries,
)
from semantiscan.ingestion.models import (
    Block,
    BlockType,
    DocumentFormat,
    DocumentIR,
)
from semantiscan.models.chunks import RichChunk


def _doc(blocks: list[Block]) -> DocumentIR:
    return DocumentIR(
        doc_id="test-cluster",
        source_path="/test/novel.epub",
        format=DocumentFormat.EPUB,
        content_hash="novel12345ab",
        blocks=blocks,
    )


def _b(bt: BlockType, text: str, level: int = 0, bid: str = "") -> Block:
    return Block(block_id=bid or f"b-{id(text)}", block_type=bt, text=text, level=level)


# ── Mock embedder ────────────────────────────────────────────────────────────


class MockEmbedder:
    """Mock embedding model that returns controlled vectors."""

    def __init__(self, embeddings: list[list[float]] | None = None):
        self._embeddings = embeddings
        self._call_count = 0

    def encode(self, sentences: list[str], show_progress_bar: bool = False) -> np.ndarray:
        self._call_count += 1
        if self._embeddings:
            return np.array(self._embeddings[:len(sentences)])
        # Default: return similar vectors (high cosine similarity)
        dim = 16
        base = np.random.RandomState(42).randn(dim)
        return np.array([base + np.random.RandomState(i).randn(dim) * 0.1 for i in range(len(sentences))])


class MockEmbedderWithShift:
    """Mock embedder that creates a topic shift at a specific index."""

    def __init__(self, shift_at: int = 3, n_dims: int = 16):
        self.shift_at = shift_at
        self.n_dims = n_dims

    def encode(self, sentences: list[str], show_progress_bar: bool = False) -> np.ndarray:
        vecs = []
        for i in range(len(sentences)):
            if i < self.shift_at:
                # Topic A: clustered around [1, 0, 0, ...]
                v = np.zeros(self.n_dims)
                v[0] = 1.0
                v[1] = 0.1 * i
            else:
                # Topic B: clustered around [0, 1, 0, ...]
                v = np.zeros(self.n_dims)
                v[0] = 0.0
                v[1] = 1.0
                v[2] = 0.1 * (i - self.shift_at)
            vecs.append(v)
        return np.array(vecs)


# =============================================================================
# PARAGRAPH FALLBACK (no embedding model)
# =============================================================================


class TestParagraphFallback:
    """Chunking without embedding model."""

    def test_fallback_when_no_embedder(self):
        doc = _doc([
            _b(BlockType.HEADING, "Chapter 1", level=1),
            _b(BlockType.PARAGRAPH, "First paragraph of the chapter with text. " * 5),
            _b(BlockType.PARAGRAPH, "Second paragraph with different content. " * 5),
        ])
        chunks = chunk_semantic_cluster(doc, embedder=None)
        assert len(chunks) >= 1
        assert all(isinstance(c, RichChunk) for c in chunks)

    def test_fallback_respects_headings(self):
        doc = _doc([
            _b(BlockType.HEADING, "Ch 1", level=1),
            _b(BlockType.PARAGRAPH, "Content one with enough words for a chunk. " * 5),
            _b(BlockType.HEADING, "Ch 2", level=1),
            _b(BlockType.PARAGRAPH, "Content two with enough words for a chunk. " * 5),
        ])
        budget = ChunkBudget(min_tokens=10)
        chunks = _chunk_by_paragraphs(doc, budget)
        assert len(chunks) >= 2

    def test_fallback_strategy_name(self):
        doc = _doc([_b(BlockType.PARAGRAPH, "Some text here.")])
        chunks = chunk_semantic_cluster(doc, embedder=None)
        assert chunks[0].provenance["chunking_strategy"] == "semantic_cluster"


# =============================================================================
# TOPIC BOUNDARY DETECTION (mocked embedder)
# =============================================================================


class TestTopicBoundaryDetection:
    """Embedding-based topic shift detection."""

    def test_no_boundaries_for_short_text(self):
        sentences = ["One.", "Two."]
        embedder = MockEmbedder()
        boundaries = _detect_topic_boundaries(sentences, embedder)
        assert boundaries == []

    def test_detects_topic_shift(self):
        sentences = [
            "The cat sat on the mat.",
            "The cat slept peacefully.",
            "The cat purred softly.",
            "The stock market crashed today.",
            "Investors lost billions.",
            "The economy is in recession.",
        ]
        embedder = MockEmbedderWithShift(shift_at=3)
        boundaries = _detect_topic_boundaries(sentences, embedder)
        # Should detect boundary around index 3
        assert len(boundaries) >= 1
        assert any(2 <= b <= 4 for b in boundaries)

    def test_similar_sentences_no_boundary(self):
        sentences = [f"Sentence {i} about cats." for i in range(5)]
        embedder = MockEmbedder()  # Default returns similar vectors
        boundaries = _detect_topic_boundaries(sentences, embedder)
        # Similar sentences → few or no boundaries
        assert len(boundaries) <= 2


# =============================================================================
# FULL SEMANTIC CLUSTER CHUNKING (mocked embedder)
# =============================================================================


class TestSemanticClusterChunking:
    """End-to-end semantic cluster chunking with mocked embedder."""

    def test_basic_clustering(self):
        doc = _doc([
            _b(BlockType.PARAGRAPH, "The weather is nice today. The sun shines bright. Clear blue skies."),
            _b(BlockType.PARAGRAPH, "The economy is struggling. Stock markets dropped sharply."),
        ])
        chunks = chunk_semantic_cluster(doc, embedder=MockEmbedder())
        assert len(chunks) >= 1
        assert all(isinstance(c, RichChunk) for c in chunks)

    def test_headings_as_hard_boundaries(self):
        doc = _doc([
            _b(BlockType.HEADING, "Topic A", level=1),
            _b(BlockType.PARAGRAPH, "Content about topic A which is fairly long. " * 5),
            _b(BlockType.HEADING, "Topic B", level=1),
            _b(BlockType.PARAGRAPH, "Content about topic B which is fairly long. " * 5),
        ])
        budget = ChunkBudget(min_tokens=10)
        chunks = chunk_semantic_cluster(doc, budget=budget, embedder=MockEmbedder())
        # Headings should create separate chunks for A and B
        assert len(chunks) >= 2

    def test_empty_document(self):
        doc = _doc([])
        chunks = chunk_semantic_cluster(doc, embedder=MockEmbedder())
        assert chunks == []

    def test_boilerplate_excluded(self):
        doc = _doc([
            _b(BlockType.PARAGRAPH, "Real content here."),
            Block(
                block_id="bp", block_type=BlockType.PARAGRAPH,
                text="Boilerplate", properties={"is_boilerplate": True},
            ),
        ])
        chunks = chunk_semantic_cluster(doc, embedder=MockEmbedder())
        all_text = " ".join(c.content for c in chunks)
        assert "Boilerplate" not in all_text

    def test_budget_respected(self):
        doc = _doc([
            _b(BlockType.PARAGRAPH, "Sentence one. " * 50),
            _b(BlockType.PARAGRAPH, "Sentence two. " * 50),
        ])
        budget = ChunkBudget(max_tokens=50, min_tokens=10)
        chunks = chunk_semantic_cluster(doc, budget=budget, embedder=MockEmbedder())
        # Should produce multiple chunks since text exceeds budget
        assert len(chunks) >= 2
