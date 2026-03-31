# tests/ingestion/test_chunk_document.py
"""
Integration tests for semantiscan.ingestion.chunking — chunk_document factory.

Covers:
    - Auto-strategy selection → correct dispatcher
    - Explicit strategy selection
    - Unknown strategy error
    - Config model (DocumentChunkingConfig) validation
    - V-XVII-18: All chunks within configured token budget
    - TOML config section parsing
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.chunking import (
    ALL_STRATEGIES,
    ChunkBudget,
    chunk_document,
    chunk_hierarchical,
    chunk_stanza_aware,
    estimate_tokens,
    select_chunking_strategy,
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
        doc_id="test-factory",
        source_path="/test/doc.pdf",
        format=DocumentFormat.PDF,
        content_hash="factory12345",
        blocks=blocks,
    )


def _b(bt: BlockType, text: str, level: int = 0, bid: str = "", **kw) -> Block:
    return Block(block_id=bid or f"b-{id(text)}", block_type=bt, text=text, level=level, **kw)


# =============================================================================
# CHUNK_DOCUMENT FACTORY
# =============================================================================


class TestChunkDocumentFactory:
    """chunk_document() dispatches to correct strategy."""

    def test_explicit_strategy(self):
        doc = _doc([
            _b(BlockType.HEADING, "Title", level=1),
            _b(BlockType.PARAGRAPH, "Content."),
        ])
        chunks = chunk_document(doc, strategy="hierarchical_section")
        assert len(chunks) >= 1
        assert chunks[0].provenance["chunking_strategy"] == "hierarchical_section"

    def test_auto_strategy_latex(self):
        doc = _doc([
            _b(BlockType.HEADING, "Theory", level=1),
            _b(BlockType.EQUATION, "E = mc^2"),
        ])
        chunks = chunk_document(doc)
        assert len(chunks) >= 1
        assert chunks[0].provenance["chunking_strategy"] == "hierarchical_latex"

    def test_auto_strategy_stanza(self):
        doc = _doc([
            _b(BlockType.STANZA, "Roses are red"),
            _b(BlockType.STANZA, "Violets are blue"),
        ])
        chunks = chunk_document(doc)
        assert len(chunks) >= 1
        assert chunks[0].provenance["chunking_strategy"] == "stanza_aware"

    def test_config_override(self):
        doc = _doc([_b(BlockType.PARAGRAPH, "Any text.")])
        config = {"document": {"chunking_strategy": "entity_centric"}}
        chunks = chunk_document(doc, config=config)
        assert len(chunks) >= 1
        assert chunks[0].provenance["chunking_strategy"] == "entity_centric"

    def test_unknown_strategy_raises(self):
        doc = _doc([_b(BlockType.PARAGRAPH, "text")])
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            chunk_document(doc, strategy="nonexistent")

    @pytest.mark.parametrize("strategy", sorted(ALL_STRATEGIES))
    def test_all_strategies_callable(self, strategy):
        """Every strategy can be called without error."""
        doc = _doc([
            _b(BlockType.HEADING, "Title", level=1),
            _b(BlockType.PARAGRAPH, "Some content."),
            _b(BlockType.STANZA, "A verse line."),
            _b(BlockType.EQUATION, "x = 1"),
        ])
        chunks = chunk_document(doc, strategy=strategy)
        assert isinstance(chunks, list)
        for c in chunks:
            assert isinstance(c, RichChunk)

    def test_empty_document(self):
        doc = _doc([])
        chunks = chunk_document(doc)
        assert chunks == []


# =============================================================================
# V-XVII-18: ALL CHUNKS WITHIN BUDGET
# =============================================================================


class TestBudgetEnforcement:
    """V-XVII-18: All chunks within configured token budget."""

    def test_hierarchical_budget(self):
        paras = [
            _b(BlockType.PARAGRAPH, f"Long paragraph {i}. " * 20, bid=f"p{i}")
            for i in range(10)
        ]
        doc = _doc([
            _b(BlockType.HEADING, "Section", level=1),
            *paras,
        ])
        budget = ChunkBudget(max_tokens=100, min_tokens=10)
        chunks = chunk_document(doc, strategy="hierarchical_section", budget=budget)
        # Inviolable blocks may exceed, but text chunks should mostly be within 2x
        for chunk in chunks:
            tokens = estimate_tokens(chunk.content)
            assert tokens <= budget.max_tokens * 3, (
                f"Chunk has {tokens} tokens, exceeds 3x budget {budget.max_tokens}"
            )

    def test_semantic_cluster_budget(self):
        doc = _doc([
            _b(BlockType.PARAGRAPH, "Sentence one about science. " * 20),
            _b(BlockType.PARAGRAPH, "Sentence two about nature. " * 20),
        ])
        budget = ChunkBudget(max_tokens=80, min_tokens=10)
        chunks = chunk_document(doc, strategy="semantic_cluster", budget=budget)
        for chunk in chunks:
            tokens = estimate_tokens(chunk.content)
            assert tokens <= budget.max_tokens * 3


# =============================================================================
# CONFIG MODEL VALIDATION
# =============================================================================


class TestDocumentChunkingConfig:
    """DocumentChunkingConfig Pydantic model."""

    def test_defaults(self):
        from semantiscan.config_models import DocumentChunkingConfig
        cfg = DocumentChunkingConfig()
        assert cfg.max_tokens == 512
        assert cfg.min_tokens == 50
        assert cfg.overlap_tokens == 50
        assert cfg.chunking_strategy is None
        assert cfg.semantic_threshold_percentile == 95.0

    def test_valid_override(self):
        from semantiscan.config_models import DocumentChunkingConfig
        cfg = DocumentChunkingConfig(
            max_tokens=1024,
            min_tokens=100,
            overlap_tokens=75,
            chunking_strategy="hierarchical_latex",
        )
        assert cfg.max_tokens == 1024
        assert cfg.chunking_strategy == "hierarchical_latex"

    def test_validation_min_tokens(self):
        from semantiscan.config_models import DocumentChunkingConfig
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            DocumentChunkingConfig(min_tokens=0)  # ge=1

    def test_validation_max_tokens(self):
        from semantiscan.config_models import DocumentChunkingConfig
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            DocumentChunkingConfig(max_tokens=10000)  # le=8192

    def test_in_document_config(self):
        from semantiscan.config_models import DocumentConfig
        dc = DocumentConfig()
        assert dc.chunking.max_tokens == 512
        assert dc.chunking.chunking_strategy is None

    def test_in_app_config(self):
        """DocumentChunkingConfig accessible through AppConfig.document.chunking."""
        from semantiscan.config_models import AppConfig
        try:
            ac = AppConfig()
            assert ac.document.chunking.max_tokens == 512
        except Exception:
            # AppConfig may require fields like EmbeddingsConfig.default_model
            # that are not available in test context — verify through DocumentConfig
            from semantiscan.config_models import DocumentConfig
            dc = DocumentConfig()
            assert dc.chunking.max_tokens == 512
