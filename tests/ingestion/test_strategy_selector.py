# tests/ingestion/test_strategy_selector.py
"""
Tests for semantiscan.ingestion.chunking.strategy_selector.

Covers:
    - Explicit config override (priority 1)
    - Collection-name keyword hints (priority 2)
    - Structural heuristics from DocumentIR (priority 3)
    - Edge cases: empty doc, unknown override, mixed signals
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.chunking.strategy_selector import (
    ALL_STRATEGIES,
    STRATEGY_ENTITY_CENTRIC,
    STRATEGY_HIERARCHICAL_LATEX,
    STRATEGY_HIERARCHICAL_SECTION,
    STRATEGY_JOINT_CONTEXT,
    STRATEGY_SEMANTIC_CLUSTER,
    STRATEGY_STANZA_AWARE,
    select_chunking_strategy,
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


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_doc(
    blocks: list[Block] | None = None,
    assets: list[Asset] | None = None,
) -> DocumentIR:
    return DocumentIR(
        doc_id="test-001",
        source_path="/test/doc.pdf",
        format=DocumentFormat.PDF,
        content_hash="abc123",
        blocks=blocks or [],
        assets=assets or [],
    )


def _block(bt: BlockType, text: str = "text", level: int = 0, bid: str = "b", asset_refs: list[str] | None = None) -> Block:
    return Block(block_id=bid, block_type=bt, text=text, level=level, asset_refs=asset_refs or [])


# =============================================================================
# EXPLICIT CONFIG OVERRIDE
# =============================================================================


class TestExplicitOverride:
    """Priority 1: Explicit config override."""

    @pytest.mark.parametrize("strategy", sorted(ALL_STRATEGIES))
    def test_explicit_override_all_strategies(self, strategy):
        doc = _make_doc()
        config = {"document": {"chunking_strategy": strategy}}
        assert select_chunking_strategy(doc, config) == strategy

    def test_unknown_override_falls_through(self):
        doc = _make_doc(blocks=[
            _block(BlockType.PARAGRAPH, "some text"),
        ])
        config = {"document": {"chunking_strategy": "nonexistent_strategy"}}
        # Falls through to structural heuristic (semantic_cluster for paragraphs only)
        result = select_chunking_strategy(doc, config)
        assert result in ALL_STRATEGIES

    def test_empty_override_ignored(self):
        doc = _make_doc(blocks=[
            _block(BlockType.HEADING, "Title", level=1),
            _block(BlockType.PARAGRAPH, "text"),
        ])
        config = {"document": {"chunking_strategy": ""}}
        # Empty string ignored → falls through
        result = select_chunking_strategy(doc, config)
        assert result == STRATEGY_HIERARCHICAL_SECTION


# =============================================================================
# COLLECTION-NAME HINTS
# =============================================================================


class TestCollectionHints:
    """Priority 2: Collection-name keyword matching."""

    @pytest.mark.parametrize("name,expected", [
        ("my-novel-collection", STRATEGY_SEMANTIC_CLUSTER),
        ("english-literature", STRATEGY_SEMANTIC_CLUSTER),
        ("scifi-fiction", STRATEGY_SEMANTIC_CLUSTER),
        ("poetry-anthology", STRATEGY_STANZA_AWARE),
        ("haiku-poems", STRATEGY_STANZA_AWARE),
        ("verse-collection", STRATEGY_STANZA_AWARE),
        ("arxiv-papers", STRATEGY_HIERARCHICAL_LATEX),
        ("math-textbook", STRATEGY_HIERARCHICAL_LATEX),
        ("physics-notes", STRATEGY_HIERARCHICAL_LATEX),
        ("science-papers", STRATEGY_HIERARCHICAL_LATEX),
        ("medical-records", STRATEGY_ENTITY_CENTRIC),
        ("chemistry-handbook", STRATEGY_ENTITY_CENTRIC),
        ("pharma-docs", STRATEGY_ENTITY_CENTRIC),
    ])
    def test_collection_hint(self, name, expected):
        doc = _make_doc()
        config = {"collection": name}
        assert select_chunking_strategy(doc, config) == expected

    def test_collection_case_insensitive(self):
        doc = _make_doc()
        config = {"collection": "ArXiv-Papers"}
        assert select_chunking_strategy(doc, config) == STRATEGY_HIERARCHICAL_LATEX

    def test_no_collection_name(self):
        doc = _make_doc(blocks=[_block(BlockType.PARAGRAPH)])
        config = {"collection": ""}
        result = select_chunking_strategy(doc, config)
        assert result == STRATEGY_SEMANTIC_CLUSTER


# =============================================================================
# STRUCTURAL HEURISTICS
# =============================================================================


class TestStructuralHeuristics:
    """Priority 3: Auto-detection from DocumentIR block types."""

    def test_stanzas_detected(self):
        doc = _make_doc(blocks=[
            _block(BlockType.HEADING, "Poem", level=1),
            _block(BlockType.STANZA, "Roses are red"),
            _block(BlockType.STANZA, "Violets are blue"),
        ])
        assert select_chunking_strategy(doc) == STRATEGY_STANZA_AWARE

    def test_equations_plus_headings(self):
        doc = _make_doc(blocks=[
            _block(BlockType.HEADING, "Theory", level=1),
            _block(BlockType.EQUATION, "E = mc^2"),
            _block(BlockType.PARAGRAPH, "explanation"),
        ])
        assert select_chunking_strategy(doc) == STRATEGY_HIERARCHICAL_LATEX

    def test_headings_only(self):
        doc = _make_doc(blocks=[
            _block(BlockType.HEADING, "Chapter 1", level=1),
            _block(BlockType.PARAGRAPH, "text"),
            _block(BlockType.HEADING, "Chapter 2", level=1),
            _block(BlockType.PARAGRAPH, "more text"),
        ])
        assert select_chunking_strategy(doc) == STRATEGY_HIERARCHICAL_SECTION

    def test_plain_paragraphs(self):
        doc = _make_doc(blocks=[
            _block(BlockType.PARAGRAPH, "text 1"),
            _block(BlockType.PARAGRAPH, "text 2"),
        ])
        assert select_chunking_strategy(doc) == STRATEGY_SEMANTIC_CLUSTER

    def test_empty_document(self):
        doc = _make_doc()
        assert select_chunking_strategy(doc) == STRATEGY_SEMANTIC_CLUSTER

    def test_stanza_beats_equation(self):
        """Stanza detection has higher priority than equation detection."""
        doc = _make_doc(blocks=[
            _block(BlockType.HEADING, "Title", level=1),
            _block(BlockType.STANZA, "verse line"),
            _block(BlockType.EQUATION, "x = y"),
        ])
        assert select_chunking_strategy(doc) == STRATEGY_STANZA_AWARE

    def test_joint_context_from_figure_density(self):
        """High figure-reference density triggers joint_context."""
        # 3 paragraphs with asset refs, 3 without = 50% → above 20% threshold
        paragraphs = []
        for i in range(6):
            refs = [f"asset-{i}"] if i < 3 else []
            paragraphs.append(
                _block(BlockType.PARAGRAPH, f"text {i}", bid=f"p{i}", asset_refs=refs)
            )
        doc = _make_doc(blocks=[
            _block(BlockType.HEADING, "Results", level=1, bid="h1"),
            *paragraphs,
        ])
        assert select_chunking_strategy(doc) == STRATEGY_JOINT_CONTEXT

    def test_no_config_provided(self):
        doc = _make_doc(blocks=[_block(BlockType.PARAGRAPH)])
        result = select_chunking_strategy(doc, None)
        assert result == STRATEGY_SEMANTIC_CLUSTER


# =============================================================================
# EDGE CASES
# =============================================================================


class TestSelectorEdgeCases:
    """Edge cases and priority interactions."""

    def test_explicit_overrides_collection(self):
        """Explicit config beats collection hint."""
        doc = _make_doc()
        config = {
            "document": {"chunking_strategy": "stanza_aware"},
            "collection": "arxiv-papers",
        }
        assert select_chunking_strategy(doc, config) == STRATEGY_STANZA_AWARE

    def test_collection_overrides_structure(self):
        """Collection hint beats structural heuristic."""
        doc = _make_doc(blocks=[
            _block(BlockType.HEADING, "Title", level=1),
            _block(BlockType.EQUATION, "y = mx + b"),
        ])
        config = {"collection": "poetry-collection"}
        assert select_chunking_strategy(doc, config) == STRATEGY_STANZA_AWARE

    def test_all_strategies_constant_set(self):
        assert len(ALL_STRATEGIES) == 6
        assert STRATEGY_HIERARCHICAL_LATEX in ALL_STRATEGIES
        assert STRATEGY_HIERARCHICAL_SECTION in ALL_STRATEGIES
        assert STRATEGY_SEMANTIC_CLUSTER in ALL_STRATEGIES
        assert STRATEGY_STANZA_AWARE in ALL_STRATEGIES
        assert STRATEGY_ENTITY_CENTRIC in ALL_STRATEGIES
        assert STRATEGY_JOINT_CONTEXT in ALL_STRATEGIES
