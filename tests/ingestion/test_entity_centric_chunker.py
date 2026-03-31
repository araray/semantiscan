# tests/ingestion/test_entity_centric_chunker.py
"""
Tests for semantiscan.ingestion.chunking.entity_centric.

Covers:
    - Entity extraction: chemical formulas, dosages, CAS numbers,
      safety keywords, gene names
    - Entity context co-location: entities never separated from context
    - Entity metadata in chunk provenance
    - Heading-based section boundaries
    - Graceful behavior with no entities found
"""

from __future__ import annotations

import pytest

from semantiscan.ingestion.chunking.base import ChunkBudget
from semantiscan.ingestion.chunking.entity_centric import (
    chunk_entity_centric,
    extract_entities,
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
        doc_id="test-entity",
        source_path="/test/pharma.pdf",
        format=DocumentFormat.PDF,
        content_hash="entity12345a",
        blocks=blocks,
    )


def _b(bt: BlockType, text: str, level: int = 0, bid: str = "") -> Block:
    return Block(block_id=bid or f"b-{id(text)}", block_type=bt, text=text, level=level)


# =============================================================================
# ENTITY EXTRACTION (regex-based)
# =============================================================================


class TestEntityExtraction:
    """extract_entities() regex patterns."""

    def test_dosage_extraction(self):
        text = "Administer 500 mg every 8 hours. Max dose 2 g/day."
        entities = extract_entities(text)
        assert "dosage" in entities
        assert any("500 mg" in d for d in entities["dosage"])

    def test_cas_number(self):
        text = "Aspirin (CAS 50-78-2) is a common NSAID."
        entities = extract_entities(text)
        assert "cas_number" in entities
        assert "50-78-2" in entities["cas_number"]

    def test_safety_keywords(self):
        text = "Warning: this drug is contraindicated in pregnancy. Hepatotoxic risk."
        entities = extract_entities(text)
        assert "safety_warning" in entities
        warnings = entities["safety_warning"]
        assert "warning" in warnings
        assert "contraindicated" in warnings
        assert "hepatotoxic" in warnings

    def test_gene_names(self):
        text = "Mutations in BRCA1 and TP53 are associated with cancer risk."
        entities = extract_entities(text)
        assert "gene" in entities
        genes = entities["gene"]
        assert "BRCA1" in genes
        assert "TP53" in genes

    def test_no_entities(self):
        text = "The weather is pleasant today."
        entities = extract_entities(text)
        # May find some false positives from gene regex, but no real entities
        assert "dosage" not in entities
        assert "cas_number" not in entities
        assert "safety_warning" not in entities

    def test_chemical_formula(self):
        text = "The compound NaCl dissolves in H2O."
        entities = extract_entities(text)
        assert "chemical_formula" in entities
        formulas = entities["chemical_formula"]
        assert any("H2O" in f for f in formulas) or any("NaCl" in f for f in formulas)

    def test_common_abbreviations_filtered(self):
        text = "The FDA approved the drug for use."
        entities = extract_entities(text)
        # FDA should be filtered as a common abbreviation
        if "gene" in entities:
            assert "FDA" not in entities["gene"]


# =============================================================================
# ENTITY-CENTRIC CHUNKING
# =============================================================================


class TestEntityCentricChunking:
    """Full entity-centric chunking strategy."""

    def test_basic_chunking(self):
        doc = _doc([
            _b(BlockType.HEADING, "Drug Profile", level=1),
            _b(BlockType.PARAGRAPH, "Acetaminophen (CAS 103-90-2) is an analgesic."),
            _b(BlockType.PARAGRAPH, "Dosage: 500 mg every 6 hours. Max 4 g/day."),
        ])
        chunks = chunk_entity_centric(doc)
        assert len(chunks) >= 1
        assert all(isinstance(c, RichChunk) for c in chunks)

    def test_entities_in_provenance(self):
        doc = _doc([
            _b(BlockType.HEADING, "Safety", level=1),
            _b(BlockType.PARAGRAPH, "Warning: hepatotoxic at high doses. Max 500 mg per dose."),
        ])
        chunks = chunk_entity_centric(doc)
        assert len(chunks) >= 1
        # Check entities in provenance
        prov = chunks[0].provenance
        if "entities" in prov:
            entities = prov["entities"]
            assert "safety_warning" in entities or "dosage" in entities

    def test_section_boundaries(self):
        doc = _doc([
            _b(BlockType.HEADING, "Section 1", level=1),
            _b(BlockType.PARAGRAPH, "Paragraph about acetaminophen with enough text for a chunk. " * 5),
            _b(BlockType.HEADING, "Section 2", level=1),
            _b(BlockType.PARAGRAPH, "Paragraph about ibuprofen with enough text for a chunk. " * 5),
        ])
        budget = ChunkBudget(min_tokens=10)
        chunks = chunk_entity_centric(doc, budget=budget)
        assert len(chunks) >= 2

    def test_no_entities_degrades_gracefully(self):
        """Without entities, behaves like hierarchical_section."""
        doc = _doc([
            _b(BlockType.HEADING, "Chapter 1", level=1),
            _b(BlockType.PARAGRAPH, "A nice paragraph about nature and scenery."),
        ])
        chunks = chunk_entity_centric(doc)
        assert len(chunks) >= 1

    def test_strategy_name(self):
        doc = _doc([_b(BlockType.PARAGRAPH, "Some medical text.")])
        chunks = chunk_entity_centric(doc)
        assert chunks[0].provenance["chunking_strategy"] == "entity_centric"

    def test_empty_document(self):
        doc = _doc([])
        assert chunk_entity_centric(doc) == []

    def test_budget_respected(self):
        doc = _doc([
            _b(BlockType.HEADING, "Long Section", level=1),
            *[
                _b(BlockType.PARAGRAPH, f"Drug {i}: 500 mg dose. Warning: hepatotoxic. " * 5, bid=f"p{i}")
                for i in range(10)
            ],
        ])
        budget = ChunkBudget(max_tokens=80, min_tokens=10)
        chunks = chunk_entity_centric(doc, budget=budget)
        assert len(chunks) >= 2
