# semantiscan/ingestion/chunking/entity_centric.py
"""
Entity-centric contextual chunking strategy.

Designed for medical, chemistry, and pharma domains where critical
entities (drug names, dosages, compound formulas, safety warnings)
must never be separated from their explanatory context.

The approach:

1. Chunk at heading/paragraph boundaries (like hierarchical_section).
2. Run entity extraction to identify critical data points.
3. Ensure each chunk that references a critical entity also contains
   sufficient context for the entity to be understood.
4. Append extracted entities to chunk metadata for metadata-based
   filtering at retrieval time.

**Graceful degradation:** Entity extraction uses regex-based patterns
by default (no external NER model required).  If no entities are found,
the strategy behaves identically to ``hierarchical_section``.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.2.4

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
import re
from typing import Any

from semantiscan.ingestion.models import Block, BlockType, DocumentIR
from semantiscan.ingestion.normalize import NormalizationResult
from semantiscan.models.chunks import ContentType, RichChunk

from .base import (
    ChunkBudget,
    build_heading_path,
    create_rich_chunk,
    estimate_tokens,
    merge_small_chunks,
    sub_chunk_text,
)

logger = logging.getLogger(__name__)


# =============================================================================
# ENTITY EXTRACTION — regex-based (zero-dependency)
# =============================================================================

# Chemical formulas: e.g., H2O, C6H12O6, NaCl, Ca(OH)2
_CHEMICAL_FORMULA_RE = re.compile(
    r"\b[A-Z][a-z]?(?:\d+)?(?:\([A-Z][a-z]?\w*\)\d*)*(?:[A-Z][a-z]?(?:\d+)?)+\b"
)

# Drug names / capitalized multi-word compounds:
# e.g., "Acetaminophen", "Sodium Chloride", "5-Fluorouracil"
_DRUG_NAME_RE = re.compile(
    r"\b(?:\d+-)?[A-Z][a-z]{3,}(?:(?:\s|-)[A-Z]?[a-z]{2,})*\b"
)

# Dosage patterns: e.g., "500 mg", "10 mL", "2.5 g/kg", "100 μg"
_DOSAGE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|g|kg|mL|L|μg|mcg|IU|mmol|mol|cc|units?)"
    r"(?:\s*/\s*(?:kg|mL|L|day|hr|min|dose))?\b",
    re.IGNORECASE,
)

# Gene names: e.g., BRCA1, TP53, HER2, EGFR
_GENE_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,6}\d?\b")

# SMILES strings: sequences with typical SMILES characters
_SMILES_RE = re.compile(r"\b[A-Za-z0-9@+\-\[\]\(\)=#/\\]{10,}\b")

# Safety keywords
_SAFETY_KEYWORDS = frozenset({
    "contraindication", "contraindicated", "warning", "caution",
    "adverse", "toxicity", "toxic", "lethal", "overdose",
    "black box", "boxed warning", "pregnancy category",
    "do not use", "fatal", "hazardous", "carcinogen",
    "teratogenic", "hepatotoxic", "nephrotoxic", "neurotoxic",
})

# CAS numbers: e.g., 50-78-2
_CAS_RE = re.compile(r"\b\d{2,7}-\d{2}-\d\b")


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract domain-specific entities from text using regex patterns.

    Identifies chemical formulas, drug names, dosages, gene names,
    CAS numbers, and safety warnings.

    Args:
        text: The text to scan.

    Returns:
        Dict mapping entity type to list of unique extracted values.
    """
    entities: dict[str, list[str]] = {}

    # Chemical formulas (filter too-short matches and common words)
    formulas = set(_CHEMICAL_FORMULA_RE.findall(text))
    formulas = {f for f in formulas if len(f) >= 3 and not f.isalpha()}
    if formulas:
        entities["chemical_formula"] = sorted(formulas)

    # Dosages
    dosages = set(_DOSAGE_RE.findall(text))
    if dosages:
        entities["dosage"] = sorted(dosages)

    # CAS numbers
    cas_numbers = set(_CAS_RE.findall(text))
    if cas_numbers:
        entities["cas_number"] = sorted(cas_numbers)

    # Safety keywords
    text_lower = text.lower()
    safety_hits = [kw for kw in _SAFETY_KEYWORDS if kw in text_lower]
    if safety_hits:
        entities["safety_warning"] = sorted(safety_hits)

    # Gene names (filter common short words and noise)
    genes = set(_GENE_RE.findall(text))
    # Filter out very common abbreviations that aren't genes
    _common_abbrevs = {"THE", "AND", "FOR", "NOT", "BUT", "ALL", "ANY",
                       "CAN", "HAS", "HER", "HIS", "HOW", "ITS", "MAY",
                       "NEW", "NOW", "OLD", "OUR", "OUT", "OWN", "SAY",
                       "SHE", "TOO", "USE", "DNA", "RNA", "ATP", "PDF",
                       "URL", "API", "HIV", "WHO", "USA", "FDA"}
    genes = {g for g in genes if g not in _common_abbrevs and len(g) >= 3}
    if genes:
        entities["gene"] = sorted(genes)

    return entities


def _has_critical_entity(text: str) -> bool:
    """Quick check whether *text* contains any critical entity."""
    entities = extract_entities(text)
    return bool(entities)


# =============================================================================
# CONTEXT WINDOW ENFORCEMENT
# =============================================================================


def _ensure_entity_context(
    chunk_text: str,
    prev_chunk_text: str | None,
    entities: dict[str, list[str]],
    budget: ChunkBudget,
) -> str:
    """Ensure entities in a chunk have sufficient surrounding context.

    If the chunk starts or ends mid-sentence near an entity mention,
    pulls in context from the previous chunk (overlap) to provide
    the entity's explanatory context.

    Args:
        chunk_text: Current chunk text.
        prev_chunk_text: Previous chunk's text (for overlap context).
        entities: Entities found in this chunk.
        budget: Token budget.

    Returns:
        Possibly extended chunk text with entity context.
    """
    if not entities or not prev_chunk_text:
        return chunk_text

    # Check if any entity appears in the first 100 chars of the chunk
    # without proper context (sentence start)
    first_100 = chunk_text[:100].lower()
    entity_at_start = False
    for entity_list in entities.values():
        for entity in entity_list:
            if entity.lower() in first_100:
                entity_at_start = True
                break
        if entity_at_start:
            break

    if not entity_at_start:
        return chunk_text

    # Pull the last sentence from previous chunk as context
    prev_sentences = prev_chunk_text.rstrip().rsplit(". ", 1)
    if len(prev_sentences) >= 2:
        context = prev_sentences[-1].strip()
        if context and not context.endswith("."):
            context += "."
        candidate = context + " " + chunk_text
        if not budget.exceeds(candidate):
            return candidate

    return chunk_text


# =============================================================================
# PUBLIC API
# =============================================================================


def chunk_entity_centric(
    doc_ir: DocumentIR,
    norm_result: NormalizationResult | None = None,
    *,
    budget: ChunkBudget | None = None,
) -> list[RichChunk]:
    """Chunk a document using entity-centric contextual strategy.

    Designed for medical/chemistry/pharma documents.  Chunks at
    heading/paragraph boundaries while ensuring critical entities
    (drug names, dosages, formulas, safety warnings) are never
    separated from their explanatory context.

    Entities are appended to chunk metadata for metadata-filtered
    retrieval at query time.

    Args:
        doc_ir: The document's intermediate representation.
        norm_result: Optional normalization result.
        budget: Chunk budget constraints.

    Returns:
        List of :class:`RichChunk` with entity metadata.
    """
    budget = budget or ChunkBudget()

    all_blocks = doc_ir.all_blocks()
    if not all_blocks:
        return []

    # ── Phase 1: Section segmentation ────────────────────────────
    # Group blocks by heading sections (like hierarchical_section)
    sections: list[tuple[str | None, list[Block]]] = []
    current_heading: str | None = None
    current_blocks: list[Block] = []
    flat_blocks = all_blocks

    for i, block in enumerate(flat_blocks):
        if block.block_type in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER):
            continue
        if block.properties.get("is_boilerplate"):
            continue

        if block.block_type == BlockType.HEADING:
            if current_blocks:
                sections.append((current_heading, current_blocks))
            current_heading = build_heading_path(flat_blocks, i) or block.text
            current_blocks = []
        else:
            if block.text and block.text.strip():
                current_blocks.append(block)

    if current_blocks:
        sections.append((current_heading, current_blocks))

    # ── Phase 2: Chunk with entity awareness ─────────────────────
    chunks: list[RichChunk] = []
    ordinal = 0
    prev_chunk_text: str | None = None

    for heading, section_blocks in sections:
        current_parts: list[str] = []
        current_ids: list[str] = []
        current_text = ""

        for block in section_blocks:
            text = block.text.strip()
            candidate = (current_text + "\n\n" + text).strip() if current_text else text

            if budget.exceeds(candidate) and current_text:
                # Emit current accumulation
                entities = extract_entities(current_text)
                final_text = _ensure_entity_context(
                    current_text, prev_chunk_text, entities, budget
                )
                chunk = create_rich_chunk(
                    text=final_text,
                    doc_ir=doc_ir,
                    ordinal=ordinal,
                    parent_section=heading,
                    block_ids=current_ids[:],
                    strategy_name="entity_centric",
                    extra_provenance=(
                        {"entities": entities} if entities else None
                    ),
                )
                chunks.append(chunk)
                prev_chunk_text = current_text
                ordinal += 1

                # Sub-chunk if text itself exceeds budget
                if budget.exceeds(text):
                    sub_texts = sub_chunk_text(text, budget)
                    for sub in sub_texts:
                        sub_entities = extract_entities(sub)
                        chunks.append(create_rich_chunk(
                            text=sub,
                            doc_ir=doc_ir,
                            ordinal=ordinal,
                            parent_section=heading,
                            block_ids=[block.block_id],
                            strategy_name="entity_centric",
                            extra_provenance=(
                                {"entities": sub_entities} if sub_entities else None
                            ),
                        ))
                        ordinal += 1
                    current_parts = []
                    current_ids = []
                    current_text = ""
                else:
                    current_parts = [text]
                    current_ids = [block.block_id]
                    current_text = text
            else:
                current_parts.append(text)
                current_ids.append(block.block_id)
                current_text = candidate

        # Emit section remainder
        if current_text:
            entities = extract_entities(current_text)
            final_text = _ensure_entity_context(
                current_text, prev_chunk_text, entities, budget
            )
            chunk = create_rich_chunk(
                text=final_text,
                doc_ir=doc_ir,
                ordinal=ordinal,
                parent_section=heading,
                block_ids=current_ids,
                strategy_name="entity_centric",
                extra_provenance=(
                    {"entities": entities} if entities else None
                ),
            )
            chunks.append(chunk)
            prev_chunk_text = current_text
            ordinal += 1

    # Merge small chunks
    chunks = merge_small_chunks(chunks, budget)

    # Count entities across all chunks
    total_entities = sum(
        len(v)
        for c in chunks
        if c.provenance.get("entities")
        for v in c.provenance["entities"].values()
    )

    logger.info(
        "entity_centric: %d sections → %d chunks, %d entities for doc %s",
        len(sections),
        len(chunks),
        total_entities,
        doc_ir.doc_id,
    )

    return chunks
