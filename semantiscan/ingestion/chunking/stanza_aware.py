# semantiscan/ingestion/chunking/stanza_aware.py
"""
Stanza-aware structural chunking strategy for poetry.

Preserves stanza formations, line breaks, and rhythmic visual structure.
Entire poems or complete stanzas are kept as single chunks when possible,
with higher min-chunk-size and heavy character overlap.

Separator hierarchy:

- ``\\n\\n\\n`` — poem breaks (always respected)
- ``\\n\\n`` — stanza breaks (preferred split point)
- ``\\n`` — line breaks (never used as split point within stanzas)

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.2.3

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging

from semantiscan.ingestion.models import Block, BlockType, DocumentIR
from semantiscan.ingestion.normalize import NormalizationResult
from semantiscan.models.chunks import ContentType, RichChunk

from .base import (
    ChunkBudget,
    create_rich_chunk,
    estimate_tokens,
    merge_small_chunks,
)

logger = logging.getLogger(__name__)


# ── Stanza extraction ────────────────────────────────────────────────────────


def _extract_poem_groups(
    doc_ir: DocumentIR,
) -> list[list[Block]]:
    """Group blocks into poem units.

    A poem group starts with a HEADING (poem title) or a STANZA block
    that follows a non-STANZA block (poem boundary).  Consecutive
    STANZA blocks belong to the same poem.

    Args:
        doc_ir: The document IR.

    Returns:
        List of poem groups, each a list of Blocks.
    """
    all_blocks = doc_ir.all_blocks()
    if not all_blocks:
        return []

    groups: list[list[Block]] = []
    current_group: list[Block] = []
    prev_was_stanza = False

    for block in all_blocks:
        # Skip boilerplate and page furniture
        if block.block_type in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER):
            continue
        if block.properties.get("is_boilerplate"):
            continue

        if block.block_type == BlockType.HEADING:
            # New poem — emit previous group
            if current_group:
                groups.append(current_group)
            current_group = [block]
            prev_was_stanza = False

        elif block.block_type == BlockType.STANZA:
            if not prev_was_stanza and current_group:
                # Transition from non-stanza to stanza — check if this is
                # the start of a new poem (no heading)
                # Keep in same group if heading precedes
                has_heading = any(
                    b.block_type == BlockType.HEADING for b in current_group
                )
                if not has_heading:
                    # Standalone poem block — new group
                    groups.append(current_group)
                    current_group = []
            current_group.append(block)
            prev_was_stanza = True

        else:
            # Non-stanza block: if previous was stanza, this might be
            # inter-poem prose (epigraph, footnote, etc.)
            if prev_was_stanza:
                # End of poem — emit
                if current_group:
                    groups.append(current_group)
                current_group = [block]
                prev_was_stanza = False
            else:
                current_group.append(block)
                prev_was_stanza = False

    if current_group:
        groups.append(current_group)

    return groups


def _render_stanza_block(block: Block) -> str:
    """Render a block preserving exact formatting for stanzas.

    STANZA blocks preserve all whitespace and line breaks.
    Other blocks are rendered with minimal formatting.
    """
    text = block.text or ""
    if block.block_type == BlockType.STANZA:
        return text  # Preserve exact formatting
    elif block.block_type == BlockType.HEADING:
        level = max(1, min(6, block.level))
        return f"{'#' * level} {text}"
    elif block.block_type == BlockType.CAPTION:
        return f"*{text}*"
    elif block.block_type == BlockType.FOOTNOTE:
        ref = block.properties.get("ref", "?")
        return f"[^{ref}]: {text}"
    else:
        return text


# ── Public API ───────────────────────────────────────────────────────────────


def chunk_stanza_aware(
    doc_ir: DocumentIR,
    norm_result: NormalizationResult | None = None,
    *,
    budget: ChunkBudget | None = None,
) -> list[RichChunk]:
    """Chunk a document using stanza-aware structural strategy.

    Preserves poem/stanza boundaries and exact whitespace formatting.
    Entire poems are kept as single chunks when they fit within the
    embedding window.  Only splits at stanza boundaries (``\\n\\n``)
    when absolutely necessary.

    Args:
        doc_ir: The document's intermediate representation.
        norm_result: Optional normalization result (unused; accepted
            for interface consistency).
        budget: Chunk budget constraints.  Note: for poetry, a higher
            *min_tokens* (e.g., 20) is common since stanzas can be short.

    Returns:
        List of :class:`RichChunk` objects.
    """
    budget = budget or ChunkBudget(min_tokens=20)

    poem_groups = _extract_poem_groups(doc_ir)
    if not poem_groups:
        logger.info("No stanza groups found in doc %s", doc_ir.doc_id)
        return []

    chunks: list[RichChunk] = []
    ordinal = 0

    for group in poem_groups:
        # Identify heading (poem title) if present
        heading = None
        content_blocks: list[Block] = []
        for block in group:
            if block.block_type == BlockType.HEADING:
                heading = block.text
            else:
                content_blocks.append(block)

        if not content_blocks:
            continue

        # Render all blocks preserving formatting
        rendered_parts = [
            _render_stanza_block(b) for b in content_blocks if b.text
        ]
        if not rendered_parts:
            continue

        # Join with double-newline (stanza separator)
        full_text = "\n\n".join(rendered_parts)
        block_ids = [b.block_id for b in content_blocks]

        # Try as a single chunk
        if not budget.exceeds(full_text):
            chunks.append(create_rich_chunk(
                text=full_text,
                doc_ir=doc_ir,
                ordinal=ordinal,
                content_type=ContentType.TEXT,
                parent_section=heading,
                block_ids=block_ids,
                strategy_name="stanza_aware",
            ))
            ordinal += 1
        else:
            # Split at stanza boundaries (double newline)
            # Each rendered_part is one stanza
            current_stanzas: list[str] = []
            current_text = ""
            current_ids: list[str] = []

            for i, part in enumerate(rendered_parts):
                candidate = (
                    current_text + "\n\n" + part
                ).strip() if current_text else part

                if budget.exceeds(candidate) and current_text:
                    # Emit current accumulation
                    chunks.append(create_rich_chunk(
                        text=current_text,
                        doc_ir=doc_ir,
                        ordinal=ordinal,
                        content_type=ContentType.TEXT,
                        parent_section=heading,
                        block_ids=current_ids[:],
                        strategy_name="stanza_aware",
                    ))
                    ordinal += 1
                    current_stanzas = [part]
                    current_text = part
                    current_ids = [content_blocks[i].block_id] if i < len(content_blocks) else []
                else:
                    current_stanzas.append(part)
                    current_text = candidate
                    if i < len(content_blocks):
                        current_ids.append(content_blocks[i].block_id)

            # Emit remainder
            if current_text:
                chunks.append(create_rich_chunk(
                    text=current_text,
                    doc_ir=doc_ir,
                    ordinal=ordinal,
                    content_type=ContentType.TEXT,
                    parent_section=heading,
                    block_ids=current_ids,
                    strategy_name="stanza_aware",
                ))
                ordinal += 1

    # Merge very small chunks
    chunks = merge_small_chunks(chunks, budget)

    logger.info(
        "stanza_aware: %d poem groups → %d chunks for doc %s",
        len(poem_groups),
        len(chunks),
        doc_ir.doc_id,
    )

    return chunks
