# semantiscan/ingestion/chunking/hierarchical_latex.py
"""
Hierarchical LaTeX / Section chunking strategy.

Handles two strategy variants:

- **hierarchical_latex** (§10.2.1): For scientific/math documents with
  equations.  Equations, tables, and code blocks are inviolable atomic
  units that are never split mid-block.  Theorem-proof groups are kept
  together up to a size budget.
- **hierarchical_section**: For structured documents with headings but
  no equations.  Segments at heading boundaries and sub-chunks at
  paragraph boundaries.

Both variants produce :class:`~semantiscan.models.chunks.RichChunk`
objects with heading path provenance and stable IDs.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.2.1

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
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


# ── Section data structure ───────────────────────────────────────────────────


@dataclass
class _Section:
    """A heading-delimited section of a document."""

    heading_text: str
    heading_level: int
    heading_path: str | None
    blocks: list[Block] = field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None


# ── Block renderers (minimal, for chunk text) ────────────────────────────────


def _render_block_text(block: Block) -> str:
    """Render a block's text for inclusion in a chunk.

    Inviolable blocks (equations, tables, code) get their full text
    with markers.  Regular blocks get plain text.
    """
    bt = block.block_type
    text = block.text or ""

    if bt == BlockType.EQUATION:
        return f"$$ {text} $$"
    elif bt == BlockType.TABLE:
        return text  # Already in Markdown table format from normalize
    elif bt == BlockType.CODE:
        lang = block.properties.get("language", "")
        return f"```{lang}\n{text}\n```"
    elif bt == BlockType.HEADING:
        level = max(1, min(6, block.level))
        return f"{'#' * level} {text}"
    elif bt == BlockType.LIST_ITEM:
        indent = "  " * max(0, block.level - 1)
        return f"{indent}- {text}"
    elif bt == BlockType.QUOTE:
        return f"> {text}"
    elif bt == BlockType.CAPTION:
        return f"*{text}*"
    elif bt == BlockType.FOOTNOTE:
        ref = block.properties.get("ref", "?")
        return f"[^{ref}]: {text}"
    elif bt == BlockType.STANZA:
        return text  # Preserve line breaks
    else:
        return text


def _get_page_index(block: Block) -> int | None:
    """Extract page index from a block's source location."""
    return block.loc.page_index if block.loc else None


# ── Theorem-proof grouping ───────────────────────────────────────────────────


def _is_theorem_block(block: Block) -> bool:
    """Return True if *block* looks like a theorem/lemma/definition header."""
    text_lower = (block.text or "").strip().lower()
    return any(
        text_lower.startswith(prefix)
        for prefix in (
            "theorem", "lemma", "corollary", "proposition",
            "definition", "conjecture", "claim", "axiom",
        )
    )


def _is_proof_block(block: Block) -> bool:
    """Return True if *block* looks like a proof start."""
    text_lower = (block.text or "").strip().lower()
    return text_lower.startswith("proof") or text_lower.startswith("proof.")


# ── Section segmentation ─────────────────────────────────────────────────────


def _segment_into_sections(
    doc_ir: DocumentIR,
) -> list[_Section]:
    """Segment a DocumentIR into heading-delimited sections.

    Each section starts at a heading block and includes all subsequent
    blocks until the next heading of equal or higher level.

    Args:
        doc_ir: The document's IR.

    Returns:
        List of sections.  A leading section with no heading (preamble)
        is included if present.
    """
    all_blocks = doc_ir.all_blocks()
    if not all_blocks:
        return []

    sections: list[_Section] = []
    current = _Section(
        heading_text="",
        heading_level=0,
        heading_path=None,
    )

    flat_blocks = all_blocks
    for i, block in enumerate(flat_blocks):
        if block.block_type == BlockType.HEADING:
            # Emit previous section if it has content
            if current.blocks:
                sections.append(current)
            heading_path = build_heading_path(flat_blocks, i)
            current = _Section(
                heading_text=block.text or "",
                heading_level=block.level,
                heading_path=heading_path,
                blocks=[block],
                page_start=_get_page_index(block),
            )
        else:
            current.blocks.append(block)
            page_idx = _get_page_index(block)
            if page_idx is not None:
                if current.page_start is None:
                    current.page_start = page_idx
                current.page_end = page_idx

    # Emit final section
    if current.blocks:
        sections.append(current)

    return sections


# ── Core chunking logic ──────────────────────────────────────────────────────


def _chunk_section(
    section: _Section,
    doc_ir: DocumentIR,
    budget: ChunkBudget,
    ordinal_counter: list[int],
    strategy_name: str,
) -> list[RichChunk]:
    """Chunk a single section into one or more RichChunks.

    Inviolable blocks (equations, tables, code) are never split.
    If the whole section fits in budget, it becomes one chunk.
    Otherwise, it's split at paragraph boundaries.

    Args:
        section: The section to chunk.
        doc_ir: Parent document IR.
        budget: Token budget.
        ordinal_counter: Mutable list ``[int]`` for global ordinal tracking.
        strategy_name: Name of the chunking strategy.

    Returns:
        List of RichChunks.
    """
    # Filter non-content blocks
    content_blocks = [
        b for b in section.blocks
        if b.block_type not in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER)
        and not b.properties.get("is_boilerplate")
    ]

    if not content_blocks:
        return []

    # Render all blocks
    rendered_parts: list[tuple[str, Block]] = []
    for block in content_blocks:
        text = _render_block_text(block)
        if text.strip():
            rendered_parts.append((text, block))

    if not rendered_parts:
        return []

    # Try as a single chunk first
    full_text = "\n\n".join(text for text, _ in rendered_parts)
    if not budget.exceeds(full_text):
        chunk = create_rich_chunk(
            text=full_text,
            doc_ir=doc_ir,
            ordinal=ordinal_counter[0],
            content_type=ContentType.TEXT,
            parent_section=section.heading_path,
            block_ids=[b.block_id for _, b in rendered_parts],
            page_start=section.page_start,
            page_end=section.page_end,
            strategy_name=strategy_name,
        )
        ordinal_counter[0] += 1
        return [chunk]

    # Section exceeds budget — split at safe boundaries
    chunks: list[RichChunk] = []
    current_parts: list[tuple[str, Block]] = []
    current_text = ""

    for text, block in rendered_parts:
        candidate = (current_text + "\n\n" + text).strip() if current_text else text

        # If this is an inviolable block, never split it — even if oversized
        if budget.is_inviolable(block.block_type):
            if budget.exceeds(candidate) and current_text:
                # Emit current accumulation
                chunks.append(create_rich_chunk(
                    text=current_text,
                    doc_ir=doc_ir,
                    ordinal=ordinal_counter[0],
                    content_type=ContentType.TEXT,
                    parent_section=section.heading_path,
                    block_ids=[b.block_id for _, b in current_parts],
                    page_start=section.page_start,
                    page_end=section.page_end,
                    strategy_name=strategy_name,
                ))
                ordinal_counter[0] += 1
                current_parts = [(text, block)]
                current_text = text
            else:
                current_parts.append((text, block))
                current_text = candidate
        elif budget.exceeds(candidate) and current_text:
            # Emit current accumulation
            chunks.append(create_rich_chunk(
                text=current_text,
                doc_ir=doc_ir,
                ordinal=ordinal_counter[0],
                content_type=ContentType.TEXT,
                parent_section=section.heading_path,
                block_ids=[b.block_id for _, b in current_parts],
                page_start=section.page_start,
                page_end=section.page_end,
                strategy_name=strategy_name,
            ))
            ordinal_counter[0] += 1
            # Start new accumulation; if *text* itself exceeds budget,
            # sub-chunk it (paragraph is not inviolable)
            if budget.exceeds(text):
                sub_texts = sub_chunk_text(text, budget)
                for sub in sub_texts:
                    chunks.append(create_rich_chunk(
                        text=sub,
                        doc_ir=doc_ir,
                        ordinal=ordinal_counter[0],
                        content_type=ContentType.TEXT,
                        parent_section=section.heading_path,
                        block_ids=[block.block_id],
                        page_start=section.page_start,
                        page_end=section.page_end,
                        strategy_name=strategy_name,
                    ))
                    ordinal_counter[0] += 1
                current_parts = []
                current_text = ""
            else:
                current_parts = [(text, block)]
                current_text = text
        else:
            current_parts.append((text, block))
            current_text = candidate

    # Emit remainder
    if current_text:
        chunks.append(create_rich_chunk(
            text=current_text,
            doc_ir=doc_ir,
            ordinal=ordinal_counter[0],
            content_type=ContentType.TEXT,
            parent_section=section.heading_path,
            block_ids=[b.block_id for _, b in current_parts],
            page_start=section.page_start,
            page_end=section.page_end,
            strategy_name=strategy_name,
        ))
        ordinal_counter[0] += 1

    return chunks


# ── Theorem-proof grouping pass ──────────────────────────────────────────────


def _group_theorem_proof(
    chunks: list[RichChunk],
    budget: ChunkBudget,
) -> list[RichChunk]:
    """Post-process chunks to group theorem-proof pairs.

    If a theorem chunk is immediately followed by a proof chunk and
    the combined text fits within budget, they are merged.

    Args:
        chunks: List of chunks to post-process.
        budget: Token budget.

    Returns:
        Chunks with theorem-proof pairs merged where possible.
    """
    if len(chunks) < 2:
        return chunks

    result: list[RichChunk] = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        # Check if this is a theorem and next is a proof
        if (
            i + 1 < len(chunks)
            and _is_theorem_block_text(chunk.content)
            and _is_proof_block_text(chunks[i + 1].content)
        ):
            combined = chunk.content.rstrip() + "\n\n" + chunks[i + 1].content
            if not budget.exceeds(combined):
                # Merge theorem + proof
                merged = RichChunk(
                    id=chunk.id,
                    content=combined,
                    metadata=chunk.metadata,
                    content_type=chunk.content_type,
                    language=chunk.language,
                    parent_section=chunk.parent_section,
                    page_start=chunk.page_start,
                    page_end=chunks[i + 1].page_end,
                    provenance={
                        **chunk.provenance,
                        "theorem_proof_merged": True,
                    },
                )
                result.append(merged)
                i += 2
                continue
        result.append(chunk)
        i += 1

    return result


def _is_theorem_block_text(text: str) -> bool:
    """Check if chunk text starts with a theorem-like statement."""
    first_line = text.strip().split("\n")[0].lower()
    return any(
        first_line.startswith(prefix)
        for prefix in (
            "theorem", "lemma", "corollary", "proposition",
            "definition", "conjecture", "claim", "axiom",
            "**theorem", "**lemma", "**corollary", "**proposition",
        )
    )


def _is_proof_block_text(text: str) -> bool:
    """Check if chunk text starts with a proof."""
    first_line = text.strip().split("\n")[0].lower()
    return first_line.startswith("proof") or first_line.startswith("*proof")


# ── Public API ───────────────────────────────────────────────────────────────


def chunk_hierarchical(
    doc_ir: DocumentIR,
    norm_result: NormalizationResult | None = None,
    *,
    budget: ChunkBudget | None = None,
    latex_mode: bool = True,
) -> list[RichChunk]:
    """Chunk a document using hierarchical section/LaTeX strategy.

    Segments the document at heading boundaries.  Within each section,
    blocks are accumulated into chunks respecting the token budget.
    Inviolable blocks (equations, tables, code) are never split.

    When *latex_mode* is True (default), theorem-proof grouping is
    applied as a post-processing step.

    Args:
        doc_ir: The document's intermediate representation.
        norm_result: Optional normalization result (unused by this strategy
            but accepted for interface consistency).
        budget: Chunk budget constraints.  Defaults to standard budget.
        latex_mode: If True, apply equation-aware logic and theorem-proof
            grouping.  Set to False for plain ``hierarchical_section``.

    Returns:
        List of :class:`RichChunk` objects.
    """
    budget = budget or ChunkBudget()
    strategy_name = "hierarchical_latex" if latex_mode else "hierarchical_section"

    sections = _segment_into_sections(doc_ir)
    if not sections:
        logger.info("No sections found in document %s", doc_ir.doc_id)
        return []

    ordinal_counter = [0]  # mutable for pass-by-reference in _chunk_section
    all_chunks: list[RichChunk] = []

    for section in sections:
        section_chunks = _chunk_section(
            section=section,
            doc_ir=doc_ir,
            budget=budget,
            ordinal_counter=ordinal_counter,
            strategy_name=strategy_name,
        )
        all_chunks.extend(section_chunks)

    # Post-processing: merge small chunks
    all_chunks = merge_small_chunks(all_chunks, budget)

    # Post-processing: theorem-proof grouping (latex mode only)
    if latex_mode:
        all_chunks = _group_theorem_proof(all_chunks, budget)

    logger.info(
        "%s: %d sections → %d chunks for doc %s",
        strategy_name,
        len(sections),
        len(all_chunks),
        doc_ir.doc_id,
    )

    return all_chunks
