# semantiscan/ingestion/chunking/joint_context.py
"""
Joint context chunking strategy for multimodal documents.

Fuses visual data (chart linearizations, image descriptions, table text,
figure captions) with surrounding explanatory text to create enriched
chunks that represent both prose and embedded visual data.

This enables standard text retrieval to surface multimodal insights
without requiring a separate image retrieval system.

Algorithm (§10.2.5):

1. When a text block references a figure (``asset_refs``), attach the
   figure's derived text (caption + VLM description + chart data) to
   the same chunk.
2. If a block is immediately followed by a figure, merge the figure's
   derived text into the chunk.
3. Produce enriched text chunks containing both prose and visual data.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.2.5

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from semantiscan.ingestion.models import (
    Asset,
    Block,
    BlockType,
    DocumentIR,
)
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


# ── Asset text rendering ─────────────────────────────────────────────────────


def _render_asset_context(asset: Asset) -> str:
    """Render an asset's derived text for inclusion in a chunk.

    Produces a compact textual representation of the asset's derived
    content (caption, description, OCR text, chart data, etc.) suitable
    for embedding alongside referencing text.

    Args:
        asset: The asset to render.

    Returns:
        Rendered text string, or empty string if no derived text.
    """
    parts: list[str] = []
    derived = asset.derived

    # Caption (from source document)
    if derived.caption:
        parts.append(f"[Figure: {derived.caption}]")

    # VLM description
    if derived.description:
        parts.append(f"[Description: {derived.description}]")

    # OCR text
    if derived.ocr_text:
        parts.append(f"[Text: {derived.ocr_text}]")

    # Chart linearization
    if derived.chart_table:
        parts.append(f"[Chart data: {derived.chart_table}]")

    # Table data
    if derived.structured_table:
        # Render as simple text
        rows = derived.structured_table
        if rows:
            table_lines = []
            for row in rows[:10]:  # Cap at 10 rows for chunk text
                table_lines.append(" | ".join(str(c) for c in row))
            parts.append(f"[Table: {'; '.join(table_lines)}]")

    # LaTeX formula
    if derived.latex:
        parts.append(f"[Formula: $$ {derived.latex} $$]")

    # SMILES / IUPAC
    if derived.smiles:
        parts.append(f"[Structure: {derived.smiles}]")
    if derived.iupac_name:
        parts.append(f"[IUPAC: {derived.iupac_name}]")

    # Alt text (fallback if nothing else)
    if not parts and derived.alt_text:
        parts.append(f"[Image: {derived.alt_text}]")

    return "\n".join(parts)


# ── Figure reference detection ───────────────────────────────────────────────

import re

_FIGURE_REF_RE = re.compile(
    r"(?:figure|fig\.?|chart|table|diagram|image|plate)\s*"
    r"(?:\d+(?:\.\d+)?[a-z]?)",
    re.IGNORECASE,
)


def _has_figure_reference(text: str) -> bool:
    """Check if *text* contains a reference to a figure/chart/table."""
    return bool(_FIGURE_REF_RE.search(text))


# ── Block rendering ──────────────────────────────────────────────────────────


def _render_block(block: Block) -> str:
    """Render a block's text for chunk content."""
    text = block.text or ""
    bt = block.block_type

    if bt == BlockType.HEADING:
        level = max(1, min(6, block.level))
        return f"{'#' * level} {text}"
    elif bt == BlockType.EQUATION:
        return f"$$ {text} $$"
    elif bt == BlockType.CODE:
        lang = block.properties.get("language", "")
        return f"```{lang}\n{text}\n```"
    elif bt == BlockType.TABLE:
        return text
    elif bt == BlockType.CAPTION:
        return f"*{text}*"
    elif bt == BlockType.LIST_ITEM:
        indent = "  " * max(0, block.level - 1)
        return f"{indent}- {text}"
    elif bt == BlockType.QUOTE:
        return f"> {text}"
    else:
        return text


# ── Public API ───────────────────────────────────────────────────────────────


def chunk_joint_context(
    doc_ir: DocumentIR,
    norm_result: NormalizationResult | None = None,
    *,
    budget: ChunkBudget | None = None,
) -> list[RichChunk]:
    """Chunk a document using joint context (multimodal fusion) strategy.

    Produces chunks that fuse text with referenced figure/chart/table
    derived text.  When a text block references a figure or is adjacent
    to one, the figure's derived text is merged into the chunk.

    This creates enriched text chunks where standard text retrieval can
    surface multimodal insights.

    Args:
        doc_ir: The document's intermediate representation.
        norm_result: Optional normalization result.
        budget: Chunk budget constraints.

    Returns:
        List of :class:`RichChunk` objects with fused multimodal content.
    """
    budget = budget or ChunkBudget()

    all_blocks = doc_ir.all_blocks()
    if not all_blocks:
        return []

    # Build asset lookup
    asset_map: dict[str, Asset] = {a.asset_id: a for a in doc_ir.assets}
    fused_assets: set[str] = set()  # Track which assets have been fused

    # ── Phase 1: Build block + asset pairs ───────────────────────
    # Each "segment" is (block_text, attached_asset_texts, block)
    segments: list[tuple[str, str, Block]] = []

    for i, block in enumerate(all_blocks):
        if block.block_type in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER):
            continue
        if block.properties.get("is_boilerplate"):
            continue

        text = _render_block(block)
        if not text.strip():
            continue

        # Collect asset context for this block
        asset_texts: list[str] = []

        # Direct asset references from block
        for ref in block.asset_refs:
            asset = asset_map.get(ref)
            if asset and asset.has_derived_text:
                asset_text = _render_asset_context(asset)
                if asset_text:
                    asset_texts.append(asset_text)
                    fused_assets.add(ref)

        # Check if text references figures by name
        if _has_figure_reference(block.text or ""):
            # Look for nearby unreferenced assets
            for j in range(max(0, i - 2), min(len(all_blocks), i + 3)):
                nearby = all_blocks[j]
                for ref in nearby.asset_refs:
                    if ref not in fused_assets:
                        asset = asset_map.get(ref)
                        if asset and asset.has_derived_text:
                            asset_text = _render_asset_context(asset)
                            if asset_text:
                                asset_texts.append(asset_text)
                                fused_assets.add(ref)

        combined_asset_text = "\n".join(asset_texts) if asset_texts else ""
        segments.append((text, combined_asset_text, block))

    if not segments:
        return []

    # ── Phase 2: Chunk with fused content ────────────────────────
    flat_blocks = all_blocks
    chunks: list[RichChunk] = []
    ordinal = 0
    current_text_parts: list[str] = []
    current_block_ids: list[str] = []
    current_heading: str | None = None
    current_page_start: int | None = None
    current_page_end: int | None = None

    def _emit() -> None:
        nonlocal ordinal
        if not current_text_parts:
            return
        text = "\n\n".join(current_text_parts)
        # Sub-chunk if oversized
        if budget.exceeds(text):
            sub_texts = sub_chunk_text(text, budget)
            for sub in sub_texts:
                chunks.append(create_rich_chunk(
                    text=sub,
                    doc_ir=doc_ir,
                    ordinal=ordinal,
                    content_type=ContentType.TEXT,
                    parent_section=current_heading,
                    block_ids=current_block_ids[:],
                    page_start=current_page_start,
                    page_end=current_page_end,
                    strategy_name="joint_context",
                ))
                ordinal += 1
        else:
            chunks.append(create_rich_chunk(
                text=text,
                doc_ir=doc_ir,
                ordinal=ordinal,
                content_type=ContentType.TEXT,
                parent_section=current_heading,
                block_ids=current_block_ids[:],
                page_start=current_page_start,
                page_end=current_page_end,
                strategy_name="joint_context",
            ))
            ordinal += 1

    for block_text, asset_text, block in segments:
        # Heading → hard boundary
        if block.block_type == BlockType.HEADING:
            _emit()
            current_text_parts = []
            current_block_ids = []
            current_heading = block.text
            current_page_start = block.loc.page_index if block.loc else None
            current_page_end = None
            continue

        # Combine block text + asset context
        combined = block_text
        if asset_text:
            combined = block_text + "\n" + asset_text

        candidate = (
            "\n\n".join(current_text_parts + [combined])
            if current_text_parts
            else combined
        )

        if budget.exceeds(candidate) and current_text_parts:
            _emit()
            current_text_parts = [combined]
            current_block_ids = [block.block_id]
            page_idx = block.loc.page_index if block.loc else None
            current_page_start = page_idx
            current_page_end = page_idx
        else:
            current_text_parts.append(combined)
            current_block_ids.append(block.block_id)
            page_idx = block.loc.page_index if block.loc else None
            if page_idx is not None:
                if current_page_start is None:
                    current_page_start = page_idx
                current_page_end = page_idx

    _emit()

    # ── Phase 3: Handle unfused assets ───────────────────────────
    # Assets not fused into any chunk get their own chunks
    for asset in doc_ir.assets:
        if asset.asset_id not in fused_assets and asset.has_derived_text:
            asset_text = _render_asset_context(asset)
            if asset_text and asset_text.strip():
                chunks.append(create_rich_chunk(
                    text=asset_text,
                    doc_ir=doc_ir,
                    ordinal=ordinal,
                    content_type=ContentType.IMAGE,
                    block_ids=[],
                    strategy_name="joint_context",
                    extra_provenance={"unfused_asset": asset.asset_id},
                ))
                ordinal += 1
                fused_assets.add(asset.asset_id)

    # Merge small chunks
    chunks = merge_small_chunks(chunks, budget)

    logger.info(
        "joint_context: %d segments, %d fused assets → %d chunks for doc %s",
        len(segments),
        len(fused_assets),
        len(chunks),
        doc_ir.doc_id,
    )

    return chunks
