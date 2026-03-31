# semantiscan/ingestion/normalize.py
"""
DocumentIR → Semantic Markdown normalizer with provenance tracking.

Transforms a :class:`DocumentIR` into a canonical "Semantic Markdown" text
form and a bidirectional :class:`ProvenanceMap` that links character ranges
in the output back to :class:`SourceLocation` objects in the source document.

Normalization rules (§9.2):

    - ``HEADING`` level N  → ``{"#" * N} {text}``
    - ``PARAGRAPH``        → ``{text}\\n\\n``
    - ``LIST_ITEM``        → ``- {text}`` (indented by nesting level)
    - ``CODE``             → fenced code block with optional language
    - ``QUOTE``            → ``> {text}``
    - ``TABLE``            → Markdown table (or text as-is if pre-formatted)
    - ``EQUATION``         → ``$$ {latex} $$`` or fenced MathML
    - ``FOOTNOTE``         → ``[^{ref}]: {text}``
    - ``CAPTION``          → ``*{text}*``
    - ``STANZA``           → text with preserved line breaks

Figures with derived text produce:

    ``![Figure: {caption}](asset:{asset_id})``

Chemical structures produce:

    ``[CHEMICAL asset:{id}] SMILES: ... [/CHEMICAL]``

The provenance map enables every retrieval result to answer:
"where exactly did this text come from in the original document?"

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §9 (Normalization)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §11.3 (Provenance)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from semantiscan.ingestion.models import (
    Asset,
    Block,
    BlockType,
    DocumentIR,
    SourceLocation,
)

logger = logging.getLogger(__name__)


# =============================================================================
# PROVENANCE DATA STRUCTURES
# =============================================================================


@dataclass
class ProvenanceSpan:
    """Maps a text range in Semantic Markdown to its source location.

    Attributes:
        text_start: Character offset in the Semantic Markdown output.
        text_end: Character end offset (exclusive).
        block_id: DocumentIR block ID that produced this span.
        loc: Original source location in the document.
    """

    text_start: int
    text_end: int
    block_id: str
    loc: SourceLocation


@dataclass
class ProvenanceMap:
    """Bidirectional mapping between Semantic Markdown text and source locations.

    Attributes:
        spans: Ordered list of provenance spans.
    """

    spans: list[ProvenanceSpan] = field(default_factory=list)

    def add(
        self,
        text_start: int,
        text_end: int,
        block_id: str,
        loc: SourceLocation,
    ) -> None:
        """Record a provenance span."""
        self.spans.append(ProvenanceSpan(
            text_start=text_start,
            text_end=text_end,
            block_id=block_id,
            loc=loc,
        ))

    def lookup(self, char_offset: int) -> ProvenanceSpan | None:
        """Find the provenance span containing the given character offset.

        Args:
            char_offset: Character offset in the Semantic Markdown.

        Returns:
            The containing ProvenanceSpan, or None if not mapped.
        """
        for span in self.spans:
            if span.text_start <= char_offset < span.text_end:
                return span
        return None

    def spans_for_block(self, block_id: str) -> list[ProvenanceSpan]:
        """Return all spans originating from a given block ID."""
        return [s for s in self.spans if s.block_id == block_id]

    def __len__(self) -> int:
        return len(self.spans)


# =============================================================================
# NORMALIZATION RESULT
# =============================================================================


@dataclass
class NormalizationResult:
    """Output of the normalization stage.

    Attributes:
        text: The Semantic Markdown string.
        provenance: Provenance map linking text spans to source locations.
        stats: Normalization statistics.
    """

    text: str
    provenance: ProvenanceMap
    stats: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# BLOCK RENDERERS — one per BlockType
# =============================================================================


def _render_heading(block: Block) -> str:
    """Render a HEADING block as Markdown heading."""
    level = max(1, min(6, block.level))
    prefix = "#" * level
    return f"{prefix} {block.text}\n\n"


def _render_paragraph(block: Block) -> str:
    """Render a PARAGRAPH block."""
    return f"{block.text}\n\n"


def _render_list_item(block: Block) -> str:
    """Render a LIST_ITEM block with nesting indentation."""
    indent = "  " * block.level
    return f"{indent}- {block.text}\n"


def _render_code(block: Block) -> str:
    """Render a CODE block as a fenced code block."""
    lang = block.properties.get("language", "")
    return f"```{lang}\n{block.text}\n```\n\n"


def _render_quote(block: Block) -> str:
    """Render a QUOTE block."""
    lines = block.text.split("\n")
    quoted = "\n".join(f"> {line}" for line in lines)
    return f"{quoted}\n\n"


def _render_table(block: Block) -> str:
    """Render a TABLE block.

    If the text already looks like a Markdown table (contains ``|``),
    use it as-is; otherwise wrap in a ``[TABLE]`` fence.
    """
    if "|" in block.text:
        return f"{block.text}\n\n"
    # Fallback: fenced table notation
    rows = block.properties.get("rows", "?")
    cols = block.properties.get("cols", "?")
    return f"[TABLE: {rows}×{cols}]\n{block.text}\n[/TABLE]\n\n"


def _render_equation(block: Block) -> str:
    """Render an EQUATION block.

    Uses ``$$ ... $$`` for LaTeX, fenced ``[EQUATION]`` for MathML.
    """
    fmt = block.properties.get("format", "")
    if fmt == "mathml" or block.text.strip().startswith("<math"):
        return f"[EQUATION format=mathml]\n{block.text}\n[/EQUATION]\n\n"
    # Assume LaTeX or plain text
    return f"$$ {block.text} $$\n\n"


def _render_footnote(block: Block) -> str:
    """Render a FOOTNOTE block."""
    ref = block.properties.get("ref", block.block_id)
    return f"[^{ref}]: {block.text}\n"


def _render_caption(block: Block) -> str:
    """Render a CAPTION block (italic)."""
    return f"*{block.text}*\n\n"


def _render_stanza(block: Block) -> str:
    """Render a STANZA block, preserving line breaks."""
    return f"{block.text}\n\n"


def _render_unknown(block: Block) -> str:
    """Render an UNKNOWN or fallback block."""
    if block.text:
        return f"{block.text}\n\n"
    return ""


# Dispatch table: BlockType → renderer
_RENDERERS: dict[BlockType, Any] = {
    BlockType.HEADING: _render_heading,
    BlockType.PARAGRAPH: _render_paragraph,
    BlockType.LIST_ITEM: _render_list_item,
    BlockType.CODE: _render_code,
    BlockType.QUOTE: _render_quote,
    BlockType.TABLE: _render_table,
    BlockType.EQUATION: _render_equation,
    BlockType.FOOTNOTE: _render_footnote,
    BlockType.CAPTION: _render_caption,
    BlockType.STANZA: _render_stanza,
    BlockType.DIALOGUE: _render_paragraph,  # same as paragraph
    BlockType.SIDEBAR: _render_paragraph,
    BlockType.ABSTRACT: _render_paragraph,
    BlockType.REFERENCE: _render_paragraph,
    BlockType.TOC_ENTRY: _render_list_item,
    BlockType.FRONTMATTER: _render_paragraph,
    BlockType.BACKMATTER: _render_paragraph,
    BlockType.PAGE_HEADER: _render_unknown,  # typically suppressed
    BlockType.PAGE_FOOTER: _render_unknown,
    BlockType.UNKNOWN: _render_unknown,
}


# =============================================================================
# ASSET RENDERING
# =============================================================================


def _render_asset_text(asset: Asset) -> str:
    """Render derived text for a figure/image asset.

    Produces Markdown image syntax with optional derived-text comments.
    """
    d = asset.derived
    caption = d.caption or d.alt_text or "image"
    parts = [f"![Figure: {caption}](asset:{asset.asset_id})"]

    if d.ocr_text:
        parts.append(f"<!-- Figure OCR: {d.ocr_text} -->")
    if d.description:
        parts.append(f"<!-- Figure description: {d.description} -->")
    if d.latex:
        parts.append(f"$$ {d.latex} $$")
    if d.smiles:
        parts.append(f"[CHEMICAL asset:{asset.asset_id}]")
        parts.append(f"SMILES: {d.smiles}")
        if d.iupac_name:
            parts.append(f"IUPAC: {d.iupac_name}")
        parts.append(f"[/CHEMICAL]")
    if d.chart_table:
        parts.append(f"<!-- Chart data:\n{d.chart_table}\n-->")

    return "\n".join(parts) + "\n\n"


# =============================================================================
# UNICODE NORMALIZATION — §8.2
# =============================================================================


def nfkc_normalize(text: str) -> str:
    """Apply NFKC Unicode normalization to text.

    NFKC (compatibility decomposition + canonical composition) resolves:
    - Ligatures: ``ﬁ`` (U+FB01) → ``fi``
    - Combining marks: ``é`` (e + combining accent) → ``é`` (precomposed)
    - Typographic variants: fullwidth ASCII → standard ASCII
    - Superscript/subscript digits → standard digits

    This ensures consistent text matching across documents that may use
    different Unicode representations for the same visual text.

    Args:
        text: Input text string.

    Returns:
        NFKC-normalized text string.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §8.2
        - Unicode Standard Annex #15: https://unicode.org/reports/tr15/
    """
    return unicodedata.normalize("NFKC", text)


# =============================================================================
# MAIN NORMALIZER
# =============================================================================


def normalize(
    doc_ir: DocumentIR,
    *,
    include_boilerplate: bool = False,
    include_page_headers: bool = False,
    include_assets: bool = True,
    unicode_normalize: bool = True,
) -> NormalizationResult:
    """Normalize a DocumentIR into Semantic Markdown with provenance.

    Args:
        doc_ir: The DocumentIR to normalize.
        include_boilerplate: If True, include blocks tagged as boilerplate.
            Default False — boilerplate is suppressed for retrieval quality.
        include_page_headers: If True, include PAGE_HEADER/PAGE_FOOTER blocks.
        include_assets: If True, render figure/image assets with derived text.
        unicode_normalize: If True (default), apply NFKC Unicode normalization
            to block text before rendering.  Resolves ligatures, combining
            marks, and typographic variants per §8.2.

    Returns:
        :class:`NormalizationResult` with Semantic Markdown text and
        provenance map.
    """
    buf: list[str] = []
    prov = ProvenanceMap()
    cursor = 0  # current character position in output

    # Build asset lookup by ID
    asset_map: dict[str, Asset] = {a.asset_id: a for a in doc_ir.assets}

    # Track rendered assets to avoid duplicates
    rendered_assets: set[str] = set()

    # Block type counters for stats
    type_counts: dict[str, int] = {}

    def _emit_block(block: Block) -> None:
        nonlocal cursor

        # Skip boilerplate unless requested
        if not include_boilerplate and block.properties.get("is_boilerplate"):
            return

        # Skip page headers/footers unless requested
        if not include_page_headers and block.block_type in (
            BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER,
        ):
            return

        # Render this block's text
        renderer = _RENDERERS.get(block.block_type, _render_unknown)
        # Apply NFKC Unicode normalization if enabled (§8.2)
        if unicode_normalize and block.text:
            block.text = nfkc_normalize(block.text)
        rendered = renderer(block)

        if rendered:
            start = cursor
            buf.append(rendered)
            cursor += len(rendered)

            # Record provenance
            prov.add(start, cursor, block.block_id, block.loc)

            # Count block types
            bt_name = block.block_type.value
            type_counts[bt_name] = type_counts.get(bt_name, 0) + 1

        # Render linked assets (figures/images)
        if include_assets and block.asset_refs:
            for ref in block.asset_refs:
                if ref in rendered_assets:
                    continue
                asset = asset_map.get(ref)
                if asset and asset.has_derived_text:
                    asset_text = _render_asset_text(asset)
                    start = cursor
                    buf.append(asset_text)
                    cursor += len(asset_text)
                    rendered_assets.add(ref)

        # Recurse into children
        for child in block.children:
            _emit_block(child)

    # Walk top-level blocks
    for block in doc_ir.blocks:
        _emit_block(block)

    # Render any unreferenced assets at the end
    if include_assets:
        for asset in doc_ir.assets:
            if asset.asset_id not in rendered_assets and asset.has_derived_text:
                asset_text = _render_asset_text(asset)
                start = cursor
                buf.append(asset_text)
                cursor += len(asset_text)
                rendered_assets.add(asset.asset_id)

    text = "".join(buf).rstrip() + "\n" if buf else ""

    stats = {
        "total_chars": len(text),
        "provenance_spans": len(prov),
        "block_type_counts": type_counts,
        "assets_rendered": len(rendered_assets),
        "boilerplate_included": include_boilerplate,
        "unicode_normalized": unicode_normalize,
    }

    logger.info(
        "Normalization complete: %d chars, %d provenance spans, %d assets",
        len(text),
        len(prov),
        len(rendered_assets),
    )

    return NormalizationResult(text=text, provenance=prov, stats=stats)
