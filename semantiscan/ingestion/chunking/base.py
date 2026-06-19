# semantiscan/ingestion/chunking/base.py
"""
Foundation types for domain-adaptive rich-document chunking.

Defines:
    - :class:`ChunkBudget` — multi-constraint budget policy (§10.3)
    - :func:`estimate_tokens` — token count estimation
    - :func:`split_sentences` — regex-based sentence splitter
    - :func:`make_chunk_id` — stable chunk ID generator (§10.4)
    - :func:`build_heading_path` — heading path extractor for parent_section

These utilities are consumed by all five chunking strategies.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.3 (Chunk Budget Policy)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.4 (Stable Chunk IDs)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from confy.tokens import EstimateCounter

from semantiscan.ingestion.models import Block, BlockType, DocumentIR
from semantiscan.ingestion.normalize import NormalizationResult
from semantiscan.models.chunks import ChunkMetadata, ContentType, RichChunk

logger = logging.getLogger(__name__)


# =============================================================================
# TOKEN ESTIMATION
# =============================================================================

# Try to import tiktoken for precise token counting; fall back to char-based.
_tiktoken_enc = None
_estimate_counter = EstimateCounter()

try:
    import tiktoken as _tiktoken_mod  # noqa: F401

    _tiktoken_enc = _tiktoken_mod.get_encoding("cl100k_base")
except Exception:
    pass


def estimate_tokens(text: str) -> int:
    """Estimate the token count for *text*.

    Uses tiktoken's ``cl100k_base`` encoding when available, otherwise
    falls back to the shared Confy character estimator.

    Args:
        text: The text to measure.

    Returns:
        Estimated number of tokens.
    """
    if not text:
        return 0
    if _tiktoken_enc is not None:
        return len(_tiktoken_enc.encode(text))
    return _estimate_counter.count(text)


# =============================================================================
# CHUNK BUDGET — multi-constraint policy (§10.3)
# =============================================================================


@dataclass
class ChunkBudget:
    """Multi-constraint chunk budget policy.

    All chunking strategies consume this to enforce consistent size
    constraints.  Constraints are checked in priority order:
    embedding_window > semantic boundaries > overlap > min_tokens.

    Attributes:
        max_tokens: Hard ceiling — embedding model's window (default 512).
        min_tokens: Floor — chunks below this are merged (default 50).
        overlap_tokens: Overlap between adjacent chunks (default 50).
        inviolable_types: Block types that must never be split mid-block.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.3
    """

    max_tokens: int = 512
    min_tokens: int = 50
    overlap_tokens: int = 50
    inviolable_types: set[BlockType] = field(
        default_factory=lambda: {
            BlockType.EQUATION,
            BlockType.TABLE,
            BlockType.CODE,
            BlockType.CAPTION,
            BlockType.STANZA,
        }
    )

    def exceeds(self, text: str) -> bool:
        """Return True if *text* exceeds the max_tokens budget."""
        return estimate_tokens(text) > self.max_tokens

    def below_minimum(self, text: str) -> bool:
        """Return True if *text* is below the min_tokens threshold."""
        return estimate_tokens(text) < self.min_tokens

    def is_inviolable(self, block_type: BlockType) -> bool:
        """Return True if *block_type* must not be split."""
        return block_type in self.inviolable_types


# =============================================================================
# SENTENCE SPLITTING
# =============================================================================

# Sentence boundary regex — handles:
#   - Period/exclamation/question followed by whitespace + uppercase
#   - Preserves abbreviations like "Dr.", "U.S.", single-letter initials
#   - Handles quoted speech endings ("... said.")
#   - CJK sentence-final punctuation (。！？)
_SENTENCE_RE = re.compile(
    r"(?<=[.!?。！？])"   # lookbehind: sentence-final punctuation
    r'(?<![A-Z][.])'      # negative lookbehind: abbreviation like "U."
    r"(?<!\d[.])"         # negative lookbehind: decimal like "3."
    r"\s+"                # whitespace separator
    r"(?=[A-Z\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af\"])"
    # lookahead: uppercase Latin, CJK, Hiragana, Katakana, Korean, or quote
)


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences using regex heuristics.

    This is a lightweight, dependency-free sentence splitter suitable
    for chunking.  It handles common English patterns and CJK punctuation.
    For production multilingual NLP, consider spaCy or NLTK.

    Args:
        text: The text to split.

    Returns:
        List of sentence strings (whitespace-stripped).
    """
    if not text or not text.strip():
        return []
    # Split on sentence boundaries
    sentences = _SENTENCE_RE.split(text.strip())
    # Filter empties and strip
    return [s.strip() for s in sentences if s.strip()]


# =============================================================================
# STABLE CHUNK ID (§10.4)
# =============================================================================


def make_chunk_id(
    doc_fingerprint: str,
    chunk_text: str,
    content_type: str = "text",
    ordinal: int = 0,
) -> str:
    """Generate a stable, deterministic chunk ID.

    Format: ``{doc_fingerprint}:{block_hash}:{type}:{ordinal}``

    The ID is stable across re-runs as long as the document content
    and chunk text are unchanged, enabling incremental indexing.

    Args:
        doc_fingerprint: First 12 chars of document content hash.
        chunk_text: The text content of this chunk.
        content_type: Content type label (``text``, ``table``, etc.).
        ordinal: Sequential number within the document.

    Returns:
        Deterministic chunk ID string.

    References:
        - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.4
    """
    block_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:8]
    fp = doc_fingerprint[:12]
    return f"{fp}:{block_hash}:{content_type}:{ordinal}"


# =============================================================================
# HEADING PATH BUILDER
# =============================================================================


def build_heading_path(blocks: list[Block], target_index: int) -> str | None:
    """Build a heading breadcrumb path for a block at *target_index*.

    Scans backwards through *blocks* to collect the heading hierarchy
    (e.g., ``"Chapter 3 > §3.2 > Signal Processing"``).

    Args:
        blocks: Flat list of blocks (pre-order traversal of DocumentIR).
        target_index: Index of the target block in *blocks*.

    Returns:
        Heading path string, or None if no headings precede the target.
    """
    if target_index < 0 or target_index >= len(blocks):
        return None

    # Collect heading stack by scanning backwards
    heading_stack: dict[int, str] = {}  # level -> text
    for i in range(target_index, -1, -1):
        b = blocks[i]
        if b.block_type == BlockType.HEADING and b.text:
            level = max(1, b.level)
            if level not in heading_stack:
                heading_stack[level] = b.text.strip()
            # If we have a level-1 heading, we're done
            if 1 in heading_stack:
                break

    if not heading_stack:
        return None

    # Sort by level and join
    parts = [heading_stack[lvl] for lvl in sorted(heading_stack)]
    return " > ".join(parts)


# =============================================================================
# CHUNK BUILDING HELPERS
# =============================================================================


def create_rich_chunk(
    text: str,
    *,
    doc_ir: DocumentIR,
    ordinal: int,
    content_type: ContentType = ContentType.TEXT,
    parent_section: str | None = None,
    language: str | None = None,
    block_ids: list[str] | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    extra_provenance: dict[str, Any] | None = None,
    strategy_name: str = "unknown",
) -> RichChunk:
    """Create a :class:`RichChunk` with standard metadata and stable ID.

    This is the canonical factory used by all Phase 3 chunking strategies,
    ensuring consistent ID generation, metadata population, and provenance
    tracking.

    Args:
        text: The chunk text content.
        doc_ir: Parent document's IR (for fingerprint, path, language).
        ordinal: Chunk ordinal within the document.
        content_type: Modality of this chunk.
        parent_section: Heading breadcrumb path.
        language: BCP47 language tag (falls back to doc_ir.language_primary).
        block_ids: List of DocumentIR block IDs contributing to this chunk.
        page_start: Source page start (0-based).
        page_end: Source page end (0-based).
        extra_provenance: Additional provenance metadata.
        strategy_name: Name of the chunking strategy.

    Returns:
        Fully populated :class:`RichChunk`.
    """
    doc_fp = doc_ir.content_hash[:12] if doc_ir.content_hash else "000000000000"
    chunk_id = make_chunk_id(doc_fp, text, content_type.value, ordinal)

    provenance: dict[str, Any] = {
        "doc_id": doc_ir.doc_id,
        "source_path": doc_ir.source_path,
        "block_ids": block_ids or [],
        "chunking_strategy": strategy_name,
    }
    if extra_provenance:
        provenance.update(extra_provenance)

    metadata = ChunkMetadata(
        file_path=doc_ir.source_path,
        language=language or doc_ir.language_primary or "unknown",
        chunk_index=ordinal,
        chunk_type=content_type.value,
    )

    return RichChunk(
        id=chunk_id,
        content=text,
        metadata=metadata,
        content_type=content_type,
        language=language or doc_ir.language_primary,
        parent_section=parent_section,
        page_start=page_start,
        page_end=page_end,
        provenance=provenance,
    )


def merge_small_chunks(
    chunks: list[RichChunk],
    budget: ChunkBudget,
) -> list[RichChunk]:
    """Merge adjacent chunks that are below the minimum token threshold.

    Merges the smaller chunk into its neighbor, preferring the
    preceding chunk.  Does not merge across different content types.

    Args:
        chunks: List of chunks to post-process.
        budget: Chunk budget with min_tokens threshold.

    Returns:
        New list with small chunks merged into neighbors.
    """
    if not chunks or len(chunks) <= 1:
        return chunks

    merged: list[RichChunk] = []
    pending: RichChunk | None = None

    for chunk in chunks:
        if pending is None:
            pending = chunk
            continue

        # If pending is too small and same content type, merge into current
        if (
            budget.below_minimum(pending.content)
            and pending.content_type == chunk.content_type
        ):
            # Merge pending into current chunk
            combined_text = pending.content.rstrip() + "\n\n" + chunk.content.lstrip()
            # Update chunk content and provenance
            chunk = RichChunk(
                id=chunk.id,
                content=combined_text,
                metadata=chunk.metadata,
                content_type=chunk.content_type,
                language=chunk.language,
                parent_section=chunk.parent_section or pending.parent_section,
                page_start=pending.page_start,
                page_end=chunk.page_end,
                provenance={
                    **chunk.provenance,
                    "merged_from": pending.id,
                },
            )
            pending = chunk
        else:
            merged.append(pending)
            pending = chunk

    if pending is not None:
        merged.append(pending)

    return merged


def sub_chunk_text(
    text: str,
    budget: ChunkBudget,
    separator: str = "\n\n",
) -> list[str]:
    """Split *text* into sub-chunks respecting the token budget.

    Uses the given *separator* (paragraph boundary by default).
    Falls back to sentence splitting if paragraphs are still too large.

    Args:
        text: Text to sub-chunk.
        budget: Token budget constraints.
        separator: Primary split separator.

    Returns:
        List of text segments, each within budget.
    """
    if not text or not budget.exceeds(text):
        return [text] if text else []

    # Try splitting on separator first
    parts = text.split(separator)
    result: list[str] = []
    current: list[str] = []
    current_text = ""

    for part in parts:
        part = part.strip()
        if not part:
            continue

        candidate = (current_text + separator + part).strip() if current_text else part

        if budget.exceeds(candidate) and current_text:
            # Emit current accumulation
            result.append(current_text)
            current = [part]
            current_text = part
        else:
            current.append(part)
            current_text = candidate

    if current_text:
        result.append(current_text)

    # If any sub-chunk still exceeds budget, split on sentences
    final: list[str] = []
    for segment in result:
        if budget.exceeds(segment):
            sentences = split_sentences(segment)
            if len(sentences) <= 1:
                # Cannot split further — emit as-is (oversized)
                final.append(segment)
                continue
            sub_current = ""
            for sent in sentences:
                candidate = (sub_current + " " + sent).strip() if sub_current else sent
                if budget.exceeds(candidate) and sub_current:
                    final.append(sub_current)
                    sub_current = sent
                else:
                    sub_current = candidate
            if sub_current:
                final.append(sub_current)
        else:
            final.append(segment)

    return final
