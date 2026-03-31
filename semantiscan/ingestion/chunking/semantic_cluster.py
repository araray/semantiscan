# semantiscan/ingestion/chunking/semantic_cluster.py
"""
Semantic cluster chunking strategy.

Groups sentences by topical coherence using embedding cosine-similarity
drops to detect topic shift boundaries.  Designed for long-form prose
(novels, philosophy, essays) that lacks explicit structural markers
beyond chapter titles.

**Graceful degradation:** When no embedding model is available, falls
back to paragraph-based splitting, which still respects chapter/section
breaks as hard boundaries.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.2.2

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from semantiscan.ingestion.models import BlockType, DocumentIR
from semantiscan.ingestion.normalize import NormalizationResult
from semantiscan.models.chunks import ContentType, RichChunk

from .base import (
    ChunkBudget,
    create_rich_chunk,
    estimate_tokens,
    merge_small_chunks,
    split_sentences,
    sub_chunk_text,
)

logger = logging.getLogger(__name__)


# ── Embedding model loading ──────────────────────────────────────────────────

_embedder = None
_embedder_load_attempted = False


def _get_embedder() -> Any:
    """Lazily load a lightweight sentence-transformers model.

    Returns the model instance, or None if sentence-transformers is
    not installed or model loading fails.
    """
    global _embedder, _embedder_load_attempted

    if _embedder_load_attempted:
        return _embedder

    _embedder_load_attempted = True
    try:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Loaded sentence-transformers model for semantic clustering")
    except Exception as exc:
        logger.info(
            "sentence-transformers not available (%s); "
            "semantic_cluster will use paragraph fallback",
            exc,
        )
        _embedder = None

    return _embedder


def _cosine_similarity(a: Any, b: Any) -> float:
    """Compute cosine similarity between two vectors."""
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ── Topic boundary detection ─────────────────────────────────────────────────


def _detect_topic_boundaries(
    sentences: list[str],
    embedder: Any,
    threshold_percentile: float = 95.0,
) -> list[int]:
    """Identify topic-shift boundaries via embedding similarity drops.

    Embeds each sentence, computes adjacent cosine similarities, and
    marks boundaries where the similarity drop exceeds the dynamic
    threshold (e.g., 95th percentile of drops).

    Args:
        sentences: List of sentence strings.
        embedder: A sentence-transformers model with ``.encode()``.
        threshold_percentile: Percentile of similarity drops above which
            a boundary is detected.  Higher = fewer boundaries.

    Returns:
        Sorted list of boundary indices.  A boundary at index ``i``
        means a topic shift occurs *between* sentence ``i-1`` and ``i``.
    """
    if len(sentences) < 3:
        return []

    # Embed all sentences in one batch
    embeddings = embedder.encode(sentences, show_progress_bar=False)

    # Compute adjacent similarities
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = _cosine_similarity(embeddings[i], embeddings[i + 1])
        similarities.append(sim)

    if not similarities:
        return []

    # Compute drops (lower similarity = bigger topic shift)
    # We want to find where similarity is unusually LOW
    sim_array = np.array(similarities)

    # Dynamic threshold: IQR-based outlier detection
    q25 = float(np.percentile(sim_array, 25))
    q75 = float(np.percentile(sim_array, 75))
    iqr = q75 - q25

    if iqr > 0:
        # Outlier boundary: similarity below Q25 - 1.5*IQR
        threshold = q25 - 1.5 * iqr
    else:
        # Flat distribution — use percentile-based threshold
        threshold = float(np.percentile(sim_array, 100 - threshold_percentile))

    boundaries = []
    for i, sim in enumerate(similarities):
        if sim < threshold:
            boundaries.append(i + 1)  # Boundary is *before* sentence i+1

    return boundaries


# ── Paragraph-based fallback ─────────────────────────────────────────────────


def _chunk_by_paragraphs(
    doc_ir: DocumentIR,
    budget: ChunkBudget,
) -> list[RichChunk]:
    """Fallback chunking when no embedding model is available.

    Groups consecutive paragraph blocks into chunks respecting the
    token budget.  Heading blocks act as hard section boundaries.

    Args:
        doc_ir: The document IR.
        budget: Token budget.

    Returns:
        List of RichChunks.
    """
    all_blocks = doc_ir.all_blocks()
    chunks: list[RichChunk] = []
    ordinal = 0
    current_text_parts: list[str] = []
    current_block_ids: list[str] = []
    current_heading: str | None = None

    def _emit() -> None:
        nonlocal ordinal
        if not current_text_parts:
            return
        text = "\n\n".join(current_text_parts)
        # Sub-chunk if too large
        segments = sub_chunk_text(text, budget) if budget.exceeds(text) else [text]
        for seg in segments:
            chunks.append(create_rich_chunk(
                text=seg,
                doc_ir=doc_ir,
                ordinal=ordinal,
                parent_section=current_heading,
                block_ids=current_block_ids[:],
                strategy_name="semantic_cluster",
            ))
            ordinal += 1

    for block in all_blocks:
        # Headings are hard boundaries
        if block.block_type == BlockType.HEADING:
            _emit()
            current_text_parts = []
            current_block_ids = []
            current_heading = block.text
            continue

        # Skip non-content
        if block.block_type in (
            BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER
        ) or block.properties.get("is_boilerplate"):
            continue

        text = (block.text or "").strip()
        if not text:
            continue

        candidate = "\n\n".join(current_text_parts + [text]) if current_text_parts else text
        if budget.exceeds(candidate) and current_text_parts:
            _emit()
            current_text_parts = [text]
            current_block_ids = [block.block_id]
        else:
            current_text_parts.append(text)
            current_block_ids.append(block.block_id)

    _emit()
    return chunks


# ── Public API ───────────────────────────────────────────────────────────────


def chunk_semantic_cluster(
    doc_ir: DocumentIR,
    norm_result: NormalizationResult | None = None,
    *,
    budget: ChunkBudget | None = None,
    threshold_percentile: float = 95.0,
    embedder: Any = None,
) -> list[RichChunk]:
    """Chunk a document using semantic cluster strategy.

    Segments the normalized text into sentences, detects topic shift
    boundaries via embedding cosine-similarity drops, and groups
    sentences between boundaries into chunks.

    Hard boundaries (chapter/section headings) are always respected.

    **Graceful degradation:** If ``sentence-transformers`` is not
    available, falls back to paragraph-based chunking.

    Args:
        doc_ir: The document's intermediate representation.
        norm_result: Normalization result (used for text if provided).
        budget: Chunk budget constraints.
        threshold_percentile: Percentile for topic-shift detection.
        embedder: Optional pre-loaded embedding model.  If None, loads
            ``all-MiniLM-L6-v2`` on first call.

    Returns:
        List of :class:`RichChunk` objects.
    """
    budget = budget or ChunkBudget()

    # Try to get an embedding model
    if embedder is None:
        embedder = _get_embedder()

    if embedder is None:
        logger.info(
            "No embedding model available; using paragraph fallback "
            "for doc %s",
            doc_ir.doc_id,
        )
        chunks = _chunk_by_paragraphs(doc_ir, budget)
        return merge_small_chunks(chunks, budget)

    # ── Embedding-based topic clustering ─────────────────────────
    # Use normalized text if available, else concatenate leaf blocks
    if norm_result and norm_result.text:
        full_text = norm_result.text
    else:
        full_text = doc_ir.leaf_text(separator="\n")

    if not full_text or not full_text.strip():
        return []

    # Split into sections at heading boundaries (hard boundaries)
    # Then apply semantic clustering within each section
    all_blocks = doc_ir.all_blocks()
    heading_indices: list[int] = [
        i for i, b in enumerate(all_blocks) if b.block_type == BlockType.HEADING
    ]

    # Build text sections between headings
    sections: list[tuple[str | None, str, list[str]]] = []
    # (heading_text, section_text, block_ids)

    section_blocks: list[Block] = []
    current_heading: str | None = None

    for block in all_blocks:
        if block.block_type == BlockType.HEADING:
            if section_blocks:
                section_text = "\n".join(
                    b.text for b in section_blocks if b.text
                )
                block_ids = [b.block_id for b in section_blocks]
                sections.append((current_heading, section_text, block_ids))
            current_heading = block.text
            section_blocks = []
        else:
            if (
                block.block_type not in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER)
                and not block.properties.get("is_boilerplate")
                and block.text
            ):
                section_blocks.append(block)

    # Emit final section
    if section_blocks:
        section_text = "\n".join(b.text for b in section_blocks if b.text)
        block_ids = [b.block_id for b in section_blocks]
        sections.append((current_heading, section_text, block_ids))

    if not sections:
        return []

    chunks: list[RichChunk] = []
    ordinal = 0

    for heading, section_text, block_ids in sections:
        if not section_text.strip():
            continue

        sentences = split_sentences(section_text)
        if not sentences:
            continue

        # Detect topic boundaries within this section
        if len(sentences) >= 3:
            boundaries = _detect_topic_boundaries(
                sentences, embedder, threshold_percentile
            )
        else:
            boundaries = []

        # Group sentences between boundaries
        boundary_set = set(boundaries)
        groups: list[list[str]] = []
        current_group: list[str] = []

        for i, sent in enumerate(sentences):
            if i in boundary_set and current_group:
                groups.append(current_group)
                current_group = []
            current_group.append(sent)

        if current_group:
            groups.append(current_group)

        # Convert groups to chunks
        for group in groups:
            text = " ".join(group)

            # Sub-chunk if exceeds budget
            if budget.exceeds(text):
                sub_texts = sub_chunk_text(text, budget, separator=". ")
                for sub in sub_texts:
                    chunks.append(create_rich_chunk(
                        text=sub,
                        doc_ir=doc_ir,
                        ordinal=ordinal,
                        parent_section=heading,
                        block_ids=block_ids,
                        strategy_name="semantic_cluster",
                    ))
                    ordinal += 1
            else:
                chunks.append(create_rich_chunk(
                    text=text,
                    doc_ir=doc_ir,
                    ordinal=ordinal,
                    parent_section=heading,
                    block_ids=block_ids,
                    strategy_name="semantic_cluster",
                ))
                ordinal += 1

    # Merge small chunks
    chunks = merge_small_chunks(chunks, budget)

    logger.info(
        "semantic_cluster: %d sections → %d chunks for doc %s",
        len(sections),
        len(chunks),
        doc_ir.doc_id,
    )

    return chunks
