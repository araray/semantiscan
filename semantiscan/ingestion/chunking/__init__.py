# semantiscan/ingestion/chunking/__init__.py
"""
Domain-adaptive chunking strategies for rich documents.

Provides five chunking strategies and a strategy selector that
auto-detects the best approach based on document structure, collection
hints, and explicit config overrides.

Strategies:

- **hierarchical_latex** — science/math with equations (§10.2.1)
- **hierarchical_section** — structured documents with headings
- **semantic_cluster** — long-form prose (§10.2.2)
- **stanza_aware** — poetry (§10.2.3)
- **entity_centric** — medical/chemistry (§10.2.4)
- **joint_context** — multimodal fusion (§10.2.5)

Usage::

    from semantiscan.ingestion.chunking import chunk_document, select_chunking_strategy

    strategy = select_chunking_strategy(doc_ir, config)
    chunks = chunk_document(doc_ir, norm_result, strategy=strategy)

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
from typing import Any

from semantiscan.ingestion.models import DocumentIR
from semantiscan.ingestion.normalize import NormalizationResult
from semantiscan.models.chunks import RichChunk

from .base import (
    ChunkBudget,
    create_rich_chunk,
    estimate_tokens,
    make_chunk_id,
    merge_small_chunks,
    split_sentences,
    sub_chunk_text,
)
from .entity_centric import chunk_entity_centric, extract_entities
from .hierarchical_latex import chunk_hierarchical
from .joint_context import chunk_joint_context
from .semantic_cluster import chunk_semantic_cluster
from .stanza_aware import chunk_stanza_aware
from .strategy_selector import (
    ALL_STRATEGIES,
    STRATEGY_ENTITY_CENTRIC,
    STRATEGY_HIERARCHICAL_LATEX,
    STRATEGY_HIERARCHICAL_SECTION,
    STRATEGY_JOINT_CONTEXT,
    STRATEGY_SEMANTIC_CLUSTER,
    STRATEGY_STANZA_AWARE,
    select_chunking_strategy,
)

logger = logging.getLogger(__name__)


# ── Strategy dispatch table ──────────────────────────────────────────────────

_STRATEGY_DISPATCH = {
    STRATEGY_HIERARCHICAL_LATEX: lambda doc_ir, norm, budget: chunk_hierarchical(
        doc_ir, norm, budget=budget, latex_mode=True
    ),
    STRATEGY_HIERARCHICAL_SECTION: lambda doc_ir, norm, budget: chunk_hierarchical(
        doc_ir, norm, budget=budget, latex_mode=False
    ),
    STRATEGY_SEMANTIC_CLUSTER: lambda doc_ir, norm, budget: chunk_semantic_cluster(
        doc_ir, norm, budget=budget
    ),
    STRATEGY_STANZA_AWARE: lambda doc_ir, norm, budget: chunk_stanza_aware(
        doc_ir, norm, budget=budget
    ),
    STRATEGY_ENTITY_CENTRIC: lambda doc_ir, norm, budget: chunk_entity_centric(
        doc_ir, norm, budget=budget
    ),
    STRATEGY_JOINT_CONTEXT: lambda doc_ir, norm, budget: chunk_joint_context(
        doc_ir, norm, budget=budget
    ),
}


def chunk_document(
    doc_ir: DocumentIR,
    norm_result: NormalizationResult | None = None,
    *,
    strategy: str | None = None,
    config: dict[str, Any] | None = None,
    budget: ChunkBudget | None = None,
) -> list[RichChunk]:
    """Chunk a document using the appropriate domain-adaptive strategy.

    This is the primary entry point for Phase 3 chunking.  It either
    uses the explicitly given *strategy* or auto-selects one via
    :func:`select_chunking_strategy`.

    Args:
        doc_ir: The document's intermediate representation.
        norm_result: Optional normalization result.
        strategy: Explicit strategy name.  If None, auto-selected.
        config: Configuration dict passed to the strategy selector.
        budget: Chunk budget constraints.  If None, uses defaults.

    Returns:
        List of :class:`RichChunk` objects with provenance.

    Raises:
        ValueError: If *strategy* is not a known strategy name.
    """
    budget = budget or ChunkBudget()

    if strategy is None:
        strategy = select_chunking_strategy(doc_ir, config)

    if strategy not in _STRATEGY_DISPATCH:
        raise ValueError(
            f"Unknown chunking strategy: {strategy!r}.  "
            f"Valid: {sorted(_STRATEGY_DISPATCH)}"
        )

    logger.info(
        "Chunking doc %s with strategy '%s'", doc_ir.doc_id, strategy
    )

    chunks = _STRATEGY_DISPATCH[strategy](doc_ir, norm_result, budget)

    logger.info(
        "Produced %d chunks for doc %s (strategy: %s)",
        len(chunks),
        doc_ir.doc_id,
        strategy,
    )

    return chunks


__all__ = [
    # Strategy selector
    "select_chunking_strategy",
    "ALL_STRATEGIES",
    "STRATEGY_HIERARCHICAL_LATEX",
    "STRATEGY_HIERARCHICAL_SECTION",
    "STRATEGY_SEMANTIC_CLUSTER",
    "STRATEGY_STANZA_AWARE",
    "STRATEGY_ENTITY_CENTRIC",
    "STRATEGY_JOINT_CONTEXT",
    # Factory
    "chunk_document",
    # Individual strategies
    "chunk_hierarchical",
    "chunk_semantic_cluster",
    "chunk_stanza_aware",
    "chunk_entity_centric",
    "chunk_joint_context",
    # Utilities
    "ChunkBudget",
    "estimate_tokens",
    "make_chunk_id",
    "split_sentences",
    "create_rich_chunk",
    "merge_small_chunks",
    "sub_chunk_text",
    "extract_entities",
]
