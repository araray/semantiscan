# semantiscan/ingestion/chunking/strategy_selector.py
"""
Domain-adaptive chunking strategy selector.

Inspects document structure, collection-name conventions, and explicit
config overrides to select the optimal chunking strategy for a given
:class:`~semantiscan.ingestion.models.DocumentIR`.

Strategy selection priority:

1. Explicit user override via ``config["document"]["chunking_strategy"]``
2. Collection-name keyword hints (e.g., ``"arxiv"`` → hierarchical_latex)
3. Structural heuristics from DocumentIR block-type distributions

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §10.1

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
from typing import Any

from semantiscan.ingestion.models import BlockType, DocumentIR

logger = logging.getLogger(__name__)


# ── Strategy name constants ──────────────────────────────────────────────────

STRATEGY_HIERARCHICAL_LATEX = "hierarchical_latex"
STRATEGY_HIERARCHICAL_SECTION = "hierarchical_section"
STRATEGY_SEMANTIC_CLUSTER = "semantic_cluster"
STRATEGY_STANZA_AWARE = "stanza_aware"
STRATEGY_ENTITY_CENTRIC = "entity_centric"
STRATEGY_JOINT_CONTEXT = "joint_context"

ALL_STRATEGIES = frozenset({
    STRATEGY_HIERARCHICAL_LATEX,
    STRATEGY_HIERARCHICAL_SECTION,
    STRATEGY_SEMANTIC_CLUSTER,
    STRATEGY_STANZA_AWARE,
    STRATEGY_ENTITY_CENTRIC,
    STRATEGY_JOINT_CONTEXT,
})


# ── Collection-name keyword maps ─────────────────────────────────────────────

_COLLECTION_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("novel", "literature", "fiction"), STRATEGY_SEMANTIC_CLUSTER),
    (("poetry", "poems", "verse"), STRATEGY_STANZA_AWARE),
    (("science", "math", "physics", "arxiv", "latex", "theorem"), STRATEGY_HIERARCHICAL_LATEX),
    (("medical", "chemistry", "pharma", "clinical", "drug"), STRATEGY_ENTITY_CENTRIC),
]


def select_chunking_strategy(
    doc_ir: DocumentIR,
    config: dict[str, Any] | None = None,
) -> str:
    """Select the best chunking strategy for a document.

    Uses document metadata, structural signals, and config hints.
    The decision flow matches the spec §10.1 exactly:

    1. Explicit user override from config
    2. Collection-name keyword matching
    3. Structural heuristics from DocumentIR block-type distribution

    Args:
        doc_ir: The document's intermediate representation.
        config: Optional configuration dict.  Expected shape::

            {
                "document": {"chunking_strategy": "<override>"},
                "collection": "<collection_name>",
            }

    Returns:
        Strategy name string (one of the ``STRATEGY_*`` constants).
    """
    config = config or {}

    # ── 1. Explicit user override ────────────────────────────────
    doc_config = config.get("document", {})
    if isinstance(doc_config, dict):
        explicit = doc_config.get("chunking_strategy")
        if explicit and isinstance(explicit, str):
            strategy = explicit.strip().lower()
            if strategy in ALL_STRATEGIES:
                logger.info(
                    "Strategy override: %s (explicit config)", strategy
                )
                return strategy
            logger.warning(
                "Unknown chunking strategy override '%s'; falling through "
                "to auto-detection.  Valid strategies: %s",
                explicit,
                sorted(ALL_STRATEGIES),
            )

    # ── 2. Collection-name hints ─────────────────────────────────
    collection = str(config.get("collection", "")).lower()
    if collection:
        for keywords, strategy in _COLLECTION_HINTS:
            if any(kw in collection for kw in keywords):
                logger.info(
                    "Strategy from collection hint '%s': %s",
                    collection,
                    strategy,
                )
                return strategy

    # ── 3. Structural heuristics from DocumentIR ─────────────────
    all_blocks = doc_ir.all_blocks()

    has_equations = any(b.block_type == BlockType.EQUATION for b in all_blocks)
    has_headings = any(b.block_type == BlockType.HEADING for b in all_blocks)
    has_stanzas = any(b.block_type == BlockType.STANZA for b in all_blocks)
    has_tables = any(b.block_type == BlockType.TABLE for b in all_blocks)

    # Check for figure references in text (multimodal signal)
    has_figure_refs = any(
        b.asset_refs for b in all_blocks
    )

    if has_stanzas:
        logger.info("Strategy from structure: stanza_aware (stanza blocks detected)")
        return STRATEGY_STANZA_AWARE

    if has_equations and has_headings:
        logger.info(
            "Strategy from structure: hierarchical_latex "
            "(equations + headings detected)"
        )
        return STRATEGY_HIERARCHICAL_LATEX

    # Multimodal documents with lots of figure refs → joint context
    if has_figure_refs and has_headings:
        figure_ref_count = sum(1 for b in all_blocks if b.asset_refs)
        text_block_count = sum(
            1 for b in all_blocks
            if b.block_type == BlockType.PARAGRAPH
        )
        # If ≥20% of content references figures, use joint context
        if text_block_count > 0 and figure_ref_count / text_block_count >= 0.2:
            logger.info(
                "Strategy from structure: joint_context "
                "(%.0f%% figure references)",
                100 * figure_ref_count / text_block_count,
            )
            return STRATEGY_JOINT_CONTEXT

    if has_headings:
        logger.info(
            "Strategy from structure: hierarchical_section "
            "(headings detected, no equations)"
        )
        return STRATEGY_HIERARCHICAL_SECTION

    logger.info(
        "Strategy from structure: semantic_cluster (default fallback)"
    )
    return STRATEGY_SEMANTIC_CLUSTER
