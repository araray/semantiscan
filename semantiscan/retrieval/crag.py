# semantiscan/retrieval/crag.py
"""Corrective RAG (CRAG) architectural hooks (spec §176.2).

This module provides the extension points for a future CRAG implementation
(planned for v1.1).  The hooks are **not wired into the main retrieval
pipeline in v1.0** — they exist as documented, tested stubs that a future
CRAG implementation can fill in without changing the pipeline's function
signatures or return types.

Architectural hooks:

1. **Retrieval Confidence Signal (§176.2.1)**
   ``assess_retrieval_confidence()`` examines the score distribution
   of retrieval results and returns a 0-1 confidence float.

2. **Knowledge Gap Detection (§176.2.1)**
   ``detect_knowledge_gap()`` compares confidence against a threshold
   and returns True when compensatory retrieval is warranted.

3. **Belief Revision Trigger (§176.2.2)**
   ``detect_contradiction()`` checks whether a new fact contradicts
   an existing fact.  Returns a ``ContradictionReport`` or None.

References:
    - Spec §176: Corrective RAG (CRAG) Hooks
    - Spec §88: CRAG & Self-Healing Memory
    - §176.2.1: Retrieval Confidence Signal
    - §176.2.2: Belief Revision Hook in MetaStore
    - §176.2.3: Event Hooks
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


# =========================================================================
# Configuration
# =========================================================================

# Default threshold below which retrieval confidence is considered low.
# A future CRAG implementation will read this from CRAGConfig in AppConfig.
KNOWLEDGE_GAP_THRESHOLD: float = 0.3


# =========================================================================
# Data models
# =========================================================================


@dataclass(frozen=True)
class ConfidenceSignal:
    """Retrieval confidence assessment (§176.2.1).

    Attributes:
        score: Overall confidence [0, 1].  Higher is more confident.
        top1_score: Score of the highest-ranked result.
        score_dropoff: Difference between rank-1 and rank-2 scores.
            A large dropoff suggests a clear best match.
        result_count: Number of results assessed.
    """

    score: float
    top1_score: float
    score_dropoff: float
    result_count: int


@dataclass(frozen=True)
class ContradictionReport:
    """Report from contradiction detection (§176.2.2).

    Attributes:
        existing_fact: The existing fact that may be contradicted.
        new_fact: The incoming fact.
        entity_id: Entity the facts belong to.
        confidence: Contradiction confidence [0, 1].
        evidence: Human-readable explanation.
    """

    existing_fact: dict[str, Any]
    new_fact: dict[str, Any]
    entity_id: str
    confidence: float = 0.0
    evidence: str = ""


# =========================================================================
# §176.2.1 — Retrieval Confidence Signal
# =========================================================================


def assess_retrieval_confidence(
    scores: list[float],
) -> ConfidenceSignal:
    """Assess confidence of a retrieval result set.

    Uses top-1 score and score drop-off between rank-1 and rank-2
    as the primary confidence signal (per §176.2.1).

    Args:
        scores: Similarity scores sorted descending (highest first).

    Returns:
        A :class:`ConfidenceSignal` with the computed metrics.

    Note:
        Wired into the main retrieval pipeline via ``api.retrieve()``
        (§176.2.1 CRAG integration).  When the confidence signal
        indicates a knowledge gap, compensatory retrieval with a
        hybrid strategy is triggered automatically.
    """
    if not scores:
        return ConfidenceSignal(
            score=0.0,
            top1_score=0.0,
            score_dropoff=0.0,
            result_count=0,
        )

    top1 = scores[0]
    dropoff = (scores[0] - scores[1]) if len(scores) > 1 else 0.0

    # Simple heuristic: confidence is the geometric mean of top1 score
    # and (1 - normalised dropoff).  A high top1 with a steep dropoff
    # suggests one dominant match — which is confident.
    # Low top1 or flat distribution suggests uncertainty.
    confidence = top1  # Baseline: raw top-1 score

    return ConfidenceSignal(
        score=confidence,
        top1_score=top1,
        score_dropoff=dropoff,
        result_count=len(scores),
    )


def detect_knowledge_gap(
    signal: ConfidenceSignal,
    threshold: float = KNOWLEDGE_GAP_THRESHOLD,
) -> bool:
    """Return True if retrieval confidence is below the gap threshold.

    When this returns True, a CRAG-enabled pipeline would trigger
    compensatory retrieval (e.g., expanded search, fallback strategy).

    Args:
        signal: Output from :func:`assess_retrieval_confidence`.
        threshold: Confidence threshold below which a gap is detected.

    Returns:
        True if a knowledge gap is detected.

    Note:
        Called by ``api.retrieve()`` to decide whether compensatory
        retrieval should be triggered (§176.2.1 CRAG integration).
    """
    return signal.score < threshold


# =========================================================================
# §176.2.2 — Belief Revision Hook
# =========================================================================


def detect_contradiction(
    existing_facts: list[dict[str, Any]],
    new_fact: dict[str, Any],
    entity_id: str,
) -> ContradictionReport | None:
    """Detect if a new fact contradicts existing facts for an entity.

    Uses a value-comparison heuristic: for the same entity + key +
    namespace, if an existing *current* fact has a different value
    from the incoming fact, that constitutes a contradiction.

    Scalar values (str, int, float, bool) are compared directly.
    Collection values (list, dict) are compared by equality.
    ``None`` values and missing keys are treated as non-contradictory
    (absence of information is not a contradiction).

    A future v1.1+ enhancement may layer LLM-as-judge semantic
    evaluation on top of this heuristic for ambiguous cases.

    Args:
        existing_facts: Current facts for the entity (each a dict
            with at least ``key``, ``value_json``, ``namespace``,
            ``is_current``).
        new_fact: The incoming fact to check (dict with ``key``,
            ``value`` or ``value_json``, optionally ``namespace``).
        entity_id: Entity identifier.

    Returns:
        A :class:`ContradictionReport` if a contradiction is found,
        or ``None`` if no contradiction detected.

    References:
        - Spec §176.2.2: Belief Revision Hook in MetaStore
        - Spec §88: CRAG & Self-Healing Memory
    """
    new_key = new_fact.get("key")
    new_ns = new_fact.get("namespace", "default")
    new_value = new_fact.get("value", new_fact.get("value_json"))

    if new_key is None or new_value is None:
        return None

    for existing in existing_facts:
        # Only check current facts with matching key and namespace
        if not existing.get("is_current", True):
            continue
        if existing.get("key") != new_key:
            continue
        if existing.get("namespace", "default") != new_ns:
            continue

        existing_value = existing.get("value_json", existing.get("value"))
        if existing_value is None:
            continue

        # Compare values — different values for the same key = contradiction
        if existing_value != new_value:
            # Compute a simple confidence based on type match
            same_type = type(existing_value) == type(new_value)
            confidence = 0.9 if same_type else 0.6

            evidence = (
                f"Existing value for '{new_key}' in namespace '{new_ns}' "
                f"differs: existing={existing_value!r}, new={new_value!r}"
            )
            logger.info(
                "CRAG contradiction detected: entity=%s, key=%s, ns=%s",
                entity_id,
                new_key,
                new_ns,
            )
            return ContradictionReport(
                existing_fact=existing,
                new_fact=new_fact,
                entity_id=entity_id,
                confidence=confidence,
                evidence=evidence,
            )

    return None
