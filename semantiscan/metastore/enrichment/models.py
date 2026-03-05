# semantiscan/metastore/enrichment/models.py
"""
Enrichment framework data models (§70.3).

Defines the core data structures used by the enrichment framework:
    - ``EnrichmentResult``: Output of a single enricher processing one event.
    - ``EnrichmentRunStats``: Aggregate stats from one enrichment run.
    - ``EnrichmentError``: Domain exception for enrichment failures.

References:
    - Spec §70.3: EnrichmentResult
    - Spec §70.4: EnrichmentManager (consumes EnrichmentResult)
    - Spec §72.5: Error Handling & Dead Letters
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EnrichmentResult:
    """Output of a single enricher processing one event.

    Enrichers return ``EnrichmentResult`` objects rather than writing
    to the MetaStore directly.  The ``EnrichmentManager`` handles
    batching, transactional writes, error isolation, and checkpoint
    management.

    Attributes:
        entities: New entities to upsert (list of entity dicts).
        facts: New facts to add (list of fact dicts).
        edges: New edges to add (list of edge dicts).
        events: Follow-up events to emit (optional; for chaining enrichers).
        skipped: If True, the enricher chose to skip this event
            (e.g., non-code chunk for a code-only enricher).
        error: If not None, describes a non-fatal error encountered
            during processing.  The manager may dead-letter the event.
    """

    entities: list[dict[str, Any]] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    skipped: bool = False
    error: str | None = None

    @property
    def is_empty(self) -> bool:
        """True if no entities, facts, or edges were produced."""
        return not self.entities and not self.facts and not self.edges

    @property
    def stats(self) -> dict[str, int]:
        """Counts of produced artifacts."""
        return {
            "entities": len(self.entities),
            "facts": len(self.facts),
            "edges": len(self.edges),
            "events": len(self.events),
        }


@dataclass
class EnrichmentRunStats:
    """Aggregate statistics from one enrichment run (``run_once`` or ``replay``).

    Attributes:
        enricher_stats: Per-enricher breakdown
            ``{enricher_name: {"processed": int, "skipped": int,
            "errors": int, "entities": int, "facts": int, "edges": int}}``.
        total_processed: Total events dispatched across all enrichers.
        total_skipped: Events skipped (enricher returned ``skipped=True``).
        total_errors: Events that produced non-fatal errors.
        dead_lettered: Events sent to the dead-letter store.
    """

    enricher_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    total_processed: int = 0
    total_skipped: int = 0
    total_errors: int = 0
    dead_lettered: int = 0

    def merge(self, enricher_name: str, result: EnrichmentResult) -> None:
        """Merge a single result into the running stats.

        Args:
            enricher_name: Name of the enricher that produced the result.
            result: The ``EnrichmentResult`` to account for.
        """
        entry = self.enricher_stats.setdefault(
            enricher_name,
            {
                "processed": 0,
                "skipped": 0,
                "errors": 0,
                "entities": 0,
                "facts": 0,
                "edges": 0,
            },
        )

        if result.skipped:
            entry["skipped"] += 1
            self.total_skipped += 1
        elif result.error is not None:
            entry["errors"] += 1
            self.total_errors += 1
        else:
            entry["processed"] += 1
            entry["entities"] += len(result.entities)
            entry["facts"] += len(result.facts)
            entry["edges"] += len(result.edges)
            self.total_processed += 1


class EnrichmentError(Exception):
    """Domain exception for enrichment failures.

    Attributes:
        enricher_name: Name of the enricher that failed.
        event_id: Event that triggered the failure.
        message: Human-readable error description.
        retriable: Whether the error is transient (e.g., timeout).
    """

    def __init__(
        self,
        message: str,
        *,
        enricher_name: str = "",
        event_id: int | str = 0,
        retriable: bool = False,
    ) -> None:
        super().__init__(message)
        self.enricher_name = enricher_name
        self.event_id = event_id
        self.retriable = retriable
