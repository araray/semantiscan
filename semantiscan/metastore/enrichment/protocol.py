# semantiscan/metastore/enrichment/protocol.py
"""
Enricher protocol definition (§70.2 — Extended).

The ``EnricherProtocol`` is the contract that all enrichers must satisfy.
Enrichers consume events from the MetaStore event log and produce
``EnrichmentResult`` objects.  The ``EnrichmentManager`` handles
writing results and managing checkpoints.

Design notes:
    - Enrichers **must not** write directly to the MetaStore.
    - Each enricher declares the event types it subscribes to.
    - The ``version`` property enables provenance tracking.
    - ``initialize()`` / ``close()`` support resource lifecycle.

References:
    - Spec §58.4: Original EnricherProtocol
    - Spec §70.2: Extended protocol with lifecycle + metadata
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .models import EnrichmentResult


@runtime_checkable
class EnricherProtocol(Protocol):
    """Protocol for metadata enrichers.

    Enrichers consume events from the MetaStore event log and produce
    facts, edges, and/or entities that enrich the knowledge graph.

    Minimal implementation example::

        class MyEnricher:
            name = "my_enricher"
            namespace = "custom"
            event_types = ["CHUNK_INGESTED"]
            version = "1.0.0"

            async def process(self, event_payload: dict) -> EnrichmentResult:
                return EnrichmentResult(
                    facts=[{"entity_id": ..., "key": "my.fact", ...}]
                )

            async def initialize(self) -> None:
                pass

            async def close(self) -> None:
                pass
    """

    @property
    def name(self) -> str:
        """Unique enricher name (e.g., ``'parser_treesitter'``).

        Used for checkpoint storage, logging, and registration dedup.
        """
        ...

    @property
    def namespace(self) -> str:
        """Namespace under which this enricher stores facts.

        Maps to the MetaStore namespace priority hierarchy (§57):
        ``human > policy > sast > parser > git > llm > default``.
        """
        ...

    @property
    def event_types(self) -> list[str]:
        """Event types this enricher subscribes to.

        Example: ``["CHUNK_INGESTED"]`` or ``["ENTITY_CREATED", "EDGE_ADDED"]``.
        The ``EnrichmentManager`` only dispatches matching events.
        """
        ...

    @property
    def version(self) -> str:
        """Enricher version string for provenance tracking.

        Stored alongside checkpoint data.  Version bumps may trigger
        automatic replay (if configured).
        """
        ...

    async def process(self, event_payload: dict[str, Any]) -> EnrichmentResult:
        """Process a single event and return enrichment results.

        The enricher should **not** write directly to the MetaStore.
        Instead, it returns an ``EnrichmentResult`` containing the
        entities, facts, and edges to be written.  The
        ``EnrichmentManager`` handles actual writes (enabling batching,
        error isolation, and retries).

        Args:
            event_payload: The JSON payload from the event (the dict
                stored in ``meta_events.payload``).

        Returns:
            ``EnrichmentResult`` with produced artifacts.

        Raises:
            EnrichmentError: If processing fails irrecoverably.
        """
        ...

    async def initialize(self) -> None:
        """Initialize enricher resources (models, parsers, connections).

        Called once when the enricher is registered with the manager.
        """
        ...

    async def close(self) -> None:
        """Release enricher resources.

        Called during graceful shutdown.
        """
        ...
