# semantiscan/graph/sync_enricher.py
"""
Graph synchronization enricher.

Consumes MetaStore events and projects entities/edges into ArangoDB.
Registered as a background enricher with the ``EnrichmentManager``
(§70–72).  Only active when ``graph.backend = "arangodb"``.

Event mapping::

    ENTITY_CREATED  → upsert_vertex()
    ENTITY_UPDATED  → upsert_vertex() (merge properties)
    FACT_ADDED      → upsert_vertex() (update vertex properties)
    EDGE_ADDED      → upsert_edge()
    ENTITY_TOMBSTONED → delete_vertex()

Consistency model (§99.3):
    - **Eventual consistency** — ArangoDB is a read-optimized projection
      of the MetaStore's entity/edge graph.
    - Sync delay bounded by the enrichment poll interval
      (``graph.sync.poll_interval_seconds``, default 5s).
    - MetaStore is always the source of truth.

References:
    - Spec §99:  Graph Data Synchronization
    - Spec §99.2: Event-Driven Sync Pipeline
    - Spec §99.3: Sync State & Consistency
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class GraphSyncEnricher:
    """Sync MetaStore events to ArangoDB graph backend.

    Enricher protocol compliance:
        - ``name``:        ``"graph_sync"``
        - ``description``: Human-readable purpose
        - ``mode``:        background (poll-based)
        - ``idempotent``:  yes (upsert semantics)
        - ``checkpoint``:  stored as MetaStore fact on system entity

    Args:
        arango_adapter: An initialized ``ArangoDBAdapter`` instance.

    Example::

        enricher = GraphSyncEnricher(arango_adapter)
        result = await enricher.process({
            "event_type": "ENTITY_CREATED",
            "event_id": "evt-001",
            "payload": {
                "entity_id": "fn-uuid",
                "entity_type": "function",
                "natural_key": "auth.py::login",
            },
        })
    """

    name: str = "graph_sync"
    description: str = "Synchronize MetaStore entities/edges to ArangoDB"

    def __init__(self, arango_adapter: Any) -> None:
        self._arango = arango_adapter
        self._processed_count: int = 0

    async def process(self, event: dict[str, Any]) -> dict[str, Any]:
        """Process a single MetaStore event.

        Maps event types to ArangoDB upsert/delete operations.
        Unknown event types are silently skipped (idempotent no-op).

        Args:
            event: MetaStore event dict with ``event_type``,
                   ``event_id``, and ``payload`` keys.

        Returns:
            EnrichmentResult-compatible dict with ``facts``,
            ``edges``, ``skipped``, and optional ``error`` keys.
        """
        event_type = event.get("event_type", "")
        payload = event.get("payload", {})

        try:
            if event_type in ("ENTITY_CREATED", "ENTITY_UPDATED"):
                await self._arango.upsert_vertex(
                    entity_id=payload["entity_id"],
                    entity_type=payload.get("entity_type", "unknown"),
                    natural_key=payload.get("natural_key", ""),
                    properties=payload.get("properties", {}),
                    namespace=payload.get("namespace", "default"),
                )
                self._processed_count += 1

            elif event_type == "EDGE_ADDED":
                await self._arango.upsert_edge(
                    source_id=payload["source_entity_id"],
                    target_id=payload["target_entity_id"],
                    rel_type=payload.get("rel_type", "RELATED_TO"),
                    confidence=payload.get("confidence", 1.0),
                    properties=payload.get("properties", {}),
                    run_id=payload.get("run_id"),
                )
                self._processed_count += 1

            elif event_type == "FACT_ADDED":
                # Update vertex properties when entity-level facts change
                entity_id = payload.get("entity_id")
                if entity_id:
                    key = payload.get("key", "")
                    value = payload.get("value_json")
                    await self._arango.upsert_vertex(
                        entity_id=entity_id,
                        entity_type="",  # Preserve existing type
                        natural_key="",  # Preserve existing key
                        properties={key: value},
                    )
                    self._processed_count += 1

            elif event_type == "ENTITY_TOMBSTONED":
                entity_id = payload.get("entity_id")
                if entity_id:
                    await self._arango.delete_vertex(entity_id, cascade_edges=True)
                    self._processed_count += 1

            return {"facts": [], "edges": [], "skipped": False}

        except Exception as e:
            logger.error(
                "Graph sync failed for event %s (%s): %s",
                event.get("event_id"),
                event_type,
                e,
            )
            return {
                "facts": [],
                "edges": [],
                "skipped": False,
                "error": str(e),
            }

    @property
    def processed_count(self) -> int:
        """Number of events successfully processed since creation."""
        return self._processed_count
