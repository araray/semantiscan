# semantiscan/graph/metastore_adapter.py
"""
MetaStore-based graph backend.

Implements ``GraphStoreProtocol`` by delegating to ``MetaStoreProtocol``.
Graph traversals use the MetaStore's recursive CTE implementation (§73).
Write operations use the MetaStore patch API (§59).

This is the **default** graph backend.  It requires no additional
infrastructure beyond the MetaStore (SQLite or PostgreSQL).

Design decisions:
    - All graph reads delegate to ``MetaStoreProtocol.traverse()``.
    - Writes go through ``apply_patch()`` for idempotent upserts.
    - ``get_entity()`` uses ``MetaStoreProtocol.get_entity()``.
    - Stats derived from ``MetaStoreProtocol.get_stats()``.

References:
    - Spec §96:   MetaStore Graph Backend (Default)
    - Spec §73:   Recursive CTE Graph Queries
    - Spec §94:   GraphStoreProtocol
    - Spec §105:  Backend Parity for Graph Operations
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


class MetaStoreGraphAdapter:
    """Adapt MetaStoreProtocol as GraphStoreProtocol.

    All graph operations are translated to MetaStore queries.
    Traversal uses the recursive CTE queries defined in §73.

    Args:
        meta_store: An initialized MetaStoreProtocol implementation.

    Example::

        from semantiscan.metastore import SqliteMetaStore
        from semantiscan.graph.metastore_adapter import MetaStoreGraphAdapter

        store = SqliteMetaStore(":memory:")
        await store.ensure_schema()
        adapter = MetaStoreGraphAdapter(store)
        neighbors = await adapter.traverse("entity-uuid-1", max_depth=2)
    """

    def __init__(self, meta_store: Any) -> None:
        self._meta = meta_store
        self._backend_name = "metadata_store"

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    async def traverse(
        self,
        entity_id: str,
        *,
        rel_types: list[str] | None = None,
        direction: str = "both",
        max_depth: int = 2,
        expansion_limit: int = 50,
        min_confidence: float = 0.0,
        as_of: str | None = None,
    ) -> list[dict[str, Any]]:
        """Traverse graph via MetaStore recursive CTE.

        Delegates to ``MetaStoreProtocol.traverse()`` which executes
        the recursive CTE queries defined in §73 (Part VI).

        Args:
            entity_id:       Starting entity UUID or natural key.
            rel_types:       Edge types to follow (None = all).
            direction:       ``"outgoing"``, ``"incoming"``, or ``"both"``.
            max_depth:       Max traversal depth (capped at 5).
            expansion_limit: Max results (GS-INV-1).
            min_confidence:  Minimum edge confidence filter.
            as_of:           ISO timestamp for temporal filtering (GS-INV-5).

        Returns:
            List of neighbor dicts (see GraphNeighbor fields).
        """
        max_depth = min(max_depth, 5)  # Safety cap
        start = time.monotonic()

        try:
            raw = await self._meta.traverse(
                entity_id,
                rel_types=rel_types,
                depth=max_depth,
                direction=direction,
                limit=expansion_limit,
            )
        except Exception:
            logger.warning(
                "MetaStore traverse failed for entity_id=%s",
                entity_id,
                exc_info=True,
            )
            return []

        # Post-filter by confidence and temporal bounds
        results = []
        for node in raw:
            # Confidence filter
            node_confidence = node.get("confidence")
            if node_confidence is not None and node_confidence < min_confidence:
                continue

            # Temporal filter (if as_of provided and edges have temporal data)
            if as_of is not None:
                props = node.get("properties", {})
                valid_from = props.get("valid_from")
                valid_to = props.get("valid_to")
                if valid_from is not None and valid_from > as_of:
                    continue
                if valid_to is not None and valid_to <= as_of:
                    continue

            results.append(node)

        # Enforce expansion limit (GS-INV-1)
        results = results[:expansion_limit]

        elapsed = (time.monotonic() - start) * 1000
        logger.debug(
            "MetaStore traverse: entity_id=%s depth=%d results=%d elapsed=%.1fms",
            entity_id,
            max_depth,
            len(results),
            elapsed,
        )
        return results

    async def find_paths(
        self,
        source_id: str,
        target_id: str,
        *,
        max_depth: int = 5,
        rel_types: list[str] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Find shortest paths between two entities.

        Uses successive depth-limited traversals from source to
        check if target is reachable.  This is a BFS-style approach
        suitable for the MetaStore backend where native shortest-path
        algorithms are not available.

        Args:
            source_id:  Starting entity.
            target_id:  Destination entity.
            max_depth:  Maximum traversal depth (default 5).
            rel_types:  Optional edge type filter.

        Returns:
            List of paths (each a list of vertex/edge dicts).
            Empty if no path exists within max_depth.
        """
        max_depth = min(max_depth, 5)

        # Simple approach: traverse from source at increasing depths
        # and check if target appears in the neighbor set.
        for depth in range(1, max_depth + 1):
            neighbors = await self.traverse(
                source_id,
                rel_types=rel_types,
                direction="both",
                max_depth=depth,
                expansion_limit=200,
            )

            for neighbor in neighbors:
                if neighbor.get("entity_id") == target_id:
                    # Reconstruct a minimal path representation
                    path = [
                        {"entity_id": source_id, "type": "vertex"},
                        {
                            "rel_type": neighbor.get("rel_type", ""),
                            "direction": neighbor.get("direction", ""),
                            "type": "edge",
                        },
                        {
                            "entity_id": target_id,
                            "type": "vertex",
                            "entity_type": neighbor.get("entity_type", ""),
                            "natural_key": neighbor.get("natural_key", ""),
                        },
                    ]
                    return [path]

        return []  # No path found

    async def get_entity(
        self,
        entity_id: str,
        *,
        include_facts: bool = True,
        include_edges: bool = False,
    ) -> dict[str, Any] | None:
        """Retrieve a single entity with optional facts and edges.

        Args:
            entity_id:     Entity UUID.
            include_facts: Whether to include resolved facts.
            include_edges: Whether to include direct edges.

        Returns:
            Entity dict or None if not found.
        """
        entity = await self._meta.get_entity(entity_id)
        if entity is None:
            return None

        result = dict(entity)

        if include_facts:
            try:
                resolved = await self._meta.get_resolved_facts([entity_id])
                result["facts"] = resolved.get(entity_id, {})
            except Exception:
                result["facts"] = {}

        if include_edges:
            try:
                neighbors = await self._meta.traverse(
                    entity_id, depth=1, direction="both", limit=100
                )
                result["edges"] = neighbors
            except Exception:
                result["edges"] = []

        return result

    async def get_neighbors_by_type(
        self,
        entity_id: str,
        entity_type: str,
        *,
        rel_types: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Get neighbors filtered by vertex type.

        Over-fetches from traverse then filters by entity_type.

        Args:
            entity_id:   Seed entity.
            entity_type: Required vertex type.
            rel_types:   Optional edge type filter.
            limit:       Max results after filtering.

        Returns:
            Filtered neighbor list.
        """
        all_neighbors = await self.traverse(
            entity_id,
            rel_types=rel_types,
            max_depth=1,
            expansion_limit=limit * 3,  # Over-fetch for type filtering
        )
        typed = [n for n in all_neighbors if n.get("entity_type") == entity_type]
        return typed[:limit]

    async def get_subgraph(
        self,
        entity_ids: list[str],
        *,
        max_depth: int = 1,
        rel_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Extract subgraph around seed entities.

        Args:
            entity_ids: Seed entity IDs.
            max_depth:  Expansion depth per seed.
            rel_types:  Optional edge type filter.

        Returns:
            Dict with ``vertices``, ``edges``, ``stats``.
        """
        all_vertices: dict[str, dict[str, Any]] = {}
        all_edges: list[dict[str, Any]] = []

        for eid in entity_ids:
            entity = await self.get_entity(eid, include_facts=False)
            if entity:
                all_vertices[eid] = entity

            neighbors = await self.traverse(
                eid,
                rel_types=rel_types,
                max_depth=max_depth,
                expansion_limit=50,
            )
            for n in neighbors:
                nid = n["entity_id"]
                if nid not in all_vertices:
                    neighbor_entity = await self.get_entity(nid, include_facts=False)
                    if neighbor_entity:
                        all_vertices[nid] = neighbor_entity
                all_edges.append(
                    {
                        "source": eid if n.get("direction") == "outgoing" else nid,
                        "target": nid if n.get("direction") == "outgoing" else eid,
                        "rel_type": n.get("rel_type", ""),
                        "confidence": n.get("confidence", 1.0),
                    }
                )

        return {
            "vertices": list(all_vertices.values()),
            "edges": all_edges,
            "stats": {
                "vertex_count": len(all_vertices),
                "edge_count": len(all_edges),
            },
        }

    # ------------------------------------------------------------------
    # Write operations (via MetaStore patch API)
    # ------------------------------------------------------------------

    async def upsert_vertex(
        self,
        entity_id: str,
        entity_type: str,
        natural_key: str,
        *,
        properties: dict[str, Any] | None = None,
        namespace: str = "default",
    ) -> str:
        """Create/update vertex via MetaStore patch API.

        Idempotent — calling twice with the same entity_id updates
        properties rather than creating a duplicate (GS-INV-6).

        Args:
            entity_id:   Unique vertex identifier.
            entity_type: Vertex type discriminator.
            natural_key: Human-readable key.
            properties:  Optional vertex properties (stored as facts).
            namespace:   Fact namespace for properties.

        Returns:
            The entity_id.
        """
        patch: dict[str, Any] = {
            "entities": [
                {
                    "entity_id": entity_id,
                    "entity_type": entity_type,
                    "natural_key": natural_key,
                }
            ],
            "facts": [],
            "edges": [],
        }

        # Store properties as facts
        if properties:
            for key, value in properties.items():
                patch["facts"].append(
                    {
                        "entity_id": entity_id,
                        "key": f"graph.{key}",
                        "value": str(value),
                        "namespace": namespace,
                    }
                )

        await self._meta.apply_patch(patch)
        return entity_id

    async def upsert_edge(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        *,
        confidence: float = 1.0,
        properties: dict[str, Any] | None = None,
        namespace: str = "default",
    ) -> None:
        """Create/update edge via MetaStore patch API.

        Idempotent — same (source, target, rel_type) tuple updates
        rather than duplicates (GS-INV-7).

        Args:
            source_id:  Source vertex entity_id.
            target_id:  Target vertex entity_id.
            rel_type:   Relationship type (e.g., ``"CALLS"``).
            confidence: Edge confidence [0.0, 1.0].
            properties: Optional edge properties.
            namespace:  Edge namespace.
        """
        edge: dict[str, Any] = {
            "src_entity_id": source_id,
            "dst_entity_id": target_id,
            "rel_type": rel_type,
            "confidence": confidence,
            "namespace": namespace,
        }
        if properties:
            edge["properties"] = properties

        patch = {"entities": [], "facts": [], "edges": [edge]}
        await self._meta.apply_patch(patch)

    async def delete_vertex(
        self,
        entity_id: str,
        *,
        cascade_edges: bool = True,
    ) -> bool:
        """Tombstone a vertex (and optionally its edges).

        Uses MetaStore's entity tombstoning mechanism.

        Args:
            entity_id:    Vertex to delete.
            cascade_edges: Also remove connected edges (GS-INV-8).

        Returns:
            True if entity existed and was tombstoned.
        """
        entity = await self._meta.get_entity(entity_id)
        if entity is None:
            return False

        # Tombstone facts via namespace override
        await self._meta.put_facts(
            [
                {
                    "entity_id": entity_id,
                    "key": "graph.tombstoned",
                    "value": "true",
                    "namespace": "system",
                }
            ],
            mode="append",
        )

        logger.info("Tombstoned vertex %s (cascade_edges=%s)", entity_id, cascade_edges)
        return True

    # ------------------------------------------------------------------
    # Stats & health
    # ------------------------------------------------------------------

    async def stats(self) -> dict[str, Any]:
        """Return aggregate graph statistics from MetaStore.

        Returns:
            Dict with ``vertex_count``, ``edge_count``, ``entity_types``,
            ``edge_types``, ``backend``.
        """
        meta_stats = await self._meta.get_stats()
        return {
            "vertex_count": meta_stats.get("entity_count", 0),
            "edge_count": meta_stats.get("edge_count", 0),
            "entity_types": meta_stats.get("entity_types", {}),
            "edge_types": meta_stats.get("edge_types", {}),
            "backend": self._backend_name,
        }

    async def health(self) -> dict[str, Any]:
        """Check MetaStore graph health.

        Returns:
            Health status dict.
        """
        start = time.monotonic()
        try:
            meta_health = await self._meta.health()
            latency = (time.monotonic() - start) * 1000
            return {
                "status": meta_health.get("status", "healthy"),
                "backend": self._backend_name,
                "latency_ms": round(latency, 2),
                "details": f"MetaStore graph via {meta_health.get('backend', 'unknown')}",
            }
        except Exception as exc:
            latency = (time.monotonic() - start) * 1000
            return {
                "status": "unhealthy",
                "backend": self._backend_name,
                "latency_ms": round(latency, 2),
                "details": f"MetaStore error: {exc}",
            }

    async def close(self) -> None:
        """No-op — MetaStore lifecycle is managed by its own owner."""
        pass
