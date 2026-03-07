# semantiscan/adapters/arangodb_adapter.py
"""
ArangoDB graph backend adapter.

Implements ``GraphStoreProtocol`` using ``python-arango`` for native
graph traversal, AQL queries for shortest-path and subgraph extraction,
and ArangoSearch views for hybrid text/vector queries.

Lifecycle::

    adapter = ArangoDBAdapter(url="http://localhost:8529")
    await adapter.initialize()      # Connect + provision schema
    neighbors = await adapter.traverse("entity-uuid", max_depth=2)
    await adapter.close()            # Release connection

Requires:
    pip install python-arango>=8.0

Configuration:
    [semantiscan.graph]
    backend = "arangodb"
    arangodb_url = "http://localhost:8529"
    arangodb_database = "semantiscan"

Design decisions:
    - Lazy import: ``python-arango`` is imported on first use to keep
      it an optional dependency.  Import failure gives clear guidance.
    - Synchronous client: ``python-arango`` is synchronous; all async
      methods in this adapter call synchronous methods directly.
      For production, consider wrapping with ``asyncio.to_thread()``.
    - Idempotent schema: ``initialize()`` creates database, collections,
      named graph, and indexes only if they don't exist.
    - Upsert via overwrite: ``insert(doc, overwrite=True)`` provides
      atomic upsert semantics (GS-INV-6, GS-INV-7).

References:
    - Spec §97:   ArangoDB Graph Backend (Optional)
    - Spec §98:   The ArangoDB Adapter
    - Spec §94:   GraphStoreProtocol
    - Spec §94.3: Protocol Invariants
    - Spec §105:  Backend Parity for Graph Operations
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy import of python-arango
# ---------------------------------------------------------------------------

_arango = None


def _ensure_arango():
    """Lazy-import python-arango.  Raises ImportError with guidance.

    Returns:
        The ``arango`` module.

    Raises:
        ImportError: If ``python-arango`` is not installed.
    """
    global _arango
    if _arango is None:
        try:
            import arango as _arango_mod

            _arango = _arango_mod
        except ImportError:
            raise ImportError(
                "python-arango is required for the ArangoDB graph backend. "
                "Install with: pip install 'semantiscan[arangodb]' or "
                "pip install python-arango"
            )
    return _arango


# ---------------------------------------------------------------------------
# ArangoDBAdapter
# ---------------------------------------------------------------------------


class ArangoDBAdapter:
    """ArangoDB graph backend implementing GraphStoreProtocol.

    Manages connection lifecycle, schema provisioning (collections,
    graphs, views, indexes), and translates ``GraphStoreProtocol``
    calls into AQL queries.

    Args:
        url:        ArangoDB server URL (e.g., ``"http://localhost:8529"``).
        database:   Database name.  Created if missing.
        username:   Authentication username (default ``"root"``).
        password:   Authentication password (default ``""``).
        graph_name: Named graph to use (default ``"knowledge_graph"``).

    Attributes:
        VERTEX_COLLECTION:    Name of the vertex document collection.
        EDGE_COLLECTION:      Name of the edge collection.
        COMMUNITY_COLLECTION: Name of the community document collection.
        SYNC_STATE_COLLECTION: Name of the sync-state document collection.
        VIEW_NAME:            Name of the ArangoSearch view.

    Example::

        adapter = ArangoDBAdapter(url="http://localhost:8529")
        await adapter.initialize()
        neighbors = await adapter.traverse("fn-uuid", max_depth=2)
        await adapter.close()
    """

    # Collection names (prefixed with ss_ to avoid collisions)
    VERTEX_COLLECTION = "ss_vertices"
    EDGE_COLLECTION = "ss_edges"
    COMMUNITY_COLLECTION = "ss_communities"
    SYNC_STATE_COLLECTION = "ss_sync_state"
    VIEW_NAME = "ss_vertex_view"

    def __init__(
        self,
        url: str,
        database: str = "semantiscan",
        username: str = "root",
        password: str = "",
        graph_name: str = "knowledge_graph",
    ) -> None:
        _ensure_arango()
        self._url = url
        self._database_name = database
        self._username = username
        self._password = password
        self._graph_name = graph_name

        # Connection state (populated by initialize())
        self._client: Any | None = None
        self._db: Any | None = None
        self._graph: Any | None = None

        # Protocol / parity field
        self._backend_name = "arangodb"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Connect to ArangoDB and provision schema.

        Creates database, collections, named graph, and indexes
        if they don't exist.  Fully idempotent.

        Raises:
            ConnectionError: If ArangoDB is unreachable.
        """
        arango = _ensure_arango()
        try:
            self._client = arango.ArangoClient(hosts=self._url)
            sys_db = self._client.db(
                "_system",
                username=self._username,
                password=self._password,
            )

            # Create database if missing
            if not sys_db.has_database(self._database_name):
                sys_db.create_database(self._database_name)
                logger.info("Created ArangoDB database: %s", self._database_name)

            self._db = self._client.db(
                self._database_name,
                username=self._username,
                password=self._password,
            )

            # Provision collections
            self._ensure_collection(self.VERTEX_COLLECTION, edge=False)
            self._ensure_collection(self.EDGE_COLLECTION, edge=True)
            self._ensure_collection(self.COMMUNITY_COLLECTION, edge=False)
            self._ensure_collection(self.SYNC_STATE_COLLECTION, edge=False)

            # Provision named graph
            if not self._db.has_graph(self._graph_name):
                self._graph = self._db.create_graph(
                    self._graph_name,
                    edge_definitions=[
                        {
                            "edge_collection": self.EDGE_COLLECTION,
                            "from_vertex_collections": [self.VERTEX_COLLECTION],
                            "to_vertex_collections": [self.VERTEX_COLLECTION],
                        }
                    ],
                )
                logger.info("Created named graph: %s", self._graph_name)
            else:
                self._graph = self._db.graph(self._graph_name)

            # Provision persistent indexes
            vertices = self._db.collection(self.VERTEX_COLLECTION)
            vertices.add_persistent_index(fields=["entity_type"], name="idx_entity_type")
            vertices.add_persistent_index(
                fields=["natural_key"], name="idx_natural_key", unique=True
            )
            vertices.add_persistent_index(fields=["namespace"], name="idx_namespace")

            edges = self._db.collection(self.EDGE_COLLECTION)
            edges.add_persistent_index(fields=["rel_type"], name="idx_rel_type")

            logger.info(
                "ArangoDB adapter initialized: %s/%s",
                self._url,
                self._database_name,
            )

        except Exception as e:
            raise ConnectionError(f"Failed to connect to ArangoDB at {self._url}: {e}") from e

    async def close(self) -> None:
        """Close ArangoDB client connection.

        Safe to call multiple times.  After closing, all other
        methods will raise until ``initialize()`` is called again.
        """
        if self._client:
            self._client.close()
            self._client = None
            self._db = None
            self._graph = None

    # ------------------------------------------------------------------
    # Read operations — GraphStoreProtocol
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
        """Traverse graph using native AQL graph traversal.

        Uses ``FOR v, e, p IN 1..@max_depth {DIRECTION} @start GRAPH ...``
        for optimal performance on ArangoDB.

        Args:
            entity_id:       Starting entity key (or full ``_id``).
            rel_types:       Edge types to follow (None = all).
            direction:       ``"outgoing"``, ``"incoming"``, or ``"both"``.
            max_depth:       Maximum traversal depth (capped at 5).
            expansion_limit: Maximum results returned (GS-INV-1).
            min_confidence:  Minimum edge confidence filter.
            as_of:           ISO timestamp for temporal filtering (GS-INV-5).

        Returns:
            List of neighbor dicts with GraphNeighbor-compatible fields.
        """
        max_depth = min(max_depth, 5)  # Safety cap

        direction_aql = {
            "outgoing": "OUTBOUND",
            "incoming": "INBOUND",
            "both": "ANY",
        }.get(direction, "ANY")

        vertex_id = self._to_vertex_id(entity_id)
        start = time.monotonic()

        bind_vars: dict[str, Any] = {
            "start_vertex": vertex_id,
            "max_depth": max_depth,
            "min_confidence": min_confidence,
            "expansion_limit": expansion_limit,
        }

        # Build filter clause
        filters = ["e.confidence >= @min_confidence"]
        if rel_types:
            filters.append("e.rel_type IN @rel_types")
            bind_vars["rel_types"] = rel_types
        if as_of:
            filters.append("(e.valid_from == null OR e.valid_from <= @as_of)")
            filters.append("(e.valid_to == null OR e.valid_to > @as_of)")
            bind_vars["as_of"] = as_of

        filter_clause = " AND ".join(filters)

        # NOTE: ArangoDB AQL uses curly braces for objects.  We use
        # double braces {{}} in the f-string to emit literal braces.
        aql = f"""
        FOR v, e, p IN 1..@max_depth {direction_aql} @start_vertex
            GRAPH '{self._graph_name}'
            FILTER {filter_clause}
            LIMIT @expansion_limit
            RETURN {{
                entity_id: v._key,
                natural_key: v.natural_key,
                entity_type: v.entity_type,
                display_name: v.display_name OR v.natural_key,
                rel_type: e.rel_type,
                direction: e._from == @start_vertex ? "outgoing" : "incoming",
                depth: LENGTH(p.edges),
                confidence: e.confidence,
                properties: MERGE(
                    v.properties OR {{}},
                    {{ edge_properties: e.properties OR {{}} }}
                ),
                content: v.content,
                content_preview: LEFT(v.content, 200)
            }}
        """

        try:
            cursor = self._db.aql.execute(aql, bind_vars=bind_vars)
            results = list(cursor)
        except Exception:
            logger.warning(
                "ArangoDB traverse failed for entity_id=%s",
                entity_id,
                exc_info=True,
            )
            return []

        elapsed = (time.monotonic() - start) * 1000
        logger.debug(
            "ArangoDB traverse: entity_id=%s depth=%d results=%d elapsed=%.1fms",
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
        """Find shortest paths using AQL ``SHORTEST_PATH``.

        Native ArangoDB shortest-path is significantly faster than
        the iterative BFS used by MetaStoreGraphAdapter.

        Args:
            source_id: Starting entity key.
            target_id: Destination entity key.
            max_depth: Maximum path length (informational; ArangoDB
                       ``SHORTEST_PATH`` always finds the shortest).
            rel_types: Optional edge type filter.

        Returns:
            List containing at most one path (the shortest), where
            each path is a list of alternating vertex/edge dicts.
            Empty list if no path exists.
        """
        source_vid = self._to_vertex_id(source_id)
        target_vid = self._to_vertex_id(target_id)

        bind_vars: dict[str, Any] = {
            "source": source_vid,
            "target": target_vid,
        }

        filter_clause = ""
        if rel_types:
            filter_clause = "FILTER e.rel_type IN @rel_types"
            bind_vars["rel_types"] = rel_types

        aql = f"""
        FOR v, e IN ANY SHORTEST_PATH @source TO @target
            GRAPH '{self._graph_name}'
            {filter_clause}
            RETURN {{ vertex: v, edge: e }}
        """

        try:
            cursor = self._db.aql.execute(aql, bind_vars=bind_vars)
            path_elements = list(cursor)
        except Exception:
            logger.warning(
                "ArangoDB find_paths failed: %s → %s",
                source_id,
                target_id,
                exc_info=True,
            )
            return []

        if not path_elements:
            return []

        # Reconstruct path as alternating vertex/edge list
        path: list[dict[str, Any]] = []
        for elem in path_elements:
            if elem.get("vertex"):
                path.append(elem["vertex"])
            if elem.get("edge"):
                path.append(elem["edge"])

        return [path] if path else []

    async def get_entity(
        self,
        entity_id: str,
        *,
        include_facts: bool = True,
        include_edges: bool = False,
    ) -> dict[str, Any] | None:
        """Retrieve a single entity (vertex document) from ArangoDB.

        Args:
            entity_id:     Entity key (``_key`` field).
            include_facts: Included in vertex ``properties`` by default.
            include_edges: If True, attach 1-hop neighbors as ``edges``.

        Returns:
            Entity dict or None if not found.
        """
        collection = self._db.collection(self.VERTEX_COLLECTION)
        try:
            doc = collection.get(entity_id)
        except Exception:
            return None

        if doc is None:
            return None

        result = dict(doc)

        if include_edges:
            edges = await self.traverse(entity_id, max_depth=1, expansion_limit=100)
            result["edges"] = edges

        return result

    async def get_neighbors_by_type(
        self,
        entity_id: str,
        entity_type: str,
        *,
        rel_types: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Get neighbors filtered by vertex type via AQL.

        More efficient than the MetaStore adapter approach of
        over-fetching and filtering in Python — AQL pushes the
        type predicate into the traversal engine.

        Args:
            entity_id:   Seed entity key.
            entity_type: Required vertex type for neighbors.
            rel_types:   Optional edge type filter.
            limit:       Maximum results.

        Returns:
            List of neighbor dicts.
        """
        vertex_id = self._to_vertex_id(entity_id)

        bind_vars: dict[str, Any] = {
            "start": vertex_id,
            "entity_type": entity_type,
            "limit": limit,
        }

        rel_filter = ""
        if rel_types:
            rel_filter = "FILTER e.rel_type IN @rel_types"
            bind_vars["rel_types"] = rel_types

        aql = f"""
        FOR v, e IN 1..1 ANY @start GRAPH '{self._graph_name}'
            FILTER v.entity_type == @entity_type
            {rel_filter}
            LIMIT @limit
            RETURN {{
                entity_id: v._key,
                natural_key: v.natural_key,
                entity_type: v.entity_type,
                rel_type: e.rel_type,
                direction: e._from == @start ? "outgoing" : "incoming",
                depth: 1,
                confidence: e.confidence,
                properties: v.properties OR {{}}
            }}
        """

        try:
            cursor = self._db.aql.execute(aql, bind_vars=bind_vars)
            return list(cursor)
        except Exception:
            logger.warning(
                "ArangoDB get_neighbors_by_type failed: %s type=%s",
                entity_id,
                entity_type,
                exc_info=True,
            )
            return []

    async def get_subgraph(
        self,
        entity_ids: list[str],
        *,
        max_depth: int = 1,
        rel_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Extract subgraph around seed entities via AQL.

        Uses a single AQL query to collect all vertices and edges
        within ``max_depth`` of any seed — much more efficient than
        the MetaStore adapter's per-seed loop.

        Args:
            entity_ids: Seed entity keys.
            max_depth:  Expansion depth per seed.
            rel_types:  Optional edge type filter.

        Returns:
            Dict with ``vertices``, ``edges``, ``stats``.
        """
        vertex_ids = [self._to_vertex_id(eid) for eid in entity_ids]

        bind_vars: dict[str, Any] = {
            "seeds": vertex_ids,
            "max_depth": max_depth,
        }

        rel_filter = ""
        if rel_types:
            rel_filter = "FILTER e.rel_type IN @rel_types"
            bind_vars["rel_types"] = rel_types

        aql = f"""
        LET all_vertices = (
            FOR seed IN @seeds
                FOR v, e IN 0..@max_depth ANY seed
                    GRAPH '{self._graph_name}'
                    {rel_filter}
                    RETURN DISTINCT v
        )
        LET all_edges = (
            FOR seed IN @seeds
                FOR v, e IN 1..@max_depth ANY seed
                    GRAPH '{self._graph_name}'
                    {rel_filter}
                    FILTER e != null
                    RETURN DISTINCT e
        )
        RETURN {{
            vertices: all_vertices,
            edges: all_edges,
            stats: {{
                vertex_count: LENGTH(all_vertices),
                edge_count: LENGTH(all_edges)
            }}
        }}
        """

        try:
            cursor = self._db.aql.execute(aql, bind_vars=bind_vars)
            result = next(cursor, None)
            return result or {
                "vertices": [],
                "edges": [],
                "stats": {"vertex_count": 0, "edge_count": 0},
            }
        except Exception:
            logger.warning(
                "ArangoDB get_subgraph failed for %d seeds",
                len(entity_ids),
                exc_info=True,
            )
            return {
                "vertices": [],
                "edges": [],
                "stats": {"vertex_count": 0, "edge_count": 0},
            }

    # ------------------------------------------------------------------
    # Write operations — GraphStoreProtocol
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
        """Create or update a vertex document.

        Idempotent — calling twice with the same ``entity_id``
        updates properties rather than creating a duplicate (GS-INV-6).

        Uses ``insert(doc, overwrite=True)`` for atomic upsert.

        Args:
            entity_id:   Unique vertex key (``_key``).
            entity_type: Vertex type discriminator.
            natural_key: Human-readable key.
            properties:  Optional vertex properties.
            namespace:   Logical namespace for multi-tenant isolation.

        Returns:
            The entity_id.
        """
        collection = self._db.collection(self.VERTEX_COLLECTION)
        doc: dict[str, Any] = {
            "_key": entity_id,
            "entity_type": entity_type,
            "natural_key": natural_key,
            "namespace": namespace,
            "properties": properties or {},
        }
        # ArangoDB upsert via insert with overwrite
        collection.insert(doc, overwrite=True)
        return entity_id

    async def upsert_edge(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        *,
        confidence: float = 1.0,
        properties: dict[str, Any] | None = None,
        run_id: str | None = None,
        namespace: str = "default",
    ) -> str:
        """Create or update an edge document.

        Idempotent — same ``(source_id, target_id, rel_type)`` tuple
        updates rather than creating a duplicate (GS-INV-7).

        The edge ``_key`` is deterministic:
        ``{source_id}__{rel_type}__{target_id}``.

        Args:
            source_id:  Source vertex key.
            target_id:  Target vertex key.
            rel_type:   Relationship type (e.g., ``"CALLS"``).
            confidence: Edge confidence [0.0, 1.0].
            properties: Optional edge properties.
            run_id:     Originating run ID for provenance.
            namespace:  Logical namespace.

        Returns:
            The deterministic edge key.
        """
        collection = self._db.collection(self.EDGE_COLLECTION)
        edge_key = f"{source_id}__{rel_type}__{target_id}"
        doc: dict[str, Any] = {
            "_key": edge_key,
            "_from": self._to_vertex_id(source_id),
            "_to": self._to_vertex_id(target_id),
            "rel_type": rel_type,
            "confidence": confidence,
            "source_run": run_id,
            "namespace": namespace,
            "properties": properties or {},
        }
        collection.insert(doc, overwrite=True)
        return edge_key

    async def delete_vertex(
        self,
        entity_id: str,
        *,
        cascade_edges: bool = True,
    ) -> bool:
        """Delete a vertex and optionally cascade to edges.

        When ``cascade_edges=True``, uses the named graph's
        ``delete_vertex()`` which automatically removes all
        connected edges (GS-INV-8).

        Args:
            entity_id:     Vertex key to delete.
            cascade_edges: Also remove connected edges.

        Returns:
            True if the vertex existed and was deleted, False otherwise.
        """
        try:
            if cascade_edges:
                # Named graph delete handles edge cascade
                self._graph.delete_vertex(f"{self.VERTEX_COLLECTION}/{entity_id}")
            else:
                collection = self._db.collection(self.VERTEX_COLLECTION)
                collection.delete(entity_id)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Stats & health — GraphStoreProtocol
    # ------------------------------------------------------------------

    async def stats(self) -> dict[str, Any]:
        """Return aggregate graph statistics.

        Runs two AQL ``COLLECT`` queries to count vertices and edges
        by type.

        Returns:
            Dict with ``vertex_count``, ``edge_count``,
            ``vertex_types``, ``edge_types``, ``backend``.
        """
        v_count = self._db.collection(self.VERTEX_COLLECTION).count()
        e_count = self._db.collection(self.EDGE_COLLECTION).count()

        # Count vertices by entity_type
        v_types: dict[str, int] = {}
        try:
            cursor = self._db.aql.execute(
                """
                FOR v IN ss_vertices
                    COLLECT type = v.entity_type WITH COUNT INTO cnt
                    RETURN {type, cnt}
                """
            )
            for row in cursor:
                v_types[row["type"]] = row["cnt"]
        except Exception as exc:
            logger.warning("Failed to query vertex type stats: %s", exc)

        # Count edges by rel_type
        e_types: dict[str, int] = {}
        try:
            cursor = self._db.aql.execute(
                """
                FOR e IN ss_edges
                    COLLECT type = e.rel_type WITH COUNT INTO cnt
                    RETURN {type, cnt}
                """
            )
            for row in cursor:
                e_types[row["type"]] = row["cnt"]
        except Exception as exc:
            logger.warning("Failed to query edge type stats: %s", exc)

        return {
            "vertex_count": v_count,
            "edge_count": e_count,
            "vertex_types": v_types,
            "edge_types": e_types,
            "backend": self._backend_name,
        }

    async def health(self) -> dict[str, Any]:
        """Check ArangoDB connectivity and response time.

        Returns:
            Health status dict with ``status``, ``backend``,
            ``latency_ms``, ``details``.
        """
        start = time.monotonic()
        try:
            self._db.collection(self.VERTEX_COLLECTION).count()
            latency = (time.monotonic() - start) * 1000
            return {
                "status": "healthy",
                "backend": self._backend_name,
                "latency_ms": round(latency, 2),
                "details": (f"ArangoDB at {self._url}/{self._database_name}"),
            }
        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            return {
                "status": "unhealthy",
                "backend": self._backend_name,
                "latency_ms": round(latency, 2),
                "details": f"ArangoDB error: {e}",
            }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_collection(self, name: str, edge: bool = False) -> None:
        """Create collection if it doesn't exist.

        Args:
            name: Collection name.
            edge: Whether this is an edge collection.
        """
        if not self._db.has_collection(name):
            self._db.create_collection(name, edge=edge)
            logger.info("Created collection: %s (edge=%s)", name, edge)

    def _to_vertex_id(self, entity_id: str) -> str:
        """Convert entity_id to ArangoDB ``_id`` format.

        If the entity_id already contains a ``/`` (i.e., is in
        ``collection/key`` format), return as-is.  Otherwise,
        prepend the vertex collection name.

        Args:
            entity_id: Entity key or full ``_id``.

        Returns:
            Full ArangoDB ``_id`` string.
        """
        if "/" in entity_id:
            return entity_id  # Already in collection/key format
        return f"{self.VERTEX_COLLECTION}/{entity_id}"
