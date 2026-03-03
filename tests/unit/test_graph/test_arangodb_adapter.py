# tests/unit/test_graph/test_arangodb_adapter.py
"""
Unit tests for ArangoDBAdapter.

Tests use mocked ``python-arango`` objects so no real ArangoDB is needed.
Verifies GraphStoreProtocol compliance, invariants, and AQL generation.

Covers validation checklist items:
    V-VIII-08: initialize() creates database, collections, graph, indexes idempotently.
    V-VIII-09: traverse() returns correct logical results (verified via mock).
    V-VIII-10: upsert_vertex() is idempotent (GS-INV-6).
    V-VIII-11: upsert_edge() is idempotent (GS-INV-7).
    V-VIII-12: delete_vertex(cascade_edges=True) removes vertex+edges (GS-INV-8).
    V-VIII-27: ArangoDB fallback (tested at factory level).
    V-VIII-30: health_check reports correct status.
    V-VIII-31: GRAPH_TRAVERSE_COMPLETED event (tested at integration level).

References:
    - Spec §98:   The ArangoDB Adapter
    - Spec §94.3: Protocol Invariants
    - Spec §105:  Backend Parity for Graph Operations
"""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# =========================================================================
# Mock python-arango module
# =========================================================================


class MockCursor:
    """Simulates an ArangoDB AQL cursor."""

    def __init__(self, results: list[dict[str, Any]]) -> None:
        self._results = results
        self._iter = iter(results)

    def __iter__(self):
        return iter(self._results)

    def __next__(self):
        return next(self._iter)


class MockAQL:
    """Simulates ``db.aql`` interface."""

    def __init__(self) -> None:
        self.last_query: str = ""
        self.last_bind_vars: dict[str, Any] = {}
        self._results: list[dict[str, Any]] = []

    def set_results(self, results: list[dict[str, Any]]) -> None:
        self._results = results

    def execute(self, query: str, bind_vars: dict[str, Any] | None = None) -> MockCursor:
        self.last_query = query
        self.last_bind_vars = bind_vars or {}
        return MockCursor(self._results)


class MockCollection:
    """Simulates an ArangoDB collection."""

    def __init__(self, name: str, edge: bool = False) -> None:
        self.name = name
        self.edge = edge
        self._docs: dict[str, dict[str, Any]] = {}
        self._indexes: list[dict] = []

    def insert(self, doc: dict[str, Any], overwrite: bool = False) -> None:
        key = doc.get("_key", "")
        self._docs[key] = dict(doc)

    def get(self, key: str) -> dict[str, Any] | None:
        return self._docs.get(key)

    def delete(self, key: str) -> None:
        self._docs.pop(key, None)

    def count(self) -> int:
        return len(self._docs)

    def add_persistent_index(
        self,
        fields: list[str],
        name: str = "",
        unique: bool = False,
    ) -> dict:
        idx = {"fields": fields, "name": name, "unique": unique}
        self._indexes.append(idx)
        return idx


class MockGraph:
    """Simulates an ArangoDB named graph."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._deleted_vertices: list[str] = []

    def delete_vertex(self, vertex_id: str) -> None:
        self._deleted_vertices.append(vertex_id)


class MockDatabase:
    """Simulates an ArangoDB database."""

    def __init__(self, name: str = "semantiscan") -> None:
        self.name = name
        self._collections: dict[str, MockCollection] = {}
        self._graphs: dict[str, MockGraph] = {}
        self.aql = MockAQL()

    def has_collection(self, name: str) -> bool:
        return name in self._collections

    def create_collection(self, name: str, edge: bool = False) -> MockCollection:
        coll = MockCollection(name, edge=edge)
        self._collections[name] = coll
        return coll

    def collection(self, name: str) -> MockCollection:
        if name not in self._collections:
            self._collections[name] = MockCollection(name)
        return self._collections[name]

    def has_graph(self, name: str) -> bool:
        return name in self._graphs

    def create_graph(self, name: str, edge_definitions: list | None = None) -> MockGraph:
        g = MockGraph(name)
        self._graphs[name] = g
        return g

    def graph(self, name: str) -> MockGraph:
        return self._graphs.get(name, MockGraph(name))

    def has_database(self, name: str) -> bool:
        return False  # Force creation path for testing

    def create_database(self, name: str) -> None:
        pass


class MockSysDatabase(MockDatabase):
    """Simulates _system database for sys_db access."""

    def __init__(self) -> None:
        super().__init__("_system")
        self._databases: set[str] = set()

    def has_database(self, name: str) -> bool:
        return name in self._databases

    def create_database(self, name: str) -> None:
        self._databases.add(name)


class MockArangoClient:
    """Simulates ``arango.ArangoClient``."""

    def __init__(self, hosts: str = "") -> None:
        self.hosts = hosts
        self._sys_db = MockSysDatabase()
        self._user_db = MockDatabase()
        self._closed = False

    def db(self, name: str, username: str = "", password: str = "") -> MockDatabase:
        if name == "_system":
            return self._sys_db
        return self._user_db

    def close(self) -> None:
        self._closed = True


class MockArangoModule:
    """Simulates the ``arango`` package."""

    ArangoClient = MockArangoClient


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture(autouse=True)
def _mock_arango_module(monkeypatch):
    """Inject mock arango module into sys.modules and reset adapter state."""
    mock_mod = MockArangoModule()
    monkeypatch.setitem(sys.modules, "arango", mock_mod)

    # Reset the lazy-import cache in the adapter module
    import semantiscan.adapters.arangodb_adapter as adapter_mod

    monkeypatch.setattr(adapter_mod, "_arango", None)

    yield mock_mod


@pytest.fixture
def adapter():
    """Create an ArangoDBAdapter instance (not yet initialized)."""
    from semantiscan.adapters.arangodb_adapter import ArangoDBAdapter

    return ArangoDBAdapter(
        url="http://localhost:8529",
        database="test_db",
        username="root",
        password="",
        graph_name="test_graph",
    )


@pytest.fixture
async def initialized_adapter(adapter):
    """Create and initialize an ArangoDBAdapter."""
    await adapter.initialize()
    return adapter


# =========================================================================
# V-VIII-08: initialize() — idempotent schema provisioning
# =========================================================================


class TestInitialize:
    """Tests for ArangoDBAdapter.initialize()."""

    @pytest.mark.asyncio
    async def test_initialize_creates_database(self, adapter):
        """V-VIII-08a: Creates database if missing."""
        await adapter.initialize()
        assert adapter._db is not None
        assert adapter._graph is not None

    @pytest.mark.asyncio
    async def test_initialize_creates_collections(self, adapter):
        """V-VIII-08b: Creates vertex, edge, community, sync_state collections."""
        await adapter.initialize()
        db = adapter._db
        assert db.has_collection("ss_vertices")
        assert db.has_collection("ss_edges")
        assert db.has_collection("ss_communities")
        assert db.has_collection("ss_sync_state")

    @pytest.mark.asyncio
    async def test_initialize_creates_named_graph(self, adapter):
        """V-VIII-08c: Creates named graph with edge definitions."""
        await adapter.initialize()
        assert adapter._graph is not None

    @pytest.mark.asyncio
    async def test_initialize_creates_indexes(self, adapter):
        """V-VIII-08d: Creates persistent indexes on vertex/edge collections."""
        await adapter.initialize()
        db = adapter._db
        v_indexes = db.collection("ss_vertices")._indexes
        e_indexes = db.collection("ss_edges")._indexes

        v_index_names = {idx["name"] for idx in v_indexes}
        assert "idx_entity_type" in v_index_names
        assert "idx_natural_key" in v_index_names
        assert "idx_namespace" in v_index_names

        e_index_names = {idx["name"] for idx in e_indexes}
        assert "idx_rel_type" in e_index_names

    @pytest.mark.asyncio
    async def test_initialize_is_idempotent(self, adapter):
        """V-VIII-08e: Calling initialize() twice does not raise."""
        await adapter.initialize()
        # Simulate that collections/graph now exist
        adapter._db._collections["ss_vertices"] = MockCollection("ss_vertices")
        adapter._db._graphs["test_graph"] = MockGraph("test_graph")
        # Second call should not raise
        await adapter.initialize()

    @pytest.mark.asyncio
    async def test_initialize_connection_error(self, monkeypatch):
        """initialize() raises ConnectionError when ArangoDB is unreachable."""
        from semantiscan.adapters.arangodb_adapter import ArangoDBAdapter

        class FailingClient:
            def __init__(self, hosts):
                pass

            def db(self, name, username="", password=""):
                raise Exception("Connection refused")

        mock_mod = MagicMock()
        mock_mod.ArangoClient = FailingClient
        monkeypatch.setitem(sys.modules, "arango", mock_mod)

        import semantiscan.adapters.arangodb_adapter as adapter_mod

        monkeypatch.setattr(adapter_mod, "_arango", None)

        adapter = ArangoDBAdapter(url="http://unreachable:8529")
        with pytest.raises(ConnectionError, match="Failed to connect"):
            await adapter.initialize()


# =========================================================================
# V-VIII-09: traverse() — AQL traversal
# =========================================================================


class TestTraverse:
    """Tests for ArangoDBAdapter.traverse()."""

    @pytest.mark.asyncio
    async def test_traverse_outgoing(self, initialized_adapter):
        """V-VIII-09a: Outgoing traversal executes correct AQL."""
        adapter = initialized_adapter
        adapter._db.aql.set_results(
            [
                {
                    "entity_id": "b",
                    "natural_key": "fn_b",
                    "entity_type": "function",
                    "rel_type": "CALLS",
                    "direction": "outgoing",
                    "depth": 1,
                    "confidence": 0.9,
                    "properties": {},
                }
            ]
        )

        results = await adapter.traverse("a", direction="outgoing", max_depth=1)

        assert len(results) == 1
        assert results[0]["entity_id"] == "b"
        assert "OUTBOUND" in adapter._db.aql.last_query

    @pytest.mark.asyncio
    async def test_traverse_incoming(self, initialized_adapter):
        """V-VIII-09b: Incoming traversal uses INBOUND."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("a", direction="incoming", max_depth=1)

        assert "INBOUND" in adapter._db.aql.last_query

    @pytest.mark.asyncio
    async def test_traverse_both_directions(self, initialized_adapter):
        """V-VIII-09c: Both-direction traversal uses ANY."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("a", direction="both", max_depth=2)

        assert "ANY" in adapter._db.aql.last_query

    @pytest.mark.asyncio
    async def test_traverse_with_rel_types(self, initialized_adapter):
        """V-VIII-09d: rel_types filter included in AQL."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("a", rel_types=["CALLS", "IMPORTS"], max_depth=1)

        assert "rel_types" in adapter._db.aql.last_bind_vars
        assert adapter._db.aql.last_bind_vars["rel_types"] == [
            "CALLS",
            "IMPORTS",
        ]

    @pytest.mark.asyncio
    async def test_traverse_with_confidence_filter(self, initialized_adapter):
        """V-VIII-09e: min_confidence passed as bind variable."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("a", min_confidence=0.5)

        assert adapter._db.aql.last_bind_vars["min_confidence"] == 0.5

    @pytest.mark.asyncio
    async def test_traverse_with_temporal_filter(self, initialized_adapter):
        """V-VIII-09f: as_of generates temporal filter clause."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("a", as_of="2025-01-01T00:00:00Z")

        assert "as_of" in adapter._db.aql.last_bind_vars
        assert "valid_from" in adapter._db.aql.last_query
        assert "valid_to" in adapter._db.aql.last_query

    @pytest.mark.asyncio
    async def test_traverse_expansion_limit(self, initialized_adapter):
        """GS-INV-1: expansion_limit passed to AQL LIMIT."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("a", expansion_limit=10)

        assert adapter._db.aql.last_bind_vars["expansion_limit"] == 10

    @pytest.mark.asyncio
    async def test_traverse_max_depth_capped(self, initialized_adapter):
        """Safety cap: max_depth is capped at 5."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("a", max_depth=99)

        assert adapter._db.aql.last_bind_vars["max_depth"] == 5

    @pytest.mark.asyncio
    async def test_traverse_error_returns_empty(self, initialized_adapter):
        """Traversal errors return empty list (graceful degradation)."""
        adapter = initialized_adapter

        # Make AQL execution raise
        adapter._db.aql.execute = MagicMock(side_effect=Exception("AQL error"))

        results = await adapter.traverse("a")
        assert results == []

    @pytest.mark.asyncio
    async def test_traverse_vertex_id_conversion(self, initialized_adapter):
        """Entity IDs are converted to full _id format."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("my-entity")

        start = adapter._db.aql.last_bind_vars["start_vertex"]
        assert start == "ss_vertices/my-entity"

    @pytest.mark.asyncio
    async def test_traverse_full_id_passthrough(self, initialized_adapter):
        """Entity IDs already in collection/key format pass through."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.traverse("ss_vertices/my-entity")

        start = adapter._db.aql.last_bind_vars["start_vertex"]
        assert start == "ss_vertices/my-entity"


# =========================================================================
# V-VIII-10: upsert_vertex() — idempotent (GS-INV-6)
# =========================================================================


class TestUpsertVertex:
    """Tests for ArangoDBAdapter.upsert_vertex()."""

    @pytest.mark.asyncio
    async def test_upsert_vertex_creates(self, initialized_adapter):
        """Creates a new vertex document."""
        adapter = initialized_adapter
        result = await adapter.upsert_vertex(
            entity_id="fn-1",
            entity_type="function",
            natural_key="auth::login",
            properties={"lines": 42},
        )

        assert result == "fn-1"
        doc = adapter._db.collection("ss_vertices").get("fn-1")
        assert doc is not None
        assert doc["entity_type"] == "function"
        assert doc["natural_key"] == "auth::login"
        assert doc["properties"]["lines"] == 42

    @pytest.mark.asyncio
    async def test_upsert_vertex_idempotent(self, initialized_adapter):
        """V-VIII-10 / GS-INV-6: Second upsert updates, no duplicate."""
        adapter = initialized_adapter

        await adapter.upsert_vertex("fn-1", "function", "auth::login", properties={"v": 1})
        await adapter.upsert_vertex("fn-1", "function", "auth::login", properties={"v": 2})

        doc = adapter._db.collection("ss_vertices").get("fn-1")
        assert doc["properties"]["v"] == 2
        # Only one doc with key "fn-1"
        assert adapter._db.collection("ss_vertices").count() == 1

    @pytest.mark.asyncio
    async def test_upsert_vertex_default_namespace(self, initialized_adapter):
        """Default namespace is 'default'."""
        adapter = initialized_adapter
        await adapter.upsert_vertex("fn-1", "function", "fn")
        doc = adapter._db.collection("ss_vertices").get("fn-1")
        assert doc["namespace"] == "default"


# =========================================================================
# V-VIII-11: upsert_edge() — idempotent (GS-INV-7)
# =========================================================================


class TestUpsertEdge:
    """Tests for ArangoDBAdapter.upsert_edge()."""

    @pytest.mark.asyncio
    async def test_upsert_edge_creates(self, initialized_adapter):
        """Creates an edge document with deterministic key."""
        adapter = initialized_adapter
        key = await adapter.upsert_edge("a", "b", "CALLS", confidence=0.95)

        assert key == "a__CALLS__b"
        doc = adapter._db.collection("ss_edges").get(key)
        assert doc["_from"] == "ss_vertices/a"
        assert doc["_to"] == "ss_vertices/b"
        assert doc["rel_type"] == "CALLS"
        assert doc["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_upsert_edge_idempotent(self, initialized_adapter):
        """V-VIII-11 / GS-INV-7: Second upsert updates, no duplicate."""
        adapter = initialized_adapter

        await adapter.upsert_edge("a", "b", "CALLS", confidence=0.5)
        await adapter.upsert_edge("a", "b", "CALLS", confidence=0.9)

        doc = adapter._db.collection("ss_edges").get("a__CALLS__b")
        assert doc["confidence"] == 0.9
        assert adapter._db.collection("ss_edges").count() == 1

    @pytest.mark.asyncio
    async def test_upsert_edge_with_run_id(self, initialized_adapter):
        """run_id is stored for provenance."""
        adapter = initialized_adapter
        await adapter.upsert_edge("a", "b", "CALLS", run_id="run-42")
        doc = adapter._db.collection("ss_edges").get("a__CALLS__b")
        assert doc["source_run"] == "run-42"


# =========================================================================
# V-VIII-12: delete_vertex() — cascade (GS-INV-8)
# =========================================================================


class TestDeleteVertex:
    """Tests for ArangoDBAdapter.delete_vertex()."""

    @pytest.mark.asyncio
    async def test_delete_vertex_cascade(self, initialized_adapter):
        """V-VIII-12: Cascade delete via named graph."""
        adapter = initialized_adapter

        result = await adapter.delete_vertex("fn-1", cascade_edges=True)

        assert result is True
        assert "ss_vertices/fn-1" in adapter._graph._deleted_vertices

    @pytest.mark.asyncio
    async def test_delete_vertex_no_cascade(self, initialized_adapter):
        """Delete without cascade uses collection.delete()."""
        adapter = initialized_adapter
        # Insert a doc first
        await adapter.upsert_vertex("fn-2", "function", "fn")
        assert adapter._db.collection("ss_vertices").get("fn-2") is not None

        result = await adapter.delete_vertex("fn-2", cascade_edges=False)

        assert result is True
        assert adapter._db.collection("ss_vertices").get("fn-2") is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_returns_false(self, initialized_adapter):
        """Deleting a non-existent vertex returns False."""
        adapter = initialized_adapter

        # Mock graph.delete_vertex to raise (simulating DocumentNotFoundError)
        adapter._graph.delete_vertex = MagicMock(side_effect=Exception("not found"))

        result = await adapter.delete_vertex("no-such-id")
        assert result is False


# =========================================================================
# find_paths()
# =========================================================================


class TestFindPaths:
    """Tests for ArangoDBAdapter.find_paths()."""

    @pytest.mark.asyncio
    async def test_find_paths_shortest_path(self, initialized_adapter):
        """find_paths() uses AQL SHORTEST_PATH."""
        adapter = initialized_adapter
        adapter._db.aql.set_results(
            [
                {"vertex": {"_key": "a"}, "edge": None},
                {
                    "vertex": {"_key": "b"},
                    "edge": {"rel_type": "CALLS"},
                },
            ]
        )

        paths = await adapter.find_paths("a", "b")

        assert len(paths) == 1
        assert "SHORTEST_PATH" in adapter._db.aql.last_query

    @pytest.mark.asyncio
    async def test_find_paths_no_path(self, initialized_adapter):
        """Returns empty list when no path exists."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        paths = await adapter.find_paths("x", "y")
        assert paths == []

    @pytest.mark.asyncio
    async def test_find_paths_with_rel_types(self, initialized_adapter):
        """rel_types filter included in AQL."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        await adapter.find_paths("a", "b", rel_types=["CALLS"])

        assert "rel_types" in adapter._db.aql.last_bind_vars

    @pytest.mark.asyncio
    async def test_find_paths_error_returns_empty(self, initialized_adapter):
        """Errors return empty list (graceful degradation)."""
        adapter = initialized_adapter
        adapter._db.aql.execute = MagicMock(side_effect=Exception("AQL error"))

        paths = await adapter.find_paths("a", "b")
        assert paths == []


# =========================================================================
# get_entity()
# =========================================================================


class TestGetEntity:
    """Tests for ArangoDBAdapter.get_entity()."""

    @pytest.mark.asyncio
    async def test_get_entity_found(self, initialized_adapter):
        """Returns entity dict when found."""
        adapter = initialized_adapter
        await adapter.upsert_vertex("fn-1", "function", "auth::login")

        entity = await adapter.get_entity("fn-1")

        assert entity is not None
        assert entity["_key"] == "fn-1"
        assert entity["entity_type"] == "function"

    @pytest.mark.asyncio
    async def test_get_entity_not_found(self, initialized_adapter):
        """Returns None when entity doesn't exist."""
        adapter = initialized_adapter
        entity = await adapter.get_entity("nonexistent")
        assert entity is None

    @pytest.mark.asyncio
    async def test_get_entity_with_edges(self, initialized_adapter):
        """include_edges=True attaches neighbor data."""
        adapter = initialized_adapter
        await adapter.upsert_vertex("fn-1", "function", "fn")
        adapter._db.aql.set_results([{"entity_id": "fn-2", "rel_type": "CALLS"}])

        entity = await adapter.get_entity("fn-1", include_edges=True)

        assert "edges" in entity
        assert len(entity["edges"]) == 1


# =========================================================================
# get_neighbors_by_type()
# =========================================================================


class TestGetNeighborsByType:
    """Tests for ArangoDBAdapter.get_neighbors_by_type()."""

    @pytest.mark.asyncio
    async def test_type_filtered_query(self, initialized_adapter):
        """AQL includes entity_type filter."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([{"entity_id": "cls-1", "entity_type": "class"}])

        results = await adapter.get_neighbors_by_type("fn-1", "class")

        assert len(results) == 1
        assert "entity_type" in adapter._db.aql.last_query
        assert adapter._db.aql.last_bind_vars["entity_type"] == "class"

    @pytest.mark.asyncio
    async def test_error_returns_empty(self, initialized_adapter):
        """Errors return empty list."""
        adapter = initialized_adapter
        adapter._db.aql.execute = MagicMock(side_effect=Exception("fail"))

        results = await adapter.get_neighbors_by_type("fn-1", "class")
        assert results == []


# =========================================================================
# get_subgraph()
# =========================================================================


class TestGetSubgraph:
    """Tests for ArangoDBAdapter.get_subgraph()."""

    @pytest.mark.asyncio
    async def test_subgraph_extraction(self, initialized_adapter):
        """Extracts subgraph with vertices and edges."""
        adapter = initialized_adapter
        adapter._db.aql.set_results(
            [
                {
                    "vertices": [
                        {"_key": "a"},
                        {"_key": "b"},
                    ],
                    "edges": [{"_from": "ss_vertices/a", "_to": "ss_vertices/b"}],
                    "stats": {"vertex_count": 2, "edge_count": 1},
                }
            ]
        )

        result = await adapter.get_subgraph(["a"])

        assert result["stats"]["vertex_count"] == 2
        assert result["stats"]["edge_count"] == 1

    @pytest.mark.asyncio
    async def test_subgraph_empty(self, initialized_adapter):
        """Empty graph returns empty result."""
        adapter = initialized_adapter
        adapter._db.aql.set_results([])

        result = await adapter.get_subgraph(["nonexistent"])

        assert result["vertices"] == []
        assert result["edges"] == []

    @pytest.mark.asyncio
    async def test_subgraph_error_returns_empty(self, initialized_adapter):
        """Errors return empty subgraph."""
        adapter = initialized_adapter
        adapter._db.aql.execute = MagicMock(side_effect=Exception("fail"))

        result = await adapter.get_subgraph(["a"])
        assert result["vertices"] == []


# =========================================================================
# V-VIII-30: health() / stats()
# =========================================================================


class TestHealthAndStats:
    """Tests for health() and stats()."""

    @pytest.mark.asyncio
    async def test_health_healthy(self, initialized_adapter):
        """V-VIII-30a: Reports healthy when connection works."""
        adapter = initialized_adapter
        health = await adapter.health()

        assert health["status"] == "healthy"
        assert health["backend"] == "arangodb"
        assert "latency_ms" in health
        assert "8529" in health["details"]

    @pytest.mark.asyncio
    async def test_health_unhealthy(self, initialized_adapter):
        """V-VIII-30b: Reports unhealthy when query fails."""
        adapter = initialized_adapter
        adapter._db.collection("ss_vertices").count = MagicMock(side_effect=Exception("timeout"))

        health = await adapter.health()

        assert health["status"] == "unhealthy"
        assert "timeout" in health["details"]

    @pytest.mark.asyncio
    async def test_stats(self, initialized_adapter):
        """Stats returns vertex/edge counts and type breakdowns."""
        adapter = initialized_adapter
        # Insert some data
        await adapter.upsert_vertex("a", "function", "fn_a")
        await adapter.upsert_vertex("b", "class", "cls_b")
        await adapter.upsert_edge("a", "b", "CALLS")

        # Mock AQL for type aggregation
        call_count = [0]
        original = adapter._db.aql.execute

        def counting_execute(query, bind_vars=None):
            call_count[0] += 1
            if "v.entity_type" in query:
                return MockCursor(
                    [
                        {"type": "function", "cnt": 1},
                        {"type": "class", "cnt": 1},
                    ]
                )
            elif "e.rel_type" in query:
                return MockCursor([{"type": "CALLS", "cnt": 1}])
            return original(query, bind_vars)

        adapter._db.aql.execute = counting_execute

        stats = await adapter.stats()

        assert stats["vertex_count"] == 2
        assert stats["edge_count"] == 1
        assert stats["backend"] == "arangodb"
        assert stats["vertex_types"]["function"] == 1
        assert stats["edge_types"]["CALLS"] == 1


# =========================================================================
# close()
# =========================================================================


class TestClose:
    """Tests for ArangoDBAdapter.close()."""

    @pytest.mark.asyncio
    async def test_close_clears_state(self, initialized_adapter):
        """Close clears client, db, and graph references."""
        adapter = initialized_adapter
        assert adapter._client is not None

        await adapter.close()

        assert adapter._client is None
        assert adapter._db is None
        assert adapter._graph is None

    @pytest.mark.asyncio
    async def test_close_idempotent(self, initialized_adapter):
        """Calling close() twice does not raise."""
        adapter = initialized_adapter
        await adapter.close()
        await adapter.close()  # Should not raise


# =========================================================================
# _to_vertex_id()
# =========================================================================


class TestToVertexId:
    """Tests for _to_vertex_id helper."""

    def test_simple_key(self, adapter):
        """Prepends collection name to bare keys."""
        assert adapter._to_vertex_id("my-entity") == "ss_vertices/my-entity"

    def test_full_id_passthrough(self, adapter):
        """IDs already in collection/key format pass through."""
        assert adapter._to_vertex_id("ss_vertices/my-entity") == "ss_vertices/my-entity"


# =========================================================================
# Lazy import
# =========================================================================


class TestLazyImport:
    """Tests for _ensure_arango lazy import."""

    def test_import_error_message(self, monkeypatch):
        """Clear error message when python-arango is missing."""
        # Setting sys.modules["arango"] = None tells Python's import
        # machinery that this module is explicitly unavailable, which
        # prevents reimport from site-packages when python-arango is
        # installed in the test environment.
        monkeypatch.setitem(sys.modules, "arango", None)

        import semantiscan.adapters.arangodb_adapter as adapter_mod

        monkeypatch.setattr(adapter_mod, "_arango", None)

        with pytest.raises(ImportError, match="python-arango"):
            adapter_mod._ensure_arango()


# =========================================================================
# Protocol compliance
# =========================================================================


class TestProtocolCompliance:
    """Verify ArangoDBAdapter satisfies GraphStoreProtocol."""

    def test_isinstance_check(self, adapter):
        """ArangoDBAdapter passes isinstance check for GraphStoreProtocol."""
        from semantiscan.protocols import GraphStoreProtocol

        assert isinstance(adapter, GraphStoreProtocol)

    def test_has_all_protocol_methods(self, adapter):
        """All protocol methods exist on the adapter."""
        required = [
            "traverse",
            "find_paths",
            "get_entity",
            "stats",
            "health",
        ]
        for method in required:
            assert hasattr(adapter, method), f"Missing: {method}"
            assert callable(getattr(adapter, method))

    def test_has_write_methods(self, adapter):
        """Write methods match MetaStoreGraphAdapter parity."""
        required = [
            "upsert_vertex",
            "upsert_edge",
            "delete_vertex",
        ]
        for method in required:
            assert hasattr(adapter, method), f"Missing: {method}"

    def test_has_extended_methods(self, adapter):
        """Extended methods match MetaStoreGraphAdapter parity."""
        required = [
            "get_neighbors_by_type",
            "get_subgraph",
            "close",
            "initialize",
        ]
        for method in required:
            assert hasattr(adapter, method), f"Missing: {method}"
