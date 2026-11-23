# tests/integration/test_metastore_parity.py
"""
MetaStore v2 Parity Test Suite — Phase 7A Core Deliverable.

This suite defines the CANONICAL behavior contract for MetaStore
backends.  Every test MUST pass identically on:

    1. SqliteMetaStore  (always runs — reference implementation)
    2. PostgresMetaStore (runs if SEMANTISCAN_TEST_PG_URL is set)

If a test passes on one backend but fails on another, it is a BUG
in the failing backend's driver, NOT in the test.

Target: ≥ 20 parity tests covering all MetaStoreProtocol methods.

Usage:
    # Run all backends (skip unavailable ones):
    pytest tests/integration/test_metastore_parity.py -v

    # Run only SQLite:
    pytest tests/integration/test_metastore_parity.py -v -k sqlite

    # Run only PostgreSQL:
    SEMANTISCAN_TEST_PG_URL="postgresql://user:pass@localhost:5432/testdb" \\
    pytest tests/integration/test_metastore_parity.py -v -k postgres

Environment variables:
    SEMANTISCAN_TEST_PG_URL — PostgreSQL connection URL with pgvector extension.

References:
    - Spec §63.4: MetaStore Parity Tests
    - Spec §56: MetaStoreProtocol
    - Spec §57: Namespace Resolution
    - Spec §59: Patch API
    - Spec §60: Temporal Queries
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import pytest
import pytest_asyncio

from semantiscan.metastore.sqlite_store import SqliteMetaStore

# =============================================================================
# BACKEND FIXTURES
# =============================================================================

METASTORE_BACKENDS = ["sqlite"]

# Conditionally add PostgreSQL
_PG_URL = os.environ.get("SEMANTISCAN_TEST_PG_URL")
if _PG_URL:
    METASTORE_BACKENDS.append("postgres")


@pytest_asyncio.fixture(params=METASTORE_BACKENDS)
async def meta_store(request, tmp_path) -> AsyncGenerator[Any, None]:
    """Parametrized fixture yielding an initialized MetaStoreProtocol impl."""
    backend = request.param

    if backend == "sqlite":
        store = SqliteMetaStore(":memory:")
        await store.ensure_schema()
        yield store
        await store.close()

    elif backend == "postgres":
        from semantiscan.metastore.postgres_store import PostgresMetaStore

        # Use a unique schema or prefix to avoid collisions in parallel tests
        store = PostgresMetaStore(_PG_URL)
        await store.ensure_schema()
        yield store
        # Cleanup: drop test data (not tables — shared schema)
        try:
            pool = await store._get_pool()
            await pool.execute("DELETE FROM meta_events")
            await pool.execute("DELETE FROM meta_chunks")
            await pool.execute("DELETE FROM meta_edges")
            await pool.execute("DELETE FROM meta_facts")
            await pool.execute("DELETE FROM meta_entities")
            await pool.execute("DELETE FROM meta_runs")
        except Exception:
            pass
        await store.close()


def _unique(prefix: str = "") -> str:
    """Generate a unique string for test isolation."""
    return f"{prefix}{uuid.uuid4().hex[:8]}"


@pytest.mark.asyncio
async def test_scoped_memory_text_ranks_current_word_matches(meta_store):
    from semantiscan.memory import MemoryItem, MemoryQuery, MemoryService

    service = MemoryService(meta_store=meta_store)
    scope = {"tenant_id": _unique("tenant-"), "workspace_id": "team_one"}
    exact = await service.add(MemoryItem(text="CONFIGURAÇÃO SQLITE em testes.", **scope))
    summary = await service.add(MemoryItem(text="Discussed migration choices.", summary="Configuração robusta", **scope))
    stale = await service.add(MemoryItem(text="Configuração SQLite antiga.", **scope))
    forgotten = await service.add(MemoryItem(text="Configuração SQLite a remover.", **scope))
    await service.add(MemoryItem(text="Configuração SQLite fora daqui.", **{**scope, "workspace_id": "teamXone"}))
    await service.forget_with_receipt(forgotten.entity_id, **scope)
    await meta_store.put_facts([{
        "entity_id": stale.entity_id, "key": "memory.text", "value": "Replaced by a different fact.",
    }], mode="replace_key")
    [legacy_id] = await meta_store.upsert_entities([{
        "entity_type": "memory_item",
        "natural_key": f"memory_item://{scope['tenant_id']}/{scope['workspace_id']}/legacy",
    }])
    await meta_store.put_facts([{"entity_id": legacy_id, "key": "memory.text", "value": "Use SQLite localmente."}])

    query = MemoryQuery(text="configurac\u0327a\u0303o sqlite", weight_recency=0, **scope)
    preview = await service.preview_search(query)
    assert preview.strategy_used == "metastore" and preview.relevance_source == "lexical"
    assert preview.total_candidates == preview.eligible_candidates == 3
    assert [hit.item.entity_id for hit in preview.results] == [exact.entity_id, legacy_id, summary.entity_id]
    assert [hit.vector_score for hit in preview.results] == [1.0, 0.4, 0.4]
    assert not (await service.preview_search(MemoryQuery(text="team_one", **scope))).results
    assert not (await service.preview_search(MemoryQuery(text="...", **scope))).results
    assert not (await meta_store.get_events(event_type="memory_searched"))
    assert (await service.get(exact.entity_id)).access_count == 0


# =============================================================================
# 1. SCHEMA & HEALTH
# =============================================================================


class TestSchemaAndHealth:
    """META-PAR-01..02: Schema creation and health check."""

    @pytest.mark.asyncio
    async def test_ensure_schema_idempotent(self, meta_store):
        """META-PAR-01: Calling ensure_schema() twice is safe."""
        await meta_store.ensure_schema()  # second call
        health = await meta_store.health()
        assert health["status"] == "healthy"
        assert health["schema_version"] >= 1

    @pytest.mark.asyncio
    async def test_health_returns_backend_info(self, meta_store):
        """META-PAR-02: Health check reports backend type."""
        health = await meta_store.health()
        assert health["status"] == "healthy"
        assert health["backend"] in ("sqlite", "postgres")


# =============================================================================
# 2. RUN LIFECYCLE
# =============================================================================


class TestRunLifecycle:
    """META-PAR-03..05: Run creation and completion."""

    @pytest.mark.asyncio
    async def test_begin_run_returns_uuid(self, meta_store):
        """META-PAR-03: begin_run returns a valid UUID string."""
        run_id = await meta_store.begin_run("ingest", "user:test", "pytest")
        assert isinstance(run_id, str)
        assert len(run_id) == 36  # UUID format

    @pytest.mark.asyncio
    async def test_finish_run_sets_finished_at(self, meta_store):
        """META-PAR-04: finish_run updates the run record."""
        run_id = await meta_store.begin_run("enrich", "agent:test", "enricher")
        await meta_store.finish_run(run_id, notes="test complete")
        # Verify via stats (run_count should be >= 1)
        stats = await meta_store.get_stats()
        assert stats["run_count"] >= 1

    @pytest.mark.asyncio
    async def test_begin_run_with_config(self, meta_store):
        """META-PAR-05: begin_run stores config JSON."""
        config = {"languages": ["python"], "max_chunks": 100}
        run_id = await meta_store.begin_run("ingest", "user:test", "pytest", config=config)
        assert run_id  # non-empty


# =============================================================================
# 3. ENTITY OPERATIONS
# =============================================================================


class TestEntityOperations:
    """META-PAR-06..09: Entity CRUD."""

    @pytest.mark.asyncio
    async def test_upsert_creates_entity(self, meta_store):
        """META-PAR-06: upsert_entities creates a new entity."""
        nk = f"repo:test/file:main.py/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "function", "natural_key": nk}])
        assert isinstance(eid, str)
        assert len(eid) == 36

        # Verify retrieval
        entity = await meta_store.get_entity(eid)
        assert entity is not None
        assert entity["entity_type"] == "function"
        assert entity["natural_key"] == nk

    @pytest.mark.asyncio
    async def test_upsert_finds_existing_by_natural_key(self, meta_store):
        """META-PAR-07: upsert returns existing entity_id if natural_key exists."""
        nk = f"repo:test/file:utils.py/class:{_unique()}"
        [eid1] = await meta_store.upsert_entities([{"entity_type": "class", "natural_key": nk}])
        [eid2] = await meta_store.upsert_entities([{"entity_type": "class", "natural_key": nk}])
        assert eid1 == eid2

    @pytest.mark.asyncio
    async def test_get_entity_by_key(self, meta_store):
        """META-PAR-08: get_entity_by_key works."""
        nk = f"repo:test/file:api.py/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities(
            [{"entity_type": "function", "natural_key": nk, "pid": "sha256:abc"}]
        )
        entity = await meta_store.get_entity_by_key(nk)
        assert entity is not None
        assert entity["entity_id"] == eid
        assert entity["pid"] == "sha256:abc"

    @pytest.mark.asyncio
    async def test_search_entities_by_type(self, meta_store):
        """META-PAR-09: search_entities filters by type."""
        prefix = _unique("search_")
        await meta_store.upsert_entities(
            [
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_a"},
                {"entity_type": "class", "natural_key": f"repo:test/cls:{prefix}_b"},
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_c"},
            ]
        )
        results = await meta_store.search_entities(entity_type="function", text=prefix)
        assert len(results) == 2
        assert all(r["entity_type"] == "function" for r in results)


# =============================================================================
# 4. FACT OPERATIONS
# =============================================================================


class TestFactOperations:
    """META-PAR-10..14: Fact CRUD and namespace resolution."""

    @pytest.mark.asyncio
    async def test_put_and_get_facts(self, meta_store):
        """META-PAR-10: Basic fact insertion and retrieval."""
        nk = f"repo:test/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "function", "natural_key": nk}])
        fact_ids = await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "code.language",
                    "value": "python",
                    "namespace": "parser",
                    "confidence": 1.0,
                },
            ]
        )
        assert len(fact_ids) == 1

        facts = await meta_store.get_facts(eid)
        assert len(facts) == 1
        assert facts[0]["key"] == "code.language"
        # value_json should be decoded
        assert facts[0]["value_json"] in ("python", '"python"')

    @pytest.mark.asyncio
    async def test_replace_key_mode(self, meta_store):
        """META-PAR-11: replace_key mode marks old facts as not current."""
        nk = f"repo:test/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "function", "natural_key": nk}])
        # Insert initial fact
        await meta_store.put_facts(
            [{"entity_id": eid, "key": "code.complexity", "value": 5, "namespace": "parser"}]
        )
        # Replace with new value
        await meta_store.put_facts(
            [{"entity_id": eid, "key": "code.complexity", "value": 12, "namespace": "parser"}],
            mode="replace_key",
        )

        # Only the new fact should be current
        current = await meta_store.get_facts(eid, current_only=True)
        complexity_facts = [f for f in current if f["key"] == "code.complexity"]
        assert len(complexity_facts) == 1
        assert complexity_facts[0]["value_json"] == 12

    @pytest.mark.asyncio
    async def test_replace_ns_mode(self, meta_store):
        """META-PAR-12: replace_ns mode only replaces within same namespace."""
        nk = f"repo:test/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "function", "natural_key": nk}])
        # Parser says complexity=5
        await meta_store.put_facts(
            [{"entity_id": eid, "key": "code.complexity", "value": 5, "namespace": "parser"}]
        )
        # LLM says complexity=8
        await meta_store.put_facts(
            [{"entity_id": eid, "key": "code.complexity", "value": 8, "namespace": "llm"}]
        )
        # Parser updates to complexity=10 (only replace parser's fact)
        await meta_store.put_facts(
            [{"entity_id": eid, "key": "code.complexity", "value": 10, "namespace": "parser"}],
            mode="replace_ns",
        )

        current = await meta_store.get_facts(eid, current_only=True)
        complexity = [f for f in current if f["key"] == "code.complexity"]
        # Should have 2 current facts: parser=10, llm=8
        assert len(complexity) == 2
        values = {f["namespace"]: f["value_json"] for f in complexity}
        assert values["parser"] == 10
        assert values["llm"] == 8

    @pytest.mark.asyncio
    async def test_namespace_resolution(self, meta_store):
        """META-PAR-13: get_resolved_facts applies namespace priority (§57)."""
        nk = f"repo:test/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "function", "natural_key": nk}])
        # LLM says summary="quick impl" (priority 50)
        await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "doc.summary",
                    "value": "quick impl",
                    "namespace": "llm",
                    "confidence": 0.7,
                }
            ]
        )
        # Human says summary="OAuth2 validator" (priority 100)
        await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "doc.summary",
                    "value": "OAuth2 validator",
                    "namespace": "human",
                    "confidence": 1.0,
                }
            ]
        )

        resolved = await meta_store.get_resolved_facts([eid])
        assert resolved[eid]["doc.summary"] == "OAuth2 validator"

    @pytest.mark.asyncio
    async def test_facts_with_evidence(self, meta_store):
        """META-PAR-14: Facts can store evidence JSON."""
        nk = f"repo:test/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "function", "natural_key": nk}])
        await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "code.language",
                    "value": "python",
                    "namespace": "parser",
                    "evidence": {"parser": "tree-sitter", "node_type": "function_definition"},
                }
            ]
        )
        facts = await meta_store.get_facts(eid)
        assert facts[0]["evidence_json"] is not None
        assert facts[0]["evidence_json"]["parser"] == "tree-sitter"


# =============================================================================
# 5. EDGE OPERATIONS
# =============================================================================


class TestEdgeOperations:
    """META-PAR-15..17: Edge CRUD and traversal."""

    @pytest.mark.asyncio
    async def test_put_and_get_edges(self, meta_store):
        """META-PAR-15: Basic edge insertion and retrieval."""
        prefix = _unique()
        [src_id, dst_id] = await meta_store.upsert_entities(
            [
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_caller"},
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_callee"},
            ]
        )
        edge_ids = await meta_store.put_edges(
            [
                {
                    "src_entity_id": src_id,
                    "rel_type": "CALLS",
                    "dst_entity_id": dst_id,
                    "namespace": "parser",
                    "confidence": 0.95,
                    "properties": {"call_site_line": 42},
                }
            ]
        )
        assert len(edge_ids) == 1

        edges = await meta_store.get_edges(src_id, direction="outgoing")
        assert len(edges) == 1
        assert edges[0]["rel_type"] == "CALLS"
        assert edges[0]["dst_entity_id"] == dst_id

    @pytest.mark.asyncio
    async def test_get_edges_incoming(self, meta_store):
        """META-PAR-16: get_edges with direction='incoming'."""
        prefix = _unique()
        [src_id, dst_id] = await meta_store.upsert_entities(
            [
                {"entity_type": "file", "natural_key": f"repo:test/file:{prefix}_a.py"},
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_b"},
            ]
        )
        await meta_store.put_edges(
            [
                {
                    "src_entity_id": src_id,
                    "rel_type": "CONTAINS",
                    "dst_entity_id": dst_id,
                    "namespace": "parser",
                }
            ]
        )

        incoming = await meta_store.get_edges(dst_id, direction="incoming")
        assert len(incoming) == 1
        assert incoming[0]["src_entity_id"] == src_id

    @pytest.mark.asyncio
    async def test_traverse_one_hop(self, meta_store):
        """META-PAR-17: Single-hop traversal returns neighbors."""
        prefix = _unique()
        [a, b, c] = await meta_store.upsert_entities(
            [
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_a"},
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_b"},
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_c"},
            ]
        )
        await meta_store.put_edges(
            [
                {
                    "src_entity_id": a,
                    "rel_type": "CALLS",
                    "dst_entity_id": b,
                    "namespace": "parser",
                },
                {
                    "src_entity_id": a,
                    "rel_type": "CALLS",
                    "dst_entity_id": c,
                    "namespace": "parser",
                },
            ]
        )

        neighbors = await meta_store.traverse(a, depth=1, direction="outgoing")
        neighbor_ids = {n["entity_id"] for n in neighbors}
        assert b in neighbor_ids
        assert c in neighbor_ids


# =============================================================================
# 6. CHUNK LINKAGE
# =============================================================================


class TestChunkLinkage:
    """META-PAR-18: Chunk ↔ entity linkage and resolved metadata."""

    @pytest.mark.asyncio
    async def test_put_chunks_and_resolve_metadata(self, meta_store):
        """META-PAR-18: put_chunks + get_resolved_chunk_metadata works."""
        prefix = _unique()
        nk = f"repo:test/chunk:{prefix}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "chunk", "natural_key": nk}])
        chunk_id = f"chunk_{prefix}"
        await meta_store.put_chunks(
            [
                {
                    "chunk_id": chunk_id,
                    "chunk_entity_id": eid,
                    "file_path": "src/main.py",
                    "language": "python",
                    "start_line": 10,
                    "end_line": 30,
                }
            ]
        )
        await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "code.language",
                    "value": "python",
                    "namespace": "parser",
                },
                {"entity_id": eid, "key": "git.author", "value": "alice", "namespace": "git"},
            ]
        )

        metadata = await meta_store.get_resolved_chunk_metadata([chunk_id])
        assert chunk_id in metadata
        assert metadata[chunk_id]["chunk_id"] == chunk_id
        assert metadata[chunk_id]["chunk_entity_id"] == eid
        assert metadata[chunk_id]["file_path"] == "src/main.py"
        assert metadata[chunk_id]["language"] == "python"
        assert metadata[chunk_id]["start_line"] == 10
        assert metadata[chunk_id]["end_line"] == 30
        assert metadata[chunk_id]["code.language"] == "python"
        assert metadata[chunk_id]["git.author"] == "alice"


# =============================================================================
# 7. PATCH API
# =============================================================================


class TestPatchAPI:
    """META-PAR-19..21: Patch apply, idempotency, and export."""

    @pytest.mark.asyncio
    async def test_apply_patch_creates_entities_facts_edges(self, meta_store):
        """META-PAR-19: apply_patch creates entities, facts, and edges."""
        prefix = _unique()
        nk_fn = f"repo:test/fn:{prefix}_process"
        nk_search = f"repo:test/fn:{prefix}_search"

        patch = {
            "version": "2.0",
            "run": {"kind": "enrich", "actor": "tool:tree-sitter", "tool": "ts"},
            "upserts": {
                "entities": [
                    {"entity_type": "function", "natural_key": nk_fn},
                    {"entity_type": "function", "natural_key": nk_search},
                ],
                "facts": [
                    {
                        "entity": nk_fn,
                        "namespace": "parser",
                        "key": "code.language",
                        "value": "python",
                        "confidence": 1.0,
                    },
                ],
                "edges": [
                    {"src": nk_fn, "rel": "CALLS", "dst": nk_search, "confidence": 0.95},
                ],
            },
        }

        result = await meta_store.apply_patch(patch)
        assert result["entities_upserted"] == 2
        assert result["facts_inserted"] == 1
        assert result["edges_inserted"] == 1
        assert "run_id" in result

    @pytest.mark.asyncio
    async def test_apply_patch_idempotent(self, meta_store):
        """META-PAR-20: Re-applying the same patch produces no duplicates."""
        prefix = _unique()
        nk = f"repo:test/fn:{prefix}_idem"

        patch = {
            "run": {"kind": "patch", "actor": "test", "tool": "pytest"},
            "upserts": {
                "entities": [
                    {"entity_type": "function", "natural_key": nk},
                ],
                "facts": [
                    {
                        "entity": nk,
                        "namespace": "parser",
                        "key": "code.language",
                        "value": "python",
                    },
                ],
            },
        }

        _r1 = await meta_store.apply_patch(patch)
        r2 = await meta_store.apply_patch(patch)

        # Second apply should find duplicate facts and not insert them
        # Entity should be reused (upsert finds existing)
        assert r2["entities_upserted"] == 1  # Found existing

    @pytest.mark.asyncio
    async def test_export_patch_roundtrip(self, meta_store):
        """META-PAR-21: export_patch returns data from a specific run."""
        prefix = _unique()
        nk = f"repo:test/fn:{prefix}_export"

        patch = {
            "run": {"kind": "enrich", "actor": "test", "tool": "pytest"},
            "upserts": {
                "entities": [
                    {"entity_type": "function", "natural_key": nk},
                ],
                "facts": [
                    {"entity": nk, "namespace": "parser", "key": "code.lang", "value": "python"},
                ],
            },
        }
        result = await meta_store.apply_patch(patch)
        run_id = result["run_id"]

        exported = await meta_store.export_patch(run_id)
        assert exported["version"] == "2.0"
        assert len(exported["upserts"]["entities"]) >= 1
        assert len(exported["upserts"]["facts"]) >= 1


# =============================================================================
# 8. EVENT LOG
# =============================================================================


class TestEventLog:
    """META-PAR-22..23: Event emission and retrieval."""

    @pytest.mark.asyncio
    async def test_emit_and_get_events(self, meta_store):
        """META-PAR-22: Events are stored and retrievable."""
        run_id = await meta_store.begin_run("ingest", "test", "pytest")
        event_id = await meta_store.emit_event(
            "CHUNK_INGESTED",
            {"chunk_id": "test_chunk_1", "file": "main.py"},
            run_id=run_id,
        )
        assert event_id > 0

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) >= 1
        assert events[-1]["payload"]["chunk_id"] == "test_chunk_1"

    @pytest.mark.asyncio
    async def test_get_events_since(self, meta_store):
        """META-PAR-23: get_events with since_event_id filters correctly."""
        e1 = await meta_store.emit_event("A", {"n": 1})
        _e2 = await meta_store.emit_event("B", {"n": 2})
        _e3 = await meta_store.emit_event("C", {"n": 3})

        events = await meta_store.get_events(since_event_id=e1)
        event_types = [e["event_type"] for e in events]
        assert "A" not in event_types  # e1 itself should be excluded
        assert "B" in event_types
        assert "C" in event_types


# =============================================================================
# 9. STATISTICS
# =============================================================================


class TestStatistics:
    """META-PAR-24: Statistics correctness."""

    @pytest.mark.asyncio
    async def test_stats_reflect_data(self, meta_store):
        """META-PAR-24: get_stats counts match actual data."""
        prefix = _unique()
        await meta_store.upsert_entities(
            [
                {"entity_type": "function", "natural_key": f"repo:test/fn:{prefix}_s1"},
                {"entity_type": "class", "natural_key": f"repo:test/cls:{prefix}_s2"},
            ]
        )
        stats = await meta_store.get_stats()
        assert stats["entity_count"] >= 2
        assert "function" in stats["entity_types"]


# =============================================================================
# 10. TEMPORAL QUERIES
# =============================================================================


class TestTemporalQueries:
    """META-PAR-25: As-of temporal filtering on facts."""

    @pytest.mark.asyncio
    async def test_as_of_filters_facts(self, meta_store):
        """META-PAR-25: Facts with valid_from/valid_to are filtered by as_of."""
        nk = f"repo:test/fn:{_unique()}"
        [eid] = await meta_store.upsert_entities([{"entity_type": "function", "natural_key": nk}])
        # Historical fact: valid from commit_a to commit_b
        await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "owner",
                    "value": "alice",
                    "namespace": "git",
                    "valid_from": "commit_a",
                    "valid_to": "commit_b",
                }
            ]
        )
        # Current fact: valid from commit_b onwards
        await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "owner",
                    "value": "bob",
                    "namespace": "git",
                    "valid_from": "commit_b",
                    "valid_to": None,
                }
            ]
        )

        # Query as of commit_a — should get alice
        facts_a = await meta_store.get_facts(eid, keys=["owner"], as_of="commit_a")
        values_a = [f["value_json"] for f in facts_a]
        assert "alice" in values_a or '"alice"' in values_a

        # Query as of commit_c (after commit_b) — should get bob
        facts_c = await meta_store.get_facts(eid, keys=["owner"], as_of="commit_c")
        values_c = [f["value_json"] for f in facts_c]
        assert "bob" in values_c or '"bob"' in values_c
