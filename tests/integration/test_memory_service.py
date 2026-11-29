# tests/integration/test_memory_service.py
"""
MemoryService Integration Tests — Phase 7C (P7C-01, P7C-06).

Validates the full memory CRUD pipeline against a real SqliteMetaStore.
These tests exercise the decisions documented in MemoryService:

    D1: Memory items are MetaStore entities (verified: entities exist after add)
    D3: Tiers are facts (verified: memory.tier fact present)
    D5: Deletion = tombstone (verified: tombstone fact, item filtered from search)
    D6: Dedup via content hash (verified: duplicate returns existing)
    D7: Composite scoring (verified: search returns scored results)

References:
    - Spec §83: MemoryService Orchestrator
    - Spec §202.2 P7C-01: Memory service core
    - Spec §202.2 P7C-06: Memory ↔ MetaStore integration
    - Spec §202.3: Exit criteria: remember() → meta.get_entity() succeeds
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio

from semantiscan.memory.models import (
    MemoryItem,
    MemoryKind,
    MemoryLink,
    MemoryQuery,
    MemoryTier,
)
from semantiscan.memory.service import MemoryService
from semantiscan.metastore.sqlite_store import SqliteMetaStore

# =============================================================================
# FIXTURES
# =============================================================================


@pytest_asyncio.fixture
async def meta_store():
    """In-memory SqliteMetaStore for testing."""
    store = SqliteMetaStore(":memory:")
    await store.ensure_schema()
    yield store
    await store.close()


@pytest_asyncio.fixture
async def memory_service(meta_store):
    """MemoryService with MetaStore only (no vector store)."""
    return MemoryService(meta_store=meta_store)


# =============================================================================
# P7C-01: MEMORY SERVICE CORE
# =============================================================================


class TestMemoryAdd:
    """Test MemoryService.add() — the intake pipeline."""

    @pytest.mark.asyncio
    async def test_add_creates_entity(self, memory_service, meta_store):
        """add() creates a MetaStore entity (Decision D1).

        EXIT CRITERION: remember() → meta.get_entity() succeeds.
        """
        item = MemoryItem(text="User prefers Python for data analysis")
        result = await memory_service.add(item)

        assert result.entity_id is not None

        # Verify entity exists in MetaStore
        entity = await meta_store.get_entity(result.entity_id)
        assert entity is not None
        assert entity["entity_type"] == "memory_item"

    @pytest.mark.asyncio
    async def test_add_creates_facts(self, memory_service, meta_store):
        """add() creates facts for all memory fields (Decision D3)."""
        item = MemoryItem(
            text="Auth uses OAuth2",
            tier=MemoryTier.SEMANTIC,
            kind=MemoryKind.LONG_TERM,
            importance=0.8,
            tags=["auth", "security"],
        )
        result = await memory_service.add(item)

        facts = await meta_store.get_facts(result.entity_id)
        fact_keys = {f["key"] for f in facts}

        # Core fields become facts
        assert "memory.text" in fact_keys
        assert "memory.tier" in fact_keys
        assert "memory.kind" in fact_keys
        assert "memory.importance" in fact_keys
        assert "memory.tags" in fact_keys
        assert "memory.content_hash" in fact_keys

    @pytest.mark.asyncio
    async def test_add_with_session_creates_edge(self, memory_service, meta_store):
        """add() with session_id links memory to session entity."""
        item = MemoryItem(
            text="Discussed auth refactoring",
            tier=MemoryTier.EPISODIC,
            session_id="sess_001",
        )
        result = await memory_service.add(item)

        edges = await meta_store.get_edges(result.entity_id, direction="outgoing")
        pinned_edges = [e for e in edges if e["rel_type"] == "PINNED_TO"]
        assert len(pinned_edges) == 1

    @pytest.mark.asyncio
    async def test_add_emits_event(self, memory_service, meta_store):
        """add() emits MEMORY_ADDED event (§92.1)."""
        item = MemoryItem(text="Test event emission")
        await memory_service.add(item)

        events = await meta_store.get_events(event_type="memory_added")
        assert len(events) >= 1
        payload = events[-1]["payload"]
        assert payload["tier"] == "episodic"

    @pytest.mark.asyncio
    async def test_add_computes_content_hash(self, memory_service):
        """add() computes and stores content hash (Decision D6)."""
        item = MemoryItem(text="Hash me please")
        result = await memory_service.add(item)
        assert result.content_hash is not None
        assert len(result.content_hash) == 64  # SHA-256 hex length


class TestMemoryDedup:
    """Test deduplication behavior (Decision D6)."""

    @pytest.mark.asyncio
    async def test_duplicate_returns_existing(self, memory_service, meta_store):
        """Adding same text twice returns the existing item."""
        item1 = MemoryItem(text="Module X handles authentication")
        result1 = await memory_service.add(item1)

        item2 = MemoryItem(text="Module X handles authentication")
        result2 = await memory_service.add(item2)

        # Same entity returned
        assert result2.entity_id == result1.entity_id

        # Only one entity exists
        entities = await meta_store.search_entities(entity_type="memory_item")
        assert len(entities) == 1

    @pytest.mark.asyncio
    async def test_normalized_duplicate_detected(self, memory_service, meta_store):
        """Normalization catches trivial formatting differences."""
        item1 = MemoryItem(text="The auth module uses OAuth2.")
        await memory_service.add(item1)

        item2 = MemoryItem(text="the auth module uses oauth2")
        await memory_service.add(item2)

        entities = await meta_store.search_entities(entity_type="memory_item")
        assert len(entities) == 1

    @pytest.mark.asyncio
    async def test_different_content_not_deduped(self, memory_service, meta_store):
        """Different content creates separate entities."""
        await memory_service.add(MemoryItem(text="Auth uses OAuth2"))
        await memory_service.add(MemoryItem(text="Payments use Stripe"))

        entities = await meta_store.search_entities(entity_type="memory_item")
        assert len(entities) == 2

    @pytest.mark.asyncio
    async def test_same_content_isolated_across_scopes(self, memory_service, meta_store):
        """Identical text in different tenant/workspace scopes is not deduplicated."""
        text = "Shared wording must remain private to its memory scope"
        first = await memory_service.add(
            MemoryItem(text=text, tenant_id="tenant-a", workspace_id="workspace-a")
        )
        second = await memory_service.add(
            MemoryItem(text=text, tenant_id="tenant-a", workspace_id="workspace-b")
        )
        third = await memory_service.add(
            MemoryItem(text=text, tenant_id="tenant-b", workspace_id="workspace-a")
        )

        assert len({first.entity_id, second.entity_id, third.entity_id}) == 3
        entities = await meta_store.search_entities(entity_type="memory_item")
        assert len(entities) == 3


class TestMemorySearch:
    """Test MemoryService.search() — retrieval pipeline."""

    @pytest.mark.asyncio
    async def test_search_finds_items(self, memory_service):
        """search() returns matching items via MetaStore fallback."""
        wanted = await memory_service.add(MemoryItem(text="Python is great for ML"))
        await memory_service.add(MemoryItem(text="JavaScript for frontend"))

        # MetaStore-only search (no vector store configured)
        response = await memory_service.search(MemoryQuery(text="What did we learn about Python?"))
        assert [row.item.entity_id for row in response.results] == [wanted.entity_id]
        assert response.strategy_used == "metastore" and response.relevance_source == "lexical"

    @pytest.mark.asyncio
    async def test_empty_vector_index_finds_older_eligible_word_matches(self, memory_service, meta_store):
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

        wanted = await memory_service.add(MemoryItem(text="SQLite data is retained here."))
        for number in range(4):
            await memory_service.add(MemoryItem(
                text=f"SQLite data in expired memory {number}",
                expires_at=datetime.now(UTC) - timedelta(days=1),
            ))
        vector = InMemoryVectorStore()
        await vector.create_collection(wanted.collection_name())
        service = MemoryService(meta_store=meta_store, embedder=SimpleEmbedder(dim=64), vector_store=vector)
        result = await service.preview_search(MemoryQuery(text="SQLite data", limit=1))
        assert result.collections_searched == [wanted.collection_name()]
        assert result.strategy_used == "metastore" and result.relevance_source == "lexical"
        assert result.eligible_candidates == 1
        assert [row.item.entity_id for row in result.results] == [wanted.entity_id]

    @pytest.mark.asyncio
    async def test_search_filters_tombstoned(self, memory_service):
        """search() excludes tombstoned items (Decision D5)."""
        item = MemoryItem(text="Forget this memory")
        result = await memory_service.add(item)

        await memory_service.forget(result.entity_id)

        response = await memory_service.search(MemoryQuery(text="memory_item"))
        found_ids = [r.item.entity_id for r in response.results]
        assert result.entity_id not in found_ids

    @pytest.mark.asyncio
    async def test_search_filters_by_tier(self, memory_service):
        """search() respects tier filter."""
        await memory_service.add(
            MemoryItem(
                text="Core fact",
                tier=MemoryTier.CORE,
            )
        )
        await memory_service.add(
            MemoryItem(
                text="Episodic event",
                tier=MemoryTier.EPISODIC,
            )
        )

        response = await memory_service.search(MemoryQuery(text="memory_item", tiers=["core"]))
        for r in response.results:
            assert r.item.tier == MemoryTier.CORE

    @pytest.mark.asyncio
    async def test_search_emits_event(self, memory_service, meta_store):
        """search() emits MEMORY_SEARCHED event (§92.1)."""
        await memory_service.add(MemoryItem(text="Searchable"))
        await memory_service.search(MemoryQuery(text="memory_item"))

        events = await meta_store.get_events(event_type="memory_searched")
        assert len(events) >= 1

    @pytest.mark.asyncio
    async def test_preview_uses_same_ranking_without_recording_access(self, memory_service, meta_store):
        first = await memory_service.add(MemoryItem(
            text="Prefer SQLite", tenant_id="tenant-a", workspace_id="workspace-a", importance=0.9,
        ))
        await memory_service.add(MemoryItem(
            text="Use Postgres for shared jobs", tenant_id="tenant-a", workspace_id="workspace-a", importance=0.3,
        ))
        await memory_service.add(MemoryItem(
            text="Other workspace fact", tenant_id="tenant-a", workspace_id="workspace-b", importance=1,
        ))
        query = MemoryQuery(text="memory_item", tenant_id="tenant-a", workspace_id="workspace-a", limit=1)
        access = (await memory_service.get(first.entity_id)).access_count
        preview = await memory_service.preview_search(query)
        assert preview.strategy_used == "metastore"
        assert preview.eligible_candidates == 2
        selected, = preview.results
        assert selected.item.entity_id == first.entity_id and selected.vector_score == 0.5
        assert (await memory_service.get(first.entity_id)).access_count == access
        assert await meta_store.get_events(event_type="memory_searched") == []
        observed = await memory_service.search(query)
        assert observed.eligible_candidates == preview.eligible_candidates
        assert observed.results[0].item.entity_id == selected.item.entity_id
        assert (await memory_service.get(first.entity_id)).access_count == access + 1
        assert len(await meta_store.get_events(event_type="memory_searched")) == 1

    @pytest.mark.asyncio
    async def test_sqlite_preview_reads_existing_scope_without_schema_or_access_writes(self, tmp_path, monkeypatch):
        from sqlite3 import OperationalError

        from semantiscan.exceptions import ConfigurationError
        from semantiscan.memory import factory

        path = tmp_path / "memory #1.db"
        writer = SqliteMetaStore(path)
        await writer.ensure_schema()
        reader = SqliteMetaStore(path, read_only=True)
        service = MemoryService(meta_store=writer)
        query = MemoryQuery(text="SQLite design", tenant_id="tenant", workspace_id="repo", limit=1)
        config = {"metastore": {"backend": "sqlite", "sqlite_path": str(path)}}

        async def forbidden(*args, **kwargs):
            pytest.fail("Draft lookup initialized a backend")

        monkeypatch.setattr(factory, "build_meta_store", forbidden)
        try:
            saved = await service.add(MemoryItem(
                text="The SQLite design uses a single writer.", tenant_id="tenant", workspace_id="repo", importance=1,
            ))
            await service.add(MemoryItem(
                text="A foreign SQLite design.", tenant_id="tenant", workspace_id="another", importance=1,
            ))
            preview = await factory.preview_sqlite_memory(query, config)
            assert preview.relevance_source == "lexical"
            assert [result.item.entity_id for result in preview.results] == [saved.entity_id]
            assert not await writer.get_events(event_type="memory_searched")
            assert (await service.get(saved.entity_id)).access_count == 0
            assert (await service.search(query)).results[0].item.entity_id == saved.entity_id
            assert len(await writer.get_events(event_type="memory_searched")) == 1

            original = await reader.get_entity(saved.entity_id)
            late = await service.add(MemoryItem(text="Newly committed SQLite design.", tenant_id="tenant", workspace_id="repo"))
            assert await reader.get_entity(saved.entity_id) == original
            assert await reader.get_entity(late.entity_id) is None
            with pytest.raises(OperationalError, match="readonly"):
                await reader.execute("DELETE FROM meta_entities")
            missing = tmp_path / "missing" / "memories.db"
            with pytest.raises(ConfigurationError, match="does not exist"):
                await factory.preview_sqlite_memory(query, {"metastore": {"sqlite_path": str(missing)}})
            assert not missing.parent.exists()
            with pytest.raises(ConfigurationError, match="requires a persistent SQLite"):
                await factory.preview_sqlite_memory(query, {"metastore": {"backend": "postgres"}})
        finally:
            await reader.close()
            await writer.close()

    @pytest.mark.asyncio
    async def test_search_returns_scores(self, memory_service):
        """search() returns composite scores (Decision D7)."""
        await memory_service.add(MemoryItem(text="Scored item"))

        response = await memory_service.search(MemoryQuery(text="memory_item"))
        if response.results:
            r = response.results[0]
            assert r.score >= 0.0
            assert r.score <= 1.0

    @pytest.mark.asyncio
    async def test_metastore_fallback_isolates_tenant_and_workspace(self, memory_service):
        """MetaStore-only search never returns another memory scope."""
        wanted = await memory_service.add(
            MemoryItem(
                text="Scoped fallback fact",
                tenant_id="tenant-a",
                workspace_id="workspace-a",
            )
        )
        await memory_service.add(
            MemoryItem(
                text="Scoped fallback fact",
                tenant_id="tenant-a",
                workspace_id="workspace-b",
            )
        )
        await memory_service.add(
            MemoryItem(
                text="Scoped fallback fact",
                tenant_id="tenant-b",
                workspace_id="workspace-a",
            )
        )

        response = await memory_service.search(
            MemoryQuery(
                text="memory_item",
                tenant_id="tenant-a",
                workspace_id="workspace-a",
            )
        )

        assert [result.item.entity_id for result in response.results] == [wanted.entity_id]

    @pytest.mark.asyncio
    async def test_vector_search_isolates_tenant_and_workspace(self, meta_store):
        """Vector search uses only the requested scope's collection and metadata."""
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

        service = MemoryService(
            meta_store=meta_store,
            embedder=SimpleEmbedder(dim=64),
            vector_store=InMemoryVectorStore(),
        )
        wanted = await service.add(
            MemoryItem(
                text="Scoped vector fact",
                tenant_id="tenant-a",
                workspace_id="workspace-a",
            )
        )
        await service.add(
            MemoryItem(
                text="Scoped vector fact",
                tenant_id="tenant-a",
                workspace_id="workspace-b",
            )
        )
        await service.add(
            MemoryItem(
                text="Scoped vector fact",
                tenant_id="tenant-b",
                workspace_id="workspace-a",
            )
        )

        response = await service.search(
            MemoryQuery(
                text="Scoped vector fact",
                tenant_id="tenant-a",
                workspace_id="workspace-a",
            )
        )

        assert response.strategy_used == "vector"
        assert [result.item.entity_id for result in response.results] == [wanted.entity_id]


class TestMemoryForget:
    """Test MemoryService.forget() — tombstone deletion."""

    @pytest.mark.asyncio
    async def test_forget_sets_tombstone(self, memory_service, meta_store):
        """forget() sets memory.tombstone fact (Decision D5)."""
        item = MemoryItem(text="Will be forgotten")
        result = await memory_service.add(item)

        success = await memory_service.forget(result.entity_id)
        assert success is True

        # Tombstone fact exists
        facts = await meta_store.get_facts(result.entity_id, keys=["memory.tombstone"])
        assert len(facts) >= 1
        tombstone_val = facts[0].get("value_json", facts[0].get("value"))
        assert tombstone_val is True or tombstone_val == "true" or tombstone_val == 1

    @pytest.mark.asyncio
    async def test_forget_preserves_entity(self, memory_service, meta_store):
        """forget() does NOT delete the MetaStore entity (audit trail)."""
        item = MemoryItem(text="Audit me")
        result = await memory_service.add(item)

        await memory_service.forget(result.entity_id)

        entity = await meta_store.get_entity(result.entity_id)
        assert entity is not None  # Entity still exists

    @pytest.mark.asyncio
    async def test_forget_emits_event(self, memory_service, meta_store):
        """forget() emits MEMORY_FORGOTTEN event."""
        item = MemoryItem(text="Forgettable")
        result = await memory_service.add(item)
        await memory_service.forget(result.entity_id)

        events = await meta_store.get_events(event_type="memory_forgotten")
        assert len(events) >= 1

    @pytest.mark.asyncio
    async def test_forget_nonexistent_returns_false(self, memory_service):
        """forget() on nonexistent entity returns False."""
        result = await memory_service.forget("nonexistent-uuid")
        assert result is False

    @pytest.mark.asyncio
    async def test_receipt_retries_vector_cleanup_and_guards_linked_derivatives(self, meta_store):
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

        class UnavailableExactReads(InMemoryVectorStore):
            unavailable = False

            async def get(self, collection, ids):
                if self.unavailable:
                    raise ConnectionError("vector read unavailable")
                return await super().get(collection, ids)

            async def delete(self, collection, ids):
                if not self.unavailable:
                    return await super().delete(collection, ids)
                return 0

        vector = UnavailableExactReads()
        service = MemoryService(meta_store=meta_store, embedder=SimpleEmbedder(dim=64), vector_store=vector)
        scope = {"tenant_id": "wairu", "workspace_id": "project"}
        root = await service.add(MemoryItem(text="Wairu alpha source", **scope))
        child = await service.add(MemoryItem(text="Wairu alpha summary", **scope))
        leaf = await service.add(MemoryItem(text="Wairu alpha distilled", **scope))
        safe = await service.add(MemoryItem(text="Wairu alpha independent", **scope))
        for derived, source in ((child, root), (leaf, child)):
            await service.link(MemoryLink(src_id=derived.entity_id, dst_id=source.entity_id, rel_type="DERIVED_FROM"))

        query = MemoryQuery(text="Wairu alpha", **scope)

        async def recalled():
            return {row.item.entity_id for row in (await service.preview_search(query)).results}

        await meta_store.put_facts([
            {"entity_id": root.entity_id, "key": "memory.tombstone", "value": True, "namespace": "system"},
        ])
        assert await recalled() == {child.entity_id, leaf.entity_id, safe.entity_id}
        foreign = await service.forget_with_receipt(root.entity_id, tenant_id="wairu", workspace_id="other")
        assert foreign.status == "not_found" and foreign.run_id is None and not foreign.records
        assert await recalled() == {child.entity_id, leaf.entity_id, safe.entity_id}

        vector.unavailable = True
        partial = await service.forget_with_receipt(root.entity_id, **scope)
        assert partial.status == "partial" and partial.recall == "excluded" and partial.lineage == "checked"
        assert {(r.entity_id, r.relation, r.vector) for r in partial.records} == {
            (root.entity_id, "requested", "unverified"),
            (child.entity_id, "derived", "unverified"),
            (leaf.entity_id, "derived", "unverified"),
        }
        assert await recalled() == {safe.entity_id}

        vector.unavailable = False
        late = await service.add(MemoryItem(text="Wairu alpha late-linked", **scope))
        await service.link(MemoryLink(src_id=late.entity_id, dst_id=leaf.entity_id, rel_type="DERIVED_FROM"))
        assert await recalled() == {safe.entity_id}
        assert not await service.is_recallable(await service.get(late.entity_id))
        final = await service.forget_with_receipt(root.entity_id, **scope)
        assert final.status == "forgotten" and len(final.records) == 4
        assert all(row.metastore == "excluded" and row.vector == "removed" for row in final.records)
        assert [row["id"] for row in await vector.get(root.collection_name(), [safe.entity_id, root.entity_id])] == [safe.entity_id]
        assert (await service.get(root.entity_id)).text == "Wairu alpha source"
        events = await meta_store.get_events(event_type="memory_forgotten")
        assert [event["payload"] for event in events if event["run_id"] == final.run_id] == [
            {"entity_id": root.entity_id, **final.model_dump(mode="json")}
        ]
        assert "Wairu alpha" not in final.model_dump_json()
        again = await service.forget_with_receipt(root.entity_id, **scope)
        assert again.status == "forgotten" and {row.vector for row in again.records} == {"absent"}

    @pytest.mark.asyncio
    async def test_forget_during_vector_upsert_does_not_restore_recall(self, meta_store):
        from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

        started, release = asyncio.Event(), asyncio.Event()

        class PausedUpsert(InMemoryVectorStore):
            async def add(self, collection, ids, embeddings, documents, metadatas=None):
                started.set()
                await release.wait()
                await super().add(collection, ids, embeddings, documents, metadatas)

        vector = PausedUpsert()
        service = MemoryService(meta_store=meta_store, embedder=SimpleEmbedder(dim=64), vector_store=vector)
        item = MemoryItem(text="Forget me during indexing", tenant_id="wairu", workspace_id="project")
        add = asyncio.create_task(service.add(item))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            receipt = await service.forget_with_receipt(item.entity_id, tenant_id="wairu", workspace_id="project")
            assert receipt.status == "forgotten" and receipt.records[0].vector == "absent"
        finally:
            release.set()
            await add
        assert await vector.get(item.collection_name(), [item.entity_id]) == []
        assert not await service.is_recallable(await service.get(item.entity_id))


class TestMemoryLink:
    """Test MemoryService.link() — edge creation."""

    @pytest.mark.asyncio
    async def test_link_creates_edge(self, memory_service, meta_store):
        """link() creates a typed edge between entities."""
        item1 = await memory_service.add(MemoryItem(text="Memory A"))
        item2 = await memory_service.add(MemoryItem(text="Memory B"))

        edge_id = await memory_service.link(
            MemoryLink(
                src_id=item1.entity_id,
                dst_id=item2.entity_id,
                rel_type="SUPPORTS",
            )
        )
        assert edge_id is not None

        edges = await meta_store.get_edges(item1.entity_id, direction="outgoing")
        supports = [e for e in edges if e["rel_type"] == "SUPPORTS"]
        assert len(supports) == 1

    @pytest.mark.asyncio
    async def test_link_invalid_source_raises(self, memory_service):
        """link() raises if source entity doesn't exist."""
        item = await memory_service.add(MemoryItem(text="Target"))
        with pytest.raises(ValueError, match="Source entity not found"):
            await memory_service.link(
                MemoryLink(
                    src_id="nonexistent",
                    dst_id=item.entity_id,
                    rel_type="SUPPORTS",
                )
            )


class TestMemoryGet:
    """Test MemoryService.get() — single item retrieval."""

    @pytest.mark.asyncio
    async def test_get_by_entity_id(self, memory_service):
        """get() retrieves by entity_id."""
        item = await memory_service.add(
            MemoryItem(
                text="Retrievable",
                importance=0.9,
                tier=MemoryTier.CORE,
            )
        )
        result = await memory_service.get(item.entity_id)
        assert result is not None
        assert result.text == "Retrievable"
        assert result.importance == 0.9
        assert result.tier == MemoryTier.CORE

    @pytest.mark.asyncio
    async def test_get_by_natural_key(self, memory_service):
        """get() retrieves by natural_key."""
        item = MemoryItem(text="Key lookup test")
        await memory_service.add(item)
        natural_key = item.natural_key()

        result = await memory_service.get(natural_key)
        assert result is not None
        assert result.text == "Key lookup test"

    @pytest.mark.asyncio
    async def test_get_nonexistent_returns_none(self, memory_service):
        """get() returns None for nonexistent entity."""
        result = await memory_service.get("nonexistent-uuid")
        assert result is None

    @pytest.mark.asyncio
    async def test_extended_fields_round_trip_through_get_and_search(self, memory_service):
        """Scope, provenance, timestamps, and custom metadata survive persistence."""
        updated_at = datetime(2026, 8, 12, 9, 30, tzinfo=UTC)
        original = MemoryItem(
            text="Complete field round-trip marker",
            tenant_id="tenant-roundtrip",
            workspace_id="workspace-roundtrip",
            summary="Concise retained summary",
            evidence={"source": "test", "lines": [10, 12]},
            visibility="workspace",
            updated_at=updated_at,
            metadata={"custom": {"nested": True}, "rank": 7},
        )
        stored = await memory_service.add(original)

        fetched = await memory_service.get(stored.entity_id)
        assert fetched is not None
        response = await memory_service.search(
            MemoryQuery(
                text="memory_item",
                tenant_id=original.tenant_id,
                workspace_id=original.workspace_id,
            )
        )
        searched = next(
            result.item for result in response.results if result.item.entity_id == stored.entity_id
        )

        for item in (fetched, searched):
            assert item.tenant_id == original.tenant_id
            assert item.workspace_id == original.workspace_id
            assert item.summary == original.summary
            assert item.evidence == original.evidence
            assert item.visibility == original.visibility
            assert item.updated_at == updated_at
            assert item.metadata == original.metadata


class TestMemoryImportance:
    """Test importance update and decay."""

    @pytest.mark.asyncio
    async def test_update_importance(self, memory_service, meta_store):
        """update_importance() sets new importance score."""
        item = await memory_service.add(
            MemoryItem(
                text="Importance test",
                importance=0.5,
            )
        )

        await memory_service.update_importance(item.entity_id, 0.9, reason="manual")

        result = await memory_service.get(item.entity_id)
        assert result.importance == 0.9

    @pytest.mark.asyncio
    async def test_update_importance_emits_event(self, memory_service, meta_store):
        """update_importance() emits event with old and new values."""
        item = await memory_service.add(
            MemoryItem(
                text="Event test",
                importance=0.5,
            )
        )
        await memory_service.update_importance(item.entity_id, 0.8)

        events = await meta_store.get_events(event_type="memory_importance_updated")
        assert len(events) >= 1


class TestMemoryConsolidate:
    """Test consolidation (decay sweep)."""

    @pytest.mark.asyncio
    async def test_consolidate_runs(self, memory_service, meta_store):
        """consolidate() executes without error and returns result."""
        await memory_service.add(MemoryItem(text="Consolidation target"))
        result = await memory_service.consolidate()

        assert result.items_scanned >= 1
        assert result.run_id is not None

    @pytest.mark.asyncio
    async def test_consolidate_emits_event(self, memory_service, meta_store):
        """consolidate() emits MEMORY_CONSOLIDATED event."""
        await memory_service.add(MemoryItem(text="Consolidatable"))
        await memory_service.consolidate()

        events = await meta_store.get_events(event_type="memory_consolidated")
        assert len(events) >= 1


class TestMemoryHealthCheck:
    """Test health check diagnostics."""

    @pytest.mark.asyncio
    async def test_health_check_healthy(self, memory_service):
        """health_check() reports healthy on clean state."""
        await memory_service.add(MemoryItem(text="Healthy memory"))
        health = await memory_service.health_check()

        assert health["status"] == "healthy"
        assert health["stats"]["total_items"] >= 1

    @pytest.mark.asyncio
    async def test_health_check_counts_tombstoned(self, memory_service):
        """health_check() reports tombstoned items."""
        item = await memory_service.add(MemoryItem(text="Will die"))
        await memory_service.forget(item.entity_id)

        health = await memory_service.health_check()
        assert health["stats"]["tombstoned"] >= 1


class TestWorkingMemoryIntegration:
    """Test working memory buffer via MemoryService."""

    def test_working_property(self, memory_service):
        """working property returns the buffer (Decision D2)."""
        buf = memory_service.working
        assert buf is not None
        assert buf.capacity == 50  # Default from config

    def test_working_add_and_context(self, memory_service):
        """Working memory add → get_context round-trip."""
        memory_service.working.add("Current task: fix auth bug")
        ctx = memory_service.working.get_context()
        assert "fix auth bug" in ctx


# =============================================================================
# CROSS-PHASE: CP-08 (§209.1.2)
# =============================================================================


class TestCrossPhaseCP08:
    """CP-08: remember("X") → recall("X") → forget("X") → recall("X") == empty."""

    @pytest.mark.asyncio
    async def test_remember_recall_forget_cycle(self, memory_service):
        """Full CRUD cycle: add → search → forget → search."""
        # Remember
        item = await memory_service.add(
            MemoryItem(
                text="The secret auth key is rotated weekly",
                tier=MemoryTier.SEMANTIC,
                importance=0.9,
            )
        )
        assert item.entity_id is not None

        # Recall — should find it
        response = await memory_service.search(MemoryQuery(text="memory_item"))
        found_ids = {r.item.entity_id for r in response.results}
        assert item.entity_id in found_ids

        # Forget
        success = await memory_service.forget(item.entity_id)
        assert success is True

        # Recall again — should NOT find it
        response = await memory_service.search(MemoryQuery(text="memory_item"))
        found_ids = {r.item.entity_id for r in response.results}
        assert item.entity_id not in found_ids
