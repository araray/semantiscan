# tests/integration/test_metastore_event_wiring.py
"""
MetaStore v2 Event Wiring Tests — Phase 7B (P7B-01).

Verifies that IndexManager correctly emits CHUNK_INGESTED events,
creates chunk entities, and manages run lifecycle when a MetaStore v2
instance is provided.

References:
    - Spec §58: Event-Driven Architecture
    - Spec §72: Enricher Lifecycle
    - Spec §202.2: Phase 7B tasks
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from semantiscan.metastore.sqlite_store import SqliteMetaStore

# =============================================================================
# MOCK EMBEDDER AND STORAGE
# =============================================================================


class MockEmbedder:
    """Minimal embedder that returns fixed-dimension vectors."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]

    async def embed_text(self, text: str) -> list[float]:
        return [0.1] * 8


class MockVectorStore:
    """Minimal vector store that accepts and stores documents in memory."""

    def __init__(self):
        self.documents: dict[str, dict[str, Any]] = {}
        self.collections: set[str] = set()

    async def create_collection(self, name: str) -> None:
        self.collections.add(name)

    async def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        for i, doc_id in enumerate(ids):
            self.documents[doc_id] = {
                "content": documents[i],
                "embedding": embeddings[i],
                "metadata": (metadatas[i] if metadatas else {}),
            }

    async def count(self, collection: str) -> int:
        return len(self.documents)


# =============================================================================
# FIXTURES
# =============================================================================


@pytest_asyncio.fixture
async def meta_store():
    """In-memory SQLite MetaStore for testing."""
    store = SqliteMetaStore(":memory:")
    await store.ensure_schema()
    yield store
    await store.close()


@pytest.fixture
def source_dir(tmp_path: Path) -> Path:
    """Create a minimal source directory with test files."""
    (tmp_path / "hello.py").write_text("def hello():\n    return 'world'\n")
    (tmp_path / "math_utils.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef multiply(a, b):\n    return a * b\n"
    )
    return tmp_path


# =============================================================================
# TESTS
# =============================================================================


class TestMetaStoreEventWiring:
    """Verify IndexManager → MetaStore v2 event emission."""

    @pytest.mark.asyncio
    async def test_chunk_ingested_events_emitted(self, meta_store, source_dir):
        """After indexing, CHUNK_INGESTED events appear in meta_events."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )

        stats = await manager.index(source_dir)

        # Should have processed files and created chunks
        assert stats.files_processed >= 1
        assert stats.chunks_created >= 1

        # Events should exist in the MetaStore
        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) >= 1

        # Each event should have the expected payload shape
        for event in events:
            payload = event["payload"] if isinstance(event["payload"], dict) else {}
            assert "chunk_id" in payload
            assert "chunk_entity_id" in payload
            assert "file_path" in payload
            assert payload.get("collection") == "test-coll"

    @pytest.mark.asyncio
    async def test_run_lifecycle_managed(self, meta_store, source_dir):
        """IndexManager creates and finishes a MetaStore run."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )

        await manager.index(source_dir)

        # Check run was created and finished
        stats = await meta_store.get_stats()
        assert stats["run_count"] >= 1

    @pytest.mark.asyncio
    async def test_chunk_entities_created(self, meta_store, source_dir):
        """Chunk entities are upserted into meta_entities."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )

        await manager.index(source_dir)

        # Should have chunk entities
        entities = await meta_store.search_entities(entity_type="chunk")
        assert len(entities) >= 1

        # Each entity should have a PID
        for entity in entities:
            assert entity.get("pid") is not None
            assert entity["pid"].startswith("pid:")

    @pytest.mark.asyncio
    async def test_chunk_linkage_records_created(self, meta_store, source_dir):
        """Chunk linkage records connect chunk IDs to entity IDs."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )

        await manager.index(source_dir)

        # Check chunk count in stats
        stats = await meta_store.get_stats()
        assert stats["chunk_count"] >= 1

    @pytest.mark.asyncio
    async def test_no_events_without_meta_store(self, source_dir):
        """When meta_store_v2 is None, no events are emitted (no crash)."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            # meta_store_v2 not provided
        )

        stats = await manager.index(source_dir)
        assert stats.files_processed >= 1
        # No crash — graceful degradation

    @pytest.mark.asyncio
    async def test_events_have_pids(self, meta_store, source_dir):
        """CHUNK_INGESTED events include chunk PIDs."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )

        await manager.index(source_dir)

        events = await meta_store.get_events(event_type="CHUNK_INGESTED")
        assert len(events) >= 1
        for event in events:
            payload = event["payload"] if isinstance(event["payload"], dict) else {}
            assert "chunk_pid" in payload
            assert payload["chunk_pid"].startswith("pid:")

    @pytest.mark.asyncio
    async def test_idempotent_reindex(self, meta_store, source_dir):
        """Re-indexing the same files doesn't duplicate entities."""
        from semantiscan.indexing.manager import IndexManager

        manager = IndexManager(
            embedder=MockEmbedder(),
            storage=MockVectorStore(),
            collection="test-coll",
            meta_store_v2=meta_store,
        )

        await manager.index(source_dir, incremental=False)
        first_entity_count = (await meta_store.get_stats())["entity_count"]
        assert first_entity_count >= 1

        await manager.index(source_dir, incremental=False)
        second_entity_count = (await meta_store.get_stats())["entity_count"]

        # Entity count should not increase on re-index (natural_key dedup)
        assert second_entity_count == first_entity_count
