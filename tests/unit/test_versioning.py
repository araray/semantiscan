# tests/unit/test_versioning.py
"""
Tests for document versioning and content-hash deduplication (§62).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 62 (Document Versioning & Deduplication)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from semantiscan.indexing.versioning import (
    DeduplicationResult,
    VersionManager,
    VersionSnapshot,
    content_hash,
    deduplicate_chunks,
)

# =============================================================================
# CONTENT HASHING
# =============================================================================


class TestContentHash:
    """Tests for the content_hash function."""

    def test_deterministic(self):
        """Same input always produces the same hash."""
        h1 = content_hash("hello world")
        h2 = content_hash("hello world")
        assert h1 == h2

    def test_different_content(self):
        """Different inputs produce different hashes."""
        h1 = content_hash("hello")
        h2 = content_hash("world")
        assert h1 != h2

    def test_hash_length(self):
        """Hash is exactly 16 characters."""
        h = content_hash("test")
        assert len(h) == 16

    def test_hex_characters(self):
        """Hash contains only hex characters."""
        h = content_hash("test input 123")
        assert all(c in "0123456789abcdef" for c in h)

    def test_empty_string(self):
        """Empty string produces a valid hash."""
        h = content_hash("")
        assert len(h) == 16

    def test_unicode(self):
        """Unicode content hashes correctly."""
        h = content_hash("こんにちは世界")
        assert len(h) == 16


# =============================================================================
# DEDUPLICATION
# =============================================================================


class TestDeduplicateChunks:
    """Tests for the deduplicate_chunks function."""

    def test_no_duplicates(self):
        """All unique chunks pass through."""
        chunks = [
            {"content": "chunk one"},
            {"content": "chunk two"},
            {"content": "chunk three"},
        ]
        result = deduplicate_chunks(chunks)
        assert len(result.unique_chunks) == 3
        assert result.duplicate_count == 0

    def test_intra_batch_dedup(self):
        """Identical chunks within a batch are deduplicated."""
        chunks = [
            {"content": "duplicate text"},
            {"content": "unique text"},
            {"content": "duplicate text"},  # duplicate of first
        ]
        result = deduplicate_chunks(chunks)
        assert len(result.unique_chunks) == 2
        assert result.duplicate_count == 1

    def test_existing_hashes_dedup(self):
        """Chunks matching existing hashes are filtered out."""
        existing = {content_hash("already indexed")}
        chunks = [
            {"content": "already indexed"},  # duplicate of existing
            {"content": "brand new"},
        ]
        result = deduplicate_chunks(chunks, existing_hashes=existing)
        assert len(result.unique_chunks) == 1
        assert result.unique_chunks[0]["content"] == "brand new"
        assert result.duplicate_count == 1

    def test_dedup_with_objects(self):
        """Works with objects that have a content attribute."""

        class FakeChunk:
            def __init__(self, content: str):
                self.content = content

        chunks = [FakeChunk("text a"), FakeChunk("text a"), FakeChunk("text b")]
        result = deduplicate_chunks(chunks)
        assert len(result.unique_chunks) == 2
        assert result.duplicate_count == 1

    def test_custom_content_attr(self):
        """Works with a custom content attribute name."""
        chunks = [{"text": "hello"}, {"text": "hello"}, {"text": "world"}]
        result = deduplicate_chunks(chunks, content_attr="text")
        assert len(result.unique_chunks) == 2

    def test_empty_input(self):
        """Empty input returns empty result."""
        result = deduplicate_chunks([])
        assert len(result.unique_chunks) == 0
        assert result.duplicate_count == 0

    def test_duplicate_hashes_tracked(self):
        """Duplicate hashes are collected in the result."""
        chunks = [{"content": "dup"}, {"content": "dup"}, {"content": "unique"}]
        result = deduplicate_chunks(chunks)
        assert len(result.duplicate_hashes) == 1
        assert content_hash("dup") in result.duplicate_hashes


# =============================================================================
# VERSION SNAPSHOT
# =============================================================================


class TestVersionSnapshot:
    """Tests for the VersionSnapshot data model."""

    def test_round_trip_serialization(self):
        """Snapshot serializes to dict and deserializes back."""
        snap = VersionSnapshot(
            snapshot_id="test_123",
            collection="my-coll",
            chunk_ids=["c1", "c2"],
            content_hashes={"c1": "aabb", "c2": "ccdd"},
            created_at=1000.0,
            metadata={"commit": "abc123"},
        )
        d = snap.to_dict()
        restored = VersionSnapshot.from_dict(d)
        assert restored.snapshot_id == snap.snapshot_id
        assert restored.collection == snap.collection
        assert restored.chunk_ids == snap.chunk_ids
        assert restored.content_hashes == snap.content_hashes
        assert restored.created_at == snap.created_at
        assert restored.metadata == snap.metadata

    def test_json_serializable(self):
        """Snapshot dict is JSON-serializable."""
        snap = VersionSnapshot(
            snapshot_id="s1",
            collection="c",
            chunk_ids=["x"],
            content_hashes={"x": "h"},
            created_at=1.0,
        )
        dumped = json.dumps(snap.to_dict())
        assert len(dumped) > 0


# =============================================================================
# VERSION MANAGER
# =============================================================================


class TestVersionManager:
    """Tests for the VersionManager."""

    @pytest.fixture
    def vm(self, tmp_path: Path) -> VersionManager:
        """Create a VersionManager with a temporary data directory."""
        return VersionManager(data_dir=tmp_path)

    def test_create_snapshot(self, vm: VersionManager):
        """Can create a snapshot."""
        snap = vm.create_snapshot(
            "test-coll",
            chunk_ids=["c1", "c2"],
            content_hashes={"c1": "h1", "c2": "h2"},
        )
        assert snap.collection == "test-coll"
        assert snap.chunk_ids == ["c1", "c2"]
        assert snap.snapshot_id.startswith("test-coll_")

    def test_list_snapshots_empty(self, vm: VersionManager):
        """Empty collection has no snapshots."""
        snapshots = vm.list_snapshots("nonexistent")
        assert snapshots == []

    def test_list_snapshots_ordered(self, vm: VersionManager):
        """Snapshots are listed newest first."""
        import time

        vm.create_snapshot("coll", chunk_ids=["c1"])
        time.sleep(0.01)  # Ensure different timestamps
        vm.create_snapshot("coll", chunk_ids=["c1", "c2"])

        snapshots = vm.list_snapshots("coll")
        assert len(snapshots) == 2
        assert snapshots[0].created_at >= snapshots[1].created_at

    def test_get_snapshot(self, vm: VersionManager):
        """Can retrieve a specific snapshot by ID."""
        snap = vm.create_snapshot("coll", chunk_ids=["c1"])
        retrieved = vm.get_snapshot("coll", snap.snapshot_id)
        assert retrieved is not None
        assert retrieved.snapshot_id == snap.snapshot_id

    def test_get_snapshot_not_found(self, vm: VersionManager):
        """Missing snapshot returns None."""
        assert vm.get_snapshot("coll", "nonexistent") is None

    def test_delete_snapshot(self, vm: VersionManager):
        """Can delete a snapshot."""
        snap = vm.create_snapshot("coll", chunk_ids=["c1"])
        assert vm.delete_snapshot("coll", snap.snapshot_id) is True
        assert vm.get_snapshot("coll", snap.snapshot_id) is None

    def test_delete_nonexistent(self, vm: VersionManager):
        """Deleting a nonexistent snapshot returns False."""
        assert vm.delete_snapshot("coll", "nope") is False

    def test_content_hash_index(self, vm: VersionManager):
        """Hash index is populated from snapshots."""
        vm.create_snapshot(
            "coll",
            chunk_ids=["c1"],
            content_hashes={"c1": "hash_a"},
        )
        hashes = vm.get_collection_hashes("coll")
        assert "hash_a" in hashes

    def test_update_hashes(self, vm: VersionManager):
        """Can manually update the hash index."""
        vm.update_hashes("coll", {"c1": "h1", "c2": "h2"})
        hashes = vm.get_collection_hashes("coll")
        assert "h1" in hashes
        assert "h2" in hashes

    def test_snapshot_with_metadata(self, vm: VersionManager):
        """Snapshot stores user metadata."""
        snap = vm.create_snapshot(
            "coll",
            chunk_ids=["c1"],
            metadata={"commit": "abc123", "reason": "initial index"},
        )
        retrieved = vm.get_snapshot("coll", snap.snapshot_id)
        assert retrieved.metadata["commit"] == "abc123"

    @pytest.mark.asyncio
    async def test_rollback(self, vm: VersionManager):
        """Rollback removes chunks added after the target snapshot."""
        from semantiscan.adapters.standalone import InMemoryVectorStore

        store = InMemoryVectorStore()
        await store.create_collection("coll")

        # Add initial chunks and snapshot
        await store.add(
            "coll",
            ids=["c1", "c2"],
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
            documents=["doc1", "doc2"],
        )
        snap_v1 = vm.create_snapshot(
            "coll",
            chunk_ids=["c1", "c2"],
            content_hashes={"c1": "h1", "c2": "h2"},
        )

        # Add more chunks (simulating a second indexing pass)
        await store.add(
            "coll",
            ids=["c3"],
            embeddings=[[0.5, 0.5]],
            documents=["doc3"],
        )

        import time

        time.sleep(0.01)
        vm.create_snapshot(
            "coll",
            chunk_ids=["c1", "c2", "c3"],
            content_hashes={"c1": "h1", "c2": "h2", "c3": "h3"},
        )

        # Rollback to v1
        removed, target_count = await vm.rollback("coll", snap_v1.snapshot_id, storage=store)
        assert target_count == 2
        # c3 should have been removed
        assert await store.count("coll") == 2

    @pytest.mark.asyncio
    async def test_rollback_nonexistent_snapshot(self, vm: VersionManager):
        """Rollback raises ValueError for unknown snapshot."""
        from semantiscan.adapters.standalone import InMemoryVectorStore

        store = InMemoryVectorStore()
        with pytest.raises(ValueError, match="Snapshot not found"):
            await vm.rollback("coll", "nope", storage=store)
