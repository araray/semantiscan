# tests/unit/test_indexing/test_index_manager.py
"""Unit tests for IndexManager.

Tests cover:
- File discovery (exclusion patterns, language filtering)
- Incremental indexing (content-hash change detection)
- Full pipeline: discover → chunk → embed → store
- State persistence (save/load)
- Progress callback invocation
- Error handling for bad files
"""

import asyncio
import hashlib
import json

import pytest

from semantiscan.indexing.manager import IndexManager
from semantiscan.models.collections import IndexStats

# =========================================================================
# Mock backends
# =========================================================================


class MockEmbedder:
    """Captures embed calls for verification."""

    def __init__(self):
        self.embed_calls = []

    async def embed(self, texts, *, model=None):
        self.embed_calls.append(texts)
        return [[0.1, 0.2]] * len(texts)


class MockStorage:
    """Captures add calls for verification."""

    def __init__(self):
        self.collections_created = []
        self.add_calls = []

    async def create_collection(self, name, **kw):
        self.collections_created.append(name)

    async def add(self, collection, ids, embeddings, documents, metadatas):
        self.add_calls.append(
            {
                "collection": collection,
                "ids": ids,
                "documents": documents,
                "metadatas": metadatas,
            }
        )

    async def query(self, collection, query_embedding, top_k=10, filters=None):
        return []


@pytest.mark.asyncio
async def test_snapshot_reader_revisions_hash_original_bytes(tmp_path):
    from semantiscan.api import SemantiscanAPI

    data = b"def example():\r\n    return 1\r\n"
    (tmp_path / "source.py").write_text("raise RuntimeError('unexpected disk read')\n")
    (tmp_path / "skip.py").write_text("raise RuntimeError('outside read policy')\n")
    storage = MockStorage()
    api = SemantiscanAPI(storage=storage, embedder=MockEmbedder())
    stats = await api.index_codebase(
        str(tmp_path), collection="snapshot",
        snapshot_reader=lambda path: data if path.name == "source.py" else None,
    )
    assert not stats.has_errors
    assert (stats.files_processed, stats.files_skipped, stats.chunks_embedded) == (1, 1, 1)
    (batch,) = storage.add_calls
    assert batch["documents"] == ["def example():\n    return 1\n"]
    (meta,) = batch["metadatas"]
    assert meta["file_path"] == "source.py"
    assert meta["source_revision"] == "sha256:" + hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match="working-tree snapshot"):
        await api.index_codebase(
            str(tmp_path), collection="snapshot", mode="incremental", snapshot_reader=lambda _: data,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["create_collection", "add"])
async def test_snapshot_cancel_waits_for_admitted_store_mutation(tmp_path, monkeypatch, mutation):
    source = tmp_path / "source.py"
    source.write_bytes(b"sample = 1\n")
    storage = MockStorage()
    original_write = getattr(storage, mutation)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def write(*args, **kwargs):
        entered.set()
        await release.wait()
        await original_write(*args, **kwargs)

    monkeypatch.setattr(storage, mutation, write)
    manager = IndexManager(MockEmbedder(), storage, "snapshot")
    attempt = asyncio.create_task(manager.index(
        tmp_path, incremental=False, snapshot_reader=lambda path: path.read_bytes(),
    ))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        for _ in range(2):
            attempt.cancel()
            await asyncio.sleep(0)
            assert not attempt.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(attempt, timeout=5)
    assert storage.collections_created == ["snapshot"]
    assert len(storage.add_calls) == int(mutation == "add")


@pytest.mark.asyncio
async def test_snapshot_sink_sees_only_acknowledged_batches_and_stops_on_error(tmp_path, monkeypatch):
    for index in range(4):
        (tmp_path / f"sample_{index}.py").write_text(f"value_{index} = {index}\n")
    storage = MockStorage()
    original = storage.add
    attempts = []

    async def add(collection, ids, embeddings, documents, metadatas):
        attempts.append(ids)
        if len(attempts) == 1:
            raise OSError("storage write failed")
        await original(collection, ids, embeddings, documents, metadatas)

    monkeypatch.setattr(storage, "add", add)
    consumed = []

    async def sink(chunks):
        consumed.extend(chunks)
        assert [chunk.id for chunk in chunks] == storage.add_calls[-1]["ids"]
        raise OSError("keyword write failed")

    manager = IndexManager(MockEmbedder(), storage, "snapshot")
    stats = await manager.index(
        tmp_path, incremental=False, batch_size=1,
        snapshot_reader=lambda path: path.read_bytes(), snapshot_sink=sink,
    )
    assert [ids[0] for ids in attempts] == ["sample_0.py:whole", "sample_1.py:whole"]
    assert len(consumed) == stats.chunks_embedded == 1
    assert consumed[0].metadata.source_revision.startswith("sha256:")
    assert stats.has_errors and any("keyword write failed" in error for error in stats.errors)


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture()
def sample_repo(tmp_path):
    """Create a minimal repository structure for testing."""
    src = tmp_path / "src"
    src.mkdir()

    (src / "main.py").write_text("def main(): pass\n")
    (src / "utils.py").write_text("def helper(): return 42\n")
    (src / "README.md").write_text("# My Project\n\nA sample project.\n")

    # Files that should be excluded
    pycache = src / "__pycache__"
    pycache.mkdir()
    (pycache / "main.cpython-312.pyc").write_bytes(b"\x00\x00")

    git = tmp_path / ".git"
    git.mkdir()
    (git / "config").write_text("[core]\n")

    # Unknown extension (should be skipped)
    (src / "data.bin").write_bytes(b"\x00\x01\x02")

    return tmp_path


# =========================================================================
# File Discovery
# =========================================================================


class TestFileDiscovery:
    """IndexManager._discover_files respects exclusions and languages."""

    @pytest.mark.asyncio
    async def test_discovers_known_extensions(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "test")
        files = manager._discover_files(sample_repo, None, None)

        filenames = {f.name for f in files}
        assert "main.py" in filenames
        assert "utils.py" in filenames
        assert "README.md" in filenames

    @pytest.mark.asyncio
    async def test_excludes_pycache(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "test")
        files = manager._discover_files(sample_repo, None, None)

        filenames = {f.name for f in files}
        assert "main.cpython-312.pyc" not in filenames

    @pytest.mark.asyncio
    async def test_excludes_git(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "test")
        files = manager._discover_files(sample_repo, None, None)

        paths = [str(f) for f in files]
        assert not any(".git" in p for p in paths)

    @pytest.mark.asyncio
    async def test_excludes_unknown_extensions(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "test")
        files = manager._discover_files(sample_repo, None, None)

        filenames = {f.name for f in files}
        assert "data.bin" not in filenames

    @pytest.mark.asyncio
    async def test_language_filter(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "test")
        files = manager._discover_files(sample_repo, None, ["python"])

        filenames = {f.name for f in files}
        assert "main.py" in filenames
        assert "README.md" not in filenames

    @pytest.mark.asyncio
    async def test_custom_exclude_patterns(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "test")
        files = manager._discover_files(sample_repo, ["src"], None)

        # "src" directory should be excluded
        assert len(files) == 0


# =========================================================================
# Full Pipeline
# =========================================================================


class TestIndexPipeline:
    """End-to-end indexing pipeline."""

    @pytest.mark.asyncio
    async def test_full_index(self, sample_repo):
        embedder = MockEmbedder()
        storage = MockStorage()
        manager = IndexManager(embedder, storage, "test-col")

        stats = await manager.index(sample_repo / "src", incremental=False)

        assert isinstance(stats, IndexStats)
        assert stats.files_found >= 2  # main.py, utils.py, README.md
        assert stats.files_processed >= 2
        assert stats.chunks_embedded == stats.chunks_created > 0
        assert stats.duration_seconds >= 0
        assert stats.collection == "test-col"

    @pytest.mark.asyncio
    async def test_failed_batch_keeps_acknowledged_count_and_can_retry(self, sample_repo):
        class FailingStorage(MockStorage):
            async def add(self, collection, ids, embeddings, documents, metadatas):
                if "main.py:whole" in ids:
                    raise OSError("storage unavailable")
                await super().add(collection, ids, embeddings, documents, metadatas)

        manager = IndexManager(MockEmbedder(), FailingStorage(), "test-col")
        first = await manager.index(sample_repo / "src", incremental=True, batch_size=1)
        assert first.has_errors
        assert first.chunks_embedded == first.chunks_created - 1 > 0
        manager.storage = MockStorage()
        retried = await manager.index(sample_repo / "src", incremental=True, batch_size=1)
        assert not retried.has_errors
        assert retried.chunks_embedded == first.chunks_created

    @pytest.mark.asyncio
    async def test_creates_collection(self, sample_repo):
        storage = MockStorage()
        manager = IndexManager(MockEmbedder(), storage, "my-project")

        await manager.index(sample_repo / "src", incremental=False)

        assert "my-project" in storage.collections_created

    @pytest.mark.asyncio
    async def test_embeds_and_stores(self, sample_repo):
        embedder = MockEmbedder()
        storage = MockStorage()
        manager = IndexManager(embedder, storage, "col")

        await manager.index(sample_repo / "src", incremental=False)

        assert len(embedder.embed_calls) > 0
        assert len(storage.add_calls) > 0
        # Stored collection name should match
        assert all(c["collection"] == "col" for c in storage.add_calls)


# =========================================================================
# Incremental Indexing
# =========================================================================


class TestIncrementalIndexing:
    """Content-hash based change detection."""

    @pytest.mark.asyncio
    async def test_second_run_skips_unchanged(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "col")

        stats1 = await manager.index(sample_repo / "src", incremental=True)
        stats2 = await manager.index(sample_repo / "src", incremental=True)

        assert stats1.files_to_process > 0
        assert stats2.files_to_process == 0  # All up to date

    @pytest.mark.asyncio
    async def test_modified_file_reprocessed(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "col")

        await manager.index(sample_repo / "src", incremental=True)

        # Modify a file
        (sample_repo / "src" / "main.py").write_text("def main(): return 1\n")

        stats2 = await manager.index(sample_repo / "src", incremental=True)
        assert stats2.files_to_process == 1

    @pytest.mark.asyncio
    async def test_force_reindexes_everything(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "col")

        await manager.index(sample_repo / "src", incremental=True)
        stats2 = await manager.index(sample_repo / "src", force=True)

        assert stats2.files_to_process == stats2.files_found


# =========================================================================
# State Persistence
# =========================================================================


class TestStatePersistence:
    """save_state/load_state for cross-session incremental indexing."""

    @pytest.mark.asyncio
    async def test_save_and_load_state(self, sample_repo, tmp_path):
        manager = IndexManager(MockEmbedder(), MockStorage(), "col")
        await manager.index(sample_repo / "src", incremental=True)

        state_file = tmp_path / "state.json"
        manager.save_state(state_file)

        assert state_file.exists()
        state_data = json.loads(state_file.read_text())
        assert len(state_data) > 0

        # New manager loads state → second run skips everything
        manager2 = IndexManager(MockEmbedder(), MockStorage(), "col")
        manager2.load_state(state_file)

        stats = await manager2.index(sample_repo / "src", incremental=True)
        assert stats.files_to_process == 0

    def test_load_nonexistent_state_is_noop(self, tmp_path):
        manager = IndexManager(MockEmbedder(), MockStorage(), "col")
        manager.load_state(tmp_path / "nonexistent.json")
        assert manager._state == {}


# =========================================================================
# Progress Callback
# =========================================================================


class TestProgressCallback:
    """Progress callback receives correct (current, total) values."""

    @pytest.mark.asyncio
    async def test_callback_invoked(self, sample_repo):
        manager = IndexManager(MockEmbedder(), MockStorage(), "col")
        progress_calls = []

        await manager.index(
            sample_repo / "src",
            incremental=False,
            progress_callback=lambda cur, tot: progress_calls.append((cur, tot)),
        )

        assert len(progress_calls) > 0
        # Last call should have current == total
        last_cur, last_tot = progress_calls[-1]
        assert last_cur == last_tot


# =========================================================================
# Error Handling
# =========================================================================


class TestErrorHandling:
    """Errors in individual files don't crash the pipeline."""

    @pytest.mark.asyncio
    async def test_invalid_directory_returns_error(self, tmp_path):
        manager = IndexManager(MockEmbedder(), MockStorage(), "col")
        stats = await manager.index(tmp_path / "nonexistent")

        assert len(stats.errors) > 0
        assert stats.files_found == 0
