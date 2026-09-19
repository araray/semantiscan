"""Tests for Phase 2: Metadata Store Wiring.

Verifies that:
1. IndexManager._persist_chunk_metadata() maps chunk fields correctly
2. api.index_codebase() initializes/cleans up MetadataStoreClient
3. api.retrieve() enriches results with stored metadata
4. api.ask() passes metadata_store through to retrieve()
5. CLI context resolves metadata_db_path from config
6. Graceful degradation on metadata store failures
"""

from __future__ import annotations

import asyncio
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Minimal stubs for protocols / models
# ---------------------------------------------------------------------------


@dataclass
class _FakeChunkMetadata:
    """Minimal ChunkMetadata stub matching the real dataclass fields."""

    file_path: str = "src/main.py"
    language: str = "python"
    chunk_index: int = 0
    total_chunks: int = 1
    chunk_type: str = "function"
    name: str | None = "main"
    start_line: int = 1
    end_line: int = 20
    start_byte: int = 0
    end_byte: int = 500
    parent_class: str | None = None
    docstring: str | None = None
    signature: str | None = None
    imports_context: str | None = None
    part_number: int | None = None
    total_parts: int | None = None
    commit_sha: str | None = None
    commit_author: str | None = None
    commit_date: str | None = None
    commit_message: str | None = None
    file_status: str | None = None
    git_branch: str | None = None
    git_repo_name: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        result = asdict(self)
        return {k: v for k, v in result.items() if v is not None and k != "extra"}


@dataclass
class _FakeChunk:
    """Minimal ProcessedChunk stub."""

    id: str
    content: str
    metadata: _FakeChunkMetadata
    embedding: list[float] | None = None


@dataclass
class _FakeRetrievalResult:
    """Minimal RetrievalResult stub."""

    chunk_id: str
    source_file: str
    start_line: int
    end_line: int
    score: float
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Test: IndexManager._persist_chunk_metadata
# ---------------------------------------------------------------------------


class TestPersistChunkMetadata:
    """Test _persist_chunk_metadata field mapping and error handling."""

    def _make_manager(self, metadata_store=None):
        """Create a minimal IndexManager with mocked dependencies."""
        from semantiscan.indexing.manager import IndexManager

        embedder = MagicMock()
        storage = MagicMock()
        return IndexManager(
            embedder=embedder,
            storage=storage,
            collection="test-collection",
            metadata_store=metadata_store,
        )

    def test_persist_maps_git_fields_correctly(self):
        """Verify commit_sha → commit_hash, commit_author → author_name mapping."""
        store = MagicMock()
        manager = self._make_manager(metadata_store=store)

        chunks = [
            _FakeChunk(
                id="chunk-001",
                content="def main(): pass",
                metadata=_FakeChunkMetadata(
                    file_path="src/main.py",
                    language="python",
                    commit_sha="abc1234",
                    commit_author="Alice",
                    commit_date="2025-01-15T10:30:00",
                    commit_message="Initial commit",
                    file_status="A",
                    git_branch="main",
                    git_repo_name="my-repo",
                ),
            )
        ]

        manager._persist_chunk_metadata(chunks)

        store.add_metadata_batch.assert_called_once()
        batch = store.add_metadata_batch.call_args[0][0]
        assert len(batch) == 1

        entry = batch[0]
        assert entry["chunk_id"] == "chunk-001"
        # Standard column mapping
        assert entry["commit_hash"] == "abc1234"
        assert entry["author_name"] == "Alice"
        assert entry["commit_date"] == "2025-01-15T10:30:00"
        assert entry["commit_message"] == "Initial commit"
        # Custom metadata fields
        assert entry["file_path"] == "src/main.py"
        assert entry["language"] == "python"
        assert entry["git_branch"] == "main"
        assert entry["git_repo_name"] == "my-repo"
        assert entry["file_status"] == "A"

    def test_persist_skips_none_git_fields(self):
        """Chunks without git metadata should produce minimal entries."""
        store = MagicMock()
        manager = self._make_manager(metadata_store=store)

        chunks = [
            _FakeChunk(
                id="chunk-002",
                content="x = 1",
                metadata=_FakeChunkMetadata(
                    file_path="src/config.py",
                    language="python",
                ),
            )
        ]

        manager._persist_chunk_metadata(chunks)

        batch = store.add_metadata_batch.call_args[0][0]
        entry = batch[0]
        assert entry["chunk_id"] == "chunk-002"
        assert "commit_hash" not in entry
        assert "author_name" not in entry
        assert entry["file_path"] == "src/config.py"

    def test_persist_skips_unknown_language(self):
        """Language 'unknown' should not be included."""
        store = MagicMock()
        manager = self._make_manager(metadata_store=store)

        chunks = [
            _FakeChunk(
                id="chunk-003",
                content="data",
                metadata=_FakeChunkMetadata(
                    file_path="README.md",
                    language="unknown",
                ),
            )
        ]

        manager._persist_chunk_metadata(chunks)
        batch = store.add_metadata_batch.call_args[0][0]
        assert "language" not in batch[0]

    def test_persist_noop_without_store(self):
        """No metadata_store → no-op, no crash."""
        manager = self._make_manager(metadata_store=None)
        chunks = [_FakeChunk(id="c1", content="x", metadata=_FakeChunkMetadata())]
        # Should not raise
        manager._persist_chunk_metadata(chunks)

    def test_persist_graceful_on_store_error(self):
        """Store failure → warning logged, no exception."""
        store = MagicMock()
        store.add_metadata_batch.side_effect = RuntimeError("DB locked")
        manager = self._make_manager(metadata_store=store)

        chunks = [
            _FakeChunk(
                id="chunk-err",
                content="data",
                metadata=_FakeChunkMetadata(commit_sha="abc"),
            )
        ]

        # Should not raise
        manager._persist_chunk_metadata(chunks)

    def test_persist_multiple_chunks(self):
        """Batch of 3 chunks produces 3 entries."""
        store = MagicMock()
        manager = self._make_manager(metadata_store=store)

        chunks = [
            _FakeChunk(
                id=f"c-{i}",
                content=f"code {i}",
                metadata=_FakeChunkMetadata(
                    file_path=f"src/file{i}.py",
                    commit_sha=f"sha{i}",
                ),
            )
            for i in range(3)
        ]

        manager._persist_chunk_metadata(chunks)
        batch = store.add_metadata_batch.call_args[0][0]
        assert len(batch) == 3
        assert [e["chunk_id"] for e in batch] == ["c-0", "c-1", "c-2"]


# ---------------------------------------------------------------------------
# Test: api.retrieve() metadata enrichment
# ---------------------------------------------------------------------------


class TestRetrieveEnrichment:
    """Test metadata enrichment in retrieve()."""

    @pytest.fixture
    def mock_deps(self):
        """Common mock dependencies for retrieve()."""
        embedder = AsyncMock()
        embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        storage = AsyncMock()
        return embedder, storage

    def test_enrichment_merges_stored_metadata(self, mock_deps):
        """Results should be enriched with stored metadata fields."""
        embedder, storage = mock_deps

        # Mock retriever to return results
        fake_results = [
            MagicMock(
                chunk_id="c-1",
                source_file="src/main.py",
                start_line=1,
                end_line=10,
                score=0.95,
                content="def main(): pass",
                metadata={"file_path": "src/main.py"},
            ),
            MagicMock(
                chunk_id="c-2",
                source_file="src/util.py",
                start_line=5,
                end_line=15,
                score=0.85,
                content="def helper(): pass",
                metadata={"file_path": "src/util.py"},
            ),
        ]

        # Mock metadata store
        # spec= keeps the mock honest: retrieve() prefers
        # get_resolved_chunk_metadata() when the store exposes it, and a bare
        # MagicMock() claims every attribute, so get_metadata_batch() would
        # never be consulted.
        metadata_store = MagicMock(spec=["get_metadata_batch"])
        metadata_store.get_metadata_batch.return_value = {
            "c-1": {
                "chunk_id": "c-1",
                "commit_hash": "abc123",
                "author_name": "Alice",
                "git_branch": "main",
            },
        }

        with patch("semantiscan.retrieval.get_retriever") as mock_get_retriever:
            mock_retriever = AsyncMock()
            mock_retriever.retrieve = AsyncMock(return_value=fake_results)
            mock_get_retriever.return_value = mock_retriever

            from semantiscan.api import retrieve

            batch = asyncio.run(
                retrieve(
                    "find main function",
                    collection="test",
                    storage=storage,
                    embedder=embedder,
                    metadata_store=metadata_store,
                )
            )

        # Enrichment should have been called
        metadata_store.get_metadata_batch.assert_called_once_with(["c-1", "c-2"])

        # c-1 should have enriched metadata
        r1 = batch.results[0]
        assert r1.metadata.get("commit_hash") == "abc123"
        assert r1.metadata.get("author_name") == "Alice"

    def test_enrichment_skips_when_no_store(self, mock_deps):
        """No metadata_store → no enrichment attempt."""
        embedder, storage = mock_deps

        with patch("semantiscan.retrieval.get_retriever") as mock_get_retriever:
            mock_retriever = AsyncMock()
            mock_retriever.retrieve = AsyncMock(return_value=[])
            mock_get_retriever.return_value = mock_retriever

            from semantiscan.api import retrieve

            batch = asyncio.run(
                retrieve(
                    "test query",
                    collection="test",
                    storage=storage,
                    embedder=embedder,
                    metadata_store=None,
                )
            )

        # Should complete without error
        assert batch is not None

    def test_enrichment_graceful_on_store_failure(self, mock_deps):
        """Store failure during enrichment → warning, unenriched results."""
        embedder, storage = mock_deps

        fake_results = [
            MagicMock(
                chunk_id="c-1",
                source_file="x.py",
                start_line=1,
                end_line=5,
                score=0.9,
                content="x",
                metadata={},
            ),
        ]

        metadata_store = MagicMock()
        metadata_store.get_metadata_batch.side_effect = RuntimeError("connection lost")

        with patch("semantiscan.retrieval.get_retriever") as mock_get_retriever:
            mock_retriever = AsyncMock()
            mock_retriever.retrieve = AsyncMock(return_value=fake_results)
            mock_get_retriever.return_value = mock_retriever

            from semantiscan.api import retrieve

            batch = asyncio.run(
                retrieve(
                    "test",
                    collection="test",
                    storage=storage,
                    embedder=embedder,
                    metadata_store=metadata_store,
                )
            )

        # Should complete despite store error
        assert len(batch.results) == 1


# ---------------------------------------------------------------------------
# Test: api.index_codebase() metadata store init/teardown
# ---------------------------------------------------------------------------


class TestIndexCodebaseMetadataInit:
    """Test metadata store lifecycle in index_codebase()."""

    def test_metadata_store_passed_to_manager(self):
        """When metadata_db_path is set, IndexManager receives metadata_store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test_meta.db")

            with patch("semantiscan.indexing.manager.IndexManager") as MockManager:
                mock_instance = MagicMock()
                mock_instance.index = AsyncMock(
                    return_value=MagicMock(
                        files_processed=0,
                        chunks_created=0,
                        duration_seconds=0.1,
                    )
                )
                MockManager.return_value = mock_instance

                from semantiscan.api import index_codebase

                asyncio.run(
                    index_codebase(
                        tmpdir,
                        collection="test",
                        storage=MagicMock(),
                        embedder=MagicMock(),
                        metadata_db_path=db_path,
                    )
                )

                # IndexManager should have been called with metadata_store
                call_kwargs = MockManager.call_args[1]
                assert call_kwargs.get("metadata_store") is not None

    def test_no_metadata_store_when_path_none(self):
        """When metadata_db_path is None, metadata_store=None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("semantiscan.indexing.manager.IndexManager") as MockManager:
                mock_instance = MagicMock()
                mock_instance.index = AsyncMock(
                    return_value=MagicMock(
                        files_processed=0,
                        chunks_created=0,
                        duration_seconds=0.1,
                    )
                )
                MockManager.return_value = mock_instance

                from semantiscan.api import index_codebase

                asyncio.run(
                    index_codebase(
                        tmpdir,
                        collection="test",
                        storage=MagicMock(),
                        embedder=MagicMock(),
                        metadata_db_path=None,
                    )
                )

                call_kwargs = MockManager.call_args[1]
                assert call_kwargs.get("metadata_store") is None


# ---------------------------------------------------------------------------
# Test: GlobalContext.metadata_db_path property
# ---------------------------------------------------------------------------


class TestCLIContextMetadataPath:
    """Test metadata_db_path config resolution."""

    def _make_context(self, config_dict: dict) -> Any:
        """Create a GlobalContext with a pre-set config."""
        from semantiscan.cli.context import GlobalContext

        ctx = GlobalContext.__new__(GlobalContext)
        ctx._config = config_dict
        return ctx

    def test_metadata_path_enabled(self):
        """When metadata_store.enable=True + path set, returns path."""
        ctx = self._make_context(
            {
                "metadata_store": {
                    "enable": True,
                    "path": "/tmp/test_meta.db",
                }
            }
        )
        assert ctx.metadata_db_path == "/tmp/test_meta.db"

    def test_metadata_path_disabled(self):
        """When metadata_store.enable=False, returns None."""
        ctx = self._make_context(
            {
                "metadata_store": {
                    "enable": False,
                    "path": "/tmp/test_meta.db",
                }
            }
        )
        assert ctx.metadata_db_path is None

    def test_metadata_path_missing_section(self):
        """When metadata_store section absent, returns None."""
        ctx = self._make_context({})
        assert ctx.metadata_db_path is None


# ---------------------------------------------------------------------------
# Test: Sync wrapper signature propagation
# ---------------------------------------------------------------------------


class TestSyncWrapperSignatures:
    """Verify sync wrappers accept and propagate new params."""

    def test_retrieve_sync_accepts_metadata_store(self):
        """retrieve_sync signature includes metadata_store."""
        import inspect

        from semantiscan.api import retrieve_sync

        sig = inspect.signature(retrieve_sync)
        assert "metadata_store" in sig.parameters

    def test_ask_sync_accepts_metadata_store(self):
        """ask_sync signature includes metadata_store."""
        import inspect

        from semantiscan.api import ask_sync

        sig = inspect.signature(ask_sync)
        assert "metadata_store" in sig.parameters

    def test_index_codebase_sync_accepts_metadata_db_path(self):
        """index_codebase_sync signature includes metadata_db_path."""
        import inspect

        from semantiscan.api import index_codebase_sync

        sig = inspect.signature(index_codebase_sync)
        assert "metadata_db_path" in sig.parameters


# ---------------------------------------------------------------------------
# Test: Real MetadataStoreClient round-trip (integration)
# ---------------------------------------------------------------------------


class TestMetadataStoreRoundTrip:
    """Integration test with real SQLite MetadataStoreClient."""

    def test_persist_and_retrieve_round_trip(self):
        """Write metadata via _persist_chunk_metadata, read via get_metadata_batch."""
        from semantiscan.core.metadata.store_client import MetadataStoreClient

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "round_trip.db"
            store = MetadataStoreClient(db_path=db_path)

            try:
                from semantiscan.indexing.manager import IndexManager

                manager = IndexManager(
                    embedder=MagicMock(),
                    storage=MagicMock(),
                    collection="test-col",
                    metadata_store=store,
                )

                chunks = [
                    _FakeChunk(
                        id="rt-001",
                        content="def hello(): pass",
                        metadata=_FakeChunkMetadata(
                            file_path="src/hello.py",
                            language="python",
                            commit_sha="deadbeef",
                            commit_author="Bob",
                            commit_date="2025-03-01T12:00:00",
                            commit_message="Add hello function",
                            git_branch="develop",
                            git_repo_name="myproject",
                        ),
                    ),
                    _FakeChunk(
                        id="rt-002",
                        content="x = 42",
                        metadata=_FakeChunkMetadata(
                            file_path="src/const.py",
                            language="python",
                        ),
                    ),
                ]

                manager._persist_chunk_metadata(chunks)

                # Read back
                result = store.get_metadata_batch(["rt-001", "rt-002"])

                assert "rt-001" in result
                assert result["rt-001"]["commit_hash"] == "deadbeef"
                assert result["rt-001"]["author_name"] == "Bob"
                # Custom metadata fields are in the merged dict
                assert result["rt-001"].get("file_path") == "src/hello.py"
                assert result["rt-001"].get("git_branch") == "develop"

                assert "rt-002" in result
                assert result["rt-002"].get("commit_hash") is None

            finally:
                store.close()

    def test_update_ingestion_log(self):
        """Verify update_last_ingested_commit works with real store."""
        from semantiscan.core.metadata.store_client import MetadataStoreClient

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "log_test.db"
            store = MetadataStoreClient(db_path=db_path)

            try:
                store.update_last_ingested_commit("my-repo", "main", "abc1234")

                # Read back via raw SQL
                cursor = store.conn.execute(
                    f'SELECT * FROM "{store.log_table_name}" WHERE repo_name = ?',
                    ("my-repo",),
                )
                rows = cursor.fetchall()
                assert len(rows) >= 1

                row = dict(rows[0])
                assert row["branch_name"] == "main"
                assert row["last_ingested_commit_hash"] == "abc1234"
            finally:
                store.close()
