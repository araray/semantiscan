# tests/unit/test_git_ingestion_wiring.py
"""
Phase 1: Git Ingestion Wiring — comprehensive tests.

Validates that GitIngestor is properly wired into the active ingestion
path (IndexManager, api.index_codebase, CLI), that git metadata flows
from FileToIngest → ChunkMetadata → vector storage, and that backward
compatibility is maintained.

Test groups:
    1. ChunkMetadata git fields (defaults, round-trip, to_dict)
    2. ChunkMetadata.apply_git_context() behaviour
    3. IndexManager git dispatch (git_mode routing, error handling)
    4. _index_via_git integration (metadata propagation, skip logic)
    5. api.index_codebase mode routing (4 modes + flags)
    6. ProcessedChunk with git metadata (storage dict)
    7. Backward compatibility (pre-Phase-1 callers)
    8. IngestionMode enum mapping
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.models.chunks import ChunkMetadata, ProcessedChunk

# ======================================================================
# Helpers / Fixtures
# ======================================================================


def _make_git_context(
    commit_sha: str = "abc12345",
    author: str = "Dev User",
    author_date: datetime | None = None,
    message: str = "fix: resolve issue",
    file_path: str = "src/app.py",
    file_status: str = "M",
    branch: str = "main",
    repo_name: str = "my-repo",
) -> Any:
    """Build a simple namespace that mimics GitContext attributes."""
    ctx = MagicMock()
    ctx.commit_sha = commit_sha
    ctx.author = author
    ctx.author_date = author_date or datetime(2025, 1, 15, 12, 0, 0, tzinfo=UTC)
    ctx.message = message
    ctx.file_path = file_path
    ctx.file_status = file_status
    ctx.branch = branch
    ctx.repo_name = repo_name
    return ctx


def _make_file_to_ingest(
    path: str = "/repo/src/app.py",
    relative_path: str = "src/app.py",
    content: str | None = "def hello():\n    return 'world'\n",
    status: str | None = "M",
    git_context: Any = None,
) -> MagicMock:
    """Build a mock FileToIngest."""
    f = MagicMock()
    f.path = path
    f.relative_path = relative_path
    f.content = content
    f.status = status
    f.is_deleted = status == "D"
    f.git_context = git_context or _make_git_context(file_path=relative_path, file_status=status)
    return f


def _make_storage_mock() -> AsyncMock:
    """Build a minimal async storage mock."""
    storage = AsyncMock()
    storage.create_collection = AsyncMock()
    storage.add = AsyncMock()
    storage.upsert = AsyncMock()
    return storage


def _make_embedder_mock(dim: int = 8) -> AsyncMock:
    """Build a minimal async embedder mock returning deterministic vectors."""
    embedder = AsyncMock()

    async def embed_batch(texts, **kwargs):
        return [[0.1] * dim for _ in texts]

    embedder.embed_batch = AsyncMock(side_effect=embed_batch)
    embedder.embed = AsyncMock(return_value=[0.1] * dim)
    return embedder


# ======================================================================
# 1. ChunkMetadata Git Fields
# ======================================================================


class TestChunkMetadataGitFields:
    """ChunkMetadata git fields: defaults, construction, serialization."""

    def test_git_fields_default_none(self):
        m = ChunkMetadata(file_path="test.py")
        assert m.commit_sha is None
        assert m.commit_author is None
        assert m.commit_date is None
        assert m.commit_message is None
        assert m.file_status is None
        assert m.git_branch is None
        assert m.git_repo_name is None

    def test_git_fields_set_directly(self):
        m = ChunkMetadata(
            file_path="test.py",
            commit_sha="abc123",
            commit_author="Dev",
            commit_date="2025-01-15T12:00:00+00:00",
            commit_message="fix thing",
            file_status="M",
            git_branch="main",
            git_repo_name="my-repo",
        )
        assert m.commit_sha == "abc123"
        assert m.commit_author == "Dev"
        assert m.git_repo_name == "my-repo"

    def test_to_dict_includes_git_fields(self):
        m = ChunkMetadata(file_path="test.py", commit_sha="abc", git_branch="dev")
        d = m.to_dict()
        assert d["commit_sha"] == "abc"
        assert d["git_branch"] == "dev"

    def test_to_dict_excludes_none_git_fields(self):
        m = ChunkMetadata(file_path="test.py")
        d = m.to_dict()
        assert "commit_sha" not in d
        assert "git_branch" not in d

    def test_from_dict_round_trip(self):
        m = ChunkMetadata(
            file_path="test.py",
            commit_sha="abc123",
            commit_author="Dev",
            git_branch="main",
        )
        d = m.to_dict()
        m2 = ChunkMetadata.from_dict(d)
        assert m2.commit_sha == "abc123"
        assert m2.commit_author == "Dev"
        assert m2.git_branch == "main"

    def test_from_dict_unknown_keys_go_to_extra(self):
        d = {"file_path": "test.py", "some_unknown": "value"}
        m = ChunkMetadata.from_dict(d)
        assert m.extra["some_unknown"] == "value"


# ======================================================================
# 2. ChunkMetadata.apply_git_context()
# ======================================================================


class TestChunkMetadataApplyGitContext:
    """apply_git_context() propagation behaviour."""

    def test_apply_git_context_basic(self):
        m = ChunkMetadata(file_path="test.py")
        ctx = _make_git_context()
        m.apply_git_context(ctx)
        assert m.commit_sha == "abc12345"
        assert m.commit_author == "Dev User"
        assert m.file_status == "M"
        assert m.git_branch == "main"
        assert m.git_repo_name == "my-repo"
        assert m.commit_message == "fix: resolve issue"
        assert "2025-01-15" in m.commit_date

    def test_apply_git_context_truncates_message(self):
        m = ChunkMetadata(file_path="test.py")
        ctx = _make_git_context(message="x" * 300)
        m.apply_git_context(ctx)
        assert len(m.commit_message) == 200

    def test_apply_git_context_handles_none_date(self):
        m = ChunkMetadata(file_path="test.py")
        ctx = _make_git_context()
        ctx.author_date = None
        m.apply_git_context(ctx)
        assert m.commit_date is None

    def test_apply_git_context_with_real_git_context(self):
        """Using the actual GitContext dataclass."""
        from semantiscan.core.git.context import GitContext

        ctx = GitContext(
            commit_sha="deadbeef",
            author="Alice",
            author_date=datetime(2025, 3, 1, 9, 30, tzinfo=UTC),
            message="refactor: clean up",
            file_path="lib/core.py",
            file_status="M",
            branch="feature-x",
            repo_name="myrepo",
        )
        m = ChunkMetadata(file_path="lib/core.py")
        m.apply_git_context(ctx)
        assert m.commit_sha == "deadbeef"
        assert m.commit_author == "Alice"
        assert m.git_branch == "feature-x"
        assert m.git_repo_name == "myrepo"
        assert m.file_status == "M"

    def test_apply_preserves_existing_metadata(self):
        m = ChunkMetadata(
            file_path="test.py",
            language="python",
            chunk_index=2,
            chunk_type="function",
            name="my_func",
        )
        ctx = _make_git_context()
        m.apply_git_context(ctx)
        # Existing fields unchanged
        assert m.language == "python"
        assert m.chunk_index == 2
        assert m.chunk_type == "function"
        assert m.name == "my_func"
        # Git fields populated
        assert m.commit_sha == "abc12345"


# ======================================================================
# 3. IndexManager Git Dispatch
# ======================================================================


class TestIndexManagerGitDispatch:
    """IndexManager __init__ accepts git params and dispatches correctly."""

    def test_init_accepts_git_mode(self):
        from semantiscan.indexing.manager import IndexManager

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode="historical",
        )
        assert mgr.git_mode == "historical"

    def test_init_accepts_start_end_ref(self):
        from semantiscan.indexing.manager import IndexManager

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            start_ref="v1.0",
            end_ref="v2.0",
        )
        assert mgr.start_ref == "v1.0"
        assert mgr.end_ref == "v2.0"

    def test_init_accepts_enable_blame(self):
        from semantiscan.indexing.manager import IndexManager

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            enable_blame=True,
        )
        assert mgr.enable_blame is True

    def test_init_defaults_git_mode_none(self):
        from semantiscan.indexing.manager import IndexManager

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
        )
        assert mgr.git_mode is None
        assert mgr.start_ref is None
        assert mgr.end_ref is None
        assert mgr.enable_blame is False

    @pytest.mark.asyncio
    async def test_standard_path_when_git_mode_none(self, tmp_path):
        """When git_mode is None, _discover_files path is used (standard)."""
        from semantiscan.indexing.manager import IndexManager

        # Create a test file
        test_file = tmp_path / "hello.py"
        test_file.write_text("print('hello')\n")

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode=None,
        )
        # Patch _index_via_git to ensure it is NOT called
        mgr._index_via_git = AsyncMock(side_effect=AssertionError("should not be called"))

        stats = await mgr.index(path=str(tmp_path))
        assert stats.files_processed >= 0  # standard path ran

    @pytest.mark.asyncio
    async def test_git_path_dispatched_when_git_mode_set(self, tmp_path):
        """When git_mode is set, _index_via_git is called."""
        from semantiscan.indexing.manager import IndexManager

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode="snapshot",
        )

        from semantiscan.models.collections import IndexStats

        fake_stats = IndexStats(collection="test", mode="snapshot")
        mgr._index_via_git = AsyncMock(return_value=fake_stats)

        stats = await mgr.index(path=str(tmp_path))
        mgr._index_via_git.assert_called_once()
        assert stats.mode == "snapshot"

    @pytest.mark.asyncio
    async def test_git_path_error_returns_stats_with_error(self, tmp_path):
        """When _index_via_git raises, stats.errors is populated."""
        from semantiscan.indexing.manager import IndexManager

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode="historical",
        )
        mgr._index_via_git = AsyncMock(side_effect=RuntimeError("git broke"))

        stats = await mgr.index(path=str(tmp_path))
        assert len(stats.errors) > 0
        assert "git broke" in stats.errors[0]


# ======================================================================
# 4. _index_via_git Integration
# ======================================================================


class TestIndexViaGitIntegration:
    """Integration tests for _index_via_git: metadata flow, skip logic."""

    @pytest.mark.asyncio
    async def test_git_metadata_propagated_to_chunks(self, tmp_path):
        """Git metadata flows FileToIngest → ChunkMetadata → stored chunk."""
        from semantiscan.indexing.manager import IndexManager

        ctx = _make_git_context(
            commit_sha="deadbeef",
            author="Alice",
            file_status="A",
            branch="feature",
            repo_name="test-repo",
        )
        file_info = _make_file_to_ingest(
            path=str(tmp_path / "app.py"),
            relative_path="app.py",
            content="def hello():\n    pass\n",
            status="A",
            git_context=ctx,
        )

        # Mock GitIngestor to yield our file
        mock_ingestor_instance = MagicMock()

        async def _ingest_gen():
            yield file_info

        mock_ingestor_instance.ingest.return_value = _ingest_gen()
        mock_ingestor_instance.get_repo_name.return_value = "test-repo"
        mock_ingestor_instance.get_current_branch.return_value = "feature"

        stored_chunks = []
        storage = _make_storage_mock()

        async def capture_add(collection, ids, embeddings, documents, metadatas):
            for i, mid in enumerate(ids):
                stored_chunks.append({"id": mid, "metadata": metadatas[i]})

        storage.add = AsyncMock(side_effect=capture_add)

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=storage,
            collection="test",
            config={},
            git_mode="snapshot",
        )

        # Patch GitIngestor at source module (lazy import)
        with patch(
            "semantiscan.core.git.ingestor.GitIngestor",
            return_value=mock_ingestor_instance,
        ):
            stats = await mgr._index_via_git(
                path=tmp_path, stats=self._make_stats(), start_time=0.0, batch_size=50
            )

        assert stats.files_processed == 1
        assert stats.chunks_created >= 1
        assert len(stored_chunks) >= 1
        meta = stored_chunks[0]["metadata"]
        assert meta.get("commit_sha") == "deadbeef"
        assert meta.get("commit_author") == "Alice"
        assert meta.get("file_status") == "A"
        assert meta.get("git_branch") == "feature"

    @pytest.mark.asyncio
    async def test_deleted_files_skipped(self, tmp_path):
        """Files with status='D' are skipped (not indexed)."""
        from semantiscan.indexing.manager import IndexManager

        file_info = _make_file_to_ingest(
            path=str(tmp_path / "deleted.py"),
            relative_path="deleted.py",
            content=None,
            status="D",
        )
        file_info.is_deleted = True

        mock_ingestor_instance = MagicMock()

        async def _ingest_gen():
            yield file_info

        mock_ingestor_instance.ingest.return_value = _ingest_gen()
        mock_ingestor_instance.get_repo_name.return_value = ""
        mock_ingestor_instance.get_current_branch.return_value = ""

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode="incremental",
        )

        with patch(
            "semantiscan.core.git.ingestor.GitIngestor",
            return_value=mock_ingestor_instance,
        ):
            stats = await mgr._index_via_git(
                path=tmp_path, stats=self._make_stats(), start_time=0.0, batch_size=50
            )

        assert stats.files_skipped >= 1
        assert stats.files_processed == 0

    @pytest.mark.asyncio
    async def test_empty_content_skipped(self, tmp_path):
        """Files with empty content are skipped."""
        from semantiscan.indexing.manager import IndexManager

        file_info = _make_file_to_ingest(
            path=str(tmp_path / "empty.py"),
            relative_path="empty.py",
            content="   \n  \n",
            status="M",
        )

        mock_ingestor_instance = MagicMock()

        async def _ingest_gen():
            yield file_info

        mock_ingestor_instance.ingest.return_value = _ingest_gen()
        mock_ingestor_instance.get_repo_name.return_value = ""
        mock_ingestor_instance.get_current_branch.return_value = ""

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode="snapshot",
        )

        with patch(
            "semantiscan.core.git.ingestor.GitIngestor",
            return_value=mock_ingestor_instance,
        ):
            stats = await mgr._index_via_git(
                path=tmp_path, stats=self._make_stats(), start_time=0.0, batch_size=50
            )

        assert stats.files_skipped >= 1
        assert stats.files_processed == 0

    @pytest.mark.asyncio
    async def test_multiple_files_processed(self, tmp_path):
        """Multiple non-deleted files are all processed."""
        from semantiscan.indexing.manager import IndexManager

        files = [
            _make_file_to_ingest(
                path=str(tmp_path / f"f{i}.py"),
                relative_path=f"f{i}.py",
                content=f"x = {i}\n",
                status="A",
            )
            for i in range(3)
        ]

        mock_ingestor_instance = MagicMock()

        async def _ingest_gen():
            for f in files:
                yield f

        mock_ingestor_instance.ingest.return_value = _ingest_gen()
        mock_ingestor_instance.get_repo_name.return_value = "repo"
        mock_ingestor_instance.get_current_branch.return_value = "main"

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode="snapshot",
        )

        with patch(
            "semantiscan.core.git.ingestor.GitIngestor",
            return_value=mock_ingestor_instance,
        ):
            stats = await mgr._index_via_git(
                path=tmp_path, stats=self._make_stats(), start_time=0.0, batch_size=50
            )

        assert stats.files_processed == 3
        assert stats.chunks_created >= 3

    @pytest.mark.asyncio
    async def test_mode_label_in_stats(self, tmp_path):
        """IndexStats.mode reflects the git_mode used."""
        from semantiscan.indexing.manager import IndexManager
        from semantiscan.models.collections import IndexStats

        file_info = _make_file_to_ingest(content="a = 1\n")

        mock_ingestor_instance = MagicMock()

        async def _ingest_gen():
            yield file_info

        mock_ingestor_instance.ingest.return_value = _ingest_gen()
        mock_ingestor_instance.get_repo_name.return_value = ""
        mock_ingestor_instance.get_current_branch.return_value = ""

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
            git_mode="historical_delta",
        )

        # Stats are passed in from index() with mode already set
        stats_in = IndexStats(collection="test", mode="historical_delta")

        with patch(
            "semantiscan.core.git.ingestor.GitIngestor",
            return_value=mock_ingestor_instance,
        ):
            stats = await mgr._index_via_git(
                path=tmp_path, stats=stats_in, start_time=0.0, batch_size=50
            )

        assert stats.mode == "historical_delta"

    # Helper
    @staticmethod
    def _make_stats():
        from semantiscan.models.collections import IndexStats

        return IndexStats(collection="test")


# ======================================================================
# 5. api.index_codebase Mode Routing
# ======================================================================


class TestApiIndexCodebaseModeRouting:
    """api.index_codebase routes git_mode correctly to IndexManager."""

    @pytest.mark.asyncio
    @patch("semantiscan.indexing.manager.IndexManager")
    async def test_snapshot_no_git_flags_uses_standard_path(self, MockMgr):
        """snapshot without git flags → git_mode=None (standard path)."""
        from semantiscan.api import index_codebase

        mock_instance = AsyncMock()
        from semantiscan.models.collections import IndexStats

        mock_instance.index.return_value = IndexStats(collection="test")
        MockMgr.return_value = mock_instance

        await index_codebase(
            path="/tmp/repo",
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            mode="snapshot",
        )
        call_kwargs = MockMgr.call_args[1]
        assert call_kwargs.get("git_mode") is None

    @pytest.mark.asyncio
    @patch("semantiscan.indexing.manager.IndexManager")
    async def test_incremental_uses_git_mode(self, MockMgr):
        from semantiscan.api import index_codebase
        from semantiscan.models.collections import IndexStats

        mock_instance = AsyncMock()
        mock_instance.index.return_value = IndexStats(collection="test")
        MockMgr.return_value = mock_instance

        await index_codebase(
            path="/tmp/repo",
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            mode="incremental",
        )
        call_kwargs = MockMgr.call_args[1]
        assert call_kwargs.get("git_mode") == "incremental"

    @pytest.mark.asyncio
    @patch("semantiscan.indexing.manager.IndexManager")
    async def test_historical_uses_git_mode(self, MockMgr):
        from semantiscan.api import index_codebase
        from semantiscan.models.collections import IndexStats

        mock_instance = AsyncMock()
        mock_instance.index.return_value = IndexStats(collection="test")
        MockMgr.return_value = mock_instance

        await index_codebase(
            path="/tmp/repo",
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            mode="historical",
        )
        call_kwargs = MockMgr.call_args[1]
        assert call_kwargs.get("git_mode") == "historical"

    @pytest.mark.asyncio
    @patch("semantiscan.indexing.manager.IndexManager")
    async def test_historical_delta_uses_git_mode(self, MockMgr):
        from semantiscan.api import index_codebase
        from semantiscan.models.collections import IndexStats

        mock_instance = AsyncMock()
        mock_instance.index.return_value = IndexStats(collection="test")
        MockMgr.return_value = mock_instance

        await index_codebase(
            path="/tmp/repo",
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            mode="historical_delta",
        )
        call_kwargs = MockMgr.call_args[1]
        assert call_kwargs.get("git_mode") == "historical_delta"

    @pytest.mark.asyncio
    @patch("semantiscan.indexing.manager.IndexManager")
    async def test_snapshot_with_blame_uses_git_mode(self, MockMgr):
        from semantiscan.api import index_codebase
        from semantiscan.models.collections import IndexStats

        mock_instance = AsyncMock()
        mock_instance.index.return_value = IndexStats(collection="test")
        MockMgr.return_value = mock_instance

        await index_codebase(
            path="/tmp/repo",
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            mode="snapshot",
            enable_blame=True,
        )
        call_kwargs = MockMgr.call_args[1]
        assert call_kwargs.get("git_mode") == "snapshot"

    @pytest.mark.asyncio
    @patch("semantiscan.indexing.manager.IndexManager")
    async def test_enable_blame_passed_through(self, MockMgr):
        from semantiscan.api import index_codebase
        from semantiscan.models.collections import IndexStats

        mock_instance = AsyncMock()
        mock_instance.index.return_value = IndexStats(collection="test")
        MockMgr.return_value = mock_instance

        await index_codebase(
            path="/tmp/repo",
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            mode="snapshot",
            enable_blame=True,
            start_ref="v1.0",
            end_ref="v2.0",
        )
        call_kwargs = MockMgr.call_args[1]
        assert call_kwargs.get("enable_blame") is True
        assert call_kwargs.get("start_ref") == "v1.0"
        assert call_kwargs.get("end_ref") == "v2.0"


# ======================================================================
# 6. ProcessedChunk with Git Metadata
# ======================================================================


class TestProcessedChunkWithGitMetadata:
    """ProcessedChunk.to_storage_dict() includes git metadata."""

    def test_storage_dict_includes_git_metadata(self):
        m = ChunkMetadata(
            file_path="test.py",
            commit_sha="abc",
            commit_author="Dev",
            git_branch="main",
        )
        chunk = ProcessedChunk(id="test:0", content="x = 1", metadata=m)
        d = chunk.to_storage_dict()
        assert d["metadata"]["commit_sha"] == "abc"
        assert d["metadata"]["commit_author"] == "Dev"
        assert d["metadata"]["git_branch"] == "main"

    def test_storage_dict_without_git_metadata(self):
        m = ChunkMetadata(file_path="test.py")
        chunk = ProcessedChunk(id="test:0", content="x = 1", metadata=m)
        d = chunk.to_storage_dict()
        # None values should be filtered from metadata
        assert "commit_sha" not in d["metadata"]
        assert "git_branch" not in d["metadata"]


# ======================================================================
# 7. Backward Compatibility
# ======================================================================


class TestBackwardCompatibility:
    """Ensure pre-Phase-1 callers still work without git params."""

    def test_index_manager_without_git_params(self):
        """IndexManager(...) with no git args works as before."""
        from semantiscan.indexing.manager import IndexManager

        mgr = IndexManager(
            embedder=_make_embedder_mock(),
            storage=_make_storage_mock(),
            collection="test",
            config={},
        )
        assert mgr.git_mode is None
        assert mgr.start_ref is None
        assert mgr.end_ref is None
        assert mgr.enable_blame is False

    def test_api_index_codebase_default_params(self):
        """index_codebase() signature includes git params with defaults."""
        from semantiscan.api import index_codebase

        sig = inspect.signature(index_codebase)
        assert sig.parameters["start_ref"].default is None
        assert sig.parameters["end_ref"].default is None
        assert sig.parameters["enable_blame"].default is False

    def test_chunk_metadata_backward_compat(self):
        """ChunkMetadata without git fields works the same as before."""
        m = ChunkMetadata(file_path="test.py", language="python", chunk_index=0)
        d = m.to_dict()
        assert d["file_path"] == "test.py"
        assert "commit_sha" not in d
        m2 = ChunkMetadata.from_dict(d)
        assert m2.file_path == "test.py"
        assert m2.commit_sha is None


# ======================================================================
# 8. IngestionMode Mapping
# ======================================================================


class TestIngestionModeMapping:
    """All 4 mode strings map to IngestionMode enum values."""

    def test_all_four_modes_recognized(self):
        from semantiscan.core.git.modes import IngestionMode

        mapping = {
            "snapshot": IngestionMode.SNAPSHOT,
            "incremental": IngestionMode.INCREMENTAL,
            "historical": IngestionMode.HISTORICAL,
            "historical_delta": IngestionMode.HISTORICAL_DELTA,
        }
        for mode_str, expected_enum in mapping.items():
            assert IngestionMode(mode_str) == expected_enum, f"Failed for {mode_str}"
