# tests/core/git/test_ingestor.py
"""Tests for GitIngestor class."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from semantiscan.core.git.context import FileToIngest, GitCommit, GitContext
from semantiscan.core.git.ingestor import (
    GitIngestor,
    GitIngestorError,
    create_git_ingestor,
)
from semantiscan.core.git.modes import IngestionMode


class TestGitIngestorInit:
    """Tests for GitIngestor initialization."""

    @patch("semantiscan.core.git.ingestor.is_git_repository")
    def test_init_not_git_repo(self, mock_is_git, tmp_path):
        """Test initialization fails for non-git directory."""
        mock_is_git.return_value = False

        with pytest.raises(GitIngestorError) as exc_info:
            GitIngestor(repo_path=tmp_path)

        assert "not a Git repository" in str(exc_info.value)

    @patch("semantiscan.core.git.ingestor.is_git_repository")
    def test_init_success(self, mock_is_git, tmp_path):
        """Test successful initialization."""
        mock_is_git.return_value = True

        ingestor = GitIngestor(
            repo_path=tmp_path,
            mode=IngestionMode.SNAPSHOT,
            ref="HEAD",
        )

        assert ingestor.repo_path == tmp_path.resolve()
        assert ingestor.mode == IngestionMode.SNAPSHOT
        assert ingestor.ref == "HEAD"

    @patch("semantiscan.core.git.ingestor.is_git_repository")
    def test_init_with_patterns(self, mock_is_git, tmp_path):
        """Test initialization with include/exclude patterns."""
        mock_is_git.return_value = True

        ingestor = GitIngestor(
            repo_path=tmp_path,
            include_patterns=["*.py", "*.js"],
            exclude_patterns=["*_test.py"],
        )

        assert ingestor.include_patterns == ["*.py", "*.js"]
        assert "*_test.py" in ingestor.exclude_patterns

    @patch("semantiscan.core.git.ingestor.is_git_repository")
    def test_default_excludes(self, mock_is_git, tmp_path):
        """Test default exclude patterns are applied."""
        mock_is_git.return_value = True

        ingestor = GitIngestor(repo_path=tmp_path)

        assert "**/node_modules/**" in ingestor.exclude_patterns
        assert "**/__pycache__/**" in ingestor.exclude_patterns
        assert "**/.git/**" in ingestor.exclude_patterns


class TestGitIngestorHelpers:
    """Tests for GitIngestor helper methods."""

    @pytest.fixture
    def mock_ingestor(self, tmp_path):
        """Create a mocked ingestor."""
        with patch("semantiscan.core.git.ingestor.is_git_repository", return_value=True):
            return GitIngestor(repo_path=tmp_path)

    def test_should_process_file_no_patterns(self, mock_ingestor):
        """Test file processing with no include patterns."""
        # Default patterns exclude certain files
        assert mock_ingestor._should_process_file("src/main.py") is True
        assert mock_ingestor._should_process_file("node_modules/pkg/index.js") is False
        assert mock_ingestor._should_process_file("__pycache__/module.pyc") is False

    def test_should_process_file_with_excludes(self, mock_ingestor):
        """Test file processing with custom excludes."""
        mock_ingestor.exclude_patterns = ["*.test.py", "*.spec.js"]

        assert mock_ingestor._should_process_file("src/main.py") is True
        assert mock_ingestor._should_process_file("src/main.test.py") is False
        assert mock_ingestor._should_process_file("src/main.spec.js") is False

    def test_should_process_file_with_includes(self, mock_ingestor):
        """Test file processing with include patterns."""
        mock_ingestor.include_patterns = ["*.py"]
        mock_ingestor.exclude_patterns = []

        assert mock_ingestor._should_process_file("src/main.py") is True
        assert mock_ingestor._should_process_file("src/main.js") is False
        assert mock_ingestor._should_process_file("README.md") is False

    @patch("semantiscan.core.git.ingestor._run_git_command")
    def test_get_repo_name_from_remote(self, mock_run, mock_ingestor):
        """Test getting repo name from remote URL."""
        mock_run.return_value = "https://github.com/user/my-project.git"

        name = mock_ingestor.get_repo_name()

        assert name == "my-project"

    @patch("semantiscan.core.git.ingestor._run_git_command")
    def test_get_repo_name_fallback(self, mock_run, mock_ingestor):
        """Test repo name fallback to directory name."""
        from semantiscan.core.git.extractor import GitExtractorError

        mock_run.side_effect = GitExtractorError("no remote")

        name = mock_ingestor.get_repo_name()

        # Falls back to directory name
        assert name == mock_ingestor.repo_path.name

    @patch("semantiscan.core.git.ingestor._run_git_command")
    def test_get_current_branch(self, mock_run, mock_ingestor):
        """Test getting current branch."""
        mock_run.return_value = "main"

        branch = mock_ingestor.get_current_branch()

        assert branch == "main"


class TestGitIngestorSnapshot:
    """Tests for SNAPSHOT ingestion mode."""

    @pytest.fixture
    def mock_ingestor(self, tmp_path):
        """Create a mocked ingestor in snapshot mode."""
        with patch("semantiscan.core.git.ingestor.is_git_repository", return_value=True):
            return GitIngestor(repo_path=tmp_path, mode=IngestionMode.SNAPSHOT)

    @pytest.mark.asyncio
    @patch("semantiscan.core.git.ingestor.get_commit_details")
    @patch.object(GitIngestor, "_get_tracked_files")
    @patch.object(GitIngestor, "_create_file_to_ingest")
    @patch.object(GitIngestor, "_update_state")
    async def test_ingest_snapshot_success(
        self,
        mock_update_state,
        mock_create_file,
        mock_tracked_files,
        mock_commit_details,
        mock_ingestor,
    ):
        """Test successful snapshot ingestion."""
        # Setup mocks
        mock_commit_details.return_value = {
            "commit_hash": "a" * 40,
            "author_name": "Test",
            "author_email": "test@test.com",
            "commit_date": datetime.now(tz=timezone.utc),
            "committer_name": "Test",
            "committer_email": "test@test.com",
            "committer_date": datetime.now(tz=timezone.utc),
            "message": "test commit",
            "parent_hashes": [],
        }

        mock_tracked_files.return_value = ["src/main.py", "src/util.py"]

        mock_create_file.return_value = FileToIngest(
            path="/repo/src/main.py",
            relative_path="src/main.py",
            content="print('hello')",
            status="M",
        )

        mock_update_state.return_value = None

        # Run ingestion
        files = []
        async for file_info in mock_ingestor.ingest():
            files.append(file_info)

        # Verify
        assert len(files) == 2
        mock_update_state.assert_called_once()


class TestGitIngestorIncremental:
    """Tests for INCREMENTAL ingestion mode."""

    @pytest.fixture
    def mock_ingestor(self, tmp_path):
        """Create a mocked ingestor in incremental mode."""
        with patch("semantiscan.core.git.ingestor.is_git_repository", return_value=True):
            return GitIngestor(repo_path=tmp_path, mode=IngestionMode.INCREMENTAL)

    @pytest.mark.asyncio
    @patch("semantiscan.core.git.ingestor.resolve_ref_to_commit")
    @patch("semantiscan.core.git.ingestor.get_commit_history")
    @patch("semantiscan.core.git.ingestor.get_changed_files")
    @patch("semantiscan.core.git.ingestor.get_commit_details")
    @patch.object(GitIngestor, "_create_file_to_ingest")
    @patch.object(GitIngestor, "_update_state")
    async def test_incremental_with_state(
        self,
        mock_update_state,
        mock_create_file,
        mock_commit_details,
        mock_changed_files,
        mock_commit_history,
        mock_resolve_ref,
        mock_ingestor,
    ):
        """Test incremental ingestion with existing state."""
        # Setup state
        from semantiscan.core.git.state import IngestionRecord, IngestionState

        mock_ingestor._state = IngestionState(
            repo_path=str(mock_ingestor.repo_path),
            last_commit_sha="old123" + "0" * 34,
        )
        mock_ingestor._state._IngestionState__last_commit_sha = "old123" + "0" * 34

        # Setup mocks
        mock_resolve_ref.return_value = "new456" + "0" * 34
        mock_commit_history.return_value = ["new456" + "0" * 34]
        mock_changed_files.return_value = {"src/changed.py": "M"}
        mock_commit_details.return_value = {
            "commit_hash": "new456" + "0" * 34,
            "author_name": "Test",
            "author_email": "t@t.com",
            "commit_date": datetime.now(tz=timezone.utc),
            "committer_name": "Test",
            "committer_email": "t@t.com",
            "committer_date": datetime.now(tz=timezone.utc),
            "message": "new commit",
            "parent_hashes": ["old123" + "0" * 34],
        }
        mock_create_file.return_value = FileToIngest(
            path="/repo/src/changed.py",
            relative_path="src/changed.py",
            content="updated",
            status="M",
        )
        mock_update_state.return_value = None

        # Set state to have previous ingestion
        mock_ingestor._state.last_commit_sha = "old123" + "0" * 34

        files = []
        async for file_info in mock_ingestor._ingest_incremental():
            files.append(file_info)

        # Should process only changed files
        assert len(files) <= 1  # At most 1 changed file


class TestGitIngestorHistorical:
    """Tests for HISTORICAL and HISTORICAL_DELTA modes."""

    @pytest.fixture
    def mock_ingestor_historical(self, tmp_path):
        """Create a mocked ingestor in historical mode."""
        with patch("semantiscan.core.git.ingestor.is_git_repository", return_value=True):
            return GitIngestor(
                repo_path=tmp_path,
                mode=IngestionMode.HISTORICAL,
                start_ref="v1.0",
                end_ref="HEAD",
            )

    @pytest.fixture
    def mock_ingestor_delta(self, tmp_path):
        """Create a mocked ingestor in historical delta mode."""
        with patch("semantiscan.core.git.ingestor.is_git_repository", return_value=True):
            return GitIngestor(
                repo_path=tmp_path,
                mode=IngestionMode.HISTORICAL_DELTA,
                start_ref="v1.0",
                end_ref="HEAD",
            )


class TestGitIngestorStats:
    """Tests for GitIngestor statistics."""

    @pytest.fixture
    def mock_ingestor(self, tmp_path):
        """Create a mocked ingestor."""
        with patch("semantiscan.core.git.ingestor.is_git_repository", return_value=True):
            return GitIngestor(repo_path=tmp_path)

    def test_get_stats_initial(self, mock_ingestor):
        """Test initial stats."""
        stats = mock_ingestor.get_stats()

        assert stats["files_processed"] == 0
        assert stats["files_skipped"] == 0
        assert stats["errors"] == []


class TestCreateGitIngestor:
    """Tests for create_git_ingestor factory function."""

    @pytest.mark.asyncio
    @patch("semantiscan.core.git.ingestor.is_git_repository")
    async def test_create_with_string_mode(self, mock_is_git, tmp_path):
        """Test factory function with string mode."""
        mock_is_git.return_value = True

        ingestor = await create_git_ingestor(
            repo_path=str(tmp_path),
            mode="incremental",
        )

        assert ingestor.mode == IngestionMode.INCREMENTAL

    @pytest.mark.asyncio
    @patch("semantiscan.core.git.ingestor.is_git_repository")
    async def test_create_with_default_mode(self, mock_is_git, tmp_path):
        """Test factory function with default mode."""
        mock_is_git.return_value = True

        ingestor = await create_git_ingestor(
            repo_path=str(tmp_path),
        )

        assert ingestor.mode == IngestionMode.SNAPSHOT

    @pytest.mark.asyncio
    @patch("semantiscan.core.git.ingestor.is_git_repository")
    async def test_create_with_kwargs(self, mock_is_git, tmp_path):
        """Test factory function passes kwargs."""
        mock_is_git.return_value = True

        ingestor = await create_git_ingestor(
            repo_path=str(tmp_path),
            mode="snapshot",
            enable_blame=False,
            max_file_size=500000,
        )

        assert ingestor.enable_blame is False
        assert ingestor.max_file_size == 500000
