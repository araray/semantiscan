# tests/core/git/test_context.py
"""Tests for Git context dataclasses."""

from datetime import datetime, timezone

import pytest

from semantiscan.core.git.context import (
    BlameLine,
    FileToIngest,
    GitCommit,
    GitContext,
)


class TestBlameLine:
    """Tests for BlameLine dataclass."""

    def test_basic_creation(self):
        """Test creating a basic BlameLine."""
        now = datetime.now(tz=timezone.utc)
        bl = BlameLine(
            line_number=10,
            commit_sha="abc12345",
            author="Test Author",
            author_email="test@example.com",
            author_date=now,
            line_content="def test():",
        )

        assert bl.line_number == 10
        assert bl.commit_sha == "abc12345"
        assert bl.author == "Test Author"
        assert bl.line_content == "def test():"
        assert bl.original_line_number is None

    def test_to_dict(self):
        """Test BlameLine serialization to dict."""
        now = datetime.now(tz=timezone.utc)
        bl = BlameLine(
            line_number=5,
            commit_sha="def67890",
            author="Another Author",
            author_email="another@example.com",
            author_date=now,
            line_content="x = 1",
        )

        d = bl.to_dict()
        assert d["line_number"] == 5
        assert d["commit_sha"] == "def67890"
        assert d["author"] == "Another Author"
        assert "author_date" in d

    def test_from_dict(self):
        """Test BlameLine creation from dict."""
        data = {
            "line_number": 15,
            "commit_sha": "11111111",
            "author": "Dict Author",
            "author_email": "dict@example.com",
            "author_date": "2025-01-15T10:30:00+00:00",
            "line_content": "return True",
        }

        bl = BlameLine.from_dict(data)
        assert bl.line_number == 15
        assert bl.author == "Dict Author"
        assert isinstance(bl.author_date, datetime)

    def test_frozen_dataclass(self):
        """Test that BlameLine is immutable (frozen)."""
        bl = BlameLine(
            line_number=1,
            commit_sha="aaaaaaaa",
            author="Test",
            author_email="t@t.com",
            author_date=datetime.now(tz=timezone.utc),
            line_content="pass",
        )

        with pytest.raises(AttributeError):
            bl.line_number = 2


class TestGitCommit:
    """Tests for GitCommit dataclass."""

    @pytest.fixture
    def sample_commit(self):
        """Create a sample commit for testing."""
        return GitCommit(
            sha="a" * 40,
            author="Test Author",
            author_email="test@example.com",
            author_date=datetime(2025, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
            committer="Test Committer",
            committer_email="committer@example.com",
            committer_date=datetime(2025, 1, 15, 10, 5, 0, tzinfo=timezone.utc),
            message="feat: Add new feature\n\nDetailed description here.",
            parent_shas=["b" * 40],
        )

    def test_short_sha(self, sample_commit):
        """Test short_sha property."""
        assert sample_commit.short_sha == "aaaaaaaa"
        assert len(sample_commit.short_sha) == 8

    def test_subject(self, sample_commit):
        """Test subject property returns first line."""
        assert sample_commit.subject == "feat: Add new feature"

    def test_subject_empty_message(self):
        """Test subject with empty message."""
        commit = GitCommit(
            sha="x" * 40,
            author="A",
            author_email="a@a.com",
            author_date=datetime.now(tz=timezone.utc),
            committer="C",
            committer_email="c@c.com",
            committer_date=datetime.now(tz=timezone.utc),
            message="",
        )
        assert commit.subject == ""

    def test_is_merge_false(self, sample_commit):
        """Test is_merge for non-merge commit."""
        assert sample_commit.is_merge is False

    def test_is_merge_true(self):
        """Test is_merge for merge commit with multiple parents."""
        merge_commit = GitCommit(
            sha="m" * 40,
            author="A",
            author_email="a@a.com",
            author_date=datetime.now(tz=timezone.utc),
            committer="C",
            committer_email="c@c.com",
            committer_date=datetime.now(tz=timezone.utc),
            message="Merge branch",
            parent_shas=["p1" + "0" * 38, "p2" + "0" * 38],
        )
        assert merge_commit.is_merge is True

    def test_to_dict(self, sample_commit):
        """Test serialization to dictionary."""
        d = sample_commit.to_dict()

        assert d["sha"] == "a" * 40
        assert d["short_sha"] == "aaaaaaaa"
        assert d["author"] == "Test Author"
        assert d["subject"] == "feat: Add new feature"
        assert d["is_merge"] is False
        assert "author_date" in d

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "sha": "c" * 40,
            "author": "Dict Author",
            "author_email": "dict@example.com",
            "author_date": "2025-01-15T12:00:00+00:00",
            "committer": "Dict Committer",
            "committer_email": "dictc@example.com",
            "committer_date": "2025-01-15T12:05:00+00:00",
            "message": "test commit",
        }

        commit = GitCommit.from_dict(data)
        assert commit.sha == "c" * 40
        assert commit.author == "Dict Author"
        assert isinstance(commit.author_date, datetime)

    def test_from_extractor_dict(self):
        """Test creation from extractor output format."""
        data = {
            "commit_hash": "e" * 40,
            "author_name": "Extractor Author",
            "author_email": "ext@example.com",
            "commit_date": datetime(2025, 1, 15, tzinfo=timezone.utc),
            "committer_name": "Ext Committer",
            "committer_email": "extc@example.com",
            "committer_date": datetime(2025, 1, 15, tzinfo=timezone.utc),
            "message": "extractor commit",
            "parent_hashes": ["p" * 40],
        }

        commit = GitCommit.from_extractor_dict(data)
        assert commit.sha == "e" * 40
        assert commit.author == "Extractor Author"
        assert commit.parent_shas == ["p" * 40]


class TestGitContext:
    """Tests for GitContext dataclass."""

    @pytest.fixture
    def sample_context(self):
        """Create a sample context for testing."""
        return GitContext(
            commit_sha="abcd1234",
            author="Context Author",
            author_date=datetime(2025, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
            message="Fix important bug in the authentication module",
            file_path="src/auth/login.py",
            file_status="M",
            line_range=(10, 25),
            branch="main",
            repo_name="my-project",
        )

    def test_basic_creation(self, sample_context):
        """Test basic GitContext creation."""
        assert sample_context.commit_sha == "abcd1234"
        assert sample_context.file_path == "src/auth/login.py"
        assert sample_context.line_range == (10, 25)

    def test_message_truncated(self):
        """Test message_truncated property."""
        long_message = "x" * 300
        ctx = GitContext(
            commit_sha="12345678",
            author="A",
            author_date=datetime.now(tz=timezone.utc),
            message=long_message,
            file_path="test.py",
        )

        assert len(ctx.message_truncated) == 200
        assert ctx.message_truncated.endswith("...")

    def test_message_truncated_short(self, sample_context):
        """Test message_truncated with short message."""
        assert sample_context.message_truncated == sample_context.message

    def test_has_blame_false(self, sample_context):
        """Test has_blame when no blame info."""
        assert sample_context.has_blame is False

    def test_has_blame_true(self, sample_context):
        """Test has_blame when blame info present."""
        sample_context.blame_info = [
            BlameLine(
                line_number=10,
                commit_sha="bl123456",
                author="Blame Author",
                author_email="blame@example.com",
                author_date=datetime.now(tz=timezone.utc),
                line_content="code",
            )
        ]
        assert sample_context.has_blame is True

    def test_unique_authors_in_blame(self):
        """Test unique_authors_in_blame property."""
        ctx = GitContext(
            commit_sha="12345678",
            author="A",
            author_date=datetime.now(tz=timezone.utc),
            message="test",
            file_path="test.py",
        )
        ctx.blame_info = [
            BlameLine(1, "a1", "Author1", "a1@test.com", datetime.now(tz=timezone.utc), "line1"),
            BlameLine(2, "a2", "Author2", "a2@test.com", datetime.now(tz=timezone.utc), "line2"),
            BlameLine(3, "a3", "Author1", "a1@test.com", datetime.now(tz=timezone.utc), "line3"),
        ]

        authors = ctx.unique_authors_in_blame
        assert len(authors) == 2
        assert "Author1" in authors
        assert "Author2" in authors

    def test_to_metadata(self, sample_context):
        """Test to_metadata for storage."""
        meta = sample_context.to_metadata()

        assert meta["git_commit_sha"] == "abcd1234"
        assert meta["git_author"] == "Context Author"
        assert meta["git_file_path"] == "src/auth/login.py"
        assert meta["git_line_start"] == 10
        assert meta["git_line_end"] == 25
        assert meta["git_file_status"] == "M"
        assert meta["git_branch"] == "main"
        assert meta["git_repo_name"] == "my-project"

    def test_to_dict(self, sample_context):
        """Test full serialization."""
        d = sample_context.to_dict()

        assert d["commit_sha"] == "abcd1234"
        assert d["file_path"] == "src/auth/login.py"
        assert d["line_range"] == [10, 25]

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "commit_sha": "dict1234",
            "author": "Dict Author",
            "author_date": "2025-01-15T10:00:00+00:00",
            "message": "dict message",
            "file_path": "dict.py",
            "line_range": [1, 10],
        }

        ctx = GitContext.from_dict(data)
        assert ctx.commit_sha == "dict1234"
        assert ctx.line_range == (1, 10)

    def test_from_commit(self):
        """Test creation from GitCommit."""
        commit = GitCommit(
            sha="f" * 40,
            author="Commit Author",
            author_email="ca@test.com",
            author_date=datetime(2025, 1, 15, tzinfo=timezone.utc),
            committer="CC",
            committer_email="cc@test.com",
            committer_date=datetime(2025, 1, 15, tzinfo=timezone.utc),
            message="commit message",
        )

        ctx = GitContext.from_commit(
            commit,
            file_path="from_commit.py",
            file_status="A",
            line_range=(1, 50),
        )

        assert ctx.commit_sha == "f" * 8
        assert ctx.commit_full_sha == "f" * 40
        assert ctx.author == "Commit Author"
        assert ctx.file_path == "from_commit.py"
        assert ctx.file_status == "A"


class TestFileToIngest:
    """Tests for FileToIngest dataclass."""

    def test_basic_creation(self):
        """Test basic FileToIngest creation."""
        fti = FileToIngest(
            path="/repo/src/main.py",
            relative_path="src/main.py",
            content="print('hello')",
        )

        assert fti.path == "/repo/src/main.py"
        assert fti.relative_path == "src/main.py"
        assert fti.content == "print('hello')"
        assert fti.git_context is None
        assert fti.status is None

    def test_is_deleted_false(self):
        """Test is_deleted for non-deleted file."""
        fti = FileToIngest(
            path="/test.py",
            relative_path="test.py",
            status="M",
        )
        assert fti.is_deleted is False

    def test_is_deleted_true(self):
        """Test is_deleted for deleted file."""
        fti = FileToIngest(
            path="/test.py",
            relative_path="test.py",
            status="D",
        )
        assert fti.is_deleted is True

    def test_to_dict(self):
        """Test serialization to dictionary."""
        fti = FileToIngest(
            path="/repo/file.py",
            relative_path="file.py",
            content="content",
            status="A",
        )

        d = fti.to_dict()
        assert d["path"] == "/repo/file.py"
        assert d["relative_path"] == "file.py"
        assert d["content"] == "content"
        assert d["status"] == "A"
        assert d["git_context"] is None

    def test_to_dict_with_context(self):
        """Test serialization with git context."""
        ctx = GitContext(
            commit_sha="ctx12345",
            author="CTX",
            author_date=datetime.now(tz=timezone.utc),
            message="ctx msg",
            file_path="file.py",
        )

        fti = FileToIngest(
            path="/file.py",
            relative_path="file.py",
            git_context=ctx,
        )

        d = fti.to_dict()
        assert d["git_context"] is not None
        assert d["git_context"]["commit_sha"] == "ctx12345"
