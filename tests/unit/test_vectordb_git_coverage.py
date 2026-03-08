# tests/unit/test_vectordb_git_coverage.py
"""Coverage tests for vector_db and git modules.

Targets:
  - core/vector_db/chromadb_client.py (0% → ~70%)
  - core/vector_db/client_factory.py (36.9% → ~60%)
  - core/git/extractor.py (25.4% → ~50%)
"""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from semantiscan.models.chunks import Chunk

chromadb = pytest.importorskip("chromadb")


# ────────────────────────────────────────────────────────────────
# ChromaDB Client
# ────────────────────────────────────────────────────────────────


class TestChromaDBClient:
    """Tests for core/vector_db/chromadb_client.py with real chromadb.

    ChromaDBClient always uses PersistentClient, so every test must use
    a real temporary directory — *not* ``":memory:"``, which would be
    treated as a literal filesystem path and pollute the working tree.
    """

    def test_init(self, tmp_path):
        from semantiscan.core.vector_db.chromadb_client import ChromaDBClient

        db_dir = tmp_path / "chroma_init"
        client = ChromaDBClient(path=db_dir, collection_name="test_init")
        assert client.collection is not None

    def test_init_persistent(self, tmp_path):
        from semantiscan.core.vector_db.chromadb_client import ChromaDBClient

        db_dir = tmp_path / "chroma_persist"
        client = ChromaDBClient(path=db_dir, collection_name="test_persist")
        assert client.collection is not None

    def test_add_chunks(self, tmp_path):
        from semantiscan.core.vector_db.chromadb_client import ChromaDBClient

        db_dir = tmp_path / "chroma_add"
        client = ChromaDBClient(path=db_dir, collection_name="test_add_cv")
        chunks = [
            Chunk(id="c1", content="hello world", metadata={"file_path": "a.py"}),
            Chunk(id="c2", content="foo bar", metadata={"file_path": "b.py"}),
        ]
        embeddings = [[0.1] * 384, [0.2] * 384]
        client.add_chunks(chunks, embeddings)

    def test_query(self, tmp_path):
        from semantiscan.core.vector_db.chromadb_client import ChromaDBClient

        db_dir = tmp_path / "chroma_query"
        client = ChromaDBClient(path=db_dir, collection_name="test_query_cv")
        chunks = [Chunk(id="c1", content="hello", metadata={"file_path": "a.py"})]
        embeddings = [[0.1] * 384]
        client.add_chunks(chunks, embeddings)
        results = client.query(query_embedding=[0.1] * 384, top_k=5)
        assert isinstance(results, list)
        assert len(results) >= 1

    def test_query_empty(self, tmp_path):
        from semantiscan.core.vector_db.chromadb_client import ChromaDBClient

        db_dir = tmp_path / "chroma_empty"
        client = ChromaDBClient(path=db_dir, collection_name="test_empty_cv")
        results = client.query(query_embedding=[0.1] * 384, top_k=5)
        assert isinstance(results, list)
        assert len(results) == 0


# ────────────────────────────────────────────────────────────────
# Client Factory
# ────────────────────────────────────────────────────────────────


class TestClientFactory:
    """Tests for create_vector_client."""

    def test_import(self):
        from semantiscan.core.vector_db.client_factory import (
            VectorClientProtocol,
            create_vector_client,
        )

        assert callable(create_vector_client)

    def test_create_chromadb_client(self, tmp_path):
        from semantiscan.core.vector_db.client_factory import create_vector_client

        db_dir = tmp_path / "chroma_factory"
        config = MagicMock()
        config.vector_backend = "chromadb"
        config.path = str(db_dir)
        config.collection_name = "factory_test_cv"
        client = create_vector_client(config)
        assert client is not None

    def test_create_with_llmcore(self):
        """Test llmcore client factory (requires llmcore)."""
        pytest.importorskip("llmcore")
        from semantiscan.core.vector_db.client_factory import create_vector_client

        mock_llmcore = MagicMock()
        config = MagicMock()
        config.vector_backend = "llmcore"
        config.collection_name = "test_lc"
        client = create_vector_client(config, llmcore_instance=mock_llmcore)
        assert client is not None


# ────────────────────────────────────────────────────────────────
# Git Extractor
# ────────────────────────────────────────────────────────────────


class TestGitExtractor:
    """Tests for core/git/extractor.py."""

    @pytest.fixture
    def git_repo(self, tmp_path):
        """Create a minimal git repo with two commits."""
        repo = tmp_path / "test_repo"
        repo.mkdir()
        subprocess.run(["git", "init"], cwd=repo, capture_output=True, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=repo,
            capture_output=True,
            check=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=repo,
            capture_output=True,
            check=True,
        )
        (repo / "hello.py").write_text("print('hello')\n")
        subprocess.run(["git", "add", "."], cwd=repo, capture_output=True, check=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial commit"],
            cwd=repo,
            capture_output=True,
            check=True,
        )
        return repo

    def test_is_git_repository_true(self, git_repo):
        from semantiscan.core.git.extractor import is_git_repository

        assert is_git_repository(git_repo) is True

    def test_is_git_repository_false(self, tmp_path):
        from semantiscan.core.git.extractor import is_git_repository

        assert is_git_repository(tmp_path) is False

    def test_get_current_commit_hash(self, git_repo):
        from semantiscan.core.git.extractor import get_current_commit_hash

        result = get_current_commit_hash(git_repo)
        assert result is not None
        assert len(result) >= 7

    def test_get_commit_details_head(self, git_repo):
        from semantiscan.core.git.extractor import get_commit_details

        result = get_commit_details(git_repo)
        assert result is not None
        assert "commit_hash" in result
        assert "message" in result
        assert "author_name" in result

    def test_get_commit_details_invalid_ref(self, git_repo):
        from semantiscan.core.git.extractor import get_commit_details

        result = get_commit_details(git_repo, "nonexistent_ref_xyz")
        assert result is None

    def test_resolve_ref_to_commit(self, git_repo):
        from semantiscan.core.git.extractor import resolve_ref_to_commit

        result = resolve_ref_to_commit(git_repo, "HEAD")
        assert result is not None
        assert len(result) == 40

    def test_resolve_ref_invalid(self, git_repo):
        from semantiscan.core.git.extractor import resolve_ref_to_commit

        result = resolve_ref_to_commit(git_repo, "nonexistent_ref_xyz")
        assert result is None

    def test_get_commit_history(self, git_repo):
        from semantiscan.core.git.extractor import get_commit_history

        result = get_commit_history(git_repo, end_ref="HEAD")
        assert result is not None
        assert len(result) >= 1

    def test_get_changed_files(self, git_repo):
        from semantiscan.core.git.extractor import get_changed_files, get_current_commit_hash

        commit_hash = get_current_commit_hash(git_repo)
        result = get_changed_files(git_repo, commit_hash)
        assert result is not None
        assert isinstance(result, dict)

    def test_checkout_ref_invalid(self, git_repo):
        from semantiscan.core.git.extractor import checkout_ref

        result = checkout_ref(git_repo, "nonexistent_ref_xyz")
        assert result is False

    def test_git_extractor_error(self):
        from semantiscan.core.git.extractor import GitExtractorError

        e = GitExtractorError("test error")
        assert str(e) == "test error"

    def test_run_git_command_not_repo(self, tmp_path):
        from semantiscan.core.git.extractor import GitExtractorError, _run_git_command

        with pytest.raises(GitExtractorError):
            _run_git_command(tmp_path, ["log", "--oneline"])
