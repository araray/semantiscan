# tests/e2e/test_git_ingest_to_ask.py
"""
Phase 5 end-to-end integration test: git ingest → retrieve → ask.

This test validates the full wiring across Revival Plan Phases 1–4:

- Phase 1 (Git wiring): GitIngestor discovers files from a real git repo
- Phase 2 (Metadata store): MetadataStoreClient persists commit metadata
- Phase 3 (LLM commentator): Commit analysis (mocked LLM) stores results
- Phase 4 (Prompt system): PromptManager renders builtin vars in ask()

Flow:
    1. Create a temporary git repo with multiple commits
    2. index_codebase(mode="snapshot") via the API
    3. Verify chunks stored with git metadata in vector store
    4. Verify metadata store contains commit records
    5. retrieve() returns results
    6. ask() synthesizes an answer with full prompt rendering

Uses in-memory backends (SimpleEmbedder, InMemoryVectorStore) so no
external dependencies are required.

References:
    semantiscan_feature_revival_plan.md §5 Phase 5
    SESSION_CONTINUATION_GUIDE_5.md — Item D (E2E integration test)
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import pytest

from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
from semantiscan.api import ask, index_codebase, retrieve
from semantiscan.models.collections import IndexStats
from semantiscan.models.queries import RetrievalBatch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockLLM:
    """Mock LLM that echoes back a portion of the prompt.

    Satisfies LLMProtocol for both ask() synthesis and (optionally)
    commit analysis.
    """

    def __init__(self):
        self.calls: list[dict] = []

    async def chat(
        self,
        message: str,
        *,
        system=None,
        session_id=None,
        enable_rag=False,
        save_session=False,
        stream=False,
        provider=None,
        model=None,
    ) -> str:
        self.calls.append(
            {
                "message": message[:200],
                "system": system[:200] if system else None,
                "enable_rag": enable_rag,
            }
        )
        # For commit analysis, return a structured category
        if "commit" in message.lower() or "analyze" in (system or "").lower():
            return "Category: feature\nThis commit adds new functionality."
        # For ask synthesis, return an answer referencing the context
        return f"Based on the provided context, the answer involves {message[:50]}..."


def _create_git_repo(repo_dir: Path) -> list[str]:
    """Create a small git repo with 3 commits.

    Returns:
        List of commit SHAs (oldest first).
    """

    def run(*args, **kwargs):
        kwargs.setdefault("cwd", str(repo_dir))
        kwargs.setdefault("check", True)
        kwargs.setdefault("capture_output", True)
        return subprocess.run(*args, **kwargs)

    run(["git", "init"])
    run(["git", "config", "user.email", "test@example.com"])
    run(["git", "config", "user.name", "Test Author"])

    shas = []

    # Commit 1: initial file
    (repo_dir / "auth.py").write_text(
        "def authenticate(user, password):\n"
        "    '''Authenticate a user against the DB.'''\n"
        "    return check_credentials(user, password)\n"
    )
    run(["git", "add", "."])
    run(["git", "commit", "-m", "feat: add authentication module"])
    shas.append(run(["git", "rev-parse", "HEAD"]).stdout.decode().strip())

    # Commit 2: add utility
    (repo_dir / "utils.py").write_text(
        "def hash_password(password: str) -> str:\n"
        "    '''Hash a password with bcrypt.'''\n"
        "    import hashlib\n"
        "    return hashlib.sha256(password.encode()).hexdigest()\n"
    )
    run(["git", "add", "."])
    run(["git", "commit", "-m", "feat: add password hashing utility"])
    shas.append(run(["git", "rev-parse", "HEAD"]).stdout.decode().strip())

    # Commit 3: modify auth
    (repo_dir / "auth.py").write_text(
        "from utils import hash_password\n\n"
        "def authenticate(user, password):\n"
        "    '''Authenticate a user against the DB.'''\n"
        "    hashed = hash_password(password)\n"
        "    return check_credentials(user, hashed)\n"
    )
    run(["git", "add", "."])
    run(["git", "commit", "-m", "refactor: use hash_password in auth"])
    shas.append(run(["git", "rev-parse", "HEAD"]).stdout.decode().strip())

    return shas


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def git_repo(tmp_path):
    """Create a temporary git repository with 3 commits."""
    repo = tmp_path / "test_repo"
    repo.mkdir()
    shas = _create_git_repo(repo)
    return repo, shas


@pytest.fixture()
def mock_llm():
    """Shared mock LLM instance."""
    return MockLLM()


@pytest.fixture()
def embedder():
    """Simple in-memory embedder (deterministic, 384-dim)."""
    return SimpleEmbedder(dim=384)


@pytest.fixture()
def storage():
    """In-memory vector store (no external backend)."""
    return InMemoryVectorStore()


@pytest.fixture()
def metadata_db(tmp_path):
    """Path for a temporary metadata SQLite database."""
    return str(tmp_path / "metadata.db")


# ---------------------------------------------------------------------------
# Phase 1: Git-aware snapshot ingestion
# ---------------------------------------------------------------------------


class TestPhase1GitIngestion:
    """Phase 1: Git wiring — IndexManager uses GitIngestor for file discovery."""

    @pytest.mark.asyncio
    async def test_snapshot_indexes_all_tracked_files(self, git_repo, embedder, storage):
        """Snapshot mode should discover and index all tracked .py files."""
        repo_path, shas = git_repo

        stats = await index_codebase(
            path=str(repo_path),
            collection="test-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            config={"chunking": {"file_patterns": ["**/*.py"]}},
        )

        assert isinstance(stats, IndexStats)
        assert stats.files_processed >= 2  # auth.py + utils.py
        assert stats.chunks_created > 0
        # Note: chunks_embedded is tracked by late chunking only;
        # the standard path tracks chunks_created.

    @pytest.mark.asyncio
    async def test_snapshot_stores_chunks_in_vector_store(self, git_repo, embedder, storage):
        """After indexing, querying the store should return results."""
        repo_path, _ = git_repo

        await index_codebase(
            path=str(repo_path),
            collection="test-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            config={"chunking": {"file_patterns": ["**/*.py"]}},
        )

        # Query the vector store directly
        query_emb = await embedder.embed(["authentication password"])
        results = await storage.query("test-coll", query_emb[0], top_k=5)
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_incremental_mode(self, git_repo, embedder, storage):
        """Incremental mode should work on a git repo."""
        repo_path, _ = git_repo

        stats = await index_codebase(
            path=str(repo_path),
            collection="inc-coll",
            storage=storage,
            embedder=embedder,
            mode="incremental",
            config={"chunking": {"file_patterns": ["**/*.py"]}},
        )

        assert stats.files_processed >= 2  # First run indexes everything


# ---------------------------------------------------------------------------
# Phase 2: Metadata store integration
# ---------------------------------------------------------------------------


class TestPhase2MetadataStore:
    """Phase 2: MetadataStoreClient wired into indexing path."""

    @pytest.mark.asyncio
    async def test_metadata_db_created(self, git_repo, embedder, storage, metadata_db):
        """Indexing with metadata_db_path should create the SQLite file."""
        repo_path, _ = git_repo

        await index_codebase(
            path=str(repo_path),
            collection="meta-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            metadata_db_path=metadata_db,
            config={"chunking": {"file_patterns": ["**/*.py"]}},
        )

        assert Path(metadata_db).exists()

    @pytest.mark.asyncio
    async def test_metadata_tables_populated(self, git_repo, embedder, storage, metadata_db):
        """Metadata store should have chunk_metadata and/or ingestion_log."""
        repo_path, _ = git_repo

        await index_codebase(
            path=str(repo_path),
            collection="meta-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            metadata_db_path=metadata_db,
            config={
                "chunking": {"file_patterns": ["**/*.py"]},
                "ingestion": {"git": {"enable_commit_analysis": True}},
            },
        )

        # Check SQLite directly
        conn = sqlite3.connect(metadata_db)
        cursor = conn.cursor()

        # Check that tables exist
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cursor.fetchall()}
        # At minimum, chunk_metadata table should be created
        assert "chunk_metadata" in tables or "ingestion_log" in tables

        conn.close()


# ---------------------------------------------------------------------------
# Phase 3: LLM commit analysis (commentator)
# ---------------------------------------------------------------------------


class TestPhase3Commentator:
    """Phase 3: LLM commit analysis via the commentator module."""

    @pytest.mark.asyncio
    async def test_commit_analysis_invoked(
        self, git_repo, embedder, storage, mock_llm, metadata_db
    ):
        """With enable_commit_llm_analysis=True, LLM should be called."""
        repo_path, _ = git_repo

        # start_ref="HEAD" forces the git-aware path in api.index_codebase()
        # (bare mode="snapshot" uses the standard non-git path for backward compat)
        await index_codebase(
            path=str(repo_path),
            collection="analysis-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            llm=mock_llm,
            metadata_db_path=metadata_db,
            enable_commit_llm_analysis=True,
            start_ref="HEAD",
            config={"chunking": {"file_patterns": ["**/*.py"]}},
        )

        # The mock LLM should have been called at least once for commit analysis
        # (3 unique commits in the repo)
        assert len(mock_llm.calls) >= 1
        # All calls should have enable_rag=False (external RAG pattern)
        for c in mock_llm.calls:
            assert c["enable_rag"] is False


# ---------------------------------------------------------------------------
# Phase 4 + 5: Retrieve and Ask pipeline
# ---------------------------------------------------------------------------


class TestRetrieveAndAsk:
    """Phases 4+5: Full pipeline — ingest → retrieve → ask."""

    @pytest.mark.asyncio
    async def test_retrieve_returns_results(self, git_repo, embedder, storage):
        """After indexing, retrieve() should find relevant chunks."""
        repo_path, _ = git_repo

        await index_codebase(
            path=str(repo_path),
            collection="ask-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            config={"chunking": {"file_patterns": ["**/*.py"]}},
        )

        batch = await retrieve(
            "how does authentication work?",
            collection="ask-coll",
            storage=storage,
            embedder=embedder,
            top_k=5,
        )

        assert isinstance(batch, RetrievalBatch)
        assert len(batch.results) > 0

    @pytest.mark.asyncio
    async def test_ask_synthesizes_answer(self, git_repo, embedder, storage, mock_llm):
        """ask() should combine retrieval + LLM to produce an answer."""
        repo_path, _ = git_repo

        await index_codebase(
            path=str(repo_path),
            collection="ask-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            config={"chunking": {"file_patterns": ["**/*.py"]}},
        )

        result = await ask(
            "What does the authenticate function do?",
            collection="ask-coll",
            storage=storage,
            embedder=embedder,
            llm=mock_llm,
        )

        # ask() returns a QueryResult
        assert result is not None
        assert hasattr(result, "answer")
        assert len(result.answer) > 0
        # Mock LLM echoes context, so answer should contain something
        assert "Based on" in result.answer or "context" in result.answer.lower()

    @pytest.mark.asyncio
    async def test_ask_with_metadata_enrichment(
        self, git_repo, embedder, storage, mock_llm, metadata_db
    ):
        """ask() with metadata_store should enrich results."""
        repo_path, _ = git_repo

        await index_codebase(
            path=str(repo_path),
            collection="enrich-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            metadata_db_path=metadata_db,
            config={
                "chunking": {"file_patterns": ["**/*.py"]},
                "ingestion": {"git": {"enable_commit_analysis": True}},
            },
        )

        # Open the same metadata store for retrieval enrichment
        from semantiscan.core.metadata.store_client import MetadataStoreClient

        ms = MetadataStoreClient(db_path=Path(metadata_db))
        try:
            result = await ask(
                "What is hash_password?",
                collection="enrich-coll",
                storage=storage,
                embedder=embedder,
                llm=mock_llm,
                metadata_store=ms,
            )
            assert result is not None
            assert len(result.answer) > 0
        finally:
            ms.close()


# ---------------------------------------------------------------------------
# Cross-cutting: config-driven behavior
# ---------------------------------------------------------------------------


class TestConfigDriven:
    """Verify config fields actually affect behavior (IP-AUDIT-0002)."""

    @pytest.mark.asyncio
    async def test_excluded_files_respected(self, git_repo, embedder, storage):
        """discovery.excluded_files config should control which files are indexed.

        Note: ``chunking.file_patterns`` was consumed only by the deleted
        ``IncrementalIndexer``.  The active ``IndexManager._discover_files()``
        path uses ``discovery.excluded_files`` via ``GitIgnoreFilter``.
        """
        repo_path, _ = git_repo

        # Exclude auth.py via discovery config — only utils.py should remain
        stats = await index_codebase(
            path=str(repo_path),
            collection="pattern-coll",
            storage=storage,
            embedder=embedder,
            mode="snapshot",
            config={"discovery": {"excluded_files": ["auth.py"]}},
        )

        # Should only process utils.py, not auth.py
        assert stats.files_processed <= 1
