# tests/core/git/test_state.py
"""Tests for ingestion state tracking."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from semantiscan.core.git.state import (
    IngestionRecord,
    IngestionState,
    StateStore,
    create_ingestion_record,
)


class TestIngestionRecord:
    """Tests for IngestionRecord dataclass."""

    def test_basic_creation(self):
        """Test creating a basic record."""
        now = datetime.now(tz=timezone.utc)
        record = IngestionRecord(
            commit_sha="abc123",
            ingested_at=now,
            files_processed=10,
            chunks_created=50,
        )

        assert record.commit_sha == "abc123"
        assert record.files_processed == 10
        assert record.chunks_created == 50
        assert record.mode == "snapshot"  # default
        assert record.errors == []

    def test_to_dict(self):
        """Test serialization to dictionary."""
        now = datetime.now(tz=timezone.utc)
        record = IngestionRecord(
            commit_sha="def456",
            ingested_at=now,
            files_processed=5,
            chunks_created=20,
            mode="incremental",
            duration_seconds=15.5,
            errors=["error1"],
        )

        d = record.to_dict()

        assert d["commit_sha"] == "def456"
        assert d["files_processed"] == 5
        assert d["mode"] == "incremental"
        assert d["duration_seconds"] == 15.5
        assert d["errors"] == ["error1"]
        assert "ingested_at" in d

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "commit_sha": "fromdict",
            "ingested_at": "2025-01-15T10:00:00+00:00",
            "files_processed": 100,
            "chunks_created": 500,
            "mode": "historical",
            "duration_seconds": 120.0,
            "errors": ["e1", "e2"],
        }

        record = IngestionRecord.from_dict(data)

        assert record.commit_sha == "fromdict"
        assert record.files_processed == 100
        assert record.mode == "historical"
        assert len(record.errors) == 2
        assert isinstance(record.ingested_at, datetime)


class TestIngestionState:
    """Tests for IngestionState dataclass."""

    @pytest.fixture
    def sample_state(self):
        """Create a sample state for testing."""
        return IngestionState(
            repo_path="/test/repo",
            repo_name="test-repo",
            collection_name="test_collection",
        )

    def test_basic_creation(self, sample_state):
        """Test basic state creation."""
        assert sample_state.repo_path == "/test/repo"
        assert sample_state.repo_name == "test-repo"
        assert sample_state.last_commit_sha is None
        assert sample_state.total_files_indexed == 0
        assert sample_state.version == 1

    def test_has_previous_ingestion_false(self, sample_state):
        """Test has_previous_ingestion when no previous ingestion."""
        assert sample_state.has_previous_ingestion is False

    def test_has_previous_ingestion_true(self, sample_state):
        """Test has_previous_ingestion after adding record."""
        record = IngestionRecord(
            commit_sha="first123",
            ingested_at=datetime.now(tz=timezone.utc),
            files_processed=10,
            chunks_created=50,
        )
        sample_state.add_ingestion_record(record)

        assert sample_state.has_previous_ingestion is True

    def test_add_ingestion_record(self, sample_state):
        """Test adding an ingestion record."""
        now = datetime.now(tz=timezone.utc)
        record = IngestionRecord(
            commit_sha="added123",
            ingested_at=now,
            files_processed=15,
            chunks_created=75,
        )

        sample_state.add_ingestion_record(record)

        assert sample_state.last_commit_sha == "added123"
        assert sample_state.last_ingestion_at == now
        assert sample_state.total_files_indexed == 15
        assert sample_state.total_chunks_indexed == 75
        assert len(sample_state.ingestion_history) == 1

    def test_add_multiple_records(self, sample_state):
        """Test adding multiple ingestion records."""
        for i in range(5):
            record = IngestionRecord(
                commit_sha=f"commit{i}",
                ingested_at=datetime.now(tz=timezone.utc),
                files_processed=10,
                chunks_created=50,
            )
            sample_state.add_ingestion_record(record)

        assert sample_state.last_commit_sha == "commit4"
        assert sample_state.total_files_indexed == 50
        assert len(sample_state.ingestion_history) == 5

    def test_history_limit(self, sample_state):
        """Test that history is limited to 100 records."""
        for i in range(150):
            record = IngestionRecord(
                commit_sha=f"commit{i}",
                ingested_at=datetime.now(tz=timezone.utc),
                files_processed=1,
                chunks_created=5,
            )
            sample_state.add_ingestion_record(record)

        assert len(sample_state.ingestion_history) == 100
        # Should keep the most recent ones
        assert sample_state.ingestion_history[0].commit_sha == "commit50"
        assert sample_state.ingestion_history[-1].commit_sha == "commit149"

    def test_last_record(self, sample_state):
        """Test last_record property."""
        assert sample_state.last_record is None

        record = IngestionRecord(
            commit_sha="last123",
            ingested_at=datetime.now(tz=timezone.utc),
            files_processed=5,
            chunks_created=25,
        )
        sample_state.add_ingestion_record(record)

        assert sample_state.last_record is not None
        assert sample_state.last_record.commit_sha == "last123"

    def test_to_dict(self, sample_state):
        """Test serialization to dictionary."""
        record = IngestionRecord(
            commit_sha="dict123",
            ingested_at=datetime.now(tz=timezone.utc),
            files_processed=20,
            chunks_created=100,
        )
        sample_state.add_ingestion_record(record)

        d = sample_state.to_dict()

        assert d["repo_path"] == "/test/repo"
        assert d["repo_name"] == "test-repo"
        assert d["last_commit_sha"] == "dict123"
        assert d["total_files_indexed"] == 20
        assert len(d["ingestion_history"]) == 1
        assert d["version"] == 1

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "repo_path": "/from/dict",
            "repo_name": "dict-repo",
            "last_commit_sha": "fromd123",
            "last_ingestion_at": "2025-01-15T10:00:00+00:00",
            "total_files_indexed": 500,
            "total_chunks_indexed": 2500,
            "ingestion_history": [
                {
                    "commit_sha": "hist1",
                    "ingested_at": "2025-01-15T09:00:00+00:00",
                    "files_processed": 500,
                    "chunks_created": 2500,
                    "mode": "snapshot",
                    "duration_seconds": 60.0,
                    "errors": [],
                }
            ],
            "collection_name": "dict_coll",
            "created_at": "2025-01-01T00:00:00+00:00",
            "version": 1,
        }

        state = IngestionState.from_dict(data)

        assert state.repo_path == "/from/dict"
        assert state.repo_name == "dict-repo"
        assert state.last_commit_sha == "fromd123"
        assert state.total_files_indexed == 500
        assert len(state.ingestion_history) == 1
        assert isinstance(state.last_ingestion_at, datetime)


class TestStateStore:
    """Tests for StateStore class."""

    @pytest.fixture
    def store(self, tmp_path):
        """Create a state store with temporary directory."""
        return StateStore(state_dir=str(tmp_path))

    def test_init_creates_directory(self, tmp_path):
        """Test that init creates state directory."""
        state_dir = tmp_path / "new_state_dir"
        assert not state_dir.exists()

        store = StateStore(state_dir=str(state_dir))

        assert state_dir.exists()

    def test_save_and_load_state(self, store):
        """Test saving and loading state."""
        state = IngestionState(
            repo_path="/save/load/repo",
            repo_name="saveload-repo",
            collection_name="test",
        )

        record = IngestionRecord(
            commit_sha="save123",
            ingested_at=datetime.now(tz=timezone.utc),
            files_processed=25,
            chunks_created=125,
        )
        state.add_ingestion_record(record)

        # Save
        success = store.save_state(state)
        assert success is True

        # Load
        loaded = store.load_state("/save/load/repo")

        assert loaded is not None
        assert loaded.repo_path == "/save/load/repo"
        assert loaded.last_commit_sha == "save123"
        assert loaded.total_files_indexed == 25

    def test_load_nonexistent(self, store):
        """Test loading non-existent state returns None."""
        result = store.load_state("/nonexistent/repo")
        assert result is None

    def test_delete_state(self, store):
        """Test deleting state."""
        state = IngestionState(
            repo_path="/delete/repo",
            repo_name="delete-repo",
        )
        store.save_state(state)

        # Verify it exists
        assert store.load_state("/delete/repo") is not None

        # Delete
        success = store.delete_state("/delete/repo")
        assert success is True

        # Verify it's gone
        assert store.load_state("/delete/repo") is None

    def test_delete_nonexistent(self, store):
        """Test deleting non-existent state returns True."""
        success = store.delete_state("/nonexistent/repo")
        assert success is True

    def test_list_states(self, store):
        """Test listing all states."""
        # Add multiple states
        for i in range(3):
            state = IngestionState(
                repo_path=f"/list/repo{i}",
                repo_name=f"list-repo-{i}",
            )
            store.save_state(state)

        states = store.list_states()

        assert len(states) == 3

    def test_get_or_create_state_new(self, store):
        """Test get_or_create creates new state."""
        state = store.get_or_create_state(
            "/new/repo",
            repo_name="new-repo",
            collection_name="new_coll",
        )

        assert state is not None
        assert state.repo_path == "/new/repo"
        assert state.repo_name == "new-repo"
        assert state.collection_name == "new_coll"
        assert not state.has_previous_ingestion

    def test_get_or_create_state_existing(self, store):
        """Test get_or_create returns existing state."""
        # Create and save first
        existing = IngestionState(
            repo_path="/existing/repo",
            repo_name="existing-repo",
        )
        record = IngestionRecord(
            commit_sha="existing123",
            ingested_at=datetime.now(tz=timezone.utc),
            files_processed=100,
            chunks_created=500,
        )
        existing.add_ingestion_record(record)
        store.save_state(existing)

        # Get or create should return existing
        state = store.get_or_create_state("/existing/repo")

        assert state.last_commit_sha == "existing123"
        assert state.total_files_indexed == 100


class TestCreateIngestionRecord:
    """Tests for create_ingestion_record helper function."""

    def test_creates_record(self):
        """Test helper function creates a valid record."""
        record = create_ingestion_record(
            commit_sha="helper123",
            files_processed=50,
            chunks_created=250,
            mode="incremental",
            duration_seconds=30.0,
            errors=["warning: something"],
        )

        assert record.commit_sha == "helper123"
        assert record.files_processed == 50
        assert record.chunks_created == 250
        assert record.mode == "incremental"
        assert record.duration_seconds == 30.0
        assert record.errors == ["warning: something"]
        assert isinstance(record.ingested_at, datetime)

    def test_defaults(self):
        """Test helper function with defaults."""
        record = create_ingestion_record(
            commit_sha="default123",
            files_processed=10,
            chunks_created=50,
            mode="snapshot",
            duration_seconds=5.0,
        )

        assert record.errors == []
