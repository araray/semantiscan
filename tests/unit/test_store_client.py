# tests/unit/test_store_client.py
"""
Unit tests for ``semantiscan.core.metadata.store_client.MetadataStoreClient``.

Covers:
  - Initialization & schema creation (3 tables, WAL mode, auto-mkdir)
  - add_metadata_batch (normal, empty, missing chunk_id, custom JSON, upsert)
  - get_metadata_batch (normal, empty, missing, custom JSON roundtrip, datetime roundtrip)
  - get_last_ingested_commit / update_last_ingested_commit (CRUD, upsert, not-found)
  - add_file_history_batch (normal, empty, invalid status/timestamp, duplicate ignore)
  - close / cleanup (double close, post-close errors)
  - Error paths (_execute_sql without connection, SQL errors)
  - Datetime adapter/converter (UTC, Z-suffix, naive fallback)

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0006
    - semantiscan/core/metadata/store_client.py
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_client(tmp_path: Path, **kwargs: Any):
    """Create a MetadataStoreClient pointing at a temp database."""
    from semantiscan.core.metadata.store_client import MetadataStoreClient

    db = tmp_path / "test_meta.db"
    return MetadataStoreClient(db_path=db, **kwargs)


def _sample_metadata(chunk_id: str = "chunk-001", **overrides: Any) -> dict[str, Any]:
    """Build a minimal chunk metadata dict."""
    base = {
        "chunk_id": chunk_id,
        "commit_hash": "abc1234",
        "author_name": "Alice",
        "author_email": "alice@example.com",
        "commit_date": datetime(2024, 6, 15, 12, 0, 0, tzinfo=UTC),
        "committer_name": "Bob",
        "committer_email": "bob@example.com",
        "committer_date": datetime(2024, 6, 15, 12, 5, 0, tzinfo=UTC),
        "commit_message": "Initial commit",
    }
    base.update(overrides)
    return base


def _sample_file_history(
    repo: str = "myrepo",
    path: str = "src/main.py",
    commit: str = "abc1234",
    status: str = "A",
) -> dict[str, Any]:
    """Build a minimal file history entry."""
    return {
        "repo_name": repo,
        "file_path": path,
        "commit_hash": commit,
        "status": status,
        "timestamp": datetime(2024, 6, 15, 12, 0, 0, tzinfo=UTC),
    }


# =========================================================================
# Initialization & Schema
# =========================================================================


class TestMetadataStoreInit:
    """Verify database and schema setup."""

    def test_creates_database_file(self, tmp_path: Path):
        """Init creates the SQLite file on disk."""
        client = _make_client(tmp_path)
        assert client.db_path.exists()
        client.close()

    def test_creates_parent_directory(self, tmp_path: Path):
        """Init creates intermediate directories if needed."""
        from semantiscan.core.metadata.store_client import MetadataStoreClient

        nested = tmp_path / "deep" / "nested" / "dir" / "meta.db"
        client = MetadataStoreClient(db_path=nested)
        assert nested.parent.exists()
        assert nested.exists()
        client.close()

    def test_creates_three_tables(self, tmp_path: Path):
        """All three tables exist after init."""
        client = _make_client(tmp_path)
        cursor = client.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        )
        tables = sorted(r["name"] for r in cursor.fetchall())
        assert "chunk_metadata" in tables
        assert "file_history" in tables
        assert "ingestion_log" in tables
        client.close()

    def test_wal_mode_enabled(self, tmp_path: Path):
        """WAL journal mode is activated for concurrency."""
        client = _make_client(tmp_path)
        cursor = client.conn.execute("PRAGMA journal_mode;")
        mode = cursor.fetchone()[0]
        assert mode == "wal"
        client.close()

    def test_custom_table_names(self, tmp_path: Path):
        """Custom table names are respected."""
        client = _make_client(
            tmp_path,
            chunk_table_name="my_chunks",
            log_table_name="my_log",
            file_history_table_name="my_history",
        )
        cursor = client.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        )
        tables = sorted(r["name"] for r in cursor.fetchall())
        assert "my_chunks" in tables
        assert "my_log" in tables
        assert "my_history" in tables
        client.close()

    def test_init_failure_raises_connection_error(self, tmp_path: Path):
        """ConnectionError raised when init cannot complete."""
        from semantiscan.core.metadata.store_client import MetadataStoreClient

        # Point to a read-only path to force a failure
        bad_path = Path("/proc/0/nonexistent/meta.db")
        with pytest.raises(ConnectionError, match="Failed to initialize"):
            MetadataStoreClient(db_path=bad_path)

    def test_idempotent_table_creation(self, tmp_path: Path):
        """Creating client twice on same DB doesn't error (IF NOT EXISTS)."""
        c1 = _make_client(tmp_path)
        c1.close()
        # Second client on same DB should succeed
        c2 = _make_client(tmp_path)
        assert c2.conn is not None
        c2.close()


# =========================================================================
# add_metadata_batch
# =========================================================================


class TestAddMetadataBatch:
    """Test batch metadata insertion."""

    def test_insert_single_record(self, tmp_path: Path):
        """Single record inserted and retrievable."""
        client = _make_client(tmp_path)
        client.add_metadata_batch([_sample_metadata()])

        result = client.get_metadata_batch(["chunk-001"])
        assert "chunk-001" in result
        assert result["chunk-001"]["author_name"] == "Alice"
        client.close()

    def test_insert_multiple_records(self, tmp_path: Path):
        """Multiple records inserted in one call."""
        client = _make_client(tmp_path)
        batch = [_sample_metadata(f"c-{i}") for i in range(5)]
        client.add_metadata_batch(batch)

        result = client.get_metadata_batch([f"c-{i}" for i in range(5)])
        assert len(result) == 5
        client.close()

    def test_empty_batch_is_noop(self, tmp_path: Path):
        """Empty list doesn't error."""
        client = _make_client(tmp_path)
        client.add_metadata_batch([])  # Should not raise
        client.close()

    def test_missing_chunk_id_skipped(self, tmp_path: Path):
        """Records without chunk_id are silently skipped."""
        client = _make_client(tmp_path)
        client.add_metadata_batch(
            [
                _sample_metadata("good-id"),
                {"author_name": "No ID here"},  # Missing chunk_id
            ]
        )

        result = client.get_metadata_batch(["good-id"])
        assert len(result) == 1
        client.close()

    def test_upsert_on_duplicate_chunk_id(self, tmp_path: Path):
        """INSERT OR REPLACE updates existing records."""
        client = _make_client(tmp_path)

        # Insert original
        client.add_metadata_batch([_sample_metadata("c-1", author_name="Alice")])
        # Upsert with new author
        client.add_metadata_batch([_sample_metadata("c-1", author_name="Updated")])

        result = client.get_metadata_batch(["c-1"])
        assert result["c-1"]["author_name"] == "Updated"
        client.close()

    def test_custom_metadata_stored_as_json(self, tmp_path: Path):
        """Extra fields beyond the schema are serialized into custom_metadata."""
        client = _make_client(tmp_path)
        meta = _sample_metadata("c-custom", language="python", complexity=42)
        client.add_metadata_batch([meta])

        result = client.get_metadata_batch(["c-custom"])
        # Custom fields should be deserialized back
        assert result["c-custom"]["language"] == "python"
        assert result["c-custom"]["complexity"] == 42
        client.close()

    def test_none_fields_stored_as_null(self, tmp_path: Path):
        """None values are stored as SQL NULL and retrieved as None."""
        client = _make_client(tmp_path)
        meta = _sample_metadata("c-null", author_email=None, commit_date=None)
        client.add_metadata_batch([meta])

        result = client.get_metadata_batch(["c-null"])
        assert result["c-null"]["author_email"] is None
        assert result["c-null"]["commit_date"] is None
        client.close()

    def test_no_connection_logs_error(self, tmp_path: Path):
        """Graceful handling when connection is None."""
        client = _make_client(tmp_path)
        client.conn = None  # Simulate lost connection
        # Should not raise, just log error
        client.add_metadata_batch([_sample_metadata()])
        client.close()


# =========================================================================
# get_metadata_batch
# =========================================================================


class TestGetMetadataBatch:
    """Test batch metadata retrieval."""

    def test_retrieve_existing(self, tmp_path: Path):
        """Normal retrieval returns correct data."""
        client = _make_client(tmp_path)
        client.add_metadata_batch([_sample_metadata("c-1")])

        result = client.get_metadata_batch(["c-1"])
        assert "c-1" in result
        assert result["c-1"]["commit_hash"] == "abc1234"
        client.close()

    def test_empty_ids_returns_empty(self, tmp_path: Path):
        """Empty ID list returns empty dict without DB call."""
        client = _make_client(tmp_path)
        assert client.get_metadata_batch([]) == {}
        client.close()

    def test_missing_ids_not_in_result(self, tmp_path: Path):
        """IDs not in database are simply absent from result."""
        client = _make_client(tmp_path)
        client.add_metadata_batch([_sample_metadata("c-1")])

        result = client.get_metadata_batch(["c-1", "c-missing"])
        assert "c-1" in result
        assert "c-missing" not in result
        client.close()

    def test_datetime_roundtrip(self, tmp_path: Path):
        """Datetime objects survive the SQLite write/read cycle."""
        client = _make_client(tmp_path)
        original_date = datetime(2024, 3, 15, 10, 30, 0, tzinfo=UTC)
        client.add_metadata_batch([_sample_metadata("c-dt", commit_date=original_date)])

        result = client.get_metadata_batch(["c-dt"])
        retrieved_date = result["c-dt"]["commit_date"]
        assert isinstance(retrieved_date, datetime)
        assert retrieved_date == original_date
        client.close()

    def test_custom_metadata_json_roundtrip(self, tmp_path: Path):
        """Custom metadata survives JSON serialization/deserialization."""
        client = _make_client(tmp_path)
        meta = _sample_metadata("c-json", tags=["python", "ml"], score=0.95)
        client.add_metadata_batch([meta])

        result = client.get_metadata_batch(["c-json"])
        assert result["c-json"]["tags"] == ["python", "ml"]
        assert result["c-json"]["score"] == 0.95
        client.close()

    def test_no_connection_returns_empty(self, tmp_path: Path):
        """Graceful handling when connection is None."""
        client = _make_client(tmp_path)
        client.conn = None
        assert client.get_metadata_batch(["c-1"]) == {}
        client.close()


# =========================================================================
# Ingestion Log (get/update last ingested commit)
# =========================================================================


class TestIngestionLog:
    """Test ingestion progress tracking."""

    def test_update_and_get(self, tmp_path: Path):
        """Basic set/get cycle for ingestion log."""
        client = _make_client(tmp_path)
        client.update_last_ingested_commit("myrepo", "main", "abc1234")

        result = client.get_last_ingested_commit("myrepo", "main")
        assert result == "abc1234"
        client.close()

    def test_not_found_returns_none(self, tmp_path: Path):
        """Missing repo/branch returns None."""
        client = _make_client(tmp_path)
        assert client.get_last_ingested_commit("norepo", "nobranch") is None
        client.close()

    def test_upsert_updates_existing(self, tmp_path: Path):
        """Second update for same repo/branch replaces the record."""
        client = _make_client(tmp_path)
        client.update_last_ingested_commit("repo", "main", "old_hash")
        client.update_last_ingested_commit("repo", "main", "new_hash")

        result = client.get_last_ingested_commit("repo", "main")
        assert result == "new_hash"
        client.close()

    def test_different_branches_independent(self, tmp_path: Path):
        """Each repo/branch pair tracks independently."""
        client = _make_client(tmp_path)
        client.update_last_ingested_commit("repo", "main", "hash_main")
        client.update_last_ingested_commit("repo", "develop", "hash_dev")

        assert client.get_last_ingested_commit("repo", "main") == "hash_main"
        assert client.get_last_ingested_commit("repo", "develop") == "hash_dev"
        client.close()

    def test_no_connection_get_returns_none(self, tmp_path: Path):
        """Graceful handling when connection is None (get)."""
        client = _make_client(tmp_path)
        client.conn = None
        assert client.get_last_ingested_commit("repo", "main") is None
        client.close()

    def test_no_connection_update_is_noop(self, tmp_path: Path):
        """Graceful handling when connection is None (update)."""
        client = _make_client(tmp_path)
        client.conn = None
        # Should not raise
        client.update_last_ingested_commit("repo", "main", "abc")
        client.close()


# =========================================================================
# add_file_history_batch
# =========================================================================


class TestAddFileHistoryBatch:
    """Test file change history recording."""

    def test_insert_single_entry(self, tmp_path: Path):
        """Single file history entry inserted."""
        client = _make_client(tmp_path)
        client.add_file_history_batch([_sample_file_history()])

        # Verify via raw SQL
        cursor = client.conn.execute(
            f'SELECT * FROM "{client.file_history_table_name}" '
            "WHERE repo_name = ? AND file_path = ?;",
            ("myrepo", "src/main.py"),
        )
        rows = cursor.fetchall()
        assert len(rows) == 1
        assert rows[0]["status"] == "A"
        client.close()

    def test_insert_multiple_entries(self, tmp_path: Path):
        """Multiple file history entries in one batch."""
        client = _make_client(tmp_path)
        entries = [
            _sample_file_history(path="a.py", status="A"),
            _sample_file_history(path="b.py", status="M"),
            _sample_file_history(path="c.py", status="D"),
        ]
        client.add_file_history_batch(entries)

        cursor = client.conn.execute(
            f'SELECT COUNT(*) as cnt FROM "{client.file_history_table_name}";'
        )
        assert cursor.fetchone()["cnt"] == 3
        client.close()

    def test_empty_batch_is_noop(self, tmp_path: Path):
        """Empty list doesn't error."""
        client = _make_client(tmp_path)
        client.add_file_history_batch([])
        client.close()

    def test_invalid_status_skipped(self, tmp_path: Path):
        """Entries with invalid status codes are skipped."""
        client = _make_client(tmp_path)
        entries = [
            _sample_file_history(path="good.py", status="A"),
            _sample_file_history(path="bad.py", status="X"),  # Invalid
        ]
        client.add_file_history_batch(entries)

        cursor = client.conn.execute(
            f'SELECT COUNT(*) as cnt FROM "{client.file_history_table_name}";'
        )
        assert cursor.fetchone()["cnt"] == 1
        client.close()

    def test_all_valid_statuses_accepted(self, tmp_path: Path):
        """All 5 valid status codes (A, M, D, R, T) are accepted."""
        client = _make_client(tmp_path)
        entries = [
            _sample_file_history(path=f"{s}.py", status=s, commit=f"hash_{s}")
            for s in ("A", "M", "D", "R", "T")
        ]
        client.add_file_history_batch(entries)

        cursor = client.conn.execute(
            f'SELECT COUNT(*) as cnt FROM "{client.file_history_table_name}";'
        )
        assert cursor.fetchone()["cnt"] == 5
        client.close()

    def test_invalid_timestamp_type_skipped(self, tmp_path: Path):
        """Entries with non-datetime timestamp are skipped."""
        client = _make_client(tmp_path)
        bad_entry = _sample_file_history()
        bad_entry["timestamp"] = "not-a-datetime"  # String instead of datetime
        good_entry = _sample_file_history(path="good.py")

        client.add_file_history_batch([bad_entry, good_entry])

        cursor = client.conn.execute(
            f'SELECT COUNT(*) as cnt FROM "{client.file_history_table_name}";'
        )
        assert cursor.fetchone()["cnt"] == 1
        client.close()

    def test_missing_required_key_skipped(self, tmp_path: Path):
        """Entries missing required keys are skipped."""
        client = _make_client(tmp_path)
        incomplete = {
            "repo_name": "myrepo",
            "file_path": "a.py",
        }  # Missing commit_hash, status, timestamp
        good = _sample_file_history(path="good.py")

        client.add_file_history_batch([incomplete, good])

        cursor = client.conn.execute(
            f'SELECT COUNT(*) as cnt FROM "{client.file_history_table_name}";'
        )
        assert cursor.fetchone()["cnt"] == 1
        client.close()

    def test_duplicate_primary_key_ignored(self, tmp_path: Path):
        """INSERT OR IGNORE skips duplicate (repo, file, commit) combos."""
        client = _make_client(tmp_path)
        entry = _sample_file_history()

        client.add_file_history_batch([entry])
        client.add_file_history_batch([entry])  # Duplicate

        cursor = client.conn.execute(
            f'SELECT COUNT(*) as cnt FROM "{client.file_history_table_name}";'
        )
        assert cursor.fetchone()["cnt"] == 1
        client.close()

    def test_no_connection_is_noop(self, tmp_path: Path):
        """Graceful handling when connection is None."""
        client = _make_client(tmp_path)
        client.conn = None
        client.add_file_history_batch([_sample_file_history()])
        client.close()


# =========================================================================
# Close / Cleanup
# =========================================================================


class TestCloseAndCleanup:
    """Test connection lifecycle management."""

    def test_close_sets_conn_to_none(self, tmp_path: Path):
        """close() nullifies the connection."""
        client = _make_client(tmp_path)
        assert client.conn is not None
        client.close()
        assert client.conn is None

    def test_double_close_safe(self, tmp_path: Path):
        """Calling close() twice doesn't raise."""
        client = _make_client(tmp_path)
        client.close()
        client.close()  # Should not raise

    def test_operations_after_close_graceful(self, tmp_path: Path):
        """Operations after close don't crash (graceful degradation)."""
        client = _make_client(tmp_path)
        client.close()

        # These should return empty/None, not raise
        assert client.get_metadata_batch(["c-1"]) == {}
        assert client.get_last_ingested_commit("repo", "main") is None


# =========================================================================
# _execute_sql error paths
# =========================================================================


class TestExecuteSqlErrors:
    """Test SQL execution error handling."""

    def test_no_connection_raises_connection_error(self, tmp_path: Path):
        """_execute_sql raises ConnectionError when conn is None."""
        client = _make_client(tmp_path)
        client.conn = None

        with pytest.raises(ConnectionError, match="not available"):
            client._execute_sql("SELECT 1;")

    def test_invalid_sql_raises_sqlite_error(self, tmp_path: Path):
        """Invalid SQL raises sqlite3.Error."""
        client = _make_client(tmp_path)

        with pytest.raises(sqlite3.Error):
            client._execute_sql("INVALID SQL STATEMENT;")
        client.close()

    def test_valid_sql_returns_cursor(self, tmp_path: Path):
        """Valid SQL returns a cursor object."""
        client = _make_client(tmp_path)
        cursor = client._execute_sql("SELECT 1 AS val;")
        assert cursor is not None
        row = cursor.fetchone()
        assert row["val"] == 1
        client.close()


# =========================================================================
# Datetime adapter/converter
# =========================================================================


class TestDatetimeHandling:
    """Test the custom SQLite datetime adapter and converter."""

    def test_adapt_datetime_iso_utc(self):
        """UTC datetime serializes with timezone offset."""
        from semantiscan.core.metadata.store_client import adapt_datetime_iso

        dt = datetime(2024, 1, 15, 10, 30, 0, tzinfo=UTC)
        result = adapt_datetime_iso(dt)
        assert "+00:00" in result
        assert "2024-01-15" in result

    def test_adapt_datetime_iso_naive_assumes_utc(self):
        """Naive datetime gets UTC attached."""
        from semantiscan.core.metadata.store_client import adapt_datetime_iso

        dt = datetime(2024, 1, 15, 10, 30, 0)
        result = adapt_datetime_iso(dt)
        assert "+00:00" in result

    def test_convert_datetime_iso_standard(self):
        """Standard ISO format parsed correctly."""
        from semantiscan.core.metadata.store_client import convert_datetime_iso

        raw = b"2024-01-15T10:30:00+00:00"
        result = convert_datetime_iso(raw)
        assert isinstance(result, datetime)
        assert result.year == 2024
        assert result.month == 1

    def test_convert_datetime_iso_z_suffix(self):
        """Z-suffix UTC format parsed correctly."""
        from semantiscan.core.metadata.store_client import convert_datetime_iso

        raw = b"2024-01-15T10:30:00Z"
        result = convert_datetime_iso(raw)
        assert isinstance(result, datetime)

    def test_convert_datetime_invalid_raises(self):
        """Completely invalid string raises ValueError."""
        from semantiscan.core.metadata.store_client import convert_datetime_iso

        with pytest.raises(ValueError, match="Could not parse timestamp"):
            convert_datetime_iso(b"not-a-date")


# =========================================================================
# File history table indices
# =========================================================================


class TestFileHistoryIndices:
    """Verify indices are created for performance."""

    def test_indices_exist(self, tmp_path: Path):
        """File history table has expected indices."""
        client = _make_client(tmp_path)
        cursor = client.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name = ? ORDER BY name;",
            (client.file_history_table_name,),
        )
        index_names = [r["name"] for r in cursor.fetchall()]
        # Should have at least the two explicitly created indices
        assert any("repo_file" in name for name in index_names)
        assert any("commit" in name for name in index_names)
        client.close()


# =========================================================================
# Large batch / stress
# =========================================================================


class TestLargeBatch:
    """Verify batch operations work at scale."""

    def test_large_metadata_batch(self, tmp_path: Path):
        """100 records inserted and retrievable in a single batch."""
        client = _make_client(tmp_path)
        batch = [_sample_metadata(f"chunk-{i:04d}") for i in range(100)]
        client.add_metadata_batch(batch)

        ids = [f"chunk-{i:04d}" for i in range(100)]
        result = client.get_metadata_batch(ids)
        assert len(result) == 100
        client.close()

    def test_large_file_history_batch(self, tmp_path: Path):
        """100 file history entries in a single batch."""
        client = _make_client(tmp_path)
        entries = [
            _sample_file_history(path=f"file_{i}.py", status="M", commit=f"hash_{i}")
            for i in range(100)
        ]
        client.add_file_history_batch(entries)

        cursor = client.conn.execute(
            f'SELECT COUNT(*) as cnt FROM "{client.file_history_table_name}";'
        )
        assert cursor.fetchone()["cnt"] == 100
        client.close()
