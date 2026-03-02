# tests/unit/test_v1_to_v2_migration.py
"""
Legacy Data Migration Tests — Phase 7B (P7B-05).

Verifies that legacy v0 metadata (chunk_metadata, ingestion_log,
file_history tables) is correctly migrated to MetaStore v2 entities
and facts.

References:
    - Spec §65.2: Data migration scripts
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
from pathlib import Path

import pytest
import pytest_asyncio

from semantiscan.metastore.sqlite_store import SqliteMetaStore

# =============================================================================
# HELPERS
# =============================================================================


def _create_legacy_db(db_path: str | Path) -> None:
    """Create a legacy v0 database with sample data."""
    conn = sqlite3.connect(str(db_path))
    try:
        # chunk_metadata table
        conn.execute("""
            CREATE TABLE chunk_metadata (
                chunk_id TEXT PRIMARY KEY,
                commit_hash TEXT,
                author_name TEXT,
                author_email TEXT,
                commit_date TEXT,
                committer_name TEXT,
                committer_email TEXT,
                committer_date TEXT,
                commit_message TEXT,
                custom_metadata TEXT
            )
        """)
        conn.execute("""
            INSERT INTO chunk_metadata VALUES
            ('chunk-001', 'abc123', 'Alice', 'alice@example.com',
             '2024-01-15T10:00:00', 'Alice', 'alice@example.com',
             '2024-01-15T10:00:00', 'Initial commit',
             '{"file_path": "src/main.py", "language": "python"}')
        """)
        conn.execute("""
            INSERT INTO chunk_metadata VALUES
            ('chunk-002', 'def456', 'Bob', 'bob@example.com',
             '2024-01-16T11:00:00', 'Bob', 'bob@example.com',
             '2024-01-16T11:00:00', 'Add auth module',
             '{"file_path": "src/auth.py", "language": "python"}')
        """)

        # ingestion_log table
        conn.execute("""
            CREATE TABLE ingestion_log (
                repo_name TEXT NOT NULL,
                branch_name TEXT NOT NULL,
                last_ingested_commit_hash TEXT NOT NULL,
                last_ingested_timestamp TEXT NOT NULL,
                PRIMARY KEY (repo_name, branch_name)
            )
        """)
        conn.execute("""
            INSERT INTO ingestion_log VALUES
            ('my-project', 'main', 'def456', '2024-01-16T11:00:00')
        """)

        # file_history table
        conn.execute("""
            CREATE TABLE file_history (
                repo_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                commit_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                PRIMARY KEY (repo_name, file_path, commit_hash)
            )
        """)
        conn.execute("""
            INSERT INTO file_history VALUES
            ('my-project', 'src/main.py', 'abc123', 'A', '2024-01-15T10:00:00')
        """)
        conn.execute("""
            INSERT INTO file_history VALUES
            ('my-project', 'src/auth.py', 'def456', 'A', '2024-01-16T11:00:00')
        """)
        conn.execute("""
            INSERT INTO file_history VALUES
            ('my-project', 'src/main.py', 'def456', 'M', '2024-01-16T11:00:00')
        """)

        conn.commit()
    finally:
        conn.close()


# =============================================================================
# FIXTURES
# =============================================================================


@pytest_asyncio.fixture
async def meta_store():
    """In-memory v2 MetaStore."""
    store = SqliteMetaStore(":memory:")
    await store.ensure_schema()
    yield store
    await store.close()


@pytest.fixture
def legacy_db(tmp_path):
    """Create a populated legacy database."""
    db_path = tmp_path / "legacy_metadata.db"
    _create_legacy_db(db_path)
    return db_path


# =============================================================================
# TESTS
# =============================================================================


class TestV1ToV2Migration:
    """Test legacy data migration."""

    @pytest.mark.asyncio
    async def test_dry_run_counts(self, meta_store, legacy_db):
        """Dry run reports correct record counts without writing."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        stats = await migrate_v1_to_v2(legacy_db, meta_store, dry_run=True)

        assert stats["chunks_migrated"] == 2
        assert stats["repos_migrated"] == 1
        assert stats["files_migrated"] == 3
        assert stats["total_migrated"] == 6

        # Verify nothing was actually written
        db_stats = await meta_store.get_stats()
        assert db_stats["entity_count"] == 0

    @pytest.mark.asyncio
    async def test_full_migration(self, meta_store, legacy_db):
        """Full migration creates entities and facts."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        stats = await migrate_v1_to_v2(legacy_db, meta_store)

        assert stats["chunks_migrated"] == 2
        assert stats["repos_migrated"] == 1
        assert stats["files_migrated"] == 3
        assert stats["total_migrated"] == 6
        assert stats["run_id"] is not None
        assert len(stats["errors"]) == 0

    @pytest.mark.asyncio
    async def test_chunk_entities_created(self, meta_store, legacy_db):
        """Chunk records create chunk entities."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        await migrate_v1_to_v2(legacy_db, meta_store)

        entities = await meta_store.search_entities(entity_type="chunk")
        assert len(entities) == 2

        # Check natural keys
        keys = {e["natural_key"] for e in entities}
        assert "chunk://legacy/chunk-001" in keys
        assert "chunk://legacy/chunk-002" in keys

    @pytest.mark.asyncio
    async def test_chunk_facts_created(self, meta_store, legacy_db):
        """Chunk migration creates facts from legacy columns."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        await migrate_v1_to_v2(legacy_db, meta_store)

        entity = await meta_store.get_entity_by_key("chunk://legacy/chunk-001")
        assert entity is not None

        facts = await meta_store.get_facts(entity["entity_id"])
        fact_keys = {f["key"] for f in facts}
        assert "legacy.commit_hash" in fact_keys
        assert "legacy.author_name" in fact_keys

        # Check fact values
        commit_fact = next(f for f in facts if f["key"] == "legacy.commit_hash")
        assert commit_fact["value_json"] == "abc123"

    @pytest.mark.asyncio
    async def test_custom_metadata_expanded(self, meta_store, legacy_db):
        """custom_metadata JSON is expanded into individual facts."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        await migrate_v1_to_v2(legacy_db, meta_store)

        entity = await meta_store.get_entity_by_key("chunk://legacy/chunk-001")
        facts = await meta_store.get_facts(entity["entity_id"])
        fact_keys = {f["key"] for f in facts}
        assert "legacy.custom.file_path" in fact_keys
        assert "legacy.custom.language" in fact_keys

    @pytest.mark.asyncio
    async def test_repo_entity_created(self, meta_store, legacy_db):
        """Ingestion log creates repo entities."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        await migrate_v1_to_v2(legacy_db, meta_store)

        entity = await meta_store.get_entity_by_key("repo://legacy/my-project")
        assert entity is not None
        assert entity["entity_type"] == "repo"

    @pytest.mark.asyncio
    async def test_file_entities_created(self, meta_store, legacy_db):
        """File history creates file entities."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        await migrate_v1_to_v2(legacy_db, meta_store)

        entities = await meta_store.search_entities(entity_type="file")
        assert len(entities) == 2  # Two distinct files

    @pytest.mark.asyncio
    async def test_idempotent(self, meta_store, legacy_db):
        """Re-running migration does not create duplicates."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        await migrate_v1_to_v2(legacy_db, meta_store)
        first_count = (await meta_store.get_stats())["entity_count"]

        await migrate_v1_to_v2(legacy_db, meta_store)
        second_count = (await meta_store.get_stats())["entity_count"]

        assert second_count == first_count

    @pytest.mark.asyncio
    async def test_all_facts_namespace_legacy(self, meta_store, legacy_db):
        """All migrated facts use the 'legacy' namespace."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        await migrate_v1_to_v2(legacy_db, meta_store)

        entity = await meta_store.get_entity_by_key("chunk://legacy/chunk-001")
        facts = await meta_store.get_facts(entity["entity_id"])
        for f in facts:
            assert f["namespace"] == "legacy"

    @pytest.mark.asyncio
    async def test_missing_db_raises(self, meta_store):
        """Non-existent legacy DB raises FileNotFoundError."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        with pytest.raises(FileNotFoundError):
            await migrate_v1_to_v2("/nonexistent/path.db", meta_store)

    @pytest.mark.asyncio
    async def test_empty_legacy_db(self, meta_store, tmp_path):
        """Empty legacy DB with no tables → nothing to migrate."""
        from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

        empty_db = tmp_path / "empty.db"
        conn = sqlite3.connect(str(empty_db))
        conn.close()

        stats = await migrate_v1_to_v2(empty_db, meta_store)
        assert stats["total_migrated"] == 0
