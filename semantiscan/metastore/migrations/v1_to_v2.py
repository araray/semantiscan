# semantiscan/metastore/migrations/v1_to_v2.py
"""
Legacy Data Migration: v0 Metadata Store → v2 MetaStore.

Transforms data from the legacy ``MetadataStoreClient`` tables (v0 schema)
into the MetaStore v2 knowledge graph:

    - ``chunk_metadata`` → ``meta_entities`` (type=chunk) + ``meta_facts``
    - ``ingestion_log`` → ``meta_entities`` (type=repo) + ``meta_facts``
    - ``file_history`` → ``meta_entities`` (type=file) + ``meta_facts``

The migration is:
    - **Idempotent**: re-running does not create duplicates (uses natural_key dedup).
    - **Non-destructive**: legacy tables are not modified or dropped.
    - **Auditable**: creates a provenance run with ``kind="import"``.
    - **Offline**: does not require any external services.

Usage::

    from semantiscan.metastore.migrations.v1_to_v2 import migrate_v1_to_v2

    stats = await migrate_v1_to_v2(
        legacy_db_path="/path/to/metadata.db",
        meta_store=my_meta_store,
    )
    print(f"Migrated {stats['total_migrated']} records")

References:
    - Spec §65.2: Data migration scripts
    - Spec §202.2, P7B-05: Legacy data migration task
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# =========================================================================
# SQL DOWN scripts for the MetaStoreMigrator framework.
# These remove entities/facts created by the v1→v2 data migration.
# The legacy tables themselves are never modified (the forward migration
# is non-destructive), so the DOWN scripts only clean up v2 artefacts.
# =========================================================================

SQLITE_DOWN = """
-- Remove facts in the 'legacy' namespace (created by v1→v2 migration)
DELETE FROM meta_facts WHERE namespace = 'legacy';

-- Remove entities with legacy natural_key prefixes
DELETE FROM meta_entities
WHERE natural_key LIKE 'chunk://legacy/%'
   OR natural_key LIKE 'repo://legacy/%'
   OR natural_key LIKE 'file://legacy/%';

-- Remove migration runs from the v1→v2 tool
DELETE FROM meta_runs WHERE tool = 'v1_to_v2_migration';
"""

POSTGRES_DOWN = """
-- Remove facts in the 'legacy' namespace (created by v1→v2 migration)
DELETE FROM meta_facts WHERE namespace = 'legacy';

-- Remove entities with legacy natural_key prefixes
DELETE FROM meta_entities
WHERE natural_key LIKE 'chunk://legacy/%'
   OR natural_key LIKE 'repo://legacy/%'
   OR natural_key LIKE 'file://legacy/%';

-- Remove migration runs from the v1→v2 tool
DELETE FROM meta_runs WHERE tool = 'v1_to_v2_migration';
"""


async def rollback_v2_to_v1(
    meta_store: Any,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Roll back the v1→v2 data migration.

    Removes all entities, facts, and runs created by :func:`migrate_v1_to_v2`.
    The original legacy tables (``chunk_metadata``, ``ingestion_log``,
    ``file_history``) are never modified by the forward migration, so they
    remain intact after rollback.

    Args:
        meta_store: An initialized MetaStoreProtocol implementation.
        dry_run: If True, count affected records without deleting.

    Returns:
        Rollback statistics dict with keys:
            - ``entities_removed``: Number of legacy entities removed
            - ``facts_removed``: Number of legacy-namespace facts removed
            - ``runs_removed``: Number of migration runs removed
            - ``dry_run``: Whether this was a dry run

    Raises:
        RuntimeError: If the meta_store does not support the required
            query operations.
    """
    stats: dict[str, Any] = {
        "entities_removed": 0,
        "facts_removed": 0,
        "runs_removed": 0,
        "dry_run": dry_run,
    }

    # Use raw SQL via the store's connection for batch cleanup.
    # This is the same approach the schema migration DOWN scripts use.
    if hasattr(meta_store, "_conn") or hasattr(meta_store, "_pool"):
        # SQLite path
        if hasattr(meta_store, "_conn"):
            conn = meta_store._conn
            if dry_run:
                facts_count = await _fetch_scalar(
                    conn,
                    "SELECT COUNT(*) FROM meta_facts WHERE namespace = 'legacy'",
                )
                ent_count = await _fetch_scalar(
                    conn,
                    "SELECT COUNT(*) FROM meta_entities "
                    "WHERE natural_key LIKE 'chunk://legacy/%' "
                    "OR natural_key LIKE 'repo://legacy/%' "
                    "OR natural_key LIKE 'file://legacy/%'",
                )
                runs_count = await _fetch_scalar(
                    conn,
                    "SELECT COUNT(*) FROM meta_runs WHERE tool = 'v1_to_v2_migration'",
                )
                stats["facts_removed"] = facts_count
                stats["entities_removed"] = ent_count
                stats["runs_removed"] = runs_count
                logger.info(
                    "Dry run: would remove %d facts, %d entities, %d runs",
                    facts_count,
                    ent_count,
                    runs_count,
                )
                return stats

            # Execute cleanup
            cur = await conn.execute("DELETE FROM meta_facts WHERE namespace = 'legacy'")
            stats["facts_removed"] = cur.rowcount

            cur = await conn.execute(
                "DELETE FROM meta_entities "
                "WHERE natural_key LIKE 'chunk://legacy/%' "
                "OR natural_key LIKE 'repo://legacy/%' "
                "OR natural_key LIKE 'file://legacy/%'"
            )
            stats["entities_removed"] = cur.rowcount

            cur = await conn.execute("DELETE FROM meta_runs WHERE tool = 'v1_to_v2_migration'")
            stats["runs_removed"] = cur.rowcount

            await conn.commit()
        else:
            # PostgreSQL path (asyncpg pool)
            pool = meta_store._pool
            async with pool.acquire() as conn:
                if dry_run:
                    stats["facts_removed"] = await conn.fetchval(
                        "SELECT COUNT(*) FROM meta_facts WHERE namespace = 'legacy'"
                    )
                    stats["entities_removed"] = await conn.fetchval(
                        "SELECT COUNT(*) FROM meta_entities "
                        "WHERE natural_key LIKE 'chunk://legacy/%' "
                        "OR natural_key LIKE 'repo://legacy/%' "
                        "OR natural_key LIKE 'file://legacy/%'"
                    )
                    stats["runs_removed"] = await conn.fetchval(
                        "SELECT COUNT(*) FROM meta_runs WHERE tool = 'v1_to_v2_migration'"
                    )
                    logger.info(
                        "Dry run: would remove %d facts, %d entities, %d runs",
                        stats["facts_removed"],
                        stats["entities_removed"],
                        stats["runs_removed"],
                    )
                    return stats

                async with conn.transaction():
                    stats["facts_removed"] = int(
                        (
                            await conn.execute("DELETE FROM meta_facts WHERE namespace = 'legacy'")
                        ).split()[-1]
                    )
                    stats["entities_removed"] = int(
                        (
                            await conn.execute(
                                "DELETE FROM meta_entities "
                                "WHERE natural_key LIKE 'chunk://legacy/%' "
                                "OR natural_key LIKE 'repo://legacy/%' "
                                "OR natural_key LIKE 'file://legacy/%'"
                            )
                        ).split()[-1]
                    )
                    stats["runs_removed"] = int(
                        (
                            await conn.execute(
                                "DELETE FROM meta_runs WHERE tool = 'v1_to_v2_migration'"
                            )
                        ).split()[-1]
                    )
    else:
        raise RuntimeError(
            "rollback_v2_to_v1 requires direct database access via "
            "_conn (SQLite) or _pool (PostgreSQL)"
        )

    logger.info(
        "Rollback complete: removed %d facts, %d entities, %d runs",
        stats["facts_removed"],
        stats["entities_removed"],
        stats["runs_removed"],
    )
    return stats


async def _fetch_scalar(conn: Any, sql: str) -> int:
    """Execute a scalar SELECT and return the integer result."""
    cursor = await conn.execute(sql)
    row = await cursor.fetchone()
    return row[0] if row else 0


async def migrate_v1_to_v2(
    legacy_db_path: str | Path,
    meta_store: Any,
    *,
    chunk_table: str = "chunk_metadata",
    log_table: str = "ingestion_log",
    file_history_table: str = "file_history",
    batch_size: int = 500,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Migrate legacy v0 metadata into MetaStore v2.

    Args:
        legacy_db_path: Path to the legacy SQLite database.
        meta_store: An initialized MetaStoreProtocol implementation.
        chunk_table: Name of the legacy chunk metadata table.
        log_table: Name of the legacy ingestion log table.
        file_history_table: Name of the legacy file history table.
        batch_size: Number of records per batch.
        dry_run: If True, report counts without writing.

    Returns:
        Migration statistics dict with keys:
            - ``chunks_migrated``: Number of chunk_metadata rows migrated
            - ``repos_migrated``: Number of ingestion_log entries migrated
            - ``files_migrated``: Number of file_history entries migrated
            - ``total_migrated``: Sum total
            - ``run_id``: MetaStore run ID (None if dry_run)
            - ``errors``: List of error messages

    Raises:
        FileNotFoundError: If ``legacy_db_path`` does not exist.
    """
    legacy_db_path = Path(legacy_db_path)
    if not legacy_db_path.exists():
        raise FileNotFoundError(f"Legacy database not found: {legacy_db_path}")

    stats: dict[str, Any] = {
        "chunks_migrated": 0,
        "repos_migrated": 0,
        "files_migrated": 0,
        "total_migrated": 0,
        "run_id": None,
        "errors": [],
    }

    # Open legacy database (read-only)
    conn = sqlite3.connect(str(legacy_db_path))
    conn.row_factory = sqlite3.Row

    try:
        # Check which tables exist
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?, ?, ?)",
            (chunk_table, log_table, file_history_table),
        )
        existing_tables = {row[0] for row in cursor.fetchall()}

        if not existing_tables:
            logger.info("No legacy tables found — nothing to migrate.")
            return stats

        if dry_run:
            # Just count records
            for table in existing_tables:
                count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                logger.info("Dry run: %s has %d records", table, count)
                if table == chunk_table:
                    stats["chunks_migrated"] = count
                elif table == log_table:
                    stats["repos_migrated"] = count
                elif table == file_history_table:
                    stats["files_migrated"] = count
            stats["total_migrated"] = sum(
                [
                    stats["chunks_migrated"],
                    stats["repos_migrated"],
                    stats["files_migrated"],
                ]
            )
            return stats

        # Create migration run
        run_id = await meta_store.begin_run(
            kind="import",
            actor="system",
            tool="v1_to_v2_migration",
            config={
                "legacy_db": str(legacy_db_path),
                "tables": list(existing_tables),
            },
        )
        stats["run_id"] = run_id

        # 1. Migrate chunk_metadata → entities + facts
        if chunk_table in existing_tables:
            try:
                stats["chunks_migrated"] = await _migrate_chunks(
                    conn, meta_store, chunk_table, run_id, batch_size
                )
            except Exception as e:
                msg = f"Chunk migration failed: {e}"
                logger.error(msg)
                stats["errors"].append(msg)

        # 2. Migrate ingestion_log → repo entities + facts
        if log_table in existing_tables:
            try:
                stats["repos_migrated"] = await _migrate_ingestion_log(
                    conn, meta_store, log_table, run_id
                )
            except Exception as e:
                msg = f"Ingestion log migration failed: {e}"
                logger.error(msg)
                stats["errors"].append(msg)

        # 3. Migrate file_history → file entities + facts
        if file_history_table in existing_tables:
            try:
                stats["files_migrated"] = await _migrate_file_history(
                    conn, meta_store, file_history_table, run_id, batch_size
                )
            except Exception as e:
                msg = f"File history migration failed: {e}"
                logger.error(msg)
                stats["errors"].append(msg)

        stats["total_migrated"] = sum(
            [
                stats["chunks_migrated"],
                stats["repos_migrated"],
                stats["files_migrated"],
            ]
        )

        await meta_store.finish_run(
            run_id,
            notes=f"Migrated {stats['total_migrated']} records from legacy v0 schema",
        )

    finally:
        conn.close()

    logger.info(
        "Migration complete: %d chunks, %d repos, %d files (%d total)",
        stats["chunks_migrated"],
        stats["repos_migrated"],
        stats["files_migrated"],
        stats["total_migrated"],
    )
    return stats


async def _migrate_chunks(
    conn: sqlite3.Connection,
    meta_store: Any,
    table_name: str,
    run_id: str,
    batch_size: int,
) -> int:
    """Migrate chunk_metadata rows to v2 entities and facts."""
    cursor = conn.execute(f'SELECT * FROM "{table_name}"')
    migrated = 0

    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break

        entities = []
        facts = []
        for row in rows:
            chunk_id = row["chunk_id"]
            natural_key = f"chunk://legacy/{chunk_id}"

            entities.append(
                {
                    "entity_type": "chunk",
                    "natural_key": natural_key,
                }
            )

            # Convert each non-null column to a fact
            for col_name in (
                "commit_hash",
                "author_name",
                "author_email",
                "commit_date",
                "committer_name",
                "committer_email",
                "committer_date",
                "commit_message",
            ):
                value = row[col_name]
                if value is not None:
                    facts.append(
                        {
                            "entity": natural_key,
                            "key": f"legacy.{col_name}",
                            "value_json": str(value),
                            "namespace": "legacy",
                        }
                    )

            # Handle custom_metadata JSON
            custom = row["custom_metadata"]
            if custom:
                try:
                    custom_data = json.loads(custom) if isinstance(custom, str) else custom
                    if isinstance(custom_data, dict):
                        for k, v in custom_data.items():
                            facts.append(
                                {
                                    "entity": natural_key,
                                    "key": f"legacy.custom.{k}",
                                    "value_json": v,
                                    "namespace": "legacy",
                                }
                            )
                except (json.JSONDecodeError, TypeError):
                    pass

            migrated += 1

        # Upsert entities
        if entities:
            await meta_store.upsert_entities(entities)

        # Put facts (need entity_id lookup)
        if facts:
            fact_records = []
            for f in facts:
                entity = await meta_store.get_entity_by_key(f["entity"])
                if entity:
                    fact_records.append(
                        {
                            "entity_id": entity["entity_id"],
                            "key": f["key"],
                            "value_json": f["value_json"],
                            "namespace": f["namespace"],
                            "run_id": run_id,
                        }
                    )
            if fact_records:
                await meta_store.put_facts(fact_records)

    return migrated


async def _migrate_ingestion_log(
    conn: sqlite3.Connection,
    meta_store: Any,
    table_name: str,
    run_id: str,
) -> int:
    """Migrate ingestion_log rows to repo entities and facts."""
    cursor = conn.execute(f'SELECT * FROM "{table_name}"')
    rows = cursor.fetchall()
    migrated = 0

    for row in rows:
        repo_name = row["repo_name"]
        branch = row["branch_name"]
        natural_key = f"repo://legacy/{repo_name}"

        [eid] = await meta_store.upsert_entities(
            [
                {
                    "entity_type": "repo",
                    "natural_key": natural_key,
                }
            ]
        )

        await meta_store.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": f"ingestion.{branch}.last_commit",
                    "value_json": row["last_ingested_commit_hash"],
                    "namespace": "legacy",
                    "run_id": run_id,
                },
                {
                    "entity_id": eid,
                    "key": f"ingestion.{branch}.last_timestamp",
                    "value_json": str(row["last_ingested_timestamp"]),
                    "namespace": "legacy",
                    "run_id": run_id,
                },
            ]
        )
        migrated += 1

    return migrated


async def _migrate_file_history(
    conn: sqlite3.Connection,
    meta_store: Any,
    table_name: str,
    run_id: str,
    batch_size: int,
) -> int:
    """Migrate file_history rows to file entities and facts."""
    cursor = conn.execute(f'SELECT * FROM "{table_name}"')
    migrated = 0

    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break

        for row in rows:
            repo_name = row["repo_name"]
            file_path = row["file_path"]
            commit_hash = row["commit_hash"]
            natural_key = f"file://legacy/{repo_name}/{file_path}"

            [eid] = await meta_store.upsert_entities(
                [
                    {
                        "entity_type": "file",
                        "natural_key": natural_key,
                    }
                ]
            )

            await meta_store.put_facts(
                [
                    {
                        "entity_id": eid,
                        "key": f"file_history.{commit_hash}.status",
                        "value_json": row["status"],
                        "namespace": "legacy",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": eid,
                        "key": f"file_history.{commit_hash}.timestamp",
                        "value_json": str(row["timestamp"]),
                        "namespace": "legacy",
                        "run_id": run_id,
                    },
                ]
            )
            migrated += 1

    return migrated
