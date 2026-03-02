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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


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
