# semantiscan/metastore/sqlite_store.py
"""
SQLite implementation of MetaStoreProtocol.

Uses aiosqlite for async operation and WAL journal mode for concurrent
read access.  All JSON values are stored as TEXT and decoded on retrieval.
Booleans are stored as INTEGER (0/1).

References:
    - Spec §55: Schema
    - Spec §56: MetaStoreProtocol
    - Spec §57: Namespace Resolution
    - Spec §59: Patch API
    - Spec §60: Temporal Queries
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import aiosqlite
except ImportError:
    aiosqlite = None  # type: ignore[assignment]

from .dialect import SqlDialect, decode_json, encode_json
from .memory_rows import memory_text_query, memory_text_row
from .migrator import MetaStoreMigrator
from .models import namespace_priority
from .protocol import MetaStoreProtocol

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _new_id() -> str:
    return str(uuid.uuid4())


def _row_to_dict(row: aiosqlite.Row, description: Any) -> dict[str, Any]:
    """Convert an aiosqlite Row + cursor.description to a dict."""
    if row is None:
        return {}
    cols = [d[0] for d in description]
    return dict(zip(cols, row, strict=False))


class SqliteMetaStore(MetaStoreProtocol):
    """SQLite-backed Metadata Store v2.

    Uses WAL journal mode for concurrent readers and a single writer.
    All operations are async via aiosqlite.

    Args:
        db_path: Path to the SQLite database file.  Use ``":memory:"``
            for in-memory (testing) databases.

        read_only: Open an existing file as a read-only snapshot. Close the
            store to release the snapshot.

    Example:
        >>> store = SqliteMetaStore(":memory:")
        >>> await store.ensure_schema()
        >>> run_id = await store.begin_run("ingest", "user:alice", "semantiscan")
    """

    def __init__(self, db_path: str | Path = ":memory:", *, read_only: bool = False) -> None:
        if aiosqlite is None:
            raise ImportError("aiosqlite is required for SqliteMetaStore")
        self._db_path = str(db_path)
        self._read_only = read_only
        self._conn: aiosqlite.Connection | None = None
        self._dialect = SqlDialect.SQLITE

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_conn(self) -> aiosqlite.Connection:
        """Get or create the database connection."""
        if self._conn is None:
            path = Path(self._db_path).absolute().as_uri() + "?mode=ro" if self._read_only else self._db_path
            conn = await aiosqlite.connect(path, uri=self._read_only)
            try:
                conn.row_factory = aiosqlite.Row
                if self._read_only:
                    await conn.execute("PRAGMA query_only=ON")
                    await conn.execute("BEGIN")
                else:
                    await conn.execute("PRAGMA journal_mode=WAL")
                    await conn.execute("PRAGMA foreign_keys=ON")
                await conn.execute("PRAGMA busy_timeout=5000")
            except BaseException:
                await conn.close()
                raise
            self._conn = conn
        return self._conn

    async def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> aiosqlite.Cursor:
        """Execute a single SQL statement."""
        conn = await self._get_conn()
        return await conn.execute(sql, params)

    async def _executemany(self, sql: str, params_seq: list[tuple[Any, ...]]) -> None:
        """Execute a statement with many parameter sets."""
        conn = await self._get_conn()
        await conn.executemany(sql, params_seq)

    async def _executescript(self, sql: str) -> None:
        """Execute a multi-statement SQL script."""
        conn = await self._get_conn()
        await conn.executescript(sql)

    async def _fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        """Fetch one row as a dict."""
        cur = await self._execute(sql, params)
        row = await cur.fetchone()
        if row is None:
            return None
        return _row_to_dict(row, cur.description)

    async def _fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Fetch all rows as dicts."""
        cur = await self._execute(sql, params)
        rows = await cur.fetchall()
        return [_row_to_dict(r, cur.description) for r in rows]

    async def _commit(self) -> None:
        """Commit the current transaction."""
        conn = await self._get_conn()
        await conn.commit()

    # ------------------------------------------------------------------
    # MigrationDriver interface (used by MetaStoreMigrator)
    # ------------------------------------------------------------------

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        await self._execute(sql, params)
        await self._commit()

    async def execute_script(self, sql: str) -> None:
        await self._executescript(sql)

    async def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        return await self._fetchone(sql, params)

    async def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        return await self._fetchall(sql, params)

    # ------------------------------------------------------------------
    # Schema lifecycle
    # ------------------------------------------------------------------

    async def ensure_schema(self) -> None:
        """Create tables via migration runner (idempotent)."""
        migrator = MetaStoreMigrator(self, self._dialect)
        await migrator.ensure_version_table()
        applied = await migrator.apply_pending()
        if applied:
            logger.info("Applied %d MetaStore migrations: %s", len(applied), applied)
        await self._commit()

    async def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Run lifecycle
    # ------------------------------------------------------------------

    async def begin_run(
        self,
        kind: str,
        actor: str,
        tool: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        run_id = _new_id()
        await self._execute(
            "INSERT INTO meta_runs (run_id, kind, actor, tool, started_at, config_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, kind, actor, tool, _utc_now(), json.dumps(config) if config else None),
        )
        await self._commit()
        return run_id

    async def finish_run(self, run_id: str, notes: str | None = None) -> None:
        await self._execute(
            "UPDATE meta_runs SET finished_at = ?, notes = ? WHERE run_id = ?",
            (_utc_now(), notes, run_id),
        )
        await self._commit()

    # ------------------------------------------------------------------
    # Entity operations
    # ------------------------------------------------------------------

    async def upsert_entities(self, entities: list[dict[str, Any]]) -> list[str]:
        result_ids: list[str] = []
        for ent in entities:
            natural_key = ent["natural_key"]
            # Try to find existing
            existing = await self._fetchone(
                "SELECT entity_id FROM meta_entities WHERE natural_key = ?",
                (natural_key,),
            )
            if existing:
                result_ids.append(existing["entity_id"])
            else:
                entity_id = ent.get("entity_id") or _new_id()
                await self._execute(
                    "INSERT INTO meta_entities (entity_id, entity_type, natural_key, pid, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (entity_id, ent["entity_type"], natural_key, ent.get("pid"), _utc_now()),
                )
                result_ids.append(entity_id)
                # §58 / IP-AUDIT-0007: emit ENTITY_CREATED for enricher reactivity
                await self.emit_event(
                    "entity_created",
                    {
                        "entity_id": entity_id,
                        "entity_type": ent["entity_type"],
                        "natural_key": natural_key,
                    },
                )
        await self._commit()
        return result_ids

    async def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        return await self._fetchone("SELECT * FROM meta_entities WHERE entity_id = ?", (entity_id,))

    async def get_entity_by_key(self, natural_key: str) -> dict[str, Any] | None:
        return await self._fetchone(
            "SELECT * FROM meta_entities WHERE natural_key = ?", (natural_key,)
        )

    async def search_entities(
        self,
        entity_type: str | None = None,
        text: str | None = None,
        keys: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []

        if entity_type:
            conditions.append("e.entity_type = ?")
            params.append(entity_type)
        if text:
            conditions.append("e.natural_key LIKE ?")
            params.append(f"%{text}%")

        where = " AND ".join(conditions) if conditions else "1=1"

        if keys:
            # Join with facts for key-value filtering
            key_conditions = []
            for k, v in keys.items():
                key_conditions.append(
                    "EXISTS (SELECT 1 FROM meta_facts f "
                    "WHERE f.entity_id = e.entity_id AND f.key = ? "
                    "AND f.value_json = ? AND f.is_current = 1)"
                )
                params.extend([k, encode_json(v, self._dialect)])
            where += " AND " + " AND ".join(key_conditions)

        query = f"SELECT e.* FROM meta_entities e WHERE {where} ORDER BY e.created_at DESC LIMIT ?"
        params.append(limit)
        return await self._fetchall(query, tuple(params))

    async def iter_memory_text(self, tenant_id: str, workspace_id: str) -> AsyncIterator[tuple[str, str, str]]:
        """Stream current body and summary facts for scoped memory recall."""
        conn = await self._get_conn()
        async with conn.execute(memory_text_query(self._dialect), (tenant_id, workspace_id)) as cursor:
            async for row in cursor:
                yield memory_text_row(row)

    # ------------------------------------------------------------------
    # Fact operations
    # ------------------------------------------------------------------

    async def put_facts(
        self,
        facts: list[dict[str, Any]],
        mode: str = "append",
    ) -> list[str]:
        fact_ids: list[str] = []
        for fact in facts:
            entity_id = fact["entity_id"]
            key = fact["key"]
            namespace = fact.get("namespace", "default")
            value_json = encode_json(fact.get("value", fact.get("value_json")), self._dialect)

            # Handle replace modes
            if mode == "replace_key":
                await self._execute(
                    "UPDATE meta_facts SET is_current = 0 "
                    "WHERE entity_id = ? AND key = ? AND is_current = 1",
                    (entity_id, key),
                )
            elif mode == "replace_ns":
                await self._execute(
                    "UPDATE meta_facts SET is_current = 0 "
                    "WHERE entity_id = ? AND key = ? AND namespace = ? AND is_current = 1",
                    (entity_id, key, namespace),
                )

            fact_id = fact.get("fact_id") or _new_id()
            evidence = fact.get("evidence") or fact.get("evidence_json")
            evidence_str = json.dumps(evidence) if evidence else None

            await self._execute(
                "INSERT INTO meta_facts "
                "(fact_id, entity_id, key, value_json, namespace, confidence, "
                " run_id, valid_from, valid_to, is_current, created_at, evidence_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                (
                    fact_id,
                    entity_id,
                    key,
                    value_json,
                    namespace,
                    fact.get("confidence"),
                    fact.get("run_id"),
                    fact.get("valid_from"),
                    fact.get("valid_to"),
                    _utc_now(),
                    evidence_str,
                ),
            )
            fact_ids.append(fact_id)
            # §58 / IP-AUDIT-0020: emit FACT_UPSERTED for enricher reactivity
            await self.emit_event(
                "fact_upserted",
                {
                    "fact_id": fact_id,
                    "entity_id": entity_id,
                    "key": key,
                    "namespace": namespace,
                    "mode": mode,
                },
            )

        await self._commit()
        return fact_ids

    async def get_facts(
        self,
        entity_id: str,
        keys: list[str] | None = None,
        namespace: str | None = None,
        as_of: str | None = None,
        current_only: bool = True,
    ) -> list[dict[str, Any]]:
        conditions = ["entity_id = ?"]
        params: list[Any] = [entity_id]

        if current_only:
            conditions.append("is_current = 1")
        if namespace:
            conditions.append("namespace = ?")
            params.append(namespace)
        if keys:
            placeholders_str = ", ".join("?" for _ in keys)
            conditions.append(f"key IN ({placeholders_str})")
            params.extend(keys)
        if as_of:
            conditions.append("(valid_from IS NULL OR valid_from <= ?)")
            conditions.append("(valid_to IS NULL OR valid_to > ?)")
            params.extend([as_of, as_of])

        where = " AND ".join(conditions)
        rows = await self._fetchall(
            f"SELECT * FROM meta_facts WHERE {where} ORDER BY key, namespace",
            tuple(params),
        )
        # Decode JSON values
        for row in rows:
            row["value_json"] = decode_json(row.get("value_json"))
            row["evidence_json"] = decode_json(row.get("evidence_json"))
            row["is_current"] = bool(row.get("is_current"))
        return rows

    async def get_resolved_facts(
        self,
        entity_ids: list[str],
        keys: list[str] | None = None,
        as_of: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Namespace priority resolution (§57).

        For each (entity, key), returns the value from the highest-priority
        namespace.  Priority: human > policy > sast > parser > git > llm > default.
        """
        result: dict[str, dict[str, Any]] = {}
        for eid in entity_ids:
            facts = await self.get_facts(eid, keys=keys, as_of=as_of, current_only=True)
            # Group by key, pick highest priority namespace
            key_facts: dict[str, list[dict[str, Any]]] = {}
            for f in facts:
                key_facts.setdefault(f["key"], []).append(f)

            resolved: dict[str, Any] = {}
            for key, fact_list in key_facts.items():
                if key.endswith(".tags"):
                    # §57.3 merge mode: union tag arrays across all namespaces
                    all_tags: set[str] = set()
                    for f in fact_list:
                        tags = decode_json(f["value_json"])
                        if isinstance(tags, list):
                            all_tags.update(str(t) for t in tags)
                    resolved[key] = sorted(all_tags)
                else:
                    # §57.3 priority mode: highest-priority namespace wins,
                    # most recent created_at as tiebreaker
                    best = max(
                        fact_list,
                        key=lambda f: (
                            namespace_priority(f.get("namespace", "default")),
                            f.get("created_at", ""),
                        ),
                    )
                    resolved[key] = decode_json(best["value_json"])
            result[eid] = resolved
        return result

    async def get_resolved_chunk_metadata(
        self,
        chunk_ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for cid in chunk_ids:
            chunk_row = await self._fetchone(
                "SELECT * FROM meta_chunks WHERE chunk_id = ?",
                (cid,),
            )
            if chunk_row:
                entity_id = chunk_row["chunk_entity_id"]
                resolved = await self.get_resolved_facts([entity_id])
                base = {key: value for key, value in chunk_row.items() if value is not None}
                result[cid] = {**base, **resolved.get(entity_id, {})}
            else:
                result[cid] = {}
        return result

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    async def put_edges(
        self,
        edges: list[dict[str, Any]],
        mode: str = "append",
    ) -> list[str]:
        edge_ids: list[str] = []
        for edge in edges:
            src = edge["src_entity_id"]
            rel = edge["rel_type"]
            dst = edge["dst_entity_id"]
            namespace = edge.get("namespace", "default")

            if mode == "replace_key":
                await self._execute(
                    "UPDATE meta_edges SET is_current = 0 "
                    "WHERE src_entity_id = ? AND rel_type = ? AND dst_entity_id = ? "
                    "AND is_current = 1",
                    (src, rel, dst),
                )

            edge_id = edge.get("edge_id") or _new_id()
            props = edge.get("properties") or edge.get("properties_json")
            props_str = json.dumps(props) if props else None

            await self._execute(
                "INSERT INTO meta_edges "
                "(edge_id, src_entity_id, rel_type, dst_entity_id, "
                " properties_json, namespace, confidence, run_id, "
                " valid_from, valid_to, is_current, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    edge_id,
                    src,
                    rel,
                    dst,
                    props_str,
                    namespace,
                    edge.get("confidence"),
                    edge.get("run_id"),
                    edge.get("valid_from"),
                    edge.get("valid_to"),
                    _utc_now(),
                ),
            )
            edge_ids.append(edge_id)

        await self._commit()
        return edge_ids

    async def get_edges(
        self,
        entity_id: str,
        rel_types: list[str] | None = None,
        direction: str = "outgoing",
        current_only: bool = True,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []

        if direction == "outgoing":
            conditions.append("src_entity_id = ?")
            params.append(entity_id)
        elif direction == "incoming":
            conditions.append("dst_entity_id = ?")
            params.append(entity_id)
        else:  # both
            conditions.append("(src_entity_id = ? OR dst_entity_id = ?)")
            params.extend([entity_id, entity_id])

        if current_only:
            conditions.append("is_current = 1")
        if rel_types:
            ph = ", ".join("?" for _ in rel_types)
            conditions.append(f"rel_type IN ({ph})")
            params.extend(rel_types)

        where = " AND ".join(conditions)
        rows = await self._fetchall(
            f"SELECT * FROM meta_edges WHERE {where} ORDER BY created_at DESC",
            tuple(params),
        )
        for row in rows:
            row["properties_json"] = decode_json(row.get("properties_json"))
            row["is_current"] = bool(row.get("is_current"))
        return rows

    async def traverse(
        self,
        entity_id: str,
        rel_types: list[str] | None = None,
        depth: int = 1,
        direction: str = "outgoing",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Multi-hop traversal using recursive CTE (§73)."""
        if direction == "both":
            return await self._traverse_both(entity_id, rel_types, depth, limit)

        # Determine edge direction for SQL
        if direction == "outgoing":
            seed_filter = "e.src_entity_id = ?"
            seed_target = "e.dst_entity_id"
            recurse_filter = "e.src_entity_id = t.entity_id"
            recurse_target = "e.dst_entity_id"
        else:  # incoming
            seed_filter = "e.dst_entity_id = ?"
            seed_target = "e.src_entity_id"
            recurse_filter = "e.dst_entity_id = t.entity_id"
            recurse_target = "e.src_entity_id"

        # Build rel_type filter clause (used in both seed and recurse)
        rel_clause = ""
        rel_params: list[Any] = []
        if rel_types:
            ph = ", ".join("?" for _ in rel_types)
            rel_clause = f"AND e.rel_type IN ({ph})"
            rel_params = list(rel_types)

        # Parameters: seed uses [entity_id, *rel_types]
        #             recurse uses [*rel_types, depth, entity_id]
        #             outer uses [limit]
        seed_params = [entity_id] + rel_params
        recurse_params = rel_params + [depth, entity_id]
        outer_params = [limit]
        params = seed_params + recurse_params + outer_params

        sql = f"""
        WITH RECURSIVE traversal(entity_id, natural_key, entity_type, rel_type,
                                  direction, depth, confidence, properties_json) AS (
            SELECT
                n.entity_id, n.natural_key, n.entity_type,
                e.rel_type, '{direction}' AS direction, 1 AS depth,
                e.confidence, e.properties_json
            FROM meta_edges e
            JOIN meta_entities n ON n.entity_id = {seed_target}
            WHERE {seed_filter}
              AND e.is_current = 1
              {rel_clause}

            UNION ALL

            SELECT
                n.entity_id, n.natural_key, n.entity_type,
                e.rel_type, '{direction}' AS direction, t.depth + 1,
                e.confidence, e.properties_json
            FROM traversal t
            JOIN meta_edges e ON {recurse_filter}
              AND e.is_current = 1
              {rel_clause}
            JOIN meta_entities n ON n.entity_id = {recurse_target}
            WHERE t.depth < ?
              AND n.entity_id != ?
        )
        SELECT DISTINCT * FROM traversal LIMIT ?
        """

        rows = await self._fetchall(sql, tuple(params))
        for row in rows:
            row["properties"] = decode_json(row.pop("properties_json", None)) or {}
        return rows

    async def _traverse_both(
        self,
        entity_id: str,
        rel_types: list[str] | None,
        depth: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Traverse in both directions and merge results."""
        outgoing = await self.traverse(entity_id, rel_types, depth, "outgoing", limit)
        incoming = await self.traverse(entity_id, rel_types, depth, "incoming", limit)
        # Deduplicate by (entity_id, rel_type, direction)
        seen: set[tuple[str, str, str]] = set()
        merged: list[dict[str, Any]] = []
        for node in outgoing + incoming:
            key = (node["entity_id"], node["rel_type"], node["direction"])
            if key not in seen:
                seen.add(key)
                merged.append(node)
        return merged[:limit]

    # ------------------------------------------------------------------
    # Chunk linkage
    # ------------------------------------------------------------------

    async def put_chunks(self, chunks: list[dict[str, Any]]) -> None:
        for chunk in chunks:
            await self._execute(
                "INSERT OR REPLACE INTO meta_chunks "
                "(chunk_id, chunk_entity_id, chunk_pid, repo_entity_id, "
                " file_entity_id, file_path, language, start_line, end_line, "
                " content_hash, collection, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chunk["chunk_id"],
                    chunk["chunk_entity_id"],
                    chunk.get("chunk_pid"),
                    chunk.get("repo_entity_id"),
                    chunk.get("file_entity_id"),
                    chunk.get("file_path"),
                    chunk.get("language"),
                    chunk.get("start_line"),
                    chunk.get("end_line"),
                    chunk.get("content_hash"),
                    chunk.get("collection"),
                    _utc_now(),
                ),
            )
        await self._commit()

    # ------------------------------------------------------------------
    # Patch API (§59)
    # ------------------------------------------------------------------

    async def apply_patch(
        self,
        patch: dict[str, Any],
        run_id: str | None = None,
    ) -> dict[str, Any]:
        # 1. Create run from patch metadata
        run_info = patch.get("run", {})
        if run_id is None:
            run_id = await self.begin_run(
                kind=run_info.get("kind", "patch"),
                actor=run_info.get("actor", "unknown"),
                tool=run_info.get("tool", "patch_api"),
                config=run_info.get("config"),
            )

        upserts = patch.get("upserts", {})
        entities_count = 0
        facts_count = 0
        edges_count = 0

        # 2. Resolve entities via alias-aware cascade (§69.4) and build
        #    natural_key → entity_id map.
        nk_to_id: dict[str, str] = {}
        raw_entities = upserts.get("entities", [])
        if raw_entities:
            for e in raw_entities:
                nk = e["natural_key"]
                eid = await self.resolve_entity(
                    natural_key=nk,
                    entity_type=e.get("entity_type", "unknown"),
                    pid=e.get("pid"),
                    source_run=run_id,
                )
                nk_to_id[nk] = eid
            entities_count = len(raw_entities)

        # Helper to resolve natural_key or entity_id — uses resolve_entity()
        # so alias and PID cascades apply to fact/edge references too.
        async def _resolve(nk_or_id: str) -> str:
            if nk_or_id in nk_to_id:
                return nk_to_id[nk_or_id]
            # Try as raw entity_id first (UUIDs should not go through
            # resolve_entity which would create a spurious entity)
            ent = await self.get_entity(nk_or_id)
            if ent:
                return nk_or_id
            # Try alias-aware resolution (creates entity if needed)
            try:
                eid = await self.resolve_entity(
                    natural_key=nk_or_id,
                    entity_type="unknown",
                )
                nk_to_id[nk_or_id] = eid
                return eid
            except Exception as exc:
                logger.debug("Entity resolution by natural_key failed for '%s': %s", nk_or_id, exc)
            raise ValueError(f"Cannot resolve entity: {nk_or_id}")

        # 3. Insert facts
        raw_facts = upserts.get("facts", [])
        if raw_facts:
            fact_dicts = []
            for f in raw_facts:
                entity_ref = f.get("entity") or f.get("entity_id")
                entity_id = await _resolve(entity_ref)
                fact_dicts.append(
                    {
                        "entity_id": entity_id,
                        "key": f["key"],
                        "value": f.get("value", f.get("value_json")),
                        "namespace": f.get("namespace", "default"),
                        "confidence": f.get("confidence"),
                        "run_id": run_id,
                        "valid_from": f.get("valid_from"),
                        "valid_to": f.get("valid_to"),
                        "evidence": f.get("evidence"),
                    }
                )
            # Idempotency: check for duplicate facts
            deduped: list[dict[str, Any]] = []
            for fd in fact_dicts:
                value_str = encode_json(fd["value"], self._dialect)
                existing = await self._fetchone(
                    "SELECT fact_id FROM meta_facts "
                    "WHERE entity_id = ? AND key = ? AND namespace = ? "
                    "AND value_json = ? AND run_id = ? AND is_current = 1",
                    (fd["entity_id"], fd["key"], fd["namespace"], value_str, run_id),
                )
                if not existing:
                    deduped.append(fd)
            if deduped:
                # §176.2.2 CRAG belief revision hook (v1.1+).
                # When a new fact contradicts an existing current fact for the
                # same entity+key+namespace, a future CRAG implementation
                # would invoke an LLM-as-judge here to decide resolution:
                #   conflict = _detect_contradiction(fd, existing_facts)
                #   if conflict: resolution = await _resolve_contradiction(...)
                # The MetaStore's valid_from/valid_to temporal model and
                # tombstone mechanism already support the required archival.
                await self.put_facts(deduped, mode="append")
                facts_count = len(deduped)

        # 4. Insert edges
        raw_edges = upserts.get("edges", [])
        if raw_edges:
            edge_dicts = []
            for e in raw_edges:
                src_ref = e.get("src") or e.get("src_entity_id")
                dst_ref = e.get("dst") or e.get("dst_entity_id")
                src_id = await _resolve(src_ref)
                dst_id = await _resolve(dst_ref)
                edge_dicts.append(
                    {
                        "src_entity_id": src_id,
                        "rel_type": e.get("rel") or e["rel_type"],
                        "dst_entity_id": dst_id,
                        "properties": e.get("properties"),
                        "namespace": e.get("namespace", "default"),
                        "confidence": e.get("confidence"),
                        "run_id": run_id,
                        "valid_from": e.get("valid_from"),
                        "valid_to": e.get("valid_to"),
                    }
                )
            # Idempotency: check for duplicate edges
            deduped_edges: list[dict[str, Any]] = []
            for ed in edge_dicts:
                existing = await self._fetchone(
                    "SELECT edge_id FROM meta_edges "
                    "WHERE src_entity_id = ? AND rel_type = ? AND dst_entity_id = ? "
                    "AND namespace = ? AND run_id = ? AND is_current = 1",
                    (
                        ed["src_entity_id"],
                        ed["rel_type"],
                        ed["dst_entity_id"],
                        ed["namespace"],
                        run_id,
                    ),
                )
                if not existing:
                    deduped_edges.append(ed)
            if deduped_edges:
                await self.put_edges(deduped_edges, mode="append")
                edges_count = len(deduped_edges)

        # 5. Finish run
        await self.finish_run(run_id, notes="patch applied")

        result = {
            "run_id": run_id,
            "entities_upserted": entities_count,
            "facts_inserted": facts_count,
            "edges_inserted": edges_count,
        }

        # §58 / IP-AUDIT-0023: emit PATCH_APPLIED for enrichment/audit trail
        await self.emit_event(
            "patch_applied",
            {
                "run_id": run_id,
                "entities_upserted": entities_count,
                "facts_inserted": facts_count,
                "edges_inserted": edges_count,
            },
        )

        return result

    async def export_patch(self, run_id: str) -> dict[str, Any]:
        # Get run info
        run_row = await self._fetchone("SELECT * FROM meta_runs WHERE run_id = ?", (run_id,))
        if not run_row:
            raise ValueError(f"Run not found: {run_id}")

        # Get facts for this run
        facts = await self._fetchall(
            "SELECT f.*, e.natural_key FROM meta_facts f "
            "JOIN meta_entities e ON e.entity_id = f.entity_id "
            "WHERE f.run_id = ?",
            (run_id,),
        )
        # Get edges for this run
        edges = await self._fetchall(
            "SELECT ed.*, src.natural_key AS src_key, dst.natural_key AS dst_key "
            "FROM meta_edges ed "
            "JOIN meta_entities src ON src.entity_id = ed.src_entity_id "
            "JOIN meta_entities dst ON dst.entity_id = ed.dst_entity_id "
            "WHERE ed.run_id = ?",
            (run_id,),
        )
        # Collect unique entities
        entity_nks = set()
        for f in facts:
            entity_nks.add(f["natural_key"])
        for e in edges:
            entity_nks.add(e["src_key"])
            entity_nks.add(e["dst_key"])

        entity_rows = []
        for nk in entity_nks:
            ent = await self.get_entity_by_key(nk)
            if ent:
                entity_rows.append(ent)

        return {
            "version": "2.0",
            "run": {
                "kind": run_row.get("kind", "patch"),
                "actor": run_row.get("actor"),
                "tool": run_row.get("tool"),
                "tool_version": run_row.get("tool_version"),
                "config": decode_json(run_row.get("config_json")),
            },
            "upserts": {
                "entities": [
                    {
                        "entity_type": er["entity_type"],
                        "natural_key": er["natural_key"],
                        "pid": er.get("pid"),
                    }
                    for er in entity_rows
                ],
                "facts": [
                    {
                        "entity": f["natural_key"],
                        "namespace": f["namespace"],
                        "key": f["key"],
                        "value": decode_json(f["value_json"]),
                        "confidence": f.get("confidence"),
                    }
                    for f in facts
                ],
                "edges": [
                    {
                        "src": e["src_key"],
                        "rel": e["rel_type"],
                        "dst": e["dst_key"],
                        "confidence": e.get("confidence"),
                        "properties": decode_json(e.get("properties_json")),
                    }
                    for e in edges
                ],
            },
        }

    # ------------------------------------------------------------------
    # Event log
    # ------------------------------------------------------------------

    async def emit_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        run_id: str | None = None,
    ) -> int:
        cur = await self._execute(
            "INSERT INTO meta_events (run_id, event_type, payload, created_at) VALUES (?, ?, ?, ?)",
            (run_id, event_type, json.dumps(payload), _utc_now()),
        )
        await self._commit()
        return cur.lastrowid or 0

    async def get_events(
        self,
        event_type: str | None = None,
        since_event_id: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if since_event_id is not None:
            conditions.append("event_id > ?")
            params.append(since_event_id)
        where = " AND ".join(conditions) if conditions else "1=1"
        params.append(limit)
        rows = await self._fetchall(
            f"SELECT * FROM meta_events WHERE {where} ORDER BY event_id ASC LIMIT ?",
            tuple(params),
        )
        for row in rows:
            row["payload"] = decode_json(row.get("payload"))
        return rows

    # ------------------------------------------------------------------
    # Entity alias resolution (§69)
    # ------------------------------------------------------------------

    async def _find_alias(self, alias_key: str) -> dict[str, Any] | None:
        """Look up an entity_id by alias key (any alias_type).

        Args:
            alias_key: The alternate identifier to look up.

        Returns:
            The alias row dict, or ``None`` if not found.
        """
        return await self._fetchone(
            "SELECT * FROM meta_entity_aliases WHERE alias_key = ? LIMIT 1",
            (alias_key,),
        )

    async def _create_alias(
        self,
        entity_id: str,
        alias_key: str,
        alias_type: str,
        source_run: str | None = None,
    ) -> str:
        """Insert a new alias row, ignoring conflicts on (alias_key, alias_type).

        Args:
            entity_id: Canonical entity to point at.
            alias_key: The alternate identifier string.
            alias_type: One of "natural_key", "fqn", "path", "pid", "custom".
            source_run: Optional run_id for provenance.

        Returns:
            The generated alias_id.
        """
        alias_id = _new_id()
        await self._execute(
            "INSERT OR IGNORE INTO meta_entity_aliases "
            "(alias_id, entity_id, alias_key, alias_type, source_run, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (alias_id, entity_id, alias_key, alias_type, source_run, _utc_now()),
        )
        await self._commit()
        return alias_id

    async def resolve_entity(
        self,
        natural_key: str,
        entity_type: str,
        pid: str | None = None,
        source_run: str | None = None,
    ) -> str:
        """Resolve an entity reference to a canonical ``entity_id`` (§69.4).

        Resolution order:
        1. Exact ``natural_key`` match in ``meta_entities``.
        2. Exact ``alias_key`` match in ``meta_entity_aliases``.
        3. PID match (if *pid* provided and *entity_type* is code-related).
           On match, registers *natural_key* as a new alias of the PID-matched
           entity so future look-ups take the fast path.
        4. Create a new entity when no match is found.

        Args:
            natural_key: Primary identifier to resolve.
            entity_type: Entity type (e.g. ``"function"``, ``"chunk"``).
            pid: Optional persistent ID for code entities.
            source_run: Optional run_id for provenance when creating aliases.

        Returns:
            The ``entity_id`` of the resolved (or newly created) entity.
        """
        _code_types = frozenset({"function", "class", "method", "chunk"})

        # 1. Exact natural_key
        row = await self._fetchone(
            "SELECT entity_id FROM meta_entities WHERE natural_key = ?",
            (natural_key,),
        )
        if row:
            return row["entity_id"]

        # 2. Alias lookup
        alias = await self._find_alias(natural_key)
        if alias:
            return alias["entity_id"]

        # 3. PID match (code entities only)
        if pid and entity_type in _code_types:
            pid_row = await self._fetchone(
                "SELECT entity_id FROM meta_entities WHERE pid = ? AND entity_type = ? LIMIT 1",
                (pid, entity_type),
            )
            if pid_row:
                matched_id = pid_row["entity_id"]
                # Register new natural_key as alias so future look-ups are O(1)
                await self._create_alias(
                    entity_id=matched_id,
                    alias_key=natural_key,
                    alias_type="natural_key",
                    source_run=source_run,
                )
                # Emit SAME_AS edge for provenance (§69.5) — best-effort
                try:
                    await self.put_edges(
                        [
                            {
                                "src_entity_id": matched_id,
                                "rel_type": "SAME_AS",
                                "dst_entity_id": matched_id,
                                "namespace": "resolver",
                                "properties": {
                                    "resolution_tier": 3,
                                    "confidence": 0.9,
                                    "alias_key": natural_key,
                                },
                            }
                        ]
                    )
                except Exception as exc:
                    logger.debug("Informational edge creation failed (non-blocking): %s", exc)
                return matched_id

        # 4. Create new entity
        [new_id] = await self.upsert_entities(
            [{"natural_key": natural_key, "entity_type": entity_type, "pid": pid}]
        )
        return new_id

    async def get_aliases(self, entity_id: str) -> list[dict[str, Any]]:
        """Return all alias rows for a canonical entity.

        Args:
            entity_id: The canonical entity to look up.

        Returns:
            List of alias row dicts ordered by ``created_at``.
        """
        return await self._fetchall(
            "SELECT * FROM meta_entity_aliases WHERE entity_id = ? ORDER BY created_at",
            (entity_id,),
        )

    # ------------------------------------------------------------------
    # Statistics & health
    # ------------------------------------------------------------------

    async def get_stats(self) -> dict[str, Any]:
        entity_count = (await self._fetchone("SELECT COUNT(*) AS c FROM meta_entities") or {}).get(
            "c", 0
        )
        fact_count = (
            await self._fetchone("SELECT COUNT(*) AS c FROM meta_facts WHERE is_current = 1") or {}
        ).get("c", 0)
        edge_count = (
            await self._fetchone("SELECT COUNT(*) AS c FROM meta_edges WHERE is_current = 1") or {}
        ).get("c", 0)
        event_count = (await self._fetchone("SELECT COUNT(*) AS c FROM meta_events") or {}).get(
            "c", 0
        )
        run_count = (await self._fetchone("SELECT COUNT(*) AS c FROM meta_runs") or {}).get("c", 0)
        chunk_count = (await self._fetchone("SELECT COUNT(*) AS c FROM meta_chunks") or {}).get(
            "c", 0
        )

        # Entity type breakdown
        type_rows = await self._fetchall(
            "SELECT entity_type, COUNT(*) AS c FROM meta_entities GROUP BY entity_type"
        )
        entity_types = {r["entity_type"]: r["c"] for r in type_rows}

        # Edge type breakdown
        edge_rows = await self._fetchall(
            "SELECT rel_type, COUNT(*) AS c FROM meta_edges WHERE is_current = 1 GROUP BY rel_type"
        )
        edge_types = {r["rel_type"]: r["c"] for r in edge_rows}

        # Namespace breakdown
        ns_rows = await self._fetchall(
            "SELECT namespace, COUNT(*) AS c FROM meta_facts WHERE is_current = 1 GROUP BY namespace"
        )
        namespaces = {r["namespace"]: r["c"] for r in ns_rows}

        return {
            "entity_count": entity_count,
            "fact_count": fact_count,
            "edge_count": edge_count,
            "event_count": event_count,
            "run_count": run_count,
            "chunk_count": chunk_count,
            "entity_types": entity_types,
            "edge_types": edge_types,
            "namespaces": namespaces,
            "alias_count": (
                await self._fetchone("SELECT COUNT(*) AS c FROM meta_entity_aliases") or {}
            ).get("c", 0),
        }

    async def health(self) -> dict[str, Any]:
        try:
            migrator = MetaStoreMigrator(self, self._dialect)
            version = await migrator.get_current_version()
            return {
                "status": "healthy",
                "backend": "sqlite",
                "db_path": self._db_path,
                "schema_version": version,
            }
        except Exception as exc:
            return {
                "status": "unhealthy",
                "backend": "sqlite",
                "error": str(exc),
            }
