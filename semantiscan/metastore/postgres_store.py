# semantiscan/metastore/postgres_store.py
"""
PostgreSQL implementation of MetaStoreProtocol.

Uses asyncpg for async operation.  JSON values are stored as ``JSONB``
for GIN-indexable queries.  Booleans are native PostgreSQL ``BOOLEAN``.

The driver mirrors ``SqliteMetaStore`` in observable behavior but uses
PostgreSQL-specific features:
    - ``JSONB`` with GIN indexes for value_json queries
    - ``TIMESTAMPTZ`` for proper timezone handling
    - ``$N`` positional placeholders
    - Partial indexes for ``is_current = TRUE``

Requires: ``pip install asyncpg``

References:
    - Spec §55.4: PostgreSQL-Specific Optimizations
    - Spec §56: MetaStoreProtocol
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

try:
    import asyncpg
except ImportError:
    asyncpg = None  # type: ignore[assignment]

from .dialect import SqlDialect, decode_json, encode_json
from .memory_rows import memory_text_query, memory_text_row
from .migrator import MetaStoreMigrator
from .models import namespace_priority
from .protocol import MetaStoreProtocol

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    """Return current UTC time as a datetime object.

    Note: asyncpg requires native datetime objects for TIMESTAMPTZ columns.
    Unlike the SQLite driver (which returns ISO strings for TEXT columns),
    this must return a datetime instance, not a string.
    """
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid.uuid4())


class PostgresMetaStore(MetaStoreProtocol):
    """PostgreSQL-backed Metadata Store v2.

    Uses asyncpg connection pool for high-concurrency access.

    Args:
        dsn: PostgreSQL connection string.
            Example: ``"postgresql://user:pass@localhost:5432/semantiscan"``
        pool_min: Minimum pool size (default 2).
        pool_max: Maximum pool size (default 10).

    Example:
        >>> store = PostgresMetaStore("postgresql://localhost/test")
        >>> await store.ensure_schema()
        >>> run_id = await store.begin_run("ingest", "user:alice", "semantiscan")
    """

    def __init__(
        self,
        dsn: str,
        pool_min: int = 2,
        pool_max: int = 10,
    ) -> None:
        if asyncpg is None:
            raise ImportError("asyncpg is required for PostgresMetaStore")
        self._dsn = dsn
        self._pool_min = pool_min
        self._pool_max = pool_max
        self._pool: asyncpg.Pool | None = None
        self._dialect = SqlDialect.POSTGRES

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self._dsn,
                min_size=self._pool_min,
                max_size=self._pool_max,
            )
        return self._pool

    async def _fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        rows = await pool.fetch(sql, *args)
        return [dict(r) for r in rows]

    async def _fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        pool = await self._get_pool()
        row = await pool.fetchrow(sql, *args)
        return dict(row) if row else None

    async def _exec(self, sql: str, *args: Any) -> str:
        pool = await self._get_pool()
        return await pool.execute(sql, *args)

    async def _fetchval(self, sql: str, *args: Any) -> Any:
        pool = await self._get_pool()
        return await pool.fetchval(sql, *args)

    # ------------------------------------------------------------------
    # MigrationDriver interface
    # ------------------------------------------------------------------

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        await self._exec(sql, *params)

    async def execute_script(self, sql: str) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(sql)

    async def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        return await self._fetchrow(sql, *params)

    async def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        return await self._fetch(sql, *params)

    # ------------------------------------------------------------------
    # Schema lifecycle
    # ------------------------------------------------------------------

    async def ensure_schema(self) -> None:
        migrator = MetaStoreMigrator(self, self._dialect)
        await migrator.ensure_version_table()
        applied = await migrator.apply_pending()
        if applied:
            logger.info("Applied %d MetaStore migrations: %s", len(applied), applied)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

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
        config_json = json.dumps(config) if config else None
        await self._exec(
            "INSERT INTO meta_runs (run_id, kind, actor, tool, started_at, config_json) "
            "VALUES ($1, $2, $3, $4, $5, $6::jsonb)",
            run_id,
            kind,
            actor,
            tool,
            _utc_now(),
            config_json,
        )
        return run_id

    async def finish_run(self, run_id: str, notes: str | None = None) -> None:
        await self._exec(
            "UPDATE meta_runs SET finished_at = $1, notes = $2 WHERE run_id = $3",
            _utc_now(),
            notes,
            run_id,
        )

    # ------------------------------------------------------------------
    # Entity operations
    # ------------------------------------------------------------------

    async def upsert_entities(self, entities: list[dict[str, Any]]) -> list[str]:
        result_ids: list[str] = []
        for ent in entities:
            natural_key = ent["natural_key"]
            existing = await self._fetchrow(
                "SELECT entity_id FROM meta_entities WHERE natural_key = $1",
                natural_key,
            )
            if existing:
                result_ids.append(existing["entity_id"])
            else:
                entity_id = ent.get("entity_id") or _new_id()
                await self._exec(
                    "INSERT INTO meta_entities "
                    "(entity_id, entity_type, natural_key, pid, created_at) "
                    "VALUES ($1, $2, $3, $4, $5)",
                    entity_id,
                    ent["entity_type"],
                    natural_key,
                    ent.get("pid"),
                    _utc_now(),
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
        return result_ids

    async def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        return await self._fetchrow("SELECT * FROM meta_entities WHERE entity_id = $1", entity_id)

    async def get_entity_by_key(self, natural_key: str) -> dict[str, Any] | None:
        return await self._fetchrow(
            "SELECT * FROM meta_entities WHERE natural_key = $1", natural_key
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
        idx = 1

        if entity_type:
            conditions.append(f"e.entity_type = ${idx}")
            params.append(entity_type)
            idx += 1
        if text:
            conditions.append(f"e.natural_key LIKE ${idx}")
            params.append(f"%{text}%")
            idx += 1
        if keys:
            for k, v in keys.items():
                conditions.append(
                    f"EXISTS (SELECT 1 FROM meta_facts f "
                    f"WHERE f.entity_id = e.entity_id AND f.key = ${idx} "
                    f"AND f.value_json = ${idx + 1}::jsonb AND f.is_current = TRUE)"
                )
                params.extend([k, json.dumps(v)])
                idx += 2

        where = " AND ".join(conditions) if conditions else "TRUE"
        params.append(limit)
        return await self._fetch(
            f"SELECT e.* FROM meta_entities e WHERE {where} "
            f"ORDER BY e.created_at DESC LIMIT ${idx}",
            *params,
        )

    async def iter_memory_text(self, tenant_id: str, workspace_id: str) -> AsyncIterator[tuple[str, str, str]]:
        """Stream current body and summary facts for scoped memory recall."""
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction(readonly=True):
            async for row in conn.cursor(memory_text_query(self._dialect), tenant_id, workspace_id):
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
            raw_value = fact.get("value", fact.get("value_json"))
            value_json = encode_json(raw_value, self._dialect)

            if mode == "replace_key":
                await self._exec(
                    "UPDATE meta_facts SET is_current = FALSE "
                    "WHERE entity_id = $1 AND key = $2 AND is_current = TRUE",
                    entity_id,
                    key,
                )
            elif mode == "replace_ns":
                await self._exec(
                    "UPDATE meta_facts SET is_current = FALSE "
                    "WHERE entity_id = $1 AND key = $2 AND namespace = $3 AND is_current = TRUE",
                    entity_id,
                    key,
                    namespace,
                )

            fact_id = fact.get("fact_id") or _new_id()
            evidence = fact.get("evidence") or fact.get("evidence_json")
            evidence_str = json.dumps(evidence) if evidence else None

            await self._exec(
                "INSERT INTO meta_facts "
                "(fact_id, entity_id, key, value_json, namespace, confidence, "
                " run_id, valid_from, valid_to, is_current, created_at, evidence_json) "
                "VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8, $9, TRUE, $10, $11::jsonb)",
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
        return fact_ids

    async def get_facts(
        self,
        entity_id: str,
        keys: list[str] | None = None,
        namespace: str | None = None,
        as_of: str | None = None,
        current_only: bool = True,
    ) -> list[dict[str, Any]]:
        conditions = ["entity_id = $1"]
        params: list[Any] = [entity_id]
        idx = 2

        if current_only:
            conditions.append("is_current = TRUE")
        if namespace:
            conditions.append(f"namespace = ${idx}")
            params.append(namespace)
            idx += 1
        if keys:
            ph = ", ".join(f"${idx + i}" for i in range(len(keys)))
            conditions.append(f"key IN ({ph})")
            params.extend(keys)
            idx += len(keys)
        if as_of:
            conditions.append(f"(valid_from IS NULL OR valid_from <= ${idx})")
            params.append(as_of)
            idx += 1
            conditions.append(f"(valid_to IS NULL OR valid_to > ${idx})")
            params.append(as_of)
            idx += 1

        where = " AND ".join(conditions)
        rows = await self._fetch(
            f"SELECT * FROM meta_facts WHERE {where} ORDER BY key, namespace",
            *params,
        )
        for row in rows:
            row["value_json"] = decode_json(row.get("value_json"))
            row["evidence_json"] = decode_json(row.get("evidence_json"))
        return rows

    async def get_resolved_facts(
        self,
        entity_ids: list[str],
        keys: list[str] | None = None,
        as_of: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for eid in entity_ids:
            facts = await self.get_facts(eid, keys=keys, as_of=as_of, current_only=True)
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
                            f.get("created_at") or datetime.min.replace(tzinfo=UTC),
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
            row = await self._fetchrow(
                "SELECT * FROM meta_chunks WHERE chunk_id = $1", cid
            )
            if row:
                resolved = await self.get_resolved_facts([row["chunk_entity_id"]])
                base = {
                    key: value.isoformat() if isinstance(value, datetime) else value
                    for key, value in row.items()
                    if value is not None
                }
                result[cid] = {**base, **resolved.get(row["chunk_entity_id"], {})}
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
                await self._exec(
                    "UPDATE meta_edges SET is_current = FALSE "
                    "WHERE src_entity_id = $1 AND rel_type = $2 AND dst_entity_id = $3 "
                    "AND is_current = TRUE",
                    src,
                    rel,
                    dst,
                )

            edge_id = edge.get("edge_id") or _new_id()
            props = edge.get("properties") or edge.get("properties_json")
            props_str = json.dumps(props) if props else None

            await self._exec(
                "INSERT INTO meta_edges "
                "(edge_id, src_entity_id, rel_type, dst_entity_id, "
                " properties_json, namespace, confidence, run_id, "
                " valid_from, valid_to, is_current, created_at) "
                "VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7, $8, $9, $10, TRUE, $11)",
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
            )
            edge_ids.append(edge_id)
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
        idx = 1

        if direction == "outgoing":
            conditions.append(f"src_entity_id = ${idx}")
            params.append(entity_id)
            idx += 1
        elif direction == "incoming":
            conditions.append(f"dst_entity_id = ${idx}")
            params.append(entity_id)
            idx += 1
        else:
            conditions.append(f"(src_entity_id = ${idx} OR dst_entity_id = ${idx + 1})")
            params.extend([entity_id, entity_id])
            idx += 2

        if current_only:
            conditions.append("is_current = TRUE")
        if rel_types:
            ph = ", ".join(f"${idx + i}" for i in range(len(rel_types)))
            conditions.append(f"rel_type IN ({ph})")
            params.extend(rel_types)
            idx += len(rel_types)

        where = " AND ".join(conditions)
        rows = await self._fetch(
            f"SELECT * FROM meta_edges WHERE {where} ORDER BY created_at DESC",
            *params,
        )
        for row in rows:
            row["properties_json"] = decode_json(row.get("properties_json"))
        return rows

    async def traverse(
        self,
        entity_id: str,
        rel_types: list[str] | None = None,
        depth: int = 1,
        direction: str = "outgoing",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if direction == "both":
            return await self._traverse_both(entity_id, rel_types, depth, limit)

        if direction == "outgoing":
            edge_join_seed = "e.src_entity_id = $1"
            next_id = "e.dst_entity_id"
            edge_join_recurse = "e.src_entity_id = t.entity_id"
        else:
            edge_join_seed = "e.dst_entity_id = $1"
            next_id = "e.src_entity_id"
            edge_join_recurse = "e.dst_entity_id = t.entity_id"

        rel_filter = ""
        params: list[Any] = [entity_id]
        idx = 2
        if rel_types:
            ph = ", ".join(f"${idx + i}" for i in range(len(rel_types)))
            rel_filter = f"AND e.rel_type IN ({ph})"
            params.extend(rel_types)
            idx += len(rel_types)

        params.extend([depth, entity_id, limit])

        sql = f"""
        WITH RECURSIVE traversal(entity_id, natural_key, entity_type, rel_type,
                                  direction, depth, confidence, properties_json) AS (
            SELECT
                n.entity_id, n.natural_key, n.entity_type,
                e.rel_type, '{direction}'::TEXT, 1, e.confidence, e.properties_json
            FROM meta_edges e
            JOIN meta_entities n ON n.entity_id = {next_id}
            WHERE {edge_join_seed}
              AND e.is_current = TRUE
              {rel_filter}

            UNION ALL

            SELECT
                n.entity_id, n.natural_key, n.entity_type,
                e.rel_type, '{direction}'::TEXT, t.depth + 1,
                e.confidence, e.properties_json
            FROM traversal t
            JOIN meta_edges e ON {edge_join_recurse}
              AND e.is_current = TRUE
              {rel_filter}
            JOIN meta_entities n ON n.entity_id = {next_id}
            WHERE t.depth < ${idx}
              AND n.entity_id != ${idx + 1}
        )
        SELECT DISTINCT * FROM traversal LIMIT ${idx + 2}
        """

        rows = await self._fetch(sql, *params)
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
        outgoing = await self.traverse(entity_id, rel_types, depth, "outgoing", limit)
        incoming = await self.traverse(entity_id, rel_types, depth, "incoming", limit)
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
            await self._exec(
                "INSERT INTO meta_chunks "
                "(chunk_id, chunk_entity_id, chunk_pid, repo_entity_id, "
                " file_entity_id, file_path, language, start_line, end_line, "
                " content_hash, collection, created_at) "
                "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12) "
                "ON CONFLICT (chunk_id) DO UPDATE SET "
                "chunk_entity_id = EXCLUDED.chunk_entity_id, "
                "chunk_pid = EXCLUDED.chunk_pid, "
                "file_path = EXCLUDED.file_path, "
                "language = EXCLUDED.language",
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
            )

    # ------------------------------------------------------------------
    # Patch API (§59) — delegates to shared logic
    # ------------------------------------------------------------------

    async def apply_patch(
        self,
        patch: dict[str, Any],
        run_id: str | None = None,
    ) -> dict[str, Any]:
        # Same logic as SqliteMetaStore — factored identically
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
            # Idempotency check
            deduped = []
            for fd in fact_dicts:
                value_str = encode_json(fd["value"], self._dialect)
                existing = await self._fetchrow(
                    "SELECT fact_id FROM meta_facts "
                    "WHERE entity_id = $1 AND key = $2 AND namespace = $3 "
                    "AND value_json = $4::jsonb AND run_id = $5 AND is_current = TRUE",
                    fd["entity_id"],
                    fd["key"],
                    fd["namespace"],
                    value_str,
                    run_id,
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
            deduped_edges = []
            for ed in edge_dicts:
                existing = await self._fetchrow(
                    "SELECT edge_id FROM meta_edges "
                    "WHERE src_entity_id = $1 AND rel_type = $2 AND dst_entity_id = $3 "
                    "AND namespace = $4 AND run_id = $5 AND is_current = TRUE",
                    ed["src_entity_id"],
                    ed["rel_type"],
                    ed["dst_entity_id"],
                    ed["namespace"],
                    run_id,
                )
                if not existing:
                    deduped_edges.append(ed)
            if deduped_edges:
                await self.put_edges(deduped_edges, mode="append")
                edges_count = len(deduped_edges)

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
        run_row = await self._fetchrow("SELECT * FROM meta_runs WHERE run_id = $1", run_id)
        if not run_row:
            raise ValueError(f"Run not found: {run_id}")

        facts = await self._fetch(
            "SELECT f.*, e.natural_key FROM meta_facts f "
            "JOIN meta_entities e ON e.entity_id = f.entity_id "
            "WHERE f.run_id = $1",
            run_id,
        )
        edges = await self._fetch(
            "SELECT ed.*, src.natural_key AS src_key, dst.natural_key AS dst_key "
            "FROM meta_edges ed "
            "JOIN meta_entities src ON src.entity_id = ed.src_entity_id "
            "JOIN meta_entities dst ON dst.entity_id = ed.dst_entity_id "
            "WHERE ed.run_id = $1",
            run_id,
        )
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
        event_id = await self._fetchval(
            "INSERT INTO meta_events (run_id, event_type, payload, created_at) "
            "VALUES ($1, $2, $3::jsonb, $4) RETURNING event_id",
            run_id,
            event_type,
            json.dumps(payload),
            _utc_now(),
        )
        return event_id or 0

    async def get_events(
        self,
        event_type: str | None = None,
        since_event_id: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1
        if event_type:
            conditions.append(f"event_type = ${idx}")
            params.append(event_type)
            idx += 1
        if since_event_id is not None:
            conditions.append(f"event_id > ${idx}")
            params.append(since_event_id)
            idx += 1
        where = " AND ".join(conditions) if conditions else "TRUE"
        params.append(limit)
        rows = await self._fetch(
            f"SELECT * FROM meta_events WHERE {where} ORDER BY event_id ASC LIMIT ${idx}",
            *params,
        )
        for row in rows:
            row["payload"] = decode_json(row.get("payload"))
        return rows

    # ------------------------------------------------------------------
    # Entity alias resolution (§69)
    # ------------------------------------------------------------------

    async def _find_alias(self, alias_key: str) -> dict[str, Any] | None:
        """Look up an entity_id by alias key (any alias_type)."""
        return await self._fetchrow(
            "SELECT * FROM meta_entity_aliases WHERE alias_key = $1 LIMIT 1",
            alias_key,
        )

    async def _create_alias(
        self,
        entity_id: str,
        alias_key: str,
        alias_type: str,
        source_run: str | None = None,
    ) -> str:
        """Insert a new alias row, ignoring unique-key conflicts."""
        alias_id = _new_id()
        await self._exec(
            "INSERT INTO meta_entity_aliases "
            "(alias_id, entity_id, alias_key, alias_type, source_run, created_at) "
            "VALUES ($1, $2, $3, $4, $5, $6) "
            "ON CONFLICT (alias_key, alias_type) DO NOTHING",
            alias_id,
            entity_id,
            alias_key,
            alias_type,
            source_run,
            _utc_now(),
        )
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
        3. PID match for code entities — registers alias on match.
        4. Create new entity.
        """
        _code_types = frozenset({"function", "class", "method", "chunk"})

        # 1. Exact natural_key
        row = await self._fetchrow(
            "SELECT entity_id FROM meta_entities WHERE natural_key = $1",
            natural_key,
        )
        if row:
            return row["entity_id"]

        # 2. Alias lookup
        alias = await self._find_alias(natural_key)
        if alias:
            return alias["entity_id"]

        # 3. PID match (code entities only)
        if pid and entity_type in _code_types:
            pid_row = await self._fetchrow(
                "SELECT entity_id FROM meta_entities WHERE pid = $1 AND entity_type = $2 LIMIT 1",
                pid,
                entity_type,
            )
            if pid_row:
                matched_id = pid_row["entity_id"]
                await self._create_alias(
                    entity_id=matched_id,
                    alias_key=natural_key,
                    alias_type="natural_key",
                    source_run=source_run,
                )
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
        """Return all alias rows for a canonical entity."""
        return await self._fetch(
            "SELECT * FROM meta_entity_aliases WHERE entity_id = $1 ORDER BY created_at",
            entity_id,
        )

    # ------------------------------------------------------------------
    # Statistics & health
    # ------------------------------------------------------------------

    async def get_stats(self) -> dict[str, Any]:
        entity_count = await self._fetchval("SELECT COUNT(*) FROM meta_entities") or 0
        fact_count = (
            await self._fetchval("SELECT COUNT(*) FROM meta_facts WHERE is_current = TRUE") or 0
        )
        edge_count = (
            await self._fetchval("SELECT COUNT(*) FROM meta_edges WHERE is_current = TRUE") or 0
        )
        event_count = await self._fetchval("SELECT COUNT(*) FROM meta_events") or 0
        run_count = await self._fetchval("SELECT COUNT(*) FROM meta_runs") or 0
        chunk_count = await self._fetchval("SELECT COUNT(*) FROM meta_chunks") or 0

        type_rows = await self._fetch(
            "SELECT entity_type, COUNT(*) AS c FROM meta_entities GROUP BY entity_type"
        )
        entity_types = {r["entity_type"]: r["c"] for r in type_rows}

        edge_rows = await self._fetch(
            "SELECT rel_type, COUNT(*) AS c FROM meta_edges WHERE is_current = TRUE GROUP BY rel_type"
        )
        edge_types = {r["rel_type"]: r["c"] for r in edge_rows}

        ns_rows = await self._fetch(
            "SELECT namespace, COUNT(*) AS c FROM meta_facts WHERE is_current = TRUE GROUP BY namespace"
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
        }

    async def health(self) -> dict[str, Any]:
        try:
            migrator = MetaStoreMigrator(self, self._dialect)
            version = await migrator.get_current_version()
            return {
                "status": "healthy",
                "backend": "postgres",
                "schema_version": version,
            }
        except Exception as exc:
            return {
                "status": "unhealthy",
                "backend": "postgres",
                "error": str(exc),
            }
