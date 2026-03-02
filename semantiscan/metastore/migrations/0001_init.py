# semantiscan/metastore/migrations/0001_init.py
"""Initial schema: meta_runs, meta_entities, meta_facts, meta_edges,
meta_chunks, meta_events.

Creates the complete MetaStore v2 schema as specified in §55.2.
Both SQLite and PostgreSQL DDL are provided with dialect-appropriate types.

References:
    - Spec §55.2: DDL — Portable Schema
    - Spec §55.3: Type Mappings
    - Spec §55.4: PostgreSQL-Specific Optimizations
    - Spec §67.2: Schema Version Table
"""

VERSION = 1
DESCRIPTION = "Create initial MetaStore v2 schema"

# =============================================================================
# SQLite DDL
# =============================================================================

SQLITE_UP = """
-- ──────────────────────────────────────────────────────────
-- meta_runs: Provenance audit trail
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_runs (
    run_id       TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    actor        TEXT,
    tool         TEXT,
    tool_version TEXT,
    started_at   TEXT,
    finished_at  TEXT,
    config_json  TEXT,
    notes        TEXT
);

-- ──────────────────────────────────────────────────────────
-- meta_entities: Knowledge graph nodes
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_entities (
    entity_id    TEXT PRIMARY KEY,
    entity_type  TEXT NOT NULL,
    natural_key  TEXT UNIQUE NOT NULL,
    pid          TEXT,
    created_at   TEXT
);

CREATE INDEX IF NOT EXISTS idx_entities_type
    ON meta_entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_entities_pid
    ON meta_entities(pid) WHERE pid IS NOT NULL;

-- ──────────────────────────────────────────────────────────
-- meta_facts: Append-only entity properties
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_facts (
    fact_id       TEXT PRIMARY KEY,
    entity_id     TEXT NOT NULL REFERENCES meta_entities(entity_id),
    key           TEXT NOT NULL,
    value_json    TEXT NOT NULL,
    namespace     TEXT NOT NULL,
    confidence    REAL,
    run_id        TEXT REFERENCES meta_runs(run_id),
    valid_from    TEXT,
    valid_to      TEXT,
    is_current    INTEGER DEFAULT 1,
    created_at    TEXT,
    evidence_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_facts_entity_key
    ON meta_facts(entity_id, key, is_current);
CREATE INDEX IF NOT EXISTS idx_facts_namespace
    ON meta_facts(key, namespace, is_current);
CREATE INDEX IF NOT EXISTS idx_facts_run
    ON meta_facts(run_id) WHERE run_id IS NOT NULL;

-- ──────────────────────────────────────────────────────────
-- meta_edges: Typed relationships between entities
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_edges (
    edge_id         TEXT PRIMARY KEY,
    src_entity_id   TEXT NOT NULL REFERENCES meta_entities(entity_id),
    rel_type        TEXT NOT NULL,
    dst_entity_id   TEXT NOT NULL REFERENCES meta_entities(entity_id),
    properties_json TEXT,
    namespace       TEXT NOT NULL,
    confidence      REAL,
    run_id          TEXT REFERENCES meta_runs(run_id),
    valid_from      TEXT,
    valid_to        TEXT,
    is_current      INTEGER DEFAULT 1,
    created_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_edges_src
    ON meta_edges(src_entity_id, rel_type, is_current);
CREATE INDEX IF NOT EXISTS idx_edges_dst
    ON meta_edges(dst_entity_id, rel_type, is_current);
CREATE INDEX IF NOT EXISTS idx_edges_run
    ON meta_edges(run_id) WHERE run_id IS NOT NULL;

-- ──────────────────────────────────────────────────────────
-- meta_chunks: Fast chunk ↔ entity linkage
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_chunks (
    chunk_id         TEXT PRIMARY KEY,
    chunk_entity_id  TEXT NOT NULL REFERENCES meta_entities(entity_id),
    chunk_pid        TEXT,
    repo_entity_id   TEXT,
    file_entity_id   TEXT,
    file_path        TEXT,
    language         TEXT,
    start_line       INTEGER,
    end_line         INTEGER,
    content_hash     TEXT,
    collection       TEXT,
    created_at       TEXT
);

CREATE INDEX IF NOT EXISTS idx_chunks_entity
    ON meta_chunks(chunk_entity_id);
CREATE INDEX IF NOT EXISTS idx_chunks_file
    ON meta_chunks(file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_collection
    ON meta_chunks(collection);

-- ──────────────────────────────────────────────────────────
-- meta_events: Event log for enrichment replay
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_events (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT REFERENCES meta_runs(run_id),
    event_type  TEXT NOT NULL,
    payload     TEXT,
    created_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_type
    ON meta_events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_run
    ON meta_events(run_id) WHERE run_id IS NOT NULL;
"""

SQLITE_DOWN = """
DROP TABLE IF EXISTS meta_events;
DROP TABLE IF EXISTS meta_chunks;
DROP TABLE IF EXISTS meta_edges;
DROP TABLE IF EXISTS meta_facts;
DROP TABLE IF EXISTS meta_entities;
DROP TABLE IF EXISTS meta_runs;
"""

# =============================================================================
# PostgreSQL DDL
# =============================================================================

POSTGRES_UP = """
-- ──────────────────────────────────────────────────────────
-- meta_runs: Provenance audit trail
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_runs (
    run_id       TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    actor        TEXT,
    tool         TEXT,
    tool_version TEXT,
    started_at   TIMESTAMPTZ,
    finished_at  TIMESTAMPTZ,
    config_json  JSONB,
    notes        TEXT
);

-- ──────────────────────────────────────────────────────────
-- meta_entities: Knowledge graph nodes
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_entities (
    entity_id    TEXT PRIMARY KEY,
    entity_type  TEXT NOT NULL,
    natural_key  TEXT UNIQUE NOT NULL,
    pid          TEXT,
    created_at   TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_entities_type
    ON meta_entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_entities_pid
    ON meta_entities(pid) WHERE pid IS NOT NULL;

-- ──────────────────────────────────────────────────────────
-- meta_facts: Append-only entity properties
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_facts (
    fact_id       TEXT PRIMARY KEY,
    entity_id     TEXT NOT NULL REFERENCES meta_entities(entity_id),
    key           TEXT NOT NULL,
    value_json    JSONB NOT NULL,
    namespace     TEXT NOT NULL,
    confidence    REAL,
    run_id        TEXT REFERENCES meta_runs(run_id),
    valid_from    TEXT,
    valid_to      TEXT,
    is_current    BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ,
    evidence_json JSONB
);

CREATE INDEX IF NOT EXISTS idx_facts_entity_key
    ON meta_facts(entity_id, key, is_current);
CREATE INDEX IF NOT EXISTS idx_facts_namespace
    ON meta_facts(key, namespace, is_current);
CREATE INDEX IF NOT EXISTS idx_facts_run
    ON meta_facts(run_id) WHERE run_id IS NOT NULL;

-- PostgreSQL-specific optimizations (§55.4)
CREATE INDEX IF NOT EXISTS idx_facts_value_gin
    ON meta_facts USING gin (value_json);
CREATE INDEX IF NOT EXISTS idx_facts_current
    ON meta_facts(entity_id, key) WHERE is_current = TRUE;

-- ──────────────────────────────────────────────────────────
-- meta_edges: Typed relationships between entities
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_edges (
    edge_id         TEXT PRIMARY KEY,
    src_entity_id   TEXT NOT NULL REFERENCES meta_entities(entity_id),
    rel_type        TEXT NOT NULL,
    dst_entity_id   TEXT NOT NULL REFERENCES meta_entities(entity_id),
    properties_json JSONB,
    namespace       TEXT NOT NULL,
    confidence      REAL,
    run_id          TEXT REFERENCES meta_runs(run_id),
    valid_from      TEXT,
    valid_to        TEXT,
    is_current      BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_edges_src
    ON meta_edges(src_entity_id, rel_type, is_current);
CREATE INDEX IF NOT EXISTS idx_edges_dst
    ON meta_edges(dst_entity_id, rel_type, is_current);
CREATE INDEX IF NOT EXISTS idx_edges_run
    ON meta_edges(run_id) WHERE run_id IS NOT NULL;

-- PostgreSQL-specific (§55.4)
CREATE INDEX IF NOT EXISTS idx_edges_props_gin
    ON meta_edges USING gin (properties_json);

-- ──────────────────────────────────────────────────────────
-- meta_chunks: Fast chunk ↔ entity linkage
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_chunks (
    chunk_id         TEXT PRIMARY KEY,
    chunk_entity_id  TEXT NOT NULL REFERENCES meta_entities(entity_id),
    chunk_pid        TEXT,
    repo_entity_id   TEXT,
    file_entity_id   TEXT,
    file_path        TEXT,
    language         TEXT,
    start_line       INTEGER,
    end_line         INTEGER,
    content_hash     TEXT,
    collection       TEXT,
    created_at       TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_chunks_entity
    ON meta_chunks(chunk_entity_id);
CREATE INDEX IF NOT EXISTS idx_chunks_file
    ON meta_chunks(file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_collection
    ON meta_chunks(collection);

-- ──────────────────────────────────────────────────────────
-- meta_events: Event log for enrichment replay
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_events (
    event_id    BIGSERIAL PRIMARY KEY,
    run_id      TEXT REFERENCES meta_runs(run_id),
    event_type  TEXT NOT NULL,
    payload     JSONB,
    created_at  TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_events_type
    ON meta_events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_run
    ON meta_events(run_id) WHERE run_id IS NOT NULL;
"""

POSTGRES_DOWN = """
DROP TABLE IF EXISTS meta_events;
DROP TABLE IF EXISTS meta_chunks;
DROP TABLE IF EXISTS meta_edges;
DROP TABLE IF EXISTS meta_facts;
DROP TABLE IF EXISTS meta_entities;
DROP TABLE IF EXISTS meta_runs;
"""
