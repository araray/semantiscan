# semantiscan/metastore/migrations/0004_add_entity_aliases.py
"""Migration 0004: Add ``meta_entity_aliases`` table for entity resolution (§69).

The alias table stores alternate identifiers that point to canonical entities,
enabling the 3-tier resolution algorithm (natural_key → alias → PID → create).

References:
    - Spec §69.3: The Entity Alias Table
    - Spec §69.4: Resolution During Patch Application
"""

VERSION = 4
DESCRIPTION = "Add meta_entity_aliases table for entity resolution (§69)"

# =============================================================================
# SQLite DDL
# =============================================================================

SQLITE_UP = """
-- ──────────────────────────────────────────────────────────
-- meta_entity_aliases: alternate identifiers → canonical entity
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_entity_aliases (
    alias_id    TEXT PRIMARY KEY,
    entity_id   TEXT NOT NULL REFERENCES meta_entities(entity_id),
    alias_key   TEXT NOT NULL,
    alias_type  TEXT NOT NULL,   -- "natural_key", "fqn", "path", "pid", "custom"
    source_run  TEXT REFERENCES meta_runs(run_id),
    created_at  TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_alias_key
    ON meta_entity_aliases(alias_key, alias_type);

CREATE INDEX IF NOT EXISTS idx_alias_entity
    ON meta_entity_aliases(entity_id);
"""

SQLITE_DOWN = """
DROP INDEX IF EXISTS idx_alias_entity;
DROP INDEX IF EXISTS idx_alias_key;
DROP TABLE IF EXISTS meta_entity_aliases;
"""

# =============================================================================
# PostgreSQL DDL
# =============================================================================

POSTGRES_UP = """
-- ──────────────────────────────────────────────────────────
-- meta_entity_aliases: alternate identifiers → canonical entity
-- ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS meta_entity_aliases (
    alias_id    TEXT PRIMARY KEY,
    entity_id   TEXT NOT NULL REFERENCES meta_entities(entity_id),
    alias_key   TEXT NOT NULL,
    alias_type  TEXT NOT NULL,
    source_run  TEXT REFERENCES meta_runs(run_id),
    created_at  TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_alias_key
    ON meta_entity_aliases(alias_key, alias_type);

CREATE INDEX IF NOT EXISTS idx_alias_entity
    ON meta_entity_aliases(entity_id);
"""

POSTGRES_DOWN = """
DROP INDEX IF EXISTS idx_alias_entity;
DROP INDEX IF EXISTS idx_alias_key;
DROP TABLE IF EXISTS meta_entity_aliases;
"""
