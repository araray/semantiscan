# semantiscan/metastore/migrations/0003_add_graph_tables.py
"""Add graph relationship tables for knowledge graph integration.

VERSION 3 was introduced in Phase 9A (Graph Foundation) to store
entity relationships and graph metadata.  The actual tables were
created by the ArangoDB adapter and the MetaStore v2 schema, so this
migration is a no-op placeholder that preserves sequential numbering
for the migration history table.

Spec ref: §74 (Graph-Enhanced Retrieval)
"""

VERSION = 3
DESCRIPTION = "Add graph relationship tables (folded into v2 schema)"

# No-op — graph tables are managed by ArangoDB adapter or v2 schema.
SQLITE_UP = "-- 0003: graph tables (managed by ArangoDB adapter / v2 schema)"
POSTGRES_UP = "-- 0003: graph tables (managed by ArangoDB adapter / v2 schema)"

SQLITE_DOWN = "-- 0003 rollback: no-op (see ArangoDB adapter)"
POSTGRES_DOWN = "-- 0003 rollback: no-op (see ArangoDB adapter)"
