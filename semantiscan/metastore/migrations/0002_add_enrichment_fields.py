# semantiscan/metastore/migrations/0002_add_enrichment_fields.py
"""Add enrichment tracking columns to meta_facts.

VERSION 2 was introduced in Phase 10 (Enrichment Framework) to track
which enrichers have processed each fact.  The actual schema changes
were folded into the v1_to_v2 data migration and 0004 alias migration,
so this migration is a no-op placeholder that preserves sequential
numbering for the migration history table.

Spec ref: §70.3 (Enrichment Data Model)
"""

VERSION = 2
DESCRIPTION = "Add enrichment tracking fields (folded into v1_to_v2)"

# No-op — changes were applied as part of the v1→v2 data migration.
SQLITE_UP = "-- 0002: enrichment fields (applied in v1_to_v2 migration)"
POSTGRES_UP = "-- 0002: enrichment fields (applied in v1_to_v2 migration)"

SQLITE_DOWN = "-- 0002 rollback: no-op (see v1_to_v2 rollback)"
POSTGRES_DOWN = "-- 0002 rollback: no-op (see v1_to_v2 rollback)"
