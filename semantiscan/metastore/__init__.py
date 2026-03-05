# semantiscan/metastore/__init__.py
"""
Metadata Store v2 — Knowledge graph for code and memory metadata.

The MetaStore is the central metadata system for Semantiscan.  It stores
entities (code symbols, files, repos, memory items), facts (append-only
properties with namespace resolution), and edges (typed relationships)
in a dual-backend knowledge graph.

Quick start::

    from semantiscan.metastore import SqliteMetaStore

    store = SqliteMetaStore(":memory:")
    await store.ensure_schema()

    run_id = await store.begin_run("ingest", "user:alice", "semantiscan")
    [eid] = await store.upsert_entities([
        {"entity_type": "function", "natural_key": "repo:my/file:main.py/fn:hello"}
    ])
    await store.put_facts([
        {"entity_id": eid, "key": "code.language", "value": "python", "namespace": "parser"}
    ])
    await store.finish_run(run_id)
    await store.close()

Architecture (§54):
    - **Protocol-first**: ``MetaStoreProtocol`` defines the contract.
    - **Dual-backend parity**: ``SqliteMetaStore`` and ``PostgresMetaStore``
      pass identical parametrized tests.
    - **Append-only**: Facts/edges are never updated in place.
    - **Namespace resolution**: Conflicts resolved by deterministic priority.

References:
    - Spec §54–65: MetaStore v2 Design
    - Spec §67: Schema Lifecycle & Migrations
"""

from .dialect import SqlDialect
from .migrator import MetaStoreMigrator
from .models import (
    NAMESPACE_PRIORITY,
    EntityType,
    FactMode,
    MetaChunk,
    MetaEdge,
    MetaEntity,
    MetaEvent,
    MetaFact,
    MetaPatch,
    MetaRun,
    MetaStoreStats,
    Namespace,
    PatchEdge,
    PatchEntity,
    PatchFact,
    PatchRun,
    PatchUpserts,
    RelationType,
    ResolvedFact,
    TraversalNode,
    namespace_priority,
)
from .pid import PIDGenerator
from .protocol import MetaStoreProtocol
from .sqlite_store import SqliteMetaStore

# PostgresMetaStore imported lazily to avoid hard asyncpg dependency
try:
    from .postgres_store import PostgresMetaStore
except ImportError:
    PostgresMetaStore = None  # type: ignore[assignment, misc]

# Enrichment framework (§70–72) — always available
from .enrichment import (
    EnricherProtocol,
    EnrichmentConfig,
    EnrichmentError,
    EnrichmentManager,
    EnrichmentResult,
    EnrichmentRunStats,
)

__all__ = [
    # Protocol
    "MetaStoreProtocol",
    # Implementations
    "SqliteMetaStore",
    "PostgresMetaStore",
    # Infrastructure
    "MetaStoreMigrator",
    "SqlDialect",
    "PIDGenerator",
    # Models — entities
    "MetaRun",
    "MetaEntity",
    "MetaFact",
    "MetaEdge",
    "MetaChunk",
    "MetaEvent",
    "MetaStoreStats",
    "ResolvedFact",
    "TraversalNode",
    # Models — patch
    "MetaPatch",
    "PatchRun",
    "PatchEntity",
    "PatchFact",
    "PatchEdge",
    "PatchUpserts",
    # Enums
    "EntityType",
    "FactMode",
    "Namespace",
    "RelationType",
    # Functions
    "namespace_priority",
    "NAMESPACE_PRIORITY",
    # Enrichment framework (§70–72)
    "EnrichmentManager",
    "EnrichmentConfig",
    "EnricherProtocol",
    "EnrichmentResult",
    "EnrichmentRunStats",
    "EnrichmentError",
]
