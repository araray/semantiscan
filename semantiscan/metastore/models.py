# semantiscan/metastore/models.py
"""
MetaStore v2 data models.

Defines the canonical Pydantic models for the MetaStore v2 knowledge graph.
These models map 1:1 to the database tables defined in §55 of the spec and
serve as the exchange format between the MetaStore drivers and application code.

Design Principles (§54.2):
    - Append-only: Facts/edges are never UPDATEd; superseded via ``is_current``.
    - Dual-backend parity: Models are backend-agnostic (no SQL-specific types).
    - Namespace isolation: Every fact/edge belongs to a namespace for priority
      resolution.

References:
    - Spec §55: MetaStore v2 Schema
    - Spec §55.3: Type Mappings
    - Spec §56: MetaStoreProtocol API
    - Spec §59: Patch API
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# =============================================================================
# ENUMERATIONS
# =============================================================================


class RunKind(str, Enum):
    """Types of MetaStore provenance runs (§55.2 meta_runs.kind)."""

    INGEST = "ingest"
    ENRICH = "enrich"
    IMPORT = "import"
    MANUAL = "manual"
    PATCH = "patch"
    MEMORY = "memory"


class EntityType(str, Enum):
    """Canonical entity types for the knowledge graph (§55.2, §95.3).

    Extensible — additional types may be added by enrichers.
    """

    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    FILE = "file"
    MODULE = "module"
    REPO = "repo"
    COMMIT = "commit"
    CHUNK = "chunk"
    SYMBOL = "symbol"
    MEMORY_ITEM = "memory_item"
    CONCEPT = "concept"
    CONVERSATION = "conversation"
    EPISODIC = "episodic"
    COMMUNITY = "community"


class RelationType(str, Enum):
    """Canonical edge/relationship types (§95.4 edge taxonomy)."""

    CONTAINS = "CONTAINS"
    DEFINES = "DEFINES"
    CALLS = "CALLS"
    IMPORTS = "IMPORTS"
    INHERITS = "INHERITS"
    IMPLEMENTS = "IMPLEMENTS"
    MENTIONS = "MENTIONS"
    DEPENDS_ON = "DEPENDS_ON"
    RELATED_TO = "RELATED_TO"
    DERIVED_FROM = "DERIVED_FROM"
    SUPERSEDES = "SUPERSEDES"
    CONTRADICTS = "CONTRADICTS"
    DUPLICATE_OF = "DUPLICATE_OF"
    SAME_AS = "SAME_AS"
    COMMITTED_IN = "COMMITTED_IN"
    AUTHORED_BY = "AUTHORED_BY"
    MEMBER_OF = "MEMBER_OF"
    PARENT_COMMUNITY = "PARENT_COMMUNITY"


class FactMode(str, Enum):
    """Modes for fact insertion (§56.1 put_facts)."""

    APPEND = "append"
    REPLACE_KEY = "replace_key"
    REPLACE_NS = "replace_ns"


class Namespace(str, Enum):
    """Fact/edge namespaces with resolution priority (§57).

    Priority order (highest → lowest):
        human > policy > sast > parser > git > llm > default
    """

    HUMAN = "human"
    POLICY = "policy"
    SAST = "sast"
    PARSER = "parser"
    GIT = "git"
    LLM = "llm"
    DEFAULT = "default"
    SYSTEM = "system"
    LEGACY = "legacy"


# Namespace priority for resolution — higher number wins (§57).
NAMESPACE_PRIORITY: dict[str, int] = {
    "human": 100,
    "policy": 90,
    "sast": 80,
    "parser": 70,
    "git": 60,
    "llm": 50,
    "default": 10,
    "system": 5,
    "legacy": 1,
}


def namespace_priority(ns: str) -> int:
    """Return the resolution priority for a namespace string.

    Unknown namespaces get priority 0 (lowest).

    Args:
        ns: Namespace identifier.

    Returns:
        Integer priority (higher wins in conflict resolution).
    """
    return NAMESPACE_PRIORITY.get(ns, 0)


# =============================================================================
# HELPERS
# =============================================================================


def _new_uuid() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())


def _utc_now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# TABLE MODELS
# =============================================================================


class MetaRun(BaseModel):
    """Provenance record for a MetaStore write operation (§55.2 meta_runs).

    Every batch of writes (facts, edges, entities) is associated with a run.
    This provides complete audit trail: who wrote what, when, and why.
    """

    run_id: str = Field(default_factory=_new_uuid)
    kind: str = Field(description="Run type: ingest, enrich, import, manual, patch, memory")
    actor: str | None = Field(default=None, description='e.g. "agent:llm", "user:alice"')
    tool: str | None = Field(default=None, description='e.g. "tree-sitter", "semantiscan"')
    tool_version: str | None = None
    started_at: str = Field(default_factory=_utc_now_iso)
    finished_at: str | None = None
    config_json: dict[str, Any] | None = Field(
        default=None, description="Run configuration snapshot"
    )
    notes: str | None = None


class MetaEntity(BaseModel):
    """Knowledge graph node (§55.2 meta_entities).

    Entities are the fundamental nodes in the MetaStore graph.  Each entity
    has a deterministic ``natural_key`` (hierarchical, human-readable) and
    an optional ``pid`` (structural hash for rename stability).

    Natural key format examples:
        - ``repo:myrepo/file:src/main.py``
        - ``repo:myrepo/file:src/main.py/class:Foo/method:bar``
        - ``commit:abc123def``
    """

    entity_id: str = Field(default_factory=_new_uuid)
    entity_type: str = Field(description="function, class, file, module, repo, commit, chunk, ...")
    natural_key: str = Field(description="Deterministic hierarchical key")
    pid: str | None = Field(default=None, description="Stable positional ID (AST hash)")
    created_at: str = Field(default_factory=_utc_now_iso)


class MetaFact(BaseModel):
    """Append-only property of an entity (§55.2 meta_facts).

    Facts are the primary mechanism for attaching metadata to entities.
    They support:
      - Multi-namespace provenance (each source writes its own namespace)
      - Temporal validity (``valid_from`` / ``valid_to``)
      - Confidence scoring
      - Priority-based resolution via namespace hierarchy
    """

    fact_id: str = Field(default_factory=_new_uuid)
    entity_id: str
    key: str = Field(description='Dot-separated key: "code.language", "git.commit.hash"')
    value_json: Any = Field(description="JSON-serializable value")
    namespace: str = Field(default="default", description="Source namespace for resolution")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    run_id: str | None = None
    valid_from: str | None = Field(default=None, description="Commit SHA or ISO timestamp")
    valid_to: str | None = Field(default=None, description="NULL = still current")
    is_current: bool = Field(default=True)
    created_at: str = Field(default_factory=_utc_now_iso)
    evidence_json: dict[str, Any] | None = None


class MetaEdge(BaseModel):
    """Typed, directional relationship between entities (§55.2 meta_edges).

    Edges are the graph connections in the MetaStore knowledge graph.
    They carry the same namespace/temporal/confidence semantics as facts.
    """

    edge_id: str = Field(default_factory=_new_uuid)
    src_entity_id: str
    rel_type: str = Field(description="DEFINES, CALLS, IMPORTS, CONTAINS, ...")
    dst_entity_id: str
    properties_json: dict[str, Any] | None = None
    namespace: str = Field(default="default")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    run_id: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    is_current: bool = Field(default=True)
    created_at: str = Field(default_factory=_utc_now_iso)


class MetaChunk(BaseModel):
    """Fast chunk lookup with entity linkage (§55.2 meta_chunks).

    Links vector-store chunks to the MetaStore knowledge graph.
    """

    chunk_id: str
    chunk_entity_id: str
    chunk_pid: str | None = None
    repo_entity_id: str | None = None
    file_entity_id: str | None = None
    file_path: str | None = None
    language: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    content_hash: str | None = None
    collection: str | None = None
    created_at: str = Field(default_factory=_utc_now_iso)


class MetaEvent(BaseModel):
    """Event log entry for enrichment replay (§55.2 meta_events).

    Events form the append-only audit log for all MetaStore mutations.
    Enrichers can replay events to backfill derived metadata.
    """

    event_id: int | None = Field(default=None, description="Auto-assigned by DB")
    run_id: str | None = None
    event_type: str = Field(description="CHUNK_INGESTED, ENTITY_CREATED, ...")
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)


# =============================================================================
# PATCH MODEL (§59)
# =============================================================================


class PatchRun(BaseModel):
    """Run metadata within a patch (§59.2)."""

    kind: str = "patch"
    actor: str | None = None
    tool: str | None = None
    tool_version: str | None = None
    config: dict[str, Any] | None = None


class PatchEntity(BaseModel):
    """Entity descriptor within a patch (§59.2)."""

    entity_type: str
    natural_key: str
    pid: str | None = None


class PatchFact(BaseModel):
    """Fact descriptor within a patch (§59.2).

    Uses ``entity`` (natural_key) rather than ``entity_id`` — the MetaStore
    resolves natural keys to entity_ids during patch application.
    """

    entity: str  # natural_key — resolved to entity_id during apply
    namespace: str = "default"
    key: str
    value: Any  # JSON-serializable
    confidence: float | None = None
    evidence: dict[str, Any] | None = None
    valid_from: str | None = None
    valid_to: str | None = None


class PatchEdge(BaseModel):
    """Edge descriptor within a patch (§59.2)."""

    src: str  # natural_key — resolved during apply
    rel: str  # RelationType value
    dst: str  # natural_key — resolved during apply
    confidence: float | None = None
    properties: dict[str, Any] | None = None
    namespace: str = "default"
    valid_from: str | None = None
    valid_to: str | None = None


class PatchUpserts(BaseModel):
    """Upsert payload within a patch (§59.2)."""

    entities: list[PatchEntity] = Field(default_factory=list)
    facts: list[PatchFact] = Field(default_factory=list)
    edges: list[PatchEdge] = Field(default_factory=list)


class MetaPatch(BaseModel):
    """Complete MetaStore patch document (§59.2).

    Patches are the portable, auditable unit of metadata exchange.
    """

    version: str = "2.0"
    run: PatchRun = Field(default_factory=PatchRun)
    upserts: PatchUpserts = Field(default_factory=PatchUpserts)


# =============================================================================
# QUERY / RESULT MODELS
# =============================================================================


class ResolvedFact(BaseModel):
    """A single fact after namespace priority resolution (§57)."""

    key: str
    value: Any
    namespace: str
    confidence: float | None = None
    fact_id: str | None = None


class TraversalNode(BaseModel):
    """A node discovered during graph traversal."""

    entity_id: str
    natural_key: str
    entity_type: str
    rel_type: str
    direction: str  # "outgoing" | "incoming"
    depth: int
    confidence: float | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class MetaStoreStats(BaseModel):
    """Aggregate statistics from the MetaStore."""

    entity_count: int = 0
    fact_count: int = 0
    edge_count: int = 0
    event_count: int = 0
    run_count: int = 0
    chunk_count: int = 0
    entity_types: dict[str, int] = Field(default_factory=dict)
    edge_types: dict[str, int] = Field(default_factory=dict)
    namespaces: dict[str, int] = Field(default_factory=dict)
