# semantiscan/memory/models.py
"""
Memory System Data Models — Phase 7C (§80).

Canonical Pydantic models for the cognitive memory system.  These define
the contract between ``MemoryService``, ``MetaStoreProtocol``, and the
vector store.  They are backend-agnostic — no SQL, no vector-library
imports.

Decision Log:
    D1: MemoryItem maps to one ``meta_entities`` row + N ``meta_facts``
        rows + one vector document.  No separate memory database (§79.2).
    D3: ``tier`` and ``kind`` are enum fields here but stored as facts
        (``memory.tier``, ``memory.kind``) in MetaStore — tiers are
        *policies*, not separate tables (§79.2).
    D6: ``content_hash`` enables deduplication via SHA-256 of normalized
        text (§84.2).

References:
    - Spec §80: Memory Data Models
    - Spec §82: Dual-Plane Storage
    - Spec §84: Memory Intake & Classification
"""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# =============================================================================
# ENUMS
# =============================================================================


class MemoryKind(str, Enum):
    """Memory lifetime classification (§80.1).

    Determines TTL policy, consolidation eligibility, and storage behavior.
    Maps directly to the ``memory.kind`` fact in MetaStore.

    Decision: Three kinds, not two — ephemeral exists to support session-
    scoped scratch data that auto-expires without manual cleanup.
    """

    EPHEMERAL = "ephemeral"
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"


class MemoryTier(str, Enum):
    """Conceptual memory tier (§80.1, §81).

    Decision: Four tiers (not three).  Working memory is in-process only
    and never persisted to MetaStore/vector.  The three persisted tiers
    (core, episodic, semantic) share the same storage path but differ in
    retention policy and retrieval weighting.

    Why four tiers?
    - Working: sub-ms RAM access, session-scoped (like CPU L1 cache)
    - Core: high-priority identity facts, agent-managed, MemGPT pattern
    - Episodic: timestamped events, auto-captured, session-linked
    - Semantic: decontextualized stable knowledge, graph-connected
    """

    WORKING = "working"
    CORE = "core"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class MemorySource(str, Enum):
    """Origin of a memory item (§80.1).

    Used for provenance and namespace assignment in MetaStore.  Agent-
    created memories go to ``agent`` namespace; human-created to ``human``
    (which has higher priority in §57 resolution).
    """

    AGENT = "agent"
    HUMAN = "human"
    SYSTEM = "system"
    IMPORT = "import"


# =============================================================================
# MEMORY ITEM — The fundamental unit (§80.2)
# =============================================================================


class MemoryItem(BaseModel):
    """A single memory item — the fundamental unit of persistent memory.

    Maps to:
        - One ``meta_entities`` row (entity_type="memory_item")
        - Multiple ``meta_facts`` rows (memory.text, memory.kind, etc.)
        - One vector store document (collection: mem_{tenant}_{workspace})
        - Zero or more ``meta_edges`` rows (MENTIONS, DERIVED_FROM, etc.)

    Decision D1: This is NOT stored in a separate memory database.  It is
    an entity in the MetaStore v2 knowledge graph, sharing the same
    append-only temporal machinery as code entities.
    """

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier (UUID4).",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="The memory content — this is what gets embedded and retrieved.",
    )
    kind: MemoryKind = Field(
        default=MemoryKind.LONG_TERM,
        description="Lifetime classification (ephemeral / short_term / long_term).",
    )
    tier: MemoryTier = Field(
        default=MemoryTier.EPISODIC,
        description="Conceptual tier (core / episodic / semantic).",
    )
    source: MemorySource = Field(
        default=MemorySource.AGENT,
        description="Who created this memory.",
    )
    importance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Normalized importance score [0.0, 1.0].",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Free-form tags for filtering and grouping.",
    )
    summary: str | None = Field(
        default=None,
        description="Optional LLM-generated summary.",
    )
    evidence: dict[str, Any] | None = Field(
        default=None,
        description="Provenance data (source snippet, URL, session_id).",
    )

    # --- Multi-tenancy ---
    tenant_id: str = Field(default="default", description="Multi-tenant isolation key.")
    workspace_id: str = Field(default="default", description="Workspace scope.")
    visibility: str = Field(default="private", description="ACL visibility level.")

    # --- Temporal ---
    expires_at: datetime | None = Field(
        default=None,
        description="Expiry timestamp (None = no expiry).",
    )
    session_id: str | None = Field(
        default=None,
        description="Originating session (for episodic memories).",
    )
    actor: str | None = Field(
        default=None,
        description="Identity of the creator (agent ID, username, etc.).",
    )

    # --- Storage linkage (populated after persist) ---
    entity_id: str | None = Field(
        default=None,
        description="MetaStore entity_id (set after persist).",
    )
    vector_collection: str | None = Field(
        default=None,
        description="Vector store collection name (set after persist).",
    )
    vector_doc_id: str | None = Field(
        default=None,
        description="Vector store document ID (set after persist).",
    )
    content_hash: str | None = Field(
        default=None,
        description="SHA-256 of normalized text (for dedup).",
    )

    # --- Timestamps ---
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
    )
    updated_at: datetime | None = None
    accessed_at: datetime | None = None
    access_count: int = 0

    # --- Extension ---
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary additional metadata.",
    )

    @field_validator("tags", mode="before")
    @classmethod
    def _ensure_tags_list(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [t.strip() for t in v.split(",") if t.strip()]
        return list(v) if v else []

    def compute_content_hash(self) -> str:
        """Compute SHA-256 of normalized text for deduplication (§84.2).

        Decision D6: Normalization strips whitespace, lowercases, and
        removes non-semantic punctuation so that "The auth module uses
        OAuth2." and "the auth module uses oauth2" hash identically.
        """
        normalized = normalize_memory_text(self.text)
        self.content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return self.content_hash

    def natural_key(self) -> str:
        """Build the MetaStore natural key for this memory item (§80.4).

        Pattern: ``memory_item://{tenant}/{workspace}/{id}``
        """
        return f"memory_item://{self.tenant_id}/{self.workspace_id}/{self.id}"

    def collection_name(self) -> str:
        """Compute the vector collection name (§82.2).

        Decision D8: ``mem_{tenant}_{workspace}`` — separates memory
        vectors from code/document vectors to prevent cross-contamination
        in retrieval.
        """
        return f"mem_{self.tenant_id}_{self.workspace_id}"


# =============================================================================
# QUERY / RESULT MODELS (§80.2, §85)
# =============================================================================


class MemoryQuery(BaseModel):
    """Parameters for memory search (§85).

    Retrieval routes through vector similarity + MetaStore fact lookup,
    then merges with composite scoring.
    """

    text: str = Field(..., min_length=1, description="Query text.")
    kinds: list[str] | None = Field(
        default=None,
        description="Filter by memory kind(s).",
    )
    tiers: list[str] | None = Field(
        default=None,
        description="Filter by memory tier(s).",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Filter by tag(s) — any match.",
    )
    min_importance: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum importance threshold.",
    )
    limit: int = Field(default=10, ge=1, le=100)
    tenant_id: str = "default"
    workspace_id: str | None = None

    # Scoring weights (§85.2) — configurable per query
    weight_vector: float = Field(default=0.6, description="Vector similarity weight.")
    weight_importance: float = Field(default=0.2, description="Importance score weight.")
    weight_recency: float = Field(default=0.15, description="Recency weight.")
    weight_access: float = Field(default=0.05, description="Access frequency weight.")


class MemorySearchResult(BaseModel):
    """A single search result with composite score."""

    item: MemoryItem
    score: float = Field(description="Composite score [0.0, 1.0].")
    vector_score: float = 0.0
    importance_score: float = 0.0
    recency_score: float = 0.0
    access_score: float = 0.0


class MemorySearchResponse(BaseModel):
    """Response from MemoryService.search() (§80.2)."""

    results: list[MemorySearchResult]
    query: MemoryQuery
    total_candidates: int = 0
    eligible_candidates: int | None = Field(default=None, ge=0)
    retrieval_time_ms: int = 0
    strategy_used: str = "vector"
    relevance_source: Literal["vector_similarity", "lexical", "key_baseline"] | None = Field(
        default=None, description="Source of the relevance component read from each result's vector_score field."
    )
    collections_searched: list[str] = Field(default_factory=list)


class MemoryForgetRecord(BaseModel):
    """Read-back results for one memory in the requested scope."""

    entity_id: str
    relation: Literal["requested", "derived"]
    metastore: Literal["excluded", "unconfirmed"]
    vector: Literal["removed", "absent", "unconfigured", "pending", "unverified", "invalid_link"]


class MemoryForgetReceipt(BaseModel):
    """Forget outcome for a scoped memory and its current recorded derivatives."""

    status: Literal["not_found", "forgotten", "partial", "unconfirmed"]
    recall: Literal["excluded", "unconfirmed"] = "unconfirmed"
    lineage: Literal["checked", "partial", "unverified"] = "unverified"
    records: list[MemoryForgetRecord] = Field(default_factory=list)
    run_id: str | None = None


class MemoryLink(BaseModel):
    """A typed relationship between memory items or other entities (§80.2).

    Maps directly to a ``meta_edges`` row.

    Decision: Edges are first-class.  CONTRADICTS edges are explicit —
    contradictions are not silently resolved but preserved for inspection.
    """

    src_id: str = Field(..., description="Source entity ID or natural_key.")
    dst_id: str = Field(..., description="Destination entity ID or natural_key.")
    rel_type: str = Field(..., description="Relationship type.")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    properties: dict[str, Any] = Field(default_factory=dict)
    namespace: str = "agent"
    evidence: dict[str, Any] | None = None

    @field_validator("rel_type")
    @classmethod
    def _validate_rel_type(cls, v: str) -> str:
        allowed = {
            "RELATES_TO",
            "MENTIONS",
            "DERIVED_FROM",
            "SUPPORTS",
            "CONTRADICTS",
            "NEXT",
            "PREV",
            "PINNED_TO",
            "ABOUT_TOPIC",
            "USES",
            "DEPENDS_ON",
            "DUPLICATE_OF",
        }
        if v not in allowed:
            raise ValueError(f"rel_type must be one of {sorted(allowed)}, got {v!r}")
        return v


# =============================================================================
# CONSOLIDATION MODELS (§80.3, §87)
# =============================================================================


class ConsolidationResult(BaseModel):
    """Result of a single consolidation cycle (§87)."""

    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    items_scanned: int = 0
    clusters_formed: int = 0
    summaries_created: int = 0
    items_archived: int = 0
    contradictions_found: int = 0
    errors: list[str] = Field(default_factory=list)


class DecayUpdate(BaseModel):
    """A single importance score update from the decay sweep (§86.2)."""

    entity_id: str
    old_importance: float
    new_importance: float
    reason: str  # "time_decay" | "access_boost" | "threshold_archive"


# =============================================================================
# HELPERS
# =============================================================================


def normalize_memory_text(text: str) -> str:
    """Normalize text for content-hash deduplication (§84.2).

    Decision D6: Normalization is intentionally simple — strip, collapse
    whitespace, lowercase.  Aggressive normalization (stemming, lemmatization)
    risks treating distinct items as duplicates.  This is the sweet spot:
    catches trivial formatting differences without semantic loss.

    Args:
        text: Raw memory text.

    Returns:
        Normalized text suitable for hashing.
    """
    # Strip, lowercase
    text = text.strip().lower()
    # Collapse internal whitespace
    text = re.sub(r"\s+", " ", text)
    # Remove trailing punctuation variations
    text = text.rstrip(".")
    return text
