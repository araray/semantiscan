# semantiscan/metastore/protocol.py
"""
MetaStoreProtocol — Backend-agnostic interface for the Metadata Store v2.

Defines the abstract contract that both ``SqliteMetaStore`` and
``PostgresMetaStore`` implement.  Application code, CLI commands, MCP
tools, and the MemoryService all program against this protocol — never
against a concrete driver directly.

Design (§54.2):
    - One API, two drivers.
    - Backend-specific SQL is encapsulated in each driver; the protocol
      surface is pure Python with JSON-serializable dicts.
    - Async-first (``async def``) to support both asyncpg and aiosqlite.

References:
    - Spec §56: MetaStoreProtocol API
    - Spec §54: MetaStore v2 Overview
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MetaStoreProtocol(ABC):
    """Backend-agnostic interface for the Metadata Store v2.

    Both ``SqliteMetaStore`` and ``PostgresMetaStore`` implement this
    protocol.  All methods are async to support both asyncpg and
    aiosqlite backends uniformly.

    Parity requirement (§63.4): every method in this protocol must
    produce identical observable behavior on both backends.  Parametrized
    parity tests enforce this contract.
    """

    # ------------------------------------------------------------------
    # Schema lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    async def ensure_schema(self) -> None:
        """Create tables, indexes, and seed data if they don't exist.

        Idempotent — safe to call on every startup.  Delegates to the
        migration runner to apply any pending migrations.
        """
        ...

    @abstractmethod
    async def close(self) -> None:
        """Release database connections and resources."""
        ...

    # ------------------------------------------------------------------
    # Run lifecycle (provenance)
    # ------------------------------------------------------------------

    @abstractmethod
    async def begin_run(
        self,
        kind: str,
        actor: str,
        tool: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Register a new provenance run.

        Args:
            kind: Run type — ``"ingest"``, ``"enrich"``, ``"import"``,
                ``"manual"``, ``"patch"``, ``"memory"``.
            actor: Who initiated — ``"user:alice"``, ``"agent:llm"``, etc.
            tool: Tool identifier — ``"tree-sitter"``, ``"semantiscan"``, etc.
            config: Optional snapshot of the run configuration.

        Returns:
            The generated ``run_id`` (UUID4 string).
        """
        ...

    @abstractmethod
    async def finish_run(self, run_id: str, notes: str | None = None) -> None:
        """Mark a run as finished.

        Args:
            run_id: The run to finish.
            notes: Optional summary or diagnostic notes.
        """
        ...

    # ------------------------------------------------------------------
    # Entity operations
    # ------------------------------------------------------------------

    @abstractmethod
    async def upsert_entities(self, entities: list[dict[str, Any]]) -> list[str]:
        """Create or find entities by natural key.

        For each entity dict:
            - If an entity with the same ``natural_key`` already exists,
              return its existing ``entity_id``.
            - Otherwise, create a new entity and return the new ``entity_id``.

        Args:
            entities: List of dicts, each with keys:
                ``entity_type`` (str), ``natural_key`` (str),
                ``pid`` (str | None).

        Returns:
            List of ``entity_id`` strings, in the same order as input.
        """
        ...

    @abstractmethod
    async def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        """Retrieve a single entity by its entity_id.

        Args:
            entity_id: The UUID of the entity.

        Returns:
            Entity dict or ``None`` if not found.
        """
        ...

    @abstractmethod
    async def get_entity_by_key(self, natural_key: str) -> dict[str, Any] | None:
        """Retrieve a single entity by its natural key.

        Args:
            natural_key: The deterministic hierarchical key.

        Returns:
            Entity dict or ``None`` if not found.
        """
        ...

    @abstractmethod
    async def search_entities(
        self,
        entity_type: str | None = None,
        text: str | None = None,
        keys: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Search entities by type, natural key text, or fact values.

        Args:
            entity_type: Filter by entity type.
            text: Substring match against ``natural_key``.
            keys: Dict of fact key → value for exact-match filtering.
            limit: Maximum results to return.

        Returns:
            List of entity dicts.
        """
        ...

    # ------------------------------------------------------------------
    # Fact operations
    # ------------------------------------------------------------------

    @abstractmethod
    async def put_facts(
        self,
        facts: list[dict[str, Any]],
        mode: str = "append",
    ) -> list[str]:
        """Insert facts into the store.

        Modes (§56.1):
            ``"append"`` — always insert a new fact row (default).
            ``"replace_key"`` — mark existing facts for
                (entity_id, key) as not current, then insert new.
            ``"replace_ns"`` — mark existing facts for
                (entity_id, key, namespace) as not current, then insert new.

        Args:
            facts: List of fact dicts.  Required keys:
                ``entity_id``, ``key``, ``value`` (JSON-serializable),
                ``namespace``.  Optional: ``confidence``, ``run_id``,
                ``valid_from``, ``valid_to``, ``evidence``.
            mode: Insertion mode.

        Returns:
            List of generated ``fact_id`` strings.
        """
        ...

    @abstractmethod
    async def get_facts(
        self,
        entity_id: str,
        keys: list[str] | None = None,
        namespace: str | None = None,
        as_of: str | None = None,
        current_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Get facts for an entity, optionally filtered.

        Args:
            entity_id: Target entity.
            keys: Optional key prefix/exact filters.
            namespace: Optional namespace filter.
            as_of: Optional temporal point (commit SHA or ISO timestamp).
            current_only: If True (default), only return ``is_current`` facts.

        Returns:
            List of fact dicts with all columns.
        """
        ...

    @abstractmethod
    async def get_resolved_facts(
        self,
        entity_ids: list[str],
        keys: list[str] | None = None,
        as_of: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Get namespace-resolved facts for multiple entities.

        Applies the namespace priority hierarchy (§57):
            human > policy > sast > parser > git > llm > default

        For each (entity, key), returns only the highest-priority
        namespace's value.

        Args:
            entity_ids: Entities to resolve facts for.
            keys: Optional key filters.
            as_of: Optional temporal point.

        Returns:
            ``{entity_id: {key: value, ...}, ...}``
        """
        ...

    @abstractmethod
    async def get_resolved_chunk_metadata(
        self,
        chunk_ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Get merged metadata dict for each chunk.

        Joins through ``meta_chunks`` to find the chunk's entity, then
        resolves facts using namespace priority.

        Args:
            chunk_ids: Vector-store chunk IDs.

        Returns:
            ``{chunk_id: {key: value, ...}, ...}``
        """
        ...

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    @abstractmethod
    async def put_edges(
        self,
        edges: list[dict[str, Any]],
        mode: str = "append",
    ) -> list[str]:
        """Insert edges into the store.

        Args:
            edges: List of edge dicts.  Required keys:
                ``src_entity_id``, ``rel_type``, ``dst_entity_id``,
                ``namespace``.  Optional: ``properties``, ``confidence``,
                ``run_id``, ``valid_from``, ``valid_to``.
            mode: Insertion mode (``"append"`` default).

        Returns:
            List of generated ``edge_id`` strings.
        """
        ...

    @abstractmethod
    async def get_edges(
        self,
        entity_id: str,
        rel_types: list[str] | None = None,
        direction: str = "outgoing",
        current_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Get edges for an entity.

        Args:
            entity_id: Source or target entity.
            rel_types: Optional filter by relationship type(s).
            direction: ``"outgoing"``, ``"incoming"``, or ``"both"``.
            current_only: If True, only return ``is_current`` edges.

        Returns:
            List of edge dicts.
        """
        ...

    @abstractmethod
    async def traverse(
        self,
        entity_id: str,
        rel_types: list[str] | None = None,
        depth: int = 1,
        direction: str = "outgoing",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Multi-hop graph traversal via recursive CTE (§73).

        Args:
            entity_id: Starting entity.
            rel_types: Edge types to follow (None = all).
            depth: Max traversal depth (1–5).
            direction: ``"outgoing"``, ``"incoming"``, or ``"both"``.
            limit: Max nodes to return.

        Returns:
            List of dicts with keys: ``entity_id``, ``natural_key``,
            ``entity_type``, ``rel_type``, ``direction``, ``depth``,
            ``confidence``, ``properties``.
        """
        ...

    # ------------------------------------------------------------------
    # Chunk linkage
    # ------------------------------------------------------------------

    @abstractmethod
    async def put_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """Register chunk ↔ entity linkages.

        Args:
            chunks: List of chunk dicts matching ``meta_chunks`` columns.
        """
        ...

    # ------------------------------------------------------------------
    # Patch API (§59)
    # ------------------------------------------------------------------

    @abstractmethod
    async def apply_patch(
        self,
        patch: dict[str, Any],
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Apply a metadata patch (entities + facts + edges).

        Idempotent — re-applying the same patch produces no duplicates.

        Args:
            patch: Patch dict following §59.2 schema.
            run_id: Optional explicit run_id override.

        Returns:
            Summary dict: ``{"run_id": str, "entities_upserted": int,
            "facts_inserted": int, "edges_inserted": int}``.
        """
        ...

    @abstractmethod
    async def export_patch(self, run_id: str) -> dict[str, Any]:
        """Export all facts/edges from a run as a JSON patch.

        Args:
            run_id: The run whose data to export.

        Returns:
            Patch dict following §59.2 schema.
        """
        ...

    # ------------------------------------------------------------------
    # Event log (§58)
    # ------------------------------------------------------------------

    @abstractmethod
    async def emit_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        run_id: str | None = None,
    ) -> int:
        """Write an event to the event log.

        Args:
            event_type: ``"CHUNK_INGESTED"``, ``"ENTITY_CREATED"``, etc.
            payload: JSON-serializable event data.
            run_id: Optional association to a run.

        Returns:
            The assigned ``event_id``.
        """
        ...

    @abstractmethod
    async def get_events(
        self,
        event_type: str | None = None,
        since_event_id: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Read events from the event log (for enricher replay).

        Args:
            event_type: Optional filter.
            since_event_id: Return events after this ID.
            limit: Max events to return.

        Returns:
            List of event dicts.
        """
        ...

    # ------------------------------------------------------------------
    # Statistics & health
    # ------------------------------------------------------------------

    @abstractmethod
    async def get_stats(self) -> dict[str, Any]:
        """Return aggregate statistics."""
        ...

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Check backend health.

        Returns:
            Dict with ``status`` (``"healthy"`` | ``"unhealthy"``),
            ``backend``, ``schema_version``, etc.
        """
        ...

    # ------------------------------------------------------------------
    # Entity alias resolution (§69)
    # ------------------------------------------------------------------

    @abstractmethod
    async def resolve_entity(
        self,
        natural_key: str,
        entity_type: str,
        pid: str | None = None,
        source_run: str | None = None,
    ) -> str:
        """Resolve a natural key to a canonical ``entity_id`` (§69.4).

        Resolution cascade:
        1. Exact ``natural_key`` match.
        2. Alias table lookup.
        3. PID match (code entities) — registers alias on hit.
        4. Create new entity.

        Args:
            natural_key: Primary identifier string.
            entity_type: Entity type label (``"function"``, ``"chunk"``, …).
            pid: Optional persistent ID for code-entity PID matching.
            source_run: Optional run_id for alias provenance.

        Returns:
            ``entity_id`` of the resolved or newly created entity.
        """
        ...

    @abstractmethod
    async def get_aliases(self, entity_id: str) -> list[dict[str, Any]]:
        """Return all alias rows for a canonical entity.

        Args:
            entity_id: The canonical entity to query.

        Returns:
            List of alias-row dicts with keys
            ``alias_id``, ``entity_id``, ``alias_key``, ``alias_type``,
            ``source_run``, ``created_at``.
        """
        ...
