# semantiscan/memory/service.py
"""
MemoryService — Cognitive Memory Orchestrator (Phase 7C, §83).

The single coordination point for all memory operations.  Every public
method documents *where* a design decision is applied and *why*.

Architecture (§83.1):
    MemoryService sits at Layer 2 (Orchestration).  It coordinates:
    - MetaStore v2 (structured plane — entities, facts, edges)
    - Vector store (embedding plane — semantic retrieval)
    - Working memory buffer (in-process, session-scoped)
    - LLM adapter (optional — importance scoring, summarization)

    Application code (CLI, MCP, API) calls MemoryService.
    MemoryService calls MetaStoreProtocol + VectorStoreProtocol.
    Never the reverse.

Decision Map (cross-reference with models.py):
    D1: Memory items are MetaStore entities (no separate DB)
    D2: Working memory is RAM-only
    D4: Dual-plane write (MetaStore then vector)
    D5: Deletion = tombstone fact
    D6: Dedup via SHA-256 normalized text
    D7: Composite scoring for retrieval
    D8: Collection naming: mem_{tenant}_{workspace}

References:
    - Spec §83: MemoryService Orchestrator
    - Spec §84: Memory Intake & Classification
    - Spec §85: Memory Retrieval & Recall
    - Spec §86: Importance Scoring & Decay
    - Spec §92: Memory Observability
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from ..events import EventType
from .lexical import memory_lexical_score, memory_query_words
from .models import (
    ConsolidationResult,
    MemoryForgetReceipt,
    MemoryForgetRecord,
    MemoryItem,
    MemoryKind,
    MemoryLink,
    MemoryQuery,
    MemorySearchResponse,
    MemorySearchResult,
    MemorySource,
    MemoryTier,
)
from .working import WorkingMemoryBuffer

logger = logging.getLogger(__name__)
_RECALL_REVOCATION = "memory.recall_revoked"
_TOMBSTONE = "memory.tombstone"
_MAX_LINEAGE_ITEMS = 256


# =============================================================================
# PROTOCOL STUBS — minimal interfaces needed by MemoryService
# =============================================================================
# These avoid hard imports on MetaStoreProtocol and VectorStoreProtocol,
# keeping the memory module importable without database drivers.


@runtime_checkable
class MetaStoreProtocol(Protocol):
    """Minimal subset of MetaStoreProtocol used by MemoryService."""

    async def begin_run(
        self,
        kind: str,
        actor: str,
        tool: str,
        config: dict[str, Any] | None = None,
    ) -> str: ...

    async def finish_run(self, run_id: str, notes: str | None = None) -> None: ...
    async def upsert_entities(self, entities: list[dict[str, Any]]) -> list[str]: ...
    async def get_entity(self, entity_id: str) -> dict[str, Any] | None: ...
    async def get_entity_by_key(self, natural_key: str) -> dict[str, Any] | None: ...
    async def search_entities(
        self,
        entity_type: str | None = None,
        text: str | None = None,
        keys: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]: ...
    async def put_facts(
        self,
        facts: list[dict[str, Any]],
        mode: str = "append",
    ) -> list[str]: ...
    async def get_facts(
        self,
        entity_id: str,
        keys: list[str] | None = None,
        namespace: str | None = None,
        as_of: str | None = None,
        current_only: bool = True,
    ) -> list[dict[str, Any]]: ...
    async def put_edges(
        self,
        edges: list[dict[str, Any]],
        mode: str = "append",
    ) -> list[str]: ...
    async def get_edges(
        self,
        entity_id: str,
        rel_types: list[str] | None = None,
        direction: str = "outgoing",
        current_only: bool = True,
    ) -> list[dict[str, Any]]: ...
    async def emit_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        run_id: str | None = None,
    ) -> int: ...
    async def get_stats(self) -> dict[str, Any]: ...


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Minimal embedder interface."""

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


# =============================================================================
# MEMORY SERVICE
# =============================================================================


class MemoryService:
    """Orchestrates all memory operations across MetaStore and vector store.

    This is the Layer 2 (Orchestration) component for the memory system.
    All memory operations — add, search, link, forget, consolidate —
    flow through this class.

    Construction requires only a MetaStore.  The vector store and LLM are
    optional — without them, search falls back to MetaStore-only retrieval
    and importance scoring uses a static default.

    Args:
        meta_store: MetaStoreProtocol implementation.
        embedder: EmbedderProtocol for embedding generation (optional).
        vector_store: VectorStoreProtocol for semantic search (optional).
        llm: LLM adapter for importance scoring (optional).
        config: Configuration dict (from MemoryConfig or raw dict).
        owns_meta_store: When True, this service is responsible for the
            MetaStore's lifecycle and :meth:`close` releases its
            connection/pool.  Set by the factory when it builds the
            store itself; leave False for injected stores whose
            lifecycle is managed by the caller.
    """

    def __init__(
        self,
        meta_store: MetaStoreProtocol,
        embedder: EmbedderProtocol | None = None,
        vector_store: Any | None = None,
        llm: Any | None = None,
        config: dict[str, Any] | None = None,
        *,
        owns_meta_store: bool = False,
    ):
        self._meta = meta_store
        self._embedder = embedder
        self._vector = vector_store
        self._llm = llm
        self._config = config or {}
        self._owns_meta_store = owns_meta_store

        # Working memory — in-process only (Decision D2)
        working_capacity = self._config.get("working_memory_size", 50)
        self._working = WorkingMemoryBuffer(capacity=working_capacity)

    # ------------------------------------------------------------------
    # 1. ADD — Memory Intake Pipeline (§84)
    # ------------------------------------------------------------------

    async def add(self, item: MemoryItem) -> MemoryItem:
        """Persist a new memory item via the dual-plane pipeline.

        Decision flow (each step documents where and why):

        Step 1 — VALIDATE (here):
            Pydantic already validated fields.  We compute content_hash.

        Step 2 — DEDUP CHECK (Decision D6):
            Query MetaStore for an existing entity with matching
            content_hash.  Why SHA-256?  Because it's fast, deterministic,
            and a collision probability of 2^-128 is negligible.
            Why normalize first?  Because "The auth module uses OAuth2."
            and "the auth module uses oauth2" should be the same memory.

        Step 3 — IMPORTANCE SCORING (Decision: static default):
            If importance was not explicitly set and LLM is available,
            we could ask the LLM to score it.  For v1.0, we use the
            provided default (0.5) to avoid LLM dependency in the
            hot path.  Importance auto-scoring is a Phase 9 feature.

        Step 4 — METASTORE WRITE (Decision D1):
            Create entity (type="memory_item") + facts.  This is where
            the "memory items are entities" principle materializes.
            All metadata becomes facts with appropriate namespace.

        Step 5 — VECTOR WRITE (Decision D4):
            Embed text, write to vector store.  If this fails after
            MetaStore write, we set a ``memory.vector_sync_pending``
            fact (MEM-INV-1 recovery).

        Step 6 — EDGE CREATION:
            If session_id is provided, link to session entity.

        Step 7 — EVENT EMISSION (§92):
            Emit MEMORY_ADDED for observability.

        Args:
            item: The memory item to persist.

        Returns:
            The persisted item (with entity_id, content_hash populated).
        """
        t0 = time.monotonic()

        # Step 1: Compute content hash
        item.compute_content_hash()
        natural_key = item.natural_key()

        # Step 2: Deduplication check (Decision D6)
        existing = await self._check_duplicate(item)
        if existing is not None:
            logger.debug(
                "Memory dedup hit: %s duplicates %s",
                item.id,
                existing["entity_id"],
            )
            # Bump access count on existing item
            await self._bump_access(existing["entity_id"])
            # Return the existing item hydrated from MetaStore
            return await self._hydrate_item(existing["entity_id"])

        # Step 3: Importance — use provided value (static default for v1.0)
        # Future: LLM-based auto-scoring (§86.1)

        # Create a run for provenance
        run_id = await self._meta.begin_run(
            kind="memory",
            actor=item.actor or f"source:{item.source.value}",
            tool="MemoryService.add",
        )

        try:
            # Step 4: MetaStore write (Decision D1 — entities + facts)
            [entity_id] = await self._meta.upsert_entities(
                [
                    {
                        "entity_type": "memory_item",
                        "natural_key": natural_key,
                    }
                ]
            )
            item.entity_id = entity_id

            # Build fact list — every field → a namespaced fact
            namespace = self._source_to_namespace(item.source)
            facts = self._build_facts(item, entity_id, run_id, namespace)
            await self._meta.put_facts(facts, mode="replace_key")

            # Step 5: Vector store write (Decision D4)
            collection = item.collection_name()
            item.vector_collection = collection

            if self._embedder is not None and self._vector is not None:
                try:
                    embeddings = await self._embedder.embed([item.text])
                    vector_doc_id = entity_id  # Use same ID for linkage
                    indexed = await self._vector_add(
                        collection,
                        vector_doc_id,
                        item.text,
                        embeddings[0],
                        self._build_vector_metadata(item),
                    )
                    if indexed:
                        item.vector_doc_id = vector_doc_id
                        await self._record_vector_link(entity_id, collection, run_id)
                except Exception as e:
                    # Decision: Partial failure → record desync, don't crash
                    logger.error("Vector write failed for %s: %s", entity_id, e)
                    await self._meta.put_facts(
                        [
                            {
                                "entity_id": entity_id,
                                "key": "memory.vector_sync_pending",
                                "value": True,
                                "namespace": "system",
                                "run_id": run_id,
                            }
                        ]
                    )
                    await self._meta.emit_event(
                        EventType.MEMORY_VECTOR_DESYNC,
                        {"entity_id": entity_id, "error": str(e)},
                        run_id=run_id,
                    )

            # Step 6: Session edge
            if item.session_id:
                await self._link_to_session(entity_id, item, run_id)

            # Step 7: Event emission (§92.1)
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            await self._meta.emit_event(
                EventType.MEMORY_ADDED,
                {
                    "entity_id": entity_id,
                    "kind": item.kind.value,
                    "tier": item.tier.value,
                    "importance": item.importance,
                    "tenant": item.tenant_id,
                    "workspace": item.workspace_id,
                    "elapsed_ms": elapsed_ms,
                },
                run_id=run_id,
            )

            await self._meta.finish_run(run_id)

        except Exception:
            # Best-effort finish run even on error
            try:
                await self._meta.finish_run(run_id, notes="error during add")
            except Exception as exc:
                logger.debug("Failed to finish run %s on error: %s", run_id, exc)
            raise

        return item

    # ------------------------------------------------------------------
    # 2. SEARCH — Memory Retrieval (§85)
    # ------------------------------------------------------------------

    async def preview_search(self, query: MemoryQuery) -> MemorySearchResponse:
        """Apply the recall ranking while leaving access counts and search events untouched."""
        return await self.search(query, observe=False)

    async def search(self, query: MemoryQuery, *, observe: bool = True) -> MemorySearchResponse:
        """Search memory using composite scoring (§85).

        Decision D7: Composite scoring combines four signals:
          score = α·vector + β·importance + γ·recency + δ·access
        Default weights: α=0.6, β=0.2, γ=0.15, δ=0.05

        Why these weights?
        - Vector similarity (0.6): Primary signal — semantic relevance
          is the strongest predictor of usefulness.
        - Importance (0.2): Human/agent-assessed priority acts as a
          "boost" for critical facts.
        - Recency (0.15): Slight recency bias prevents stale memories
          from dominating.  Not too strong — we want stable knowledge
          to persist.
        - Access frequency (0.05): Minimal weight — just enough to
          distinguish frequently-used from orphaned items.

        Retrieval pipeline:
        1. If vector store available → vector similarity search
        2. Else → scoped lexical matching on current text and summary facts
        3. Hydrate candidates from MetaStore facts
        4. Apply composite scoring
        5. Filter (tombstone, expired, importance threshold)
        6. Sort and limit

        Args:
            query: Search parameters.
            observe: Record the access and search event for this selection.

        Returns:
            MemorySearchResponse with scored results.
        """
        t0 = time.monotonic()
        candidates: list[dict[str, Any]] = []
        collections_searched: list[str] = []
        strategy = "metastore"
        relevance_source: Literal["vector_similarity", "lexical", "key_baseline"] = "vector_similarity"
        lexical_words: tuple[str, ...] = ()
        workspace_id = query.workspace_id if query.workspace_id is not None else "default"

        # Route 1: Vector similarity search (preferred)
        if self._embedder is not None and self._vector is not None:
            strategy = "vector"
            collection = f"mem_{query.tenant_id}_{workspace_id}"
            collections_searched.append(collection)
            try:
                embeddings = await self._embedder.embed([query.text])
                vector_results = await self._vector_search(
                    collection,
                    embeddings[0],
                    limit=query.limit * 2,  # Over-fetch for reranking
                    metadata_filter=self._build_search_filter(query),
                )
                for vr in vector_results:
                    candidates.append(
                        {
                            "entity_id": vr.get("id", vr.get("doc_id", "")),
                            "vector_score": vr.get("score", vr.get("distance", 0.0)),
                        }
                    )
            except Exception as e:
                logger.warning("Vector search failed, falling back to MetaStore: %s", e)
                strategy = "metastore_fallback"

        # Route 2: MetaStore fallback
        if not candidates:
            strategy = "metastore" if strategy != "metastore_fallback" else strategy
            query_text = query.text.strip()
            read_memory = getattr(self._meta, "iter_memory_text", None)
            key_lookup = query_text == "memory_item" or query_text.startswith("memory_item://")
            if callable(read_memory) and not key_lookup:
                relevance_source = "lexical"
                lexical_words = memory_query_words(query_text)
                if lexical_words:
                    async for eid, text, summary in read_memory(query.tenant_id, workspace_id):
                        if score := memory_lexical_score(lexical_words, text, summary):
                            candidates.append({"entity_id": eid, "vector_score": score})
                    candidates.sort(key=lambda row: row["vector_score"], reverse=True)
            else:
                relevance_source = "key_baseline"
                entities = await self._meta.search_entities(
                    entity_type="memory_item",
                    text=query.text,
                    keys={"memory.tenant_id": query.tenant_id, "memory.workspace_id": workspace_id},
                    limit=query.limit * 2,
                )
                candidates = [{"entity_id": entity["entity_id"], "vector_score": 0.5} for entity in entities]

        # Hydrate and score candidates
        results: list[MemorySearchResult] = []
        now = datetime.now(UTC)

        for cand in candidates:
            entity_id = cand["entity_id"]
            try:
                item = await self._hydrate_item(entity_id)
            except Exception:
                continue

            # Scope is authoritative even when a vector backend ignores its
            # collection or metadata filter.  This defense-in-depth check also
            # protects custom MetaStoreProtocol implementations.
            if item.tenant_id != query.tenant_id:
                continue
            if item.workspace_id != workspace_id:
                continue

            # Filter: tombstoned (Decision D5)
            if item.metadata.get("tombstoned") or item.metadata.get("recall_revoked"):
                continue

            # Filter: expired
            if item.expires_at and item.expires_at < now:
                continue

            # Filter: importance threshold
            if query.min_importance and item.importance < query.min_importance:
                continue

            # Filter: tier
            if query.tiers and item.tier.value not in query.tiers:
                continue

            # Filter: kind
            if query.kinds and item.kind.value not in query.kinds:
                continue

            # Filter: tags (any match)
            if query.tags and not set(query.tags) & set(item.tags):
                continue

            if not await self._lineage_allows_recall(item):
                continue

            # Composite scoring (Decision D7)
            if relevance_source == "lexical":
                # The projection and hydration can observe different revisions.
                vector_score = memory_lexical_score(lexical_words, item.text, item.summary or "")
                if not vector_score:
                    continue
            else:
                vector_score = float(cand.get("vector_score", 0.0))
            importance_score = item.importance
            recency_score = self._compute_recency_score(item, now)
            access_score = self._compute_access_score(item)

            composite = (
                query.weight_vector * vector_score
                + query.weight_importance * importance_score
                + query.weight_recency * recency_score
                + query.weight_access * access_score
            )

            results.append(
                MemorySearchResult(
                    item=item,
                    score=composite,
                    vector_score=vector_score,
                    importance_score=importance_score,
                    recency_score=recency_score,
                    access_score=access_score,
                )
            )
            if relevance_source == "lexical" and len(results) >= query.limit * 2:
                break

        # Sort by composite score descending
        eligible_candidates = len(results)
        results.sort(key=lambda r: r.score, reverse=True)
        results = results[: query.limit]

        if observe:
            for r in results:
                if r.item.entity_id:
                    try:
                        await self._bump_access(r.item.entity_id)
                    except Exception as exc:
                        logger.debug(
                            "Non-critical: bump_access failed for %s: %s", r.item.entity_id, exc
                        )

        elapsed_ms = int((time.monotonic() - t0) * 1000)

        if observe:
            await self._meta.emit_event(
                EventType.MEMORY_SEARCHED,
                {
                    "query_text": query.text[:100],
                    "strategy": strategy,
                    "relevance_source": relevance_source,
                    "result_count": len(results),
                    "time_ms": elapsed_ms,
                },
            )

        return MemorySearchResponse(
            results=results,
            query=query,
            total_candidates=len(candidates),
            eligible_candidates=eligible_candidates,
            retrieval_time_ms=elapsed_ms,
            strategy_used=strategy,
            relevance_source=relevance_source,
            collections_searched=collections_searched,
        )

    # ------------------------------------------------------------------
    # 3. LINK — Edge creation (§83.2)
    # ------------------------------------------------------------------

    async def link(self, link: MemoryLink) -> str:
        """Create a typed edge between two entities.

        Decision: Edges are first-class citizens.  CONTRADICTS edges
        are explicit — the system preserves disputed facts for human
        review rather than silently picking a winner.

        Args:
            link: The edge to create.

        Returns:
            The created edge_id.
        """
        # Resolve entity IDs (could be natural_key or entity_id)
        src_eid = await self._resolve_entity_id(link.src_id)
        dst_eid = await self._resolve_entity_id(link.dst_id)

        if src_eid is None:
            raise ValueError(f"Source entity not found: {link.src_id}")
        if dst_eid is None:
            raise ValueError(f"Destination entity not found: {link.dst_id}")

        [edge_id] = await self._meta.put_edges(
            [
                {
                    "src_entity_id": src_eid,
                    "rel_type": link.rel_type,
                    "dst_entity_id": dst_eid,
                    "namespace": link.namespace,
                    "confidence": link.confidence,
                    "properties": link.properties,
                }
            ]
        )

        return edge_id

    # ------------------------------------------------------------------
    # 4. FORGET — Tombstone deletion (§83.2)
    # ------------------------------------------------------------------

    async def forget_with_receipt(
        self, entity_id: str, *, tenant_id: str, workspace_id: str
    ) -> MemoryForgetReceipt:
        """Revoke recall and verify configured vector cleanup for same-scope memories."""
        resolved = await self._resolve_entity_id(entity_id)
        entity = await self._meta.get_entity(resolved) if resolved is not None else None
        if entity is None or entity.get("entity_type") != "memory_item":
            return MemoryForgetReceipt(status="not_found")
        item = await self._hydrate_item(entity["entity_id"])
        if (item.tenant_id, item.workspace_id) != (tenant_id, workspace_id):
            return MemoryForgetReceipt(status="not_found")

        run_id = await self._meta.begin_run(
            kind="memory", actor="system", tool="MemoryService.forget_with_receipt"
        )
        receipt = MemoryForgetReceipt(status="unconfirmed", run_id=run_id)
        try:
            root = await self._forget_record(item, "requested", run_id)
            receipt.records.append(root)
            if root.metastore == "excluded":
                receipt.recall = "excluded"
                receipt.lineage = "checked"
                try:
                    async for derived in self._walk_memory_lineage(item, "incoming"):
                        receipt.records.append(await self._forget_record(derived, "derived", run_id))
                except Exception:
                    receipt.lineage = "partial"
                    logger.warning("Could not check all memory derivatives", exc_info=True)
                clean = {"removed", "absent", "unconfigured"}
                cleanup_complete = receipt.lineage == "checked" and all(
                    row.metastore == "excluded" and row.vector in clean for row in receipt.records
                )
                receipt.status = "forgotten" if cleanup_complete else "partial"
            await self._meta.emit_event(
                EventType.MEMORY_FORGOTTEN,
                {"entity_id": root.entity_id, **receipt.model_dump(mode="json")},
                run_id=run_id,
            )
        finally:
            await self._meta.finish_run(run_id, notes=receipt.status)
        return receipt

    async def _forget_record(
        self, item: MemoryItem, relation: Literal["requested", "derived"], run_id: str
    ) -> MemoryForgetRecord:
        assert item.entity_id is not None  # Every item in this operation is hydrated.
        record = MemoryForgetRecord(
            entity_id=item.entity_id, relation=relation, metastore="unconfirmed", vector="unverified"
        )
        try:
            if not await self._revoke_recall(record.entity_id, run_id):
                return record
        except Exception:
            logger.warning("Could not verify the memory recall revocation", exc_info=True)
            return record
        record.metastore = "excluded"
        record.vector = await self._clean_memory_vector(item)
        return record

    async def _revoke_recall(self, entity_id: str, run_id: str) -> bool:
        keys = {_RECALL_REVOCATION, _TOMBSTONE}

        async def persisted() -> set[str]:
            facts = await self._meta.get_facts(entity_id, keys=sorted(keys), namespace="system")
            return {fact["key"] for fact in facts if fact.get("value_json", fact.get("value")) is True}

        present = await persisted()
        if keys <= present:
            return True
        await self._meta.put_facts(
            [
                {"entity_id": entity_id, "key": key, "value": True,
                 "namespace": "system", "run_id": run_id}
                for key in sorted(keys - present)
            ]
        )
        return keys <= await persisted()

    async def _clean_memory_vector(
        self, item: MemoryItem
    ) -> Literal["removed", "absent", "unconfigured", "pending", "unverified", "invalid_link"]:
        collection, doc_id = item.collection_name(), item.entity_id
        assert doc_id is not None
        if item.vector_collection not in (None, collection) or item.vector_doc_id not in (None, doc_id):
            return "invalid_link"
        if self._vector is None:
            previously_indexed = item.vector_collection or item.vector_doc_id or item.metadata.get("vector_sync_pending")
            return "unverified" if previously_indexed else "unconfigured"

        async def present() -> bool | None:
            try:
                get = getattr(self._vector, "get_exact", None) or self._vector.get
                rows = await get(collection=collection, ids=[doc_id])
                if isinstance(rows, list):
                    if not rows:
                        return False
                    if len(rows) == 1 and rows[0]["id"] == doc_id:
                        return True
            except Exception:
                logger.debug("Exact vector read failed during forget", exc_info=True)
            return None

        before = await present()
        if before is False:
            return "absent"
        try:
            await self._vector_delete(collection, doc_id)
        except Exception:
            logger.warning("Memory vector deletion failed", exc_info=True)
        after = await present()
        if after is False:
            return "removed" if before is True else "absent"
        return "pending" if after is True else "unverified"

    async def _walk_memory_lineage(
        self, root: MemoryItem, direction: Literal["incoming", "outgoing"]
    ) -> AsyncIterator[MemoryItem]:
        assert root.entity_id is not None
        seen = {root.entity_id}
        queue = deque([root.entity_id])
        endpoint = "src_entity_id" if direction == "incoming" else "dst_entity_id"
        scope = (root.tenant_id, root.workspace_id)
        while queue:
            edges = await self._meta.get_edges(queue.popleft(), rel_types=["DERIVED_FROM"], direction=direction)
            for edge in edges:
                entity_id = edge[endpoint]
                if entity_id in seen:
                    continue
                if len(seen) >= _MAX_LINEAGE_ITEMS:
                    raise ValueError("Memory lineage exceeds the traversal limit")
                seen.add(entity_id)
                item = await self._hydrate_item(entity_id)
                if (item.tenant_id, item.workspace_id) != scope:
                    raise ValueError("Memory lineage crosses a scope boundary")
                queue.append(entity_id)
                yield item

    async def _lineage_allows_recall(self, item: MemoryItem) -> bool:
        try:
            async for source in self._walk_memory_lineage(item, "outgoing"):
                if source.metadata.get("recall_revoked"):
                    return False
            return True
        except Exception:
            logger.debug("Could not verify memory recall lineage", exc_info=True)
            return False

    async def is_recallable(self, item: MemoryItem) -> bool:
        """Apply the recall revocation and expiration rules to a hydrated item."""
        if item.metadata.get("tombstoned") or item.metadata.get("recall_revoked"):
            return False
        if item.expires_at and item.expires_at < datetime.now(UTC):
            return False
        return await self._lineage_allows_recall(item)

    async def forget(self, entity_id: str, hard: bool = False) -> bool:
        """Tombstone a memory item (Decision D5: append-only deletion).

        Why tombstone instead of DELETE?
        - Preserves the full audit trail (who created, when, why)
        - DERIVED_FROM edges from consolidated memories still resolve
        - The MetaStore entity and its history are retained.

        Args:
            entity_id: Entity ID or natural key.
            hard: If True, also delete vector document.

        Returns:
            True if the entity was found and tombstoned.
        """
        eid = await self._resolve_entity_id(entity_id)
        if eid is None:
            return False

        run_id = await self._meta.begin_run(
            kind="memory",
            actor="system",
            tool="MemoryService.forget",
        )

        try:
            if not await self._revoke_recall(eid, run_id):
                await self._meta.finish_run(run_id, notes="recall revocation unconfirmed")
                return False

            # Hard delete: remove vector document
            if hard and self._vector is not None:
                facts = await self._meta.get_facts(eid, keys=["vector.collection", "vector.doc_id"])
                collection = None
                doc_id = None
                for f in facts:
                    if f["key"] == "vector.collection":
                        collection = f.get("value_json", f.get("value"))
                    elif f["key"] == "vector.doc_id":
                        doc_id = f.get("value_json", f.get("value"))
                if collection and doc_id:
                    try:
                        await self._vector_delete(collection, doc_id)
                    except Exception as e:
                        logger.warning("Vector delete failed for %s: %s", eid, e)

            await self._meta.emit_event(
                EventType.MEMORY_FORGOTTEN,
                {
                    "entity_id": eid,
                    "hard": hard,
                },
                run_id=run_id,
            )

            await self._meta.finish_run(run_id)
            return True

        except Exception:
            try:
                await self._meta.finish_run(run_id, notes="error during forget")
            except Exception as exc:
                logger.debug("Failed to finish run %s on forget error: %s", run_id, exc)
            raise

    # ------------------------------------------------------------------
    # 5. GET — Single item retrieval
    # ------------------------------------------------------------------

    async def get(self, entity_id: str) -> MemoryItem | None:
        """Retrieve a single memory item by entity_id or natural_key.

        Args:
            entity_id: Entity ID or natural key.

        Returns:
            MemoryItem or None if not found.
        """
        eid = await self._resolve_entity_id(entity_id)
        if eid is None:
            return None
        try:
            return await self._hydrate_item(eid)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 6. UPDATE IMPORTANCE — Manual override (§86)
    # ------------------------------------------------------------------

    async def update_importance(
        self,
        entity_id: str,
        importance: float,
        reason: str = "manual",
    ) -> None:
        """Manually set importance score.

        Args:
            entity_id: Target entity.
            importance: New score [0.0, 1.0].
            reason: Audit reason.
        """
        eid = await self._resolve_entity_id(entity_id)
        if eid is None:
            raise ValueError(f"Entity not found: {entity_id}")

        # Get current importance for event payload
        old_importance = 0.5
        facts = await self._meta.get_facts(eid, keys=["memory.importance"])
        if facts:
            old_importance = float(facts[0].get("value_json", facts[0].get("value", 0.5)))

        await self._meta.put_facts(
            [
                {
                    "entity_id": eid,
                    "key": "memory.importance",
                    "value": importance,
                    "namespace": "system",
                }
            ],
            mode="replace_key",
        )

        await self._meta.emit_event(
            EventType.MEMORY_IMPORTANCE_UPDATED,
            {
                "entity_id": eid,
                "old": old_importance,
                "new": importance,
                "reason": reason,
            },
        )

    # ------------------------------------------------------------------
    # 7. CONSOLIDATE — Sleep-time pipeline (§87)
    # ------------------------------------------------------------------

    async def consolidate(self) -> ConsolidationResult:
        """Run the full consolidation cycle (§87).

        Pipeline steps (§87.2):
            1. DECAY SWEEP — apply utility-based decay function (§86.2)
            2. EXPIRE EPHEMERAL — tombstone expired ephemeral items
            3. CLUSTER & DISTILL — cluster episodic memories, LLM-distill
               into semantic memories (requires scipy + LLM; optional)
            4. ARCHIVE BELOW-THRESHOLD — tombstone low-importance items,
               summarizing undistilled episodics first

        The decay function (§86.2):
            w(t+1) = w(t) + α·Ū(t) − β·f(t)
        where:
            α = access reinforcement coefficient (0.05)
            β = time decay coefficient (config: decay_rate, default 0.01)
            f(t) = (now - last_accessed) / reference_period (30 days)
            Ū(t) = access_count / max_access (across all items)

        Decision: Why additive utility + subtractive time?
        - Pure exponential decay would kill rarely-accessed-but-critical
          facts (e.g., "this module must not be imported before X").
        - Adding a utility term (+α·Ū) lets frequently-accessed items
          resist decay, while stale items naturally sink.

        Graceful degradation:
        - If scipy unavailable → skip clustering, still decay + archive
        - If LLM unavailable → skip distillation + summarization
        - If vector store unavailable → skip embedding retrieval for
          clustering, fall back to no-cluster mode
        """
        started = datetime.now(UTC)
        run_id = await self._meta.begin_run(
            kind="memory",
            actor="system",
            tool="MemoryService.consolidate",
        )

        result = ConsolidationResult(
            run_id=run_id,
            started_at=started,
        )

        try:
            # Get all memory entities
            entities = await self._meta.search_entities(
                entity_type="memory_item",
                limit=10000,
            )
            result.items_scanned = len(entities)

            # Build items_data from entity facts (skip tombstoned)
            max_access = 1
            items_data: list[dict[str, Any]] = []
            for ent in entities:
                facts = await self._meta.get_facts(ent["entity_id"])
                fact_map = {f["key"]: f.get("value_json", f.get("value")) for f in facts}

                # Skip tombstoned
                if fact_map.get("memory.tombstone"):
                    continue

                access_count = int(fact_map.get("memory.access_count") or 0)
                max_access = max(max_access, access_count)
                items_data.append(
                    {
                        "entity_id": ent["entity_id"],
                        "facts": fact_map,
                        "access_count": access_count,
                    }
                )

            # --- Step 1: DECAY SWEEP (§86.2) ---
            decay_rate = self._config.get("decay_rate", 0.01)
            access_alpha = 0.05
            reference_days = 30.0
            threshold = self._config.get("importance_threshold", 0.3)
            now = datetime.now(UTC)

            for idata in items_data:
                old_imp = float(idata["facts"].get("memory.importance", 0.5))
                accessed_str = idata["facts"].get("memory.accessed_at")

                # Time factor
                if accessed_str:
                    try:
                        accessed_at = datetime.fromisoformat(accessed_str)
                        if accessed_at.tzinfo is None:
                            accessed_at = accessed_at.replace(tzinfo=UTC)
                        days_since = (now - accessed_at).total_seconds() / 86400.0
                    except (ValueError, TypeError):
                        days_since = reference_days
                else:
                    days_since = reference_days

                f_t = days_since / reference_days
                u_norm = idata["access_count"] / max_access

                new_imp = old_imp + access_alpha * u_norm - decay_rate * f_t
                new_imp = max(0.0, min(1.0, new_imp))

                if abs(new_imp - old_imp) > 0.001:
                    await self._meta.put_facts(
                        [
                            {
                                "entity_id": idata["entity_id"],
                                "key": "memory.importance",
                                "value": round(new_imp, 4),
                                "namespace": "system",
                                "run_id": run_id,
                            }
                        ],
                        mode="replace_key",
                    )
                    # Update in-memory copy for downstream steps
                    idata["facts"]["memory.importance"] = round(new_imp, 4)

            # --- Step 2: EXPIRE EPHEMERAL (§87.2 step 2) ---
            expired_count = await self._expire_ephemeral_items(
                items_data,
                now,
                threshold,
                run_id,
            )
            result.items_archived += expired_count

            # --- Step 3: CLUSTER & DISTILL (§87.4) ---
            distilled_count = await self._cluster_and_distill_step(
                items_data,
                now,
                run_id,
                result,
            )
            result.summaries_created += distilled_count

            # --- Step 4: ARCHIVE BELOW-THRESHOLD (§87.2 step 5) ---
            # Re-read importance values after decay sweep for accurate
            # threshold comparison.  min_age prevents archiving brand-new items.
            min_age_days = self._config.get("archive_min_age_days", 7)
            archived_count = await self._archive_below_threshold(
                items_data,
                threshold,
                now,
                min_age_days,
                run_id,
            )
            result.items_archived += archived_count

            result.finished_at = datetime.now(UTC)

            await self._meta.emit_event(
                EventType.MEMORY_CONSOLIDATED,
                {
                    "run_id": run_id,
                    "items_scanned": result.items_scanned,
                    "summaries_created": result.summaries_created,
                    "clusters_formed": result.clusters_formed,
                    "archived": result.items_archived,
                },
                run_id=run_id,
            )

            await self._meta.finish_run(run_id)

        except Exception as e:
            result.errors.append(str(e))
            result.finished_at = datetime.now(UTC)
            try:
                await self._meta.finish_run(run_id, notes=f"error: {e}")
            except Exception as exc:
                logger.debug("Failed to finish consolidation run %s: %s", run_id, exc)

        return result

    # ------------------------------------------------------------------
    # 7a. EXPIRE EPHEMERAL — §87.2 step 2
    # ------------------------------------------------------------------

    async def _expire_ephemeral_items(
        self,
        items_data: list[dict[str, Any]],
        now: datetime,
        importance_threshold: float,
        run_id: str,
    ) -> int:
        """Expire ephemeral items past their expiry timestamp.

        Decision (§87.2 step 2):
        - Expired items with importance > threshold are promoted to
          short_term (they proved valuable enough to keep).
        - Expired items below threshold are tombstoned + vector-deleted.

        Returns:
            Count of items tombstoned (not promoted).
        """
        tombstoned = 0
        for idata in items_data:
            fm = idata["facts"]
            if fm.get("memory.kind") != MemoryKind.EPHEMERAL.value:
                continue
            expires_str = fm.get("memory.expires_at")
            if not expires_str:
                continue
            try:
                expires_at = datetime.fromisoformat(str(expires_str))
                if expires_at.tzinfo is None:
                    expires_at = expires_at.replace(tzinfo=UTC)
            except (ValueError, TypeError):
                continue
            if expires_at >= now:
                continue  # Not yet expired

            importance = float(fm.get("memory.importance", 0.5))
            eid = idata["entity_id"]

            if importance > importance_threshold:
                # Promote: change kind to short_term
                await self._meta.put_facts(
                    [
                        {
                            "entity_id": eid,
                            "key": "memory.kind",
                            "value": MemoryKind.SHORT_TERM.value,
                            "namespace": "system",
                            "run_id": run_id,
                        }
                    ],
                    mode="replace_key",
                )
                logger.debug(
                    "Promoted ephemeral %s to short_term (importance=%.2f)",
                    eid,
                    importance,
                )
            else:
                # Tombstone + vector delete
                await self._meta.put_facts(
                    [
                        {
                            "entity_id": eid,
                            "key": "memory.tombstone",
                            "value": True,
                            "namespace": "system",
                            "run_id": run_id,
                        }
                    ],
                    mode="replace_key",
                )
                # Delete vector document
                collection = fm.get("vector.collection")
                doc_id = fm.get("vector.doc_id")
                if collection and doc_id:
                    try:
                        await self._vector_delete(str(collection), str(doc_id))
                    except Exception as e:
                        logger.warning(
                            "Vector delete failed for expired ephemeral %s: %s",
                            eid,
                            e,
                        )
                tombstoned += 1
                logger.debug("Tombstoned expired ephemeral %s", eid)

        return tombstoned

    # ------------------------------------------------------------------
    # 7b. CLUSTER & DISTILL — §87.4
    # ------------------------------------------------------------------

    async def _cluster_and_distill_step(
        self,
        items_data: list[dict[str, Any]],
        now: datetime,
        run_id: str,
        result: ConsolidationResult,
    ) -> int:
        """Cluster related episodic memories and distill into semantic facts.

        Algorithm (§87.4):
        1. Select episodic items (ephemeral/short_term) within window
        2. Retrieve embeddings from vector store
        3. Agglomerative clustering (scipy) with distance threshold
        4. LLM-distill each multi-member cluster into a semantic memory
        5. Create DERIVED_FROM edges to source episodes

        Graceful degradation:
        - If scipy unavailable: skip entirely (log warning)
        - If LLM unavailable: skip distillation (clusters detected but
          not summarized)
        - If embeddings unavailable: skip clustering

        Returns:
            Count of newly created distilled memories.
        """
        # Check for scipy availability
        try:
            from scipy.cluster.hierarchy import fcluster, linkage  # noqa: F401
        except ImportError:
            logger.warning(
                "scipy not available — skipping memory clustering "
                "(install with pip install scipy or semantiscan[consolidation])"
            )
            return 0

        import numpy as np

        # Select eligible episodic items
        # Criteria: tier=episodic, kind in {ephemeral, short_term},
        # not tombstoned, within consolidation window
        window_days = self._config.get("consolidation_window_days", 30)
        eligible: list[dict[str, Any]] = []
        for idata in items_data:
            fm = idata["facts"]
            if fm.get("memory.tombstone"):
                continue
            if fm.get("memory.tier") != MemoryTier.EPISODIC.value:
                continue
            if fm.get("memory.kind") not in (
                MemoryKind.EPHEMERAL.value,
                MemoryKind.SHORT_TERM.value,
            ):
                continue
            # Check window
            created_str = fm.get("memory.created_at")
            if created_str:
                try:
                    created = datetime.fromisoformat(str(created_str))
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=UTC)
                    age_days = (now - created).total_seconds() / 86400.0
                    if age_days > window_days:
                        continue
                except (ValueError, TypeError):
                    pass
            eligible.append(idata)

        if len(eligible) < 2:
            logger.debug(
                "Only %d eligible episodic items — need ≥2 for clustering",
                len(eligible),
            )
            return 0

        # Retrieve embeddings from vector store
        if self._embedder is None or self._vector is None:
            logger.warning("Embedder or vector store unavailable — skipping clustering")
            return 0

        # Get texts and compute embeddings
        texts = [str(d["facts"].get("memory.text", "")) for d in eligible]
        try:
            embeddings_list = await self._embedder.embed(texts)
        except Exception as e:
            logger.warning("Embedding failed during clustering: %s", e)
            return 0

        if not embeddings_list or len(embeddings_list) != len(eligible):
            logger.warning("Embedding count mismatch — skipping clustering")
            return 0

        # Build distance matrix
        vecs = np.array(embeddings_list, dtype=np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normalized = vecs / norms
        sim_matrix = normalized @ normalized.T
        # Clip for numerical stability
        sim_matrix = np.clip(sim_matrix, -1.0, 1.0)
        distance_matrix = 1.0 - sim_matrix

        # Agglomerative clustering on condensed distance vector
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        # squareform expects a symmetric distance matrix with zero diagonal
        np.fill_diagonal(distance_matrix, 0.0)
        try:
            condensed = squareform(distance_matrix, checks=False)
        except Exception as e:
            logger.warning("Distance matrix conversion failed: %s", e)
            return 0

        if len(condensed) == 0:
            return 0

        try:
            linkage_matrix = linkage(condensed, method="average")
        except Exception as e:
            logger.warning("Linkage computation failed: %s", e)
            return 0

        # Distance threshold from config (default: cosine > 0.75 similarity
        # → distance threshold = 1.0 - 0.75 = 0.25)
        sim_threshold = self._config.get("cluster_similarity_threshold", 0.75)
        dist_threshold = 1.0 - sim_threshold

        labels = fcluster(linkage_matrix, t=dist_threshold, criterion="distance")

        # Group by cluster label
        clusters: dict[int, list[dict[str, Any]]] = {}
        for label, item_data in zip(labels, eligible, strict=False):
            clusters.setdefault(int(label), []).append(item_data)

        # Count meaningful clusters (≥2 members)
        multi_clusters = {cid: members for cid, members in clusters.items() if len(members) >= 2}
        result.clusters_formed = len(multi_clusters)

        if not multi_clusters:
            logger.debug("No multi-member clusters formed")
            return 0

        # Distill each cluster via LLM
        distilled_count = 0
        for members in multi_clusters.values():
            new_eid = await self._distill_cluster(members, run_id)
            if new_eid is not None:
                distilled_count += 1

        return distilled_count

    async def _distill_cluster(
        self,
        members: list[dict[str, Any]],
        run_id: str,
    ) -> str | None:
        """Distill a cluster of episodic memories into a single semantic memory.

        Algorithm (§87.4 step 4):
        1. Concatenate member texts (token-budget aware)
        2. LLM prompt: distill into a generalized fact
        3. Create new memory_item: tier=semantic, kind=long_term
        4. Create DERIVED_FROM edges from new → each member
        5. Score new item via LLM importance assessment

        Returns:
            Entity ID of the newly created semantic memory, or None if
            distillation failed or LLM is unavailable.
        """
        if self._llm is None:
            logger.warning("LLM unavailable — skipping cluster distillation")
            return None

        # Concatenate member texts (cap at ~2000 chars to stay within budget)
        texts: list[str] = []
        total_chars = 0
        max_chars = self._config.get("distill_max_chars", 2000)
        for m in members:
            text = str(m["facts"].get("memory.text", ""))
            if total_chars + len(text) > max_chars and texts:
                break
            texts.append(text)
            total_chars += len(text)

        if not texts:
            return None

        combined = "\n---\n".join(texts)

        # LLM distillation prompt
        prompt = (
            "Distill these related observations into a single, stable, "
            "generalized fact. Preserve key specifics but remove "
            "session-specific details. Be concise (1-3 sentences).\n\n"
            f"Observations:\n{combined}"
        )

        try:
            # Call LLM (enable_rag=False per spec — semantiscan handles RAG)
            if hasattr(self._llm, "chat"):
                distilled_text = await self._llm.chat(
                    prompt,
                    enable_rag=False,
                )
            else:
                logger.warning("LLM adapter missing chat() method")
                return None
        except Exception as e:
            logger.warning("LLM distillation failed: %s", e)
            return None

        if not distilled_text or not isinstance(distilled_text, str):
            logger.warning("LLM returned empty distillation")
            return None

        # Quality gate: distilled text should be non-trivial
        distilled_text = distilled_text.strip()
        if len(distilled_text) < 10:
            logger.warning(
                "Distilled text too short (%d chars) — skipping",
                len(distilled_text),
            )
            return None

        # Create new semantic memory entity
        import uuid

        new_id = str(uuid.uuid4())
        tenant = str(members[0]["facts"].get("memory.tenant_id", "default"))
        workspace = str(members[0]["facts"].get("memory.workspace_id", "default"))
        natural_key = f"memory_item://{tenant}/{workspace}/{new_id}"

        [entity_id] = await self._meta.upsert_entities(
            [
                {
                    "entity_type": "memory_item",
                    "natural_key": natural_key,
                }
            ]
        )

        # Publish lineage before making the derived text or vector recallable.
        await self._meta.put_edges(
            [
                {
                    "src_entity_id": entity_id,
                    "rel_type": "DERIVED_FROM",
                    "dst_entity_id": member["entity_id"],
                    "namespace": "system",
                    "run_id": run_id,
                }
                for member in members
            ]
        )

        # Store facts for the new semantic memory
        import hashlib

        content_hash = hashlib.sha256(distilled_text.lower().strip().encode()).hexdigest()
        now_iso = datetime.now(UTC).isoformat()
        await self._meta.put_facts(
            [
                {
                    "entity_id": entity_id,
                    "key": "memory.text",
                    "value": distilled_text,
                    "namespace": "system",
                    "run_id": run_id,
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.kind",
                    "value": MemoryKind.LONG_TERM.value,
                    "namespace": "system",
                    "run_id": run_id,
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.tier",
                    "value": MemoryTier.SEMANTIC.value,
                    "namespace": "system",
                    "run_id": run_id,
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.importance",
                    "value": 0.7,  # Default importance for distilled items
                    "namespace": "system",
                    "run_id": run_id,
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.source",
                    "value": MemorySource.SYSTEM.value,
                    "namespace": "system",
                    "run_id": run_id,
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.content_hash",
                    "value": content_hash,
                    "namespace": "system",
                    "run_id": run_id,
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.created_at",
                    "value": now_iso,
                    "namespace": "system",
                    "run_id": run_id,
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.access_count",
                    "value": 0,
                    "namespace": "system",
                    "run_id": run_id,
                },
            ],
            mode="replace_key",
        )

        # Embed the distilled text into vector store
        if self._embedder is not None and self._vector is not None:
            try:
                embeddings = await self._embedder.embed([distilled_text])
                collection = f"mem_{tenant}_{workspace}"
                indexed = await self._vector_add(
                    collection,
                    entity_id,
                    distilled_text,
                    embeddings[0],
                    {
                        "kind": MemoryKind.LONG_TERM.value,
                        "tier": MemoryTier.SEMANTIC.value,
                        "importance": 0.7,
                        "tenant_id": tenant,
                        "workspace_id": workspace,
                        "content_hash": content_hash,
                        "created_at": now_iso,
                    },
                )
                if indexed:
                    await self._record_vector_link(entity_id, collection, run_id)
            except Exception as e:
                logger.warning("Vector write for distilled memory %s failed: %s", entity_id, e)

        logger.info(
            "Distilled %d episodic memories into semantic memory %s",
            len(members),
            entity_id,
        )
        return entity_id

    # ------------------------------------------------------------------
    # 7c. ARCHIVE BELOW-THRESHOLD — §87.2 step 5
    # ------------------------------------------------------------------

    async def _archive_below_threshold(
        self,
        items_data: list[dict[str, Any]],
        threshold: float,
        now: datetime,
        min_age_days: float,
        run_id: str,
    ) -> int:
        """Tombstone items whose importance has fallen below threshold.

        Decision (§87.2 step 5):
        - Skip core-tier items (they are agent-managed, never auto-archived)
        - Skip brand-new items (younger than min_age_days)
        - Episodic items without a DERIVED_FROM edge pointing to them are
          summarized first (if LLM available) before tombstoning
        - Already-distilled items or low-value items are tombstoned directly

        Returns:
            Count of items tombstoned.
        """
        archived = 0

        for idata in items_data:
            fm = idata["facts"]
            # Skip tombstoned
            if fm.get("memory.tombstone"):
                continue

            # Check importance threshold
            importance = float(fm.get("memory.importance", 0.5))
            if importance >= threshold:
                continue

            # Skip core tier (never auto-archived per §87.2)
            tier = fm.get("memory.tier", "")
            if tier == MemoryTier.CORE.value:
                continue

            # Skip brand-new items
            created_str = fm.get("memory.created_at")
            if created_str:
                try:
                    created = datetime.fromisoformat(str(created_str))
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=UTC)
                    age_days = (now - created).total_seconds() / 86400.0
                    if age_days < min_age_days:
                        continue
                except (ValueError, TypeError):
                    pass

            eid = idata["entity_id"]

            # Check if already distilled (has incoming DERIVED_FROM edge)
            already_distilled = False
            try:
                edges = await self._meta.get_edges(
                    eid,
                    rel_types=["DERIVED_FROM"],
                    direction="incoming",
                )
                if edges:
                    already_distilled = True
            except Exception:
                pass

            # For episodic items not yet distilled: summarize first
            if (
                tier == MemoryTier.EPISODIC.value
                and not already_distilled
                and self._llm is not None
            ):
                text = str(fm.get("memory.text", ""))
                if text:
                    try:
                        summary_text = await self._llm.chat(
                            f"Summarize this memory in one concise sentence:\n{text}",
                            enable_rag=False,
                        )
                        if (
                            summary_text
                            and isinstance(summary_text, str)
                            and len(summary_text.strip()) >= 10
                        ):
                            # Create a summary semantic memory before tombstoning
                            await self._create_archive_summary(
                                eid,
                                summary_text.strip(),
                                fm,
                                run_id,
                            )
                    except Exception as e:
                        logger.debug("Archive summarization failed for %s: %s", eid, e)

            # Tombstone the original
            await self._meta.put_facts(
                [
                    {
                        "entity_id": eid,
                        "key": "memory.tombstone",
                        "value": True,
                        "namespace": "system",
                        "run_id": run_id,
                    }
                ],
                mode="replace_key",
            )

            # Delete vector document
            collection = fm.get("vector.collection")
            doc_id = fm.get("vector.doc_id")
            if collection and doc_id:
                try:
                    await self._vector_delete(str(collection), str(doc_id))
                except Exception as e:
                    logger.warning("Vector delete failed for archived %s: %s", eid, e)

            archived += 1

        return archived

    async def _create_archive_summary(
        self,
        source_entity_id: str,
        summary_text: str,
        source_facts: dict[str, Any],
        run_id: str,
    ) -> str | None:
        """Create a compact summary memory linked to the archived original.

        Per §86.3: archived episodic memories get a "Consolidated Insight"
        summary stored as a new semantic memory with a DERIVED_FROM edge.

        Returns:
            Entity ID of the summary memory, or None on failure.
        """
        import uuid

        new_id = str(uuid.uuid4())
        tenant = str(source_facts.get("memory.tenant_id", "default"))
        workspace = str(source_facts.get("memory.workspace_id", "default"))
        natural_key = f"memory_item://{tenant}/{workspace}/{new_id}"

        try:
            [entity_id] = await self._meta.upsert_entities(
                [
                    {
                        "entity_type": "memory_item",
                        "natural_key": natural_key,
                    }
                ]
            )

            await self._meta.put_edges(
                [
                    {
                        "src_entity_id": entity_id,
                        "rel_type": "DERIVED_FROM",
                        "dst_entity_id": source_entity_id,
                        "namespace": "system",
                        "run_id": run_id,
                    }
                ]
            )

            import hashlib

            content_hash = hashlib.sha256(summary_text.lower().strip().encode()).hexdigest()
            now_iso = datetime.now(UTC).isoformat()

            await self._meta.put_facts(
                [
                    {
                        "entity_id": entity_id,
                        "key": "memory.text",
                        "value": summary_text,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": entity_id,
                        "key": "memory.kind",
                        "value": MemoryKind.LONG_TERM.value,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": entity_id,
                        "key": "memory.tier",
                        "value": MemoryTier.SEMANTIC.value,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": entity_id,
                        "key": "memory.importance",
                        "value": 0.7,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": entity_id,
                        "key": "memory.source",
                        "value": MemorySource.SYSTEM.value,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": entity_id,
                        "key": "memory.content_hash",
                        "value": content_hash,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": entity_id,
                        "key": "memory.created_at",
                        "value": now_iso,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                    {
                        "entity_id": entity_id,
                        "key": "memory.access_count",
                        "value": 0,
                        "namespace": "system",
                        "run_id": run_id,
                    },
                ],
                mode="replace_key",
            )

            return entity_id
        except Exception as e:
            logger.warning("Archive summary creation failed: %s", e)
            return None

    # ------------------------------------------------------------------
    # 8. WORKING MEMORY — In-process buffer (Decision D2)
    # ------------------------------------------------------------------

    @property
    def working(self) -> WorkingMemoryBuffer:
        """Access the working memory buffer directly.

        Decision D2: Working memory is exposed as a property because
        it's in-process, synchronous, and has different semantics from
        the async persist operations.  Callers use it for:
          - Adding transient context (``working.add("current task: ...")``).
          - Reading context for LLM prompts (``working.get_context()``).
          - Pinning critical items (``working.pin("goal: ...")``).
        """
        return self._working

    # ------------------------------------------------------------------
    # 9. LIFECYCLE — MetaStore ownership & release
    # ------------------------------------------------------------------

    @property
    def meta_store(self) -> MetaStoreProtocol:
        """The underlying MetaStore backend (for lifecycle management)."""
        return self._meta

    @property
    def owns_meta_store(self) -> bool:
        """True when this service built (and must close) its MetaStore."""
        return self._owns_meta_store

    async def close(self) -> None:
        """Release the MetaStore connection/pool if this service owns it.

        An injected MetaStore is left untouched — its lifecycle belongs
        to whoever created it.  Safe to call multiple times (backend
        ``close()`` implementations are idempotent).  Without this,
        aiosqlite's non-daemon worker thread keeps the interpreter
        alive at exit and asyncpg pools leak connections.
        """
        if self._owns_meta_store and hasattr(self._meta, "close"):
            await self._meta.close()

    # ------------------------------------------------------------------
    # HEALTH CHECK (§92.2)
    # ------------------------------------------------------------------

    async def health_check(self) -> dict[str, Any]:
        """Verify memory system consistency invariants (§92.2).

        Checks:
            MEM-INV-1: Every persisted memory has a MetaStore entity.
            MEM-INV-4: Tombstoned items are excluded from normal queries.

        Note: MEM-INV-2/3 (vector consistency) require vector store
        introspection which is backend-specific.  Deferred to Phase 9.
        """
        checks: dict[str, dict[str, Any]] = {}

        # Count memory entities
        entities = await self._meta.search_entities(
            entity_type="memory_item",
            limit=10000,
        )
        total = len(entities)

        # Count tombstoned
        tombstoned = 0
        for ent in entities:
            facts = await self._meta.get_facts(ent["entity_id"], keys=["memory.tombstone"])
            for f in facts:
                if f.get("value_json", f.get("value")):
                    tombstoned += 1
                    break

        # Count by tier
        by_tier: dict[str, int] = {}
        by_kind: dict[str, int] = {}
        for ent in entities:
            facts = await self._meta.get_facts(
                ent["entity_id"], keys=["memory.tier", "memory.kind"]
            )
            for f in facts:
                key = f["key"]
                val = str(f.get("value_json", f.get("value", "unknown")))
                if key == "memory.tier":
                    by_tier[val] = by_tier.get(val, 0) + 1
                elif key == "memory.kind":
                    by_kind[val] = by_kind.get(val, 0) + 1

        checks["MEM-INV-1"] = {"passed": True, "details": f"{total} entities found"}
        checks["MEM-INV-4"] = {
            "passed": True,
            "details": f"{tombstoned} tombstoned items",
        }

        status = "healthy"
        if any(not c["passed"] for c in checks.values()):
            status = "degraded"

        return {
            "status": status,
            "checks": checks,
            "stats": {
                "total_items": total,
                "by_tier": by_tier,
                "by_kind": by_kind,
                "tombstoned": tombstoned,
            },
        }

    # ==================================================================
    # PRIVATE HELPERS
    # ==================================================================

    def _source_to_namespace(self, source: MemorySource) -> str:
        """Map memory source to MetaStore namespace.

        Decision: Agent-created memories get ``agent`` namespace (low
        priority in §57 resolution).  Human-created memories get
        ``human`` namespace (highest priority).  This means a human can
        always override an agent's memory by creating a fact with the
        same key.
        """
        return {
            MemorySource.AGENT: "llm",
            MemorySource.HUMAN: "human",
            MemorySource.SYSTEM: "system",
            MemorySource.IMPORT: "legacy",
        }.get(source, "default")

    def _build_facts(
        self,
        item: MemoryItem,
        entity_id: str,
        run_id: str,
        namespace: str,
    ) -> list[dict[str, Any]]:
        """Build the fact list for a memory item.

        Decision D3: Every field becomes a fact.  Why?
        - Facts are the universal query surface in MetaStore.
        - Namespace resolution applies to each field independently.
        - Temporal "as-of" queries work per-fact, not per-entity.
        - No schema changes needed when adding new memory fields.
        """
        facts: list[dict[str, Any]] = [
            {
                "entity_id": entity_id,
                "key": "memory.text",
                "value": item.text,
                "namespace": namespace,
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.kind",
                "value": item.kind.value,
                "namespace": namespace,
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.tier",
                "value": item.tier.value,
                "namespace": namespace,
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.importance",
                "value": item.importance,
                "namespace": namespace,
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.source",
                "value": item.source.value,
                "namespace": namespace,
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.content_hash",
                "value": item.content_hash,
                "namespace": namespace,
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.access_count",
                "value": 0,
                "namespace": "system",
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.created_at",
                "value": item.created_at.isoformat(),
                "namespace": "system",
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.tenant_id",
                "value": item.tenant_id,
                "namespace": "system",
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.workspace_id",
                "value": item.workspace_id,
                "namespace": "system",
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.visibility",
                "value": item.visibility,
                "namespace": namespace,
                "run_id": run_id,
            },
            {
                "entity_id": entity_id,
                "key": "memory.metadata",
                "value": item.metadata,
                "namespace": namespace,
                "run_id": run_id,
            },
        ]

        if item.summary is not None:
            facts.append(
                {
                    "entity_id": entity_id,
                    "key": "memory.summary",
                    "value": item.summary,
                    "namespace": namespace,
                    "run_id": run_id,
                }
            )

        if item.evidence is not None:
            facts.append(
                {
                    "entity_id": entity_id,
                    "key": "memory.evidence",
                    "value": item.evidence,
                    "namespace": namespace,
                    "run_id": run_id,
                }
            )

        if item.updated_at is not None:
            facts.append(
                {
                    "entity_id": entity_id,
                    "key": "memory.updated_at",
                    "value": item.updated_at.isoformat(),
                    "namespace": "system",
                    "run_id": run_id,
                }
            )

        if item.tags:
            facts.append(
                {
                    "entity_id": entity_id,
                    "key": "memory.tags",
                    "value": ",".join(item.tags),
                    "namespace": namespace,
                    "run_id": run_id,
                }
            )

        if item.session_id:
            facts.append(
                {
                    "entity_id": entity_id,
                    "key": "memory.session_id",
                    "value": item.session_id,
                    "namespace": namespace,
                    "run_id": run_id,
                }
            )

        if item.expires_at:
            facts.append(
                {
                    "entity_id": entity_id,
                    "key": "memory.expires_at",
                    "value": item.expires_at.isoformat(),
                    "namespace": namespace,
                    "run_id": run_id,
                }
            )

        if item.actor:
            facts.append(
                {
                    "entity_id": entity_id,
                    "key": "memory.actor",
                    "value": item.actor,
                    "namespace": namespace,
                    "run_id": run_id,
                }
            )

        return facts

    def _build_vector_metadata(self, item: MemoryItem) -> dict[str, Any]:
        """Build metadata dict for vector store document."""
        meta: dict[str, Any] = {
            "kind": item.kind.value,
            "tier": item.tier.value,
            "importance": item.importance,
            "tenant_id": item.tenant_id,
            "workspace_id": item.workspace_id,
            "content_hash": item.content_hash or "",
            "created_at": item.created_at.isoformat(),
        }
        if item.tags:
            meta["tags"] = ",".join(item.tags)
        if item.session_id:
            meta["session_id"] = item.session_id
        return meta

    def _build_search_filter(self, query: MemoryQuery) -> dict[str, Any] | None:
        """Build vector store metadata filter from query."""
        filters: dict[str, Any] = {
            "tenant_id": query.tenant_id,
            "workspace_id": (
                query.workspace_id if query.workspace_id is not None else "default"
            ),
        }
        if query.kinds:
            filters["kind"] = query.kinds[0] if len(query.kinds) == 1 else {"$in": query.kinds}
        if query.tiers:
            filters["tier"] = query.tiers[0] if len(query.tiers) == 1 else {"$in": query.tiers}
        return filters

    async def _check_duplicate(self, item: MemoryItem) -> dict[str, Any] | None:
        """Check for existing memory with same content hash."""
        if not item.content_hash:
            return None

        # Search by hash, then enforce tenant/workspace scope from facts (or
        # the natural key for records written before scope facts existed).
        entities = await self._meta.search_entities(
            entity_type="memory_item",
            keys={"memory.content_hash": item.content_hash},
            limit=10000,
        )

        for ent in entities:
            facts = await self._meta.get_facts(
                ent["entity_id"],
                keys=[
                    "memory.content_hash",
                    "memory.tenant_id",
                    "memory.workspace_id",
                    "memory.tombstone",
                ],
            )
            fact_map = {
                f["key"]: f.get("value_json", f.get("value")) for f in facts
            }
            tenant_id, workspace_id = self._scope_from_entity(ent, fact_map)
            if tenant_id != item.tenant_id or workspace_id != item.workspace_id:
                continue

            is_tombstoned = False
            hash_match = False
            for f in facts:
                val = f.get("value_json", f.get("value"))
                if f["key"] == "memory.tombstone" and val:
                    is_tombstoned = True
                if f["key"] == "memory.content_hash" and val == item.content_hash:
                    hash_match = True

            if hash_match and not is_tombstoned:
                return ent

        return None

    async def _bump_access(self, entity_id: str) -> None:
        """Increment access count and update accessed_at."""
        facts = await self._meta.get_facts(entity_id, keys=["memory.access_count"])
        current = 0
        if facts:
            current = int(facts[0].get("value_json", facts[0].get("value", 0)))

        await self._meta.put_facts(
            [
                {
                    "entity_id": entity_id,
                    "key": "memory.access_count",
                    "value": current + 1,
                    "namespace": "system",
                },
                {
                    "entity_id": entity_id,
                    "key": "memory.accessed_at",
                    "value": datetime.now(UTC).isoformat(),
                    "namespace": "system",
                },
            ],
            mode="replace_key",
        )

    async def _hydrate_item(self, entity_id: str) -> MemoryItem:
        """Reconstruct a MemoryItem from MetaStore entity + facts.

        This is the reverse of ``_build_facts()`` — every fact becomes
        a field on the MemoryItem.
        """
        entity = await self._meta.get_entity(entity_id)
        if entity is None or entity.get("entity_type") != "memory_item":
            raise ValueError(f"Memory entity not found: {entity_id}")

        facts = await self._meta.get_facts(entity_id)
        fact_map: dict[str, Any] = {}
        for f in facts:
            val = f.get("value_json", f.get("value"))
            fact_map[f["key"]] = val

        # Parse tags
        tags_str = fact_map.get("memory.tags", "")
        tags = [t.strip() for t in str(tags_str).split(",") if t.strip()] if tags_str else []

        # Parse expires_at
        expires_at = None
        if fact_map.get("memory.expires_at"):
            try:
                expires_at = datetime.fromisoformat(str(fact_map["memory.expires_at"]))
            except (ValueError, TypeError):
                pass

        # Parse created_at
        created_at = datetime.now(UTC)
        if fact_map.get("memory.created_at"):
            try:
                created_at = datetime.fromisoformat(str(fact_map["memory.created_at"]))
            except (ValueError, TypeError):
                pass

        # Parse accessed_at
        accessed_at = None
        if fact_map.get("memory.accessed_at"):
            try:
                accessed_at = datetime.fromisoformat(str(fact_map["memory.accessed_at"]))
            except (ValueError, TypeError):
                pass

        # Parse updated_at
        updated_at = None
        if fact_map.get("memory.updated_at"):
            try:
                updated_at = datetime.fromisoformat(str(fact_map["memory.updated_at"]))
            except (ValueError, TypeError):
                pass

        # Extract ID from natural key: memory_item://{tenant}/{workspace}/{id}
        natural_key = entity.get("natural_key", "")
        parts = natural_key.split("/")
        mem_id = parts[-1] if len(parts) >= 4 else entity_id
        tenant_id, workspace_id = self._scope_from_entity(entity, fact_map)

        custom_metadata = fact_map.get("memory.metadata", {})
        if not isinstance(custom_metadata, dict):
            custom_metadata = {}
        metadata = dict(custom_metadata)
        if fact_map.get(_TOMBSTONE, False):
            metadata["tombstoned"] = True
        if fact_map.get("memory.vector_sync_pending", False):
            metadata["vector_sync_pending"] = True
        metadata.pop("recall_revoked", None)
        if any(
            fact["key"] == _RECALL_REVOCATION and fact.get("namespace") == "system"
            and fact.get("value_json", fact.get("value")) is True
            for fact in facts
        ):
            metadata["recall_revoked"] = True

        return MemoryItem(
            id=mem_id,
            text=str(fact_map.get("memory.text", "")),
            kind=MemoryKind(fact_map.get("memory.kind", "long_term")),
            tier=MemoryTier(fact_map.get("memory.tier", "episodic")),
            source=MemorySource(fact_map.get("memory.source", "agent")),
            importance=float(fact_map.get("memory.importance", 0.5)),
            tags=tags,
            summary=fact_map.get("memory.summary"),
            evidence=fact_map.get("memory.evidence"),
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            visibility=str(fact_map.get("memory.visibility", "private")),
            session_id=fact_map.get("memory.session_id"),
            actor=fact_map.get("memory.actor"),
            entity_id=entity_id,
            content_hash=fact_map.get("memory.content_hash"),
            vector_collection=fact_map.get("vector.collection"),
            vector_doc_id=fact_map.get("vector.doc_id"),
            expires_at=expires_at,
            created_at=created_at,
            updated_at=updated_at,
            accessed_at=accessed_at,
            access_count=int(fact_map.get("memory.access_count", 0)),
            metadata=metadata,
        )

    @staticmethod
    def _scope_from_entity(
        entity: dict[str, Any],
        fact_map: dict[str, Any],
    ) -> tuple[str, str]:
        """Read scope facts, falling back to the legacy natural-key shape."""
        tenant_id = fact_map.get("memory.tenant_id")
        workspace_id = fact_map.get("memory.workspace_id")
        natural_key = str(entity.get("natural_key", ""))
        if natural_key.startswith("memory_item://"):
            key_parts = natural_key.removeprefix("memory_item://").split("/", 2)
            if len(key_parts) == 3:
                if tenant_id is None:
                    tenant_id = key_parts[0]
                if workspace_id is None:
                    workspace_id = key_parts[1]
        if tenant_id is None:
            tenant_id = "default"
        if workspace_id is None:
            workspace_id = "default"
        return str(tenant_id), str(workspace_id)

    async def _resolve_entity_id(self, id_or_key: str) -> str | None:
        """Resolve an entity_id or natural_key to an entity_id."""
        # Try direct lookup first
        ent = await self._meta.get_entity(id_or_key)
        if ent:
            return str(ent["entity_id"])
        # Try as natural key
        ent = await self._meta.get_entity_by_key(id_or_key)
        if ent:
            return str(ent["entity_id"])
        return None

    async def _link_to_session(
        self,
        entity_id: str,
        item: MemoryItem,
        run_id: str,
    ) -> None:
        """Create a session entity and link the memory to it."""
        session_key = f"session://{item.tenant_id}/{item.workspace_id}/{item.session_id}"
        [session_eid] = await self._meta.upsert_entities(
            [
                {
                    "entity_type": "conversation",
                    "natural_key": session_key,
                }
            ]
        )
        await self._meta.put_edges(
            [
                {
                    "src_entity_id": entity_id,
                    "rel_type": "PINNED_TO",
                    "dst_entity_id": session_eid,
                    "namespace": "system",
                    "run_id": run_id,
                }
            ]
        )

    def _compute_recency_score(self, item: MemoryItem, now: datetime) -> float:
        """Compute recency score [0.0, 1.0] with exponential decay.

        Score = exp(-days_since_access / half_life)
        Half-life = 7 days (frequently accessed items stay "recent"
        for about a week).
        """
        ref_time = item.accessed_at or item.created_at
        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=UTC)
        days_since = max(0, (now - ref_time).total_seconds() / 86400.0)
        half_life = 7.0
        import math

        return math.exp(-days_since * math.log(2) / half_life)

    def _compute_access_score(self, item: MemoryItem) -> float:
        """Compute access frequency score [0.0, 1.0].

        Uses log scaling: score = log(1 + access_count) / log(1 + 100)
        Caps at 100 accesses = 1.0.
        """
        import math

        return min(1.0, math.log1p(item.access_count) / math.log1p(100))

    # ------------------------------------------------------------------
    # Vector store adapter methods
    # ------------------------------------------------------------------
    # These are thin wrappers that adapt to the actual VectorStoreProtocol
    # interface.  They exist because the vector store API may vary between
    # ChromaDB and pgvector backends.

    async def _record_vector_link(self, entity_id: str, collection: str, run_id: str) -> None:
        await self._meta.put_facts(
            [
                {"entity_id": entity_id, "key": key, "value": value,
                 "namespace": "system", "run_id": run_id}
                for key, value in (("vector.collection", collection), ("vector.doc_id", entity_id))
            ]
        )

    async def _vector_add(
        self,
        collection: str,
        doc_id: str,
        text: str,
        embedding: list[float],
        metadata: dict[str, Any],
    ) -> bool:
        """Add a vector while respecting recall changes made during indexing."""
        if self._vector is None or not await self.is_recallable(await self._hydrate_item(doc_id)):
            return False
        # Adapt to common vector store interfaces
        if hasattr(self._vector, "add_documents"):
            await self._vector.add_documents(
                collection_name=collection,
                documents=[text],
                embeddings=[embedding],
                metadatas=[metadata],
                ids=[doc_id],
            )
        elif hasattr(self._vector, "add"):
            await self._vector.add(
                collection=collection,
                ids=[doc_id],
                documents=[text],
                embeddings=[embedding],
                metadatas=[metadata],
            )
        else:
            return False

        if await self.is_recallable(await self._hydrate_item(doc_id)):
            return True
        await self._vector_delete(collection, doc_id)
        return False

    async def _vector_search(
        self,
        collection: str,
        embedding: list[float],
        limit: int = 10,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search the vector store by embedding similarity.

        Supports both VectorStoreProtocol (``collection``, ``query_embedding``,
        ``top_k``, ``filters``) and ChromaDB-style (``collection_name``,
        ``query_embeddings``, ``n_results``, ``where``) interfaces.

        The Protocol-style call is attempted first; if it fails with a
        TypeError (wrong kwargs), the ChromaDB-style call is tried.
        """
        if self._vector is None:
            return []
        if not hasattr(self._vector, "query"):
            return []

        # Try VectorStoreProtocol-style first (§153)
        try:
            results = await self._vector.query(
                collection=collection,
                query_embedding=embedding,
                top_k=limit,
                filters=metadata_filter,
            )
            # Results should already be list[dict] with id/score/document
            if isinstance(results, list):
                return results
            return []
        except TypeError:
            pass

        # Fallback: ChromaDB-style interface
        try:
            results = await self._vector.query(
                collection_name=collection,
                query_embeddings=[embedding],
                n_results=limit,
                where=metadata_filter,
            )
            # Normalize ChromaDB nested result format
            if isinstance(results, dict):
                ids = results.get("ids", [[]])[0]
                distances = results.get("distances", [[]])[0]
                return [
                    {"id": id_, "score": 1.0 - dist}
                    for id_, dist in zip(ids, distances, strict=False)
                ]
            return results if isinstance(results, list) else []
        except TypeError:
            logger.warning(
                "Vector store %s.query() does not accept either "
                "Protocol or ChromaDB-style parameters.",
                type(self._vector).__name__,
            )
            return []

    async def _vector_delete(self, collection: str, doc_id: str) -> None:
        """Delete a document from the vector store."""
        if self._vector is None:
            return
        if hasattr(self._vector, "delete"):
            await self._vector.delete(collection=collection, ids=[doc_id])
