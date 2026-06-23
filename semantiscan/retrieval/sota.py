# semantiscan/retrieval/sota.py
"""
SOTA Pipeline Orchestrator — Semantics + Objects + Time + Auth (§40.3).

Composes the four retrieval axes into a single pipeline:

    S — **Semantics**: Vector similarity + optional hybrid/BM25.
    O — **Objects**:   Graph expansion from seed results (§74, §100.2).
    T — **Time**:      Temporal filtering via MetaStore validity intervals.
    A — **Auth**:      ACL-based authorization filtering.

Usage::

    batch = await sota_retrieve(
        query,
        collection="my_code",
        storage=vec_store,
        embedder=embedder,
        meta_store=meta,
        graph_store=graph,
        as_of="2026-01-15T00:00:00Z",
        actor_id="user:alice",
    )

Architecture rules:
    - When ``graph_store`` is ``None``, O axis is skipped (graceful).
    - When ``meta_store`` is ``None``, T and A axes are skipped.
    - Every axis failure degrades gracefully (logged, never crashes).
    - The function is pure orchestration — all heavy lifting is
      delegated to existing retrieval, expansion, and MetaStore APIs.

References:
    - Spec §40:    The SOTA Retrieval Framework
    - Spec §40.2:  SOTA Axis Definitions (S, O, T, A)
    - Spec §40.3:  SOTA Orchestration
    - Spec §74:    Graph-Enhanced Retrieval Integration
    - Spec §100.2: Pattern 1 — Graph-Enhanced Vector Search
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any

from ..events import EventType, emit
from ..models.queries import RetrievalBatch, RetrievalResult
from .graph_expansion import GraphExpansionConfig, expand_results_with_graph

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================


@dataclass
class SOTAConfig:
    """Configuration for the SOTA retrieval pipeline (§40.4).

    Loaded from ``[semantiscan.retrieval.sota]`` in the config file.
    Controls which axes are enabled and their parameters.

    Attributes:
        base_strategy:         Strategy for the S axis (``"hybrid"`` recommended).
        base_strategy_config:  Config dict passed to the S-axis retriever.
        initial_k_multiplier:  Over-fetch factor for base retrieval to
                               allow for filtering/expansion losses.
        graph_expansion:       Configuration for the O axis.
        temporal_enabled:      Enable T axis (temporal filtering).
        auth_enabled:          Enable A axis (authorization filtering).
        rerank:                Apply cross-encoder reranking post-pipeline.
        rerank_model:          Cross-encoder model name for reranking.
    """

    base_strategy: str = "hybrid"
    base_strategy_config: dict[str, Any] = field(default_factory=dict)
    initial_k_multiplier: int = 3
    graph_expansion: GraphExpansionConfig = field(default_factory=GraphExpansionConfig)
    temporal_enabled: bool = True
    auth_enabled: bool = True
    auth_fail_closed: bool = False
    rerank: bool = False
    rerank_model: str | None = None

    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any]) -> SOTAConfig:
        """Build from a flat config dict (e.g. TOML section).

        Accepts keys from ``[semantiscan.retrieval.sota]`` and nested
        ``[semantiscan.retrieval.graph_expansion]``.

        Args:
            cfg: Configuration dictionary.

        Returns:
            Populated ``SOTAConfig``.
        """
        graph_cfg = cfg.get("graph_expansion", cfg.get("graph", {}))
        return cls(
            base_strategy=cfg.get("base_strategy", "hybrid"),
            base_strategy_config=cfg.get("base_strategy_config", {}),
            initial_k_multiplier=cfg.get("initial_k_multiplier", 3),
            graph_expansion=GraphExpansionConfig.from_config_dict(graph_cfg)
            if graph_cfg
            else GraphExpansionConfig(),
            temporal_enabled=cfg.get("temporal_enabled", True),
            auth_enabled=cfg.get("auth_enabled", True),
            auth_fail_closed=cfg.get("auth_fail_closed", False),
            rerank=cfg.get("rerank", False),
            rerank_model=cfg.get("rerank_model"),
        )


# =============================================================================
# TEMPORAL FILTER  (T axis — §40.2)
# =============================================================================


async def apply_temporal_filter(
    results: list[RetrievalResult],
    meta_store: Any,
    *,
    as_of: str | None = None,
) -> list[RetrievalResult]:
    """Filter results by temporal validity using MetaStore facts (§40.2 T axis).

    Checks each result's temporal validity interval against the ``as_of``
    reference point.  Results without temporal metadata are conservatively
    *included* (assume valid).

    When ``meta_store`` is ``None`` or ``as_of`` is ``None``, returns
    results unchanged.

    Args:
        results:     Current result list.
        meta_store:  ``MetaStoreProtocol`` implementation (or ``None``).
        as_of:       ISO timestamp or commit SHA for temporal reference.
                     ``None`` means "latest" — no filtering applied.

    Returns:
        Filtered result list containing only temporally valid results.
    """
    if meta_store is None or as_of is None or not results:
        return results

    filtered: list[RetrievalResult] = []
    excluded = 0

    for result in results:
        try:
            # Attempt to resolve temporal validity via get_resolved_facts.
            # If the MetaStore supports as_of parameter, it will filter
            # to facts valid at that point.  If get_resolved_facts returns
            # a non-empty result, the chunk is temporally valid.
            if hasattr(meta_store, "get_resolved_facts"):
                facts = await meta_store.get_resolved_facts(
                    entity_ids=[result.chunk_id],
                    as_of=as_of,
                )
                # If facts resolve, entity is valid at as_of
                if facts.get(result.chunk_id):
                    filtered.append(result)
                else:
                    # No facts at as_of.  Distinguish two cases:
                    #   (a) Entity exists but has no valid facts at as_of
                    #       → temporally expired → EXCLUDE
                    #   (b) Entity does not exist in MetaStore at all
                    #       → not tracked → conservatively INCLUDE
                    entity_exists = False
                    if hasattr(meta_store, "get_entity"):
                        entity = await meta_store.get_entity(result.chunk_id)
                        entity_exists = entity is not None

                    if entity_exists:
                        # Entity tracked but expired at as_of — exclude
                        excluded += 1
                        logger.debug(
                            "Temporal filter: excluding %s (no valid facts at as_of=%s)",
                            result.chunk_id,
                            as_of,
                        )
                    else:
                        # Entity not tracked in MetaStore — conservatively include
                        filtered.append(result)
            else:
                # MetaStore doesn't support resolved facts — include all
                filtered.append(result)
        except TypeError:
            # get_resolved_facts might not accept as_of parameter —
            # conservatively include the result
            filtered.append(result)
        except Exception as e:
            # On any failure, conservatively include the result
            logger.debug(
                "Temporal filter check failed for %s: %s",
                result.chunk_id,
                e,
            )
            filtered.append(result)

    if excluded > 0:
        logger.info(
            "Temporal filter (as_of=%s) excluded %d/%d results",
            as_of,
            excluded,
            len(results),
        )

    return filtered


# =============================================================================
# AUTH FILTER  (A axis — §40.2)
# =============================================================================


async def apply_auth_filter(
    results: list[RetrievalResult],
    meta_store: Any,
    *,
    actor_id: str | None = None,
    workspace: str | None = None,
    fail_closed: bool = False,
) -> list[RetrievalResult]:
    """Filter results by authorization facts (ACL) stored in MetaStore (§40.2 A axis).

    Checks ``policy.visibility`` and ``acl.tenant_id`` facts on each
    result's entity.  If the entity has a visibility restriction and
    the actor does not match, the result is excluded.

    When no ``actor_id`` is provided, no filtering is applied (open access).
    When ``meta_store`` is ``None``, returns results unchanged.

    Args:
        results:      Current result list.
        meta_store:   ``MetaStoreProtocol`` implementation (or ``None``).
        actor_id:     The acting user/agent identifier (e.g., ``"user:alice"``).
                      ``None`` means open access — no filtering applied.
        workspace:    Optional workspace/tenant scope for multi-tenant ACL.
        fail_closed:  If ``True``, exclude results when ACL check errors
                      (strict security mode).  If ``False`` (default), include
                      results on error (fail-open, permissive).

    Returns:
        Filtered result list containing only authorized results.
    """
    if meta_store is None or actor_id is None or not results:
        return results

    filtered: list[RetrievalResult] = []
    excluded = 0

    for result in results:
        try:
            # Check for ACL/policy facts on this entity
            if hasattr(meta_store, "get_resolved_facts"):
                facts = await meta_store.get_resolved_facts(
                    entity_ids=[result.chunk_id],
                )
                entity_facts = facts.get(result.chunk_id, {})

                # Check policy.visibility
                visibility = entity_facts.get("policy.visibility")
                if visibility is not None:
                    if visibility == "private":
                        # Check if actor is the owner
                        owner = entity_facts.get("policy.owner")
                        if owner and owner != actor_id:
                            excluded += 1
                            continue
                    elif visibility == "workspace":
                        # Check workspace membership
                        entity_ws = entity_facts.get("acl.workspace")
                        if entity_ws and workspace and entity_ws != workspace:
                            excluded += 1
                            continue

                # Check acl.tenant_id for multi-tenant isolation
                tenant = entity_facts.get("acl.tenant_id")
                if tenant is not None and workspace and tenant != workspace:
                    excluded += 1
                    continue

            filtered.append(result)

        except Exception as e:
            mode = "fail-closed" if fail_closed else "fail-open"
            logger.warning(
                "Auth filter check failed for %s (%s): %s",
                result.chunk_id,
                mode,
                e,
            )
            emit(
                EventType.RETRIEVAL_COMPLETE,
                data={
                    "component": "auth_filter",
                    "chunk_id": result.chunk_id,
                    "error": str(e),
                    "mode": mode,
                },
            )
            if not fail_closed:
                # Permissive: include result on error (default).
                filtered.append(result)
            else:
                # Strict: exclude result on error.
                excluded += 1

    if excluded > 0:
        logger.info(
            "Auth filter (actor=%s) excluded %d/%d results",
            actor_id,
            excluded,
            len(results),
        )

    return filtered


# =============================================================================
# SOTA ORCHESTRATOR  (§40.3)
# =============================================================================


async def sota_retrieve(
    query: str,
    *,
    collection: str,
    storage: Any,
    embedder: Any,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    llm: Any | None = None,
    meta_store: Any | None = None,
    graph_store: Any | None = None,
    config: SOTAConfig | None = None,
    retrieval_config: dict[str, Any] | None = None,
    as_of: str | None = None,
    actor_id: str | None = None,
    workspace: str | None = None,
) -> RetrievalBatch:
    """Full SOTA retrieval: Semantics + Objects + Time + Auth (§40.3).

    Orchestrates the complete retrieval lifecycle:

    1. **S** — Semantic recall via the base strategy (vector, hybrid, etc.).
    2. **O** — Object expansion via graph neighbor traversal.
    3. **T** — Temporal filtering via MetaStore validity intervals.
    4. **A** — Authorization filtering via ACL facts.
    5. Optional cross-encoder reranking for precision.

    Each axis degrades gracefully when its dependencies are unavailable:
    no ``graph_store`` → O skipped; no ``meta_store`` → T and A skipped.

    Args:
        query:             User query string.
        collection:        Collection to search.
        storage:           Vector store backend (``VectorStoreProtocol``).
        embedder:          Embedding generator (``EmbedderProtocol``).
        top_k:             Final number of results to return.
        filters:           Optional metadata filters for the S axis.
        llm:               LLM backend (required if ``base_strategy``
                           needs one, e.g., ``"hyde"``).
        meta_store:        ``MetaStoreProtocol`` for T/A axes and
                           chunk→entity resolution in O axis.
        graph_store:       ``GraphStoreProtocol`` for O axis graph
                           traversal.  ``None`` skips O axis.
        config:            Pipeline configuration.  Defaults to
                           ``SOTAConfig()`` (hybrid + all axes on).
        retrieval_config:  Override config dict for the base strategy.
        as_of:             ISO timestamp or commit SHA for temporal
                           reference (T axis).  ``None`` = latest.
        actor_id:          Acting user/agent for ACL filtering (A axis).
                           ``None`` = open access (no filtering).
        workspace:         Workspace/tenant scope for multi-tenant ACL.

    Returns:
        ``RetrievalBatch`` with scored, filtered results and pipeline
        metadata including per-axis timing diagnostics.

    Raises:
        RetrievalError:         If the S axis (base retrieval) fails.
        CollectionNotFoundError: If the target collection doesn't exist.
    """
    cfg = config or SOTAConfig()
    pipeline_start = time.monotonic()

    # Lazy import to avoid circular dependency (sota → __init__ → sota).
    # Tests can patch these via semantiscan.retrieval.get_retriever etc.
    from . import get_retriever as _get_retriever
    from . import rerank_with_cross_encoder as _rerank

    # Track per-axis diagnostics
    diagnostics: dict[str, Any] = {
        "axes_enabled": {
            "S": True,
            "O": graph_store is not None and cfg.graph_expansion.enabled,
            "T": meta_store is not None and as_of is not None and cfg.temporal_enabled,
            "A": meta_store is not None and actor_id is not None and cfg.auth_enabled,
        },
        "axes_timing_ms": {},
        "axes_counts": {},
    }

    emit(
        EventType.RETRIEVAL_STARTED,
        source="sota.retrieve",
        data={
            "query": query,
            "collection": collection,
            "strategy": f"sota({cfg.base_strategy})",
            "top_k": top_k,
            "axes": diagnostics["axes_enabled"],
        },
    )

    # ── S axis: Semantic recall ──────────────────────────────────────────
    s_start = time.monotonic()

    # Over-fetch to compensate for T/A filtering losses
    has_post_filter = diagnostics["axes_enabled"]["T"] or diagnostics["axes_enabled"]["A"]
    graph_active = diagnostics["axes_enabled"]["O"]
    multiplier = cfg.initial_k_multiplier if (has_post_filter or graph_active) else 1
    fetch_k = top_k * multiplier

    base_cfg = retrieval_config or cfg.base_strategy_config
    retriever = _get_retriever(
        cfg.base_strategy,
        embedder=embedder,
        storage=storage,
        collection=collection,
        llm=llm,
        config=base_cfg,
    )
    results = await retriever.retrieve(query, top_k=fetch_k, filters=filters)

    s_duration = (time.monotonic() - s_start) * 1000
    diagnostics["axes_timing_ms"]["S"] = round(s_duration, 2)
    diagnostics["axes_counts"]["S"] = len(results)

    # ── O axis: Graph expansion ──────────────────────────────────────────
    if graph_active and results:
        o_start = time.monotonic()
        try:
            pre_count = len(results)
            graph_config = (
                replace(cfg.graph_expansion, as_of=as_of)
                if as_of is not None and cfg.graph_expansion.as_of is None
                else cfg.graph_expansion
            )
            results = await expand_results_with_graph(
                results,
                graph_store,
                graph_config,
                meta_store=meta_store,
            )
            o_added = len(results) - pre_count
            diagnostics["axes_counts"]["O_added"] = max(o_added, 0)
        except Exception as e:
            logger.warning("SOTA O axis (graph expansion) failed: %s", e)
            diagnostics["axes_counts"]["O_added"] = 0

        o_duration = (time.monotonic() - o_start) * 1000
        diagnostics["axes_timing_ms"]["O"] = round(o_duration, 2)

    diagnostics["axes_counts"]["pre_filter"] = len(results)

    # ── T axis: Temporal filtering ───────────────────────────────────────
    if diagnostics["axes_enabled"]["T"] and results:
        t_start = time.monotonic()
        try:
            pre_count = len(results)
            results = await apply_temporal_filter(
                results,
                meta_store,
                as_of=as_of,
            )
            diagnostics["axes_counts"]["T_excluded"] = pre_count - len(results)
        except Exception as e:
            logger.warning("SOTA T axis (temporal filter) failed: %s", e)
            diagnostics["axes_counts"]["T_excluded"] = 0

        t_duration = (time.monotonic() - t_start) * 1000
        diagnostics["axes_timing_ms"]["T"] = round(t_duration, 2)

    # ── A axis: Authorization filtering ──────────────────────────────────
    if diagnostics["axes_enabled"]["A"] and results:
        a_start = time.monotonic()
        try:
            pre_count = len(results)
            results = await apply_auth_filter(
                results,
                meta_store,
                actor_id=actor_id,
                workspace=workspace,
                fail_closed=cfg.auth_fail_closed,
            )
            diagnostics["axes_counts"]["A_excluded"] = pre_count - len(results)
        except Exception as e:
            logger.warning("SOTA A axis (auth filter) failed: %s", e)
            diagnostics["axes_counts"]["A_excluded"] = 0

        a_duration = (time.monotonic() - a_start) * 1000
        diagnostics["axes_timing_ms"]["A"] = round(a_duration, 2)

    # ── Reranking (optional) ─────────────────────────────────────────────
    if cfg.rerank and results:
        r_start = time.monotonic()
        try:
            results = await _rerank(
                query,
                results,
                top_k=top_k,
                model_name=cfg.rerank_model,
            )
        except Exception as e:
            logger.warning("SOTA reranking failed, returning unranked: %s", e)

        r_duration = (time.monotonic() - r_start) * 1000
        diagnostics["axes_timing_ms"]["rerank"] = round(r_duration, 2)

    # ── Final trim + sort ────────────────────────────────────────────────
    results.sort(key=lambda r: r.score, reverse=True)
    results = results[:top_k]

    pipeline_duration = (time.monotonic() - pipeline_start) * 1000
    diagnostics["axes_counts"]["final"] = len(results)

    emit(
        EventType.RETRIEVAL_COMPLETE,
        source="sota.retrieve",
        data={
            "query": query,
            "collection": collection,
            "strategy": f"sota({cfg.base_strategy})",
            "result_count": len(results),
            "diagnostics": diagnostics,
        },
        duration_ms=pipeline_duration,
    )

    return RetrievalBatch(
        results=results,
        query=query,
        effective_query=query,
        strategy=f"sota({cfg.base_strategy})",
        duration_ms=pipeline_duration,
        metadata={"sota_diagnostics": diagnostics},
    )
