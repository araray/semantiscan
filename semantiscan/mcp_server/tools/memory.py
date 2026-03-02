# semantiscan/mcp_server/tools/memory.py
"""
MCP memory tools — recall, store, link, forget (spec §124.2).

Delegates to SemantiscanAPI memory methods.  No business logic here.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..errors import MCPToolError, entity_not_found

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from ...api import SemantiscanAPI

logger = logging.getLogger(__name__)


def register_memory_tools(
    mcp: "FastMCP",
    api: "SemantiscanAPI",
    config: dict[str, Any],
) -> None:
    """Register cognitive memory tools on the MCP server."""

    max_results = config.get("max_results_per_tool", 20)

    @mcp.tool()
    async def memory_recall(
        query: str,
        kinds: list[str] | None = None,
        namespace: str | None = None,
        limit: int = 10,
        tags: list[str] | None = None,
    ) -> list[dict]:
        """Recall memories matching a query.

        Searches across core, episodic, and semantic memory tiers
        using semantic similarity.

        Args:
            query: What to recall (natural language).
            kinds: Filter by memory kind — ["core", "episodic", "semantic"].
            namespace: Filter by namespace.
            limit: Maximum results (1–50, default 10).
            tags: Filter by tags (any match).

        Returns:
            List of memory objects with content, importance, score, etc.
        """
        limit = min(limit, max_results)
        try:
            # Map 'kinds' (tier names in MCP) to the tier parameter
            tier = kinds[0] if kinds and len(kinds) == 1 else None
            response = await api.memory_search(
                query,
                top_k=limit,
                tier=tier,
                tags=tags,
                namespace=namespace,
            )
        except Exception as exc:
            if "requires a MemoryService" in str(exc):
                return [
                    MCPToolError(
                        code="memory_not_configured",
                        message="Memory service is not configured.",
                        suggestion="Enable memory in semantiscan settings.",
                    ).to_dict()
                ]
            raise

        return [
            {
                "id": getattr(r, "entity_id", ""),
                "content": getattr(r, "text", getattr(r, "content", "")),
                "importance": getattr(r, "importance", 0),
                "score": getattr(r, "score", 0),
                "tier": getattr(r, "tier", ""),
                "tags": getattr(r, "tags", []),
                "created_at": str(getattr(r, "created_at", "")),
            }
            for r in getattr(response, "results", [])
        ]

    @mcp.tool()
    async def memory_store(
        content: str,
        kind: str = "episodic",
        importance: float | None = None,
        tags: list[str] | None = None,
        source: str = "agent",
    ) -> dict:
        """Store a new memory in the knowledge graph.

        Creates a memory entity with vector embedding and metadata.
        The memory is immediately searchable via memory_recall.

        Args:
            content: Memory text content.
            kind: Memory tier — "core", "episodic", or "semantic".
            importance: Importance score (0.0–1.0). Auto-scored if omitted.
            tags: Optional tags for filtering.
            source: Provenance identifier (default "agent").

        Returns:
            Object with entity_id and confirmation status.
        """
        try:
            entity_id = await api.memory_add(
                content,
                tier=kind,
                kind="long_term",
                source=source,
                tags=tags,
                importance=importance,
            )
        except Exception as exc:
            if "requires a MemoryService" in str(exc):
                return MCPToolError(
                    code="memory_not_configured",
                    message="Memory service is not configured.",
                    suggestion="Enable memory in semantiscan settings.",
                ).to_dict()
            raise

        return {
            "entity_id": entity_id,
            "stored": True,
            "kind": kind,
        }

    @mcp.tool()
    async def memory_link(
        source_id: str,
        target_id: str,
        rel_type: str = "RELATES_TO",
        confidence: float = 0.8,
    ) -> dict:
        """Create a typed edge between two memory items.

        Links memories with semantic relationships like SUPPORTS,
        CONTRADICTS, DERIVED_FROM, etc.

        Args:
            source_id: Source entity ID.
            target_id: Target entity ID.
            rel_type: Relationship type. Allowed: RELATES_TO, MENTIONS,
                DERIVED_FROM, SUPPORTS, CONTRADICTS, USES, DEPENDS_ON.
            confidence: Edge confidence (0.0–1.0, default 0.8).

        Returns:
            Object with edge_id and confirmation.
        """
        try:
            edge_id = await api.memory_link(
                source_id,
                target_id,
                rel_type=rel_type,
                confidence=confidence,
            )
        except Exception as exc:
            error_msg = str(exc)
            if "requires a MemoryService" in error_msg:
                return MCPToolError(
                    code="memory_not_configured",
                    message="Memory service is not configured.",
                ).to_dict()
            if "rel_type must be one of" in error_msg:
                return MCPToolError(
                    code="invalid_rel_type",
                    message=str(exc),
                    suggestion="Use one of: RELATES_TO, SUPPORTS, CONTRADICTS, DERIVED_FROM, MENTIONS.",
                ).to_dict()
            raise

        return {
            "edge_id": edge_id,
            "created": True,
            "source": source_id,
            "relation": rel_type,
            "target": target_id,
        }

    @mcp.tool()
    async def memory_forget(
        entity_id: str,
        reason: str | None = None,
    ) -> dict:
        """Mark a memory as forgotten (tombstoned).

        The memory is not physically deleted — it is marked with a
        tombstone that excludes it from future recall results.

        Args:
            entity_id: Entity ID of the memory to forget.
            reason: Optional reason for forgetting.

        Returns:
            Object with entity_id and tombstoned status.
        """
        try:
            result = await api.memory_forget(entity_id)
        except Exception as exc:
            if "requires a MemoryService" in str(exc):
                return MCPToolError(
                    code="memory_not_configured",
                    message="Memory service is not configured.",
                ).to_dict()
            raise

        return {
            "entity_id": entity_id,
            "tombstoned": result,
            "reason": reason,
        }
