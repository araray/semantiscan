# semantiscan/mcp_server/resources.py
"""
MCP resource endpoints — URI-addressed browsable entities (spec §125).

Resources provide read-only access to knowledge graph entities,
memory snapshots, and collection metadata via URI schemes.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from ..api import SemantiscanAPI

logger = logging.getLogger(__name__)


def register_resources(
    mcp: "FastMCP",
    api: "SemantiscanAPI",
    config: dict[str, Any],
) -> None:
    """Register MCP resource endpoints.

    Resource URI schemes:
      - ``memory://{entity_id}`` — Memory item content and metadata.
      - ``collection://{name}`` — Collection info and stats.
      - ``graph://{entity_id}/facts`` — Entity facts from knowledge graph.
    """

    @mcp.resource("memory://{entity_id}")
    async def memory_resource(entity_id: str) -> str:
        """Read a memory item by entity ID."""
        if api._memory_service is None:
            return json.dumps({"error": "Memory service not configured"})

        item = await api.memory_get(entity_id)
        if item is None:
            return json.dumps({"error": f"Memory {entity_id} not found"})

        return json.dumps(
            {
                "id": getattr(item, "id", entity_id),
                "text": getattr(item, "text", ""),
                "tier": str(getattr(item, "tier", "")),
                "kind": str(getattr(item, "kind", "")),
                "importance": getattr(item, "importance", 0),
                "tags": getattr(item, "tags", []),
                "created_at": str(getattr(item, "created_at", "")),
            },
            default=str,
        )

    @mcp.resource("collection://{name}")
    async def collection_resource(name: str) -> str:
        """Read collection info and stats."""
        try:
            info = await api.collection_info(name)
            return json.dumps(
                {
                    "name": info.name if hasattr(info, "name") else name,
                    "document_count": getattr(info, "document_count", 0),
                    "metadata": getattr(info, "metadata", {}),
                },
                default=str,
            )
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    @mcp.resource("graph://{entity_id}/facts")
    async def graph_facts_resource(entity_id: str) -> str:
        """Read resolved facts for a graph entity."""
        if api._meta_store is None:
            return json.dumps({"error": "MetaStore not configured"})

        try:
            facts = await api.metadata_facts(entity_id)
            return json.dumps(
                {
                    "entity_id": entity_id,
                    "facts": facts,
                },
                default=str,
            )
        except Exception as exc:
            return json.dumps({"error": str(exc)})
