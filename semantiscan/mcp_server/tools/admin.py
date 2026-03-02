# semantiscan/mcp_server/tools/admin.py
"""
MCP admin tools — list_collections, server_health (spec §124.6).

Delegates to SemantiscanAPI lifecycle and collection methods.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from ...api import SemantiscanAPI

logger = logging.getLogger(__name__)


def register_admin_tools(
    mcp: "FastMCP",
    api: "SemantiscanAPI",
    config: dict[str, Any],
) -> None:
    """Register admin tools on the MCP server."""

    @mcp.tool()
    async def list_collections() -> dict:
        """List all indexed collections.

        Returns:
            Object with collection names and count.
        """
        collections = await api.list_collections()
        return {
            "collections": collections,
            "count": len(collections),
        }

    @mcp.tool()
    async def server_health() -> dict:
        """Check health status of all Semantiscan subsystems.

        Returns:
            Object with status of storage, embedder, LLM, MetaStore,
            memory service, and graph store.
        """
        return await api.health()
