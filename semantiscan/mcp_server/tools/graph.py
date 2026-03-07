# semantiscan/mcp_server/tools/graph.py
"""
MCP graph tools — graph_traverse (spec §124.4).

Delegates to SemantiscanAPI graph/metadata traverse methods.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from ...api import SemantiscanAPI

logger = logging.getLogger(__name__)


def register_graph_tools(
    mcp: "FastMCP",
    api: "SemantiscanAPI",
    config: dict[str, Any],
) -> None:
    """Register graph tools on the MCP server."""

    @mcp.tool()
    async def graph_traverse(
        entity_uri: str,
        rel_types: list[str] | None = None,
        depth: int = 2,
        limit: int = 20,
    ) -> list[dict]:
        """Traverse the knowledge graph from a seed entity.

        Returns neighbors with relationship types and depths.

        Use for structural queries like "what calls this function?",
        "what depends on this module?", or "what concepts are related?".

        Args:
            entity_uri: Starting entity URI or natural_key.
            rel_types: Edge types to follow (e.g., ["CALLS", "IMPORTS"]).
            depth: Max traversal depth (1–3, default 2).
            limit: Max results (default 20).

        Returns:
            List of neighbor entities with relationship info.
        """
        depth = min(depth, 3)  # Cap at 3 per spec

        # Try graph store first, fall back to MetaStore traverse
        results = await api.graph_traverse(
            entity_uri,
            depth=depth,
            rel_types=rel_types,
            limit=limit,
        )

        # If graph_store returned empty, try MetaStore traverse
        if not results and api._meta_store is not None:
            try:
                results = await api.metadata_traverse(
                    entity_uri,
                    rel_types=rel_types,
                    depth=depth,
                    limit=limit,
                )
            except Exception as exc:
                logger.warning("metadata_traverse failed for %s: %s", entity_uri, exc)

        return results
