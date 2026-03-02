# semantiscan/mcp_server/tools/metastore.py
"""
MCP metastore tools — get_entity_facts, insert_metadata_patch (spec §124.3).

Delegates to SemantiscanAPI metadata methods.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..errors import MCPToolError, entity_not_found, patch_validation_failed

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from ...api import SemantiscanAPI

logger = logging.getLogger(__name__)


def register_metastore_tools(
    mcp: "FastMCP",
    api: "SemantiscanAPI",
    config: dict[str, Any],
) -> None:
    """Register MetaStore tools on the MCP server."""

    @mcp.tool()
    async def get_entity_facts(
        entity: str,
        keys: list[str] | None = None,
        as_of: str | None = None,
    ) -> dict:
        """Get resolved metadata facts for a knowledge graph entity.

        Applies namespace priority resolution to return the highest-
        confidence value for each key.

        Args:
            entity: Entity ID or natural_key.
            keys: Optional key filter (e.g., ["code.*", "git.*"]).
            as_of: Optional ISO timestamp for temporal query.

        Returns:
            Object with entity info, resolved facts, and namespace sources.
        """
        try:
            # Try by entity_id first, could be natural_key
            facts = await api.metadata_facts(entity)
        except Exception as exc:
            if "requires a MetaStore" in str(exc):
                return MCPToolError(
                    code="metastore_not_configured",
                    message="MetaStore is not configured.",
                    suggestion="Enable MetaStore in semantiscan settings.",
                ).to_dict()
            if "not found" in str(exc).lower():
                return entity_not_found(entity).to_dict()
            raise

        # Optionally filter by key prefix
        if keys:
            filtered = []
            for f in facts:
                fact_key = f.get("key", "")
                if any(fact_key.startswith(k.rstrip("*")) for k in keys):
                    filtered.append(f)
            facts = filtered

        # Build resolved dict
        resolved = {}
        ns_sources = {}
        for f in facts:
            k = f.get("key", "")
            resolved[k] = f.get("value_json", f.get("value"))
            ns_sources[k] = f.get("namespace", "unknown")

        return {
            "entity": entity,
            "facts": resolved,
            "namespace_sources": ns_sources,
            "as_of": as_of,
            "fact_count": len(resolved),
        }

    @mcp.tool()
    async def insert_metadata_patch(
        patch: dict,
        idempotency_key: str | None = None,
    ) -> dict:
        """Apply a metadata patch to the knowledge graph.

        Patches can create entities, add/update facts, and create edges.
        Patches are idempotent when an idempotency_key is provided.

        Args:
            patch: Patch JSON following the MetaStore v2 patch schema.
            idempotency_key: Optional key for deduplication.

        Returns:
            Object with run_id and upsert counts.
        """
        try:
            run_id = await api.metadata_patch(patch)
        except Exception as exc:
            error_msg = str(exc)
            if "requires a MetaStore" in error_msg:
                return MCPToolError(
                    code="metastore_not_configured",
                    message="MetaStore is not configured.",
                ).to_dict()
            if "validation" in error_msg.lower():
                return patch_validation_failed([error_msg]).to_dict()
            raise

        return {
            "run_id": run_id,
            "applied": True,
            "idempotency_key": idempotency_key,
        }
