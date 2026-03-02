# semantiscan/mcp_server/auth.py
"""
Access tier enforcement for MCP tools (spec §131).

Two tiers: READ (retrieval/analysis) and WRITE (knowledge graph mutation).
Enforced at the tool dispatch layer via server config.
"""

from __future__ import annotations

from enum import Enum


class AccessTier(str, Enum):
    """MCP tool access tiers."""

    READ = "read"
    WRITE = "write"


# Tool → required tier mapping
TOOL_ACCESS_MAP: dict[str, AccessTier] = {
    # Retrieval (read)
    "search": AccessTier.READ,
    "ask": AccessTier.READ,
    "get_context": AccessTier.READ,
    # Memory (mixed)
    "memory_recall": AccessTier.READ,
    "memory_store": AccessTier.WRITE,
    "memory_link": AccessTier.WRITE,
    "memory_forget": AccessTier.WRITE,
    # MetaStore
    "get_entity_facts": AccessTier.READ,
    "insert_metadata_patch": AccessTier.WRITE,
    # Graph (read)
    "graph_traverse": AccessTier.READ,
    # Admin (read)
    "list_collections": AccessTier.READ,
    "server_health": AccessTier.READ,
    # Skills (read)
    "discover_skills": AccessTier.READ,
}


def check_access(tool_name: str, server_tier: str) -> bool:
    """Check whether a tool is accessible under the server's access tier.

    Args:
        tool_name: MCP tool name.
        server_tier: Server access tier ("read" or "write").

    Returns:
        True if access is allowed.
    """
    required = TOOL_ACCESS_MAP.get(tool_name, AccessTier.READ)
    if required == AccessTier.WRITE and server_tier == "read":
        return False
    return True
