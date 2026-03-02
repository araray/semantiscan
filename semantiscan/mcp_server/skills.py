# semantiscan/mcp_server/skills.py
"""
Skills pattern — progressive tool disclosure (spec §127).

Groups related tools with procedural instructions for LLM agents.
Discovery uses keyword matching against skill tags and descriptions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Skill:
    """A task-oriented grouping of tools with procedural instructions."""

    name: str
    display_name: str
    description: str
    tools: tuple[str, ...]
    instructions: str
    tags: tuple[str, ...] = ()


# -- Built-in skill definitions (§127.3) ------------------------------------

BUILTIN_SKILLS: list[Skill] = [
    Skill(
        name="code_search",
        display_name="Code Search & Q&A",
        description=(
            "Search indexed code and documentation. Ask natural language "
            "questions about the codebase and get grounded answers."
        ),
        tools=("search", "ask", "get_context"),
        instructions=(
            "1. Use search(query=..., strategy='hybrid') for code search.\n"
            "2. Use ask(question=...) for a full RAG answer with sources.\n"
            "3. Use get_context(query=...) to get raw context for your own prompt."
        ),
        tags=("search", "code", "query", "retrieval", "rag", "question"),
    ),
    Skill(
        name="memory_management",
        display_name="Memory & Knowledge Management",
        description=(
            "Store, recall, link, and manage persistent memories and knowledge. "
            "Includes memory lifecycle operations."
        ),
        tools=("memory_recall", "memory_store", "memory_link", "memory_forget"),
        instructions=(
            "1. Use memory_recall to check for existing knowledge before storing.\n"
            "2. Use memory_store with appropriate kind (episodic/core/semantic).\n"
            "3. Use memory_link to connect related memories with typed edges.\n"
            "4. Use memory_forget only when information is confirmed incorrect."
        ),
        tags=("memory", "knowledge", "remember", "forget", "link", "recall"),
    ),
    Skill(
        name="knowledge_graph",
        display_name="Knowledge Graph Exploration",
        description=(
            "Explore the knowledge graph structure, traverse entity "
            "relationships, and inspect entity metadata."
        ),
        tools=("graph_traverse", "get_entity_facts"),
        instructions=(
            "1. Use graph_traverse for local exploration around entities.\n"
            "2. Use get_entity_facts for detailed entity metadata.\n"
            "3. For dependency analysis, traverse with rel_types=['CALLS','IMPORTS']."
        ),
        tags=("graph", "relationships", "structure", "connections", "metadata"),
    ),
    Skill(
        name="metadata_enrichment",
        display_name="Metadata Enrichment & Patching",
        description=("Apply metadata patches, add facts and edges to the knowledge graph."),
        tools=("insert_metadata_patch", "get_entity_facts"),
        instructions=(
            "1. Use get_entity_facts to inspect current state before patching.\n"
            "2. Construct a patch following the MetaStore v2 schema.\n"
            "3. Use insert_metadata_patch with an idempotency_key.\n"
            "4. Verify the patch by re-reading entity facts."
        ),
        tags=("metadata", "patch", "enrich", "facts", "edges"),
    ),
]


def _match_score(query: str, skill: Skill) -> float:
    """Compute a simple keyword match score between query and skill."""
    query_words = set(query.lower().split())
    tag_words = set(skill.tags)
    desc_words = set(skill.description.lower().split())
    all_words = tag_words | desc_words

    if not query_words:
        return 0.0

    matches = query_words & all_words
    return len(matches) / len(query_words)


def discover(query: str, skills: list[Skill] | None = None) -> list[dict[str, Any]]:
    """Discover relevant skills for a query.

    Args:
        query: What the agent wants to do.
        skills: Skill list (defaults to built-ins).

    Returns:
        List of matching skill dicts, sorted by relevance.
    """
    pool = skills or BUILTIN_SKILLS
    scored = [(s, _match_score(query, s)) for s in pool]
    scored = [(s, sc) for s, sc in scored if sc > 0]
    scored.sort(key=lambda x: x[1], reverse=True)

    return [
        {
            "name": s.name,
            "display_name": s.display_name,
            "description": s.description,
            "tools": list(s.tools),
            "instructions": s.instructions,
            "relevance": round(sc, 3),
        }
        for s, sc in scored
    ]


def register_skills(mcp: "FastMCP", config: dict[str, Any]) -> None:
    """Register the ``discover_skills`` tool on the MCP server.

    Args:
        mcp: FastMCP instance.
        config: Server config dict.
    """

    @mcp.tool()
    async def discover_skills(query: str) -> list[dict]:
        """Discover relevant tool groups (skills) for a task.

        Returns skill packs with tools and procedural instructions
        for the task described in the query.

        Args:
            query: Description of what you want to accomplish.

        Returns:
            List of matching skills with tools and instructions.
        """
        return discover(query)
