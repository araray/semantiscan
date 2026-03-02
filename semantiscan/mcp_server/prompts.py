# semantiscan/mcp_server/prompts.py
"""
MCP prompt templates — reusable workflow templates (spec §126).

Prompts are user-controlled workflow templates that guide agents
through multi-step operations.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)


def register_prompts(
    mcp: "FastMCP",
    config: dict[str, Any],
) -> None:
    """Register MCP prompt templates."""

    @mcp.prompt()
    def recall_project_context(project_name: str) -> str:
        """Load comprehensive context for a project.

        Searches memory, code, and the knowledge graph to assemble
        a complete picture of the specified project.

        Args:
            project_name: The project to recall context for.
        """
        return (
            f"Perform the following steps to build complete project context:\n\n"
            f'1. Use search(query="project overview {project_name}", '
            f'collection="{project_name}") to retrieve high-level structure.\n\n'
            f'2. Use memory_recall(query="{project_name}", '
            f'kinds=["core", "semantic"]) for persistent knowledge.\n\n'
            f"3. Use get_entity_facts for the most relevant entities.\n\n"
            f"4. Synthesise into a coherent project context summary "
            f"including: purpose, components, recent decisions, issues, goals."
        )

    @mcp.prompt()
    def investigate_topic(topic: str) -> str:
        """Deep investigation of a topic across all knowledge sources.

        Args:
            topic: The topic to investigate.
        """
        return (
            f'Investigate "{topic}" thoroughly:\n\n'
            f'1. Use search(query="{topic}", strategy="hybrid") for matches.\n\n'
            f'2. Use memory_recall(query="{topic}") for past context.\n\n'
            f"3. Use get_entity_facts on relevant entities for metadata.\n\n"
            f"4. Use graph_traverse on key entities for relationships.\n\n"
            f"5. Synthesise findings: what is known, what code implements it, "
            f"what decisions have been made, what risks or open questions exist."
        )

    @mcp.prompt()
    def impact_analysis(entity: str) -> str:
        """Analyse the impact of changing a specific code entity.

        Args:
            entity: The entity to analyse (e.g., function name, file path).
        """
        return (
            f'Perform impact analysis for "{entity}":\n\n'
            f"1. Use get_entity_facts to understand the entity's metadata.\n\n"
            f'2. Use graph_traverse(entity_uri="{entity}", '
            f'rel_types=["CALLS", "IMPORTS"], depth=3) for dependents.\n\n'
            f"3. Assess each dependent's criticality.\n\n"
            f"4. Report: direct dependents, transitive impact, risk level, "
            f"testing recommendations."
        )

    @mcp.prompt()
    def memory_map() -> str:
        """Generate a map of all stored memories and their relationships.

        No arguments — scans the entire memory space.
        """
        return (
            "Generate a comprehensive memory map:\n\n"
            '1. Use memory_recall(query="*", limit=50) to retrieve all memories.\n\n'
            "2. For each memory, use get_entity_facts to get its metadata.\n\n"
            "3. Use graph_traverse on each memory to find relationships.\n\n"
            "4. Organise into a structured map: core knowledge, episodic events, "
            "semantic concepts, and their inter-relationships."
        )
