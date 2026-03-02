# semantiscan/mcp_server/errors.py
"""
MCP-specific error types and structured error formatting (spec §128).

All tool failures are reported as structured ``MCPToolError`` objects
within the tool result payload (``isError: true`` in MCP).  Protocol-level
errors are reserved for transport failures and malformed requests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MCPToolError:
    """Structured error for MCP tool results.

    Provides error code, human message, and LLM-actionable suggestion
    so the calling agent can reason about failures and retry.

    Attributes:
        code: Machine-readable error code.
        message: Human-readable description.
        suggestion: Actionable advice for the agent.
        details: Additional structured context.
    """

    code: str
    message: str
    suggestion: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to MCP result payload."""
        result: dict[str, Any] = {
            "error": True,
            "code": self.code,
            "message": self.message,
        }
        if self.suggestion:
            result["suggestion"] = self.suggestion
        if self.details:
            result["details"] = self.details
        return result


# -- Convenience constructors ------------------------------------------------


def collection_not_found(name: str) -> MCPToolError:
    return MCPToolError(
        code="collection_not_found",
        message=f"Collection '{name}' does not exist.",
        suggestion="Use list_collections to see available collections.",
    )


def entity_not_found(entity: str) -> MCPToolError:
    return MCPToolError(
        code="entity_not_found",
        message=f"Entity '{entity}' was not found in the knowledge graph.",
        suggestion="Use search or get_entity_facts to verify the entity key.",
    )


def access_denied(tool: str, required: str, current: str) -> MCPToolError:
    return MCPToolError(
        code="access_denied",
        message=(
            f"Tool '{tool}' requires {required} access, "
            f"but the server is configured for {current}-only access."
        ),
        suggestion="Contact the server administrator to enable write access.",
    )


def missing_service(service: str, tools: list[str]) -> MCPToolError:
    return MCPToolError(
        code="service_unavailable",
        message=f"The {service} service is not configured.",
        suggestion=f"The following tools are unavailable: {', '.join(tools)}.",
    )


def patch_validation_failed(errors: list[str]) -> MCPToolError:
    return MCPToolError(
        code="patch_validation_failed",
        message="The metadata patch failed validation.",
        suggestion="Review the patch structure against the MetaStore v2 schema.",
        details={"validation_errors": errors},
    )
