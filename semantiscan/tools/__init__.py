# semantiscan/tools/__init__.py
"""
Agent RAG tools package (§53).

Provides standardised tool schemas for function-calling / MCP integration,
with format converters for OpenAI and Anthropic tool-use protocols.

Exports:
    AGENT_RAG_TOOLS: List of all available tool definitions.
    ToolDefinition: Frozen dataclass describing a single tool.
    ToolParameter: Frozen dataclass describing a tool parameter.
    ToolExecutionResult: Dataclass with execution outcome.
    execute_tool: Async dispatcher for tool invocations.
    get_openai_tools: Convert tool defs to OpenAI function-calling format.
    get_anthropic_tools: Convert tool defs to Anthropic tool-use format.
"""

from .rag_tools import (
    AGENT_RAG_TOOLS,
    ToolDefinition,
    ToolExecutionResult,
    ToolParameter,
    execute_tool,
    get_anthropic_tools,
    get_openai_tools,
)

__all__ = [
    "AGENT_RAG_TOOLS",
    "ToolDefinition",
    "ToolExecutionResult",
    "ToolParameter",
    "execute_tool",
    "get_anthropic_tools",
    "get_openai_tools",
]
