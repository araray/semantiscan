# semantiscan/tools/__init__.py
"""
Agent RAG and Memory tools package (§53, §132).

Provides standardised tool schemas for function-calling / MCP integration,
with format converters for OpenAI and Anthropic tool-use protocols.

Exports:
    AGENT_RAG_TOOLS: List of RAG tool definitions.
    AGENT_MEMORY_TOOLS: List of memory tool definitions.
    AGENT_ALL_TOOLS: Combined list of all tool definitions.
    ToolDefinition: Frozen dataclass describing a single tool.
    ToolParameter: Frozen dataclass describing a tool parameter.
    ToolExecutionResult: Dataclass with execution outcome.
    execute_tool: Async dispatcher for tool invocations.
    get_openai_tools: Convert RAG tool defs to OpenAI format.
    get_anthropic_tools: Convert RAG tool defs to Anthropic format.
    get_openai_all_tools: Convert all tool defs to OpenAI format.
    get_anthropic_all_tools: Convert all tool defs to Anthropic format.
"""

from .rag_tools import (
    AGENT_ALL_TOOLS,
    AGENT_MEMORY_TOOLS,
    AGENT_RAG_TOOLS,
    ToolDefinition,
    ToolExecutionResult,
    ToolParameter,
    execute_tool,
    get_anthropic_all_tools,
    get_anthropic_tools,
    get_openai_all_tools,
    get_openai_tools,
)

__all__ = [
    "AGENT_ALL_TOOLS",
    "AGENT_MEMORY_TOOLS",
    "AGENT_RAG_TOOLS",
    "ToolDefinition",
    "ToolExecutionResult",
    "ToolParameter",
    "execute_tool",
    "get_anthropic_all_tools",
    "get_anthropic_tools",
    "get_openai_all_tools",
    "get_openai_tools",
]
