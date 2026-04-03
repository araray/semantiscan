# MCP Server Guide

> **Version:** 0.39.34 | **Spec:** §106–120, §124

Semantiscan provides a Model Context Protocol (MCP) server that exposes its capabilities as tools for LLM agents and IDE integrations.

## Starting the Server

```bash
# Via CLI
semantiscan mcp serve --port 8080

# Via Python
from semantiscan.mcp_server import create_mcp_server

server = create_mcp_server(config={"port": 8080})
server.run()
```

**Dependencies:** `pip install semantiscan[mcp]` (requires `mcp[cli]>=1.2`).

## Tool Catalog

The MCP server exposes 12 tools organized by domain:

### Retrieval Tools (§124.1)

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `search` | Hybrid retrieval over indexed code. | `query`, `collection`, `top_k`, `strategy`, `cursor`, `page_size` |
| `ask` | Retrieval + LLM-synthesized answer. | `question`, `collection`, `top_k`, `system_prompt` |
| `get_context` | Formatted context for prompt injection. | `query`, `collection`, `max_tokens` |

### MetaStore Tools (§124.3)

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `get_entity_facts` | Resolved metadata facts for an entity. | `entity`, `keys`, `as_of` |
| `insert_metadata_patch` | Apply an idempotent metadata patch. | `patch`, `idempotency_key` |

### Graph Tools (§124.4)

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `graph_traverse` | Traverse entity relationships. | `entity_uri`, `rel_types`, `depth`, `limit` |

### Memory Tools (§124.5)

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `memory_add` | Store a memory item. | `text`, `tier`, `kind`, `importance`, `tags` |
| `memory_search` | Search memories by similarity. | `query`, `tier`, `top_k` |
| `memory_forget` | Mark a memory as forgotten. | `entity_id` |

### System Tools (§124.6)

| Tool | Description |
|------|-------------|
| `list_collections` | List all indexed collections. |
| `collection_info` | Get collection statistics. |
| `health` | Check subsystem health status. |

## Resource Endpoints

URI-addressed read-only resources:

| URI | Description |
|-----|-------------|
| `memory://{entity_id}` | Memory item content and metadata. |
| `collection://{name}` | Collection info and stats. |
| `graph://{entity_id}/facts` | Entity facts from knowledge graph. |

## Pagination

Tools that return lists support cursor-based pagination:

```json
{
  "items": [...],
  "next_cursor": "eyJvZmZzZXQiOiAxMH0=",
  "total": 42
}
```

Pass `cursor` from the previous response to get the next page.

## Access Tiers

Tools are organized into access tiers (§124.7):

| Tier | Tools | Description |
|------|-------|-------------|
| `read` | `search`, `ask`, `get_context`, `get_entity_facts`, `memory_search` | Read-only operations. |
| `write` | `insert_metadata_patch`, `memory_add`, `memory_forget` | Mutating operations. |
| `admin` | `list_collections`, `collection_info`, `health` | Administrative operations. |

Configure allowed tiers in your MCP server config:

```toml
[mcp]
enabled = true
allowed_tiers = ["read", "write"]
max_results_per_tool = 20
```

## Error Handling

All tools return structured errors following the `MCPToolError` schema:

```json
{
  "code": "collection_not_found",
  "message": "Collection 'my_project' does not exist.",
  "suggestion": "Create it with: semantiscan index /path --collection my_project"
}
```

Error codes include: `collection_not_found`, `entity_not_found`, `metastore_not_configured`, `llm_not_configured`, `patch_validation_failed`.

## Skills Pattern

The MCP server supports a skills pattern (§124.8) where domain-specific prompt templates are exposed as callable skills. Skills are registered from the `grimoire` prompt catalog and can be invoked by agents to perform structured operations.
