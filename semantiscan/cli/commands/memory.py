# semantiscan/cli/commands/memory.py
"""
The ``memory`` command group: cognitive memory CRUD interface.

Provides a human-friendly CLI for the four-tier cognitive memory
system (Part VII, §§79–92).  Every command delegates to
:class:`~semantiscan.memory.MemoryService`; no MetaStore patches
are constructed directly in this layer.

Commands::

    semantiscan memory add --text "..."              # Store a memory
    semantiscan memory search "..."                  # Semantic search
    semantiscan memory show <ID>                     # Full details
    semantiscan memory tag <ID> +newtag -oldtag      # Modify tags
    semantiscan memory link <SRC> --rel REL --to DST # Create edge
    semantiscan memory forget <ID>                   # Tombstone
    semantiscan memory export                        # Export to JSONL
    semantiscan memory import FILE                   # Import from JSONL
    semantiscan memory stats                         # Statistics
    semantiscan memory health                        # Consistency check

References:
    - Spec §141: Memory CLI commands
    - Spec §83: MemoryService orchestrator
    - Spec §79–92: Cognitive Memory System (Part VII)
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import click

logger = logging.getLogger(__name__)

# =============================================================================
# HELPERS
# =============================================================================


async def _get_memory_service(ctx: Any) -> Any:
    """Lazily instantiate a MemoryService from config/defaults.

    Constructs a MetaStore, optionally an embedder and vector store,
    and wires them into a MemoryService.

    Args:
        ctx: GlobalContext from CLI.

    Returns:
        An initialized MemoryService.

    Raises:
        click.ClickException: If MemoryService cannot be initialized.
    """
    from ...memory import MemoryService
    from ...metastore import SqliteMetaStore

    # Read config
    config = getattr(ctx, "raw_config", None) or {}
    metastore_cfg = config.get("metastore", config.get("semantiscan", {}).get("metastore", {}))
    memory_cfg = config.get("memory", config.get("semantiscan", {}).get("memory", {}))

    # Build MetaStore
    backend = (
        metastore_cfg.get("backend", "sqlite") if isinstance(metastore_cfg, dict) else "sqlite"
    )
    if backend == "sqlite":
        db_path = (
            metastore_cfg.get("sqlite_path", "~/.llmcore/metastore.db")
            if isinstance(metastore_cfg, dict)
            else "~/.llmcore/metastore.db"
        )
        db_path = str(Path(db_path).expanduser())
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        meta_store = SqliteMetaStore(db_path)
        await meta_store.ensure_schema()
    elif backend == "postgres":
        try:
            from ...metastore import PostgresMetaStore
        except ImportError:
            raise click.ClickException(
                "PostgreSQL backend requires 'asyncpg'. Install with: pip install asyncpg"
            )
        pg_url = metastore_cfg.get("postgres_url") if isinstance(metastore_cfg, dict) else None
        if not pg_url:
            raise click.ClickException("PostgreSQL URL not configured (metastore.postgres_url)")
        meta_store = PostgresMetaStore(pg_url)
        await meta_store.ensure_schema()
    else:
        raise click.ClickException(f"Unknown MetaStore backend: {backend}")

    # Build MemoryService (embedder/vector store are optional for CLI)
    service = MemoryService(
        meta_store=meta_store,
        config=memory_cfg if isinstance(memory_cfg, dict) else {},
    )
    return service


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _echo_json(data: Any) -> None:
    """Output data as formatted JSON."""
    click.echo(json.dumps(data, indent=2, default=str))


def _echo_error(msg: str) -> None:
    """Output an error message to stderr."""
    click.echo(f"Error: {msg}", err=True)


# =============================================================================
# CLICK GROUP
# =============================================================================


@click.group("memory")
@click.pass_obj
def memory_group(ctx):
    """Cognitive memory operations.

    Add, search, tag, link, and manage memories in the knowledge graph.
    """
    pass


# =============================================================================
# memory add
# =============================================================================


@memory_group.command("add")
@click.option("--text", "-t", required=True, help="Memory content text.")
@click.option(
    "--kind",
    "-k",
    type=click.Choice(["working", "core", "episodic", "semantic"]),
    default="semantic",
    help="Memory kind (default: semantic).",
)
@click.option("--tags", default=None, help="Comma-separated tags.")
@click.option(
    "--importance",
    type=float,
    default=0.5,
    help="Importance score 0.0–1.0 (default: 0.5).",
)
@click.option("--workspace", default="default", help="Workspace scope (default: default).")
@click.option(
    "--source",
    type=click.Choice(["human", "agent", "system", "import"]),
    default="human",
    help="Source namespace (default: human).",
)
@click.option("--link-to", default=None, help="Entity ID to link the new memory to.")
@click.option(
    "--link-rel",
    default="RELATES_TO",
    help="Relationship type for --link-to (default: RELATES_TO).",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_add(ctx, text, kind, tags, importance, workspace, source, link_to, link_rel, as_json):
    """Store a new memory item.

    Creates a memory_item entity in the MetaStore, embeds the text, and
    optionally links it to an existing entity.

    \b
    Examples:
        semantiscan memory add --text "OAuth2 tokens expire after 1 hour"
        semantiscan memory add -t "..." --kind core --tags "auth,security"
        semantiscan memory add -t "..." --link-to <ENTITY_ID> --link-rel SUPPORTS
    """
    from ...memory import MemoryItem, MemoryKind, MemoryLink, MemorySource, MemoryTier

    # CLI "kind" maps to MemoryTier; MemoryKind uses duration-based names.
    tier_map = {
        "working": MemoryTier.WORKING,
        "core": MemoryTier.CORE,
        "episodic": MemoryTier.EPISODIC,
        "semantic": MemoryTier.SEMANTIC,
    }
    # Map CLI kind → default MemoryKind (storage duration)
    kind_map = {
        "working": MemoryKind.EPHEMERAL,
        "core": MemoryKind.LONG_TERM,
        "episodic": MemoryKind.SHORT_TERM,
        "semantic": MemoryKind.LONG_TERM,
    }

    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    item = MemoryItem(
        text=text,
        kind=kind_map.get(kind, MemoryKind.LONG_TERM),
        tier=tier_map.get(kind, MemoryTier.SEMANTIC),
        source=MemorySource(source),
        importance=importance,
        tags=tag_list,
        workspace_id=workspace,
    )

    async def _run_add():
        svc = await _get_memory_service(ctx)
        try:
            result = await svc.add(item)

            # Optionally create link
            link_info = None
            if link_to and result.entity_id:
                link = MemoryLink(
                    src_id=result.entity_id,
                    dst_id=link_to,
                    rel_type=link_rel,
                    namespace="human",
                )
                edge_id = await svc.link(link)
                link_info = {
                    "edge_id": edge_id,
                    "target": link_to,
                    "rel_type": link_rel,
                }

            return result, link_info
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    result, link_info = _run(_run_add())

    if as_json:
        out = {
            "entity_id": result.entity_id,
            "kind": result.kind.value if hasattr(result.kind, "value") else str(result.kind),
            "importance": result.importance,
            "tags": result.tags,
        }
        if link_info:
            out["link"] = link_info
        _echo_json(out)
    else:
        click.echo(f"✓ Memory created: {result.entity_id}")
        click.echo(f"  Kind: {kind} | Importance: {importance:.2f}")
        if tag_list:
            click.echo(f"  Tags: {', '.join(tag_list)}")
        if link_info:
            click.echo(f"  Linked → {link_to} ({link_rel})")


# =============================================================================
# memory search
# =============================================================================


@memory_group.command("search")
@click.argument("query")
@click.option("--kind", "-k", default=None, help="Filter by kind (core|episodic|semantic).")
@click.option("--tags", default=None, help="Filter by tags (comma-separated).")
@click.option("--limit", "-n", type=int, default=10, help="Max results (default: 10).")
@click.option("--min-importance", type=float, default=None, help="Minimum importance threshold.")
@click.option("--workspace", default=None, help="Filter by workspace.")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_search(ctx, query, kind, tags, limit, min_importance, workspace, as_json):
    """Search memories by semantic similarity.

    \b
    Examples:
        semantiscan memory search "language preference"
        semantiscan memory search "auth" --kind core --tags security
        semantiscan memory search "database" --limit 5 --json
    """
    from ...memory import MemoryQuery

    # CLI --kind maps to tier filtering
    tiers = None
    if kind:
        tiers = [kind]

    tag_list = [t.strip() for t in tags.split(",")] if tags else None

    mq = MemoryQuery(
        text=query,
        tiers=tiers,
        tags=tag_list,
        min_importance=min_importance,
        limit=min(limit, 100),
        workspace_id=workspace,
    )

    async def _run_search():
        svc = await _get_memory_service(ctx)
        try:
            return await svc.search(mq)
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    response = _run(_run_search())

    if as_json:
        _echo_json(
            {
                "total": response.total,
                "results": [
                    {
                        "entity_id": r.entity_id,
                        "text": r.text[:200] if hasattr(r, "text") else "",
                        "score": r.score,
                        "kind": r.kind.value
                        if hasattr(r, "kind") and hasattr(r.kind, "value")
                        else str(getattr(r, "kind", "")),
                        "importance": getattr(r, "importance", None),
                        "tags": getattr(r, "tags", []),
                    }
                    for r in response.results
                ],
            }
        )
    else:
        if not response.results:
            click.echo("No memories found.")
            return

        click.echo(f"Found {response.total} memories:\n")
        for i, r in enumerate(response.results, 1):
            text_preview = r.text[:80] if hasattr(r, "text") else ""
            if len(getattr(r, "text", "")) > 80:
                text_preview += "…"
            score_str = f"{r.score:.3f}" if hasattr(r, "score") else "?"
            click.echo(f"  {i}. [{score_str}] {text_preview}")
            click.echo(f"     ID: {r.entity_id}")
            tags_str = ", ".join(getattr(r, "tags", [])) if getattr(r, "tags", []) else "—"
            click.echo(f"     Tags: {tags_str}")
            click.echo()


# =============================================================================
# memory show
# =============================================================================


@memory_group.command("show")
@click.argument("entity_id")
@click.option("--history", is_flag=True, help="Show fact history.")
@click.option("--links", is_flag=True, help="Show linked entities.")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_show(ctx, entity_id, history, links, as_json):
    """Display full details for a specific memory item.

    \b
    Examples:
        semantiscan memory show <ENTITY_ID>
        semantiscan memory show <ENTITY_ID> --links --history
    """

    async def _run_show():
        svc = await _get_memory_service(ctx)
        try:
            item = await svc.get(entity_id)
            edge_data = []
            if links and item:
                try:
                    edges = await svc._meta_store.get_edges(src_entity_id=item.entity_id)
                    incoming = await svc._meta_store.get_edges(dst_entity_id=item.entity_id)
                    edge_data = list(edges) + list(incoming)
                except Exception as exc:
                    logger.debug("Edge retrieval failed (optional): %s", exc)
            return item, edge_data
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    item, edges = _run(_run_show())

    if item is None:
        _echo_error(f"Memory not found: {entity_id}")
        raise SystemExit(1)

    if as_json:
        out = {
            "entity_id": item.entity_id,
            "text": item.text,
            "kind": item.kind.value if hasattr(item.kind, "value") else str(item.kind),
            "tier": item.tier.value if hasattr(item.tier, "value") else str(item.tier),
            "source": item.source.value if hasattr(item.source, "value") else str(item.source),
            "importance": item.importance,
            "tags": item.tags,
            "workspace_id": item.workspace_id,
        }
        if edges:
            out["links"] = [
                {
                    "src": getattr(e, "src_entity_id", getattr(e, "src_id", "?")),
                    "dst": getattr(e, "dst_entity_id", getattr(e, "dst_id", "?")),
                    "rel_type": getattr(e, "rel_type", "?"),
                }
                for e in edges
            ]
        _echo_json(out)
    else:
        click.echo(f"┌─ Memory: {item.entity_id} ─")
        click.echo(
            f"│  Kind:       {item.kind.value if hasattr(item.kind, 'value') else item.kind}"
        )
        click.echo(
            f"│  Tier:       {item.tier.value if hasattr(item.tier, 'value') else item.tier}"
        )
        click.echo(f"│  Importance: {item.importance:.2f}")
        click.echo(
            f"│  Source:     {item.source.value if hasattr(item.source, 'value') else item.source}"
        )
        click.echo(f"│  Tags:       {', '.join(item.tags) if item.tags else '—'}")
        click.echo(f"│  Workspace:  {item.workspace_id}")
        click.echo("│")
        click.echo("│  Content:")
        for line in item.text.split("\n"):
            click.echo(f"│  {line}")
        if edges:
            click.echo("│")
            click.echo("│  Links:")
            for e in edges:
                src = getattr(e, "src_entity_id", getattr(e, "src_id", "?"))
                dst = getattr(e, "dst_entity_id", getattr(e, "dst_id", "?"))
                rel = getattr(e, "rel_type", "?")
                if src == item.entity_id:
                    click.echo(f"│  → {rel}  {dst}")
                else:
                    click.echo(f"│  ← {rel}  {src}")
        click.echo("└─")


# =============================================================================
# memory tag
# =============================================================================


@memory_group.command("tag", context_settings=dict(ignore_unknown_options=True))
@click.argument("entity_id")
@click.argument("tags", nargs=-1, type=click.UNPROCESSED, required=True)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_tag(ctx, entity_id, tags, as_json):
    """Add or remove tags on a memory.

    Use +tag to add and -tag to remove.  Tags without a prefix are
    treated as additions.

    \b
    Examples:
        semantiscan memory tag <ID> +security +auth
        semantiscan memory tag <ID> -deprecated
        semantiscan memory tag <ID> +urgent -low_priority
    """

    additions = []
    removals = []
    for t in tags:
        if t.startswith("-"):
            removals.append(t[1:])
        elif t.startswith("+"):
            additions.append(t[1:])
        else:
            additions.append(t)

    async def _run_tag():
        svc = await _get_memory_service(ctx)
        try:
            item = await svc.get(entity_id)
            if item is None:
                return None, []

            # Compute new tag set
            current_tags = set(item.tags or [])
            current_tags.update(additions)
            current_tags -= set(removals)
            new_tags = sorted(current_tags)

            # Write updated tags as a new fact via MetaStore
            run_id = await svc._meta_store.begin_run(kind="cli_tag_update", actor="cli")
            await svc._meta_store.put_facts(
                facts=[
                    {
                        "entity_id": item.entity_id,
                        "key": "memory.tags",
                        "value_json": json.dumps(new_tags),
                        "namespace": "human",
                        "confidence": 1.0,
                    }
                ],
                run_id=run_id,
                mode="replace_key",
            )
            await svc._meta_store.finish_run(run_id)

            return item, new_tags
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    item, new_tags = _run(_run_tag())

    if item is None:
        _echo_error(f"Memory not found: {entity_id}")
        raise SystemExit(1)

    if as_json:
        _echo_json({"entity_id": entity_id, "tags": new_tags})
    else:
        added = [f"+{t}" for t in additions if t in new_tags]
        removed = [f"-{t}" for t in removals]
        changes = " ".join(added + removed)
        click.echo(f"✓ Tags updated: {changes}")
        click.echo(f"  Current tags: {', '.join(new_tags) if new_tags else '—'}")


# =============================================================================
# memory link
# =============================================================================


@memory_group.command("link")
@click.argument("src_id")
@click.option("--rel", required=True, help="Relationship type (e.g., SUPPORTS, CONTRADICTS).")
@click.option("--to", "dst_id", required=True, help="Target entity ID.")
@click.option(
    "--confidence",
    type=float,
    default=1.0,
    help="Edge confidence 0.0–1.0 (default: 1.0).",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_link(ctx, src_id, rel, dst_id, confidence, as_json):
    """Create a typed relationship between entities.

    \b
    Examples:
        semantiscan memory link <SRC> --rel SUPPORTS --to <DST>
        semantiscan memory link <SRC> --rel CONTRADICTS --to <DST> --confidence 0.8
    """
    from ...memory import MemoryLink

    link_obj = MemoryLink(
        src_id=src_id,
        dst_id=dst_id,
        rel_type=rel,
        confidence=confidence,
        namespace="human",
    )

    async def _run_link():
        svc = await _get_memory_service(ctx)
        try:
            return await svc.link(link_obj)
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    edge_id = _run(_run_link())

    if as_json:
        _echo_json(
            {
                "edge_id": edge_id,
                "src_id": src_id,
                "dst_id": dst_id,
                "rel_type": rel,
                "confidence": confidence,
            }
        )
    else:
        click.echo(f"✓ Link created: {src_id} —[{rel}]→ {dst_id}")


# =============================================================================
# memory forget
# =============================================================================


@memory_group.command("forget")
@click.argument("entity_id")
@click.option("--reason", default=None, help="Reason for forgetting.")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_forget(ctx, entity_id, reason, yes, as_json):
    """Tombstone a memory (soft delete).

    The memory is not physically deleted — it is marked with a tombstone
    fact that excludes it from future recall results.

    \b
    Examples:
        semantiscan memory forget <ID>
        semantiscan memory forget <ID> --reason "Superseded by updated policy"
        semantiscan memory forget <ID> --yes
    """
    if not yes:
        if not click.confirm(f"Forget memory {entity_id}? This hides it from retrieval."):
            click.echo("Cancelled.")
            return

    async def _run_forget():
        svc = await _get_memory_service(ctx)
        try:
            result = await svc.forget(entity_id, hard=False)
            # Store reason as fact if provided
            if reason and result:
                run_id = await svc._meta_store.begin_run(kind="cli_forget", actor="cli")
                await svc._meta_store.put_facts(
                    facts=[
                        {
                            "entity_id": entity_id,
                            "key": "memory.tombstone_reason",
                            "value_json": json.dumps(reason),
                            "namespace": "human",
                            "confidence": 1.0,
                        }
                    ],
                    run_id=run_id,
                    mode="replace_key",
                )
                await svc._meta_store.finish_run(run_id)
            return result
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    result = _run(_run_forget())

    if as_json:
        _echo_json(
            {
                "entity_id": entity_id,
                "tombstoned": result,
                "reason": reason,
            }
        )
    else:
        if result:
            click.echo(f"✓ Memory forgotten: {entity_id}")
            if reason:
                click.echo(f"  Reason: {reason}")
        else:
            _echo_error(f"Failed to forget memory: {entity_id}")
            raise SystemExit(1)


# =============================================================================
# memory export
# =============================================================================


@memory_group.command("export")
@click.option("--workspace", default=None, help="Filter by workspace.")
@click.option("--kind", default=None, help="Filter by kind (comma-separated).")
@click.option("--tags", default=None, help="Filter by tags (comma-separated).")
@click.option("--format", "fmt", default="jsonl", type=click.Choice(["jsonl", "json"]))
@click.pass_obj
def memory_export(ctx, workspace, kind, tags, fmt):
    """Export memories to JSONL (stdout).

    \b
    Examples:
        semantiscan memory export > memories.jsonl
        semantiscan memory export --workspace acme --kind core,semantic
    """
    from ...memory import MemoryQuery

    async def _run_export():
        svc = await _get_memory_service(ctx)
        try:
            # Broad search to find all memories
            tiers = None
            if kind:
                tiers = [k.strip() for k in kind.split(",")]

            tag_list = [t.strip() for t in tags.split(",")] if tags else None

            mq = MemoryQuery(
                text="*",
                tiers=tiers,
                tags=tag_list,
                workspace_id=workspace,
                limit=100,
            )
            response = await svc.search(mq)
            return response.results
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    results = _run(_run_export())

    if fmt == "json":
        items = []
        for r in results:
            items.append(
                {
                    "entity_id": r.entity_id,
                    "text": r.text if hasattr(r, "text") else "",
                    "kind": r.kind.value
                    if hasattr(r, "kind") and hasattr(r.kind, "value")
                    else str(getattr(r, "kind", "")),
                    "importance": getattr(r, "importance", 0.5),
                    "tags": getattr(r, "tags", []),
                }
            )
        _echo_json(items)
    else:
        for r in results:
            line = {
                "entity_id": r.entity_id,
                "text": r.text if hasattr(r, "text") else "",
                "kind": r.kind.value
                if hasattr(r, "kind") and hasattr(r.kind, "value")
                else str(getattr(r, "kind", "")),
                "importance": getattr(r, "importance", 0.5),
                "tags": getattr(r, "tags", []),
            }
            click.echo(json.dumps(line, default=str))


# =============================================================================
# memory import
# =============================================================================


@memory_group.command("import")
@click.argument("file", type=click.Path(exists=True))
@click.option("--workspace", default=None, help="Override workspace for imported memories.")
@click.option("--dry-run", is_flag=True, help="Validate without importing.")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_import(ctx, file, workspace, dry_run, yes, as_json):
    """Import memories from a JSONL file.

    \b
    Examples:
        semantiscan memory import memories.jsonl
        semantiscan memory import memories.jsonl --dry-run
        semantiscan memory import memories.jsonl --workspace acme_project
    """
    from ...memory import MemoryItem, MemoryKind, MemorySource, MemoryTier

    # Map from user-facing tier names → MemoryKind/MemoryTier
    _tier_map = {
        "working": MemoryTier.WORKING,
        "core": MemoryTier.CORE,
        "episodic": MemoryTier.EPISODIC,
        "semantic": MemoryTier.SEMANTIC,
    }
    _kind_map = {
        "working": MemoryKind.EPHEMERAL,
        "core": MemoryKind.LONG_TERM,
        "episodic": MemoryKind.SHORT_TERM,
        "semantic": MemoryKind.LONG_TERM,
    }

    # Parse file
    items = []
    errors = []
    with open(file) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                text = data.get("text", "")
                if not text:
                    errors.append(f"Line {lineno}: missing 'text' field")
                    continue
                kind_str = data.get("kind", "semantic").lower()
                item = MemoryItem(
                    text=text,
                    kind=_kind_map.get(kind_str, MemoryKind.LONG_TERM),
                    tier=_tier_map.get(kind_str, MemoryTier.SEMANTIC),
                    source=MemorySource.IMPORT,
                    importance=data.get("importance", 0.5),
                    tags=data.get("tags", []),
                    workspace_id=workspace or data.get("workspace_id", "default"),
                )
                items.append(item)
            except (json.JSONDecodeError, ValueError) as e:
                errors.append(f"Line {lineno}: {e}")

    if errors:
        for e in errors:
            _echo_error(e)
        if not items:
            raise SystemExit(1)

    if dry_run:
        click.echo(f"Dry run: {len(items)} valid items, {len(errors)} errors.")
        return

    if not yes and not click.confirm(f"Import {len(items)} memories?"):
        click.echo("Cancelled.")
        return

    async def _run_import():
        svc = await _get_memory_service(ctx)
        try:
            created = 0
            for item in items:
                await svc.add(item)
                created += 1
            return created
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    created = _run(_run_import())

    if as_json:
        _echo_json({"imported": created, "errors": len(errors)})
    else:
        click.echo(f"✓ Imported {created} memories ({len(errors)} errors).")


# =============================================================================
# memory stats
# =============================================================================


@memory_group.command("stats")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_stats(ctx, as_json):
    """Show memory system statistics.

    \b
    Examples:
        semantiscan memory stats
        semantiscan memory stats --json
    """

    async def _run_stats():
        svc = await _get_memory_service(ctx)
        try:
            return await svc.health_check()
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    stats = _run(_run_stats())

    if as_json:
        _echo_json(stats)
    else:
        click.echo("Memory System Statistics")
        click.echo("─" * 40)
        for key, val in stats.items():
            click.echo(f"  {key}: {val}")


# =============================================================================
# memory health
# =============================================================================


@memory_group.command("health")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_obj
def memory_health(ctx, as_json):
    """Run consistency checks on the memory system.

    \b
    Examples:
        semantiscan memory health
    """

    async def _run_health():
        svc = await _get_memory_service(ctx)
        try:
            return await svc.health_check()
        finally:
            if hasattr(svc, "_meta_store"):
                await svc._meta_store.close()

    result = _run(_run_health())

    if as_json:
        _echo_json(result)
    else:
        status = result.get("status", "unknown")
        icon = "✓" if status == "ok" else "✗"
        click.echo(f"{icon} Memory health: {status}")
        for key, val in result.items():
            if key != "status":
                click.echo(f"  {key}: {val}")
