# semantiscan/cli/commands/meta.py
"""
The ``meta`` command group: MetaStore v2 knowledge graph CLI.

Provides commands for querying and managing the MetaStore v2 knowledge
graph, including facts, edges, graph traversal, and patch operations.

Commands::

    semantiscan meta facts <ENTITY_KEY>              # Resolved facts
    semantiscan meta facts <ENTITY_KEY> --all         # All namespace versions
    semantiscan meta facts <ENTITY_KEY> --history     # Temporal history
    semantiscan meta edges <ENTITY_KEY>               # Outgoing edges
    semantiscan meta edges <ENTITY_KEY> --incoming     # Incoming edges
    semantiscan meta traverse <ENTITY_KEY> --depth 2  # Multi-hop traversal
    semantiscan meta apply-patch <file.json>          # Apply metadata patch
    semantiscan meta export-patch --run <RUN_ID>      # Export patch
    semantiscan meta events --federated               # Export P-01 event envelope
    semantiscan meta stats                            # MetaStore statistics
    semantiscan meta entity <ENTITY_KEY>              # Show entity details

References:
    - Spec §75: MetaStore CLI
    - Spec §142: CLI command reference
    - Spec §57: Namespace resolution
    - Spec §59: Patch API
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import click

from semantiscan.cli.error_handler import exit_code_for_exception

logger = logging.getLogger(__name__)

# =============================================================================
# HELPERS
# =============================================================================


async def _get_meta_store(ctx: Any) -> Any:
    """Return a MetaStore instance via ``GlobalContext.get_meta_store_v2()``.

    Delegates to the shared lazy initializer on ``GlobalContext`` so that
    the same store instance (and config-reading logic) is used across all
    CLI commands.  Falls back to a direct SQLite construction when *ctx*
    is not a ``GlobalContext`` (e.g. in tests).

    Args:
        ctx: ``GlobalContext`` from the CLI pass-through object.

    Returns:
        An initialized ``MetaStoreProtocol`` implementation.

    Raises:
        click.ClickException: If the store cannot be initialised.
    """
    # Prefer the shared GlobalContext helper (avoids duplicate config-reading)
    if hasattr(ctx, "get_meta_store_v2"):
        store = await ctx.get_meta_store_v2()
        if store is not None:
            return store
        # get_meta_store_v2 returns None on init failure — surface it
        raise click.ClickException(
            "MetaStore could not be initialised. "
            "Check your 'metastore' config section or run 'semantiscan config show'."
        )

    # Fallback: direct construction from raw_config (used in tests / bare ctx)
    from ...metastore import SqliteMetaStore

    # Try to read metastore config from loaded config
    config = getattr(ctx, "raw_config", None) or {}
    metastore_cfg = config.get("metastore", config.get("semantiscan", {}).get("metastore", {}))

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

        # Ensure parent directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        store = SqliteMetaStore(db_path)
        await store.ensure_schema()
        return store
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

        store = PostgresMetaStore(pg_url)
        await store.ensure_schema()
        return store
    else:
        raise click.ClickException(f"Unknown MetaStore backend: {backend}")


def _format_fact_row(fact: dict[str, Any], show_all: bool = False) -> str:
    """Format a single fact for display."""
    key = fact.get("key", "?")
    value = fact.get("value_json", fact.get("value", "?"))
    ns = fact.get("namespace", "default")
    confidence = fact.get("confidence")
    current = fact.get("is_current", True)

    parts = [f"  {key}: {json.dumps(value, default=str)}"]
    if show_all:
        parts.append(f" [{ns}]")
    if confidence is not None:
        parts.append(f" (conf={confidence:.2f})")
    if not current:
        parts.append(" [superseded]")
    return "".join(parts)


# =============================================================================
# CLICK GROUP
# =============================================================================


@click.group("meta")
@click.pass_obj
def meta_group(ctx):
    """MetaStore v2 knowledge graph operations.

    Query and manage the metadata knowledge graph: entities, facts,
    edges, and patches.
    """
    pass


# =============================================================================
# meta stats
# =============================================================================


@meta_group.command("stats")
@click.pass_obj
def meta_stats(ctx):
    """Show MetaStore statistics."""
    asyncio.run(_meta_stats(ctx))


async def _meta_stats(ctx):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            stats = await store.get_stats()
            health = await store.health()

            if ctx.json_output:
                click.echo(json.dumps({**stats, **health}, indent=2, default=str))
                return

            console.print("[bold]MetaStore Statistics[/bold]")
            console.print(f"  Backend:      {health.get('backend', '?')}")
            console.print(f"  Schema ver:   {health.get('schema_version', '?')}")
            console.print(f"  Entities:     {stats.get('entity_count', 0):,}")
            console.print(f"  Facts:        {stats.get('fact_count', 0):,}")
            console.print(f"  Edges:        {stats.get('edge_count', 0):,}")
            console.print(f"  Events:       {stats.get('event_count', 0):,}")
            console.print(f"  Runs:         {stats.get('run_count', 0):,}")
            console.print(f"  Chunks:       {stats.get('chunk_count', 0):,}")

            et = stats.get("entity_types", {})
            if et:
                console.print("\n  [dim]Entity types:[/dim]")
                for etype, count in sorted(et.items(), key=lambda x: -x[1]):
                    console.print(f"    {etype}: {count:,}")

            edge_types = stats.get("edge_types", {})
            if edge_types:
                console.print("\n  [dim]Edge types:[/dim]")
                for etype, count in sorted(edge_types.items(), key=lambda x: -x[1]):
                    console.print(f"    {etype}: {count:,}")

        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e)) from e


# =============================================================================
# meta events
# =============================================================================


@meta_group.command("events")
@click.option("--event-type", default=None, help="Filter by MetaStore event type.")
@click.option("--since-event-id", type=int, default=None, help="Return events after this ID.")
@click.option("--limit", type=int, default=100, show_default=True, help="Maximum events to return.")
@click.option("--federated", is_flag=True, help="Emit P-01 federated event envelopes.")
@click.pass_obj
def meta_events(ctx, event_type, since_event_id, limit, federated):
    """Show MetaStore event-log records."""
    asyncio.run(_meta_events(ctx, event_type, since_event_id, limit, federated))


async def _meta_events(ctx, event_type, since_event_id, limit, federated):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            events = await store.get_events(
                event_type=event_type,
                since_event_id=since_event_id,
                limit=limit,
            )
            if federated:
                from semantiscan.federation import federate_metastore_events

                output = [event.to_dict() for event in federate_metastore_events(events)]
            else:
                output = events

            if ctx.json_output:
                click.echo(json.dumps(output, indent=2, default=str))
                return

            if not output:
                console.print("[dim]No MetaStore events found[/dim]")
                return

            title = "Federated MetaStore Events" if federated else "MetaStore Events"
            console.print(f"[bold]{title}[/bold]")
            for event in output:
                event_id = event.get("event_id", "?")
                event_type_value = event.get("event_type", "?")
                created_at = event.get("created_at") or event.get("timestamp") or "?"
                run_id = event.get("run_id") or event.get("execution_id") or "-"
                console.print(f"  {event_id}: {event_type_value} run={run_id} at={created_at}")
        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e)) from e


# =============================================================================
# meta entity
# =============================================================================


@meta_group.command("entity")
@click.argument("entity_key")
@click.pass_obj
def meta_entity(ctx, entity_key):
    """Show entity details by natural key."""
    asyncio.run(_meta_entity(ctx, entity_key))


async def _meta_entity(ctx, entity_key):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            entity = await store.get_entity_by_key(entity_key)
            if not entity:
                console.print(f"[yellow]Entity not found:[/yellow] {entity_key}")
                return

            if ctx.json_output:
                click.echo(json.dumps(entity, indent=2, default=str))
                return

            console.print(f"[bold]Entity:[/bold] {entity.get('natural_key', '?')}")
            console.print(f"  ID:         {entity.get('entity_id', '?')}")
            console.print(f"  Type:       {entity.get('entity_type', '?')}")
            if entity.get("pid"):
                console.print(f"  PID:        {entity['pid']}")
            console.print(f"  Created:    {entity.get('created_at', '?')}")
        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))


# =============================================================================
# meta facts
# =============================================================================


@meta_group.command("facts")
@click.argument("entity_key")
@click.option("--all", "all_namespaces", is_flag=True, help="Show all namespace versions.")
@click.option("--history", is_flag=True, help="Show full temporal history (including superseded).")
@click.option("--namespace", "-n", default=None, help="Filter to specific namespace.")
@click.option("--key", "-k", "fact_key", default=None, help="Filter to specific fact key.")
@click.pass_obj
def meta_facts(ctx, entity_key, all_namespaces, history, namespace, fact_key):
    """Show resolved facts for an entity.

    ENTITY_KEY is the natural key (e.g., "repo:myrepo/file:src/main.py").
    By default, shows only current resolved facts (highest-priority namespace).
    """
    asyncio.run(_meta_facts(ctx, entity_key, all_namespaces, history, namespace, fact_key))


async def _meta_facts(ctx, entity_key, all_namespaces, history, namespace, fact_key):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            # Resolve entity by natural key
            entity = await store.get_entity_by_key(entity_key)
            if not entity:
                console.print(f"[yellow]Entity not found:[/yellow] {entity_key}")
                return

            entity_id = entity["entity_id"]

            if all_namespaces or history:
                # Show all facts (not just resolved)
                keys = [fact_key] if fact_key else None
                facts = await store.get_facts(
                    entity_id,
                    keys=keys,
                    namespace=namespace,
                    current_only=not history,
                )

                if ctx.json_output:
                    click.echo(json.dumps(facts, indent=2, default=str))
                    return

                if not facts:
                    console.print("[dim]No facts found.[/dim]")
                    return

                console.print(f"[bold]Facts for:[/bold] {entity_key}")
                mode_label = "all namespaces" if all_namespaces else "full history"
                console.print(f"  [dim]({mode_label})[/dim]\n")
                for fact in facts:
                    console.print(_format_fact_row(fact, show_all=True))
            else:
                # Show resolved facts (highest-priority per key)
                resolved = await store.get_resolved_facts(
                    [entity_id], keys=[fact_key] if fact_key else None
                )
                entity_facts = resolved.get(entity_id, {})

                if ctx.json_output:
                    click.echo(json.dumps(entity_facts, indent=2, default=str))
                    return

                if not entity_facts:
                    console.print("[dim]No facts found.[/dim]")
                    return

                console.print(f"[bold]Resolved facts for:[/bold] {entity_key}\n")
                for key, value in sorted(entity_facts.items()):
                    console.print(f"  {key}: {json.dumps(value, default=str)}")
        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))


# =============================================================================
# meta edges
# =============================================================================


@meta_group.command("edges")
@click.argument("entity_key")
@click.option("--incoming", is_flag=True, help="Show incoming edges (default: outgoing).")
@click.option("--type", "rel_type", default=None, help="Filter by relationship type.")
@click.pass_obj
def meta_edges(ctx, entity_key, incoming, rel_type):
    """Show edges for an entity.

    ENTITY_KEY is the natural key. By default shows outgoing edges.
    """
    asyncio.run(_meta_edges(ctx, entity_key, incoming, rel_type))


async def _meta_edges(ctx, entity_key, incoming, rel_type):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            entity = await store.get_entity_by_key(entity_key)
            if not entity:
                console.print(f"[yellow]Entity not found:[/yellow] {entity_key}")
                return

            entity_id = entity["entity_id"]
            direction = "incoming" if incoming else "outgoing"
            rel_types = [rel_type] if rel_type else None

            edges = await store.get_edges(entity_id, rel_types=rel_types, direction=direction)

            if ctx.json_output:
                click.echo(json.dumps(edges, indent=2, default=str))
                return

            if not edges:
                console.print(f"[dim]No {direction} edges found.[/dim]")
                return

            console.print(f"[bold]{direction.capitalize()} edges for:[/bold] {entity_key}\n")
            for edge in edges:
                rel = edge.get("rel_type", "?")
                other_id = edge.get("src_entity_id") if incoming else edge.get("dst_entity_id")
                conf = edge.get("confidence")
                line = f"  --[{rel}]--> {other_id}"
                if incoming:
                    line = f"  {other_id} --[{rel}]-->"
                if conf is not None:
                    line += f" (conf={conf:.2f})"
                console.print(line)
        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))


# =============================================================================
# meta traverse
# =============================================================================


@meta_group.command("traverse")
@click.argument("entity_key")
@click.option("--depth", default=2, help="Maximum traversal depth (default: 2).")
@click.option("--type", "rel_type", default=None, help="Filter by relationship type.")
@click.option(
    "--direction", default="outgoing", type=click.Choice(["outgoing", "incoming", "both"])
)
@click.option("--limit", default=50, help="Maximum nodes to return.")
@click.pass_obj
def meta_traverse(ctx, entity_key, depth, rel_type, direction, limit):
    """Multi-hop graph traversal from an entity.

    ENTITY_KEY is the natural key. Traverses up to --depth hops.
    """
    asyncio.run(_meta_traverse(ctx, entity_key, depth, rel_type, direction, limit))


async def _meta_traverse(ctx, entity_key, depth, rel_type, direction, limit):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            entity = await store.get_entity_by_key(entity_key)
            if not entity:
                console.print(f"[yellow]Entity not found:[/yellow] {entity_key}")
                return

            entity_id = entity["entity_id"]
            rel_types = [rel_type] if rel_type else None

            nodes = await store.traverse(
                entity_id,
                rel_types=rel_types,
                depth=depth,
                direction=direction,
                limit=limit,
            )

            if ctx.json_output:
                click.echo(json.dumps(nodes, indent=2, default=str))
                return

            if not nodes:
                console.print("[dim]No connected nodes found.[/dim]")
                return

            console.print(
                f"[bold]Traversal from:[/bold] {entity_key} "
                f"(depth={depth}, direction={direction})\n"
            )
            for node in nodes:
                indent = "  " * node.get("depth", 1)
                nk = node.get("natural_key", node.get("entity_id", "?"))
                rel = node.get("rel_type", "?")
                d = node.get("depth", "?")
                console.print(f"{indent}[{rel}] → {nk} (depth={d})")
        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))


# =============================================================================
# meta apply-patch
# =============================================================================


@meta_group.command("apply-patch")
@click.argument("patch_file", type=click.Path(exists=True))
@click.option("--dry-run", is_flag=True, help="Validate patch without applying.")
@click.pass_obj
def meta_apply_patch(ctx, patch_file, dry_run):
    """Apply a metadata patch from a JSON file.

    PATCH_FILE is a JSON file conforming to the MetaPatch schema (§59.2).
    Patches are idempotent: re-applying the same patch has no effect.
    """
    asyncio.run(_meta_apply_patch(ctx, patch_file, dry_run))


async def _meta_apply_patch(ctx, patch_file, dry_run):
    console = ctx.console
    try:
        # Load and validate patch
        with open(patch_file) as f:
            patch_data = json.load(f)

        from ...metastore.models import MetaPatch

        try:
            patch = MetaPatch.model_validate(patch_data)
        except Exception as e:
            console.print(f"[red]Invalid patch format:[/red] {e}")
            raise SystemExit(1)

        entity_count = len(patch.upserts.entities)
        fact_count = len(patch.upserts.facts)
        edge_count = len(patch.upserts.edges)

        if dry_run:
            console.print("[bold]Dry run — patch validated:[/bold]")
            console.print(f"  Entities:  {entity_count}")
            console.print(f"  Facts:     {fact_count}")
            console.print(f"  Edges:     {edge_count}")
            return

        store = await _get_meta_store(ctx)
        try:
            result = await store.apply_patch(patch.model_dump())

            if ctx.json_output:
                click.echo(json.dumps(result, indent=2, default=str))
                return

            console.print("[green]Patch applied successfully.[/green]")
            console.print(f"  Run ID:              {result.get('run_id', '?')}")
            console.print(f"  Entities upserted:   {result.get('entities_upserted', 0)}")
            console.print(f"  Facts inserted:      {result.get('facts_inserted', 0)}")
            console.print(f"  Edges inserted:      {result.get('edges_inserted', 0)}")
        finally:
            await store.close()

    except json.JSONDecodeError as e:
        console.print(f"[red]Invalid JSON:[/red] {e}")
        raise SystemExit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))


# =============================================================================
# meta export-patch
# =============================================================================


@meta_group.command("export-patch")
@click.option("--run", "run_id", required=True, help="Run ID to export.")
@click.option("--output", "-o", default=None, help="Output file (default: stdout).")
@click.pass_obj
def meta_export_patch(ctx, run_id, output):
    """Export a metadata patch for a specific run.

    Exports all entities, facts, and edges created by RUN_ID
    as a portable JSON patch document.
    """
    asyncio.run(_meta_export_patch(ctx, run_id, output))


async def _meta_export_patch(ctx, run_id, output):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            patch = await store.export_patch(run_id)

            patch_json = json.dumps(patch, indent=2, default=str)
            if output:
                Path(output).write_text(patch_json)
                console.print(f"[green]Patch exported to:[/green] {output}")
            else:
                click.echo(patch_json)
        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))


# =============================================================================
# meta aliases  (§69 — Entity Alias Table)
# =============================================================================


@meta_group.command("aliases")
@click.argument("entity_key")
@click.pass_obj
def meta_aliases(ctx, entity_key):
    """Show all aliases for an entity.

    ENTITY_KEY is the natural key (e.g., "repo:myrepo/file:src/main.py/function:login").
    Displays the alias table entries registered by entity resolution (§69).
    """
    asyncio.run(_meta_aliases(ctx, entity_key))


async def _meta_aliases(ctx, entity_key):
    console = ctx.console
    try:
        store = await _get_meta_store(ctx)
        try:
            entity = await store.get_entity_by_key(entity_key)
            if not entity:
                console.print(f"[yellow]Entity not found:[/yellow] {entity_key}")
                return

            entity_id = entity["entity_id"]
            aliases = await store.get_aliases(entity_id)

            if ctx.json_output:
                click.echo(json.dumps(aliases, indent=2, default=str))
                return

            if not aliases:
                console.print(f"[dim]No aliases registered for[/dim] {entity_key}")
                return

            console.print(f"[bold]Aliases for:[/bold] {entity_key}")
            console.print(f"  Entity ID: {entity_id}\n")
            for alias in aliases:
                console.print(
                    f"  {alias.get('alias_key', '?')} [dim]({alias.get('alias_type', '?')})[/dim]"
                )
                if alias.get("source_run"):
                    console.print(f"    run: {alias['source_run']}")
            console.print(f"\n  [dim]Total: {len(aliases)} alias(es)[/dim]")
        finally:
            await store.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))


# =============================================================================
# meta enrichment  (§75.1 — Enrichment CLI subgroup)
# =============================================================================


@meta_group.group("enrichment")
@click.pass_obj
def enrichment_group(ctx):
    """Enrichment framework operations.

    Manage enrichment pipeline: check status, replay enrichers,
    and inspect dead-lettered events.
    """
    pass


async def _get_enrichment_manager(ctx):
    """Build an ``EnrichmentManager`` with default built-in enrichers.

    Registers the enrichers that are available in the current environment.
    The manager is used for status queries — actual event processing
    requires proper wiring via ``run_once`` or ``replay``.

    Args:
        ctx: CLI context (``GlobalContext`` or test equivalent).

    Returns:
        A tuple of ``(EnrichmentManager, MetaStore)``.
    """
    from ...metastore.enrichment import EnrichmentConfig, EnrichmentManager
    from ...metastore.enrichment.enrichers import GitAnnotatorEnricher, ParserEnricher

    store = await _get_meta_store(ctx)
    config = EnrichmentConfig()
    manager = EnrichmentManager(store, config)
    manager.register(ParserEnricher())
    manager.register(GitAnnotatorEnricher())
    return manager, store


@enrichment_group.command("status")
@click.pass_obj
def enrichment_status(ctx):
    """Show enrichment status: checkpoints, pending events, dead letters.

    Displays each registered enricher's checkpoint position, the number
    of pending events, and the dead-letter count.
    """
    asyncio.run(_enrichment_status(ctx))


async def _enrichment_status(ctx):
    console = ctx.console
    manager = None
    store = None
    try:
        manager, store = await _get_enrichment_manager(ctx)
        status = await manager.get_status()

        if ctx.json_output:
            click.echo(json.dumps(status, indent=2, default=str))
            return

        latest = status.get("latest_event_id", 0)
        enrichers = status.get("enrichers", {})

        console.print("[bold]Enrichment Status[/bold]")
        console.print(f"  Latest event:  {latest}\n")

        if not enrichers:
            console.print("  [dim]No enrichers registered.[/dim]")
            return

        # Header
        console.print(
            f"  {'Enricher':<24} {'Status':<14} {'Checkpoint':<12} {'Pending':<9} {'Errors'}"
        )
        console.print(f"  {'─' * 24} {'─' * 14} {'─' * 12} {'─' * 9} {'─' * 6}")

        total_dead = 0
        for name, info in sorted(enrichers.items()):
            cp = info.get("checkpoint", 0)
            pending = info.get("pending", 0)
            dl = info.get("dead_letters", 0)
            total_dead += dl

            if pending == 0:
                status_str = "[green]up-to-date[/green]"
            else:
                status_str = "[yellow]behind[/yellow]    "

            console.print(f"  {name:<24} {status_str}  {cp:<12} {pending:<9} {dl}")

        if total_dead > 0:
            console.print(f"\n  [yellow]Dead letters: {total_dead}[/yellow]")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))
    finally:
        if store:
            await store.close()


@enrichment_group.command("replay")
@click.argument("enricher_name")
@click.option("--since", "since_event_id", default=0, type=int, help="Replay from this event ID.")
@click.option("--batch-size", default=100, type=int, help="Events per batch (default: 100).")
@click.pass_obj
def enrichment_replay(ctx, enricher_name, since_event_id, batch_size):
    """Replay events through an enricher.

    ENRICHER_NAME is the enricher to replay (e.g., "parser_treesitter",
    "git_annotator").  Processes all events since --since.

    Used when a new enricher is added (backfill) or after an enricher's
    logic has been updated.
    """
    asyncio.run(_enrichment_replay(ctx, enricher_name, since_event_id, batch_size))


async def _enrichment_replay(ctx, enricher_name, since_event_id, batch_size):
    console = ctx.console
    manager = None
    store = None
    try:
        manager, store = await _get_enrichment_manager(ctx)

        if not ctx.json_output:
            console.print(
                f"[bold]Replaying[/bold] {enricher_name} "
                f"since event {since_event_id} (batch={batch_size})"
            )

        stats = await manager.replay(
            enricher_name=enricher_name,
            since_event_id=since_event_id,
            batch_size=batch_size,
        )

        if ctx.json_output:
            click.echo(
                json.dumps(
                    {
                        "enricher": enricher_name,
                        "since": since_event_id,
                        "stats": {
                            "processed": stats.total_processed,
                            "skipped": stats.total_skipped,
                            "errors": stats.total_errors,
                            "dead_lettered": stats.dead_lettered,
                            "per_enricher": stats.enricher_stats,
                        },
                    },
                    indent=2,
                    default=str,
                )
            )
            return

        console.print("[green]Replay complete.[/green]")
        console.print(f"  Processed:     {stats.total_processed}")
        console.print(f"  Skipped:       {stats.total_skipped}")
        console.print(f"  Errors:        {stats.total_errors}")
        console.print(f"  Dead-lettered: {stats.dead_lettered}")

    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))
    finally:
        if store:
            await store.close()


@enrichment_group.command("dead-letters")
@click.option("--enricher", "enricher_name", default=None, help="Filter by enricher name.")
@click.option("--clear", is_flag=True, help="Clear dead letters for the specified enricher.")
@click.pass_obj
def enrichment_dead_letters(ctx, enricher_name, clear):
    """Inspect or clear dead-lettered events.

    Without --enricher, shows dead letters across all enrichers.
    With --clear, removes dead letters for the specified enricher.
    """
    asyncio.run(_enrichment_dead_letters(ctx, enricher_name, clear))


async def _enrichment_dead_letters(ctx, enricher_name, clear):
    console = ctx.console
    manager = None
    store = None
    try:
        manager, store = await _get_enrichment_manager(ctx)

        if clear:
            if not enricher_name:
                console.print("[red]--clear requires --enricher NAME[/red]")
                raise SystemExit(1)
            count = await manager.clear_dead_letters(enricher_name)
            console.print(f"[green]Cleared {count} dead letter(s) for {enricher_name}.[/green]")
            return

        # Show dead letters
        enrichers_to_check = [enricher_name] if enricher_name else list(manager.enrichers.keys())

        all_dead: dict[str, list] = {}
        for name in enrichers_to_check:
            dead = await manager.get_dead_letters(name)
            if dead:
                all_dead[name] = dead

        if ctx.json_output:
            click.echo(json.dumps(all_dead, indent=2, default=str))
            return

        if not all_dead:
            console.print("[green]No dead-lettered events.[/green]")
            return

        total = sum(len(v) for v in all_dead.values())
        console.print(f"[bold]Dead Letters[/bold] ({total} total)\n")

        for name, letters in sorted(all_dead.items()):
            console.print(f"  [yellow]{name}[/yellow] ({len(letters)} events):")
            for dl in letters[:10]:  # Show at most 10 per enricher
                eid = dl.get("event_id", "?")
                err = dl.get("error", dl.get("raw", "?"))
                console.print(f"    event {eid}: {err}")
            if len(letters) > 10:
                console.print(f"    ... and {len(letters) - 10} more")

    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))
    finally:
        if store:
            await store.close()


@enrichment_group.command("run-once")
@click.option("--enricher", "enricher_name", default=None, help="Run only this enricher.")
@click.pass_obj
def enrichment_run_once(ctx, enricher_name):
    """Run one enrichment batch.

    Fetches events since each enricher's checkpoint, processes them,
    writes results, and updates checkpoints.
    """
    asyncio.run(_enrichment_run_once(ctx, enricher_name))


async def _enrichment_run_once(ctx, enricher_name):
    console = ctx.console
    manager = None
    store = None
    try:
        manager, store = await _get_enrichment_manager(ctx)

        stats = await manager.run_once(enricher_name=enricher_name)

        if ctx.json_output:
            click.echo(
                json.dumps(
                    {
                        "processed": stats.total_processed,
                        "skipped": stats.total_skipped,
                        "errors": stats.total_errors,
                        "dead_lettered": stats.dead_lettered,
                        "per_enricher": stats.enricher_stats,
                    },
                    indent=2,
                    default=str,
                )
            )
            return

        console.print("[green]Enrichment batch complete.[/green]")
        console.print(f"  Processed:     {stats.total_processed}")
        console.print(f"  Skipped:       {stats.total_skipped}")
        console.print(f"  Errors:        {stats.total_errors}")

    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))
    finally:
        if store:
            await store.close()


# =============================================================================
# meta enrichment watch  (§72.3 — Background Enrichment Loop)
# =============================================================================


@enrichment_group.command("watch")
@click.option(
    "--poll-interval",
    default=None,
    type=float,
    help="Seconds between polling cycles (default: from config, typically 5.0).",
)
@click.pass_obj
def enrichment_watch(ctx, poll_interval):
    """Run the continuous enrichment loop.

    Polls for new MetaStore events and dispatches them to all registered
    enrichers.  Runs until interrupted with Ctrl-C.

    Use ``meta enrichment run-once`` for a single batch instead.
    """
    asyncio.run(_enrichment_watch(ctx, poll_interval))


async def _enrichment_watch(ctx, poll_interval):
    """Run ``background_enrichment_loop`` with graceful shutdown."""
    console = ctx.console
    manager = None
    store = None
    try:
        from ...metastore.enrichment.manager import background_enrichment_loop

        manager, store = await _get_enrichment_manager(ctx)
        await manager.initialize()

        # Override poll_interval if provided via CLI
        if poll_interval is not None:
            manager.config.poll_interval_seconds = poll_interval

        console.print(
            f"[bold]Enrichment watch started[/bold] "
            f"(poll interval: {manager.config.poll_interval_seconds}s)"
        )
        console.print("[dim]Press Ctrl-C to stop.[/dim]\n")

        await background_enrichment_loop(manager)

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted — shutting down.[/yellow]")
    except asyncio.CancelledError:
        console.print("\n[yellow]Cancelled — shutting down.[/yellow]")
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(exit_code_for_exception(e))
    finally:
        if manager:
            try:
                await manager.close()
            except Exception as exc:
                logger.debug("Error closing enrichment manager: %s", exc)
        if store:
            try:
                await store.close()
            except Exception as exc:
                logger.debug("Error closing store: %s", exc)
