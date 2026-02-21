# semantiscan/cli/commands/index.py
"""
The ``index`` command group: Manage collections and indexes.

Subcommands: list, status, delete, export, compact.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 38
"""

from __future__ import annotations

import asyncio
import json

import click


@click.group("index")
def index_group():
    """Manage collections and indexes."""
    pass


@index_group.command("list")
@click.pass_obj
def index_list(ctx):
    """List all collections."""
    asyncio.run(_run_list(ctx))


async def _run_list(ctx):
    """List all collections."""
    from ...api import collection_info, list_collections

    console = ctx.console

    try:
        collections = await list_collections(storage=ctx.storage)

        if ctx.json_output:
            click.echo(json.dumps(collections, indent=2))
            return

        if not collections:
            console.print("[yellow]No collections found.[/yellow]")
            return

        from rich.table import Table

        table = Table(title="Collections", show_header=True, header_style="bold")
        table.add_column("Name", style="cyan")
        table.add_column("Chunks", justify="right")

        for name in sorted(collections):
            try:
                info = await collection_info(name, storage=ctx.storage)
                table.add_row(name, f"{info.count:,}")
            except Exception:
                table.add_row(name, "[dim]?[/dim]")

        console.print(table)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.verbose:
            import traceback

            console.print(traceback.format_exc())
        raise click.Abort()


@index_group.command("status")
@click.argument("collection", required=False)
@click.pass_obj
def index_status(ctx, collection):
    """Show collection statistics.

    If COLLECTION is omitted, shows all collections.
    """
    if not collection:
        # Delegate to list
        asyncio.run(_run_list(ctx))
        return

    asyncio.run(_run_status(ctx, collection))


async def _run_status(ctx, collection_name):
    """Show detailed status for a single collection."""
    from ...api import collection_info

    console = ctx.console

    try:
        info = await collection_info(collection_name, storage=ctx.storage)

        if ctx.json_output:
            click.echo(json.dumps(info.to_dict(), indent=2))
            return

        from rich.table import Table

        table = Table(title=f"Collection: {collection_name}", show_header=True, header_style="bold")
        table.add_column("Property", style="cyan")
        table.add_column("Value")

        table.add_row("Name", info.name)
        table.add_row("Chunks", f"{info.count:,}")
        if info.embedding_dimension:
            table.add_row("Embedding dimension", str(info.embedding_dimension))
        if info.embedding_model:
            model_display = info.embedding_model
            if info.embedding_model_provider:
                model_display += f" ({info.embedding_model_provider})"
            table.add_row("Embedding model", model_display)
        table.add_row("Backend", info.backend)
        if info.created_at:
            table.add_row("Created", info.created_at.isoformat())
        if info.updated_at:
            table.add_row("Updated", info.updated_at.isoformat())
        for key, value in info.metadata.items():
            table.add_row(f"meta.{key}", str(value))

        console.print(table)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.verbose:
            import traceback

            console.print(traceback.format_exc())
        raise click.Abort()


@index_group.command("delete")
@click.argument("collection")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
@click.pass_obj
def index_delete(ctx, collection, yes):
    """Delete a collection and all its data."""
    console = ctx.console

    if not yes:
        if not click.confirm(f"Delete collection '{collection}'?"):
            console.print("[dim]Cancelled.[/dim]")
            return

    asyncio.run(_run_delete(ctx, collection))


async def _run_delete(ctx, collection_name):
    """Delete a collection."""
    from ...api import delete_collection

    console = ctx.console

    try:
        # force=True: the CLI already handled user confirmation above
        await delete_collection(collection_name, storage=ctx.storage, force=True)

        if ctx.json_output:
            click.echo(json.dumps({"deleted": collection_name}))
        else:
            console.print(f"[green]✓[/green] Deleted collection '{collection_name}'")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise click.Abort()


@index_group.command("export")
@click.argument("collection")
@click.option(
    "--output", "-o", type=click.Path(), default=None, help="Output file (default: stdout)"
)
@click.pass_obj
def index_export(ctx, collection, output):
    """Export collection metadata to JSON."""
    asyncio.run(_run_export(ctx, collection, output))


async def _run_export(ctx, collection_name, output_path):
    """Export collection data."""
    from ...api import collection_info

    console = ctx.console

    try:
        info = await collection_info(collection_name, storage=ctx.storage)
        data = info.to_dict()

        if output_path:
            import json as _json
            from pathlib import Path

            Path(output_path).write_text(_json.dumps(data, indent=2, default=str))
            console.print(f"[green]✓[/green] Exported to {output_path}")
        else:
            click.echo(json.dumps(data, indent=2, default=str))

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise click.Abort()


@index_group.command("compact")
@click.argument("collection")
@click.pass_obj
def index_compact(ctx, collection):
    """Optimize storage for a collection (backend-specific).

    Runs backend-specific compaction if supported:
    - ChromaDB: currently a no-op (ChromaDB manages storage internally)
    - pgvector: VACUUM/REINDEX (when available)
    - Metadata SQLite: VACUUM
    """
    import asyncio

    console = ctx.console

    async def _compact():
        storage = ctx.storage

        # Report collection status before compaction
        try:
            info = await storage.collection_info(collection)
            count = info.get("count", 0)
            console.print(f"[dim]Collection '{collection}': {count} vectors stored.[/dim]")
        except Exception as e:
            console.print(f"[red]Error:[/red] Collection '{collection}' not found: {e}")
            return

        # Attempt backend-specific compaction
        compacted = False

        # Check for compact/optimize method on the storage backend
        if hasattr(storage, "compact"):
            try:
                await storage.compact(collection)
                compacted = True
                console.print(f"[green]✓[/green] Storage compacted for '{collection}'.")
            except Exception as e:
                console.print(f"[yellow]Storage compact failed: {e}[/yellow]")

        if not compacted:
            console.print(
                f"[dim]No backend-specific compaction available for the current "
                f"storage backend.  ChromaDB manages storage automatically.[/dim]"
            )

    asyncio.run(_compact())
