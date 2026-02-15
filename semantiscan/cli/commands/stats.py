# semantiscan/cli/commands/stats.py
"""
The ``stats`` command: Analytics and diagnostics dashboard.

Displays collection-level statistics: chunk counts, language
distribution, storage info, and embedding model details.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 41
"""

from __future__ import annotations

import asyncio
import json

import click


@click.command("stats")
@click.argument("collection", required=False)
@click.pass_obj
def stats_command(ctx, collection):
    """Analytics and diagnostics dashboard.

    Shows collection statistics including chunk counts, language
    distribution, and storage info.

    If COLLECTION is omitted, shows a summary of all collections.
    """
    asyncio.run(_run_stats(ctx, collection))


async def _run_stats(ctx, collection_name):
    """Execute the stats command."""
    from ...api import collection_info, list_collections

    console = ctx.console

    try:
        if collection_name:
            await _show_collection_stats(ctx, collection_name)
        else:
            # Summary of all collections
            collections = await list_collections(storage=ctx.storage)
            if not collections:
                console.print("[yellow]No collections found.[/yellow]")
                console.print("[dim]Run 'semantiscan ingest <path>' to create one.[/dim]")
                return

            if ctx.json_output:
                results = []
                for name in collections:
                    try:
                        info = await collection_info(name, storage=ctx.storage)
                        results.append(info.to_dict())
                    except Exception:
                        results.append({"name": name, "error": "Could not retrieve info"})
                console.print(json.dumps(results, indent=2, default=str))
                return

            from rich.table import Table

            table = Table(title="Collection Summary", show_header=True, header_style="bold")
            table.add_column("Collection", style="cyan")
            table.add_column("Chunks", justify="right")
            table.add_column("Backend", style="dim")

            for name in sorted(collections):
                try:
                    info = await collection_info(name, storage=ctx.storage)
                    table.add_row(name, f"{info.count:,}", info.backend)
                except Exception:
                    table.add_row(name, "[dim]?[/dim]", "[dim]?[/dim]")

            console.print(table)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.verbose:
            import traceback

            console.print(traceback.format_exc())
        raise click.Abort()


async def _show_collection_stats(ctx, collection_name):
    """Show detailed stats for a single collection."""
    from ...api import collection_info

    console = ctx.console
    info = await collection_info(collection_name, storage=ctx.storage)

    if ctx.json_output:
        console.print(json.dumps(info.to_dict(), indent=2, default=str))
        return

    from rich.panel import Panel
    from rich.table import Table

    # Main stats panel
    stats_text = (
        f"[bold]{info.name}[/bold]\n\n"
        f"Chunks: [cyan]{info.count:,}[/cyan]\n"
        f"Backend: [dim]{info.backend}[/dim]"
    )
    if info.embedding_dimension:
        stats_text += f"\nEmbedding dimension: [cyan]{info.embedding_dimension}[/cyan]"
    if info.created_at:
        stats_text += f"\nCreated: [dim]{info.created_at.isoformat()}[/dim]"
    if info.updated_at:
        stats_text += f"\nLast updated: [dim]{info.updated_at.isoformat()}[/dim]"

    console.print(Panel(stats_text, title="Collection Stats", border_style="blue"))

    # Metadata table (if any)
    if info.metadata:
        table = Table(title="Metadata", show_header=True, header_style="bold")
        table.add_column("Key", style="cyan")
        table.add_column("Value")

        for key, value in sorted(info.metadata.items()):
            table.add_row(key, str(value))

        console.print(table)

    # Config info
    config = ctx.config
    console.print("\n[bold]Active Configuration:[/bold]")
    console.print(
        f"  Retrieval strategy: [cyan]{config.get('retrieval', {}).get('strategy', 'hybrid')}[/cyan]"
    )
    console.print(f"  Top-k: [cyan]{config.get('retrieval', {}).get('top_k', 10)}[/cyan]")
    console.print(
        f"  Chunk size: [cyan]{config.get('chunking', {}).get('chunk_size', 1500)}[/cyan]"
    )
    console.print(
        f"  Embedding model: [cyan]{config.get('embedding', {}).get('model', '?')}[/cyan]"
    )
