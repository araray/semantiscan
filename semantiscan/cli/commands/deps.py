# semantiscan/cli/commands/deps.py
"""
The ``deps`` command: Dependency graph analysis.

Analyses import / dependency relationships between modules in a
project — who imports whom, cycle detection, most-imported modules,
and impact analysis ("what breaks if I change X?").

This is a CLI wrapper around the :mod:`semantiscan.analysis.dependencies`
module (Phase 5 Code Intelligence).

References:
    - SEMANTISCAN_SPECIFICATION.md Section 31 (Dependency Graph Analysis)
    - SEMANTISCAN_SPECIFICATION.md Section 71 (Phase 5 Roadmap)
"""

from __future__ import annotations

import json
from pathlib import Path

import click


@click.command("deps")
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--module",
    "-m",
    "module_name",
    default=None,
    help="Show dependencies for a specific module (dot-path).",
)
@click.option(
    "--imports",
    "show_imports",
    default=None,
    help="Show what a module imports (dot-path).",
)
@click.option(
    "--importers",
    "show_importers",
    default=None,
    help="Show what imports a module (dot-path).",
)
@click.option(
    "--impact",
    default=None,
    help="Impact analysis: show all transitively dependent modules (dot-path).",
)
@click.option("--cycles", is_flag=True, help="Detect and display circular dependencies.")
@click.option("--stats-only", is_flag=True, help="Show only summary statistics.")
@click.option(
    "--top-n",
    default=10,
    type=int,
    help="Number of entries for most-imported/most-importing tables.",
)
@click.option(
    "--language",
    "-l",
    default=None,
    help="Filter to a specific language (e.g. python, javascript).",
)
@click.pass_obj
def deps_command(
    ctx,
    path,
    module_name,
    show_imports,
    show_importers,
    impact,
    cycles,
    stats_only,
    top_n,
    language,
):
    """Analyse import dependencies in a project.

    PATH is the project root directory.

    Shows the dependency graph, cycle detection, impact analysis,
    and most-imported module rankings.

    \b
    Examples:
        semantiscan deps .
        semantiscan deps ./src --cycles
        semantiscan deps . --module mypackage.auth
        semantiscan deps . --impact mypackage.database
        semantiscan deps . --stats-only --json
    """
    _run_deps(
        ctx,
        path,
        module_name,
        show_imports,
        show_importers,
        impact,
        cycles,
        stats_only,
        top_n,
        language,
    )


def _run_deps(
    ctx,
    path,
    module_name,
    show_imports,
    show_importers,
    impact,
    cycles,
    stats_only,
    top_n,
    language,
):
    """Execute the dependency analysis."""
    from ...analysis import StructureExtractor, build_dependency_graph

    console = ctx.console
    root = Path(path).resolve()

    if not root.is_dir():
        console.print(f"[red]Error:[/red] Not a directory: {path}")
        raise click.Abort()

    try:
        if not ctx.quiet:
            console.print(f"[dim]Analysing dependencies:[/dim] [cyan]{root}[/cyan]")

        # Extract project structure first
        extractor = StructureExtractor()
        project = extractor.extract_project(root, language_filter=language)

        if not project.modules:
            console.print("[yellow]No source files found.[/yellow]")
            return

        # Build the dependency graph
        graph = build_dependency_graph(project)

        # Dispatch to the requested view
        if stats_only:
            _display_stats(ctx, graph)
        elif module_name:
            _display_module(ctx, graph, module_name)
        elif show_imports:
            _display_imports(ctx, graph, show_imports)
        elif show_importers:
            _display_importers(ctx, graph, show_importers)
        elif impact:
            _display_impact(ctx, graph, impact)
        elif cycles:
            _display_cycles(ctx, graph)
        else:
            _display_overview(ctx, graph, top_n)

    except click.Abort:
        raise
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.verbose:
            import traceback

            console.print(traceback.format_exc())
        raise click.Abort()


def _display_stats(ctx, graph):
    """Show summary statistics."""
    console = ctx.console
    stats = graph.stats

    if ctx.json_output:
        click.echo(json.dumps(stats, indent=2))
        return

    from rich.panel import Panel

    text_parts = []
    for key, value in sorted(stats.items()):
        label = key.replace("_", " ").title()
        text_parts.append(f"  {label}: [cyan]{value}[/cyan]")

    console.print(
        Panel("\n".join(text_parts), title="Dependency Graph Summary", border_style="blue")
    )


def _display_overview(ctx, graph, top_n):
    """Show full overview: stats, most imported, most importing, root/leaf modules."""
    console = ctx.console

    if ctx.json_output:
        result = {
            "stats": graph.stats,
            "most_imported": [
                {"module": m, "importer_count": c} for m, c in graph.most_imported(top_n)
            ],
            "most_importing": [
                {"module": m, "import_count": c} for m, c in graph.most_importing(top_n)
            ],
            "root_modules": graph.root_modules(),
            "leaf_modules": graph.leaf_modules(),
            "cycles": graph.find_cycles(),
        }
        click.echo(json.dumps(result, indent=2))
        return

    from rich.table import Table

    # Stats
    _display_stats(ctx, graph)
    console.print()

    # Most imported
    most_imported = graph.most_imported(top_n)
    if most_imported:
        table = Table(
            title=f"Most Imported (top {top_n})",
            show_header=True,
            header_style="bold",
        )
        table.add_column("Module", style="cyan")
        table.add_column("Imported By", justify="right")

        for mod, count in most_imported:
            if count > 0:
                table.add_row(mod, str(count))

        console.print(table)
        console.print()

    # Most importing (highest coupling)
    most_importing = graph.most_importing(top_n)
    if most_importing:
        table = Table(
            title=f"Most Importing — Highest Coupling (top {top_n})",
            show_header=True,
            header_style="bold",
        )
        table.add_column("Module", style="cyan")
        table.add_column("Imports", justify="right")

        for mod, count in most_importing:
            if count > 0:
                table.add_row(mod, str(count))

        console.print(table)
        console.print()

    # Root modules (entry points — nothing imports them)
    roots = graph.root_modules()
    if roots:
        console.print(
            f"[bold]Root Modules[/bold] (not imported by anything): [dim]{len(roots)}[/dim]"
        )
        for r in roots[:20]:
            console.print(f"  [green]{r}[/green]")
        if len(roots) > 20:
            console.print(f"  [dim]...and {len(roots) - 20} more[/dim]")
        console.print()

    # Leaf modules (import nothing from project)
    leaves = graph.leaf_modules()
    if leaves:
        console.print(
            f"[bold]Leaf Modules[/bold] (import nothing from project): [dim]{len(leaves)}[/dim]"
        )
        for lf in leaves[:20]:
            console.print(f"  [green]{lf}[/green]")
        if len(leaves) > 20:
            console.print(f"  [dim]...and {len(leaves) - 20} more[/dim]")
        console.print()

    # Cycles
    found_cycles = graph.find_cycles()
    if found_cycles:
        console.print(f"[bold red]Circular Dependencies:[/bold red] {len(found_cycles)}")
        for cycle in found_cycles[:10]:
            console.print(f"  [red]{' → '.join(cycle)}[/red]")
        if len(found_cycles) > 10:
            console.print(f"  [dim]...and {len(found_cycles) - 10} more[/dim]")
    else:
        console.print("[green]No circular dependencies detected.[/green]")


def _display_module(ctx, graph, module_name):
    """Show full dependency info for a specific module."""
    console = ctx.console
    dep = graph.get_dependency(module_name)

    if dep is None:
        # Try fuzzy match
        _suggest_module(ctx, graph, module_name)
        return

    if ctx.json_output:
        result = {
            "module": dep.module_name,
            "file_path": dep.file_path,
            "imports": sorted(dep.imports),
            "imported_by": sorted(dep.imported_by),
            "external_imports": sorted(dep.external_imports),
            "transitive_dependents": sorted(graph.get_dependents(module_name)),
            "transitive_imports": sorted(graph.get_transitive_imports(module_name)),
        }
        click.echo(json.dumps(result, indent=2))
        return

    from rich.panel import Panel

    info_text = (
        f"[bold]{dep.module_name}[/bold]\n"
        f"File: [dim]{dep.file_path}[/dim]\n"
        f"Imports: [cyan]{len(dep.imports)}[/cyan] | "
        f"Imported by: [cyan]{len(dep.imported_by)}[/cyan] | "
        f"External: [dim]{len(dep.external_imports)}[/dim]"
    )
    console.print(Panel(info_text, title="Module Info", border_style="blue"))

    if dep.imports:
        console.print("\n[bold]Imports (from project):[/bold]")
        for imp in sorted(dep.imports):
            console.print(f"  [cyan]→[/cyan] {imp}")

    if dep.imported_by:
        console.print("\n[bold]Imported by:[/bold]")
        for imp in sorted(dep.imported_by):
            console.print(f"  [yellow]←[/yellow] {imp}")

    if dep.external_imports:
        console.print("\n[bold]External imports:[/bold]")
        for imp in sorted(dep.external_imports):
            console.print(f"  [dim]{imp}[/dim]")

    # Transitive dependents (impact)
    dependents = graph.get_dependents(module_name)
    if dependents:
        console.print(
            f"\n[bold]Transitive dependents[/bold] (would be affected by changes): [cyan]{len(dependents)}[/cyan]"
        )
        for d in sorted(dependents):
            console.print(f"  [red]{d}[/red]")


def _display_imports(ctx, graph, module_name):
    """Show what a module imports."""
    console = ctx.console
    imports = graph.get_imports(module_name)

    if not imports and module_name not in graph:
        _suggest_module(ctx, graph, module_name)
        return

    if ctx.json_output:
        click.echo(json.dumps({"module": module_name, "imports": sorted(imports)}, indent=2))
        return

    if not imports:
        console.print(f"[yellow]{module_name} imports nothing from the project.[/yellow]")
        return

    console.print(f"[bold]{module_name}[/bold] imports:")
    for imp in sorted(imports):
        console.print(f"  [cyan]→[/cyan] {imp}")


def _display_importers(ctx, graph, module_name):
    """Show what imports a module."""
    console = ctx.console
    importers = graph.get_importers(module_name)

    if not importers and module_name not in graph:
        _suggest_module(ctx, graph, module_name)
        return

    if ctx.json_output:
        click.echo(json.dumps({"module": module_name, "importers": sorted(importers)}, indent=2))
        return

    if not importers:
        console.print(f"[yellow]Nothing imports {module_name}.[/yellow]")
        return

    console.print(f"[bold]{module_name}[/bold] is imported by:")
    for imp in sorted(importers):
        console.print(f"  [yellow]←[/yellow] {imp}")


def _display_impact(ctx, graph, module_name):
    """Show impact analysis: all transitive dependents."""
    console = ctx.console

    if module_name not in graph:
        _suggest_module(ctx, graph, module_name)
        return

    dependents = graph.get_dependents(module_name)

    if ctx.json_output:
        click.echo(
            json.dumps(
                {
                    "module": module_name,
                    "transitive_dependents": sorted(dependents),
                    "count": len(dependents),
                },
                indent=2,
            )
        )
        return

    if not dependents:
        console.print(
            f"[green]{module_name} has no transitive dependents — changes won't propagate.[/green]"
        )
        return

    from rich.panel import Panel

    console.print(
        Panel(
            f"Changing [bold]{module_name}[/bold] could affect "
            f"[red]{len(dependents)}[/red] module(s):",
            title="Impact Analysis",
            border_style="red",
        )
    )
    for d in sorted(dependents):
        console.print(f"  [red]⚠[/red] {d}")


def _display_cycles(ctx, graph):
    """Show circular dependency detection."""
    console = ctx.console
    found_cycles = graph.find_cycles()

    if ctx.json_output:
        click.echo(json.dumps({"cycles": found_cycles, "count": len(found_cycles)}, indent=2))
        return

    if not found_cycles:
        console.print("[green]No circular dependencies detected.[/green]")
        return

    from rich.panel import Panel

    console.print(
        Panel(
            f"[red]{len(found_cycles)}[/red] circular dependency chain(s) detected.",
            title="Circular Dependencies",
            border_style="red",
        )
    )

    for i, cycle in enumerate(found_cycles, 1):
        console.print(f"\n  [bold red]Cycle {i}:[/bold red]")
        console.print(f"    [red]{' → '.join(cycle)}[/red]")


def _suggest_module(ctx, graph, module_name):
    """Suggest similar module names when a lookup fails."""
    console = ctx.console
    console.print(f"[yellow]Module '{module_name}' not found in the dependency graph.[/yellow]")

    # Simple substring match for suggestions
    pat = module_name.lower()
    suggestions = [m for m in sorted(graph._nodes.keys()) if pat in m.lower()]

    if suggestions:
        console.print("[dim]Did you mean one of these?[/dim]")
        for s in suggestions[:10]:
            console.print(f"  [cyan]{s}[/cyan]")
    elif len(graph) > 0:
        console.print(f"[dim]Available modules ({len(graph)}):[/dim]")
        for m in sorted(graph._nodes.keys())[:15]:
            console.print(f"  [cyan]{m}[/cyan]")
        remaining = len(graph) - 15
        if remaining > 0:
            console.print(f"  [dim]...and {remaining} more[/dim]")
