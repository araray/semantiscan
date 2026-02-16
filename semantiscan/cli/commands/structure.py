# semantiscan/cli/commands/structure.py
"""
The ``structure`` command: Code structure analysis.

Extracts and displays the structural model of a codebase —
module hierarchies, class/function definitions, symbol counts,
and search by name.

This is a CLI wrapper around the :mod:`semantiscan.analysis.structure`
module (Phase 5 Code Intelligence).

References:
    - SEMANTISCAN_SPECIFICATION.md Sections 29–30 (Code Structure)
    - SEMANTISCAN_SPECIFICATION.md Section 71 (Phase 5 Roadmap)
"""

from __future__ import annotations

import json
from pathlib import Path

import click


@click.command("structure")
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--kind",
    "-t",
    type=click.Choice(
        ["class", "function", "method", "variable", "constant", "module"],
        case_sensitive=False,
    ),
    default=None,
    help="Filter symbols by kind.",
)
@click.option("--search", "-s", default=None, help="Search symbols by name (substring match).")
@click.option(
    "--file",
    "-f",
    "single_file",
    default=None,
    help="Analyse a single file instead of the whole project.",
)
@click.option(
    "--language",
    "-l",
    default=None,
    help="Filter to a specific language (e.g. python, javascript).",
)
@click.option("--stats-only", is_flag=True, help="Show only summary statistics.")
@click.pass_obj
def structure_command(ctx, path, kind, search, single_file, language, stats_only):
    """Analyse code structure of a project or file.

    PATH is the project root directory (or file with --file).

    Extracts module hierarchies, class/function definitions,
    signatures, and docstrings.

    \b
    Examples:
        semantiscan structure .
        semantiscan structure ./src --kind class
        semantiscan structure . --search "auth"
        semantiscan structure . --file src/auth.py
        semantiscan structure . --stats-only --json
    """
    _run_structure(ctx, path, kind, search, single_file, language, stats_only)


def _run_structure(ctx, path, kind, search, single_file, language, stats_only):
    """Execute the structure analysis."""
    from ...analysis import StructureExtractor

    console = ctx.console
    root = Path(path).resolve()
    extractor = StructureExtractor()

    try:
        if single_file:
            # Analyse a single file
            file_path = Path(single_file).resolve()
            if not file_path.exists():
                # Try relative to root
                file_path = root / single_file
            if not file_path.exists():
                console.print(f"[red]Error:[/red] File not found: {single_file}")
                raise click.Abort()

            module = extractor.extract_file(file_path)
            _display_single_file(ctx, module, kind, search)
        else:
            # Analyse whole project
            if not root.is_dir():
                console.print(f"[red]Error:[/red] Not a directory: {path}")
                raise click.Abort()

            if not ctx.quiet:
                console.print(f"[dim]Analysing:[/dim] [cyan]{root}[/cyan]")

            project = extractor.extract_project(root, language_filter=language)

            if stats_only:
                _display_stats(ctx, project)
            elif search:
                _display_search(ctx, project, search)
            elif kind:
                _display_by_kind(ctx, project, kind)
            else:
                _display_overview(ctx, project)

    except click.Abort:
        raise
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.verbose:
            import traceback

            console.print(traceback.format_exc())
        raise click.Abort()


def _display_stats(ctx, project):
    """Show summary statistics only."""
    console = ctx.console
    stats = project.stats

    if ctx.json_output:
        click.echo(json.dumps(stats, indent=2))
        return

    from rich.panel import Panel

    text_parts = [f"[bold]{project.root_path}[/bold]\n"]
    for key, count in sorted(stats.items()):
        label = key.replace("_", " ").title()
        text_parts.append(f"  {label}: [cyan]{count}[/cyan]")

    console.print(Panel("\n".join(text_parts), title="Structure Summary", border_style="blue"))


def _display_overview(ctx, project):
    """Show project overview: stats + per-file symbol listing."""
    console = ctx.console
    stats = project.stats

    if ctx.json_output:
        result = {
            "root": project.root_path,
            "stats": stats,
            "modules": {},
        }
        for fpath, mod in sorted(project.modules.items()):
            result["modules"][fpath] = {
                "language": mod.language,
                "symbols": [s.to_dict() for s in mod.symbols],
                "imports": mod.imports,
            }
        click.echo(json.dumps(result, indent=2))
        return

    from rich.table import Table
    from rich.tree import Tree

    # Stats panel
    _display_stats(ctx, project)
    console.print()

    # File tree with symbols
    tree = Tree(f"[bold cyan]{project.root_path}[/bold cyan]")

    for fpath in sorted(project.modules):
        mod = project.modules[fpath]
        # Build relative path display
        try:
            display_path = str(Path(fpath).relative_to(project.root_path))
        except ValueError:
            display_path = fpath

        file_branch = tree.add(f"[green]{display_path}[/green] [dim]({mod.language})[/dim]")

        # Group symbols by kind
        top_level = [s for s in mod.symbols if s.parent is None]
        for sym in top_level:
            _add_symbol_to_tree(file_branch, sym, project)

    console.print(tree)

    # Summary table
    console.print()
    table = Table(title="Symbol Counts", show_header=True, header_style="bold")
    table.add_column("Kind", style="cyan")
    table.add_column("Count", justify="right")

    for key, count in sorted(stats.items()):
        if key != "modules":
            table.add_row(key, str(count))

    console.print(table)


def _add_symbol_to_tree(branch, sym, project):
    """Recursively add a symbol and its children to a Rich tree."""
    # Format symbol display
    icon = _kind_icon(sym.kind)
    sig = f" [dim]{sym.signature}[/dim]" if sym.signature else ""
    doc = (
        f" — [italic]{sym.docstring[:60]}...[/italic]"
        if sym.docstring and len(sym.docstring) > 60
        else (f" — [italic]{sym.docstring}[/italic]" if sym.docstring else "")
    )
    line_info = f" [dim]L{sym.start_line}-{sym.end_line}[/dim]"

    label = f"{icon} [bold]{sym.name}[/bold]{sig}{line_info}{doc}"
    child_branch = branch.add(label)

    # Add children
    children = project.get_children(sym.qualified_name)
    for child in sorted(children, key=lambda s: s.start_line):
        _add_symbol_to_tree(child_branch, child, project)


def _display_by_kind(ctx, project, kind):
    """Show all symbols of a specific kind."""
    console = ctx.console
    symbols = project.get_symbols_by_kind(kind.lower())

    if ctx.json_output:
        click.echo(json.dumps([s.to_dict() for s in symbols], indent=2))
        return

    if not symbols:
        console.print(f"[yellow]No symbols of kind '{kind}' found.[/yellow]")
        return

    from rich.table import Table

    table = Table(
        title=f"{kind.title()} Symbols ({len(symbols)})",
        show_header=True,
        header_style="bold",
    )
    table.add_column("Name", style="cyan")
    table.add_column("Qualified Name", style="dim")
    table.add_column("File", style="green")
    table.add_column("Lines", justify="right")
    table.add_column("Signature", style="dim", max_width=40)

    for sym in sorted(symbols, key=lambda s: s.qualified_name):
        sig = sym.signature or ""
        if len(sig) > 40:
            sig = sig[:37] + "..."
        table.add_row(
            sym.name,
            sym.qualified_name,
            sym.file_path,
            f"{sym.start_line}-{sym.end_line}",
            sig,
        )

    console.print(table)


def _display_search(ctx, project, pattern):
    """Search symbols by name and display results."""
    console = ctx.console
    matches = project.search_symbols(pattern)

    if ctx.json_output:
        click.echo(json.dumps([s.to_dict() for s in matches], indent=2))
        return

    if not matches:
        console.print(f"[yellow]No symbols matching '{pattern}'.[/yellow]")
        return

    from rich.table import Table

    table = Table(
        title=f"Symbols matching '{pattern}' ({len(matches)})",
        show_header=True,
        header_style="bold",
    )
    table.add_column("Kind", style="dim", width=10)
    table.add_column("Name", style="cyan")
    table.add_column("Qualified Name", style="dim")
    table.add_column("File", style="green")
    table.add_column("Lines", justify="right")

    for sym in matches:
        icon = _kind_icon(sym.kind)
        table.add_row(
            f"{icon} {sym.kind}",
            sym.name,
            sym.qualified_name,
            sym.file_path,
            f"{sym.start_line}-{sym.end_line}",
        )

    console.print(table)


def _display_single_file(ctx, module, kind, search):
    """Display structure of a single file."""
    console = ctx.console

    if ctx.json_output:
        result = {
            "file_path": module.file_path,
            "language": module.language,
            "imports": module.imports,
            "symbols": [s.to_dict() for s in module.symbols],
        }
        if module.module_docstring:
            result["module_docstring"] = module.module_docstring
        click.echo(json.dumps(result, indent=2))
        return

    from rich.panel import Panel
    from rich.tree import Tree

    # File info
    info_text = (
        f"[bold]{module.file_path}[/bold]\n"
        f"Language: [cyan]{module.language}[/cyan]\n"
        f"Symbols: [cyan]{len(module.symbols)}[/cyan]\n"
        f"Imports: [cyan]{len(module.imports)}[/cyan]"
    )
    if module.module_docstring:
        doc_preview = module.module_docstring[:120]
        info_text += f"\nDocstring: [italic]{doc_preview}[/italic]"

    console.print(Panel(info_text, title="File Structure", border_style="blue"))

    # Filter symbols
    symbols = module.symbols
    if kind:
        symbols = [s for s in symbols if s.kind == kind.lower()]
    if search:
        pat = search.lower()
        symbols = [s for s in symbols if pat in s.name.lower()]

    if not symbols:
        console.print("[yellow]No matching symbols.[/yellow]")
        return

    # Symbol tree
    tree = Tree(f"[green]{module.file_path}[/green]")
    top_level = [s for s in symbols if s.parent is None]
    for sym in top_level:
        _add_symbol_to_file_tree(tree, sym, module)

    console.print(tree)

    # Imports section
    if module.imports and not kind and not search:
        console.print("\n[bold]Imports:[/bold]")
        for imp in sorted(module.imports):
            console.print(f"  [dim]{imp}[/dim]")


def _add_symbol_to_file_tree(branch, sym, module):
    """Add a symbol and its children to a tree (single-file context)."""
    icon = _kind_icon(sym.kind)
    sig = f" [dim]{sym.signature}[/dim]" if sym.signature else ""
    line_info = f" [dim]L{sym.start_line}-{sym.end_line}[/dim]"
    label = f"{icon} [bold]{sym.name}[/bold]{sig}{line_info}"
    child_branch = branch.add(label)

    children = [s for s in module.symbols if s.parent == sym.qualified_name]
    for child in sorted(children, key=lambda s: s.start_line):
        _add_symbol_to_file_tree(child_branch, child, module)


def _kind_icon(kind: str) -> str:
    """Return a Rich-formatted icon for a symbol kind."""
    icons = {
        "class": "[yellow]C[/yellow]",
        "function": "[blue]f[/blue]",
        "method": "[blue]m[/blue]",
        "variable": "[green]v[/green]",
        "constant": "[green]K[/green]",
        "module": "[magenta]M[/magenta]",
    }
    return icons.get(kind, "[dim]?[/dim]")
