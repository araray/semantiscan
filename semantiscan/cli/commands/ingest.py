# semantiscan/cli/commands/ingest.py
"""
The ``ingest`` command: Index a codebase for semantic search.

Wired to :func:`semantiscan.api.index_codebase` which orchestrates
the full pipeline: discover → chunk → embed → store.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 37
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import click

logger = logging.getLogger(__name__)


@click.command("ingest")
@click.argument("path", type=click.Path(exists=True))
@click.option("--collection", "-c", default=None, help="Collection name (default: directory name)")
@click.option(
    "--mode",
    "-m",
    type=click.Choice(["snapshot", "incremental", "historical", "historical_delta"]),
    default="snapshot",
    help="Ingestion mode",
)
@click.option("--force", "-f", is_flag=True, help="Force re-ingestion of all files")
@click.option("--dry-run", is_flag=True, help="Show what would be indexed without doing it")
@click.option(
    "--languages", default=None, help="Comma-separated language filter (e.g. python,javascript)"
)
@click.option(
    "--exclude", "extra_exclude", default=None, help="Additional exclude patterns (comma-separated)"
)
@click.option("--batch-size", type=int, default=None, help="Embedding batch size")
@click.option("--repo-name", default=None, help="Override repository name in chunk metadata")
@click.option(
    "--contextual",
    is_flag=True,
    default=False,
    help="Enable contextual chunk enrichment via LLM (§14)",
)
@click.option(
    "--late-chunking",
    "late_chunking",
    is_flag=True,
    default=False,
    help="Enable late chunking for document-context-aware embeddings (§59)",
)
@click.option(
    "--hierarchical",
    is_flag=True,
    default=False,
    help="Enable hierarchical chunking with parent context injection (§13)",
)
@click.option(
    "--start-ref",
    default=None,
    help="Start git reference for historical modes (e.g. v1.0, abc1234)",
)
@click.option(
    "--end-ref",
    default=None,
    help="End git reference for historical modes (default: HEAD)",
)
@click.option(
    "--enable-blame",
    is_flag=True,
    default=False,
    help="Collect git blame information for each file",
)
@click.option(
    "--enable-llm-analysis",
    is_flag=True,
    default=False,
    help="Run LLM-powered analysis on git commits during ingestion (Phase 3)",
)
@click.option(
    "--llm-provider",
    "llm_provider",
    default=None,
    help="LLM provider override for commit analysis (e.g. openai, anthropic)",
)
@click.option(
    "--llm-model",
    "llm_model",
    default=None,
    help="LLM model override for commit analysis (e.g. gpt-4o-mini)",
)
@click.pass_obj
def ingest_command(
    ctx,
    path,
    collection,
    mode,
    force,
    dry_run,
    languages,
    extra_exclude,
    batch_size,
    repo_name,
    contextual,
    late_chunking,
    hierarchical,
    start_ref,
    end_ref,
    enable_blame,
    enable_llm_analysis,
    llm_provider,
    llm_model,
):
    """Ingest a codebase into the vector index.

    PATH is the directory to ingest (may be a Git repository).

    Examples:

    \b
        semantiscan ingest ./my-project
        semantiscan ingest ./my-project -c myproject
        semantiscan ingest ./my-project --force
        semantiscan ingest ./my-project --dry-run
        semantiscan ingest ./my-project --languages python,javascript
        semantiscan ingest ./my-project --repo-name my-lib
        semantiscan ingest ./my-project --contextual
        semantiscan ingest ./my-project --late-chunking
        semantiscan ingest ./my-project --hierarchical
    """
    source_path = Path(path).resolve()
    collection_name = collection or ctx.collection or source_path.name
    console = ctx.console

    # Display ingestion plan (skip in JSON mode)
    if not ctx.json_output:
        from rich.panel import Panel

        plan_text = (
            f"[bold]Ingestion Plan[/bold]\n\n"
            f"Source: [cyan]{source_path}[/cyan]\n"
            f"Collection: [green]{collection_name}[/green]\n"
            f"Mode: [yellow]{mode}[/yellow]"
        )
        if force:
            plan_text += "\nForce: [red]Yes[/red]"
        if languages:
            plan_text += f"\nLanguages: [cyan]{languages}[/cyan]"
        if repo_name:
            plan_text += f"\nRepo name: [cyan]{repo_name}[/cyan]"
        if contextual:
            plan_text += "\nContextual enrichment: [green]Enabled[/green]"
        if late_chunking:
            plan_text += "\nLate chunking: [green]Enabled[/green]"
        if hierarchical:
            plan_text += "\nHierarchical chunking: [green]Enabled[/green]"
        if start_ref:
            plan_text += f"\nStart ref: [cyan]{start_ref}[/cyan]"
        if end_ref:
            plan_text += f"\nEnd ref: [cyan]{end_ref}[/cyan]"
        if enable_blame:
            plan_text += "\nBlame tracking: [green]Enabled[/green]"
        if enable_llm_analysis:
            plan_text += "\nLLM commit analysis: [green]Enabled[/green]"
            if llm_provider:
                plan_text += f"\n  Provider: [cyan]{llm_provider}[/cyan]"
            if llm_model:
                plan_text += f"\n  Model: [cyan]{llm_model}[/cyan]"

        console.print(Panel(plan_text, title="semantiscan", border_style="blue"))

    # Warn if --start-ref used with non-historical modes
    if start_ref and mode not in ("historical", "historical_delta"):
        if not ctx.json_output:
            console.print(
                "[yellow]Warning:[/yellow] --start-ref is most useful with "
                "--mode historical or --mode historical_delta"
            )

    if dry_run:
        _show_dry_run(source_path, ctx.config, console, languages, extra_exclude)
        return

    # Historical/historical_delta modes require a Git repository.
    # The core git ingestor handles these modes; validate upfront.
    if mode in ("historical", "historical_delta"):
        import subprocess

        git_check = subprocess.run(
            ["git", "-C", str(source_path), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
        )
        if git_check.returncode != 0:
            console.print(
                f"[red]Error:[/red] Mode '{mode}' requires a Git repository, "
                f"but '{source_path}' is not inside one.  "
                f"Use '--mode snapshot' for non-Git directories."
            )
            raise click.Abort()

    asyncio.run(
        _run_ingest(
            ctx,
            source_path,
            collection_name,
            mode,
            force,
            languages,
            extra_exclude,
            batch_size,
            repo_name,
            contextual,
            late_chunking,
            hierarchical,
            start_ref,
            end_ref,
            enable_blame,
            enable_llm_analysis,
            llm_provider,
            llm_model,
        )
    )


async def _run_ingest(
    ctx,
    source_path,
    collection_name,
    mode,
    force,
    languages,
    extra_exclude,
    batch_size,
    repo_name,
    contextual,
    late_chunking,
    hierarchical,
    start_ref,
    end_ref,
    enable_blame,
    enable_llm_analysis,
    llm_provider,
    llm_model,
):
    """Execute the ingestion pipeline."""
    from ...api import index_codebase

    console = ctx.console

    # IP-AUDIT-0002: historical_start_ref config fallback — when --start-ref
    # is not provided on the CLI, read from ingestion.git.historical_start_ref.
    if start_ref is None:
        cfg_start_ref = ctx._cfg("ingestion", "git", "historical_start_ref", default=None)
        if cfg_start_ref:
            start_ref = cfg_start_ref
            logger.debug("Using historical_start_ref from config: %s", start_ref)

    # Build config overrides
    config = dict(ctx.config)  # shallow copy of base config
    if languages:
        lang_list = [lang.strip() for lang in languages.split(",") if lang.strip()]
        config.setdefault("indexing", {})["language_filter"] = lang_list
    if extra_exclude:
        patterns = [p.strip() for p in extra_exclude.split(",") if p.strip()]
        existing = config.get("indexing", {}).get("exclude_patterns", [])
        config.setdefault("indexing", {})["exclude_patterns"] = existing + patterns
    if batch_size:
        config.setdefault("indexing", {})["batch_size"] = batch_size
    if repo_name:
        config.setdefault("indexing", {})["repo_name"] = repo_name

    # Late chunking (§59): CLI flag overrides config
    if late_chunking:
        config.setdefault("chunking", {})["late_chunking_enabled"] = True

    # Hierarchical chunking (§13): CLI flag overrides config
    if hierarchical:
        config.setdefault("chunking", {})["hierarchical_enabled"] = True

    # Contextual enrichment (§14): CLI flag overrides config
    # Fix for audit finding F1: this was missing, causing --contextual to be
    # non-functional even though the LLM instance was passed correctly.
    if contextual:
        config.setdefault("chunking", {})["contextual_enabled"] = True

    # Rich progress callback (suppressed in JSON mode to prevent
    # ANSI escape codes from contaminating JSON output)
    from contextlib import nullcontext

    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    if ctx.json_output:
        progress = nullcontext()
    else:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        )

    task_id = None

    if ctx.json_output:
        progress_callback = None
    else:

        def progress_callback(current: int, total: int) -> None:
            nonlocal task_id
            if task_id is None:
                task_id = progress.add_task("Indexing files...", total=total)
            progress.update(task_id, completed=current, total=total)

    try:
        with progress:
            stats = await index_codebase(
                str(source_path),
                collection=collection_name,
                storage=ctx.storage,
                embedder=ctx.embedder,
                mode=mode,
                force=force,
                config=config,
                progress_callback=progress_callback,
                llm=ctx.llm if (contextual or enable_llm_analysis) else None,
                embedding_cache=ctx.embedding_cache,
                start_ref=start_ref,
                end_ref=end_ref,
                enable_blame=enable_blame,
                metadata_db_path=ctx.metadata_db_path,
                enable_commit_llm_analysis=enable_llm_analysis,
                commit_llm_provider=llm_provider,
                commit_llm_model=llm_model,
            )

        # JSON output
        if ctx.json_output:
            click.echo(json.dumps(stats.to_dict(), indent=2))
            return

        # Summary
        console.print()
        if stats.has_errors:
            console.print(f"[yellow]⚠[/yellow] {stats.summary}")
            for err in stats.errors[:5]:
                console.print(f"  [red]✗[/red] {err}")
            if len(stats.errors) > 5:
                console.print(f"  [dim]... and {len(stats.errors) - 5} more errors[/dim]")
        else:
            console.print(f"[green]✓[/green] {stats.summary}")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.verbose:
            import traceback

            console.print(traceback.format_exc())
        raise click.Abort()


def _show_dry_run(source_path: Path, config: dict, console, languages, extra_exclude):
    """Show what would be indexed without actually doing it."""
    from rich.table import Table

    supported_extensions = config.get("indexing", {}).get(
        "supported_extensions",
        [".py", ".js", ".ts", ".java", ".go", ".rs", ".md"],
    )
    exclude_patterns = config.get("indexing", {}).get(
        "exclude_patterns",
        ["__pycache__", "node_modules", ".git", "venv", ".venv"],
    )

    if extra_exclude:
        exclude_patterns += [p.strip() for p in extra_exclude.split(",") if p.strip()]

    lang_filter = None
    if languages:
        from ...chunking import detect_language

        lang_filter = {lang.strip().lower() for lang in languages.split(",") if lang.strip()}

    files = []
    for ext in supported_extensions:
        for f in source_path.rglob(f"*{ext}"):
            skip = any(pattern in str(f) for pattern in exclude_patterns)
            if skip:
                continue
            if lang_filter:
                from ...chunking import detect_language

                detected = detect_language(str(f))
                if detected and detected.lower() not in lang_filter:
                    continue
            files.append(f)

    table = Table(title=f"Files to index ({len(files)} total)")
    table.add_column("File", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Extension", style="green")

    for f in sorted(files)[:30]:
        try:
            size = f.stat().st_size
            table.add_row(str(f.relative_to(source_path)), f"{size:,} bytes", f.suffix)
        except Exception as e:
            logger.debug("Could not stat file %s: %s", f, e)

    if len(files) > 30:
        table.add_row("...", "...", f"(+{len(files) - 30} more)")

    console.print(table)
    console.print("\n[dim]Dry run complete. No files were indexed.[/dim]")
