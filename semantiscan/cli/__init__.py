# semantiscan/cli/__init__.py
"""
semantiscan CLI - Intelligent code analysis and retrieval.

This CLI provides commands for:
- Ingesting codebases into vector storage
- Querying code with natural language
- Managing collections and indexes
- Configuration management

Usage:
    semantiscan ingest ./my-project
    semantiscan query "How does authentication work?"
    semantiscan index status
    semantiscan config show

Requires: pip install semantiscan[cli]
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Optional

# Lazy imports for fast startup - only import click and rich at top level
try:
    import click
    from rich.console import Console

    CLI_AVAILABLE = True
except ImportError:
    CLI_AVAILABLE = False
    click = None  # type: ignore
    Console = None  # type: ignore

if TYPE_CHECKING:
    from pathlib import Path


def _check_cli_deps():
    """Check CLI dependencies are available."""
    if not CLI_AVAILABLE:
        print(
            "CLI dependencies not installed. Install with:\n  pip install semantiscan[cli]",
            file=sys.stderr,
        )
        sys.exit(1)


# Create console for rich output (lazy)
_console: Optional[Console] = None


def get_console() -> Console:
    """Get or create the Rich console."""
    global _console
    if _console is None:
        _check_cli_deps()
        _console = Console()
    return _console


# =============================================================================
# CLI GROUP
# =============================================================================

if CLI_AVAILABLE:

    @click.group()
    @click.version_option(prog_name="semantiscan")
    @click.option("--config", "-c", type=click.Path(exists=True), help="Path to configuration file")
    @click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
    @click.option("--quiet", "-q", is_flag=True, help="Suppress non-essential output")
    @click.pass_context
    def cli(ctx, config, verbose, quiet):
        """
        semantiscan - Intelligent code analysis and retrieval.

        Analyze codebases, build semantic indexes, and query code
        using natural language.

        Examples:

            # Ingest a project
            semantiscan ingest ./my-project --collection myproject

            # Query the index
            semantiscan query "How does the auth module work?"

            # Show index status
            semantiscan index status
        """
        ctx.ensure_object(dict)
        ctx.obj["config_path"] = config
        ctx.obj["verbose"] = verbose
        ctx.obj["quiet"] = quiet

        if verbose:
            import logging

            logging.basicConfig(level=logging.DEBUG)

    # =============================================================================
    # INGEST COMMAND
    # =============================================================================

    @cli.command()
    @click.argument("path", type=click.Path(exists=True))
    @click.option(
        "--collection", "-c", default=None, help="Collection name (default: directory name)"
    )
    @click.option(
        "--mode",
        "-m",
        type=click.Choice(["snapshot", "incremental"]),
        default="snapshot",
        help="Ingestion mode",
    )
    @click.option("--force", "-f", is_flag=True, help="Force re-ingestion (ignore existing data)")
    @click.option(
        "--dry-run", is_flag=True, help="Show what would be indexed without actually doing it"
    )
    @click.pass_context
    def ingest(ctx, path, collection, mode, force, dry_run):
        """
        Ingest a codebase into the vector index.

        PATH is the directory to ingest. Can be a Git repository or
        a regular directory.

        Examples:

            # Basic ingestion
            semantiscan ingest ./my-project

            # With specific collection name
            semantiscan ingest ./my-project -c myproject

            # Force full re-index
            semantiscan ingest ./my-project --force

            # Preview without indexing
            semantiscan ingest ./my-project --dry-run
        """
        from pathlib import Path as PathLib

        from rich.panel import Panel
        from rich.table import Table

        console = get_console()

        # Lazy import heavy modules
        from semantiscan.config import load_config

        # Load configuration
        config = load_config(config_file=ctx.obj.get("config_path"), auto_discover=True)

        # Determine paths and collection
        source_path = PathLib(path).resolve()
        collection_name = collection or source_path.name

        # Display ingestion plan
        console.print(
            Panel(
                f"[bold]Ingestion Plan[/bold]\n\n"
                f"Source: [cyan]{source_path}[/cyan]\n"
                f"Collection: [green]{collection_name}[/green]\n"
                f"Mode: [yellow]{mode}[/yellow]",
                title="semantiscan",
                border_style="blue",
            )
        )

        if dry_run:
            # Show what would be indexed
            _show_dry_run(source_path, config, console)
            return

        # Run actual ingestion
        try:
            from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("Initializing...", total=None)

                # Import pipeline
                from semantiscan.pipelines.ingest import IngestionPipeline

                progress.update(task, description="Loading pipeline...")

                # Note: IngestionPipeline expects specific config format
                # This is a simplified version - full integration requires
                # matching the existing pipeline's expected config structure
                pipeline_config = {
                    "chunking": config.get("chunking", {}),
                    "indexing": config.get("indexing", {}),
                    "embedding": config.get("embedding", {}),
                    "storage": config.get("storage", {}),
                }

                progress.update(task, description="Ingesting files...")

                # The actual pipeline call depends on the existing API
                # This is a placeholder that shows the intended flow
                console.print(f"\n[yellow]Note:[/yellow] Full pipeline integration pending.")
                console.print(f"Collection: [cyan]{collection_name}[/cyan]")
                console.print(f"Source: [cyan]{source_path}[/cyan]")
                console.print(f"Mode: [cyan]{mode}[/cyan]")

                console.print("\n[green]✓[/green] Ingestion setup complete")
                console.print("[dim]Run with --verbose for detailed output[/dim]")

        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            if ctx.obj.get("verbose"):
                import traceback

                console.print(traceback.format_exc())
            raise click.Abort()

    def _show_dry_run(source_path, config, console):
        """Show what would be indexed without actually doing it."""
        from rich.table import Table

        # Simple file discovery
        supported_extensions = config.get("indexing", {}).get(
            "supported_extensions", [".py", ".js", ".ts", ".java", ".go", ".rs", ".md"]
        )
        exclude_patterns = config.get("indexing", {}).get(
            "exclude_patterns", ["__pycache__", "node_modules", ".git", "venv", ".venv"]
        )

        files = []
        for ext in supported_extensions:
            for f in source_path.rglob(f"*{ext}"):
                # Check exclusions
                skip = False
                for pattern in exclude_patterns:
                    if pattern in str(f):
                        skip = True
                        break
                if not skip:
                    files.append(f)

        table = Table(title=f"Files to index ({len(files)} total)")
        table.add_column("File", style="cyan")
        table.add_column("Size", justify="right")
        table.add_column("Extension", style="green")

        for f in sorted(files)[:20]:
            try:
                size = f.stat().st_size
                table.add_row(str(f.relative_to(source_path)), f"{size:,} bytes", f.suffix)
            except Exception:
                pass

        if len(files) > 20:
            table.add_row("...", "...", f"(+{len(files) - 20} more)")

        console.print(table)
        console.print(f"\n[dim]Dry run complete. No files were indexed.[/dim]")

    # =============================================================================
    # QUERY COMMAND
    # =============================================================================

    @cli.command()
    @click.argument("question")
    @click.option("--collection", "-c", default=None, help="Collection to query")
    @click.option("--top-k", "-k", default=10, type=int, help="Number of results to return")
    @click.option("--show-context", "-x", is_flag=True, help="Show retrieved context chunks")
    @click.option("--json", "output_json", is_flag=True, help="Output as JSON")
    @click.pass_context
    def query(ctx, question, collection, top_k, show_context, output_json):
        """
        Query a code index with natural language.

        QUESTION is your natural language query about the codebase.

        Examples:

            semantiscan query "How does the auth module work?"

            semantiscan query "Where is the database connection?" -k 5

            semantiscan query "Find all API endpoints" --show-context
        """
        from rich.panel import Panel

        console = get_console()

        # Load config
        from semantiscan.config import load_config

        config = load_config(config_file=ctx.obj.get("config_path"))

        collection_name = collection or config.get("storage", {}).get("collection_name", "default")

        if not ctx.obj.get("quiet"):
            console.print(f"[dim]Querying collection:[/dim] [cyan]{collection_name}[/cyan]")
            console.print(f"[dim]Question:[/dim] {question}")
            console.print()

        try:
            # Import adapters for querying
            from semantiscan.adapters import get_embedding_adapter, get_storage_adapter

            # Get adapters
            embedding_adapter = get_embedding_adapter()
            storage_adapter = get_storage_adapter()

            # Generate query embedding
            if not ctx.obj.get("quiet"):
                console.print("[dim]Generating query embedding...[/dim]")

            query_embedding = embedding_adapter.embed(question)

            # Query storage
            if not ctx.obj.get("quiet"):
                console.print("[dim]Searching index...[/dim]")

            results = storage_adapter.query(
                collection=collection_name, query_embedding=query_embedding, top_k=top_k
            )

            if output_json:
                import json

                click.echo(json.dumps(results, indent=2, default=str))
                return

            # Display results
            if not results:
                console.print("[yellow]No results found.[/yellow]")
                return

            console.print(f"\n[bold]Found {len(results)} results[/bold]\n")

            for i, result in enumerate(results, 1):
                score = result.get("score", 0)
                text = result.get("text", "")
                metadata = result.get("metadata", {})
                file_path = metadata.get("file_path", "unknown")

                console.print(f"[bold cyan]{i}.[/bold cyan] [dim](score: {score:.3f})[/dim]")
                console.print(f"   [cyan]{file_path}[/cyan]")

                if show_context:
                    from rich.syntax import Syntax

                    lang = _detect_language_from_path(file_path)
                    preview = text[:500] + ("..." if len(text) > 500 else "")
                    console.print(Syntax(preview, lang, theme="monokai", line_numbers=False))
                else:
                    preview = text[:100].replace("\n", " ")
                    console.print(f"   [dim]{preview}...[/dim]")
                console.print()

        except ImportError as e:
            console.print(f"[red]Missing dependency:[/red] {e}")
            console.print("[dim]Install with: pip install semantiscan[standalone][/dim]")
            raise click.Abort()
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            if ctx.obj.get("verbose"):
                import traceback

                console.print(traceback.format_exc())
            raise click.Abort()

    def _detect_language_from_path(path: str) -> str:
        """Detect programming language from file extension."""
        ext_to_lang = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".java": "java",
            ".go": "go",
            ".rs": "rust",
            ".cpp": "cpp",
            ".c": "c",
            ".rb": "ruby",
            ".php": "php",
            ".swift": "swift",
            ".kt": "kotlin",
            ".scala": "scala",
            ".md": "markdown",
            ".json": "json",
            ".yaml": "yaml",
            ".toml": "toml",
        }
        from pathlib import Path

        suffix = Path(path).suffix.lower()
        return ext_to_lang.get(suffix, "text")

    # =============================================================================
    # INDEX COMMAND GROUP
    # =============================================================================

    @cli.group()
    def index():
        """Manage code indexes and collections."""
        pass

    @index.command("status")
    @click.option("--collection", "-c", default=None, help="Specific collection")
    @click.pass_context
    def index_status(ctx, collection):
        """Show index status and statistics."""
        from rich.table import Table

        console = get_console()

        try:
            from semantiscan.adapters import get_storage_adapter

            storage = get_storage_adapter()

            if collection:
                # Show specific collection
                stats = storage.get_collection_stats(collection)

                table = Table(title=f"Collection: {collection}")
                table.add_column("Property", style="cyan")
                table.add_column("Value")

                table.add_row("Documents", f"{stats.get('count', 0):,}")

                metadata = stats.get("metadata", {})
                for key, value in metadata.items():
                    table.add_row(key, str(value))

                if stats.get("error"):
                    table.add_row("Error", f"[red]{stats['error']}[/red]")

                console.print(table)
            else:
                # Show all collections
                collections = storage.list_collections()

                if not collections:
                    console.print("[yellow]No collections found.[/yellow]")
                    return

                table = Table(title="Collections")
                table.add_column("Name", style="cyan")
                table.add_column("Documents", justify="right")

                for name in collections:
                    stats = storage.get_collection_stats(name)
                    table.add_row(name, f"{stats.get('count', 0):,}")

                console.print(table)

        except ImportError as e:
            console.print(f"[red]Missing dependency:[/red] {e}")
            console.print("[dim]Install with: pip install semantiscan[standalone][/dim]")
            raise click.Abort()
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            if ctx.obj.get("verbose"):
                import traceback

                console.print(traceback.format_exc())
            raise click.Abort()

    @index.command("delete")
    @click.argument("collection")
    @click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
    @click.pass_context
    def index_delete(ctx, collection, yes):
        """Delete a collection."""
        console = get_console()

        if not yes:
            if not click.confirm(f"Delete collection '{collection}'?"):
                console.print("[dim]Cancelled.[/dim]")
                return

        try:
            from semantiscan.adapters import get_storage_adapter

            storage = get_storage_adapter()

            if storage.delete_collection(collection):
                console.print(f"[green]✓[/green] Deleted collection '{collection}'")
            else:
                console.print(f"[yellow]Collection '{collection}' not found[/yellow]")

        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            raise click.Abort()

    @index.command("list")
    @click.pass_context
    def index_list(ctx):
        """List all collections."""
        # Alias for index status without collection
        ctx.invoke(index_status, collection=None)

    # =============================================================================
    # CONFIG COMMAND GROUP
    # =============================================================================

    @cli.group()
    def config():
        """Manage configuration."""
        pass

    @config.command("show")
    @click.option("--section", "-s", default=None, help="Show specific section")
    @click.pass_context
    def config_show(ctx, section):
        """Show current configuration."""
        from rich.syntax import Syntax

        console = get_console()

        from semantiscan.config import load_config

        cfg = load_config(config_file=ctx.obj.get("config_path"))

        if section:
            # Show specific section
            if section in cfg:
                data = {section: cfg[section]}
            else:
                console.print(f"[red]Unknown section: {section}[/red]")
                console.print(f"[dim]Available: {', '.join(cfg.keys())}[/dim]")
                return
        else:
            data = cfg

        # Format as TOML for display
        import toml

        toml_str = toml.dumps(data)
        console.print(Syntax(toml_str, "toml", theme="monokai"))

    @config.command("validate")
    @click.pass_context
    def config_validate(ctx):
        """Validate configuration file."""
        console = get_console()

        from semantiscan.config import load_config, validate_config

        try:
            cfg = load_config(config_file=ctx.obj.get("config_path"))
            errors = validate_config(cfg)

            if errors:
                console.print("[red]✗ Configuration errors:[/red]")
                for error in errors:
                    console.print(f"  • {error}")
                raise click.Abort()
            else:
                console.print("[green]✓ Configuration is valid[/green]")
                config_path = ctx.obj.get("config_path") or "defaults"
                console.print(f"[dim]Loaded from: {config_path}[/dim]")

        except click.Abort:
            raise
        except Exception as e:
            console.print(f"[red]✗ Configuration error:[/red] {e}")
            raise click.Abort()

    @config.command("path")
    @click.pass_context
    def config_path(ctx):
        """Show configuration file search paths."""
        console = get_console()

        import os
        from pathlib import Path

        from semantiscan.config.loader import find_config_file

        console.print("[bold]Configuration search paths:[/bold]\n")

        # Show explicit path if provided
        if ctx.obj.get("config_path"):
            console.print(f"  [green]✓[/green] --config: {ctx.obj['config_path']}")

        # Show auto-discovery result
        found = find_config_file()
        if found:
            console.print(f"  [green]✓[/green] Found: {found}")
        else:
            console.print("  [dim]No config file found in directory hierarchy[/dim]")

        # Show search locations
        console.print("\n[bold]Search order:[/bold]")
        console.print("  1. semantiscan.toml")
        console.print("  2. .semantiscan.toml")
        console.print("  3. pyproject.toml [tool.semantiscan]")

    # =============================================================================
    # VERSION COMMAND
    # =============================================================================

    @cli.command()
    def version():
        """Show version information."""
        console = get_console()

        try:
            import semantiscan

            version = semantiscan.__version__
        except Exception:
            version = "unknown"

        console.print(f"semantiscan [bold]{version}[/bold]")

        # Show optional dependency status
        console.print("\n[bold]Optional dependencies:[/bold]")

        deps = [
            ("rich", "CLI formatting"),
            ("click", "CLI framework"),
            ("chromadb", "Vector storage"),
            ("openai", "OpenAI embeddings/LLM"),
            ("sentence_transformers", "Local embeddings"),
            ("langchain_text_splitters", "Advanced chunking"),
            ("antlr4-python3-runtime", "ANTLR parsing"),
        ]

        for pkg, desc in deps:
            try:
                __import__(pkg.replace("-", "_"))
                console.print(f"  [green]✓[/green] {pkg}: {desc}")
            except ImportError:
                console.print(f"  [dim]✗ {pkg}: {desc}[/dim]")

    # =============================================================================
    # MAIN ENTRY POINT
    # =============================================================================

    # Create alias for the CLI
    app = cli


def main():
    """Main entry point."""
    _check_cli_deps()
    cli(obj={})


if __name__ == "__main__":
    main()
