# semantiscan/cli/__init__.py
"""
semantiscan CLI — Intelligent code analysis and retrieval.

Modular CLI built on Click with lazy resource initialization via
:class:`~semantiscan.cli.context.GlobalContext`.  Commands live in
the ``cli/commands/`` subpackage; this module wires global options,
creates the context object, and registers all subcommands.

Usage::

    semantiscan ingest ./my-project
    semantiscan ask "How does authentication work?"
    semantiscan query "database helpers" --show-context
    semantiscan index list
    semantiscan config show
    semantiscan stats

Requires: ``pip install semantiscan[cli]``

References:
    - SEMANTISCAN_SPECIFICATION.md §33 (CLI Architecture)
    - SEMANTISCAN_SPECIFICATION.md §34 (GlobalContext)
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

__all__ = ["cli", "main", "CLI_AVAILABLE"]

# ── Fast-fail import check ────────────────────────────────────────
try:
    import click
    from rich.console import Console

    CLI_AVAILABLE = True
except ImportError:
    CLI_AVAILABLE = False
    click = None  # type: ignore[assignment]
    Console = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    pass


def _check_cli_deps() -> None:
    """Exit early when CLI extras are missing."""
    if not CLI_AVAILABLE:
        print(
            "CLI dependencies not installed. Install with:\n  pip install semantiscan[cli]",
            file=sys.stderr,
        )
        sys.exit(1)


# ── Click group ───────────────────────────────────────────────────

if CLI_AVAILABLE:
    from .context import GlobalContext

    @click.group()
    @click.version_option(prog_name="semantiscan")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(exists=True),
        default=None,
        help="Path to TOML configuration file.",
    )
    @click.option(
        "--collection",
        "-c",
        "default_collection",
        default=None,
        help="Default collection name.",
    )
    @click.option("--verbose", "-v", count=True, help="Increase verbosity (repeat for more).")
    @click.option("--quiet", "-q", is_flag=True, help="Suppress non-essential output.")
    @click.option("--json", "json_output", is_flag=True, help="Emit JSON output.")
    @click.option("--no-color", is_flag=True, help="Disable coloured output.")
    @click.option("--provider", default=None, help="Override LLM provider.")
    @click.option("--model", default=None, help="Override LLM model.")
    @click.option("--embedding-model", default=None, help="Override embedding model.")
    @click.pass_context
    def cli(
        ctx,
        config_path,
        default_collection,
        verbose,
        quiet,
        json_output,
        no_color,
        provider,
        model,
        embedding_model,
    ):
        """semantiscan — Intelligent code analysis and retrieval.

        Analyse codebases, build semantic indexes, and query code
        using natural language powered by RAG.
        """
        ctx.ensure_object(dict)
        ctx.obj = GlobalContext(
            config_path=config_path,
            default_collection=default_collection,
            verbose=verbose,
            quiet=quiet,
            json_output=json_output,
            no_color=no_color,
            provider_override=provider,
            model_override=model,
            embedding_model_override=embedding_model,
        )

    # ── Register subcommands ──────────────────────────────────────
    # Lazy-safe: if the commands package hasn't been installed yet
    # (e.g. dev checkout without the directory), the CLI still loads
    # and reports the problem instead of crashing every import.

    def _register_commands() -> None:
        """Import and register all subcommands.

        Isolated in a function so a missing ``commands/`` package
        produces a clear diagnostic rather than breaking every
        ``from semantiscan.cli import …`` in the process.
        """
        try:
            from .commands.ask import ask_command
            from .commands.completion import completion_command
            from .commands.config import config_group
            from .commands.deps import deps_command
            from .commands.eval import eval_group
            from .commands.index import index_group
            from .commands.ingest import ingest_command
            from .commands.memory import memory_group
            from .commands.meta import meta_group
            from .commands.prompt import prompt_group
            from .commands.query import query_command
            from .commands.stats import stats_command
            from .commands.structure import structure_command
            from .commands.tui import tui_command
            from .commands.document import document_group
        except ImportError as exc:
            import warnings

            warnings.warn(
                f"semantiscan CLI commands could not be loaded: {exc}. "
                "Ensure the 'semantiscan/cli/commands/' package directory "
                "exists with an __init__.py and all command modules.",
                stacklevel=2,
            )
            return

        cli.add_command(ask_command, "ask")
        cli.add_command(query_command, "query")
        cli.add_command(ingest_command, "ingest")
        cli.add_command(index_group, "index")
        cli.add_command(meta_group, "meta")
        cli.add_command(memory_group, "memory")
        cli.add_command(prompt_group, "prompt")
        cli.add_command(config_group, "config")
        cli.add_command(stats_command, "stats")
        cli.add_command(structure_command, "structure")
        cli.add_command(deps_command, "deps")
        cli.add_command(eval_group, "eval")
        cli.add_command(completion_command, "completion")
        cli.add_command(document_group, "document")
        if tui_command is not None:
            cli.add_command(tui_command, "tui")

    _register_commands()

    # ── Inline version command ────────────────────────────────────

    @cli.command("version")
    @click.pass_obj
    def version_command(ctx):
        """Show version and dependency status."""
        console = ctx.console

        try:
            import semantiscan

            ver = semantiscan.__version__
        except Exception:
            ver = "unknown"

        console.print(f"semantiscan [bold]{ver}[/bold]")

        console.print("\n[bold]Optional dependencies:[/bold]")
        deps = [
            ("rich", "CLI formatting"),
            ("click", "CLI framework"),
            ("chromadb", "Vector storage (ChromaDB)"),
            ("asyncpg", "Vector storage (pgvector)"),
            ("llmcore", "LLM/embedding infrastructure"),
            ("tree_sitter", "Syntax-aware chunking"),
        ]
        for pkg, desc in deps:
            try:
                __import__(pkg)
                console.print(f"  [green]✓[/green] {pkg}: {desc}")
            except ImportError:
                console.print(f"  [dim]✗ {pkg}: {desc}[/dim]")

    # Keep legacy alias
    app = cli


def main():
    """Main entry point (called by ``semantiscan`` console script).

    Wraps the Click CLI group with a top-level error handler that
    maps :class:`~semantiscan.exceptions.SemantiscanError` subclasses
    to specific exit codes per §212.5.
    """
    _check_cli_deps()
    try:
        cli(standalone_mode=False)
    except click.exceptions.Abort:
        sys.exit(130)
    except click.exceptions.UsageError as exc:
        exc.show()
        sys.exit(2)
    except click.ClickException as exc:
        exc.show()
        sys.exit(exc.exit_code)
    except SystemExit as exc:
        sys.exit(exc.code)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        from semantiscan.cli.error_handler import handle_cli_exception

        code = handle_cli_exception(exc)
        sys.exit(code)


if __name__ == "__main__":
    main()
