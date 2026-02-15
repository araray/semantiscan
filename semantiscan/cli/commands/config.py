# semantiscan/cli/commands/config.py
"""
The ``config`` command group: Configuration management.

Subcommands: show, validate, path, init.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 40
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import click


@click.group("config")
def config_group():
    """Manage configuration."""
    pass


@config_group.command("show")
@click.option("--section", "-s", default=None, help="Show specific section")
@click.pass_obj
def config_show(ctx, section):
    """Show current configuration."""
    console = ctx.console
    cfg = ctx.config

    if section:
        if section in cfg:
            data = {section: cfg[section]}
        else:
            console.print(f"[red]Unknown section: {section}[/red]")
            console.print(f"[dim]Available: {', '.join(sorted(cfg.keys()))}[/dim]")
            return
    else:
        data = cfg

    if ctx.json_output:
        console.print(json.dumps(data, indent=2, default=str))
        return

    import toml
    from rich.syntax import Syntax

    toml_str = toml.dumps(data)
    console.print(Syntax(toml_str, "toml", theme="monokai"))


@config_group.command("validate")
@click.pass_obj
def config_validate(ctx):
    """Validate configuration file."""
    console = ctx.console

    from ...config import validate_config

    try:
        errors = validate_config(ctx.config)

        if errors:
            console.print("[red]✗ Configuration errors:[/red]")
            for error in errors:
                console.print(f"  • {error}")
            raise click.Abort()
        else:
            console.print("[green]✓ Configuration is valid[/green]")
            config_path = ctx.config_path or "defaults"
            console.print(f"[dim]Loaded from: {config_path}[/dim]")

    except click.Abort:
        raise
    except Exception as e:
        console.print(f"[red]✗ Configuration error:[/red] {e}")
        raise click.Abort()


@config_group.command("path")
@click.pass_obj
def config_path(ctx):
    """Show configuration file search paths."""
    console = ctx.console

    from ...config.loader import find_config_file

    console.print("[bold]Configuration search paths:[/bold]\n")

    if ctx.config_path:
        console.print(f"  [green]✓[/green] --config: {ctx.config_path}")

    found = find_config_file()
    if found:
        console.print(f"  [green]✓[/green] Found: {found}")
    else:
        console.print("  [dim]No config file found in directory hierarchy[/dim]")

    console.print("\n[bold]Search order:[/bold]")
    console.print("  1. semantiscan.toml")
    console.print("  2. .semantiscan.toml")
    console.print("  3. pyproject.toml [tool.semantiscan]")
    console.print(f"  4. ~/.config/llmcore/config.toml [semantiscan]")


@config_group.command("init")
@click.pass_obj
def config_init(ctx):
    """Interactive setup wizard.

    Guides you through creating a basic configuration file.
    """
    console = ctx.console

    from rich.panel import Panel

    console.print(
        Panel(
            "[bold]semantiscan Configuration Setup[/bold]",
            border_style="blue",
        )
    )

    # Interactive prompts
    collection = click.prompt("Collection name", default="default")
    provider = click.prompt(
        "LLM provider",
        type=click.Choice(["ollama", "openai", "anthropic", "deepseek"], case_sensitive=False),
        default="ollama",
    )
    embedding_model = click.prompt("Embedding model", default="all-MiniLM-L6-v2")
    storage_backend = click.prompt(
        "Storage backend",
        type=click.Choice(["chromadb", "pgvector"], case_sensitive=False),
        default="chromadb",
    )
    git_integration = click.confirm("Enable git integration?", default=True)

    # Build config
    import toml

    config_data = {
        "semantiscan": {
            "storage": {
                "backend": storage_backend,
                "collection_name": collection,
            },
            "embedding": {
                "model": embedding_model,
            },
            "retrieval": {
                "top_k": 10,
                "strategy": "hybrid",
            },
            "git": {
                "respect_gitignore": git_integration,
                "include_git_metadata": git_integration,
            },
        }
    }

    # Also include provider config for llmcore
    config_data["provider"] = {"default": provider}

    # Write to config file
    config_dir = Path(os.path.expanduser("~/.config/llmcore"))
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "config.toml"

    # If file exists, merge; otherwise create
    if config_file.exists():
        try:
            existing = toml.loads(config_file.read_text(encoding="utf-8"))
            # Deep merge semantiscan section
            if "semantiscan" in existing:
                existing["semantiscan"].update(config_data["semantiscan"])
            else:
                existing["semantiscan"] = config_data["semantiscan"]
            config_data = existing
        except Exception:
            pass  # Overwrite if parse fails

    with open(config_file, "w", encoding="utf-8") as f:
        toml.dump(config_data, f)

    console.print(f"\n[green]✓[/green] Configuration written to [cyan]{config_file}[/cyan]")
    console.print("\n[bold]Next steps:[/bold]")
    console.print(f"  semantiscan ingest /path/to/your/project -c {collection}")
    console.print(f'  semantiscan ask "How does your code work?" -c {collection}')
