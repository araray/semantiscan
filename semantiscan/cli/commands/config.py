# semantiscan/cli/commands/config.py
"""
The ``config`` command group: Configuration management.

Subcommands: show, validate, path, tree, init.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 40
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import click

logger = logging.getLogger(__name__)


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
    console.print("  4. ~/.config/llmcore/config.toml [semantiscan]")


@config_group.command("tree")
@click.option(
    "--section",
    "-s",
    default=None,
    help="Show a specific top-level section (e.g. 'llmcore', 'semantiscan', 'logging').",
)
@click.option("--flat", is_flag=True, help="Show as flat dot-notation key=value pairs.")
@click.option("--sources", is_flag=True, help="Show which config files were loaded.")
@click.pass_obj
def config_tree(ctx, section, flat, sources):
    """Show the full unified configuration tree (llmcore + semantiscan).

    Displays the complete merged configuration as the system sees it,
    including llmcore defaults, semantiscan defaults, user config files,
    and environment variable overrides.

    \b
    Examples:
        semantiscan config tree
        semantiscan config tree --section llmcore
        semantiscan config tree --section providers
        semantiscan config tree --flat
        semantiscan config tree --json
        semantiscan config tree --sources
    """
    console = ctx.console

    full_cfg, loaded_sources = _build_full_config(ctx.config_path)

    # Optionally show source metadata first
    if sources:
        from rich.panel import Panel

        lines = []
        for src in loaded_sources:
            lines.append(f"  [green]✓[/green] {src}")
        if not lines:
            lines.append("  [dim]Only built-in defaults (no config files found)[/dim]")
        console.print(
            Panel(
                "\n".join(lines),
                title="[bold]Configuration sources (lowest → highest precedence)[/bold]",
                border_style="blue",
            )
        )
        console.print()

    # Filter to a single section if requested
    if section:
        if section in full_cfg:
            data = {section: full_cfg[section]}
        else:
            console.print(f"[red]Unknown section: {section}[/red]")
            console.print(f"[dim]Available: {', '.join(sorted(full_cfg.keys()))}[/dim]")
            return
    else:
        data = full_cfg

    # --- Output ---
    if ctx.json_output:
        # Use click.echo instead of Rich console to avoid line wrapping
        # that would produce invalid JSON.
        click.echo(json.dumps(data, indent=2, default=str))
        return

    if flat:
        from rich.text import Text

        pairs = _flatten_dict(data)
        for key, value in sorted(pairs):
            line = Text()
            line.append(key, style="cyan")
            line.append(" = ", style="dim")
            line.append(repr(value), style="yellow")
            console.print(line)
        return

    # Default: TOML rendering with Rich syntax highlighting
    import toml
    from rich.syntax import Syntax

    toml_str = toml.dumps(data)
    console.print(Syntax(toml_str, "toml", theme="monokai"))


def _build_full_config(config_path: str | None) -> tuple[dict, list[str]]:
    """Build the full unified configuration tree, mirroring LLMCore's loading.

    Loads llmcore package defaults, semantiscan app defaults, user config
    files, and environment variables — the same way ``LLMCore.create()``
    does — but without actually initializing any LLM providers.

    Args:
        config_path: Optional explicit config file path from ``--config``.

    Returns:
        Tuple of (full_config_dict, list_of_sources_loaded).
    """
    loaded_sources: list[str] = []

    # --- 1. Load llmcore package defaults ---
    llmcore_defaults: dict = {}
    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[no-redef]

        # Strategy: find default_config.toml without importing the full llmcore
        # package (which has heavy dependencies like sqlalchemy that may not be
        # installed in lightweight / CLI-only environments).
        loaded = False

        # Attempt 1: importlib.resources (works when llmcore is pip-installed)
        try:
            import importlib.resources

            if hasattr(importlib.resources, "files"):
                toml_res = importlib.resources.files("llmcore.config") / "default_config.toml"
                with toml_res.open("rb") as f:
                    llmcore_defaults = tomllib.load(f)
                    loaded = True
            else:
                with importlib.resources.open_binary("llmcore.config", "default_config.toml") as f:
                    llmcore_defaults = tomllib.load(f)
                    loaded = True
        except Exception as exc:
            logger.debug("Failed to load llmcore defaults via importlib.resources: %s", exc)

        # Attempt 2: scan sys.path for llmcore/config/default_config.toml
        # (works in development / editable-install environments)
        if not loaded:
            import sys

            for base in sys.path:
                for subdir in ("", "src"):
                    candidate = Path(base) / subdir / "llmcore" / "config" / "default_config.toml"
                    if candidate.is_file():
                        with open(candidate, "rb") as f:
                            llmcore_defaults = tomllib.load(f)
                            loaded = True
                        break
                if loaded:
                    break

        if not loaded:
            raise FileNotFoundError("default_config.toml not found")

        loaded_sources.append("llmcore package defaults (default_config.toml)")
    except Exception:
        # llmcore not installed or missing default_config.toml
        llmcore_defaults = {"llmcore": {"default_provider": "ollama"}}
        loaded_sources.append("llmcore minimal fallback defaults")

    # --- 2. Gather semantiscan app defaults ---
    from ...config.loader import DEFAULT_CONFIG as SS_DEFAULTS

    app_defaults: dict[str, dict] = {"semantiscan": SS_DEFAULTS}
    app_prefixes: dict[str, str] = {"semantiscan": "SEMANTISCAN"}
    loaded_sources.append("semantiscan package defaults (DEFAULT_CONFIG)")

    # --- 3. Build file paths (same logic as LLMCore._initialize_from_config) ---
    effective_file_paths: list[str | tuple[str, str]] = []

    user_config = Path(os.path.expanduser("~/.config/llmcore/config.toml"))
    if user_config.exists():
        effective_file_paths.append(str(user_config))
        loaded_sources.append(f"user config ({user_config})")

    if config_path:
        effective_file_paths.append(config_path)
        loaded_sources.append(f"--config ({config_path})")

    loaded_sources.append("environment variables (LLMCORE_*, SEMANTISCAN_*)")

    # --- 4. Build unified confy Config ---
    try:
        from confy.loader import Config

        cfg = Config(
            defaults=llmcore_defaults,
            file_paths=effective_file_paths if effective_file_paths else None,
            prefix="LLMCORE",
            app_defaults=app_defaults,
            app_prefixes=app_prefixes,
            load_dotenv_file=True,
        )
        return cfg.as_dict(), loaded_sources

    except ImportError:
        # confy not available — return merged defaults only
        from copy import deepcopy

        merged = deepcopy(llmcore_defaults)
        merged["semantiscan"] = deepcopy(SS_DEFAULTS)
        loaded_sources.insert(0, "(confy unavailable — showing defaults only)")
        return merged, loaded_sources


def _flatten_dict(
    d: dict,
    parent_key: str = "",
    sep: str = ".",
) -> list[tuple[str, object]]:
    """Flatten a nested dict into dot-notation key-value pairs.

    Args:
        d: Nested dict to flatten.
        parent_key: Prefix for keys (used in recursion).
        sep: Separator between key segments.

    Returns:
        Sorted list of (dotted_key, value) tuples.
    """
    items: list[tuple[str, object]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep))
        else:
            items.append((new_key, v))
    return items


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
        except Exception as e:
            logger.debug("Could not parse existing config, overwriting: %s", e)

    with open(config_file, "w", encoding="utf-8") as f:
        toml.dump(config_data, f)

    console.print(f"\n[green]✓[/green] Configuration written to [cyan]{config_file}[/cyan]")
    console.print("\n[bold]Next steps:[/bold]")
    console.print(f"  semantiscan ingest /path/to/your/project -c {collection}")
    console.print(f'  semantiscan ask "How does your code work?" -c {collection}')
