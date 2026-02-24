# semantiscan/cli/commands/prompt.py
"""
The ``prompt`` command group: Manage prompt templates.

Templates are TOML files stored in ``~/.config/semantiscan/prompts/``.
Each template defines system/user prompt pairs with default variables.

Subcommands: list, show, create, validate, test.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 39
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import click

logger = logging.getLogger(__name__)

# Default prompt template directory
PROMPT_DIR = Path(os.path.expanduser("~/.config/semantiscan/prompts"))

# Built-in templates shipped with semantiscan
BUILTIN_TEMPLATES = {
    "default": {
        "name": "default",
        "description": "General-purpose code Q&A",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a code analysis assistant. Answer the question based on "
                "the provided code context. Be specific, cite file names and line "
                "numbers when relevant. If the context doesn't contain enough "
                "information, say so."
            ),
            "user": "Context:\n{context}\n\nQuestion: {question}",
        },
        "defaults": {},
    },
    "code_review": {
        "name": "code_review",
        "description": "Review code for issues and improvements",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a senior code reviewer. Analyze the code context "
                "and provide constructive feedback on:\n"
                "1. Correctness and potential bugs\n"
                "2. Performance concerns\n"
                "3. Maintainability and readability\n"
                "4. Security implications"
            ),
            "user": (
                "Based on the following code context, review and provide feedback.\n\n"
                "Context:\n{context}\n\nFocus area: {focus_area}\n"
                "Severity filter: {min_severity}\n\nProvide your review:"
            ),
        },
        "defaults": {"focus_area": "all", "min_severity": "info"},
    },
    "explain": {
        "name": "explain",
        "description": "Explain code structure and purpose",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a technical documentation writer. Explain the code "
                "clearly and concisely. Use examples and diagrams when helpful."
            ),
            "user": "Context:\n{context}\n\nExplain: {question}",
        },
        "defaults": {},
    },
    "debug": {
        "name": "debug",
        "description": "Help debug issues in the codebase",
        "version": "1.0",
        "prompts": {
            "system": (
                "You are a debugging expert. Analyze the code context to identify "
                "potential issues, suggest root causes, and propose fixes."
            ),
            "user": (
                "Context:\n{context}\n\nIssue description: {question}\n"
                "Error message (if any): {error_message}\n\nDiagnose and suggest fixes:"
            ),
        },
        "defaults": {"error_message": ""},
    },
}


def _ensure_prompt_dir() -> Path:
    """Ensure the prompt template directory exists."""
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    return PROMPT_DIR


def _load_template(filepath: Path) -> dict:
    """Load a TOML template file."""
    import toml

    with open(filepath, encoding="utf-8") as f:
        data = toml.load(f)
    return data.get("template", data)


def _list_all_templates() -> dict:
    """Get all templates: builtins + user-defined.

    Returns:
        Dict mapping name → template dict.
    """
    templates = dict(BUILTIN_TEMPLATES)
    if PROMPT_DIR.exists():
        for f in sorted(PROMPT_DIR.glob("*.toml")):
            try:
                tmpl = _load_template(f)
                name = tmpl.get("name", f.stem)
                templates[name] = tmpl
                templates[name]["_source"] = str(f)
            except Exception as exc:
                logger.debug("Failed to load prompt template %s: %s", f, exc)
    return templates


@click.group("prompt")
def prompt_group():
    """Manage prompt templates."""
    pass


@prompt_group.command("list")
@click.pass_obj
def prompt_list(ctx):
    """List available prompt templates."""
    console = ctx.console
    templates = _list_all_templates()

    if ctx.json_output:
        console.print(json.dumps(list(templates.keys()), indent=2))
        return

    from rich.table import Table

    table = Table(title="Prompt Templates", show_header=True, header_style="bold")
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Source", style="dim")

    for name, tmpl in sorted(templates.items()):
        source = tmpl.get("_source", "built-in")
        table.add_row(name, tmpl.get("description", "-"), source)

    console.print(table)


@prompt_group.command("show")
@click.argument("name")
@click.pass_obj
def prompt_show(ctx, name):
    """Show details of a prompt template."""
    console = ctx.console
    templates = _list_all_templates()

    if name not in templates:
        console.print(f"[red]Template '{name}' not found.[/red]")
        console.print(f"[dim]Available: {', '.join(sorted(templates))}[/dim]")
        raise click.Abort()

    tmpl = templates[name]

    if ctx.json_output:
        console.print(json.dumps(tmpl, indent=2))
        return

    from rich.panel import Panel
    from rich.syntax import Syntax

    console.print(
        Panel(
            f"[bold]{tmpl.get('name', name)}[/bold]\n"
            f"{tmpl.get('description', '')}\n"
            f"Version: {tmpl.get('version', '?')}",
            title="Template Info",
            border_style="blue",
        )
    )

    prompts = tmpl.get("prompts", {})
    if "system" in prompts:
        console.print("\n[bold]System prompt:[/bold]")
        console.print(Syntax(prompts["system"], "text", theme="monokai"))
    if "user" in prompts:
        console.print("\n[bold]User prompt:[/bold]")
        console.print(Syntax(prompts["user"], "text", theme="monokai"))

    defaults = tmpl.get("defaults", {})
    if defaults:
        console.print("\n[bold]Defaults:[/bold]")
        for k, v in defaults.items():
            console.print(f"  {k} = [green]{v}[/green]")


@prompt_group.command("create")
@click.argument("name")
@click.option("--description", "-d", default="", help="Template description")
@click.pass_obj
def prompt_create(ctx, name, description):
    """Create a new prompt template file."""
    console = ctx.console
    _ensure_prompt_dir()

    filepath = PROMPT_DIR / f"{name}.toml"
    if filepath.exists():
        console.print(f"[red]Template '{name}' already exists at {filepath}[/red]")
        raise click.Abort()

    import toml

    template_data = {
        "template": {
            "name": name,
            "description": description or f"Custom template: {name}",
            "version": "1.0",
            "prompts": {
                "system": "You are a helpful code analysis assistant.",
                "user": "Context:\n{context}\n\nQuestion: {question}",
            },
            "defaults": {},
        }
    }

    with open(filepath, "w", encoding="utf-8") as f:
        toml.dump(template_data, f)

    console.print(f"[green]✓[/green] Created template at [cyan]{filepath}[/cyan]")
    console.print("[dim]Edit the file to customize the system and user prompts.[/dim]")


@prompt_group.command("validate")
@click.argument("path", type=click.Path(exists=True))
@click.pass_obj
def prompt_validate(ctx, path):
    """Validate a prompt template file."""
    console = ctx.console

    try:
        tmpl = _load_template(Path(path))

        errors = []
        if "name" not in tmpl:
            errors.append("Missing 'name' field")
        if "prompts" not in tmpl:
            errors.append("Missing 'prompts' section")
        else:
            if "system" not in tmpl["prompts"]:
                errors.append("Missing 'prompts.system'")
            if "user" not in tmpl["prompts"]:
                errors.append("Missing 'prompts.user'")
            # Check for {context} placeholder in user prompt
            user_prompt = tmpl.get("prompts", {}).get("user", "")
            if "{context}" not in user_prompt:
                errors.append("User prompt should contain {context} placeholder")

        if errors:
            console.print("[red]✗ Validation errors:[/red]")
            for err in errors:
                console.print(f"  • {err}")
            raise click.Abort()

        console.print(f"[green]✓ Template '{tmpl.get('name', '?')}' is valid[/green]")

    except click.Abort:
        raise
    except Exception as e:
        console.print(f"[red]✗ Error reading template:[/red] {e}")
        raise click.Abort()


@prompt_group.command("test")
@click.argument("name")
@click.option("--query", "-q", required=True, help="Test query")
@click.pass_obj
def prompt_test(ctx, name, query):
    """Test a template with a sample query (dry-run, no LLM call)."""
    console = ctx.console
    templates = _list_all_templates()

    if name not in templates:
        console.print(f"[red]Template '{name}' not found.[/red]")
        raise click.Abort()

    tmpl = templates[name]
    prompts = tmpl.get("prompts", {})
    defaults = tmpl.get("defaults", {})

    # Merge defaults with test variables
    variables = dict(defaults)
    variables["context"] = "[Sample context would appear here]"
    variables["question"] = query

    system_prompt = prompts.get("system", "")
    user_prompt = prompts.get("user", "")

    try:
        rendered_user = user_prompt.format(**variables)
    except KeyError as e:
        console.print(f"[yellow]Warning: Missing variable {e} — shown as placeholder[/yellow]")
        rendered_user = user_prompt

    from rich.panel import Panel

    console.print(Panel(system_prompt, title="[bold]System Prompt[/bold]", border_style="blue"))
    console.print(Panel(rendered_user, title="[bold]User Prompt[/bold]", border_style="green"))
    console.print("\n[dim]This is a dry-run. No LLM call was made.[/dim]")
