import click
import logging
import sys
import os
import re # Import regex for placeholder finding
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Set
from datetime import datetime
import platform
import getpass

# Import GlobalContext and pass_global_context
from semantiscan.cli.context import GlobalContext, pass_global_context

logger = logging.getLogger(__name__)

# --- Constants ---
DEFAULT_TEMPLATE_DIRS = [
    Path("./prompts"), # Relative to CWD
    Path.home() / ".config" / "semantiscan" / "prompts" # User config dir
    # Add system-wide dir later if needed? e.g., /etc/semantiscan/prompts
]
TEMPLATE_SUFFIX = ".tmpl"
PLACEHOLDER_PATTERN = re.compile(r"\{([a-zA-Z0-9_]+)\}") # Regex to find {placeholders}

# --- Built-in Placeholders Definition ---
# This dictionary defines the placeholders automatically available in prompts.
# The values will be dynamically generated when the prompt is rendered.
BUILTIN_PLACEHOLDERS: Dict[str, str] = {
    "current_date": "The current date (YYYY-MM-DD).",
    "current_time": "The current time (HH:MM:SS).",
    "current_datetime_iso": "The current date and time in ISO 8601 format.",
    "username": "The username of the user running the command.",
    "hostname": "The hostname of the machine running the command.",
    "cwd": "The current working directory where the command was run.",
    "repo_name": "The name of the repository being queried (if applicable, from --repo-name).",
    "git_ref": "The Git reference (branch, tag, commit) being queried (if applicable).",
    "query_original": "The original query string provided by the user.",
    "query_rewritten": "The query string after potential LLM rewriting (same as original if rewrite disabled/failed).",
    # --- Internal placeholders (should not be listed as 'built-in' to user, but known) ---
    # "context": "Internal placeholder: The retrieved context chunks.",
    # "question": "Internal placeholder: The final question sent to the LLM (usually same as query_rewritten).",
}
# --- Set of all known placeholders for validation ---
KNOWN_PLACEHOLDERS: Set[str] = set(BUILTIN_PLACEHOLDERS.keys()) | {"context", "question"}


# --- Helper Functions ---
def find_prompt_templates() -> List[Tuple[Path, str]]:
    """Scans predefined directories for prompt template files."""
    templates = []
    seen_files = set()

    for dir_path in DEFAULT_TEMPLATE_DIRS:
        resolved_dir = dir_path.resolve()
        if resolved_dir.is_dir():
            try:
                logger.debug(f"Scanning for templates in: {resolved_dir}")
                for item in resolved_dir.iterdir():
                    if item.is_file() and item.suffix.lower() == TEMPLATE_SUFFIX:
                        # Check if we've seen this exact file path before (handles symlinks etc.)
                        if item not in seen_files:
                            templates.append((item, str(dir_path))) # Store path and origin dir string
                            seen_files.add(item)
                        else:
                             logger.debug(f"Skipping already seen template file: {item}")

            except OSError as e:
                logger.warning(f"Could not scan directory {resolved_dir} for templates: {e}")
        else:
             logger.debug(f"Template directory does not exist or is not a directory: {resolved_dir}")

    return templates

def get_builtin_placeholder_values(
    repo_name: Optional[str] = None,
    git_ref: Optional[str] = None,
    query_original: Optional[str] = None,
    query_rewritten: Optional[str] = None
    ) -> Dict[str, str]:
    """Generates the current values for built-in placeholders."""
    now = datetime.now()
    values = {
        "current_date": now.strftime("%Y-%m-%d"),
        "current_time": now.strftime("%H:%M:%S"),
        "current_datetime_iso": now.isoformat(),
        "username": getpass.getuser(),
        "hostname": platform.node(),
        "cwd": os.getcwd(),
        "repo_name": repo_name or "[Not Applicable]",
        "git_ref": git_ref or "[Not Applicable]",
        "query_original": query_original or "",
        "query_rewritten": query_rewritten or query_original or "",
        # Internal placeholders {context} and {question} are handled separately
    }
    return values


# --- Prompt Command Group ---
@click.group('prompt')
def prompt_group():
    """Manage and inspect prompt templates."""
    pass

# --- List Templates Subcommand ---
@prompt_group.command('list')
@pass_global_context
def list_templates_cmd(gctx: GlobalContext):
    """List available prompt templates found in standard locations."""
    click.echo("Searching for prompt templates (.tmpl) in:")
    for dir_path in DEFAULT_TEMPLATE_DIRS:
        click.echo(f"- {dir_path}")
    click.echo("")

    found_templates = find_prompt_templates()

    if not found_templates:
        click.echo("No prompt templates found in the standard locations.")
        return

    click.echo("Found Prompt Templates:")
    # Sort by origin directory then filename for consistent output
    found_templates.sort(key=lambda x: (x[1], x[0].name))
    for template_path, origin_dir in found_templates:
        click.echo(f"- {template_path.name:<30} (Found in: {origin_dir})")

# --- List Placeholders Subcommand ---
@prompt_group.command('placeholders')
@pass_global_context
def list_placeholders_cmd(gctx: GlobalContext):
    """Show available built-in placeholders for prompt templates."""
    click.echo("Available Built-in Placeholders for Prompt Templates:")
    click.echo("-" * 60)
    # Use BUILTIN_PLACEHOLDERS for display (excludes context/question)
    for name, description in BUILTIN_PLACEHOLDERS.items():
        placeholder_str = f"{{{name}}}" # Construct "{name}" string
        click.echo(f"- {placeholder_str:<25} : {description}") # Apply padding to the string
    click.echo("-" * 60)
    click.echo("\nEssential Placeholders (must be included):")
    click.echo("  - {context:<25} : The retrieved context chunks.")
    click.echo("  - {question:<25} : The final question for the LLM.")
    click.echo("-" * 60)
    click.echo("\nNote: Values for built-in placeholders are filled automatically during the 'ask' command.")
    click.echo("You can define custom placeholders (e.g., {my_custom_var}) in your template")
    click.echo("and provide values during 'ask' using:")
    click.echo("  --set <key=value>")
    click.echo("  --values-file <path/to/values.toml_or_json>")


# --- Validate Template Subcommand ---
@prompt_group.command('validate')
@click.argument('template_path', type=click.Path(exists=True, dir_okay=False, readable=True))
@pass_global_context
def validate_template_cmd(gctx: GlobalContext, template_path: str):
    """
    Validate the structure and placeholders of a prompt template file.

    Checks for mandatory placeholders ({context}, {question}) and identifies
    any unknown custom placeholders that would require values via --set or --values-file.
    """
    template_file = Path(template_path)
    click.echo(f"Validating template file: {template_file}")

    try:
        content = template_file.read_text(encoding='utf-8')
    except Exception as e:
        click.echo(click.style(f"Error reading template file: {e}", fg='red'), err=True)
        sys.exit(1)

    errors_found = False
    warnings_found = False

    # 1. Check for mandatory placeholders
    if "{context}" not in content:
        click.echo(click.style("Error: Mandatory placeholder '{context}' is missing.", fg='red'))
        errors_found = True
    if "{question}" not in content:
        click.echo(click.style("Error: Mandatory placeholder '{question}' is missing.", fg='red'))
        errors_found = True

    # 2. Find all placeholders and check for unknowns
    found_placeholders = set(PLACEHOLDER_PATTERN.findall(content))
    unknown_placeholders = found_placeholders - KNOWN_PLACEHOLDERS

    if unknown_placeholders:
        warnings_found = True
        click.echo(click.style("Warning: Found unknown (custom) placeholders:", fg='yellow'))
        for placeholder in sorted(list(unknown_placeholders)):
            click.echo(click.style(f"  - {{{placeholder}}}", fg='yellow'))
        click.echo(click.style("  These will require values provided via --set or --values-file during 'ask'.", fg='yellow'))

    # 3. Report summary
    click.echo("-" * 60)
    if errors_found:
        click.echo(click.style("Validation Failed: Mandatory placeholders missing.", fg='red'))
        sys.exit(1)
    elif warnings_found:
        click.echo(click.style("Validation Passed with Warnings: Custom placeholders identified.", fg='yellow'))
    else:
        click.echo(click.style("Validation Passed: Template contains required placeholders and only known placeholders.", fg='green'))

# Add the subcommands to the group
prompt_group.add_command(list_templates_cmd)
prompt_group.add_command(list_placeholders_cmd)
prompt_group.add_command(validate_template_cmd) # Add the new command
