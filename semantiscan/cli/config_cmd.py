import click
import logging
import sys
import yaml # Using YAML for more readable output

# Import AppConfig directly
from semantiscan.config.models import AppConfig
# Import GlobalContext and pass_global_context
from semantiscan.cli.context import GlobalContext, pass_global_context

# Import Rich for cleaner printing if available
try:
    from rich import print as rprint
    RICH_AVAILABLE = True
except ImportError:
    rprint = None # Define as None if not available
    RICH_AVAILABLE = False


logger = logging.getLogger(__name__)

# Dynamically get section choices (implementation unchanged)
try:
    SECTION_CHOICES = list(AppConfig.model_fields.keys()) + ['all']
except AttributeError:
    try:
        SECTION_CHOICES = list(AppConfig.__fields__.keys()) + ['all']
    except AttributeError:
        logger.error("Could not dynamically determine config sections. Using hardcoded list.")
        SECTION_CHOICES = ['database', 'metadata_store', 'embeddings', 'chunking', 'ingestion', 'llm', 'retrieval', 'logging', 'discovery', 'all']

# --- Config Command Group ---
@click.group('config')
def config_cmd():
    """Manage and inspect Semantiscan configuration."""
    pass

# --- Show Config Subcommand ---
@config_cmd.command('show')
@click.option(
    '--section',
    type=click.Choice(SECTION_CHOICES, case_sensitive=False),
    default='all',
    help='Display only a specific configuration section.'
)
@pass_global_context
def show_config_cmd(gctx: GlobalContext, section: str):
    """
    Display the fully resolved configuration settings.

    Shows the configuration after merging defaults, config file,
    environment variables, and CLI arguments.
    """
    if not gctx.config:
        click.echo("Error: Configuration not loaded in context.", err=True)
        sys.exit(1)

    try:
        config_dump = gctx.config.model_dump()
    except AttributeError:
        config_dump = gctx.config.dict()


    output_data = {}
    if section == 'all':
        output_data = config_dump
        # Use simple echo for the title, let rich/echo handle content formatting
        click.echo(f"# Effective Configuration (All Sections)")
    elif hasattr(gctx.config, section):
        output_data = {section: config_dump.get(section)}
        click.echo(f"# Effective Configuration (Section: {section})")
    else:
        click.echo(f"Error: Invalid configuration section specified: {section}", err=True)
        sys.exit(1)

    try:
        # Use YAML for structure
        yaml_output = yaml.dump(output_data, default_flow_style=False, sort_keys=False, indent=2)

        # --- Simplified Printing Logic ---
        # Print a separator line
        click.echo("-" * 40)
        # Use rich.print if available, otherwise fallback to click.echo
        if rprint:
            rprint(yaml_output)
        else:
            click.echo(yaml_output)
        click.echo("-" * 40)
        # --- End Simplified Printing Logic ---

    except Exception as e:
        logger.error(f"Failed to format or print configuration output: {e}", exc_info=True)
        click.echo(f"Error formatting/printing configuration: {e}", err=True)
        # Fallback to simple JSON print
        import json
        click.echo(json.dumps(output_data, indent=2))


# --- Validate Config Subcommand --- (Unchanged)
@config_cmd.command('validate')
@click.pass_context
def validate_config_cmd(ctx):
    """
    Load and validate the current configuration settings.

    Checks if the configuration derived from defaults, config file,
    environment variables, and CLI arguments is valid according to the expected schema.
    """
    click.echo("Attempting to load and validate configuration...")
    # Validation happens implicitly when the main `cli` function calls `load_config`.
    # If we reach this point without an exit, it means validation passed.
    click.echo(click.style("Configuration loaded and validated successfully.", fg='green'))
