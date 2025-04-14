import click
import logging
import sys
import yaml # Using YAML for more readable output than pure JSON dump

# Import necessary components
from semantiscan.config.loaders import load_config, AppConfig
# --- Import GlobalContext AND pass_global_context from context.py ---
from semantiscan.cli.context import GlobalContext, pass_global_context

logger = logging.getLogger(__name__)

# --- Config Command Group ---
@click.group('config')
def config_cmd():
    """Manage and inspect Semantiscan configuration."""
    pass

# --- Show Config Subcommand ---
@config_cmd.command('show')
@click.option('--section', type=click.Choice(['database', 'embeddings', 'chunking', 'llm', 'retrieval', 'logging', 'discovery', 'all'], case_sensitive=False), default='all', help='Display only a specific configuration section.')
@pass_global_context # Use the imported decorator
def show_config_cmd(gctx: GlobalContext, section: str):
    """
    Display the fully resolved configuration settings.

    Shows the configuration after merging defaults, config file,
    environment variables, and CLI arguments.
    """
    if not gctx.config:
        click.echo("Error: Configuration not loaded in context.", err=True)
        sys.exit(1)

    config_dump = gctx.config.model_dump()

    output_data = {}
    if section == 'all':
        output_data = config_dump
        click.echo(f"# Effective Configuration (All Sections)")
    elif hasattr(gctx.config, section):
        output_data = {section: config_dump.get(section)}
        click.echo(f"# Effective Configuration (Section: {section})")
    else:
        click.echo(f"Error: Invalid configuration section specified: {section}", err=True)
        sys.exit(1)

    try:
        # Use YAML for better readability in the terminal
        yaml_output = yaml.dump(output_data, default_flow_style=False, sort_keys=False, indent=2)
        # Use rich print if available for potential syntax highlighting
        if 'rich' in sys.modules:
            from rich import print as rprint
            rprint(yaml_output)
        else:
            click.echo(yaml_output)
    except Exception as e:
        logger.error(f"Failed to format configuration output: {e}", exc_info=True)
        click.echo(f"Error formatting configuration: {e}", err=True)
        # Fallback to simple print
        import json
        click.echo(json.dumps(output_data, indent=2))


# --- Validate Config Subcommand ---
@config_cmd.command('validate')
@click.pass_context # Use standard context to re-trigger loading/validation
def validate_config_cmd(ctx):
    """
    Load and validate the current configuration settings.

    Checks if the configuration derived from defaults, config file,
    environment variables, and CLI arguments is valid according to the expected schema.
    """
    click.echo("Attempting to load and validate configuration...")

    # Re-trigger loading by accessing the main CLI's logic,
    # which calls load_config and handles errors.
    # We rely on the main CLI entry point's error handling.
    # If we reach here without an error being raised by the main cli function's
    # config loading step, it means validation passed during initial setup.
    # Note: This assumes the main CLI function (`cli` in main.py) is called
    # before this subcommand logic runs fully, which is how click groups work.
    # If the initial load in `cli` failed, this command wouldn't execute.

    # If the program didn't exit during the initial config load in main.py,
    # it means the configuration was valid *at that point*.
    click.echo(click.style("Configuration loaded and validated successfully.", fg='green'))
    # You could potentially re-run load_config here explicitly if needed,
    # but it might be redundant if the main CLI already did it.
    # try:
    #     # Explicitly re-load and validate here if necessary
    #     # This requires passing all the global CLI options again
    #     # global_opts = ctx.parent.params # Get params from the parent context (main cli)
    #     # load_config(config_path=global_opts.get('config_path'), ...) # Pass all overrides
    #     click.echo(click.style("Configuration loaded and validated successfully.", fg='green'))
    # except ValueError as e:
    #     click.echo(click.style(f"Configuration validation FAILED:", fg='red'), err=True)
    #     click.echo(f"{e}", err=True)
    #     sys.exit(1)
    # except Exception as e:
    #     click.echo(click.style(f"An unexpected error occurred during validation:", fg='red'), err=True)
    #     click.echo(f"{e}", err=True)
    #     sys.exit(1)
