import click
import logging
import os
from typing import Optional

from .ingest_cmd import ingest_cmd
# Import ask_cmd in Phase 4
# from .ask_cmd import ask_cmd

# Import config loading
from ..config.loaders import load_config

# Basic logging setup
log_level = os.environ.get("SEMANTISCAN_LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=log_level,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@click.group()
@click.option('--config', '-c', 'config_path', type=click.Path(exists=True, dir_okay=False), help='Path to the TOML configuration file.')
@click.option('--db-path', type=click.Path(), help='Override the database path specified in the config.')
@click.option('--embedding-model', help='Override the default embedding model key specified in the config.')
# Add --llm-provider override in Phase 4
@click.version_option(version='0.1.0', package_name='semantiscan') # Reads from pyproject.toml if available
@click.pass_context # Pass context to store shared objects like config
def cli(ctx, config_path: Optional[str], db_path: Optional[str], embedding_model: Optional[str]):
    """
    Semantiscan: Query your codebase using RAG.

    Use 'semantiscan ingest <dir>' to process files,
    and 'semantiscan ask <query>' to ask questions (Phase 4+).
    """
    # Ensure context object exists
    ctx.ensure_object(dict)

    # Load configuration, applying overrides
    try:
        app_config = load_config(
            config_path=config_path,
            db_path_override=db_path,
            embedding_model_override=embedding_model
        )
        # Store the loaded config in the context for subcommands to use
        ctx.obj['CONFIG'] = app_config
        logger.info("Configuration loaded successfully.")
        # Optionally log parts of the config (be careful with sensitive info)
        logger.debug(f"Database path: {app_config.database.path}")
        logger.debug(f"Using embedding model key: {app_config.embeddings.default_model}")

    except Exception as e:
        logger.critical(f"Failed to load configuration: {e}", exc_info=True)
        click.echo(f"Error loading configuration: {e}", err=True)
        ctx.exit(1) # Exit if config fails


# Add commands to the CLI group
cli.add_command(ingest_cmd)
# cli.add_command(ask_cmd) # Add in Phase 4

if __name__ == '__main__':
    cli()
