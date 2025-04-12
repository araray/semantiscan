
import click
import logging
import os
from typing import Optional

from semantiscan.cli.ingest_cmd import ingest_cmd
from semantiscan.cli.ask_cmd import ask_cmd
from semantiscan.config.loaders import load_config

# Basic logging setup
log_level = os.environ.get("SEMANTISCAN_LOG_LEVEL", "INFO").upper()
# Ensure log level is valid
valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
if log_level not in valid_log_levels:
    print(f"Warning: Invalid SEMANTISCAN_LOG_LEVEL '{log_level}'. Defaulting to INFO.")
    log_level = "INFO"

logging.basicConfig(level=log_level,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# Silence noisy libraries if needed
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


@click.group()
@click.option('--config', '-c', 'config_path', type=click.Path(exists=True, dir_okay=False), help='Path to the TOML configuration file.')
@click.option('--db-path', type=click.Path(), help='Override the database path specified in the config.')
@click.option('--embedding-model', help='Override the default embedding model key specified in the config.')
@click.option('--llm-provider', help='Override the default LLM provider key specified in the config.') # Added Phase 4
@click.option('--top-k', type=int, help='Override the default retrieval top_k specified in the config.') # Added Phase 4
@click.version_option(version='0.1.0', package_name='semantiscan') # Reads from pyproject.toml if available
@click.pass_context # Pass context to store shared objects like config
def cli(ctx, config_path: Optional[str], db_path: Optional[str], embedding_model: Optional[str], llm_provider: Optional[str], top_k: Optional[int]):
    """
    Semantiscan: Query your codebase using RAG.

    Use 'semantiscan ingest <dir>' to process files,
    and 'semantiscan ask <query>' to ask questions.
    """
    # Ensure context object exists
    ctx.ensure_object(dict)

    # Load configuration, applying overrides
    try:
        app_config = load_config(
            config_path=config_path,
            db_path_override=db_path,
            embedding_model_override=embedding_model,
            llm_provider_override=llm_provider, # Pass override
            top_k_override=top_k                # Pass override
        )
        # Store the loaded config in the context for subcommands to use
        ctx.obj['CONFIG'] = app_config
        logger.info("Configuration loaded successfully.")
        logger.debug(f"Database path: {app_config.database.path}")
        logger.debug(f"Using embedding model key: {app_config.embeddings.default_model}")
        logger.debug(f"Using LLM provider key: {app_config.llm.default_provider}") # Log LLM provider
        logger.debug(f"Retrieval top_k: {app_config.retrieval.top_k}") # Log top_k

    except Exception as e:
        logger.critical(f"Failed to load configuration: {e}", exc_info=True)
        click.echo(f"Error loading configuration: {e}", err=True)
        ctx.exit(1) # Exit if config fails


# Add commands to the CLI group
cli.add_command(ingest_cmd)
cli.add_command(ask_cmd) # Add ask command

if __name__ == '__main__':
    cli()
