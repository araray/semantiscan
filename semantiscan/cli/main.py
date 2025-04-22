# semantiscan/cli/main.py

import click
import logging
import os
import sys
from typing import Optional, Dict, Tuple, Literal # Added Literal
from pathlib import Path
from datetime import datetime

# Import config loading and models
from semantiscan.config.loaders import load_config, AppConfig
from semantiscan.config.models import LoggingConfig

# Import GlobalContext AND pass_global_context
from semantiscan.cli.context import GlobalContext, pass_global_context

# Import commands
from semantiscan.cli.ingest_cmd import ingest_cmd
from semantiscan.cli.ask_cmd import ask_cmd
from semantiscan.cli.config_cmd import config_cmd
from semantiscan.cli import prompt_cmd

# Import Rich (unchanged)
try:
    from rich.logging import RichHandler
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    RICH_AVAILABLE = True
except ImportError:
    RichHandler = None
    Progress = None
    RICH_AVAILABLE = False
    logging.basicConfig(level="INFO", format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    print("Warning: 'rich' library not found. Falling back to basic logging and progress. Run 'pip install rich'", file=sys.stderr)

# setup_logging function (unchanged)
def setup_logging(log_config: LoggingConfig, verbosity: str):
    """Configures logging based on config and verbosity level."""
    if verbosity == "silent":
        console_level = logging.CRITICAL + 10 # Effectively disable console logging
        show_progress = False
    elif verbosity == "debug":
        console_level = logging.DEBUG
        show_progress = True
    elif verbosity == "verbose": # Treat verbose same as debug for logging detail
        console_level = logging.DEBUG
        show_progress = True
    else: # normal (default)
        console_level = logging.INFO
        show_progress = True

    log_handlers = []
    progress_context = None

    # Console Handler (using Rich if available)
    if console_level <= logging.CRITICAL: # Add console handler unless silent
        if RichHandler:
            console_handler = RichHandler(
                level=console_level,
                show_time=True,
                show_level=True,
                show_path=(console_level == logging.DEBUG), # Show path only in debug
                markup=True, # Enable rich markup in logs
                rich_tracebacks=True # Nicer tracebacks
            )
            log_handlers.append(console_handler)
            # Setup Rich Progress if needed and not silent
            if show_progress and Progress:
                    progress_context = Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TimeElapsedColumn(),
                    transient=True # Clear progress bar on exit
                    )
        else:
            # Basic console handler if Rich is not available
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(console_level)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s') # Basic format
            console_handler.setFormatter(formatter)
            log_handlers.append(console_handler)
            # No rich progress context

    # File Handler (if enabled)
    if log_config.log_file_enabled:
        try:
            log_dir = Path(log_config.log_directory)
            log_dir.mkdir(parents=True, exist_ok=True)

            # Format timestamp for filename
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S") # Default format if template is bad
            try:
                # Attempt to use the template format
                log_filename = log_config.log_filename_template.format(timestamp=datetime.now())
            except Exception as fmt_e:
                    logging.warning(f"Invalid log filename template '{log_config.log_filename_template}'. Using default format. Error: {fmt_e}")
                    log_filename = f"semantiscan_run_{timestamp_str}.log"

            log_filepath = log_dir / log_filename

            file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
            file_handler.setLevel(log_config.log_level_file) # Use level from config
            file_formatter = logging.Formatter(log_config.log_format) # Use format from config
            file_handler.setFormatter(file_formatter)
            log_handlers.append(file_handler)
            # Inform user via stderr (visible even if console logging is INFO/WARN)
            print(f"Logging detailed output to: {log_filepath} (Level: {log_config.log_level_file})", file=sys.stderr)

        except Exception as e:
            # Use basic logging as full setup might not be complete
            logging.error(f"Failed to configure file logging: {e}", exc_info=False) # Avoid traceback loop if logging itself fails
            print(f"Error: Could not set up log file at '{log_config.log_directory}'. Check permissions and configuration. File logging disabled.", file=sys.stderr)

    # Configure root logger
    root_logger = logging.getLogger()
    # Remove existing handlers to prevent duplicates if run multiple times (e.g., testing)
    if root_logger.hasHandlers():
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)
                handler.close() # Ensure handlers are closed

    # Set overall level to lowest level needed by any handler
    min_level = min([h.level for h in log_handlers] + [logging.CRITICAL]) if log_handlers else logging.WARNING
    root_logger.setLevel(min_level)

    for handler in log_handlers:
        root_logger.addHandler(handler)

    # Silence noisy libraries (unchanged)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("chromadb.telemetry").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("ollama").setLevel(logging.WARNING)
    logging.getLogger("gitignorefile").setLevel(logging.INFO)
    logging.getLogger("yaml").setLevel(logging.WARNING)
    logging.getLogger("sqlite3").setLevel(logging.WARNING)
    logging.getLogger("tiktoken").setLevel(logging.WARNING)

    # Return the progress context manager if created
    return progress_context


# --- CLI Definition (main group) ---
@click.group(context_settings=dict(help_option_names=['-h', '--help']))
@click.option('--config', '-c', 'config_path', type=click.Path(exists=True, dir_okay=False), help='Path to the TOML configuration file.')
@click.option('--verbosity', type=click.Choice(['debug', 'verbose', 'normal', 'silent'], case_sensitive=False), default='normal', help='Set console output verbosity.')
# Core Overrides
@click.option('--db-path', type=click.Path(), help='Override vector database path.')
@click.option('--db-collection-name', type=str, help='Override vector database collection name.')
@click.option('--embedding-model', help='Override default embedding model key.')
@click.option('--llm-provider', help='Override default LLM provider key.')
@click.option('--prompt-template-path', type=click.Path(exists=True, dir_okay=False, readable=True), help='Override path to the prompt template file.')
# Metadata Store Overrides
@click.option('--metadata-store-enable/--no-metadata-store-enable', 'metadata_store_enable_flag', default=None, help='Enable/disable external metadata store.')
@click.option('--metadata-store-path', type=click.Path(), help='Override external metadata store path (SQLite).')
@click.option('--metadata-store-table-name', type=str, help='Override external metadata store table name.')
@click.option('--metadata-log-table-name', type=str, help='Override metadata ingestion log table name.')
@click.option('--metadata-file-history-table-name', type=str, help='Override metadata file history table name.') # New override
# Retrieval Overrides
@click.option('--top-k', type=int, help='Override retrieval top_k.')
@click.option('--hybrid-search/--no-hybrid-search', 'hybrid_search_flag', default=None, help='Enable/disable hybrid search.')
@click.option('--enrich-metadata/--no-enrich-metadata', 'enrich_metadata_flag', default=None, help='Enable/disable context enrichment with external metadata.')
@click.option('--bm25-k1', type=float, help='Override BM25 k1 parameter.')
@click.option('--bm25-b', type=float, help='Override BM25 b parameter.')
# Query/Output Overrides
@click.option('--rewrite-query/--no-rewrite-query', 'rewrite_query_flag', default=None, help='Enable/disable LLM query rewriting for the ask command.')
@click.option('--show-sources/--no-show-sources', 'show_sources_flag', default=None, help='Show/hide the Sources Used section in text output.')
# Logging File Overrides
@click.option('--log-dir', type=click.Path(), help='Override log directory.')
@click.option('--log-filename', help='Override log filename template.')
@click.option('--log-level-file', type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'], case_sensitive=False), help='Override file logging level.')
@click.option('--log-format', help='Override log format string for file.')
@click.option('--no-log-file', is_flag=True, default=None, help='Disable logging to file.')
# Discovery Override
@click.option('--use-gitignore/--no-gitignore', 'use_gitignore_flag', default=None, help='Explicitly enable/disable .gitignore processing.')
# --- Git Ingestion Overrides ---
@click.option(
    '--ingestion-mode',
    type=click.Choice(['snapshot', 'historical', 'historical_delta', 'incremental'], case_sensitive=False), # Added 'historical_delta'
    default=None,
    help="Override default Git ingestion mode."
)
@click.option(
    '--historical-start-ref',
    type=str,
    default=None,
    help="Override default starting reference for historical ingestion."
)
# --- New Override ---
@click.option(
    '--embedding-workers',
    type=click.IntRange(min=1), # Ensure at least 1 worker
    default=None,
    help="Override number of parallel embedding workers."
)
# --- End New Override ---
@click.version_option(package_name='semantiscan')
@pass_global_context
def cli(
    gctx: GlobalContext,
    config_path: Optional[str],
    verbosity: str,
    db_path: Optional[str],
    db_collection_name: Optional[str],
    embedding_model: Optional[str],
    llm_provider: Optional[str],
    prompt_template_path: Optional[str],
    metadata_store_enable_flag: Optional[bool],
    metadata_store_path: Optional[str],
    metadata_store_table_name: Optional[str],
    metadata_log_table_name: Optional[str],
    metadata_file_history_table_name: Optional[str], # Added parameter
    top_k: Optional[int],
    hybrid_search_flag: Optional[bool],
    enrich_metadata_flag: Optional[bool],
    bm25_k1: Optional[float],
    bm25_b: Optional[float],
    rewrite_query_flag: Optional[bool],
    show_sources_flag: Optional[bool],
    log_dir: Optional[str],
    log_filename: Optional[str],
    log_level_file: Optional[str],
    log_format: Optional[str],
    no_log_file: Optional[bool],
    use_gitignore_flag: Optional[bool],
    # --- Git Ingestion Override Parameters ---
    ingestion_mode: Optional[Literal['snapshot', 'historical', 'historical_delta', 'incremental']], # Updated Literal
    historical_start_ref: Optional[str],
    embedding_workers: Optional[int] # Added parameter
    # --- End Git Ingestion Override Parameters ---
):
    """
    Semantiscan: Query your Git codebase using RAG with history awareness.

    Use 'ingest --repo-name <name> <path>' to process repositories,
    'ask <query>' to ask questions, 'config' to inspect settings,
    and 'prompt' to manage prompt templates.
    Supports parallel processing and delta ingestion modes.
    """
    gctx.verbosity = verbosity

    # Load configuration, applying all overrides
    try:
        # Pass all overrides to the loader
        app_config, loaded_path = load_config(
            config_path=config_path,
            db_path_override=db_path,
            db_collection_name_override=db_collection_name,
            metadata_store_enable_override=metadata_store_enable_flag,
            metadata_store_path_override=metadata_store_path,
            metadata_store_table_name_override=metadata_store_table_name,
            metadata_store_log_table_name_override=metadata_log_table_name,
            metadata_store_file_history_table_name_override=metadata_file_history_table_name, # Pass override
            embedding_model_override=embedding_model,
            llm_provider_override=llm_provider,
            prompt_template_path_override=prompt_template_path,
            top_k_override=top_k,
            hybrid_search_override=hybrid_search_flag,
            enrich_metadata_override=enrich_metadata_flag,
            bm25_k1_override=bm25_k1,
            bm25_b_override=bm25_b,
            rewrite_query_override=rewrite_query_flag,
            show_sources_override=show_sources_flag,
            log_dir_override=log_dir,
            log_filename_override=log_filename,
            log_level_file_override=log_level_file,
            log_format_override=log_format,
            log_file_enabled_override=False if no_log_file else None,
            use_gitignore_override=use_gitignore_flag,
            # --- Pass Git Ingestion Overrides ---
            ingestion_mode_override=ingestion_mode,
            historical_start_ref_override=historical_start_ref,
            embedding_workers_override=embedding_workers # Pass override
            # --- End Pass Git Ingestion Overrides ---
        )
        gctx.config = app_config
        gctx.config_file_path = loaded_path

    except ValueError as e:
        print(f"CRITICAL ERROR loading configuration: {e}", file=sys.stderr)
        print("Please check your settings and try again.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        # Use basic logging if setup failed, otherwise use logger
        try:
            logger = logging.getLogger(__name__)
            if logger.hasHandlers():
                 logger.critical(f"Unexpected error loading configuration: {e}", exc_info=True)
            else:
                 print(f"CRITICAL UNEXPECTED ERROR loading configuration (logging unavailable): {e}", file=sys.stderr)
        except Exception:
             print(f"CRITICAL UNEXPECTED ERROR loading configuration (logging failed): {e}", file=sys.stderr)
        sys.exit(1)


    # Setup logging system
    try:
        progress_context = setup_logging(app_config.logging, verbosity)
        gctx.progress = progress_context
        logger = logging.getLogger(__name__) # Get logger after setup
        logger.info("Logging initialized.")
        if gctx.config_file_path:
            logger.info(f"Using configuration file: {gctx.config_file_path}")
        else:
            logger.info("No configuration file loaded.")
    except Exception as e:
        print(f"CRITICAL ERROR setting up logging: {e}", file=sys.stderr)
        sys.exit(1)

    logger.info("Semantiscan CLI started.")


# Add commands to the CLI group
cli.add_command(ingest_cmd)
cli.add_command(ask_cmd)
cli.add_command(config_cmd)
cli.add_command(prompt_cmd.prompt_group)


if __name__ == '__main__':
    # Main execution block (unchanged)
    try:
        cli()
    except Exception as main_e:
        try:
            logger = logging.getLogger(__name__)
            if logger.hasHandlers():
                 logger.critical(f"Unhandled exception occurred at CLI level: {main_e}", exc_info=True)
            else:
                 print(f"FATAL UNHANDLED ERROR (logging unavailable): {main_e}", file=sys.stderr)
        except Exception:
                print(f"FATAL UNHANDLED ERROR (logging failed): {main_e}", file=sys.stderr)
        print("\nAn unexpected error occurred. Please check the logs for more details.", file=sys.stderr)
        sys.exit(1)
