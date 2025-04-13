import click
import logging
import os
import sys
from typing import Optional, Dict
from pathlib import Path
from datetime import datetime

# Import config loading and models
from semantiscan.config.loaders import load_config, AppConfig
from semantiscan.config.models import LoggingConfig

# --- Import the shared context object ---
from semantiscan.cli.context import GlobalContext

# Import commands AFTER context definition/import
from semantiscan.cli.ingest_cmd import ingest_cmd
from semantiscan.cli.ask_cmd import ask_cmd

# Import Rich for console logging and progress (CLI Polish - Phase 5)
try:
    from rich.logging import RichHandler
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    from rich.table import Table # For potential use in summary
    RICH_AVAILABLE = True
except ImportError:
    RichHandler = None
    Progress = None
    Table = None
    RICH_AVAILABLE = False
    # Fallback handler
    logging.basicConfig(level="INFO", format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    print("Warning: 'rich' library not found. Falling back to basic logging and progress. Run 'pip install rich'", file=sys.stderr)


# --- Use the imported GlobalContext ---
pass_global_context = click.make_pass_decorator(GlobalContext, ensure=True)

# --- Logging Setup Function (Robust Logging - Phase 5) ---
# (Logging setup function remains the same as before)
def setup_logging(log_config: LoggingConfig, verbosity: str):
    """Configures logging based on config and verbosity level."""

    # Determine console log level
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
            # Setup Rich Progress if needed and not silent (CLI Polish - Phase 5)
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

    # Silence noisy libraries (adjust levels as needed)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("chromadb.telemetry").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("ollama").setLevel(logging.WARNING)
    logging.getLogger("gitignorefile").setLevel(logging.INFO) # Allow info from gitignore lib

    # Return the progress context manager if created
    return progress_context


# --- CLI Definition ---
@click.group(context_settings=dict(help_option_names=['-h', '--help']))
@click.option('--config', '-c', 'config_path', type=click.Path(exists=True, dir_okay=False), help='Path to the TOML configuration file.')
# Verbosity Options (CLI Polish - Phase 5)
@click.option('--verbosity', type=click.Choice(['debug', 'verbose', 'normal', 'silent'], case_sensitive=False), default='normal', help='Set console output verbosity.')
# Core Overrides (Config Finalization - Phase 5)
@click.option('--db-path', type=click.Path(), help='Override database path.')
@click.option('--embedding-model', help='Override default embedding model key.')
@click.option('--llm-provider', help='Override default LLM provider key.')
@click.option('--top-k', type=int, help='Override retrieval top_k.')
@click.option('--hybrid-search/--no-hybrid-search', default=None, help='Enable/disable hybrid search (overrides config).')
# Logging File Overrides (Config Finalization - Phase 5)
@click.option('--log-dir', type=click.Path(), help='Override log directory.')
@click.option('--log-filename', help='Override log filename template.')
@click.option('--log-level-file', type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'], case_sensitive=False), help='Override file logging level.')
@click.option('--log-format', help='Override log format string for file.')
@click.option('--no-log-file', is_flag=True, default=None, help='Disable logging to file.')
# Gitignore Option (Phase 5)
@click.option('--use-gitignore/--no-gitignore', 'use_gitignore_flag', default=None, help='Explicitly enable/disable .gitignore processing.')
@click.version_option(version='0.5.0', package_name='semantiscan') # Update version for Phase 5
@pass_global_context # Use the custom context object
def cli(gctx: GlobalContext, config_path: Optional[str], verbosity: str, db_path: Optional[str], embedding_model: Optional[str], llm_provider: Optional[str], top_k: Optional[int], hybrid_search: Optional[bool], log_dir: Optional[str], log_filename: Optional[str], log_level_file: Optional[str], log_format: Optional[str], no_log_file: Optional[bool], use_gitignore_flag: Optional[bool]):
    """
    Semantiscan: Query your codebase using RAG.

    Use 'ingest <dir>' to process files, and 'ask <query>' to ask questions.
    Control output with --verbosity [debug|verbose|normal|silent].
    Configure file logging via config or --log-* options.
    Enable/disable hybrid search and gitignore processing.
    """
    gctx.verbosity = verbosity # Store verbosity for subcommands if needed

    # Load configuration, applying all overrides (Config Finalization - Phase 5)
    try:
        app_config = load_config(
            config_path=config_path,
            # Core overrides
            db_path_override=db_path,
            embedding_model_override=embedding_model,
            llm_provider_override=llm_provider,
            top_k_override=top_k,
            hybrid_search_override=hybrid_search,
            # Logging overrides
            log_dir_override=log_dir,
            log_filename_override=log_filename,
            log_level_file_override=log_level_file,
            log_format_override=log_format,
            log_file_enabled_override=False if no_log_file else None, # Disable if flag is set
            # Gitignore override
            use_gitignore_override=use_gitignore_flag
        )
        gctx.config = app_config # Store config in global context

    except Exception as e:
        # Use basic logging/print before full setup if config fails
        logging.critical(f"Failed to load configuration: {e}", exc_info=True)
        print(f"CRITICAL ERROR loading configuration: {e}", file=sys.stderr)
        print("Please check your config file path, syntax, and environment variables.", file=sys.stderr)
        sys.exit(1) # Exit if config fails

    # Setup logging system based *after* config is loaded (Robust Logging - Phase 5)
    try:
        progress_context = setup_logging(app_config.logging, verbosity)
        gctx.progress = progress_context # Store progress context manager
        logger = logging.getLogger(__name__) # Get logger after setup
        logger.info("Logging initialized.")
        # Log key config settings at INFO level for easier debugging
        logger.info(f"Database Path: {app_config.database.path}")
        logger.info(f"Collection Name: {app_config.database.collection_name}")
        logger.info(f"Embedding Model: {app_config.embeddings.default_model}")
        logger.info(f"LLM Provider: {app_config.llm.default_provider}")
        logger.info(f"Retrieval Top K: {app_config.retrieval.top_k}")
        logger.info(f"Hybrid Search Enabled: {app_config.retrieval.enable_hybrid_search}")
        logger.info(f"Use Gitignore: {app_config.discovery.use_gitignore}")
        # Log full config only in debug
        logger.debug(f"Loaded AppConfig: {app_config.model_dump_json(indent=2)}")
    except Exception as e:
        print(f"CRITICAL ERROR setting up logging: {e}", file=sys.stderr)
        # Continue without advanced logging if setup fails? Or exit? Exiting is safer.
        sys.exit(1)

    logger.info("Semantiscan CLI started.")
    logger.debug(f"Verbosity level set to: {verbosity}")


# Add commands to the CLI group
cli.add_command(ingest_cmd)
cli.add_command(ask_cmd)

if __name__ == '__main__':
    # Wrap the CLI execution in a try/except block for uncaught exceptions
    # (Error Handling - Phase 5)
    try:
        cli()
    except Exception as main_e:
        # Log the exception if logging was initialized, otherwise print basic error
        try:
            logger = logging.getLogger(__name__)
            logger.critical(f"Unhandled exception occurred: {main_e}", exc_info=True)
        except Exception: # If logging itself fails
                print(f"FATAL UNHANDLED ERROR: {main_e}", file=sys.stderr)
        # Optionally print a user-friendly message regardless of logging state
        print("\nAn unexpected error occurred. Please check the logs for more details.", file=sys.stderr)
        sys.exit(1) # Ensure non-zero exit code on unhandled error
