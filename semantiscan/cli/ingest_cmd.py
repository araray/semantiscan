import click
import logging
import sys # Import sys for stderr
from typing import Optional

# Import pipeline and config loading
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.config.models import AppConfig
# --- Import GlobalContext from the new location ---
from semantiscan.cli.context import GlobalContext

logger = logging.getLogger(__name__)

@click.command('ingest')
@click.argument('directory_path', type=click.Path(exists=True, file_okay=False, dir_okay=True, readable=True, resolve_path=True))
# Add option to override gitignore for this specific ingest run
@click.option('--use-gitignore/--no-gitignore', 'use_gitignore_override', default=None, help='Enable/disable .gitignore processing for this ingest.')
@click.pass_context # Pass context to access shared config object
def ingest_cmd(ctx, directory_path: str, use_gitignore_override: Optional[bool]):
    """
    Ingests files from a directory into the vector database.

    Recursively scans the DIRECTORY_PATH, chunks supported files,
    generates embeddings, and stores them. Respects .gitignore rules by default.
    """
    # Access the config object from the GlobalContext stored in ctx.obj
    # --- Use the imported GlobalContext for type check ---
    if not hasattr(ctx.obj, 'config') or not isinstance(ctx.obj.config, AppConfig):
            click.echo("Error: Configuration not found in context.", err=True)
            ctx.exit(1)
    config: AppConfig = ctx.obj.config

    # Access progress context if available (CLI Polish - Phase 5)
    progress = ctx.obj.progress if hasattr(ctx.obj, 'progress') else None
    verbosity = ctx.obj.verbosity if hasattr(ctx.obj, 'verbosity') else 'normal'

    if verbosity != 'silent':
        click.echo(f"Starting ingestion for directory: {directory_path}")

    # Apply CLI overrides for this specific ingest run
    ingest_config = config.model_copy(deep=True) # Create a copy
    if use_gitignore_override is not None:
        logger.info(f"Overriding use_gitignore setting with CLI value: {use_gitignore_override}")
        ingest_config.discovery.use_gitignore = use_gitignore_override

    ingest_task_id = None # Keep track if needed, though 'with' handles overall start/stop

    try:
        # Initialize pipeline with potentially modified config
        # Pass the progress context to the pipeline so it can add its own tasks
        pipeline = IngestionPipeline(ingest_config, progress_context=progress)

        if progress:
                # Use progress as context manager (CLI Polish - Phase 5)
                with progress:
                    # Let the pipeline manage its own sub-tasks (chunking, embedding, storing)
                    pipeline.run(directory_path)
        else:
                # Run without progress bar management here
                # The pipeline internally checks if progress_context is None
                pipeline.run(directory_path)

        # Summary is printed by the pipeline itself
        if verbosity != 'silent':
            # The final "Ingestion process finished." message might be redundant
            # if the summary table is printed by the pipeline.
            # click.echo("Ingestion process finished.") # Keep it simple
            pass # Summary is handled by pipeline

    except Exception as e:
        # Catch unexpected errors in the command itself (Robust Error Handling - Phase 5)
        logger.critical(f"Ingestion command failed unexpectedly: {e}", exc_info=True)
        # Ensure error message is printed even if progress bar was active
        print(f"\nError: An unexpected error occurred during ingestion: {e}", file=sys.stderr)
        print("Please check the logs for more details.", file=sys.stderr)
        ctx.exit(1) # Exit with error code
