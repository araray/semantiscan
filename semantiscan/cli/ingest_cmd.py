import click
import logging
import sys # Import sys for stderr

# Import pipeline and config loading
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.config.models import AppConfig
# Import the context object definition if needed for type hinting (optional but good practice)
# from semantiscan.cli.main import GlobalContext

logger = logging.getLogger(__name__)

@click.command('ingest')
@click.argument('directory_path', type=click.Path(exists=True, file_okay=False, dir_okay=True, readable=True, resolve_path=True))
@click.pass_context # Pass context to access shared config object
def ingest_cmd(ctx, directory_path: str):
    """
    Ingests files from a directory into the vector database.

    Recursively scans the DIRECTORY_PATH, chunks supported files,
    generates embeddings, and stores them.
    """
    # Access the config object from the GlobalContext stored in ctx.obj
    if not hasattr(ctx.obj, 'config') or ctx.obj.config is None:
         click.echo("Error: Configuration not found in context.", err=True)
         ctx.exit(1)
    config: AppConfig = ctx.obj.config

    # Get progress context if available
    progress = ctx.obj.progress if hasattr(ctx.obj, 'progress') else None
    verbosity = ctx.obj.verbosity if hasattr(ctx.obj, 'verbosity') else 'normal'

    if verbosity != 'silent':
        click.echo(f"Starting ingestion for directory: {directory_path}")

    ingest_task_id = None # Keep track if needed, though 'with' handles overall start/stop

    try:
        # Initialize pipeline outside the 'with' block
        # Pass the progress context to the pipeline so it can add its own tasks
        pipeline = IngestionPipeline(config, progress_context=progress)

        if progress:
             # --- FIX: Use progress as context manager ---
             with progress:
                 # Add an overall task if desired, or let the pipeline manage sub-tasks
                 # ingest_task_id = progress.add_task("[cyan]Ingesting files...", total=None) # Optional overall task

                 # Run the pipeline *inside* the context manager
                 # The pipeline will use the passed 'progress' object to add/track its own tasks
                 pipeline.run(directory_path)

                 # Optional: Stop the overall task if you added one
                 # if ingest_task_id is not None:
                 #    progress.stop_task(ingest_task_id)
                 #    progress.update(ingest_task_id, completed=True, visible=False)
             # --- End FIX ---
        else:
             # Run without progress bar management here
             # The pipeline internally checks if progress_context is None
             pipeline.run(directory_path)

        # Summary is printed by the pipeline itself
        if verbosity != 'silent':
            # The final "Ingestion process finished." message might be redundant
            # if the summary table is printed by the pipeline. Consider removing one.
            # click.echo("Ingestion process finished.")
            pass # Summary is handled by pipeline

    except Exception as e:
        logger.critical(f"Ingestion pipeline failed: {e}", exc_info=True)
        # Ensure error message is printed even if progress bar was active
        print(f"\nError during ingestion: {e}", file=sys.stderr)
        ctx.exit(1) # Exit with error code
    # 'finally' block is no longer needed for stopping progress if 'with' is used
