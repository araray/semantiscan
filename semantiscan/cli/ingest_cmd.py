import click
import logging

# Import pipeline and config loading
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.config.models import AppConfig
# Import the context object definition if needed for type hinting (optional but good practice)
#from semantiscan.cli.main import GlobalContext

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
    # --- FIX: Use attribute access ---
    if not hasattr(ctx.obj, 'config') or ctx.obj.config is None:
         click.echo("Error: Configuration not found in context.", err=True)
         ctx.exit(1)
    config: AppConfig = ctx.obj.config
    # --- End FIX ---

    # Get progress context if available
    progress = ctx.obj.progress if hasattr(ctx.obj, 'progress') else None
    verbosity = ctx.obj.verbosity if hasattr(ctx.obj, 'verbosity') else 'normal'

    if verbosity != 'silent':
        click.echo(f"Starting ingestion for directory: {directory_path}")

    ingest_task_id = None
    try:
        # Start progress bar if available
        if progress:
            ingest_task_id = progress.add_task("[cyan]Starting ingestion...", total=None) # Indeterminate task
            progress.start()

        # Initialize and run the ingestion pipeline
        # Pass the config and potentially the progress context to the pipeline
        pipeline = IngestionPipeline(config, progress_context=progress)
        pipeline.run(directory_path)

        # Stop progress bar
        if progress and ingest_task_id is not None:
             progress.stop_task(ingest_task_id)
             progress.update(ingest_task_id, completed=True, visible=False) # Hide completed task
             # progress.stop() # Stop the whole display after command finishes

        if verbosity != 'silent':
            click.echo("Ingestion process finished.") # Summary is printed by the pipeline itself

    except Exception as e:
        logger.critical(f"Ingestion pipeline failed: {e}", exc_info=True)
        click.echo(f"Error during ingestion: {e}", err=True)
        ctx.exit(1) # Exit with error code
    finally:
        # Ensure progress bar is stopped even on error
        if progress and ingest_task_id is not None and not progress.tasks[ingest_task_id].finished:
            progress.stop_task(ingest_task_id)
            progress.update(ingest_task_id, completed=True, visible=False)
        # Stop the main progress bar here as the command is done
        # if progress: progress.stop()
