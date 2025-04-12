import click
import logging

# Import pipeline and config loading
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.config.loaders import load_config, AppConfig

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
    click.echo(f"Starting ingestion for directory: {directory_path}")

    # Access the config object attached to the context by the main CLI entry point
    config: AppConfig = ctx.obj['CONFIG']

    try:
        # Initialize and run the ingestion pipeline
        pipeline = IngestionPipeline(config)
        pipeline.run(directory_path)
        click.echo("Ingestion process finished.")

    except Exception as e:
        logger.critical(f"Ingestion pipeline failed: {e}", exc_info=True)
        click.echo(f"Error during ingestion: {e}", err=True)
        ctx.exit(1) # Exit with error code
