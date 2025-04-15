import click
import logging
import sys
from typing import Optional
from pathlib import Path # Import Path

# Import pipeline and config loading
from semantiscan.pipelines.ingest import IngestionPipeline
from semantiscan.config.models import AppConfig
# Import GlobalContext and pass_global_context
from semantiscan.cli.context import GlobalContext, pass_global_context
# Import Git utility
from semantiscan.core.git.extractor import is_git_repository

logger = logging.getLogger(__name__)

@click.command('ingest')
@click.argument(
    'repo_path',
    type=click.Path(exists=True, file_okay=False, dir_okay=True, readable=True, resolve_path=True),
    # help="Path to the Git repository directory to ingest." # Help moved to option
)
@click.option(
    '--repo-name',
    required=True, # Make repo-name mandatory for v2
    type=str,
    help="A unique name to identify this repository in the database."
)
@click.option(
    '--git-ref',
    type=str,
    default=None, # Default handled by config loader
    help="Git reference (branch, tag, commit hash) to ingest. Defaults to config or HEAD."
)
@click.option(
    '--use-gitignore/--no-gitignore',
    'use_gitignore_override',
    default=None,
    help='Override .gitignore processing for this ingest.'
)
@pass_global_context # Use the decorator
def ingest_cmd(
    gctx: GlobalContext,
    repo_path: str,
    repo_name: str,
    git_ref: Optional[str],
    use_gitignore_override: Optional[bool]
):
    """
    Ingests files from a Git repository at a specific reference.

    Checks out the specified Git reference (branch, tag, commit),
    scans the repository, chunks supported files, extracts Git metadata,
    generates embeddings, and stores chunks and metadata.
    """
    # Access config from global context
    if not gctx.config: # Check if config exists
        click.echo("Error: Configuration not found in context.", err=True)
        sys.exit(1)
    config: AppConfig = gctx.config

    # Access progress context if available
    progress = gctx.progress
    verbosity = gctx.verbosity

    repo_path_obj = Path(repo_path)

    # --- Basic Git Repository Check ---
    if not is_git_repository(repo_path_obj):
        click.echo(f"Error: Path '{repo_path}' is not a valid Git repository.", err=True)
        sys.exit(1)

    # Determine the effective git_ref to use
    effective_git_ref = git_ref if git_ref is not None else config.ingestion.git.default_ref
    if not effective_git_ref: # Should have default from config, but safety check
         click.echo("Error: No Git reference specified or found in configuration.", err=True)
         sys.exit(1)


    if verbosity != 'silent':
        click.echo(f"Starting ingestion for repository: '{repo_name}' ({repo_path})")
        click.echo(f"Target Git Reference: '{effective_git_ref}'")

    # Apply CLI overrides for this specific ingest run
    ingest_config = config.model_copy(deep=True)
    if use_gitignore_override is not None:
        logger.info(f"Overriding use_gitignore setting with CLI value: {use_gitignore_override}")
        ingest_config.discovery.use_gitignore = use_gitignore_override
    # Note: git_ref is passed directly to the pipeline, not via config override here

    try:
        # Initialize pipeline with potentially modified config and pass progress context
        pipeline = IngestionPipeline(ingest_config, progress_context=progress)

        # Run the pipeline, passing the repo path, name, and ref
        pipeline.run(
            repo_path=repo_path_obj, # Pass Path object
            repo_name=repo_name,
            git_ref=effective_git_ref
        )

        # Summary is printed by the pipeline itself
        if verbosity != 'silent':
            pass # Summary handled by pipeline

    except Exception as e:
        # Catch unexpected errors in the command itself
        logger.critical(f"Ingestion command failed unexpectedly: {e}", exc_info=True)
        # Ensure error message is printed even if progress bar was active
        print(f"\nError: An unexpected error occurred during ingestion: {e}", file=sys.stderr)
        print("Please check the logs for more details.", file=sys.stderr)
        sys.exit(1)
