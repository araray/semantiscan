# semantiscan/cli/ingest_cmd.py

import click
import logging
import sys
from typing import Optional, Literal # Added Literal
from pathlib import Path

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
)
@click.option(
    '--repo-name',
    required=True,
    type=str,
    help="A unique name to identify this repository in the database."
)
@click.option(
    '--git-ref',
    type=str,
    default=None, # Default handled by config loader
    help="Target Git reference (branch, tag, commit hash) to ingest up to. Defaults to config or HEAD."
)
# --- New Options ---
@click.option(
    '--mode',
    type=click.Choice(['snapshot', 'historical', 'incremental'], case_sensitive=False),
    default=None, # Default will be taken from config
    help="Ingestion mode: 'snapshot' (default), 'historical' (commit-by-commit), 'incremental' (new commits)."
)
@click.option(
    '--from-commit',
    type=str,
    default=None,
    help="Starting commit reference for '--mode historical'. Overrides automatic resume/start-from-beginning."
)
# --- End New Options ---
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
    mode: Optional[Literal['snapshot', 'historical', 'incremental']], # Updated type hint
    from_commit: Optional[str], # New parameter
    use_gitignore_override: Optional[bool]
):
    """
    Ingests files from a Git repository.

    Supports different modes:
    - snapshot (default): Ingests the state at the target --git-ref.
    - historical: Ingests commit-by-commit from --from-commit (or start/resume) up to --git-ref. Requires metadata store.
    - incremental: Ingests new commits on the branch specified by --git-ref. Requires metadata store.
    """
    # Access config from global context
    if not gctx.config:
        click.echo("Error: Configuration not found in context.", err=True)
        sys.exit(1)
    config: AppConfig = gctx.config

    # Access progress context if available
    progress = gctx.progress
    verbosity = gctx.verbosity

    repo_path_obj = Path(repo_path)

    # Basic Git Repository Check
    if not is_git_repository(repo_path_obj):
        click.echo(f"Error: Path '{repo_path}' is not a valid Git repository.", err=True)
        sys.exit(1)

    # Determine effective settings, applying CLI overrides over config
    # Note: Config loader already handled global CLI overrides vs env vs file vs defaults.
    # Here we apply command-specific overrides.
    effective_mode = mode if mode is not None else config.ingestion.git.ingestion_mode
    effective_git_ref = git_ref if git_ref is not None else config.ingestion.git.default_ref
    effective_start_ref = from_commit # Use CLI value if provided, otherwise pipeline handles logic

    # --- Validation for historical/incremental modes ---
    if effective_mode in ['historical', 'incremental'] and not config.metadata_store.enable:
        click.echo(f"Error: Ingestion mode '{effective_mode}' requires the external metadata store to be enabled.", err=True)
        click.echo("Please set 'metadata_store.enable = true' in your configuration.", err=True)
        sys.exit(1)
    if effective_mode != 'historical' and from_commit is not None:
        click.echo("Warning: --from-commit flag is only used with --mode historical. Ignoring.", err=True)
        effective_start_ref = None # Ensure it's not passed if mode isn't historical
    # --- End Validation ---


    if not effective_git_ref: # Should have default from config, but safety check
         click.echo("Error: No target Git reference specified (--git-ref) or found in configuration (ingestion.git.default_ref).", err=True)
         sys.exit(1)


    if verbosity != 'silent':
        click.echo(f"Starting ingestion for repository: '{repo_name}' ({repo_path})")
        click.echo(f"Mode: '{effective_mode}'")
        click.echo(f"Target Git Reference: '{effective_git_ref}'")
        if effective_mode == 'historical' and effective_start_ref:
            click.echo(f"Historical Start Reference (override): '{effective_start_ref}'")


    # Apply CLI overrides for settings like use_gitignore
    ingest_config = config.model_copy(deep=True)
    if use_gitignore_override is not None:
        logger.info(f"Overriding use_gitignore setting with CLI value: {use_gitignore_override}")
        ingest_config.discovery.use_gitignore = use_gitignore_override
    # Override the mode in the config passed to the pipeline
    ingest_config.ingestion.git.ingestion_mode = effective_mode
    # Override historical start ref in config (pipeline might use this or the direct arg)
    ingest_config.ingestion.git.historical_start_ref = effective_start_ref


    try:
        # Initialize pipeline with potentially modified config and pass progress context
        pipeline = IngestionPipeline(ingest_config, progress_context=progress)

        # --- Updated pipeline call ---
        # Pass the effective mode and start ref directly as well,
        # allowing the pipeline to prioritize these direct args if needed.
        pipeline.run(
            repo_path=repo_path_obj,
            repo_name=repo_name,
            target_ref=effective_git_ref, # Renamed for clarity in pipeline
            mode=effective_mode,
            start_ref_override=effective_start_ref # Pass the specific start ref if provided
        )
        # --- End Updated pipeline call ---

        # Summary is printed by the pipeline itself
        if verbosity != 'silent':
            pass # Summary handled by pipeline

    except Exception as e:
        # Catch unexpected errors in the command itself
        logger.critical(f"Ingestion command failed unexpectedly: {e}", exc_info=True)
        # Ensure error message is printed even if progress bar was active
        # Use click.echo for consistency, print might interfere with rich progress
        click.echo(f"\nError: An unexpected error occurred during ingestion: {e}", err=True)
        click.echo("Please check the logs for more details.", err=True)
        sys.exit(1)
