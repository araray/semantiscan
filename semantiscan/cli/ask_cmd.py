import click
import logging
import json
import sys
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path # Import Path

# Import pipeline and config loading
from semantiscan.pipelines.query import QueryPipeline
from semantiscan.config.models import AppConfig
# Import GlobalContext and pass_global_context
from semantiscan.cli.context import GlobalContext, pass_global_context
# Import Git utility
from semantiscan.core.git.extractor import is_git_repository # Keep for context
# Import helper for loading values file
from semantiscan.config.loaders import load_values_file


logger = logging.getLogger(__name__)

# --- Helper to parse filter string --- (Unchanged)
def parse_filter_string(filter_str: str) -> Optional[Dict[str, Any]]:
    """
    Parses a simple key=value filter string into a ChromaDB-like dictionary.
    Example: "repo_name=my-repo,commit_hash=abc123ef"
    Supports basic equality for now. Expand later if needed (e.g., $eq, $ne).
    """
    if not filter_str:
        return None
    filter_dict = {}
    try:
        pairs = filter_str.split(',')
        for pair in pairs:
            if '=' not in pair:
                raise ValueError(f"Invalid filter pair format: '{pair}'. Expected key=value.")
            key, value = pair.split('=', 1)
            key = key.strip()
            value = value.strip()
            if not key or not value:
                raise ValueError(f"Invalid filter pair format: '{pair}'. Key or value is empty.")
            # Basic type inference (optional, ChromaDB might handle strings)
            # if value.isdigit(): value = int(value)
            # elif value.lower() in ['true', 'false']: value = value.lower() == 'true'
            filter_dict[key] = value # Store as string for simplicity now
        return filter_dict
    except Exception as e:
        logger.error(f"Failed to parse filter string '{filter_str}': {e}")
        click.echo(f"Error: Invalid filter format '{filter_str}'. Use 'key1=value1,key2=value2'.", err=True)
        return None # Indicate parsing failure

# --- Helper to parse --set values ---
def parse_set_values(set_args: Tuple[str]) -> Dict[str, str]:
    """Parses multiple 'key=value' strings into a dictionary."""
    values = {}
    for arg in set_args:
        if '=' not in arg:
            logger.warning(f"Ignoring invalid --set argument format: '{arg}'. Expected 'key=value'.")
            continue
        key, value = arg.split('=', 1)
        key = key.strip()
        # No need to strip value here, allow leading/trailing spaces if intended
        if not key:
            logger.warning(f"Ignoring invalid --set argument with empty key: '{arg}'.")
            continue
        if key in values:
             logger.warning(f"Overwriting previously set value for key '{key}' from --set arguments.")
        values[key] = value
    return values


@click.command('ask')
@click.argument('query_string', type=str)
@click.option('--format', type=click.Choice(['text', 'json'], case_sensitive=False), default='text', help='Output format.')
@click.option('--top-k', type=int, default=None, help='Override number of chunks to retrieve.')
@click.option('--hybrid-search/--no-hybrid-search', 'hybrid_override', default=None, help='Enable/disable hybrid search for this query.')
@click.option(
    '--filter', 'filter_str',
    type=str,
    default=None,
    help='Filter results by metadata (e.g., "repo_name=my-repo,commit_hash=abc"). Comma-separated key=value pairs.'
)
# --- New Prompt Templating Options ---
@click.option(
    '--set', 'set_values',
    multiple=True, # Allow multiple occurrences
    type=str,
    help='Set custom placeholder values for the prompt template (e.g., --set name=value). Overrides --values-file.'
)
@click.option(
    '--values-file',
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help='Path to a TOML or JSON file containing custom placeholder values.'
)
# --- End New Options ---
@pass_global_context # Use the decorator
def ask_cmd(
    gctx: GlobalContext,
    query_string: str,
    format: str,
    top_k: Optional[int],
    hybrid_override: Optional[bool],
    filter_str: Optional[str],
    # --- Receive new option values ---
    set_values: Tuple[str],
    values_file: Optional[str]
    # ---
):
    """
    Asks a question about the ingested codebase using RAG.

    Applies optional metadata filters and supports prompt templating
    with custom placeholder values via --set and --values-file.
    """
    if not gctx.config:
        click.echo("Error: Configuration not found in context.", err=True)
        sys.exit(1)
    config: AppConfig = gctx.config

    progress = gctx.progress
    verbosity = gctx.verbosity

    if verbosity != 'silent':
        click.echo(f"Asking question: \"{query_string}\"")
        if filter_str:
            click.echo(f"Applying filter: \"{filter_str}\"")
        if values_file:
            click.echo(f"Loading prompt values from: {values_file}")
        if set_values:
            click.echo(f"Applying prompt values from --set: {', '.join(set_values)}")

    # --- Parse Filter String --- (Unchanged)
    where_filter = None
    if filter_str:
        where_filter = parse_filter_string(filter_str)
        if where_filter is None: # Parsing failed
            sys.exit(1) # Exit if filter format is invalid

    # --- Parse Prompt Placeholder Values ---
    prompt_values_cli = parse_set_values(set_values)
    prompt_values_file = {}
    if values_file:
        try:
            prompt_values_file = load_values_file(Path(values_file))
        except (FileNotFoundError, ValueError) as e:
            click.echo(f"Error loading values file: {e}", err=True)
            sys.exit(1)

    # Combine prompt values (CLI overrides file)
    prompt_template_values = {**prompt_values_file, **prompt_values_cli}
    # --- End Placeholder Value Parsing ---


    # Apply CLI overrides for this specific query (Unchanged)
    query_config = config.model_copy(deep=True)
    if top_k is not None:
        logger.info(f"Overriding retrieval top_k with CLI value: {top_k}")
        query_config.retrieval.top_k = top_k
    else:
        top_k = query_config.retrieval.top_k # Use config value if not overridden

    if hybrid_override is not None:
        logger.info(f"Overriding hybrid search setting with CLI value: {hybrid_override}")
        query_config.retrieval.enable_hybrid_search = hybrid_override

    if top_k is not None and top_k <= 0: # Check effective top_k
        click.echo("Warning: top_k is set to 0 or less. No context will be retrieved.", err=True)

    query_task_id = None
    result = None

    try:
        # Initialize pipeline with potentially modified config AND the config file path
        pipeline = QueryPipeline(
            config=query_config,
            config_file_path=gctx.config_file_path # Pass the loaded config path
        )

        # --- Run Pipeline with Filter AND Prompt Values ---
        run_args = {
            "query": query_string,
            "output_format": format,
            "where_filter": where_filter,
            "prompt_template_values": prompt_template_values # Pass the combined values
        }

        if progress:
            with progress:
                query_task_id = progress.add_task("[cyan]Processing query...", total=None)
                result = pipeline.run(**run_args)
        else:
            result = pipeline.run(**run_args)

        # Process result (unchanged)
        if result:
            click.echo(result)
            if format == 'text' and verbosity != 'silent':
                click.echo("\n--- End Response ---")
        else:
            click.echo("Error: Failed to get a response. Check logs for details.", err=True)

    except Exception as e:
        # Error handling (unchanged)
        logger.critical(f"Query command failed unexpectedly: {e}", exc_info=True)
        error_output = {"error": f"An unexpected error occurred: {e}", "answer": None, "sources": []}
        if format == 'json':
                click.echo(json.dumps(error_output, indent=2), err=True)
        else:
                click.echo(f"\nError: An unexpected error occurred during query processing: {e}", err=True)
        sys.exit(1)
