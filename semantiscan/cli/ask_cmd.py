import click
import logging
import json
import sys
from typing import List, Optional, Tuple, Dict, Any

# Import pipeline and config loading
from semantiscan.pipelines.query import QueryPipeline
from semantiscan.config.models import AppConfig
# Import GlobalContext and pass_global_context
from semantiscan.cli.context import GlobalContext, pass_global_context

logger = logging.getLogger(__name__)

# --- Helper to parse filter string ---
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
@pass_global_context # Use the decorator
def ask_cmd(
    gctx: GlobalContext,
    query_string: str,
    format: str,
    top_k: Optional[int],
    hybrid_override: Optional[bool],
    filter_str: Optional[str] # New filter option
):
    """
    Asks a question about the ingested codebase using RAG.

    Applies optional metadata filters to retrieved context.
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

    # --- Parse Filter String ---
    where_filter = None
    if filter_str:
        where_filter = parse_filter_string(filter_str)
        if where_filter is None: # Parsing failed
            sys.exit(1) # Exit if filter format is invalid

    # Apply CLI overrides for this specific query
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
        # Initialize pipeline with potentially modified config
        pipeline = QueryPipeline(query_config)

        # --- Run Pipeline with Filter ---
        run_args = {"query": query_string, "output_format": format, "where_filter": where_filter}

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
