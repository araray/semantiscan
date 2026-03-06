# semantiscan/cli/commands/query.py
"""
The ``query`` command: Raw vector similarity search.

Unlike ``ask``, this command does NOT call the LLM for synthesis.
It retrieves and displays matching chunks with scores, useful
for inspecting what the retrieval pipeline finds.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 36
"""

from __future__ import annotations

import asyncio
import json

import click


@click.command("query")
@click.argument("question")
@click.option("--collection", "-c", default=None, help="Collection to query")
@click.option("--top-k", "-k", default=None, type=int, help="Number of results")
@click.option(
    "--strategy",
    default=None,
    type=click.Choice(["vector", "hybrid", "hyde", "multi_query", "graph_enhanced", "sota"]),
    help="Retrieval strategy",
)
@click.option("--show-context", "-x", is_flag=True, help="Show full chunk content")
@click.option(
    "--filter",
    "filter_str",
    type=str,
    default=None,
    help='Metadata filters: "key=value,key2=value2"',
)
@click.option(
    "--collections",
    default=None,
    help="Comma-separated collection names for cross-collection search (Phase 4)",
)
@click.option(
    "--rerank",
    is_flag=True,
    default=False,
    help="Apply cross-encoder reranking (Phase 4)",
)
@click.option(
    "--rerank-model",
    default=None,
    help=(
        "Cross-encoder model for reranking "
        "(e.g. 'cross-encoder/ms-marco-MiniLM-L-6-v2'). "
        "Implies --rerank."
    ),
)
@click.option(
    "--graph",
    "use_graph",
    is_flag=True,
    default=False,
    help="Shortcut for --strategy graph_enhanced (graph-augmented retrieval).",
)
@click.option(
    "--as-of",
    "as_of",
    default=None,
    help="ISO timestamp or commit SHA for temporal filtering (SOTA T axis).",
)
@click.option(
    "--actor-id",
    "actor_id",
    default=None,
    help="Acting user/agent identifier for ACL filtering (SOTA A axis).",
)
@click.option(
    "--workspace",
    default=None,
    help="Workspace/tenant scope for multi-tenant ACL (SOTA A axis).",
)
@click.pass_obj
def query_command(
    ctx,
    question,
    collection,
    top_k,
    strategy,
    show_context,
    filter_str,
    collections,
    rerank,
    rerank_model,
    use_graph,
    as_of,
    actor_id,
    workspace,
):
    """Raw vector similarity search (no LLM synthesis).

    QUESTION is your natural language query about the codebase.

    Examples:

    \b
        semantiscan query "How does auth work?"
        semantiscan query "database connection" -k 5
        semantiscan query "API endpoints" --show-context
        semantiscan query "graph traversal" --graph
    """
    # --graph shortcut
    if use_graph and not strategy:
        strategy = "graph_enhanced"

    # --rerank-model implies --rerank
    if rerank_model and not rerank:
        rerank = True

    asyncio.run(
        _run_query(
            ctx,
            question,
            collection,
            top_k,
            strategy,
            show_context,
            filter_str,
            collections,
            rerank,
            rerank_model,
            as_of,
            actor_id,
            workspace,
        )
    )


async def _run_query(
    ctx,
    question,
    collection,
    top_k,
    strategy,
    show_context,
    filter_str,
    collections,
    rerank,
    rerank_model,
    as_of=None,
    actor_id=None,
    workspace=None,
):
    """Execute the query pipeline."""
    from ...api import retrieve

    console = ctx.console
    actual_collection = collection or ctx.collection
    actual_top_k = top_k or ctx.default_top_k
    actual_strategy = strategy or "vector"

    # Parse filters
    filters = None
    if filter_str:
        filters = {}
        for pair in filter_str.split(","):
            key, _, value = pair.partition("=")
            if key.strip():
                filters[key.strip()] = value.strip()

    # Parse collections
    collections_list = None
    if collections:
        collections_list = [c.strip() for c in collections.split(",") if c.strip()]

    if not ctx.quiet and not ctx.json_output:
        console.print(f"[dim]Collection:[/dim] [cyan]{actual_collection}[/cyan]")
        console.print(f"[dim]Question:[/dim] {question}")
        console.print()

    try:
        # Resolve reranking config: CLI > config file > default (off)
        if not rerank:
            rerank = bool(ctx._cfg("retrieval", "rerank", default=False))
        if rerank_model is None:
            rerank_model = ctx._cfg("retrieval", "rerank_model", default=None)

        from contextlib import nullcontext

        spinner = nullcontext() if ctx.json_output else console.status("[bold blue]Searching...")
        with spinner:
            # Use llm adapter only for strategies that need it
            llm = ctx.llm if actual_strategy in ("hyde", "multi_query") else None
            # Graph-enhanced / SOTA retrieval: wire graph_store and meta_store
            graph_store = None
            metadata_store = None
            if actual_strategy in ("graph_enhanced", "sota"):
                graph_store = await ctx.get_graph_store()
                metadata_store = await ctx.get_meta_store_v2()
            batch = await retrieve(
                question,
                collection=actual_collection,
                storage=ctx.storage,
                embedder=ctx.embedder,
                top_k=actual_top_k,
                strategy=actual_strategy,
                filters=filters,
                llm=llm,
                retrieval_config=ctx.retrieval_config,
                collections=collections_list,
                rerank=rerank,
                rerank_model=rerank_model,
                graph_store=graph_store,
                metadata_store=metadata_store,
                as_of=as_of,
                actor_id=actor_id,
                workspace=workspace,
            )

        # JSON output (via click.echo so --quiet doesn't suppress it)
        if ctx.json_output:
            click.echo(json.dumps(batch.to_dict(), indent=2))
            return

        if not batch.results:
            console.print("[yellow]No results found.[/yellow]")
            return

        console.print(f"[bold]Found {len(batch.results)} results[/bold]\n")

        for i, result in enumerate(batch.results, 1):
            console.print(
                f"[bold cyan]{i}.[/bold cyan] "
                f"[cyan]{result.source_file}[/cyan]"
                f":{result.start_line}-{result.end_line} "
                f"[dim](score: {result.score:.3f})[/dim]"
            )

            if show_context:
                from rich.syntax import Syntax

                lang = result.language or "text"
                preview = result.content[:500] + ("..." if len(result.content) > 500 else "")
                console.print(Syntax(preview, lang, theme="monokai", line_numbers=False))
            else:
                preview = result.content[:120].replace("\n", " ")
                console.print(f"   [dim]{preview}...[/dim]")
            console.print()

        if ctx.verbose:
            console.print(
                f"[dim]Strategy: {batch.strategy} | Time: {batch.duration_ms:.0f}ms[/dim]"
            )

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.verbose:
            import traceback

            console.print(traceback.format_exc())
        raise click.Abort()
