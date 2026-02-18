# semantiscan/cli/commands/ask.py
"""
The ``ask`` command: RAG-powered Q&A about your codebase.

This is the crown jewel of semantiscan's CLI.  It:

1. Retrieves relevant code chunks using the configured strategy
2. Assembles them into a context window
3. Sends query + context to the LLM (via llmcore, ``enable_rag=False``)
4. Displays a rich answer with source citations

The ``--session`` flag enables conversational follow-ups.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 35
"""

from __future__ import annotations

import asyncio
import json

import click


@click.command("ask")
@click.argument("question", required=False)
@click.option("--collection", "-c", default=None, help="Collection to search")
@click.option("--top-k", "-k", default=None, type=int, help="Number of context chunks")
@click.option(
    "--strategy",
    default=None,
    type=click.Choice(["vector", "hybrid", "hyde", "multi_query"]),
    help="Retrieval strategy",
)
@click.option(
    "--filter",
    "filter_str",
    type=str,
    default=None,
    help='Metadata filters: "key=value,key2=value2"',
)
@click.option(
    "--show-sources/--no-show-sources",
    default=None,
    help="Show source citations",
)
@click.option(
    "--session",
    "-s",
    default=None,
    help="Session name for conversational follow-ups",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json", "markdown"]),
    default="text",
    help="Output format",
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
@click.pass_obj
def ask_command(
    ctx,
    question,
    collection,
    top_k,
    strategy,
    filter_str,
    show_sources,
    session,
    output_format,
    collections,
    rerank,
    rerank_model,
):
    """Ask a question about your codebase using RAG-powered Q&A.

    Examples:

    \b
        semantiscan ask "How does authentication work?"
        semantiscan ask "What functions handle JWT tokens?" -k 20
        semantiscan ask "Explain the database schema" --strategy hyde
        semantiscan ask --session research "Where is rate limiting?"
    """
    if not question:
        question = click.prompt("Your question")

    # --rerank-model implies --rerank
    if rerank_model and not rerank:
        rerank = True

    asyncio.run(
        _run_ask(
            ctx,
            question,
            collection,
            top_k,
            strategy,
            filter_str,
            show_sources,
            session,
            output_format,
            collections,
            rerank,
            rerank_model,
        )
    )


async def _run_ask(
    ctx,
    question,
    collection,
    top_k,
    strategy,
    filter_str,
    show_sources,
    session,
    output_format,
    collections,
    rerank,
    rerank_model,
):
    """Execute the ask pipeline."""
    from ...api import ask as api_ask

    console = ctx.console

    # Resolve defaults
    actual_collection = collection or ctx.collection
    actual_top_k = top_k or ctx.default_top_k
    actual_strategy = strategy or ctx.default_strategy
    actual_show_sources = show_sources if show_sources is not None else ctx.show_sources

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

    # Resolve reranking config: CLI > config file > default (off)
    if not rerank:
        rerank = bool(ctx._cfg("retrieval", "rerank", default=False))
    if rerank_model is None:
        rerank_model = ctx._cfg("retrieval", "rerank_model", default=None)

    # JSON mode: use ctx-level override or per-command format
    use_json = ctx.json_output or output_format == "json"

    # Show spinner while processing
    with console.status("[bold blue]Thinking..."):
        result = await api_ask(
            question,
            collection=actual_collection,
            storage=ctx.storage,
            embedder=ctx.embedder,
            llm=ctx.llm,
            top_k=actual_top_k,
            strategy=actual_strategy,
            session_id=session,
            filters=filters,
            collections=collections_list,
            rerank=rerank,
            rerank_model=rerank_model,
        )

    # ---- Format output ----

    if use_json:
        click.echo(json.dumps(result.to_dict(), indent=2))
        return

    if output_format == "markdown":
        from rich.markdown import Markdown

        console.print(Markdown(result.answer))
        return

    # Rich text output (default)
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table

    console.print()
    console.print(
        Panel(
            Markdown(result.answer),
            title="[bold green]Answer[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )

    # Source citations
    if actual_show_sources and result.sources:
        console.print()
        table = Table(title="Sources", show_header=True, header_style="bold")
        table.add_column("File", style="cyan")
        table.add_column("Lines", style="yellow")
        table.add_column("Score", justify="right", style="magenta")

        for source in result.sources[:10]:
            table.add_row(
                source.get("source_file", "?"),
                f"{source.get('start_line', '?')}-{source.get('end_line', '?')}",
                f"{source.get('score', 0):.3f}",
            )

        console.print(table)

    # Timing / diagnostics
    if ctx.verbose:
        console.print(
            f"\n[dim]Strategy: {result.strategy_used} | "
            f"Chunks: {len(result.sources)} | "
            f"Time: {result.duration_ms:.0f}ms[/dim]"
        )
