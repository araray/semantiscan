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
    - SEMANTISCAN_SPECIFICATION.md Appendix A (CLI Reference)
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import click

logger = logging.getLogger(__name__)


@click.command("ask")
@click.argument("question", required=False)
@click.option("--collection", "-c", default=None, help="Collection to search")
@click.option("--top-k", "-k", default=None, type=int, help="Number of context chunks")
@click.option(
    "--strategy",
    default=None,
    type=click.Choice(["vector", "hybrid", "hyde", "multi_query", "graph_enhanced", "sota"]),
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
    type=click.Choice(["text", "json", "markdown", "plain"]),
    default="text",
    help="Output format (plain = no TUI frames, pipeable)",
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
# --- Spec Appendix A: Missing options ---
@click.option(
    "--set",
    "set_values",
    multiple=True,
    help="Template variable as key=value (repeatable). Example: --set lang=python --set scope=auth",
)
@click.option(
    "--values-file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="TOML or JSON file with template variables.",
)
@click.option(
    "--rewrite-query/--no-rewrite-query",
    "rewrite_query",
    default=None,
    help="Enable/disable LLM-based query rewriting for improved retrieval.",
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
    set_values,
    values_file,
    rewrite_query,
    use_graph,
    as_of,
    actor_id,
    workspace,
):
    """Ask a question about your codebase using RAG-powered Q&A.

    Examples:

    \b
        semantiscan ask "How does authentication work?"
        semantiscan ask "What functions handle JWT tokens?" -k 20
        semantiscan ask "Explain the database schema" --strategy hyde
        semantiscan ask --session research "Where is rate limiting?"
        semantiscan ask "Explain {component}" --set component=AuthManager
        semantiscan ask "Summarize" --values-file vars.toml
        semantiscan ask "How does caching work?" --rewrite-query
        semantiscan ask "Graph traversal logic" --graph
    """
    if not question:
        question = click.prompt("Your question")

    # --graph shortcut
    if use_graph and not strategy:
        strategy = "graph_enhanced"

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
            set_values,
            values_file,
            rewrite_query,
            as_of,
            actor_id,
            workspace,
        )
    )


def _load_values_file(path: str) -> dict[str, str]:
    """Load template variables from a TOML or JSON file.

    Supports nested structures -- nested dicts are flattened to
    dot-notation keys (e.g. ``{"retrieval": {"strategy": "hyde"}}``
    becomes ``{"retrieval.strategy": "hyde"}``).

    Args:
        path: Path to TOML or JSON file.

    Returns:
        Flat dict of string key-value pairs.

    Raises:
        click.BadParameter: If the file cannot be parsed.
    """
    p = Path(path)
    try:
        if p.suffix in (".toml", ".tml"):
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib  # type: ignore[no-redef]
            with open(p, "rb") as f:
                raw = tomllib.load(f)
        elif p.suffix in (".json",):
            with open(p) as f:
                raw = json.load(f)
        else:
            raise click.BadParameter(
                f"Unsupported values-file format '{p.suffix}'. Use .toml or .json."
            )
    except Exception as exc:
        raise click.BadParameter(f"Cannot parse values-file '{p}': {exc}") from exc

    return _flatten_dict(raw)


def _flatten_dict(d: dict, prefix: str = "") -> dict[str, str]:
    """Flatten nested dict to dot-notation keys with string values."""
    items: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, key))
        else:
            items[key] = str(v)
    return items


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
    set_values,
    values_file,
    rewrite_query,
    as_of=None,
    actor_id=None,
    workspace=None,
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

    # --- Assemble template variables from --set and --values-file ---
    template_vars: dict[str, str] | None = None
    merged: dict[str, str] = {}
    if values_file:
        merged.update(_load_values_file(values_file))
    if set_values:
        for pair in set_values:
            key, _, value = pair.partition("=")
            if key.strip():
                merged[key.strip()] = value.strip()
    if merged:
        template_vars = merged

    # IP-AUDIT-0002: prompt_template_path config fallback — when no explicit
    # template is specified via --set template=X, use llm.prompt_template_path.
    if not (template_vars and "template" in template_vars):
        _tmpl_path = ctx._cfg("llm", "prompt_template_path", default=None)
        if _tmpl_path:
            if template_vars is None:
                template_vars = {}
            template_vars["template"] = str(_tmpl_path)
            logger.debug("Using prompt_template_path from config: %s", _tmpl_path)

    # --- Resolve query rewriting: CLI flag > config > default (off) ---
    effective_rewrite = rewrite_query
    if effective_rewrite is None:
        effective_rewrite = bool(ctx._cfg("llm", "enable_query_rewriting", default=False))

    # IP-AUDIT-0002: query_rewrite_provider_key — when set, use a specific
    # LLM provider for query rewriting instead of the default provider.
    _rewrite_provider = ctx._cfg("llm", "query_rewrite_provider_key", default=None)

    # JSON mode: use ctx-level override or per-command format
    use_json = ctx.json_output or output_format == "json"

    # Warn if --session is used in standalone mode (no persistence)
    if session and type(ctx.llm).__name__ == "_StandaloneLLM":
        console.print(
            "[yellow]Warning: --session has no effect in standalone mode. "
            "Install namandu-llmcore for session persistence.[/yellow]",
        )

    # Phase 2: Initialize metadata store for result enrichment (IP-AUDIT-0002)
    metadata_store = None
    if ctx._cfg("retrieval", "enrich_with_external_metadata", default=False):
        try:
            from ...core.metadata.store_client import MetadataStoreClient

            _ms_cfg = ctx.config.get("metadata_store", {})
            _db_path = _ms_cfg.get("path") or _ms_cfg.get("db_path")
            if _db_path:
                from pathlib import Path as _MPath

                metadata_store = MetadataStoreClient(db_path=_MPath(_db_path))
                logger.debug("Metadata enrichment enabled (db: %s)", _db_path)
        except Exception as e:
            logger.debug("Metadata store unavailable for enrichment: %s", e)

    # Show spinner while processing (suppressed in JSON mode to avoid
    # ANSI escape-code contamination of the JSON output stream)
    from contextlib import nullcontext

    # Graph-enhanced / SOTA retrieval: wire graph_store and v2 meta_store
    graph_store = None
    if actual_strategy in ("graph_enhanced", "sota"):
        graph_store = await ctx.get_graph_store()
        # When using graph_enhanced/sota, the v2 MetaStore is needed for
        # chunk→entity resolution.  Override legacy metadata_store.
        ms_v2 = await ctx.get_meta_store_v2()
        if ms_v2 is not None:
            metadata_store = ms_v2

    spinner = nullcontext() if use_json else console.status("[bold blue]Thinking...")
    with spinner:
        # IP-AUDIT-0002: Wire context_buffer from config to api.ask()
        _context_buffer = int(ctx._cfg("llm", "context_buffer", default=200))
        _max_ctx_tokens = int(ctx._cfg("llm", "max_context_tokens", default=0))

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
            retrieval_config=ctx.retrieval_config,
            collections=collections_list,
            rerank=rerank,
            rerank_model=rerank_model,
            template_vars=template_vars,
            rewrite_query=effective_rewrite,
            rewrite_provider=_rewrite_provider,
            metadata_store=metadata_store,
            graph_store=graph_store,
            context_buffer=_context_buffer,
            max_context_tokens=_max_ctx_tokens if _max_ctx_tokens > 0 else None,
            tokenizer=getattr(ctx, "tokenizer", None),
            as_of=as_of,
            actor_id=actor_id,
            workspace=workspace,
        )

    # Clean up metadata store
    if metadata_store is not None:
        try:
            _rv = metadata_store.close()
            if asyncio.iscoroutine(_rv):
                await _rv
        except Exception as e:
            logger.debug("metadata store close error: %s", e)

    # ---- Format output ----

    if use_json:
        click.echo(json.dumps(result.to_dict(), indent=2))
        return

    if output_format == "markdown":
        from rich.markdown import Markdown

        console.print(Markdown(result.answer))
        return

    if output_format == "plain":
        # Pure text — no Rich formatting, no panels, no color.
        # Pipeable: semantiscan ask -c col "query" --format plain | pbcopy
        click.echo(result.answer)
        if actual_show_sources and result.sources:
            click.echo("\n--- Sources ---")
            for source in result.sources[:10]:
                sf = source.get("source_file", "?")
                sl = source.get("start_line", "?")
                el = source.get("end_line", "?")
                sc = source.get("score", 0)
                click.echo(f"  {sf}  L{sl}-{el}  score={sc:.3f}")
        if ctx.verbose:
            click.echo(
                f"\nStrategy: {result.strategy_used} | "
                f"Chunks: {len(result.sources)} | "
                f"Time: {result.duration_ms:.0f}ms"
            )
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
