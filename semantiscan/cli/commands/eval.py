# semantiscan/cli/commands/eval.py
"""
CLI ``eval`` command — RAG quality evaluation.

Wires the evaluation framework (``semantiscan.evaluation``) into the
CLI so users can assess retrieval and chunk quality without writing
custom code.

Sub-commands:
    semantiscan eval ir       — Compute IR metrics against a judgement file
    semantiscan eval chunks   — Heuristic chunk quality assessment
    semantiscan eval ragas    — RAGAS-style reference-free evaluation (requires LLM)

References:
    - SEMANTISCAN_SPECIFICATION.md §54–57 (Quality & Evaluation)
    - SEMANTISCAN_SPECIFICATION.md §72 (Phase 6: Evaluation)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import click

logger = logging.getLogger(__name__)


@click.group("eval")
@click.pass_obj
def eval_group(ctx: Any) -> None:
    """Evaluate retrieval and chunk quality."""
    pass


# -------------------------------------------------------------------------
# eval ir — Information Retrieval metrics
# -------------------------------------------------------------------------


@eval_group.command("ir")
@click.argument("judgements_file", type=click.Path(exists=True))
@click.option("-k", "--top-k", default=10, show_default=True, help="K for P@K, R@K, NDCG@K.")
@click.option("--json", "json_output", is_flag=True, help="Emit JSON output.")
@click.pass_obj
def eval_ir(ctx: Any, judgements_file: str, top_k: int, json_output: bool) -> None:
    """Compute IR metrics from a judgements file.

    JUDGEMENTS_FILE is a JSON file with the structure::

        [
          {
            "query": "...",
            "relevant": [true, false, true, ...],
            "scores": [0.9, 0.1, 0.8, ...]       (optional, for NDCG)
          },
          ...
        ]
    """
    from semantiscan.evaluation import (
        f1_at_k,
        mean_reciprocal_rank,
        ndcg_at_k,
        precision_at_k,
        recall_at_k,
    )

    console = ctx.console

    data = json.loads(Path(judgements_file).read_text())

    results: list[dict[str, Any]] = []
    for entry in data:
        relevant = entry["relevant"]
        total_relevant = sum(relevant)
        scores = entry.get("scores", [1.0 if r else 0.0 for r in relevant])
        row = {
            "query": entry.get("query", ""),
            f"P@{top_k}": round(precision_at_k(relevant, top_k), 4),
            f"R@{top_k}": round(recall_at_k(relevant, total_relevant, top_k), 4),
            f"F1@{top_k}": round(f1_at_k(relevant, total_relevant, top_k), 4),
            "MRR": round(mean_reciprocal_rank(relevant), 4),
            f"NDCG@{top_k}": round(ndcg_at_k(scores, top_k), 4),
        }
        results.append(row)

    if json_output:
        click.echo(json.dumps(results, indent=2))
        return

    # Rich table output
    from rich.table import Table

    table = Table(title="IR Evaluation Metrics", show_lines=True)
    if results:
        for col in results[0]:
            table.add_column(col, justify="right" if col != "query" else "left")
        for row in results:
            table.add_row(*[str(v) for v in row.values()])

    console.print(table)

    # Averages
    if results:
        avg_row = {}
        for key in results[0]:
            if key == "query":
                continue
            avg_row[key] = round(sum(r[key] for r in results) / len(results), 4)
        console.print(f"\n[bold]Averages:[/bold] {avg_row}")


# -------------------------------------------------------------------------
# eval chunks — Heuristic chunk quality
# -------------------------------------------------------------------------


@eval_group.command("chunks")
@click.argument("collection")
@click.option("-n", "--sample-size", default=50, show_default=True, help="Chunks to sample.")
@click.option("--json", "json_output", is_flag=True, help="Emit JSON output.")
@click.pass_obj
def eval_chunks(ctx: Any, collection: str, sample_size: int, json_output: bool) -> None:
    """Assess chunk quality in a collection using heuristics.

    Evaluates information density, boundary quality, coherence, and
    size appropriateness for a random sample of stored chunks.
    """
    import asyncio

    asyncio.run(_eval_chunks_async(ctx, collection, sample_size, json_output))


async def _eval_chunks_async(
    ctx: Any, collection: str, sample_size: int, json_output: bool
) -> None:
    """Async implementation for chunk evaluation."""
    from semantiscan.evaluation import assess_chunk_quality

    console = ctx.console
    storage = ctx.storage

    # Retrieve sample chunks from the collection
    try:
        info = await storage.collection_info(collection)
        count = info.get("count", 0)
    except Exception as e:
        console.print(f"[red]Error:[/red] Could not access collection '{collection}': {e}")
        return

    if count == 0:
        console.print(f"[yellow]Collection '{collection}' is empty.[/yellow]")
        return

    # Query with a generic embedding to get a sample
    # (This is a heuristic — we fetch top-N as our sample)
    console.print(
        f"[dim]Sampling up to {sample_size} chunks from '{collection}' ({count} total)...[/dim]"
    )

    # Use a simple approach: get chunks by querying with a zero vector
    # or by using the get() method if available
    try:
        # Try to get a sample by querying with a broad search
        sample_results = await storage.query(
            collection=collection,
            query_embedding=[0.0] * 384,  # Will be overridden by backend
            top_k=min(sample_size, count),
        )
    except Exception:
        console.print(
            "[yellow]Could not retrieve chunk sample via query. "
            "Chunk evaluation requires stored chunks to be accessible.[/yellow]"
        )
        return

    if not sample_results:
        console.print("[yellow]No chunks retrieved for evaluation.[/yellow]")
        return

    # Evaluate each chunk
    assessments = []
    for result in sample_results:
        content = result.get("document", "")
        if content:
            quality = assess_chunk_quality(content)
            assessments.append(quality)

    if json_output:
        click.echo(
            json.dumps(
                [
                    {
                        "overall_score": a.overall_score,
                        "info_density": a.information_density,
                        "boundary": a.boundary_quality,
                        "coherence": a.coherence,
                        "size": a.size_appropriateness,
                    }
                    for a in assessments
                ],
                indent=2,
            )
        )
        return

    # Summary statistics
    if assessments:
        avg_overall = sum(a.overall_score for a in assessments) / len(assessments)
        avg_density = sum(a.information_density for a in assessments) / len(assessments)
        avg_boundary = sum(a.boundary_quality for a in assessments) / len(assessments)
        avg_coherence = sum(a.coherence for a in assessments) / len(assessments)
        avg_size = sum(a.size_appropriateness for a in assessments) / len(assessments)

        from rich.panel import Panel

        summary = (
            f"[bold]Chunk Quality Assessment[/bold] — {len(assessments)} chunks\n\n"
            f"  Overall Score:         [cyan]{avg_overall:.3f}[/cyan]\n"
            f"  Information Density:   [cyan]{avg_density:.3f}[/cyan]\n"
            f"  Boundary Quality:      [cyan]{avg_boundary:.3f}[/cyan]\n"
            f"  Coherence:             [cyan]{avg_coherence:.3f}[/cyan]\n"
            f"  Size Appropriateness:  [cyan]{avg_size:.3f}[/cyan]"
        )
        console.print(Panel(summary, title="semantiscan eval", border_style="blue"))


# -------------------------------------------------------------------------
# eval ragas — RAGAS-style LLM-based evaluation
# -------------------------------------------------------------------------


@eval_group.command("ragas")
@click.argument("queries_file", type=click.Path(exists=True))
@click.option("-c", "--collection", required=True, help="Collection to evaluate against.")
@click.option("-k", "--top-k", default=5, show_default=True, help="Chunks per query.")
@click.option("--json", "json_output", is_flag=True, help="Emit JSON output.")
@click.pass_obj
def eval_ragas(
    ctx: Any,
    queries_file: str,
    collection: str,
    top_k: int,
    json_output: bool,
) -> None:
    """Run RAGAS-style evaluation on a set of queries.

    QUERIES_FILE is a JSON file with::

        [
          {"query": "How does auth work?", "answer": "...", "contexts": ["..."]},
          ...
        ]

    Requires an LLM configured for evaluation (uses the default provider).
    """
    console = ctx.console

    try:
        from semantiscan.evaluation import RAGASEvaluator  # noqa: F811
    except ImportError:
        console.print("[red]Evaluation module not available.[/red]")
        return

    if not hasattr(ctx, "llm") or ctx.llm is None:
        console.print(
            "[red]RAGAS evaluation requires an LLM provider. "
            "Configure an LLM in your config or use --provider.[/red]"
        )
        return

    data = json.loads(Path(queries_file).read_text())

    evaluator = RAGASEvaluator(llm=ctx.llm)

    import asyncio

    results = asyncio.run(_run_ragas(evaluator, data))

    if json_output:
        click.echo(json.dumps([r.__dict__ for r in results], indent=2, default=str))
        return

    from rich.table import Table

    table = Table(title="RAGAS Evaluation Results", show_lines=True)
    table.add_column("Query", max_width=40)
    table.add_column("Faithfulness", justify="right")
    table.add_column("Relevance", justify="right")
    table.add_column("Ctx Precision", justify="right")
    table.add_column("Ctx Recall", justify="right")

    for entry, result in zip(data, results):
        table.add_row(
            entry["query"][:40],
            f"{result.faithfulness:.3f}",
            f"{result.answer_relevance:.3f}",
            f"{result.context_precision:.3f}",
            f"{result.context_recall:.3f}",
        )

    console.print(table)


async def _run_ragas(evaluator: Any, data: list[dict]) -> list:
    """Run RAGAS evaluations."""
    results = []
    for entry in data:
        result = await evaluator.evaluate(
            query=entry["query"],
            answer=entry.get("answer", ""),
            contexts=entry.get("contexts", []),
        )
        results.append(result)
    return results
