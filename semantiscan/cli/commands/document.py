# semantiscan/cli/commands/document.py
"""
The ``document`` command group: Rich document ingestion.

Provides commands for indexing rich documents (PDF, EPUB, HTML, DJVU)
through the :class:`~semantiscan.ingestion.orchestrator.RichDocumentIngestor`
pipeline.

Commands::

    semantiscan document index paper.pdf
    semantiscan document index ./docs/ -c my_docs
    semantiscan document enrich paper.pdf --ocr

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §3 (Pipeline)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §17.4 (CLI)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import click

from semantiscan.ingestion.identify import RICH_DOCUMENT_EXTENSIONS, is_rich_document

logger = logging.getLogger(__name__)


@click.group("document")
def document_group() -> None:
    """Rich document ingestion (PDF, EPUB, HTML, DJVU)."""
    pass


@document_group.command("index")
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--collection", "-c", default=None,
    help="Target collection name (default: file/directory name)",
)
@click.option(
    "--force", "-f", is_flag=True,
    help="Skip deduplication; re-index everything",
)
@click.option(
    "--strategy", "-s", default=None,
    help="Override chunking strategy (e.g., hierarchical_latex, semantic_cluster)",
)
@click.option(
    "--ocr/--no-ocr", default=True,
    help="Enable/disable OCR enrichment (default: enabled)",
)
@click.option(
    "--recursive", "-r", is_flag=True,
    help="Recursively index rich documents in directory",
)
@click.pass_obj
def index_command(
    ctx: object,
    path: str,
    collection: str | None,
    force: bool,
    strategy: str | None,
    ocr: bool,
    recursive: bool,
) -> None:
    """Index rich documents for semantic search.

    PATH can be a single document file (.pdf, .epub, .html, .djvu)
    or a directory containing rich documents.

    Examples:

    \b
        semantiscan document index paper.pdf
        semantiscan document index paper.pdf -c research
        semantiscan document index ./docs/ -r -c documentation
        semantiscan document index paper.pdf --strategy hierarchical_latex
        semantiscan document index scanned.pdf --ocr
    """
    source_path = Path(path).resolve()
    console = ctx.console  # type: ignore[attr-defined]
    json_output = getattr(ctx, "json_output", False)

    # Resolve collection name
    collection_name = collection or getattr(ctx, "collection", None) or source_path.stem

    # Discover files
    if source_path.is_file():
        if not is_rich_document(source_path):
            console.print(
                f"[red]Not a supported rich document: {source_path.suffix}[/red]\n"
                f"Supported: {', '.join(sorted(RICH_DOCUMENT_EXTENSIONS))}"
            )
            raise SystemExit(1)
        files = [source_path]
    elif source_path.is_dir():
        if recursive:
            files = [
                p for p in source_path.rglob("*")
                if p.is_file() and is_rich_document(p)
            ]
        else:
            files = [
                p for p in source_path.iterdir()
                if p.is_file() and is_rich_document(p)
            ]
        if not files:
            console.print("[yellow]No rich documents found.[/yellow]")
            return
    else:
        console.print(f"[red]Path does not exist: {source_path}[/red]")
        raise SystemExit(1)

    if not json_output:
        from rich.panel import Panel

        plan_text = (
            f"[bold]Document Ingestion[/bold]\n\n"
            f"  Files:      {len(files)}\n"
            f"  Collection: {collection_name}\n"
            f"  Strategy:   {strategy or 'auto'}\n"
            f"  OCR:        {'enabled' if ocr else 'disabled'}\n"
            f"  Force:      {'yes' if force else 'no'}"
        )
        console.print(Panel(plan_text, title="Plan", border_style="blue"))

    # Build config overrides
    config = dict(getattr(ctx, "config", {}))  # type: ignore[arg-type]
    doc_cfg = config.setdefault("document", {})
    if isinstance(doc_cfg, dict):
        ocr_cfg = doc_cfg.setdefault("ocr", {})
        if isinstance(ocr_cfg, dict):
            ocr_cfg["enabled"] = ocr
        chunk_cfg = doc_cfg.setdefault("chunking", {})
        if isinstance(chunk_cfg, dict) and strategy:
            chunk_cfg["chunking_strategy"] = strategy

    async def _run() -> list[dict]:
        from semantiscan.ingestion.orchestrator import RichDocumentIngestor

        ingestor = RichDocumentIngestor(
            embedder=getattr(ctx, "embedder", None),
            storage=getattr(ctx, "storage", None),
            collection=collection_name,
            config=config,
        )

        results = await ingestor.ingest_batch(
            files,
            incremental=not force,
        )
        return [r.to_dict() for r in results]

    try:
        results = asyncio.run(_run())
    except Exception as e:
        console.print(f"[red]Ingestion failed: {e}[/red]")
        logger.exception("Document ingestion failed")
        raise SystemExit(1)

    if json_output:
        import json

        click.echo(json.dumps(results, indent=2))
    else:
        # Summary output
        total_chunks = sum(r.get("chunks_created", 0) for r in results)
        total_stored = sum(r.get("chunks_stored", 0) for r in results)
        total_time = sum(r.get("total_duration_ms", 0) for r in results)
        failed = [r for r in results if not r.get("success", True)]

        console.print(
            f"\n[bold green]Done:[/bold green] "
            f"{len(results)} documents, "
            f"{total_chunks} chunks created, "
            f"{total_stored} stored "
            f"({total_time:.0f}ms)"
        )
        if failed:
            console.print(
                f"[bold red]{len(failed)} document(s) had failures:[/bold red]"
            )
            for r in failed:
                console.print(f"  - {r['source_path']}: {r.get('failed_stages', [])}")


@document_group.command("enrich")
@click.argument("path", type=click.Path(exists=True))
@click.option("--ocr/--no-ocr", default=True, help="Enable OCR enrichment")
@click.option("--lid/--no-lid", default=True, help="Enable language identification")
@click.pass_obj
def enrich_command(
    ctx: object,
    path: str,
    ocr: bool,
    lid: bool,
) -> None:
    """Run enrichment (OCR, language detection) on a document.

    This command extracts and enriches a document without embedding
    or storing.  Useful for previewing extraction quality.

    \b
        semantiscan document enrich paper.pdf
        semantiscan document enrich scanned.pdf --ocr
    """
    source_path = Path(path).resolve()
    console = ctx.console  # type: ignore[attr-defined]

    if not source_path.is_file():
        console.print(f"[red]Not a file: {source_path}[/red]")
        raise SystemExit(1)

    if not is_rich_document(source_path):
        console.print(
            f"[red]Not a supported rich document: {source_path.suffix}[/red]"
        )
        raise SystemExit(1)

    async def _run() -> dict:
        from semantiscan.ingestion.identify import identify
        from semantiscan.ingestion.extractors import (
            HtmlExtractor,
            PdfExtractor,
            EpubExtractor,
            DjvuExtractor,
        )
        from semantiscan.ingestion.models import DocumentFormat
        from semantiscan.ingestion.normalize import normalize

        # Identify
        fmt_info = identify(source_path)
        console.print(
            f"Format: [cyan]{fmt_info.format.value}[/cyan], "
            f"Size: {fmt_info.file_size:,} bytes, "
            f"Hash: {fmt_info.content_hash[:12]}..."
        )

        if fmt_info.is_encrypted:
            console.print("[red]Document is encrypted; cannot extract.[/red]")
            return {"error": "encrypted"}

        # Extract
        extractor_map = {
            DocumentFormat.HTML: HtmlExtractor,
            DocumentFormat.PDF: PdfExtractor,
            DocumentFormat.EPUB: EpubExtractor,
            DocumentFormat.DJVU: DjvuExtractor,
        }
        extractor = extractor_map[fmt_info.format]()
        doc_ir = await extractor.extract(source_path)

        console.print(
            f"Extracted: {len(doc_ir.blocks)} blocks, "
            f"{len(doc_ir.assets)} assets"
        )

        # Normalize
        norm_result = normalize(doc_ir)
        console.print(
            f"Normalized: {len(norm_result.text)} chars, "
            f"{len(norm_result.provenance)} provenance spans"
        )

        return {
            "format": fmt_info.format.value,
            "blocks": len(doc_ir.blocks),
            "assets": len(doc_ir.assets),
            "text_length": len(norm_result.text),
            "provenance_spans": len(norm_result.provenance),
        }

    try:
        info = asyncio.run(_run())
    except Exception as e:
        console.print(f"[red]Enrichment failed: {e}[/red]")
        logger.exception("Document enrichment failed")
        raise SystemExit(1)

    if getattr(ctx, "json_output", False):
        import json

        click.echo(json.dumps(info, indent=2))
