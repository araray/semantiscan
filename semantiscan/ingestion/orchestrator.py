# semantiscan/ingestion/orchestrator.py
"""
RichDocumentIngestor — Pipeline orchestrator for rich document ingestion.

Implements the full 9-stage pipeline:

    IDENTIFY → EXTRACT → NORMALIZE → ENRICH → CHUNK →
    CATALOG → DEDUPLICATE → EMBED → STORE

Each stage is independently fallible per **[PIPE-INV-1]**.  Stage failure
produces a diagnostic record and partial results, never a pipeline abort.

The orchestrator integrates all Phase 1–3 components (extractors,
normalizer, enrichers, chunkers) and provides the bridge between
``DocumentConfig`` and per-stage kwargs.

Usage::

    from semantiscan.ingestion.orchestrator import RichDocumentIngestor

    ingestor = RichDocumentIngestor(
        embedder=embedder,
        storage=vector_store,
        collection="my_docs",
        config=config,
    )
    result = await ingestor.ingest(Path("paper.pdf"))

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §3 (Pipeline)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §17 (Integration)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §18 (Observability)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..events import Event, EventBus, EventType, event_bus as _global_bus
from ..models.chunks import ChunkMetadata, ContentType, ProcessedChunk, RichChunk
from ..protocols import EmbedderProtocol, VectorStoreProtocol
from .chunking import ChunkBudget, chunk_document, select_chunking_strategy
from .identify import FormatInfo, identify, is_rich_document
from .models import DocumentFormat, DocumentIR
from .normalize import NormalizationResult, normalize
from .protocols import (
    BlobStoreProtocol,
    ChartExtractorProtocol,
    ChemistryExtractorProtocol,
    FormulaRecognizerProtocol,
    ImageEmbedderProtocol,
    LanguageIdentifierProtocol,
    OcrEngineProtocol,
    TableExtractorProtocol,
    VisionCaptionerProtocol,
)

logger = logging.getLogger(__name__)


# =============================================================================
# PIPELINE RESULT
# =============================================================================


@dataclass
class StageResult:
    """Result of a single pipeline stage.

    Attributes:
        name: Stage name (e.g., ``"IDENTIFY"``, ``"EXTRACT"``).
        success: Whether the stage completed without errors.
        duration_ms: Stage execution time in milliseconds.
        diagnostics: Diagnostic messages (warnings, info).
        error: Error message if stage failed.
        data: Stage-specific output data.
    """

    name: str
    success: bool = True
    duration_ms: float = 0.0
    diagnostics: list[str] = field(default_factory=list)
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RichDocumentIngestResult:
    """Result of a full rich document ingestion pipeline run.

    Attributes:
        source_path: Path to the source document.
        format: Detected document format.
        content_hash: SHA-256 hash of the source file.
        chunks_created: Number of chunks produced.
        chunks_embedded: Number of chunks successfully embedded.
        chunks_stored: Number of chunks stored in vector store.
        stages: Per-stage results.
        total_duration_ms: Total pipeline execution time.
        success: True if all executed stages succeeded.
        doc_ir: The intermediate representation (if extraction succeeded).
        chunks: Final list of chunks (if chunking succeeded).
    """

    source_path: str = ""
    format: str = ""
    content_hash: str = ""
    chunks_created: int = 0
    chunks_embedded: int = 0
    images_embedded: int = 0
    chunks_stored: int = 0
    stages: list[StageResult] = field(default_factory=list)
    total_duration_ms: float = 0.0
    success: bool = True
    doc_ir: DocumentIR | None = None
    chunks: list[RichChunk] = field(default_factory=list)

    @property
    def failed_stages(self) -> list[str]:
        """Names of stages that failed."""
        return [s.name for s in self.stages if not s.success]

    @property
    def summary(self) -> str:
        """One-line summary of the pipeline run."""
        status = "OK" if self.success else f"FAILED ({', '.join(self.failed_stages)})"
        return (
            f"[{status}] {self.source_path} → {self.format}: "
            f"{self.chunks_created} chunks, {self.chunks_stored} stored "
            f"({self.total_duration_ms:.0f}ms)"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary (JSON-friendly)."""
        return {
            "source_path": self.source_path,
            "format": self.format,
            "content_hash": self.content_hash,
            "chunks_created": self.chunks_created,
            "chunks_embedded": self.chunks_embedded,
            "images_embedded": self.images_embedded,
            "chunks_stored": self.chunks_stored,
            "total_duration_ms": self.total_duration_ms,
            "success": self.success,
            "failed_stages": self.failed_stages,
            "stages": [
                {
                    "name": s.name,
                    "success": s.success,
                    "duration_ms": s.duration_ms,
                    "diagnostics": s.diagnostics,
                    "error": s.error,
                }
                for s in self.stages
            ],
        }


# =============================================================================
# EXTRACTOR DISPATCH
# =============================================================================

#: Format → extractor class mapping (lazy imports to avoid heavy deps at import).
_FORMAT_EXTRACTORS: dict[DocumentFormat, str] = {
    DocumentFormat.HTML: "semantiscan.ingestion.extractors.html_extractor.HtmlExtractor",
    DocumentFormat.PDF: "semantiscan.ingestion.extractors.pdf_extractor.PdfExtractor",
    DocumentFormat.EPUB: "semantiscan.ingestion.extractors.epub_extractor.EpubExtractor",
    DocumentFormat.DJVU: "semantiscan.ingestion.extractors.djvu_extractor.DjvuExtractor",
}


def _get_extractor(fmt: DocumentFormat) -> Any:
    """Lazily import and instantiate the extractor for a format.

    Returns:
        An instance of the format's extractor class.

    Raises:
        ImportError: If the extractor's dependencies are not installed.
    """
    dotpath = _FORMAT_EXTRACTORS[fmt]
    module_path, class_name = dotpath.rsplit(".", 1)
    import importlib

    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls()


# =============================================================================
# ORCHESTRATOR
# =============================================================================


class RichDocumentIngestor:
    """Orchestrates the full 9-stage rich document ingestion pipeline.

    Integrates with the existing ``IndexManager`` — when ``IndexManager``
    encounters a file with a rich document extension, it delegates to
    this class instead of the code-oriented chunking pipeline.

    Constructor arguments are all optional except ``config``.  Missing
    components trigger graceful degradation: without an embedder, the
    EMBED stage is skipped; without a vector store, the STORE stage
    is skipped; without an OCR engine, OCR enrichment is skipped.

    Args:
        embedder: Embedding generator (for Stage 8: EMBED).
        storage: Vector store backend (for Stage 9: STORE).
        collection: Target collection name.
        config: Configuration dict (``AppConfig.document`` section).
        blob_store: Binary asset store (for Stage 9: STORE).
        metadata_store: MetaStore for entities/facts/edges.
        ocr_engine: OCR engine (for Stage 4: ENRICH).
        language_detector: Language identifier (for Stage 4: ENRICH).
        formula_recognizer: Formula recognizer (for Stage 4: ENRICH).
        table_extractor: Table extractor (for Stage 4: ENRICH).
        chart_linearizer: Chart linearizer (for Stage 4: ENRICH).
        vision_captioner: Vision captioner (for Stage 4: ENRICH).
        chemistry_extractor: Chemistry extractor (for Stage 4: ENRICH).
        image_embedder: Image embedder for CLIP/SigLIP (for Stage 8: EMBED).
        event_bus: Event bus for pipeline events.  Defaults to the
            global singleton.

    Pipeline invariants:
        **[PIPE-INV-1]** Every stage is independently fallible.
        **[PIPE-INV-2]** Stages 2–4 are stateless transforms.
        **[PIPE-INV-3]** Enrichment is decoupled from extraction.
        **[PIPE-INV-4]** Network calls occur only in Stage 6.
    """

    def __init__(
        self,
        *,
        embedder: EmbedderProtocol | None = None,
        storage: VectorStoreProtocol | None = None,
        collection: str = "default",
        config: dict[str, Any] | None = None,
        blob_store: BlobStoreProtocol | None = None,
        metadata_store: Any | None = None,
        ocr_engine: OcrEngineProtocol | None = None,
        language_detector: LanguageIdentifierProtocol | None = None,
        formula_recognizer: FormulaRecognizerProtocol | None = None,
        table_extractor: TableExtractorProtocol | None = None,
        chart_linearizer: ChartExtractorProtocol | None = None,
        vision_captioner: VisionCaptionerProtocol | None = None,
        chemistry_extractor: ChemistryExtractorProtocol | None = None,
        image_embedder: ImageEmbedderProtocol | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.embedder = embedder
        self.storage = storage
        self.collection = collection
        self.config = config or {}
        self.blob_store = blob_store
        self.metadata_store = metadata_store
        self.ocr_engine = ocr_engine
        self.language_detector = language_detector
        self.formula_recognizer = formula_recognizer
        self.table_extractor = table_extractor
        self.chart_linearizer = chart_linearizer
        self.vision_captioner = vision_captioner
        self.chemistry_extractor = chemistry_extractor
        self.image_embedder = image_embedder
        self.bus = event_bus or _global_bus

    # -- Public API -----------------------------------------------------------

    async def ingest(
        self,
        path: Path,
        *,
        incremental: bool = True,
        known_hashes: set[str] | None = None,
    ) -> RichDocumentIngestResult:
        """Run the full 9-stage pipeline on a single document.

        Args:
            path: Path to the document file.
            incremental: If True, skip chunks whose content hash is
                already known (via *known_hashes*).
            known_hashes: Set of already-indexed content hashes.
                Used by Stage 7 (DEDUPLICATE).

        Returns:
            :class:`RichDocumentIngestResult` with per-stage diagnostics.
        """
        pipeline_start = time.monotonic()
        result = RichDocumentIngestResult(source_path=str(path))

        # ── Stage 1: IDENTIFY ───────────────────────────────────────────
        fmt_info = await self._stage_identify(path, result)
        if fmt_info is None:
            result.total_duration_ms = _elapsed_ms(pipeline_start)
            return result

        result.format = fmt_info.format.value
        result.content_hash = fmt_info.content_hash

        # Fail-fast: encrypted documents
        if fmt_info.is_encrypted:
            sr = StageResult(
                name="IDENTIFY",
                success=False,
                error=f"Document is encrypted/DRM-protected: {path.name}",
                diagnostics=fmt_info.diagnostics,
            )
            result.stages.append(sr)
            result.success = False
            result.total_duration_ms = _elapsed_ms(pipeline_start)
            self._emit(EventType.DOCUMENT_EXTRACT_FAILED, {
                "path": str(path),
                "reason": "encrypted",
            })
            return result

        # ── Stage 2: EXTRACT ────────────────────────────────────────────
        doc_ir = await self._stage_extract(path, fmt_info, result)
        if doc_ir is None:
            result.total_duration_ms = _elapsed_ms(pipeline_start)
            return result

        result.doc_ir = doc_ir

        # ── Stage 3: NORMALIZE ──────────────────────────────────────────
        norm_result = await self._stage_normalize(doc_ir, result)

        # ── Stage 4: ENRICH ─────────────────────────────────────────────
        await self._stage_enrich(doc_ir, fmt_info, path, result)

        # ── Stage 5: CHUNK ──────────────────────────────────────────────
        chunks = await self._stage_chunk(doc_ir, norm_result, result)
        if not chunks:
            result.total_duration_ms = _elapsed_ms(pipeline_start)
            return result

        result.chunks_created = len(chunks)

        # ── Stage 6: CATALOG (stub — implemented in Phase 6) ────────────
        await self._stage_catalog(doc_ir, result)

        # ── Stage 7: DEDUPLICATE ────────────────────────────────────────
        chunks = await self._stage_deduplicate(chunks, known_hashes, result)

        # ── Stage 8: EMBED ──────────────────────────────────────────────
        embeddings = await self._stage_embed(chunks, result)

        # ── Stage 8b: IMAGE EMBED (optional, §14.2) ────────────────────
        await self._stage_embed_images(doc_ir, result)

        # ── Stage 9: STORE ──────────────────────────────────────────────
        stored_count = await self._stage_store(
            chunks, embeddings, doc_ir, fmt_info, result,
        )
        result.chunks_stored = stored_count
        result.chunks = chunks

        # ── Final ───────────────────────────────────────────────────────
        result.total_duration_ms = _elapsed_ms(pipeline_start)
        result.success = all(s.success for s in result.stages)

        self._emit(EventType.DOCUMENT_INGESTED, {
            "path": str(path),
            "format": fmt_info.format.value,
            "chunks_created": result.chunks_created,
            "chunks_stored": result.chunks_stored,
            "duration_ms": result.total_duration_ms,
            "success": result.success,
        })

        logger.info(result.summary)
        return result

    async def ingest_batch(
        self,
        paths: list[Path],
        *,
        incremental: bool = True,
        known_hashes: set[str] | None = None,
    ) -> list[RichDocumentIngestResult]:
        """Ingest multiple documents sequentially.

        Args:
            paths: List of document file paths.
            incremental: Incremental deduplication flag.
            known_hashes: Pre-populated set of known content hashes.

        Returns:
            List of per-document results.
        """
        results = []
        hashes = set(known_hashes) if known_hashes else set()

        for path in paths:
            r = await self.ingest(
                path, incremental=incremental, known_hashes=hashes,
            )
            # Accumulate chunk hashes for cross-document dedup
            for chunk in r.chunks:
                h = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
                hashes.add(h)
            results.append(r)

        return results

    # -- Stage implementations ------------------------------------------------

    async def _stage_identify(
        self,
        path: Path,
        result: RichDocumentIngestResult,
    ) -> FormatInfo | None:
        """Stage 1: IDENTIFY — format detection, hashing, DRM check."""
        t0 = time.monotonic()
        self._emit(EventType.DOCUMENT_IDENTIFY_STARTED, {
            "path": str(path),
        })

        try:
            info = identify(path, config=self.config)
            sr = StageResult(
                name="IDENTIFY",
                success=True,
                duration_ms=_elapsed_ms(t0),
                diagnostics=info.diagnostics,
                data={
                    "format": info.format.value,
                    "content_hash": info.content_hash,
                    "file_size": info.file_size,
                    "needs_ocr_hint": info.needs_ocr_hint,
                },
            )
            result.stages.append(sr)
            self._emit(EventType.DOCUMENT_IDENTIFY_COMPLETED, {
                "path": str(path),
                "format": info.format.value,
                "content_hash": info.content_hash[:12],
                "duration_ms": sr.duration_ms,
            })
            return info

        except Exception as e:
            sr = StageResult(
                name="IDENTIFY",
                success=False,
                duration_ms=_elapsed_ms(t0),
                error=str(e),
            )
            result.stages.append(sr)
            result.success = False
            logger.error("IDENTIFY failed for %s: %s", path, e)
            return None

    async def _stage_extract(
        self,
        path: Path,
        fmt_info: FormatInfo,
        result: RichDocumentIngestResult,
    ) -> DocumentIR | None:
        """Stage 2: EXTRACT — format-specific extraction to DocumentIR."""
        t0 = time.monotonic()
        self._emit(EventType.DOCUMENT_EXTRACT_STARTED, {
            "path": str(path),
            "format": fmt_info.format.value,
        })

        try:
            extractor = _get_extractor(fmt_info.format)
            doc_ir = await extractor.extract(path, config=self.config)

            sr = StageResult(
                name="EXTRACT",
                success=True,
                duration_ms=_elapsed_ms(t0),
                data={
                    "blocks": len(doc_ir.blocks),
                    "assets": len(doc_ir.assets),
                    "pages": len(doc_ir.pages),
                },
            )
            result.stages.append(sr)
            self._emit(EventType.DOCUMENT_EXTRACT_COMPLETED, {
                "path": str(path),
                "format": fmt_info.format.value,
                "blocks": len(doc_ir.blocks),
                "assets": len(doc_ir.assets),
                "duration_ms": sr.duration_ms,
            })
            return doc_ir

        except Exception as e:
            sr = StageResult(
                name="EXTRACT",
                success=False,
                duration_ms=_elapsed_ms(t0),
                error=str(e),
            )
            result.stages.append(sr)
            result.success = False
            logger.error("EXTRACT failed for %s: %s", path, e)
            self._emit(EventType.DOCUMENT_EXTRACT_FAILED, {
                "path": str(path),
                "format": fmt_info.format.value,
                "error": str(e),
            })
            return None

    async def _stage_normalize(
        self,
        doc_ir: DocumentIR,
        result: RichDocumentIngestResult,
    ) -> NormalizationResult | None:
        """Stage 3: NORMALIZE — DocumentIR → Semantic Markdown."""
        t0 = time.monotonic()

        try:
            # Bridge config → normalize kwargs
            norm_cfg = self.config.get("document", {}).get("normalization", {})
            include_boilerplate = False
            unicode_normalize = True

            if hasattr(norm_cfg, "nfkc_enabled"):
                # Pydantic model access
                unicode_normalize = norm_cfg.nfkc_enabled
            elif isinstance(norm_cfg, dict):
                unicode_normalize = norm_cfg.get("nfkc_enabled", True)

            norm_result = normalize(
                doc_ir,
                include_boilerplate=include_boilerplate,
                unicode_normalize=unicode_normalize,
            )

            sr = StageResult(
                name="NORMALIZE",
                success=True,
                duration_ms=_elapsed_ms(t0),
                data={
                    "text_length": len(norm_result.text),
                    "provenance_spans": len(norm_result.provenance),
                },
            )
            result.stages.append(sr)
            self._emit(EventType.DOCUMENT_NORMALIZE_COMPLETED, {
                "doc_id": doc_ir.doc_id,
                "text_length": len(norm_result.text),
                "duration_ms": sr.duration_ms,
            })
            return norm_result

        except Exception as e:
            sr = StageResult(
                name="NORMALIZE",
                success=False,
                duration_ms=_elapsed_ms(t0),
                error=str(e),
            )
            result.stages.append(sr)
            # NORMALIZE failure is non-fatal: chunking can proceed
            # with fallback (chunkers handle None norm_result).
            logger.warning("NORMALIZE failed for doc %s: %s", doc_ir.doc_id, e)
            return None

    async def _stage_enrich(
        self,
        doc_ir: DocumentIR,
        fmt_info: FormatInfo,
        path: Path,
        result: RichDocumentIngestResult,
    ) -> None:
        """Stage 4: ENRICH — OCR, language detection, and multimodal enrichment.

        This stage is fully optional.  If no OCR engine or language
        detector is configured, the stage is skipped gracefully.
        """
        t0 = time.monotonic()
        diagnostics: list[str] = []
        ocr_stats: dict[str, Any] = {}
        lid_stats: dict[str, Any] = {}

        # Check if enrichment is enabled
        doc_cfg = self.config.get("document", {})
        ocr_cfg = doc_cfg.get("ocr", {})
        lid_cfg = doc_cfg.get("lid", {})

        # OCR enabled?
        ocr_enabled = True
        if hasattr(ocr_cfg, "enabled"):
            ocr_enabled = ocr_cfg.enabled
        elif isinstance(ocr_cfg, dict):
            ocr_enabled = ocr_cfg.get("enabled", True)

        lid_enabled = True
        if hasattr(lid_cfg, "enabled"):
            lid_enabled = lid_cfg.enabled
        elif isinstance(lid_cfg, dict):
            lid_enabled = lid_cfg.get("enabled", True)

        self._emit(EventType.DOCUMENT_ENRICH_STARTED, {
            "doc_id": doc_ir.doc_id,
            "ocr_enabled": ocr_enabled and self.ocr_engine is not None,
            "lid_enabled": lid_enabled and self.language_detector is not None,
        })

        # --- OCR enrichment ---
        if ocr_enabled and self.ocr_engine is not None:
            try:
                from .enrichment.ocr_enricher import enrich_with_ocr

                ocr_stats = await enrich_with_ocr(
                    doc_ir,
                    self.ocr_engine,
                    source_path=path,
                )
                diagnostics.append(
                    f"OCR: {ocr_stats.get('pages_ocrd', 0)} pages, "
                    f"avg confidence {ocr_stats.get('avg_confidence', 0):.3f}"
                )
            except Exception as e:
                diagnostics.append(f"OCR failed (non-fatal): {e}")
                logger.warning("OCR enrichment failed: %s", e)
        elif ocr_enabled and self.ocr_engine is None:
            if fmt_info.needs_ocr_hint:
                diagnostics.append(
                    "OCR recommended but no OCR engine configured"
                )

        # --- Language detection ---
        if lid_enabled and self.language_detector is not None:
            try:
                from .enrichment.ocr_enricher import enrich_with_language_detection

                lid_stats = await enrich_with_language_detection(
                    doc_ir,
                    self.language_detector,
                )
                diagnostics.append(
                    f"LID: primary={lid_stats.get('primary_language', '?')}, "
                    f"{lid_stats.get('blocks_detected', 0)} blocks"
                )
            except Exception as e:
                diagnostics.append(f"LID failed (non-fatal): {e}")
                logger.warning("Language detection failed: %s", e)

        # --- Multimodal asset enrichment (Phase 5 + Phase 7 chemistry) ---
        multimodal_stats: dict[str, Any] = {}
        has_multimodal = any([
            self.formula_recognizer,
            self.table_extractor,
            self.chart_linearizer,
            self.vision_captioner,
            self.chemistry_extractor,
        ])
        if has_multimodal and doc_ir.assets:
            try:
                from .enrichment.multimodal_enricher import MultimodalEnricher

                mm_enricher = MultimodalEnricher(
                    formula_recognizer=self.formula_recognizer,
                    table_extractor=self.table_extractor,
                    chart_linearizer=self.chart_linearizer,
                    vision_captioner=self.vision_captioner,
                    chemistry_extractor=self.chemistry_extractor,
                    event_bus=self.bus,
                )
                mm_result = await mm_enricher.enrich_assets(
                    doc_ir,
                    blob_store=self.blob_store,
                    source_path=path,
                )
                multimodal_stats = mm_result.to_dict()

                parts: list[str] = []
                if mm_result.formulas_recognized:
                    parts.append(f"{mm_result.formulas_recognized} formulas")
                if mm_result.tables_extracted:
                    parts.append(f"{mm_result.tables_extracted} tables")
                if mm_result.charts_linearized:
                    parts.append(f"{mm_result.charts_linearized} charts")
                if mm_result.images_captioned:
                    parts.append(f"{mm_result.images_captioned} images")
                if mm_result.chemicals_recognized:
                    parts.append(f"{mm_result.chemicals_recognized} chemicals")
                if parts:
                    diagnostics.append(
                        f"Multimodal: enriched {', '.join(parts)} "
                        f"from {mm_result.assets_processed} assets"
                    )
                if mm_result.errors:
                    diagnostics.append(
                        f"Multimodal: {len(mm_result.errors)} asset errors"
                    )
            except Exception as e:
                diagnostics.append(f"Multimodal enrichment failed (non-fatal): {e}")
                logger.warning("Multimodal enrichment failed: %s", e)

        sr = StageResult(
            name="ENRICH",
            success=True,  # Enrichment failures are non-fatal
            duration_ms=_elapsed_ms(t0),
            diagnostics=diagnostics,
            data={"ocr": ocr_stats, "lid": lid_stats, "multimodal": multimodal_stats},
        )
        result.stages.append(sr)
        self._emit(EventType.DOCUMENT_ENRICH_COMPLETED, {
            "doc_id": doc_ir.doc_id,
            "duration_ms": sr.duration_ms,
        })

    async def _stage_chunk(
        self,
        doc_ir: DocumentIR,
        norm_result: NormalizationResult | None,
        result: RichDocumentIngestResult,
    ) -> list[RichChunk]:
        """Stage 5: CHUNK — domain-adaptive chunking."""
        t0 = time.monotonic()

        try:
            # Bridge config → ChunkBudget
            budget = self._build_chunk_budget()
            strategy = self._resolve_chunking_strategy(doc_ir)

            chunks = chunk_document(
                doc_ir,
                norm_result,
                strategy=strategy,
                config=self.config,
                budget=budget,
            )

            sr = StageResult(
                name="CHUNK",
                success=True,
                duration_ms=_elapsed_ms(t0),
                data={
                    "strategy": strategy,
                    "chunks_produced": len(chunks),
                },
            )
            result.stages.append(sr)
            self._emit(EventType.DOCUMENT_CHUNK_COMPLETED, {
                "doc_id": doc_ir.doc_id,
                "strategy": strategy,
                "chunks": len(chunks),
                "duration_ms": sr.duration_ms,
            })
            return chunks

        except Exception as e:
            sr = StageResult(
                name="CHUNK",
                success=False,
                duration_ms=_elapsed_ms(t0),
                error=str(e),
            )
            result.stages.append(sr)
            result.success = False
            logger.error("CHUNK failed for doc %s: %s", doc_ir.doc_id, e)
            return []

    async def _stage_catalog(
        self,
        doc_ir: DocumentIR,
        result: RichDocumentIngestResult,
    ) -> None:
        """Stage 6: CATALOG — metadata extraction & web enrichment.

        Extracts bibliographic identifiers (DOI, ISBN, arXiv, PMID) from
        the document text and optionally resolves them via external APIs
        (Crossref, OpenAlex, Open Library, arXiv, NCBI).

        Respects **[PIPE-INV-4]**: all network calls occur only here and
        only when ``allow_internet_access = true`` in config.

        Respects all PRIVACY-RULE-* invariants from §13.3.
        """
        t0 = time.monotonic()
        diagnostics: list[str] = []

        try:
            from .catalog.catalog_annotator import CatalogAnnotator

            # Build enrichment config from document config
            doc_cfg = self.config.get("document", {})
            enrichment_cfg: dict
            if isinstance(doc_cfg, dict):
                enrichment_cfg = doc_cfg.get("enrichment", {})
            else:
                enrichment_cfg = getattr(doc_cfg, "enrichment", {})

            annotator = CatalogAnnotator(config=enrichment_cfg)
            annotation = await annotator.annotate(doc_ir)

            # Identifier extraction event
            if annotation.identifier_result:
                ids = annotation.identifier_result.identifiers
                self._emit(EventType.CATALOG_METADATA_EXTRACTED, {
                    "doc_id": doc_ir.doc_id,
                    "identifiers": ids,
                    "existing_ids": annotation.identifier_result.existing_ids,
                })
                if ids:
                    diagnostics.append(
                        f"Identifiers extracted: {', '.join(ids.keys())}"
                    )
                else:
                    diagnostics.append("No identifiers found in document text")

            # Web enrichment events
            if annotation.internet_enabled:
                successes = [r for r in annotation.web_results if r.success]
                failures = [r for r in annotation.web_results if not r.success]

                for wr in successes:
                    self._emit(EventType.WEB_ENRICHMENT_COMPLETED, {
                        "doc_id": doc_ir.doc_id,
                        "provider": wr.provider,
                        "identifier_type": wr.identifier_type,
                        "identifier_value": wr.identifier_value,
                        "fields_resolved": len(wr.resolved_fields),
                        "cached": wr.cached,
                    })

                for wr in failures:
                    self._emit(EventType.WEB_ENRICHMENT_FAILED, {
                        "doc_id": doc_ir.doc_id,
                        "provider": wr.provider,
                        "identifier_type": wr.identifier_type,
                        "identifier_value": wr.identifier_value,
                        "error": wr.error,
                    })

                diagnostics.append(
                    f"Web enrichment: {len(successes)} succeeded, "
                    f"{len(failures)} failed, "
                    f"{annotation.fields_added} fields added"
                )
            else:
                diagnostics.append("Web enrichment: disabled or unavailable")

            sr = StageResult(
                name="CATALOG",
                success=True,
                duration_ms=_elapsed_ms(t0),
                diagnostics=diagnostics,
                data=annotation.to_dict(),
            )
            result.stages.append(sr)

        except Exception as e:
            sr = StageResult(
                name="CATALOG",
                success=False,
                duration_ms=_elapsed_ms(t0),
                error=str(e),
                diagnostics=diagnostics,
            )
            result.stages.append(sr)
            logger.error(
                "CATALOG failed for doc %s: %s", doc_ir.doc_id, e,
            )

        self._emit(EventType.DOCUMENT_CATALOG_COMPLETED, {
            "doc_id": doc_ir.doc_id,
        })

    async def _stage_deduplicate(
        self,
        chunks: list[RichChunk],
        known_hashes: set[str] | None,
        result: RichDocumentIngestResult,
    ) -> list[RichChunk]:
        """Stage 7: DEDUPLICATE — content hash per chunk, skip known."""
        t0 = time.monotonic()

        if not known_hashes:
            sr = StageResult(
                name="DEDUPLICATE",
                success=True,
                duration_ms=_elapsed_ms(t0),
                data={"input": len(chunks), "output": len(chunks), "deduped": 0},
            )
            result.stages.append(sr)
            return chunks

        kept: list[RichChunk] = []
        deduped = 0
        for chunk in chunks:
            h = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
            if h in known_hashes:
                deduped += 1
            else:
                kept.append(chunk)

        sr = StageResult(
            name="DEDUPLICATE",
            success=True,
            duration_ms=_elapsed_ms(t0),
            data={"input": len(chunks), "output": len(kept), "deduped": deduped},
        )
        result.stages.append(sr)

        if deduped > 0:
            logger.info("Deduplicated %d/%d chunks", deduped, len(chunks))

        return kept

    async def _stage_embed(
        self,
        chunks: list[RichChunk],
        result: RichDocumentIngestResult,
    ) -> list[list[float]]:
        """Stage 8: EMBED — batch embed chunk text."""
        t0 = time.monotonic()

        if not self.embedder:
            sr = StageResult(
                name="EMBED",
                success=True,
                duration_ms=_elapsed_ms(t0),
                diagnostics=["No embedder configured; skipping EMBED stage"],
            )
            result.stages.append(sr)
            return []

        if not chunks:
            sr = StageResult(
                name="EMBED",
                success=True,
                duration_ms=_elapsed_ms(t0),
                data={"embedded": 0},
            )
            result.stages.append(sr)
            return []

        try:
            texts = [c.content for c in chunks]
            embeddings = await self.embedder.embed(texts)
            result.chunks_embedded = len(embeddings)

            sr = StageResult(
                name="EMBED",
                success=True,
                duration_ms=_elapsed_ms(t0),
                data={"embedded": len(embeddings)},
            )
            result.stages.append(sr)
            return embeddings

        except Exception as e:
            sr = StageResult(
                name="EMBED",
                success=False,
                duration_ms=_elapsed_ms(t0),
                error=str(e),
            )
            result.stages.append(sr)
            result.success = False
            logger.error("EMBED failed: %s", e)
            return []

    async def _stage_embed_images(
        self,
        doc_ir: DocumentIR,
        result: RichDocumentIngestResult,
    ) -> None:
        """Stage 8b: IMAGE EMBED — optional CLIP/SigLIP image embeddings.

        Computes image embeddings for document assets and stores them
        in a separate vector collection (``{collection}_images``).
        Only runs if an ``image_embedder`` is configured.

        This is a separate sub-stage that does not affect the text
        embedding pipeline.  Failures are non-fatal.
        """
        if self.image_embedder is None:
            return

        if not doc_ir.assets:
            return

        t0 = time.monotonic()
        diagnostics: list[str] = []

        try:
            from .enrichment.image_embedder import ClipImageEmbedder

            # Use embed_assets if available (ClipImageEmbedder provides it)
            if hasattr(self.image_embedder, "embed_assets"):
                img_results, img_stats = await self.image_embedder.embed_assets(
                    doc_ir,
                    blob_store=self.blob_store,
                )
            else:
                # Fallback: skip if protocol doesn't have embed_assets
                diagnostics.append(
                    "Image embedder does not support embed_assets; skipped"
                )
                sr = StageResult(
                    name="IMAGE_EMBED",
                    success=True,
                    duration_ms=_elapsed_ms(t0),
                    diagnostics=diagnostics,
                )
                result.stages.append(sr)
                return

            result.images_embedded = img_stats.assets_embedded

            # Store image embeddings in separate collection
            image_collection = f"{self.collection}_images"
            if self.storage and img_results:
                records = []
                for img_res in img_results:
                    records.append({
                        "id": f"img_{img_res.asset_id}",
                        "document": f"[image:{img_res.asset_id}]",
                        "embedding": img_res.embedding,
                        "metadata": {
                            "asset_id": img_res.asset_id,
                            "doc_id": doc_ir.doc_id,
                            "model": img_res.model,
                            "type": "image_embedding",
                        },
                    })
                try:
                    await self.storage.upsert(
                        collection=image_collection,
                        items=records,
                    )
                    diagnostics.append(
                        f"Image embeddings: {len(records)} stored in "
                        f"'{image_collection}'"
                    )
                except Exception as e:
                    diagnostics.append(
                        f"Image embedding storage failed: {e}"
                    )
                    logger.warning("Image embedding storage failed: %s", e)

            if img_stats.errors:
                diagnostics.append(
                    f"Image embedding: {len(img_stats.errors)} errors"
                )

            sr = StageResult(
                name="IMAGE_EMBED",
                success=True,
                duration_ms=_elapsed_ms(t0),
                data=img_stats.to_dict(),
                diagnostics=diagnostics,
            )
            result.stages.append(sr)

        except Exception as e:
            sr = StageResult(
                name="IMAGE_EMBED",
                success=True,  # Non-fatal — image embedding is optional
                duration_ms=_elapsed_ms(t0),
                diagnostics=[f"Image embedding failed (non-fatal): {e}"],
            )
            result.stages.append(sr)
            logger.warning("Image embedding failed: %s", e)

    async def _stage_store(
        self,
        chunks: list[RichChunk],
        embeddings: list[list[float]],
        doc_ir: DocumentIR,
        fmt_info: FormatInfo,
        result: RichDocumentIngestResult,
    ) -> int:
        """Stage 9: STORE — vector store upsert + MetaStore + blob store."""
        t0 = time.monotonic()
        stored = 0
        diagnostics: list[str] = []

        # --- Vector store ---
        if self.storage and embeddings and len(embeddings) == len(chunks):
            try:
                # Decompose chunks + embeddings into parallel lists
                # matching VectorStoreProtocol.add() signature
                ids: list[str] = []
                docs: list[str] = []
                embs: list[list[float]] = []
                metas: list[dict[str, Any]] = []

                for chunk, embedding in zip(chunks, embeddings):
                    storage_dict = chunk.to_storage_dict()
                    ids.append(storage_dict["id"])
                    docs.append(storage_dict["document"])
                    embs.append(embedding)
                    metas.append(storage_dict.get("metadata", {}))

                await self.storage.add(
                    collection=self.collection,
                    ids=ids,
                    embeddings=embs,
                    documents=docs,
                    metadatas=metas,
                )
                stored = len(ids)
                diagnostics.append(f"Vector store: {stored} chunks stored")

                # Emit per-chunk events
                for chunk in chunks:
                    self._emit(EventType.CHUNK_INGESTED, {
                        "chunk_id": chunk.id,
                        "collection": self.collection,
                        "content_type": getattr(chunk, "content_type", ContentType.TEXT).value,
                    })

            except Exception as e:
                diagnostics.append(f"Vector store upsert failed: {e}")
                logger.error("Vector store STORE failed: %s", e)
        elif not self.storage:
            diagnostics.append("No vector store configured; skipping vector upsert")
        elif not embeddings:
            diagnostics.append("No embeddings available; skipping vector upsert")

        # --- Blob store (assets) ---
        if self.blob_store and doc_ir.assets:
            blob_count = 0
            for asset in doc_ir.assets:
                # Assets may have a bytes_ref pointing to local path or
                # pre-existing blob URI.  In Phase 4 we store assets
                # whose bytes_ref is a local file path.
                if asset.bytes_ref and not asset.bytes_ref.startswith("blob://"):
                    try:
                        local_path = Path(asset.bytes_ref)
                        if local_path.is_file():
                            raw_data = local_path.read_bytes()
                            content_type = asset.mime_type or "application/octet-stream"
                            uri = await self.blob_store.put(
                                raw_data,
                                content_type=content_type,
                                metadata={
                                    "asset_id": asset.asset_id,
                                    "doc_id": doc_ir.doc_id,
                                },
                            )
                            asset.bytes_ref = uri  # Update to blob URI
                            blob_count += 1
                            self._emit(EventType.BLOB_STORED, {
                                "asset_id": asset.asset_id,
                                "blob_uri": uri,
                            })
                    except Exception as e:
                        logger.warning(
                            "Blob store failed for asset %s: %s",
                            asset.asset_id, e,
                        )
            if blob_count:
                diagnostics.append(f"Blob store: {blob_count} assets stored")
                self._emit(EventType.ASSET_STORED, {
                    "doc_id": doc_ir.doc_id,
                    "asset_count": blob_count,
                })

        # --- MetaStore entities/facts/edges ---
        if self.metadata_store and stored > 0:
            try:
                await self._store_metastore_entities(
                    doc_ir, chunks, fmt_info,
                )
                diagnostics.append("MetaStore: entities, facts, and edges stored")
            except Exception as e:
                diagnostics.append(f"MetaStore storage failed (non-fatal): {e}")
                logger.warning("MetaStore STORE failed: %s", e)

        sr = StageResult(
            name="STORE",
            success=True,
            duration_ms=_elapsed_ms(t0),
            diagnostics=diagnostics,
            data={"stored": stored},
        )
        result.stages.append(sr)
        return stored

    # -- Config bridge helpers ------------------------------------------------

    def _build_chunk_budget(self) -> ChunkBudget:
        """Bridge ``DocumentChunkingConfig`` → ``ChunkBudget``."""
        doc_cfg = self.config.get("document", {})
        chunk_cfg = doc_cfg.get("chunking", {})

        def _get(key: str, default: Any) -> Any:
            if hasattr(chunk_cfg, key):
                return getattr(chunk_cfg, key)
            elif isinstance(chunk_cfg, dict):
                return chunk_cfg.get(key, default)
            return default

        return ChunkBudget(
            max_tokens=_get("max_tokens", 512),
            min_tokens=_get("min_tokens", 30),
            overlap_tokens=_get("overlap_tokens", 50),
        )

    def _resolve_chunking_strategy(self, doc_ir: DocumentIR) -> str:
        """Bridge config → strategy selection."""
        doc_cfg = self.config.get("document", {})
        chunk_cfg = doc_cfg.get("chunking", {})

        # Check for explicit override
        override = None
        if hasattr(chunk_cfg, "chunking_strategy"):
            override = chunk_cfg.chunking_strategy
        elif isinstance(chunk_cfg, dict):
            override = chunk_cfg.get("chunking_strategy")

        if override:
            return override

        return select_chunking_strategy(doc_ir, self.config)

    # -- MetaStore helper -----------------------------------------------------

    async def _store_metastore_entities(
        self,
        doc_ir: DocumentIR,
        chunks: list[RichChunk],
        fmt_info: FormatInfo,
    ) -> None:
        """Create MetaStore entities, facts, and edges for a document.

        Creates:
          - Document entity with metadata facts.
          - Chunk entities linked to the document via CONTAINS edges.
        """
        if not self.metadata_store:
            return

        # Create document entity
        doc_entities = [{
            "entity_type": "document",
            "natural_key": f"doc:{fmt_info.content_hash}",
        }]
        doc_ids = await self.metadata_store.upsert_entities(doc_entities)
        doc_entity_id = doc_ids[0] if doc_ids else None

        if not doc_entity_id:
            return

        # Document facts
        doc_facts = [
            {
                "entity_id": doc_entity_id,
                "key": "source_path",
                "value": str(doc_ir.source_path),
                "namespace": "document",
            },
            {
                "entity_id": doc_entity_id,
                "key": "format",
                "value": fmt_info.format.value,
                "namespace": "document",
            },
            {
                "entity_id": doc_entity_id,
                "key": "content_hash",
                "value": fmt_info.content_hash,
                "namespace": "document",
            },
        ]
        if doc_ir.catalog.title:
            doc_facts.append({
                "entity_id": doc_entity_id,
                "key": "title",
                "value": doc_ir.catalog.title,
                "namespace": "document",
            })

        await self.metadata_store.put_facts(doc_facts)

        # Chunk entities + edges
        if chunks:
            chunk_entities = [
                {
                    "entity_type": "chunk",
                    "natural_key": f"chunk:{c.id}",
                }
                for c in chunks
            ]
            chunk_ids = await self.metadata_store.upsert_entities(chunk_entities)

            # CONTAINS edges: document → chunk
            edges = [
                {
                    "source_id": doc_entity_id,
                    "target_id": cid,
                    "edge_type": "CONTAINS",
                }
                for cid in chunk_ids
                if cid
            ]
            if edges:
                await self.metadata_store.put_edges(edges)

    # -- Event helper ---------------------------------------------------------

    def _emit(
        self,
        event_type: EventType,
        data: dict[str, Any],
    ) -> None:
        """Emit an event on the bus, swallowing errors."""
        try:
            self.bus.emit(Event(
                event_type=event_type,
                data=data,
                source="ingestion.orchestrator",
            ))
        except Exception:
            pass  # Events are best-effort


# =============================================================================
# MODULE HELPERS
# =============================================================================


def _elapsed_ms(start: float) -> float:
    """Compute elapsed milliseconds since *start*."""
    return round((time.monotonic() - start) * 1000, 2)
