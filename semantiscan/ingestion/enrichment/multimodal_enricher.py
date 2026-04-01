# semantiscan/ingestion/enrichment/multimodal_enricher.py
"""
Multimodal enrichment dispatcher for DocumentIR assets.

Routes each :class:`~semantiscan.ingestion.models.Asset` to the
appropriate enrichment engine based on its ``AssetKind``:

- ``FORMULA_IMAGE`` → FormulaRecognizerProtocol → ``derived.latex``
- ``TABLE_IMAGE`` → TableExtractorProtocol → ``derived.structured_table``
- ``CHART`` → ChartExtractorProtocol → ``derived.chart_table``
- ``CHEMICAL_STRUCTURE`` → ChemistryExtractorProtocol → ``derived.smiles``
- ``IMAGE``, ``DIAGRAM``, ``COVER`` → VisionCaptionerProtocol → ``derived.description``

All enrichers are optional.  Missing engines produce no-op results with
diagnostic messages.  This keeps the pipeline robust at every capability
level (§19 Graceful Degradation Matrix).

The dispatcher also emits per-asset events (§18.1):
``FORMULA_EXTRACTED``, ``TABLE_EXTRACTED``, ``CHART_LINEARIZED``,
``IMAGE_CAPTIONED``, ``CHEMICAL_RECOGNIZED``.

Usage::

    from semantiscan.ingestion.enrichment.multimodal_enricher import (
        MultimodalEnricher,
    )

    enricher = MultimodalEnricher(
        formula_recognizer=formula_engine,
        table_extractor=table_engine,
        chart_linearizer=chart_engine,
        vision_captioner=captioner,
        event_bus=bus,
    )
    stats = await enricher.enrich_assets(doc_ir, blob_store=blob_store)

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7 (Multimodal Content)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.6 (Asset Processing)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §18.1 (Events)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from semantiscan.events import Event, EventBus, EventType, event_bus as _global_bus
from semantiscan.ingestion.models import (
    Asset,
    AssetKind,
    DocumentIR,
)
from semantiscan.ingestion.protocols import (
    BlobStoreProtocol,
    CaptionResult,
    ChartResult,
    ChemResult,
    FormulaResult,
    TableResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enrichment statistics
# ---------------------------------------------------------------------------


@dataclass
class MultimodalEnrichStats:
    """Statistics from a multimodal enrichment run.

    Attributes:
        assets_processed: Total assets attempted.
        formulas_recognized: Successful formula extractions.
        tables_extracted: Successful table extractions.
        charts_linearized: Successful chart linearizations.
        images_captioned: Successful image captionings.
        chemicals_recognized: Successful chemical structure extractions.
        errors: List of ``(asset_id, error_message)`` pairs.
        duration_ms: Total enrichment time in milliseconds.
    """

    assets_processed: int = 0
    formulas_recognized: int = 0
    tables_extracted: int = 0
    charts_linearized: int = 0
    images_captioned: int = 0
    chemicals_recognized: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "assets_processed": self.assets_processed,
            "formulas_recognized": self.formulas_recognized,
            "tables_extracted": self.tables_extracted,
            "charts_linearized": self.charts_linearized,
            "images_captioned": self.images_captioned,
            "chemicals_recognized": self.chemicals_recognized,
            "error_count": len(self.errors),
            "duration_ms": self.duration_ms,
        }


# ---------------------------------------------------------------------------
# Asset kind → enrichment dispatch groups
# ---------------------------------------------------------------------------

#: Asset kinds routed to the formula recognizer.
_FORMULA_KINDS: frozenset[AssetKind] = frozenset({AssetKind.FORMULA_IMAGE})

#: Asset kinds routed to the table extractor.
_TABLE_KINDS: frozenset[AssetKind] = frozenset({AssetKind.TABLE_IMAGE})

#: Asset kinds routed to the chart linearizer.
_CHART_KINDS: frozenset[AssetKind] = frozenset({AssetKind.CHART})

#: Asset kinds routed to the chemistry extractor.
_CHEMISTRY_KINDS: frozenset[AssetKind] = frozenset({AssetKind.CHEMICAL_STRUCTURE})

#: Asset kinds routed to the general vision captioner.
_CAPTION_KINDS: frozenset[AssetKind] = frozenset({
    AssetKind.IMAGE,
    AssetKind.DIAGRAM,
    AssetKind.COVER,
    AssetKind.VECTOR_DRAWING,
})


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


class MultimodalEnricher:
    """Dispatches assets to appropriate enrichment engines.

    All engine parameters are optional.  Missing engines cause graceful
    skip with a diagnostic log message.

    Args:
        formula_recognizer: FormulaRecognizerProtocol implementation.
        table_extractor: TableExtractorProtocol implementation.
        chart_linearizer: ChartExtractorProtocol implementation.
        vision_captioner: VisionCaptionerProtocol implementation.
        chemistry_extractor: ChemistryExtractorProtocol implementation.
        event_bus: Event bus for per-asset events.
    """

    def __init__(
        self,
        *,
        formula_recognizer: Any | None = None,
        table_extractor: Any | None = None,
        chart_linearizer: Any | None = None,
        vision_captioner: Any | None = None,
        chemistry_extractor: Any | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.formula_recognizer = formula_recognizer
        self.table_extractor = table_extractor
        self.chart_linearizer = chart_linearizer
        self.vision_captioner = vision_captioner
        self.chemistry_extractor = chemistry_extractor
        self.bus = event_bus or _global_bus

    @property
    def has_any_engine(self) -> bool:
        """Return True if at least one enrichment engine is configured."""
        return any([
            self.formula_recognizer,
            self.table_extractor,
            self.chart_linearizer,
            self.vision_captioner,
            self.chemistry_extractor,
        ])

    # -- Public API --------------------------------------------------------

    async def enrich_assets(
        self,
        doc_ir: DocumentIR,
        *,
        blob_store: BlobStoreProtocol | None = None,
        source_path: Path | None = None,
    ) -> MultimodalEnrichStats:
        """Run multimodal enrichment on all assets in a DocumentIR.

        Iterates over ``doc_ir.assets``, dispatches each to the
        appropriate engine based on ``asset.kind``, and populates
        ``asset.derived`` fields with results.

        Args:
            doc_ir: The DocumentIR to enrich (modified in place).
            blob_store: Optional blob store for retrieving asset bytes.
            source_path: Optional source file path for diagnostics.

        Returns:
            :class:`MultimodalEnrichStats` with counts and errors.
        """
        t0 = time.monotonic()
        stats = MultimodalEnrichStats()

        for asset in doc_ir.assets:
            stats.assets_processed += 1

            # Resolve asset bytes
            image_bytes = await self._resolve_asset_bytes(
                asset, blob_store=blob_store, source_path=source_path,
            )
            if image_bytes is None:
                stats.errors.append(
                    (asset.asset_id, "Could not resolve asset bytes")
                )
                continue

            # Dispatch by asset kind
            try:
                if asset.kind in _FORMULA_KINDS:
                    await self._enrich_formula(asset, image_bytes, stats)
                elif asset.kind in _TABLE_KINDS:
                    await self._enrich_table(asset, image_bytes, stats)
                elif asset.kind in _CHART_KINDS:
                    await self._enrich_chart(asset, image_bytes, stats)
                elif asset.kind in _CHEMISTRY_KINDS:
                    await self._enrich_chemistry(asset, image_bytes, stats)
                elif asset.kind in _CAPTION_KINDS:
                    await self._enrich_caption(asset, image_bytes, stats)
                else:
                    # Unknown kind: try general captioning as fallback
                    if self.vision_captioner is not None:
                        await self._enrich_caption(asset, image_bytes, stats)
                    else:
                        logger.debug(
                            "No enricher for asset kind=%s (asset_id=%s)",
                            asset.kind, asset.asset_id,
                        )
            except Exception as e:
                logger.warning(
                    "Enrichment failed for asset %s: %s",
                    asset.asset_id, e,
                )
                stats.errors.append((asset.asset_id, str(e)))

        stats.duration_ms = (time.monotonic() - t0) * 1000
        return stats

    # -- Per-kind enrichment -----------------------------------------------

    async def _enrich_formula(
        self, asset: Asset, image_bytes: bytes, stats: MultimodalEnrichStats,
    ) -> None:
        """Enrich a FORMULA_IMAGE asset."""
        if self.formula_recognizer is None:
            logger.debug("Formula recognizer not configured; skipping %s", asset.asset_id)
            return

        result: FormulaResult = await self.formula_recognizer.recognize(image_bytes)

        if result.latex:
            asset.derived.latex = result.latex
            asset.derived.mathml = result.mathml
            asset.derived.confidence = max(
                asset.derived.confidence, result.confidence,
            )
            stats.formulas_recognized += 1

            self._emit(EventType.FORMULA_EXTRACTED, {
                "asset_id": asset.asset_id,
                "latex_length": len(result.latex),
                "confidence": result.confidence,
            })

    async def _enrich_table(
        self, asset: Asset, image_bytes: bytes, stats: MultimodalEnrichStats,
    ) -> None:
        """Enrich a TABLE_IMAGE asset."""
        if self.table_extractor is None:
            logger.debug("Table extractor not configured; skipping %s", asset.asset_id)
            return

        result: TableResult = await self.table_extractor.extract_table(image_bytes)

        if result.rows or result.markdown:
            asset.derived.structured_table = result.rows if result.rows else None
            asset.derived.chart_table = result.markdown  # reuse Markdown field
            asset.derived.confidence = max(
                asset.derived.confidence, result.confidence,
            )
            stats.tables_extracted += 1

            self._emit(EventType.TABLE_EXTRACTED, {
                "asset_id": asset.asset_id,
                "rows": len(result.rows),
                "confidence": result.confidence,
            })

    async def _enrich_chart(
        self, asset: Asset, image_bytes: bytes, stats: MultimodalEnrichStats,
    ) -> None:
        """Enrich a CHART asset."""
        if self.chart_linearizer is None:
            logger.debug("Chart linearizer not configured; skipping %s", asset.asset_id)
            return

        result: ChartResult = await self.chart_linearizer.linearize(image_bytes)

        if result.table_text or result.description:
            asset.derived.chart_table = result.table_text
            asset.derived.description = result.description
            asset.derived.confidence = max(
                asset.derived.confidence, result.confidence,
            )
            # Store chart type in asset properties
            if result.chart_type:
                asset.properties["chart_type"] = result.chart_type
            stats.charts_linearized += 1

            self._emit(EventType.CHART_LINEARIZED, {
                "asset_id": asset.asset_id,
                "chart_type": result.chart_type,
                "confidence": result.confidence,
            })

    async def _enrich_chemistry(
        self, asset: Asset, image_bytes: bytes, stats: MultimodalEnrichStats,
    ) -> None:
        """Enrich a CHEMICAL_STRUCTURE asset."""
        if self.chemistry_extractor is None:
            logger.debug("Chemistry extractor not configured; skipping %s", asset.asset_id)
            return

        result: ChemResult = await self.chemistry_extractor.recognize(image_bytes)

        if result.smiles:
            asset.derived.smiles = result.smiles
            asset.derived.iupac_name = result.iupac_name
            asset.derived.confidence = max(
                asset.derived.confidence, result.confidence,
            )
            stats.chemicals_recognized += 1

            self._emit(EventType.CHEMICAL_RECOGNIZED, {
                "asset_id": asset.asset_id,
                "smiles": result.smiles,
                "confidence": result.confidence,
            })

    async def _enrich_caption(
        self, asset: Asset, image_bytes: bytes, stats: MultimodalEnrichStats,
    ) -> None:
        """Enrich an IMAGE/DIAGRAM/COVER asset with VLM captioning."""
        if self.vision_captioner is None:
            logger.debug("Vision captioner not configured; skipping %s", asset.asset_id)
            return

        result: CaptionResult = await self.vision_captioner.caption(image_bytes)

        if result.caption:
            asset.derived.description = result.caption
            asset.derived.confidence = max(
                asset.derived.confidence, result.confidence,
            )
            stats.images_captioned += 1

            self._emit(EventType.IMAGE_CAPTIONED, {
                "asset_id": asset.asset_id,
                "caption_length": len(result.caption),
                "confidence": result.confidence,
                "model": result.model,
            })

    # -- Asset byte resolution ---------------------------------------------

    async def _resolve_asset_bytes(
        self,
        asset: Asset,
        *,
        blob_store: BlobStoreProtocol | None = None,
        source_path: Path | None = None,
    ) -> bytes | None:
        """Resolve asset bytes from blob store or local filesystem.

        Resolution cascade:
            1. Blob store URI (``blob://...``) → blob_store.get().
            2. Local file path → read from filesystem.
            3. ``None`` if bytes_ref is empty or unresolvable.

        Args:
            asset: The asset to resolve.
            blob_store: Optional blob store.
            source_path: Source document path for relative resolution.

        Returns:
            Raw bytes, or ``None`` if unresolvable.
        """
        ref = asset.bytes_ref
        if not ref:
            return None

        # Blob store URI
        if ref.startswith("blob://") and blob_store is not None:
            return await blob_store.get(ref)

        # Local file path
        try:
            path = Path(ref)
            if not path.is_absolute() and source_path is not None:
                path = source_path.parent / path

            if path.exists():
                return path.read_bytes()
        except (OSError, ValueError) as e:
            logger.debug("Failed to read asset bytes from %s: %s", ref, e)

        return None

    # -- Event emission ----------------------------------------------------

    def _emit(self, event_type: EventType, data: dict[str, Any]) -> None:
        """Emit an event on the configured event bus."""
        self.bus.emit(Event(
            event_type=event_type,
            source="multimodal_enricher",
            data=data,
        ))
