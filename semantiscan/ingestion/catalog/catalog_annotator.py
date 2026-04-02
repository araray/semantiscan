# semantiscan/ingestion/catalog/catalog_annotator.py
"""
Catalog annotator — orchestrates bibliographic metadata enrichment.

Wires together:
    1. Identifier extraction (regex-based, local)
    2. Web resolution (optional, per-provider)
    3. CatalogRecord merging (fill-only, provenance-stamped)

Respects all privacy invariants from §13.3:
    - PRIVACY-RULE-1: Only identifiers sent to APIs
    - PRIVACY-RULE-2: ``allow_internet_access`` kill switch
    - PRIVACY-RULE-3: Per-provider toggles
    - PRIVACY-RULE-4: Rate limiting + caching
    - PRIVACY-RULE-5: No overwrite without provenance

Spec references:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §12 (Cataloging)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §13 (Web Enrichment)

.. versionadded:: 0.40.0
   Phase 6 — Cataloging & Web Enrichment.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from ..models import CatalogRecord, DocumentIR
from .identifier_extractor import (
    IdentifierExtractionResult,
    extract_identifiers,
)
from .web_resolver import (
    BaseWebResolver,
    DEFAULT_RESOLUTION_ORDER,
    ResolvedField,
    ResolutionCache,
    TokenBucketRateLimiter,
    WebResolutionResult,
    create_resolvers,
    has_httpx,
)

logger = logging.getLogger(__name__)

# =============================================================================
# RESULT TYPES
# =============================================================================


@dataclass
class CatalogAnnotationResult:
    """Result of the full catalog annotation process.

    Attributes:
        identifier_result: Result from identifier extraction.
        web_results: Results from web resolution attempts.
        fields_added: Number of new fields added to CatalogRecord.
        fields_skipped: Number of fields skipped (already populated).
        duration_ms: Total annotation time in milliseconds.
        internet_enabled: Whether web enrichment was attempted.
    """

    identifier_result: IdentifierExtractionResult | None = None
    web_results: list[WebResolutionResult] = field(default_factory=list)
    fields_added: int = 0
    fields_skipped: int = 0
    duration_ms: float = 0.0
    internet_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize for diagnostics / event payloads."""
        return {
            "identifiers_extracted": (
                list(self.identifier_result.identifiers.keys())
                if self.identifier_result else []
            ),
            "web_resolutions": len(self.web_results),
            "web_successes": sum(1 for r in self.web_results if r.success),
            "fields_added": self.fields_added,
            "fields_skipped": self.fields_skipped,
            "duration_ms": self.duration_ms,
            "internet_enabled": self.internet_enabled,
        }


# =============================================================================
# MERGING LOGIC
# =============================================================================


def _merge_field(
    catalog: CatalogRecord,
    field_name: str,
    value: Any,
    provenance_entry: dict[str, Any],
) -> bool:
    """Merge a single resolved field into a CatalogRecord.

    **Fill-only semantics:** only populates empty/unset fields.
    If the field is already set, the new value is stored in provenance
    only (as an alternative source) but does NOT overwrite.

    For list fields (authors, subjects, keywords), merges new items
    into the existing list without duplicating.

    Args:
        catalog: Target CatalogRecord.
        field_name: Name of the field to set.
        value: Resolved value.
        provenance_entry: Provenance metadata for the field.

    Returns:
        True if the field was actually updated, False if skipped.
    """
    # Special fields that map to identifiers dict
    if field_name in ("doi", "issn"):
        if field_name not in catalog.identifiers or not catalog.identifiers[field_name]:
            catalog.identifiers[field_name] = value
            catalog.provenance[f"identifiers.{field_name}"] = provenance_entry
            return True
        return False

    # Skip fields that don't exist on CatalogRecord
    # (e.g., container_title is informational, not a direct field)
    if field_name == "container_title":
        # Store in provenance only
        catalog.provenance[field_name] = provenance_entry
        return False

    if not hasattr(catalog, field_name):
        logger.debug("Skipping unknown field: %s", field_name)
        return False

    current = getattr(catalog, field_name)

    # List fields: merge new items
    if isinstance(current, list):
        if isinstance(value, list):
            existing_set = set(str(v).lower() for v in current)
            added = 0
            for item in value:
                if str(item).lower() not in existing_set:
                    current.append(item)
                    existing_set.add(str(item).lower())
                    added += 1
            if added > 0:
                catalog.provenance[field_name] = provenance_entry
                return True
            return False
        return False

    # Scalar fields: fill only if empty
    if current is None or current == "" or current == 0:
        setattr(catalog, field_name, value)
        catalog.provenance[field_name] = provenance_entry
        return True

    # Already set — record alternative in provenance only
    alt_key = f"{field_name}.__alt__{provenance_entry.get('source', 'unknown')}"
    catalog.provenance[alt_key] = {
        **provenance_entry,
        "alternative_value": value,
    }
    return False


def _merge_resolved_fields(
    catalog: CatalogRecord,
    fields: list[ResolvedField],
) -> tuple[int, int]:
    """Merge a list of resolved fields into a CatalogRecord.

    Args:
        catalog: Target CatalogRecord.
        fields: Resolved fields from web resolution.

    Returns:
        Tuple of (fields_added, fields_skipped).
    """
    added = 0
    skipped = 0
    for rf in fields:
        prov = {
            "source": rf.source,
            "retrieved_at": rf.retrieved_at,
            "evidence": rf.evidence,
            "confidence": rf.confidence,
        }
        if _merge_field(catalog, rf.field_name, rf.value, prov):
            added += 1
        else:
            skipped += 1
    return added, skipped


# =============================================================================
# CATALOG ANNOTATOR
# =============================================================================


class CatalogAnnotator:
    """Orchestrates the full catalog annotation process.

    1. Extracts identifiers from document text (always — no network).
    2. Merges extracted identifiers into ``CatalogRecord.identifiers``.
    3. If ``allow_internet_access`` is True and ``httpx`` is installed,
       resolves identifiers via configured web providers.
    4. Merges resolved metadata into ``CatalogRecord`` (fill-only).

    Args:
        config: Document enrichment config section
            (``config["document"]["enrichment"]``).
        resolvers: Pre-built resolver instances (optional — if None,
            built from config when needed).
        rate_limiter: Shared rate limiter (optional).
        cache: Shared resolution cache (optional).

    Example::

        annotator = CatalogAnnotator(config=enrichment_config)
        result = await annotator.annotate(doc_ir)
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        resolvers: dict[str, BaseWebResolver] | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        cache: ResolutionCache | None = None,
    ) -> None:
        self._config = config or {}
        self._rate_limiter = rate_limiter
        self._cache = cache
        self._resolvers = resolvers

    @property
    def allow_internet(self) -> bool:
        """Check if internet access is allowed (PRIVACY-RULE-2)."""
        cfg = self._config
        if isinstance(cfg, dict):
            return cfg.get("allow_internet_access", False)
        return getattr(cfg, "allow_internet_access", False)

    def _get_resolvers(self) -> dict[str, BaseWebResolver]:
        """Lazily build resolvers from config."""
        if self._resolvers is not None:
            return self._resolvers
        if not has_httpx():
            logger.warning(
                "httpx not installed — web enrichment disabled. "
                "Install with: pip install httpx"
            )
            return {}
        self._resolvers = create_resolvers(
            config=self._config,
            rate_limiter=self._rate_limiter,
            cache=self._cache,
        )
        return self._resolvers

    async def annotate(
        self,
        doc_ir: DocumentIR,
    ) -> CatalogAnnotationResult:
        """Run the full catalog annotation pipeline.

        Args:
            doc_ir: Document to annotate.  Its ``catalog`` field
                will be mutated in-place.

        Returns:
            :class:`CatalogAnnotationResult` with extraction and
            resolution details.
        """
        t0 = time.monotonic()
        result = CatalogAnnotationResult()

        # ── Step 1: Extract identifiers (always local, no network) ──
        id_result = extract_identifiers(doc_ir)
        result.identifier_result = id_result

        # Merge extracted identifiers into catalog
        catalog = doc_ir.catalog
        for id_type, id_value in id_result.identifiers.items():
            if id_type not in catalog.identifiers or not catalog.identifiers[id_type]:
                catalog.identifiers[id_type] = id_value
                catalog.provenance[f"identifiers.{id_type}"] = {
                    "source": "identifier_extraction",
                    "evidence": f"regex:{id_type}",
                    "confidence": next(
                        (m.confidence for m in id_result.matches
                         if m.id_type == id_type and m.value == id_value),
                        0.9,
                    ),
                }

        logger.debug(
            "Identifier extraction: %s",
            list(id_result.identifiers.keys()),
        )

        # ── Step 2: Web resolution (if enabled) ────────────────────
        if not self.allow_internet:
            logger.debug("Internet access disabled — skipping web enrichment")
            result.duration_ms = (time.monotonic() - t0) * 1000
            return result

        if not has_httpx():
            logger.debug("httpx not installed — skipping web enrichment")
            result.duration_ms = (time.monotonic() - t0) * 1000
            return result

        result.internet_enabled = True
        resolvers = self._get_resolvers()
        if not resolvers:
            logger.debug("No resolvers configured — skipping web enrichment")
            result.duration_ms = (time.monotonic() - t0) * 1000
            return result

        # Resolve each identifier type via configured providers
        all_ids = id_result.all_identifiers
        total_added = 0
        total_skipped = 0

        for id_type, id_value in all_ids.items():
            provider_order = DEFAULT_RESOLUTION_ORDER.get(id_type, [])
            for provider_name in provider_order:
                resolver = resolvers.get(provider_name)
                if resolver is None:
                    continue
                if id_type not in resolver.supported_id_types:
                    continue

                web_result = await resolver.resolve(id_type, id_value)
                result.web_results.append(web_result)

                if web_result.success and web_result.resolved_fields:
                    added, skipped = _merge_resolved_fields(
                        catalog, web_result.resolved_fields,
                    )
                    total_added += added
                    total_skipped += skipped
                    # Stop after first successful resolution for this ID
                    break

        result.fields_added = total_added
        result.fields_skipped = total_skipped
        result.duration_ms = (time.monotonic() - t0) * 1000

        logger.info(
            "Catalog annotation: %d fields added, %d skipped, %d web calls "
            "(%d successful) in %.1fms",
            total_added,
            total_skipped,
            len(result.web_results),
            sum(1 for r in result.web_results if r.success),
            result.duration_ms,
        )

        return result
