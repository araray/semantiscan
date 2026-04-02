# semantiscan/ingestion/catalog/__init__.py
"""
Metadata extraction, identifier resolution, and web enrichment.

Public API:

    - :func:`extract_identifiers` — regex-based DOI/ISBN/arXiv/PMID extraction
    - :class:`CatalogAnnotator` — full catalog annotation pipeline
    - :func:`create_resolvers` — build web resolver instances from config
    - Result types: :class:`IdentifierExtractionResult`,
      :class:`CatalogAnnotationResult`, :class:`WebResolutionResult`

.. versionadded:: 0.40.0
   Phase 0 package skeleton.

.. versionchanged:: 0.40.0
   Phase 6 implementation: identifier extraction, web resolution,
   catalog annotation.
"""

from .catalog_annotator import (
    CatalogAnnotationResult,
    CatalogAnnotator,
)
from .identifier_extractor import (
    IdentifierExtractionResult,
    IdentifierMatch,
    extract_identifiers,
)
from .web_resolver import (
    ArxivResolver,
    BaseWebResolver,
    CrossrefResolver,
    DEFAULT_RESOLUTION_ORDER,
    NcbiResolver,
    OpenAlexResolver,
    OpenLibraryResolver,
    ResolutionCache,
    ResolvedField,
    TokenBucketRateLimiter,
    WebResolutionResult,
    create_resolvers,
    has_httpx,
)

__all__ = [
    # Identifier extraction
    "extract_identifiers",
    "IdentifierExtractionResult",
    "IdentifierMatch",
    # Catalog annotation
    "CatalogAnnotator",
    "CatalogAnnotationResult",
    # Web resolution
    "create_resolvers",
    "has_httpx",
    "BaseWebResolver",
    "CrossrefResolver",
    "OpenAlexResolver",
    "OpenLibraryResolver",
    "ArxivResolver",
    "NcbiResolver",
    "TokenBucketRateLimiter",
    "ResolutionCache",
    "WebResolutionResult",
    "ResolvedField",
    "DEFAULT_RESOLUTION_ORDER",
]
