# semantiscan/ingestion/catalog/web_resolver.py
"""
Async web resolution adapters for bibliographic metadata enrichment.

Each adapter resolves a specific identifier type against an authoritative
external API and returns normalized metadata with provenance stamps.

**Privacy invariants (§13.3):**
    - **PRIVACY-RULE-1:** Only identifiers and minimal title/author strings
      are sent to external APIs.  **Never** raw document text.
    - **PRIVACY-RULE-2:** Global kill switch (``allow_internet_access``).
    - **PRIVACY-RULE-3:** Per-provider toggles.
    - **PRIVACY-RULE-4:** Rate limiting + in-memory cache with TTL.
    - **PRIVACY-RULE-5:** No metadata overwrite without provenance.

Spec references:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §13 (Web Enrichment)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §13.3 (Privacy)

.. versionadded:: 0.40.0
   Phase 6 — Cataloging & Web Enrichment.
"""

from __future__ import annotations

import asyncio
import logging
import time
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# =============================================================================
# AVAILABILITY
# =============================================================================

def has_httpx() -> bool:
    """Check if ``httpx`` is installed."""
    try:
        import httpx  # noqa: F401
        return True
    except ImportError:
        return False


# =============================================================================
# RESULT TYPES
# =============================================================================


@dataclass
class ResolvedField:
    """A single resolved metadata field with provenance.

    Attributes:
        field_name: Target field on :class:`CatalogRecord`
            (e.g., ``"title"``, ``"authors"``).
        value: Resolved value.
        source: Provider name (e.g., ``"crossref"``, ``"openlibrary"``).
        retrieved_at: ISO 8601 timestamp of resolution.
        evidence: Identifier or query used for resolution.
        confidence: Resolution confidence (0.0–1.0).
    """

    field_name: str
    value: Any
    source: str
    retrieved_at: str
    evidence: str
    confidence: float = 0.9


@dataclass
class WebResolutionResult:
    """Result of a web resolution attempt for a single identifier.

    Attributes:
        provider: Provider name.
        identifier_type: Type of identifier resolved.
        identifier_value: Value of the identifier.
        resolved_fields: List of resolved metadata fields.
        success: Whether the resolution succeeded.
        error: Error message if failed.
        cached: Whether the result came from cache.
        duration_ms: Resolution time in milliseconds.
    """

    provider: str
    identifier_type: str
    identifier_value: str
    resolved_fields: list[ResolvedField] = field(default_factory=list)
    success: bool = False
    error: str = ""
    cached: bool = False
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize for diagnostics / event payloads."""
        return {
            "provider": self.provider,
            "identifier_type": self.identifier_type,
            "identifier_value": self.identifier_value,
            "fields_resolved": len(self.resolved_fields),
            "success": self.success,
            "error": self.error,
            "cached": self.cached,
            "duration_ms": self.duration_ms,
        }


# =============================================================================
# RATE LIMITER
# =============================================================================


class TokenBucketRateLimiter:
    """Simple async token-bucket rate limiter.

    Allows up to ``max_rpm`` requests per minute with burst capacity.

    Args:
        max_rpm: Maximum requests per minute.
    """

    def __init__(self, max_rpm: int = 10) -> None:
        self._max_rpm = max(1, max_rpm)
        self._interval = 60.0 / self._max_rpm
        self._last_request: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request token is available."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            if elapsed < self._interval:
                await asyncio.sleep(self._interval - elapsed)
            self._last_request = time.monotonic()


# =============================================================================
# CACHE
# =============================================================================


@dataclass
class _CacheEntry:
    """In-memory cache entry with TTL."""

    result: WebResolutionResult
    expires_at: float


class ResolutionCache:
    """In-memory LRU-ish cache for web resolution results.

    Keyed by ``(provider, identifier_type, identifier_value)``.
    Entries expire after ``ttl_hours``.

    Args:
        ttl_hours: Time-to-live in hours (default 720 = 30 days).
        max_entries: Maximum number of cached entries.
    """

    def __init__(
        self,
        ttl_hours: float = 720.0,
        max_entries: int = 1000,
    ) -> None:
        self._ttl_seconds = ttl_hours * 3600.0
        self._max_entries = max_entries
        self._store: dict[str, _CacheEntry] = {}

    def _key(self, provider: str, id_type: str, id_value: str) -> str:
        """Build cache key."""
        return f"{provider}:{id_type}:{id_value}"

    def get(
        self, provider: str, id_type: str, id_value: str,
    ) -> WebResolutionResult | None:
        """Retrieve a cached result if present and not expired."""
        key = self._key(provider, id_type, id_value)
        entry = self._store.get(key)
        if entry is None:
            return None
        if time.monotonic() > entry.expires_at:
            del self._store[key]
            return None
        # Mark as cached
        cached_result = entry.result
        cached_result.cached = True
        return cached_result

    def put(
        self,
        provider: str,
        id_type: str,
        id_value: str,
        result: WebResolutionResult,
    ) -> None:
        """Store a resolution result in the cache."""
        # Simple eviction: if at capacity, remove oldest
        if len(self._store) >= self._max_entries:
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]
        key = self._key(provider, id_type, id_value)
        self._store[key] = _CacheEntry(
            result=result,
            expires_at=time.monotonic() + self._ttl_seconds,
        )

    def clear(self) -> None:
        """Clear all cached entries."""
        self._store.clear()

    @property
    def size(self) -> int:
        """Number of cached entries."""
        return len(self._store)


# =============================================================================
# BASE RESOLVER
# =============================================================================


class BaseWebResolver(ABC):
    """Abstract base for web resolution adapters.

    Subclasses implement ``_resolve_impl`` with the actual HTTP call
    and response parsing.

    Args:
        rate_limiter: Shared rate limiter instance.
        cache: Shared resolution cache.
    """

    provider_name: str = "unknown"
    supported_id_types: frozenset[str] = frozenset()

    def __init__(
        self,
        rate_limiter: TokenBucketRateLimiter | None = None,
        cache: ResolutionCache | None = None,
    ) -> None:
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter()
        self._cache = cache or ResolutionCache()

    async def resolve(
        self,
        id_type: str,
        id_value: str,
    ) -> WebResolutionResult:
        """Resolve an identifier via this provider.

        Checks cache first, then rate-limits and calls the API.

        Args:
            id_type: Identifier type.
            id_value: Identifier value.

        Returns:
            :class:`WebResolutionResult`.
        """
        # Cache check
        cached = self._cache.get(self.provider_name, id_type, id_value)
        if cached is not None:
            logger.debug(
                "Cache hit: %s %s=%s", self.provider_name, id_type, id_value,
            )
            return cached

        # Rate limit
        await self._rate_limiter.acquire()

        t0 = time.monotonic()
        try:
            result = await self._resolve_impl(id_type, id_value)
            result.duration_ms = (time.monotonic() - t0) * 1000
            if result.success:
                self._cache.put(self.provider_name, id_type, id_value, result)
            return result
        except Exception as e:
            elapsed = (time.monotonic() - t0) * 1000
            logger.warning(
                "%s resolution failed for %s=%s: %s",
                self.provider_name, id_type, id_value, e,
            )
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error=str(e),
                duration_ms=elapsed,
            )

    @abstractmethod
    async def _resolve_impl(
        self,
        id_type: str,
        id_value: str,
    ) -> WebResolutionResult:
        """Provider-specific resolution logic.

        Subclasses must implement this method.
        """
        ...

    def _now_iso(self) -> str:
        """Return current UTC time as ISO 8601 string."""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()

    def _make_field(
        self,
        field_name: str,
        value: Any,
        evidence: str,
        confidence: float = 0.9,
    ) -> ResolvedField:
        """Create a :class:`ResolvedField` with provenance."""
        return ResolvedField(
            field_name=field_name,
            value=value,
            source=self.provider_name,
            retrieved_at=self._now_iso(),
            evidence=evidence,
            confidence=confidence,
        )


# =============================================================================
# CROSSREF RESOLVER (DOI)
# =============================================================================


class CrossrefResolver(BaseWebResolver):
    """Resolve DOIs via the Crossref REST API.

    Uses the ``/works/{doi}`` endpoint.  Follows the Crossref
    "polite pool" policy by including a ``mailto:`` parameter
    when an email is configured.

    Args:
        email: Contact email for Crossref polite pool identification.
        rate_limiter: Shared rate limiter.
        cache: Shared resolution cache.
    """

    provider_name = "crossref"
    supported_id_types = frozenset({"doi"})

    def __init__(
        self,
        email: str = "",
        rate_limiter: TokenBucketRateLimiter | None = None,
        cache: ResolutionCache | None = None,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter, cache=cache)
        self._email = email

    async def _resolve_impl(
        self, id_type: str, id_value: str,
    ) -> WebResolutionResult:
        """Query Crossref /works/{doi}."""
        import httpx

        url = f"https://api.crossref.org/works/{id_value}"
        params: dict[str, str] = {}
        if self._email:
            params["mailto"] = self._email

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, params=params)

        if resp.status_code == 404:
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error="DOI not found in Crossref",
            )
        resp.raise_for_status()

        data = resp.json()
        msg = data.get("message", {})
        evidence = f"doi:{id_value}"

        fields: list[ResolvedField] = []

        # Title
        titles = msg.get("title", [])
        if titles:
            fields.append(self._make_field("title", titles[0], evidence))

        # Authors
        authors = []
        for a in msg.get("author", []):
            given = a.get("given", "")
            family = a.get("family", "")
            name = f"{given} {family}".strip()
            if name:
                authors.append(name)
        if authors:
            fields.append(self._make_field("authors", authors, evidence))

        # Publisher
        publisher = msg.get("publisher")
        if publisher:
            fields.append(self._make_field("publisher", publisher, evidence))

        # Published date
        date_parts = msg.get("published-print", msg.get("published-online", {}))
        if date_parts and "date-parts" in date_parts:
            parts = date_parts["date-parts"][0]
            if parts:
                date_str = "-".join(str(p).zfill(2) for p in parts)
                fields.append(self._make_field("published_date", date_str, evidence))

        # Abstract
        abstract = msg.get("abstract")
        if abstract:
            # Crossref abstracts often have JATS XML tags
            clean = _strip_jats_tags(abstract)
            fields.append(self._make_field("abstract", clean, evidence, 0.85))

        # Subjects
        subjects = msg.get("subject", [])
        if subjects:
            fields.append(self._make_field("subjects", subjects, evidence))

        # Container (journal/book)
        container = msg.get("container-title", [])
        if container:
            fields.append(self._make_field(
                "container_title", container[0], evidence, 0.85,
            ))

        # ISSN
        issns = msg.get("ISSN", [])
        if issns:
            fields.append(self._make_field("issn", issns[0], evidence))

        # Type → work_type
        cr_type = msg.get("type")
        if cr_type:
            wt = _crossref_type_to_work_type(cr_type)
            fields.append(self._make_field("work_type", wt, evidence, 0.95))

        return WebResolutionResult(
            provider=self.provider_name,
            identifier_type=id_type,
            identifier_value=id_value,
            resolved_fields=fields,
            success=True,
        )


def _strip_jats_tags(text: str) -> str:
    """Remove JATS XML tags from Crossref abstracts."""
    import re
    return re.sub(r'<[^>]+>', '', text).strip()


def _crossref_type_to_work_type(cr_type: str) -> str:
    """Map Crossref type codes to our work_type values."""
    mapping = {
        "journal-article": "article",
        "book": "book",
        "book-chapter": "chapter",
        "proceedings-article": "article",
        "dissertation": "thesis",
        "report": "report",
        "monograph": "book",
        "posted-content": "preprint",
        "peer-review": "review",
    }
    return mapping.get(cr_type, cr_type)


# =============================================================================
# OPENALEX RESOLVER (DOI)
# =============================================================================


class OpenAlexResolver(BaseWebResolver):
    """Resolve DOIs via the OpenAlex API.

    Uses the ``/works/doi:{doi}`` endpoint.

    Args:
        rate_limiter: Shared rate limiter.
        cache: Shared resolution cache.
    """

    provider_name = "openalex"
    supported_id_types = frozenset({"doi"})

    async def _resolve_impl(
        self, id_type: str, id_value: str,
    ) -> WebResolutionResult:
        """Query OpenAlex /works endpoint."""
        import httpx

        url = f"https://api.openalex.org/works/doi:{id_value}"

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url)

        if resp.status_code == 404:
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error="DOI not found in OpenAlex",
            )
        resp.raise_for_status()

        data = resp.json()
        evidence = f"doi:{id_value}"
        fields: list[ResolvedField] = []

        # Title
        title = data.get("title")
        if title:
            fields.append(self._make_field("title", title, evidence))

        # Authors
        authors = []
        for authorship in data.get("authorships", []):
            author = authorship.get("author", {})
            name = author.get("display_name")
            if name:
                authors.append(name)
        if authors:
            fields.append(self._make_field("authors", authors, evidence))

        # Published date
        pub_date = data.get("publication_date")
        if pub_date:
            fields.append(self._make_field("published_date", pub_date, evidence))

        # Subjects / concepts
        concepts = [
            c.get("display_name")
            for c in data.get("concepts", [])
            if c.get("display_name") and c.get("score", 0) > 0.3
        ]
        if concepts:
            fields.append(self._make_field("subjects", concepts, evidence, 0.85))

        # Type
        oa_type = data.get("type")
        if oa_type:
            fields.append(self._make_field("work_type", oa_type, evidence, 0.90))

        return WebResolutionResult(
            provider=self.provider_name,
            identifier_type=id_type,
            identifier_value=id_value,
            resolved_fields=fields,
            success=True,
        )


# =============================================================================
# OPEN LIBRARY RESOLVER (ISBN)
# =============================================================================


class OpenLibraryResolver(BaseWebResolver):
    """Resolve ISBNs via the Open Library API.

    Uses the ``/api/books`` endpoint with ``bibkeys=ISBN:{isbn}``.

    Args:
        rate_limiter: Shared rate limiter.
        cache: Shared resolution cache.
    """

    provider_name = "openlibrary"
    supported_id_types = frozenset({"isbn13", "isbn10"})

    async def _resolve_impl(
        self, id_type: str, id_value: str,
    ) -> WebResolutionResult:
        """Query Open Library by ISBN."""
        import httpx

        bibkey = f"ISBN:{id_value}"
        url = "https://openlibrary.org/api/books"
        params = {
            "bibkeys": bibkey,
            "format": "json",
            "jscmd": "data",
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, params=params)

        resp.raise_for_status()
        data = resp.json()

        if bibkey not in data:
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error="ISBN not found in Open Library",
            )

        book = data[bibkey]
        evidence = f"isbn:{id_value}"
        fields: list[ResolvedField] = []

        # Title
        title = book.get("title")
        if title:
            fields.append(self._make_field("title", title, evidence))

        # Authors
        authors = [a.get("name") for a in book.get("authors", []) if a.get("name")]
        if authors:
            fields.append(self._make_field("authors", authors, evidence))

        # Publisher
        publishers = book.get("publishers", [])
        if publishers:
            pub_name = publishers[0].get("name")
            if pub_name:
                fields.append(self._make_field("publisher", pub_name, evidence))

        # Published date
        pub_date = book.get("publish_date")
        if pub_date:
            fields.append(self._make_field("published_date", pub_date, evidence, 0.85))

        # Subjects
        subjects = [s.get("name") for s in book.get("subjects", []) if s.get("name")]
        if subjects:
            fields.append(self._make_field("subjects", subjects, evidence, 0.85))

        # Page count
        pages = book.get("number_of_pages")
        if pages:
            fields.append(self._make_field("page_count", pages, evidence))

        return WebResolutionResult(
            provider=self.provider_name,
            identifier_type=id_type,
            identifier_value=id_value,
            resolved_fields=fields,
            success=True,
        )


# =============================================================================
# ARXIV RESOLVER
# =============================================================================


class ArxivResolver(BaseWebResolver):
    """Resolve arXiv IDs via the arXiv Atom API.

    Uses the ``/api/query?id_list={arxiv_id}`` endpoint.

    Args:
        rate_limiter: Shared rate limiter.
        cache: Shared resolution cache.
    """

    provider_name = "arxiv"
    supported_id_types = frozenset({"arxiv_id"})

    async def _resolve_impl(
        self, id_type: str, id_value: str,
    ) -> WebResolutionResult:
        """Query arXiv Atom API."""
        import httpx

        url = "http://export.arxiv.org/api/query"
        params = {"id_list": id_value}

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, params=params)

        resp.raise_for_status()

        evidence = f"arxiv:{id_value}"
        fields: list[ResolvedField] = []

        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as e:
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error=f"XML parse error: {e}",
            )

        # Namespace
        ns = {"atom": "http://www.w3.org/2005/Atom"}

        entries = root.findall("atom:entry", ns)
        if not entries:
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error="arXiv ID not found",
            )

        entry = entries[0]

        # Title
        title_el = entry.find("atom:title", ns)
        if title_el is not None and title_el.text:
            title = " ".join(title_el.text.split())  # Normalize whitespace
            fields.append(self._make_field("title", title, evidence))

        # Authors
        authors = []
        for author_el in entry.findall("atom:author", ns):
            name_el = author_el.find("atom:name", ns)
            if name_el is not None and name_el.text:
                authors.append(name_el.text.strip())
        if authors:
            fields.append(self._make_field("authors", authors, evidence))

        # Abstract
        summary_el = entry.find("atom:summary", ns)
        if summary_el is not None and summary_el.text:
            abstract = " ".join(summary_el.text.split())
            fields.append(self._make_field("abstract", abstract, evidence, 0.90))

        # Published date
        pub_el = entry.find("atom:published", ns)
        if pub_el is not None and pub_el.text:
            pub_date = pub_el.text[:10]  # YYYY-MM-DD
            fields.append(self._make_field("published_date", pub_date, evidence))

        # Categories
        categories = []
        for cat_el in entry.findall("{http://arxiv.org/schemas/atom}primary_category"):
            term = cat_el.get("term")
            if term:
                categories.append(term)
        for cat_el in entry.findall("atom:category", ns):
            term = cat_el.get("term")
            if term and term not in categories:
                categories.append(term)
        if categories:
            fields.append(self._make_field("subjects", categories, evidence, 0.90))

        # DOI (arXiv sometimes links a DOI)
        doi_el = entry.find("{http://arxiv.org/schemas/atom}doi")
        if doi_el is not None and doi_el.text:
            fields.append(self._make_field("doi", doi_el.text.strip(), evidence, 0.95))

        # Work type
        fields.append(self._make_field("work_type", "preprint", evidence, 0.95))

        return WebResolutionResult(
            provider=self.provider_name,
            identifier_type=id_type,
            identifier_value=id_value,
            resolved_fields=fields,
            success=True,
        )


# =============================================================================
# NCBI RESOLVER (PMID)
# =============================================================================


class NcbiResolver(BaseWebResolver):
    """Resolve PMIDs via the NCBI E-utilities (PubMed) API.

    Uses ``efetch`` with ``rettype=xml``.

    Args:
        api_key: NCBI API key (optional, raises rate limit).
        rate_limiter: Shared rate limiter.
        cache: Shared resolution cache.
    """

    provider_name = "ncbi"
    supported_id_types = frozenset({"pmid"})

    def __init__(
        self,
        api_key: str = "",
        rate_limiter: TokenBucketRateLimiter | None = None,
        cache: ResolutionCache | None = None,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter, cache=cache)
        self._api_key = api_key

    async def _resolve_impl(
        self, id_type: str, id_value: str,
    ) -> WebResolutionResult:
        """Query NCBI efetch for a PMID."""
        import httpx

        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        params: dict[str, str] = {
            "db": "pubmed",
            "id": id_value,
            "rettype": "xml",
            "retmode": "xml",
        }
        if self._api_key:
            params["api_key"] = self._api_key

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, params=params)

        resp.raise_for_status()

        evidence = f"pmid:{id_value}"
        fields: list[ResolvedField] = []

        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as e:
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error=f"XML parse error: {e}",
            )

        article = root.find(".//PubmedArticle/MedlineCitation/Article")
        if article is None:
            return WebResolutionResult(
                provider=self.provider_name,
                identifier_type=id_type,
                identifier_value=id_value,
                success=False,
                error="PMID not found in PubMed",
            )

        # Title
        title_el = article.find("ArticleTitle")
        if title_el is not None and title_el.text:
            fields.append(self._make_field("title", title_el.text.strip(), evidence))

        # Authors
        authors = []
        author_list = article.find("AuthorList")
        if author_list is not None:
            for a in author_list.findall("Author"):
                last = a.findtext("LastName", "")
                first = a.findtext("ForeName", "")
                name = f"{first} {last}".strip()
                if name:
                    authors.append(name)
        if authors:
            fields.append(self._make_field("authors", authors, evidence))

        # Abstract
        abstract_el = article.find("Abstract/AbstractText")
        if abstract_el is not None and abstract_el.text:
            fields.append(self._make_field(
                "abstract", abstract_el.text.strip(), evidence, 0.90,
            ))

        # Journal
        journal = article.find("Journal")
        if journal is not None:
            journal_title = journal.findtext("Title")
            if journal_title:
                fields.append(self._make_field(
                    "container_title", journal_title, evidence, 0.90,
                ))

            # Published date from journal issue
            pub_date = journal.find("JournalIssue/PubDate")
            if pub_date is not None:
                year = pub_date.findtext("Year", "")
                month = pub_date.findtext("Month", "")
                day = pub_date.findtext("Day", "")
                date_str = year
                if month:
                    date_str += f"-{month}"
                if day:
                    date_str += f"-{day}"
                if date_str:
                    fields.append(self._make_field(
                        "published_date", date_str, evidence, 0.85,
                    ))

        # MeSH terms
        mesh_list = root.find(".//PubmedArticle/MedlineCitation/MeshHeadingList")
        if mesh_list is not None:
            mesh_terms = []
            for mesh in mesh_list.findall("MeshHeading/DescriptorName"):
                if mesh.text:
                    mesh_terms.append(mesh.text)
            if mesh_terms:
                fields.append(self._make_field(
                    "subjects", mesh_terms, evidence, 0.85,
                ))

        # DOI from ArticleIdList
        id_list = root.find(".//PubmedArticle/PubmedData/ArticleIdList")
        if id_list is not None:
            for aid in id_list.findall("ArticleId"):
                if aid.get("IdType") == "doi" and aid.text:
                    fields.append(self._make_field(
                        "doi", aid.text.strip(), evidence, 0.95,
                    ))
                    break

        fields.append(self._make_field("work_type", "article", evidence, 0.95))

        return WebResolutionResult(
            provider=self.provider_name,
            identifier_type=id_type,
            identifier_value=id_value,
            resolved_fields=fields,
            success=True,
        )


# =============================================================================
# RESOLVER REGISTRY
# =============================================================================

#: Mapping of identifier type → ordered list of provider names to try.
DEFAULT_RESOLUTION_ORDER: dict[str, list[str]] = {
    "doi": ["crossref", "openalex"],
    "isbn13": ["openlibrary"],
    "isbn10": ["openlibrary"],
    "arxiv_id": ["arxiv"],
    "pmid": ["ncbi"],
}


def create_resolvers(
    config: dict[str, Any],
    rate_limiter: TokenBucketRateLimiter | None = None,
    cache: ResolutionCache | None = None,
) -> dict[str, BaseWebResolver]:
    """Create resolver instances from configuration.

    Only creates resolvers for providers that are enabled in config.

    Args:
        config: The ``enrichment`` config section (from
            ``config["document"]["enrichment"]``).
        rate_limiter: Shared rate limiter.
        cache: Shared resolution cache.

    Returns:
        Mapping of provider name → resolver instance.
    """
    resolvers: dict[str, BaseWebResolver] = {}

    # Crossref
    cr_cfg = config.get("crossref", {})
    cr_enabled = cr_cfg.get("enabled", True) if isinstance(cr_cfg, dict) else getattr(cr_cfg, "enabled", True)
    if cr_enabled:
        email = cr_cfg.get("email", "") if isinstance(cr_cfg, dict) else getattr(cr_cfg, "email", "")
        resolvers["crossref"] = CrossrefResolver(
            email=email,
            rate_limiter=rate_limiter,
            cache=cache,
        )

    # OpenAlex
    oa_cfg = config.get("openalex", {})
    oa_enabled = oa_cfg.get("enabled", True) if isinstance(oa_cfg, dict) else getattr(oa_cfg, "enabled", True)
    if oa_enabled:
        resolvers["openalex"] = OpenAlexResolver(
            rate_limiter=rate_limiter,
            cache=cache,
        )

    # Open Library
    ol_cfg = config.get("openlibrary", {})
    ol_enabled = ol_cfg.get("enabled", True) if isinstance(ol_cfg, dict) else getattr(ol_cfg, "enabled", True)
    if ol_enabled:
        resolvers["openlibrary"] = OpenLibraryResolver(
            rate_limiter=rate_limiter,
            cache=cache,
        )

    # arXiv
    ax_cfg = config.get("arxiv", {})
    ax_enabled = ax_cfg.get("enabled", True) if isinstance(ax_cfg, dict) else getattr(ax_cfg, "enabled", True)
    if ax_enabled:
        resolvers["arxiv"] = ArxivResolver(
            rate_limiter=rate_limiter,
            cache=cache,
        )

    # NCBI
    nc_cfg = config.get("ncbi", {})
    nc_enabled = nc_cfg.get("enabled", False) if isinstance(nc_cfg, dict) else getattr(nc_cfg, "enabled", False)
    if nc_enabled:
        api_key = nc_cfg.get("api_key", "") if isinstance(nc_cfg, dict) else getattr(nc_cfg, "api_key", "")
        resolvers["ncbi"] = NcbiResolver(
            api_key=api_key,
            rate_limiter=rate_limiter,
            cache=cache,
        )

    return resolvers
