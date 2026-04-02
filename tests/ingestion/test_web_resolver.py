# tests/ingestion/test_web_resolver.py
"""
Tests for semantiscan.ingestion.catalog.web_resolver.

All API adapter tests use mocked HTTP responses (no real network in CI).

Covers:
    - TokenBucketRateLimiter
    - ResolutionCache (TTL, eviction)
    - CrossrefResolver
    - OpenAlexResolver
    - OpenLibraryResolver
    - ArxivResolver
    - NcbiResolver
    - create_resolvers factory
    - has_httpx availability check
    - WebResolutionResult serialization

.. versionadded:: 0.40.0
   Phase 6 — Cataloging & Web Enrichment.
"""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.catalog.web_resolver import (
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


# =============================================================================
# HELPERS
# =============================================================================


def _mock_httpx_response(status_code: int = 200, json_data: dict | None = None, text: str = ""):
    """Create a mock httpx Response."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.text = text or json.dumps(json_data or {})
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    return resp


def _mock_async_client(response):
    """Create a mock httpx.AsyncClient context manager."""
    client = AsyncMock()
    client.get = AsyncMock(return_value=response)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _patch_httpx_client(mock_client):
    """Patch httpx.AsyncClient to return our mock client.

    Because web_resolver imports httpx lazily inside each method,
    we patch the real ``httpx.AsyncClient`` constructor.
    """
    return patch("httpx.AsyncClient", return_value=mock_client)


# =============================================================================
# TOKEN BUCKET RATE LIMITER
# =============================================================================


class TestTokenBucketRateLimiter:
    """Tests for the rate limiter."""

    @pytest.mark.asyncio
    async def test_acquire_first_immediate(self):
        rl = TokenBucketRateLimiter(max_rpm=60)
        t0 = time.monotonic()
        await rl.acquire()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1  # First acquire is immediate

    @pytest.mark.asyncio
    async def test_acquire_rate_limits(self):
        """Two rapid acquires should delay the second."""
        rl = TokenBucketRateLimiter(max_rpm=120)  # 0.5s interval
        await rl.acquire()
        t0 = time.monotonic()
        await rl.acquire()
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.4  # At least interval - epsilon

    def test_min_rpm(self):
        rl = TokenBucketRateLimiter(max_rpm=0)
        assert rl._max_rpm == 1  # Clamped to 1


# =============================================================================
# RESOLUTION CACHE
# =============================================================================


class TestResolutionCache:
    """Tests for the in-memory resolution cache."""

    def test_put_get(self):
        cache = ResolutionCache(ttl_hours=1.0)
        result = WebResolutionResult(
            provider="test", identifier_type="doi",
            identifier_value="10.1/x", success=True,
        )
        cache.put("test", "doi", "10.1/x", result)
        retrieved = cache.get("test", "doi", "10.1/x")
        assert retrieved is not None
        assert retrieved.success is True
        assert retrieved.cached is True

    def test_miss(self):
        cache = ResolutionCache()
        assert cache.get("test", "doi", "nonexistent") is None

    def test_expiry(self):
        cache = ResolutionCache(ttl_hours=0.0)  # 0 hours = immediate expiry
        result = WebResolutionResult(
            provider="test", identifier_type="doi",
            identifier_value="10.1/x", success=True,
        )
        cache.put("test", "doi", "10.1/x", result)
        # Should be expired immediately
        assert cache.get("test", "doi", "10.1/x") is None

    def test_max_entries_eviction(self):
        cache = ResolutionCache(ttl_hours=1.0, max_entries=2)
        for i in range(3):
            r = WebResolutionResult(
                provider="p", identifier_type="doi",
                identifier_value=f"10.{i}/x", success=True,
            )
            cache.put("p", "doi", f"10.{i}/x", r)
        assert cache.size <= 2

    def test_clear(self):
        cache = ResolutionCache()
        r = WebResolutionResult(
            provider="p", identifier_type="doi",
            identifier_value="10.1/x", success=True,
        )
        cache.put("p", "doi", "10.1/x", r)
        cache.clear()
        assert cache.size == 0

    def test_size(self):
        cache = ResolutionCache()
        assert cache.size == 0
        r = WebResolutionResult(
            provider="p", identifier_type="doi",
            identifier_value="10.1/x", success=True,
        )
        cache.put("p", "doi", "10.1/x", r)
        assert cache.size == 1


# =============================================================================
# CROSSREF RESOLVER
# =============================================================================


class TestCrossrefResolver:
    """Tests for CrossrefResolver with mocked HTTP."""

    @pytest.mark.asyncio
    async def test_successful_resolution(self):
        cr_data = {
            "message": {
                "title": ["Test Article Title"],
                "author": [
                    {"given": "John", "family": "Doe"},
                    {"given": "Jane", "family": "Smith"},
                ],
                "publisher": "Nature Publishing",
                "published-print": {"date-parts": [[2023, 1, 15]]},
                "abstract": "<jats:p>Test abstract content.</jats:p>",
                "subject": ["Physics", "Quantum Mechanics"],
                "type": "journal-article",
            }
        }
        resp = _mock_httpx_response(200, cr_data)
        client = _mock_async_client(resp)

        resolver = CrossrefResolver(
            email="test@example.com",
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("doi", "10.1038/test")

        assert result.success is True
        assert result.provider == "crossref"
        field_names = [f.field_name for f in result.resolved_fields]
        assert "title" in field_names
        assert "authors" in field_names
        assert "publisher" in field_names
        assert "work_type" in field_names

    @pytest.mark.asyncio
    async def test_not_found(self):
        resp = _mock_httpx_response(404)
        resp.raise_for_status = MagicMock()  # Don't raise on 404
        client = _mock_async_client(resp)

        resolver = CrossrefResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("doi", "10.9999/nonexistent")

        assert result.success is False
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_jats_tag_stripping(self):
        cr_data = {
            "message": {
                "abstract": "<jats:p>Some <jats:italic>abstract</jats:italic> text.</jats:p>",
            }
        }
        resp = _mock_httpx_response(200, cr_data)
        client = _mock_async_client(resp)

        resolver = CrossrefResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("doi", "10.1/test")

        abstract_fields = [f for f in result.resolved_fields if f.field_name == "abstract"]
        assert len(abstract_fields) == 1
        assert "<jats" not in abstract_fields[0].value

    @pytest.mark.asyncio
    async def test_cache_hit(self):
        """Second call should hit cache."""
        cache = ResolutionCache(ttl_hours=1.0)
        cr_data = {"message": {"title": ["Cached"]}}
        resp = _mock_httpx_response(200, cr_data)
        client = _mock_async_client(resp)

        resolver = CrossrefResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
            cache=cache,
        )
        with _patch_httpx_client(client):
            r1 = await resolver.resolve("doi", "10.1/cached")
            r2 = await resolver.resolve("doi", "10.1/cached")

        assert r1.success is True
        assert r2.cached is True
        # Only one HTTP call should have been made
        assert client.get.call_count == 1

    def test_provider_name(self):
        assert CrossrefResolver.provider_name == "crossref"

    def test_supported_id_types(self):
        assert "doi" in CrossrefResolver.supported_id_types


# =============================================================================
# OPENALEX RESOLVER
# =============================================================================


class TestOpenAlexResolver:
    """Tests for OpenAlexResolver with mocked HTTP."""

    @pytest.mark.asyncio
    async def test_successful_resolution(self):
        oa_data = {
            "title": "OpenAlex Test Paper",
            "authorships": [
                {"author": {"display_name": "Alice"}},
                {"author": {"display_name": "Bob"}},
            ],
            "publication_date": "2023-06-15",
            "concepts": [
                {"display_name": "Machine Learning", "score": 0.8},
                {"display_name": "Noise", "score": 0.1},  # Below threshold
            ],
            "type": "article",
        }
        resp = _mock_httpx_response(200, oa_data)
        client = _mock_async_client(resp)

        resolver = OpenAlexResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("doi", "10.1/test")

        assert result.success is True
        field_names = [f.field_name for f in result.resolved_fields]
        assert "title" in field_names
        assert "authors" in field_names
        # Low-score concept should be filtered
        subjects = [f for f in result.resolved_fields if f.field_name == "subjects"]
        if subjects:
            assert "Noise" not in subjects[0].value

    @pytest.mark.asyncio
    async def test_not_found(self):
        resp = _mock_httpx_response(404)
        resp.raise_for_status = MagicMock()
        client = _mock_async_client(resp)

        resolver = OpenAlexResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("doi", "10.9999/none")

        assert result.success is False

    def test_provider_name(self):
        assert OpenAlexResolver.provider_name == "openalex"


# =============================================================================
# OPEN LIBRARY RESOLVER
# =============================================================================


class TestOpenLibraryResolver:
    """Tests for OpenLibraryResolver with mocked HTTP."""

    @pytest.mark.asyncio
    async def test_successful_resolution(self):
        ol_data = {
            "ISBN:9780374533557": {
                "title": "Thinking, Fast and Slow",
                "authors": [{"name": "Daniel Kahneman"}],
                "publishers": [{"name": "Farrar, Straus and Giroux"}],
                "publish_date": "2011",
                "subjects": [
                    {"name": "Psychology"},
                    {"name": "Decision making"},
                ],
                "number_of_pages": 499,
            }
        }
        resp = _mock_httpx_response(200, ol_data)
        client = _mock_async_client(resp)

        resolver = OpenLibraryResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("isbn13", "9780374533557")

        assert result.success is True
        field_names = [f.field_name for f in result.resolved_fields]
        assert "title" in field_names
        assert "authors" in field_names
        assert "publisher" in field_names
        assert "page_count" in field_names

    @pytest.mark.asyncio
    async def test_not_found(self):
        resp = _mock_httpx_response(200, {})  # Empty response = not found
        client = _mock_async_client(resp)

        resolver = OpenLibraryResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("isbn13", "9780000000000")

        assert result.success is False

    def test_supported_id_types(self):
        assert "isbn13" in OpenLibraryResolver.supported_id_types
        assert "isbn10" in OpenLibraryResolver.supported_id_types


# =============================================================================
# ARXIV RESOLVER
# =============================================================================


_ARXIV_ATOM_RESPONSE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <title>Attention Is All You Need</title>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <summary>The dominant sequence transduction models...</summary>
    <published>2017-06-12T17:57:34Z</published>
    <arxiv:primary_category term="cs.CL"/>
    <category term="cs.CL"/>
    <category term="cs.AI"/>
    <arxiv:doi>10.5555/3295222.3295349</arxiv:doi>
  </entry>
</feed>"""


class TestArxivResolver:
    """Tests for ArxivResolver with mocked HTTP."""

    @pytest.mark.asyncio
    async def test_successful_resolution(self):
        resp = _mock_httpx_response(200, text=_ARXIV_ATOM_RESPONSE)
        client = _mock_async_client(resp)

        resolver = ArxivResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("arxiv_id", "1706.03762")

        assert result.success is True
        field_names = [f.field_name for f in result.resolved_fields]
        assert "title" in field_names
        assert "authors" in field_names
        assert "abstract" in field_names
        assert "subjects" in field_names
        assert "doi" in field_names
        assert "work_type" in field_names

        # Check preprint work_type
        wt = [f for f in result.resolved_fields if f.field_name == "work_type"]
        assert wt[0].value == "preprint"

    @pytest.mark.asyncio
    async def test_empty_feed(self):
        empty_feed = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>"""
        resp = _mock_httpx_response(200, text=empty_feed)
        client = _mock_async_client(resp)

        resolver = ArxivResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("arxiv_id", "0000.00000")

        assert result.success is False

    @pytest.mark.asyncio
    async def test_xml_parse_error(self):
        resp = _mock_httpx_response(200, text="not xml at all <<<")
        client = _mock_async_client(resp)

        resolver = ArxivResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("arxiv_id", "bad")

        assert result.success is False
        assert "parse" in result.error.lower()

    def test_provider_name(self):
        assert ArxivResolver.provider_name == "arxiv"


# =============================================================================
# NCBI RESOLVER
# =============================================================================


_NCBI_XML_RESPONSE = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <Article>
        <ArticleTitle>A Test PubMed Article</ArticleTitle>
        <AuthorList>
          <Author><ForeName>Alice</ForeName><LastName>Smith</LastName></Author>
          <Author><ForeName>Bob</ForeName><LastName>Jones</LastName></Author>
        </AuthorList>
        <Abstract>
          <AbstractText>This is the abstract text.</AbstractText>
        </Abstract>
        <Journal>
          <Title>Nature Medicine</Title>
          <JournalIssue>
            <PubDate>
              <Year>2023</Year>
              <Month>Mar</Month>
            </PubDate>
          </JournalIssue>
        </Journal>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName>Genomics</DescriptorName></MeshHeading>
        <MeshHeading><DescriptorName>Machine Learning</DescriptorName></MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1038/test-doi</ArticleId>
        <ArticleId IdType="pubmed">12345678</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>"""


class TestNcbiResolver:
    """Tests for NcbiResolver with mocked HTTP."""

    @pytest.mark.asyncio
    async def test_successful_resolution(self):
        resp = _mock_httpx_response(200, text=_NCBI_XML_RESPONSE)
        client = _mock_async_client(resp)

        resolver = NcbiResolver(
            api_key="test-key",
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("pmid", "12345678")

        assert result.success is True
        field_names = [f.field_name for f in result.resolved_fields]
        assert "title" in field_names
        assert "authors" in field_names
        assert "abstract" in field_names
        assert "container_title" in field_names
        assert "subjects" in field_names
        assert "doi" in field_names

    @pytest.mark.asyncio
    async def test_not_found(self):
        empty_xml = """<?xml version="1.0"?>
<PubmedArticleSet></PubmedArticleSet>"""
        resp = _mock_httpx_response(200, text=empty_xml)
        client = _mock_async_client(resp)

        resolver = NcbiResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with _patch_httpx_client(client):
            result = await resolver.resolve("pmid", "0")

        assert result.success is False

    def test_provider_name(self):
        assert NcbiResolver.provider_name == "ncbi"

    def test_supported_id_types(self):
        assert "pmid" in NcbiResolver.supported_id_types


# =============================================================================
# CREATE_RESOLVERS FACTORY
# =============================================================================


class TestCreateResolvers:
    """Tests for the create_resolvers factory."""

    def test_all_enabled(self):
        config = {
            "crossref": {"enabled": True, "email": "test@test.com"},
            "openalex": {"enabled": True},
            "openlibrary": {"enabled": True},
            "arxiv": {"enabled": True},
            "ncbi": {"enabled": True, "api_key": "key"},
        }
        resolvers = create_resolvers(config)
        assert "crossref" in resolvers
        assert "openalex" in resolvers
        assert "openlibrary" in resolvers
        assert "arxiv" in resolvers
        assert "ncbi" in resolvers

    def test_selective_disable(self):
        config = {
            "crossref": {"enabled": False},
            "openalex": {"enabled": True},
            "openlibrary": {"enabled": False},
            "arxiv": {"enabled": True},
            "ncbi": {"enabled": False},
        }
        resolvers = create_resolvers(config)
        assert "crossref" not in resolvers
        assert "openalex" in resolvers
        assert "openlibrary" not in resolvers
        assert "arxiv" in resolvers
        assert "ncbi" not in resolvers

    def test_empty_config(self):
        """With empty config, defaults kick in (all except NCBI)."""
        resolvers = create_resolvers({})
        assert "crossref" in resolvers  # Default enabled=True
        assert "ncbi" not in resolvers  # Default enabled=False

    def test_shared_rate_limiter(self):
        rl = TokenBucketRateLimiter(max_rpm=5)
        config = {"crossref": {"enabled": True}}
        resolvers = create_resolvers(config, rate_limiter=rl)
        assert resolvers["crossref"]._rate_limiter is rl

    def test_shared_cache(self):
        cache = ResolutionCache(ttl_hours=24)
        config = {"crossref": {"enabled": True}}
        resolvers = create_resolvers(config, cache=cache)
        assert resolvers["crossref"]._cache is cache


# =============================================================================
# RESOLUTION ORDER
# =============================================================================


class TestDefaultResolutionOrder:
    """Tests for the resolution order mapping."""

    def test_doi_order(self):
        assert DEFAULT_RESOLUTION_ORDER["doi"] == ["crossref", "openalex"]

    def test_isbn_order(self):
        assert DEFAULT_RESOLUTION_ORDER["isbn13"] == ["openlibrary"]
        assert DEFAULT_RESOLUTION_ORDER["isbn10"] == ["openlibrary"]

    def test_arxiv_order(self):
        assert DEFAULT_RESOLUTION_ORDER["arxiv_id"] == ["arxiv"]

    def test_pmid_order(self):
        assert DEFAULT_RESOLUTION_ORDER["pmid"] == ["ncbi"]


# =============================================================================
# AVAILABILITY & SERIALIZATION
# =============================================================================


class TestHasHttpx:
    """Tests for httpx availability check."""

    def test_has_httpx_true(self):
        """httpx is installed in test env."""
        assert has_httpx() is True


class TestWebResolutionResultSerialization:
    """Tests for WebResolutionResult.to_dict()."""

    def test_to_dict(self):
        result = WebResolutionResult(
            provider="crossref",
            identifier_type="doi",
            identifier_value="10.1/x",
            success=True,
            resolved_fields=[
                ResolvedField("title", "Test", "crossref", "now", "doi:10.1/x"),
            ],
            duration_ms=42.5,
        )
        d = result.to_dict()
        assert d["provider"] == "crossref"
        assert d["fields_resolved"] == 1
        assert d["success"] is True
        assert d["duration_ms"] == 42.5


class TestResolvedField:
    """Tests for ResolvedField defaults."""

    def test_defaults(self):
        rf = ResolvedField("title", "Test", "src", "now", "evidence")
        assert rf.confidence == 0.9

    def test_full_construction(self):
        rf = ResolvedField("title", "T", "s", "n", "e", confidence=0.5)
        assert rf.confidence == 0.5


# =============================================================================
# BASE RESOLVER ERROR HANDLING
# =============================================================================


class TestBaseResolverErrorHandling:
    """Tests for error handling in BaseWebResolver.resolve()."""

    @pytest.mark.asyncio
    async def test_exception_caught(self):
        """_resolve_impl raising should produce a failure result."""
        resolver = CrossrefResolver(
            rate_limiter=TokenBucketRateLimiter(max_rpm=600),
        )
        with patch("httpx.AsyncClient", side_effect=Exception("Connection refused")):
            result = await resolver.resolve("doi", "10.1/fail")

        assert result.success is False
        assert "Connection refused" in result.error
