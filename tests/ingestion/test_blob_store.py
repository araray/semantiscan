# tests/ingestion/test_blob_store.py
"""
Unit tests for LocalBlobStore (§15.1).

Covers:
    - Content-addressed storage (SHA-256 URI generation)
    - Deduplication (same content → same URI, no double-write)
    - MIME type → extension mapping
    - Sidecar metadata JSON
    - Directory sharding (2-level hex prefix)
    - File permissions (restrictive 0o600 / 0o700)
    - Edge cases: empty data, invalid URIs, missing blobs
    - Stats

Test target: ~30 tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from semantiscan.ingestion.blob_store.local_store import (
    LocalBlobStore,
    _content_hash,
    _ext_from_mime,
    _parse_uri,
)


# =============================================================================
# HELPER TESTS
# =============================================================================


class TestContentHash:
    def test_deterministic(self):
        data = b"hello world"
        h1 = _content_hash(data)
        h2 = _content_hash(data)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex

    def test_matches_stdlib(self):
        data = b"\x00\x01\x02"
        expected = hashlib.sha256(data).hexdigest()
        assert _content_hash(data) == expected

    def test_different_data_different_hash(self):
        assert _content_hash(b"a") != _content_hash(b"b")


class TestExtFromMime:
    def test_common_types(self):
        assert _ext_from_mime("image/png") == "png"
        assert _ext_from_mime("image/jpeg") == "jpg"
        assert _ext_from_mime("application/pdf") == "pdf"
        assert _ext_from_mime("text/plain") == "txt"

    def test_unknown_type_falls_back(self):
        assert _ext_from_mime("application/x-unknown") == "bin"

    def test_strips_parameters(self):
        assert _ext_from_mime("text/html; charset=utf-8") == "html"

    def test_case_insensitive(self):
        assert _ext_from_mime("Image/PNG") == "png"


class TestParseUri:
    def test_valid_uri(self):
        h = "a" * 64
        hash_hex, ext = _parse_uri(f"blob://{h}.png")
        assert hash_hex == h
        assert ext == "png"

    def test_invalid_scheme(self):
        with pytest.raises(ValueError, match="Invalid blob URI scheme"):
            _parse_uri("http://abc.png")

    def test_no_extension(self):
        h = "a" * 64
        with pytest.raises(ValueError, match="no extension"):
            _parse_uri(f"blob://{h}")

    def test_bad_hash_length(self):
        with pytest.raises(ValueError, match="bad hash"):
            _parse_uri("blob://short.png")


# =============================================================================
# LOCAL BLOB STORE TESTS
# =============================================================================


class TestLocalBlobStore:
    """Integration tests for LocalBlobStore."""

    @pytest.fixture
    def store(self, tmp_path: Path) -> LocalBlobStore:
        return LocalBlobStore(tmp_path / "blobs")

    @pytest.fixture
    def sample_data(self) -> bytes:
        return b"PNG fake image data for testing"

    # ── Put / Get / Exists / Delete ────────────────────────────

    @pytest.mark.asyncio
    async def test_put_returns_uri(self, store: LocalBlobStore, sample_data: bytes):
        uri = await store.put(sample_data, content_type="image/png")
        assert uri.startswith("blob://")
        assert uri.endswith(".png")

    @pytest.mark.asyncio
    async def test_roundtrip(self, store: LocalBlobStore, sample_data: bytes):
        uri = await store.put(sample_data, content_type="image/png")
        retrieved = await store.get(uri)
        assert retrieved == sample_data

    @pytest.mark.asyncio
    async def test_exists(self, store: LocalBlobStore, sample_data: bytes):
        uri = await store.put(sample_data, content_type="image/png")
        assert await store.exists(uri)
        assert not await store.exists("blob://" + "f" * 64 + ".png")

    @pytest.mark.asyncio
    async def test_delete(self, store: LocalBlobStore, sample_data: bytes):
        uri = await store.put(sample_data, content_type="image/png")
        assert await store.exists(uri)

        deleted = await store.delete(uri)
        assert deleted
        assert not await store.exists(uri)

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, store: LocalBlobStore):
        deleted = await store.delete("blob://" + "a" * 64 + ".bin")
        assert not deleted

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, store: LocalBlobStore):
        result = await store.get("blob://" + "a" * 64 + ".bin")
        assert result is None

    # ── Deduplication ──────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_deduplication_same_uri(self, store: LocalBlobStore, sample_data: bytes):
        """Putting the same data twice returns the same URI."""
        uri1 = await store.put(sample_data, content_type="image/png")
        uri2 = await store.put(sample_data, content_type="image/png")
        assert uri1 == uri2

    @pytest.mark.asyncio
    async def test_deduplication_single_file(self, store: LocalBlobStore, sample_data: bytes, tmp_path: Path):
        """Only one file on disk after two puts of same data."""
        await store.put(sample_data, content_type="image/png")
        await store.put(sample_data, content_type="image/png")
        # Count non-meta files
        blob_files = [f for f in (tmp_path / "blobs").rglob("*")
                      if f.is_file() and not f.name.endswith(".meta.json")]
        assert len(blob_files) == 1

    @pytest.mark.asyncio
    async def test_different_data_different_uris(self, store: LocalBlobStore):
        uri1 = await store.put(b"data_A", content_type="image/png")
        uri2 = await store.put(b"data_B", content_type="image/png")
        assert uri1 != uri2

    # ── Content-addressed URI format ───────────────────────────

    @pytest.mark.asyncio
    async def test_uri_contains_hash(self, store: LocalBlobStore, sample_data: bytes):
        uri = await store.put(sample_data, content_type="image/png")
        expected_hash = _content_hash(sample_data)
        assert expected_hash in uri

    # ── Metadata sidecar ───────────────────────────────────────

    @pytest.mark.asyncio
    async def test_metadata_stored(self, store: LocalBlobStore, sample_data: bytes):
        uri = await store.put(
            sample_data, content_type="image/png",
            metadata={"source": "test.pdf", "page": "3"},
        )
        meta = await store.get_metadata(uri)
        assert meta is not None
        assert meta["content_type"] == "image/png"
        assert meta["size_bytes"] == len(sample_data)
        assert meta["user_metadata"]["source"] == "test.pdf"

    @pytest.mark.asyncio
    async def test_metadata_merge_on_dedup(self, store: LocalBlobStore, sample_data: bytes):
        """Metadata from second put merges into existing."""
        await store.put(sample_data, content_type="image/png", metadata={"key1": "val1"})
        await store.put(sample_data, content_type="image/png", metadata={"key2": "val2"})
        meta = await store.get_metadata(
            f"blob://{_content_hash(sample_data)}.png"
        )
        # user_metadata should have both keys (merge)
        assert meta is not None
        assert meta["user_metadata"]["key1"] == "val1"
        assert meta["user_metadata"]["key2"] == "val2"

    @pytest.mark.asyncio
    async def test_metadata_nonexistent(self, store: LocalBlobStore):
        meta = await store.get_metadata("blob://" + "a" * 64 + ".bin")
        assert meta is None

    # ── Directory sharding ─────────────────────────────────────

    @pytest.mark.asyncio
    async def test_sharded_directory_structure(self, store: LocalBlobStore, sample_data: bytes, tmp_path: Path):
        uri = await store.put(sample_data, content_type="image/png")
        h = _content_hash(sample_data)
        expected = tmp_path / "blobs" / h[:2] / h[2:4] / f"{h}.png"
        assert expected.exists()

    # ── File permissions ───────────────────────────────────────

    @pytest.mark.asyncio
    async def test_blob_file_permissions(self, store: LocalBlobStore, sample_data: bytes, tmp_path: Path):
        """Blob files should have restrictive 0o600 permissions."""
        await store.put(sample_data, content_type="image/png")
        h = _content_hash(sample_data)
        blob_path = tmp_path / "blobs" / h[:2] / h[2:4] / f"{h}.png"
        mode = blob_path.stat().st_mode
        assert stat.S_IMODE(mode) == 0o600

    # ── Edge cases ─────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_put_empty_data_raises(self, store: LocalBlobStore):
        with pytest.raises(ValueError, match="Cannot store empty data"):
            await store.put(b"", content_type="image/png")

    @pytest.mark.asyncio
    async def test_get_invalid_uri(self, store: LocalBlobStore):
        result = await store.get("not-a-valid-uri")
        assert result is None

    @pytest.mark.asyncio
    async def test_exists_invalid_uri(self, store: LocalBlobStore):
        assert not await store.exists("garbage")

    @pytest.mark.asyncio
    async def test_delete_invalid_uri(self, store: LocalBlobStore):
        assert not await store.delete("garbage")

    # ── Stats ──────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_stats_empty(self, store: LocalBlobStore):
        s = await store.stats()
        assert s["blob_count"] == 0
        assert s["total_bytes"] == 0

    @pytest.mark.asyncio
    async def test_stats_after_put(self, store: LocalBlobStore):
        await store.put(b"data1", content_type="image/png")
        await store.put(b"data2", content_type="image/jpeg")
        s = await store.stats()
        assert s["blob_count"] == 2
        assert s["total_bytes"] == len(b"data1") + len(b"data2")

    # ── Repr ───────────────────────────────────────────────────

    def test_repr(self, store: LocalBlobStore):
        r = repr(store)
        assert "LocalBlobStore" in r
        assert "blobs" in r
