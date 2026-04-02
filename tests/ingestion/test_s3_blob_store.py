# tests/ingestion/test_s3_blob_store.py
"""
Unit tests for S3BlobStore (§15.1, Phase 7).

All S3 operations are mocked — no real AWS/S3 connection is needed.
Tests mirror the structure of test_blob_store.py (LocalBlobStore) for
consistency.

Covers:
    - has_boto3() availability detection
    - URI parsing (s3://bucket/key format)
    - Content-addressed storage (SHA-256 URI generation)
    - Deduplication (same content → same URI, no double-write)
    - MIME type → extension mapping
    - S3 user-metadata (x-amz-meta-*)
    - Object key sharding (2-level hex prefix)
    - get() / delete() / exists() operations
    - Metadata retrieval and merge
    - Stats via list_objects_v2 pagination
    - create_blob_store() factory
    - Error handling (missing bucket, network errors)

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §15.1
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §21.4
"""

from __future__ import annotations

import hashlib
import sys
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.ingestion.blob_store.s3_store import (
    S3BlobStore,
    _content_hash,
    _ext_from_mime,
    _parse_s3_uri,
    create_blob_store,
    has_boto3,
)


# =============================================================================
# HELPER
# =============================================================================


def _make_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_mock_client() -> MagicMock:
    """Create a mock boto3 S3 client with common exception classes."""
    client = MagicMock()
    # Simulate NoSuchKey exception class
    client.exceptions = MagicMock()
    client.exceptions.NoSuchKey = type("NoSuchKey", (Exception,), {})
    return client


def _make_store(
    bucket: str = "test-bucket",
    prefix: str = "",
    client: MagicMock | None = None,
) -> S3BlobStore:
    """Create an S3BlobStore with a mocked boto3 module.

    Injects a fake ``boto3`` module into ``sys.modules`` so that the
    ``import boto3`` statement inside ``S3BlobStore.__init__`` succeeds
    even when boto3 is not installed.
    """
    mock_client = client or _make_mock_client()

    # Create a fake boto3 module with a client() factory
    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = MagicMock(return_value=mock_client)  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"boto3": fake_boto3}):
        with patch(
            "semantiscan.ingestion.blob_store.s3_store.has_boto3",
            return_value=True,
        ):
            store = S3BlobStore(bucket=bucket, prefix=prefix)

    # Ensure the store holds our controlled mock client
    store._client = mock_client
    return store


# =============================================================================
# HELPER FUNCTION TESTS
# =============================================================================


class TestHasBoto3:
    """Tests for boto3 availability detection."""

    def test_returns_bool(self):
        result = has_boto3()
        assert isinstance(result, bool)

    def test_false_when_not_installed(self):
        with patch.dict(sys.modules, {"boto3": None}):
            # has_boto3 caches nothing — re-evaluate dynamically
            result = has_boto3()
            assert result is False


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

    def test_unknown_type(self):
        assert _ext_from_mime("application/x-custom") == "bin"

    def test_strips_parameters(self):
        assert _ext_from_mime("text/html; charset=utf-8") == "html"


class TestParseS3Uri:
    def test_valid_uri(self):
        bucket, key, ext = _parse_s3_uri("s3://my-bucket/ab/cd/abcdef.png")
        assert bucket == "my-bucket"
        assert key == "ab/cd/abcdef.png"
        assert ext == "png"

    def test_simple_key(self):
        bucket, key, ext = _parse_s3_uri("s3://bucket/file.bin")
        assert bucket == "bucket"
        assert key == "file.bin"
        assert ext == "bin"

    def test_no_extension(self):
        bucket, key, ext = _parse_s3_uri("s3://bucket/some-key")
        assert ext == "bin"

    def test_invalid_scheme(self):
        with pytest.raises(ValueError, match="Invalid S3 URI scheme"):
            _parse_s3_uri("blob://hash.png")

    def test_no_key(self):
        with pytest.raises(ValueError, match="Invalid S3 URI"):
            _parse_s3_uri("s3://bucket/")

    def test_empty_bucket(self):
        with pytest.raises(ValueError, match="empty bucket"):
            _parse_s3_uri("s3:///key")

    def test_no_slash(self):
        with pytest.raises(ValueError, match="no key"):
            _parse_s3_uri("s3://bucket-only")


# =============================================================================
# S3BlobStore — CORE OPERATIONS
# =============================================================================


class TestS3BlobStorePut:
    """Tests for S3BlobStore.put()."""

    @pytest.mark.asyncio
    async def test_put_returns_s3_uri(self):
        store = _make_store(bucket="my-bucket", prefix="blobs/")
        # head_object raises (object doesn't exist)
        store._client.head_object.side_effect = Exception("Not Found")

        data = b"test image data"
        uri = await store.put(data, content_type="image/png")

        h = _make_hash(data)
        expected = f"s3://my-bucket/blobs/{h[:2]}/{h[2:4]}/{h}.png"
        assert uri == expected

    @pytest.mark.asyncio
    async def test_put_calls_put_object(self):
        store = _make_store()
        store._client.head_object.side_effect = Exception("Not Found")

        data = b"hello blob"
        await store.put(data, content_type="text/plain")

        store._client.put_object.assert_called_once()
        call_kwargs = store._client.put_object.call_args
        assert call_kwargs.kwargs["Body"] == data
        assert call_kwargs.kwargs["ContentType"] == "text/plain"

    @pytest.mark.asyncio
    async def test_put_includes_metadata(self):
        store = _make_store()
        store._client.head_object.side_effect = Exception("Not Found")

        data = b"blob with meta"
        await store.put(
            data,
            content_type="image/jpeg",
            metadata={"doc_id": "doc-123", "asset_id": "asset-456"},
        )

        call_kwargs = store._client.put_object.call_args.kwargs
        meta = call_kwargs["Metadata"]
        assert meta["user-doc_id"] == "doc-123"
        assert meta["user-asset_id"] == "asset-456"
        assert meta["content-hash"] == _make_hash(data)

    @pytest.mark.asyncio
    async def test_put_deduplication(self):
        store = _make_store()
        # First call: object exists
        store._client.head_object.return_value = {"Metadata": {}}

        data = b"duplicate data"
        uri = await store.put(data, content_type="image/png")

        # put_object should NOT be called (dedup)
        store._client.put_object.assert_not_called()
        h = _make_hash(data)
        assert h in uri

    @pytest.mark.asyncio
    async def test_put_dedup_merges_metadata(self):
        store = _make_store()
        # Object exists with some metadata
        store._client.head_object.return_value = {
            "Metadata": {"content-hash": "abc"},
            "ContentType": "image/png",
        }

        data = b"existing blob"
        await store.put(data, content_type="image/png", metadata={"new_key": "val"})

        # Should have called copy_object for metadata merge
        store._client.copy_object.assert_called_once()

    @pytest.mark.asyncio
    async def test_put_empty_data_raises(self):
        store = _make_store()
        with pytest.raises(ValueError, match="Cannot store empty data"):
            await store.put(b"", content_type="image/png")

    @pytest.mark.asyncio
    async def test_put_deterministic_uri(self):
        store = _make_store()
        store._client.head_object.side_effect = Exception("Not Found")

        data = b"deterministic test"
        uri1 = await store.put(data, content_type="image/png")

        store._client.head_object.side_effect = Exception("Not Found")
        uri2 = await store.put(data, content_type="image/png")
        assert uri1 == uri2


class TestS3BlobStoreGet:
    """Tests for S3BlobStore.get()."""

    @pytest.mark.asyncio
    async def test_get_returns_data(self):
        store = _make_store(bucket="test-bucket")
        data = b"retrieved data"
        body_mock = MagicMock()
        body_mock.read.return_value = data
        store._client.get_object.return_value = {"Body": body_mock}

        h = _make_hash(data)
        key = f"{h[:2]}/{h[2:4]}/{h}.png"
        uri = f"s3://test-bucket/{key}"

        result = await store.get(uri)
        assert result == data

    @pytest.mark.asyncio
    async def test_get_not_found(self):
        store = _make_store(bucket="test-bucket")
        store._client.get_object.side_effect = (
            store._client.exceptions.NoSuchKey("Not Found")
        )

        result = await store.get("s3://test-bucket/ab/cd/fake.png")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_invalid_uri(self):
        store = _make_store()
        result = await store.get("blob://not-s3")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_wrong_bucket(self):
        store = _make_store(bucket="my-bucket")
        result = await store.get("s3://other-bucket/key.png")
        assert result is None


class TestS3BlobStoreDelete:
    """Tests for S3BlobStore.delete()."""

    @pytest.mark.asyncio
    async def test_delete_existing(self):
        store = _make_store(bucket="test-bucket")
        store._client.head_object.return_value = {}  # exists

        result = await store.delete("s3://test-bucket/ab/cd/hash.png")
        assert result is True
        store._client.delete_object.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self):
        store = _make_store(bucket="test-bucket")
        store._client.head_object.side_effect = Exception("Not Found")

        result = await store.delete("s3://test-bucket/ab/cd/hash.png")
        assert result is False

    @pytest.mark.asyncio
    async def test_delete_invalid_uri(self):
        store = _make_store()
        result = await store.delete("invalid://uri")
        assert result is False

    @pytest.mark.asyncio
    async def test_delete_wrong_bucket(self):
        store = _make_store(bucket="my-bucket")
        result = await store.delete("s3://other-bucket/key.png")
        assert result is False


class TestS3BlobStoreExists:
    """Tests for S3BlobStore.exists()."""

    @pytest.mark.asyncio
    async def test_exists_true(self):
        store = _make_store(bucket="test-bucket")
        store._client.head_object.return_value = {}

        result = await store.exists("s3://test-bucket/ab/cd/hash.png")
        assert result is True

    @pytest.mark.asyncio
    async def test_exists_false(self):
        store = _make_store(bucket="test-bucket")
        store._client.head_object.side_effect = Exception("Not Found")

        result = await store.exists("s3://test-bucket/ab/cd/hash.png")
        assert result is False

    @pytest.mark.asyncio
    async def test_exists_invalid_uri(self):
        store = _make_store()
        result = await store.exists("not-an-s3-uri")
        assert result is False


class TestS3BlobStoreGetMetadata:
    """Tests for S3BlobStore.get_metadata()."""

    @pytest.mark.asyncio
    async def test_get_metadata_success(self):
        store = _make_store(bucket="test-bucket")
        store._client.head_object.return_value = {
            "ContentType": "image/png",
            "ContentLength": 12345,
            "Metadata": {
                "content-hash": "abcdef1234",
                "size-bytes": "12345",
                "user-doc_id": "doc-1",
                "user-asset_id": "asset-2",
            },
        }

        result = await store.get_metadata("s3://test-bucket/ab/cd/hash.png")
        assert result is not None
        assert result["content_type"] == "image/png"
        assert result["size_bytes"] == 12345
        assert result["hash"] == "abcdef1234"
        assert result["user_metadata"]["doc_id"] == "doc-1"
        assert result["user_metadata"]["asset_id"] == "asset-2"

    @pytest.mark.asyncio
    async def test_get_metadata_not_found(self):
        store = _make_store(bucket="test-bucket")
        store._client.head_object.side_effect = Exception("Not Found")

        result = await store.get_metadata("s3://test-bucket/ab/cd/hash.png")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_metadata_invalid_uri(self):
        store = _make_store()
        result = await store.get_metadata("invalid")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_metadata_no_user_meta(self):
        store = _make_store(bucket="test-bucket")
        store._client.head_object.return_value = {
            "ContentType": "image/jpeg",
            "ContentLength": 100,
            "Metadata": {"content-hash": "abc123"},
        }

        result = await store.get_metadata("s3://test-bucket/ab/cd/hash.jpg")
        assert result is not None
        assert "user_metadata" not in result


class TestS3BlobStoreStats:
    """Tests for S3BlobStore.stats()."""

    @pytest.mark.asyncio
    async def test_stats_counts_objects(self):
        store = _make_store(bucket="test-bucket", prefix="blobs/")

        # Mock paginator
        paginator = MagicMock()
        paginator.paginate.return_value = [
            {
                "Contents": [
                    {"Key": "blobs/ab/cd/hash1.png", "Size": 1000},
                    {"Key": "blobs/ef/gh/hash2.jpg", "Size": 2000},
                ],
            },
            {
                "Contents": [
                    {"Key": "blobs/ij/kl/hash3.pdf", "Size": 3000},
                ],
            },
        ]
        store._client.get_paginator.return_value = paginator

        result = await store.stats()
        assert result["blob_count"] == 3
        assert result["total_bytes"] == 6000
        assert result["bucket"] == "test-bucket"
        assert result["prefix"] == "blobs/"

    @pytest.mark.asyncio
    async def test_stats_empty_bucket(self):
        store = _make_store()
        paginator = MagicMock()
        paginator.paginate.return_value = [{"Contents": []}]
        store._client.get_paginator.return_value = paginator

        result = await store.stats()
        assert result["blob_count"] == 0
        assert result["total_bytes"] == 0

    @pytest.mark.asyncio
    async def test_stats_error_handling(self):
        store = _make_store()
        store._client.get_paginator.side_effect = Exception("Access Denied")

        result = await store.stats()
        assert result["blob_count"] == 0
        assert result["total_bytes"] == 0


class TestS3BlobStoreObjectKey:
    """Tests for internal _object_key sharding."""

    def test_sharding_structure(self):
        store = _make_store(prefix="blobs/")
        key = store._object_key("abcdef1234567890" * 4, "png")
        # Should be prefix + 2-level shard + hash.ext
        assert key.startswith("blobs/ab/cd/")
        assert key.endswith(".png")

    def test_no_prefix(self):
        store = _make_store(prefix="")
        key = store._object_key("abcdef1234567890" * 4, "jpg")
        assert key.startswith("ab/cd/")

    def test_deterministic(self):
        store = _make_store(prefix="p/")
        h = "a" * 64
        k1 = store._object_key(h, "bin")
        k2 = store._object_key(h, "bin")
        assert k1 == k2


class TestS3BlobStoreInit:
    """Tests for S3BlobStore construction."""

    def test_raises_without_boto3(self):
        with patch(
            "semantiscan.ingestion.blob_store.s3_store.has_boto3",
            return_value=False,
        ):
            with pytest.raises(ImportError, match="boto3"):
                S3BlobStore(bucket="test")

    def test_repr(self):
        store = _make_store(bucket="my-bucket", prefix="data/")
        r = repr(store)
        assert "my-bucket" in r
        assert "data/" in r


# =============================================================================
# FACTORY
# =============================================================================


class TestCreateBlobStore:
    """Tests for create_blob_store() factory."""

    def test_default_is_local(self):
        store = create_blob_store({})
        from semantiscan.ingestion.blob_store.local_store import LocalBlobStore
        assert isinstance(store, LocalBlobStore)

    def test_explicit_local(self, tmp_path):
        store = create_blob_store({
            "blob_store": "local",
            "blob_store_path": str(tmp_path / "blobs"),
        })
        from semantiscan.ingestion.blob_store.local_store import LocalBlobStore
        assert isinstance(store, LocalBlobStore)

    def test_s3_requires_bucket(self):
        with pytest.raises(ValueError, match="blob_store_bucket"):
            create_blob_store({"blob_store": "s3"})

    def test_s3_creates_store(self):
        fake_boto3 = types.ModuleType("boto3")
        fake_boto3.client = MagicMock(return_value=_make_mock_client())  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"boto3": fake_boto3}):
            with patch(
                "semantiscan.ingestion.blob_store.s3_store.has_boto3",
                return_value=True,
            ):
                store = create_blob_store({
                    "blob_store": "s3",
                    "blob_store_bucket": "my-bucket",
                    "blob_store_prefix": "data/",
                })
                assert isinstance(store, S3BlobStore)

    def test_none_config(self):
        store = create_blob_store(None)
        from semantiscan.ingestion.blob_store.local_store import LocalBlobStore
        assert isinstance(store, LocalBlobStore)
