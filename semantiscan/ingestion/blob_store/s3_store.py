# semantiscan/ingestion/blob_store/s3_store.py
"""
S3BlobStore — S3-compatible content-addressed blob store.

Stores binary assets (extracted images, page rasters, original files)
in an S3 bucket using SHA-256 content-addressing.  Identical blobs
across documents are stored once (deduplication by hash).

URI format: ``s3://<bucket>/<prefix><sha256_hex>.<extension>``

The extension is derived from the ``content_type`` MIME type.
Metadata is stored as S3 object user-metadata (``x-amz-meta-*`` headers).

Requires ``boto3`` (optional dependency: ``pip install boto3``).

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §15.1
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §21.4

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def has_boto3() -> bool:
    """Check if boto3 is available."""
    try:
        import boto3  # noqa: F401
        return True
    except ImportError:
        return False


# MIME type → file extension mapping (shared with local_store)
_MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/tiff": "tiff",
    "image/webp": "webp",
    "image/svg+xml": "svg",
    "image/bmp": "bmp",
    "application/pdf": "pdf",
    "application/octet-stream": "bin",
    "text/plain": "txt",
    "text/html": "html",
    "text/xml": "xml",
    "application/json": "json",
}


def _content_hash(data: bytes) -> str:
    """Compute SHA-256 hex digest of binary data."""
    return hashlib.sha256(data).hexdigest()


def _ext_from_mime(content_type: str) -> str:
    """Derive a file extension from a MIME type.

    Falls back to ``"bin"`` for unknown types.
    """
    base_type = content_type.split(";")[0].strip().lower()
    return _MIME_TO_EXT.get(base_type, "bin")


def _parse_s3_uri(uri: str) -> tuple[str, str, str]:
    """Parse an S3 URI into (bucket, key, extension).

    Args:
        uri: A URI of the form ``s3://<bucket>/<key>``.

    Returns:
        ``(bucket, key, extension)`` tuple.

    Raises:
        ValueError: If the URI format is invalid.
    """
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI scheme: {uri!r}")
    rest = uri[5:]  # strip "s3://"
    if "/" not in rest:
        raise ValueError(f"Invalid S3 URI (no key): {uri!r}")
    bucket, key = rest.split("/", 1)
    if not bucket:
        raise ValueError(f"Invalid S3 URI (empty bucket): {uri!r}")
    if not key:
        raise ValueError(f"Invalid S3 URI (empty key): {uri!r}")
    if "." in key.rsplit("/", 1)[-1]:
        ext = key.rsplit(".", 1)[-1]
    else:
        ext = "bin"
    return bucket, key, ext


class S3BlobStore:
    """S3-compatible content-addressed blob store.

    Uses SHA-256 content-addressing for deduplication.  Objects are
    stored at ``<prefix><sha256_hex>.<ext>`` within the configured
    bucket.  Metadata is stored as S3 user-metadata on each object.

    The store uses a 2-level directory structure via path prefixes
    (first 2 + next 2 hex chars) matching the local blob store layout
    for consistency.

    Args:
        bucket: S3 bucket name.
        prefix: Key prefix within the bucket (e.g., ``"semantiscan/"``).
            Defaults to empty string.
        region_name: AWS region.  If ``None``, uses boto3 defaults.
        endpoint_url: Custom endpoint URL for S3-compatible services
            (e.g., MinIO, DigitalOcean Spaces, Backblaze B2).
        aws_access_key_id: Explicit AWS credentials.  If ``None``,
            uses boto3's default credential chain (env vars, IAM role,
            config files).
        aws_secret_access_key: Explicit AWS secret key.

    Example::

        store = S3BlobStore(
            bucket="my-semantiscan-assets",
            prefix="blobs/",
        )
        uri = await store.put(image_bytes, content_type="image/png")
        data = await store.get(uri)
        assert data == image_bytes

    Raises:
        ImportError: If ``boto3`` is not installed.
    """

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        region_name: str | None = None,
        endpoint_url: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
    ) -> None:
        if not has_boto3():
            raise ImportError(
                "boto3 is required for S3BlobStore. "
                "Install it with: pip install boto3"
            )

        import boto3

        self._bucket = bucket
        self._prefix = prefix

        # Build client kwargs, omitting None values
        client_kwargs: dict[str, Any] = {}
        if region_name:
            client_kwargs["region_name"] = region_name
        if endpoint_url:
            client_kwargs["endpoint_url"] = endpoint_url
        if aws_access_key_id:
            client_kwargs["aws_access_key_id"] = aws_access_key_id
        if aws_secret_access_key:
            client_kwargs["aws_secret_access_key"] = aws_secret_access_key

        self._client = boto3.client("s3", **client_kwargs)

    # ── BlobStoreProtocol implementation ───────────────────────

    async def put(
        self,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Store binary data in S3.  Returns a content-addressed S3 URI.

        If an object with the same hash already exists, this is a no-op
        (deduplication).  Metadata is merged on re-put.
        """
        if not data:
            raise ValueError("Cannot store empty data")

        hash_hex = _content_hash(data)
        ext = _ext_from_mime(content_type)
        key = self._object_key(hash_hex, ext)
        uri = f"s3://{self._bucket}/{key}"

        # Check for existing object (deduplication)
        if await self._object_exists(key):
            logger.debug("S3 blob already exists: %s", uri)
            # Merge metadata if provided
            if metadata:
                await self._merge_metadata(key, metadata)
            return uri

        # Build S3 user-metadata (must be string values)
        s3_metadata: dict[str, str] = {
            "content-hash": hash_hex,
            "size-bytes": str(len(data)),
        }
        if metadata:
            # Prefix user metadata to avoid collisions
            for k, v in metadata.items():
                s3_metadata[f"user-{k}"] = str(v)

        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
                Metadata=s3_metadata,
            )
            logger.debug("Stored S3 blob: %s (%d bytes)", uri, len(data))
        except Exception as e:
            logger.error("Failed to store S3 blob %s: %s", uri, e)
            raise

        return uri

    async def get(self, uri: str) -> bytes | None:
        """Retrieve binary data by S3 URI.  Returns None if not found."""
        try:
            bucket, key, _ext = _parse_s3_uri(uri)
        except ValueError:
            logger.warning("Invalid S3 URI: %s", uri)
            return None

        if bucket != self._bucket:
            logger.warning(
                "S3 URI bucket %r does not match store bucket %r",
                bucket, self._bucket,
            )
            return None

        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            return response["Body"].read()
        except self._client.exceptions.NoSuchKey:
            return None
        except Exception as e:
            logger.warning("Failed to get S3 blob %s: %s", uri, e)
            return None

    async def delete(self, uri: str) -> bool:
        """Delete an S3 object."""
        try:
            bucket, key, _ext = _parse_s3_uri(uri)
        except ValueError:
            return False

        if bucket != self._bucket:
            return False

        # Check existence first (S3 delete is idempotent, but we
        # need to return whether it was actually there)
        if not await self._object_exists(key):
            return False

        try:
            self._client.delete_object(Bucket=self._bucket, Key=key)
            return True
        except Exception as e:
            logger.warning("Failed to delete S3 blob %s: %s", uri, e)
            return False

    async def exists(self, uri: str) -> bool:
        """Check if an S3 object exists."""
        try:
            bucket, key, _ext = _parse_s3_uri(uri)
        except ValueError:
            return False

        if bucket != self._bucket:
            return False

        return await self._object_exists(key)

    # ── Metadata access ────────────────────────────────────────

    async def get_metadata(self, uri: str) -> dict[str, Any] | None:
        """Retrieve S3 object metadata.

        Args:
            uri: S3 URI.

        Returns:
            Metadata dict, or None if the object doesn't exist.
        """
        try:
            bucket, key, _ext = _parse_s3_uri(uri)
        except ValueError:
            return None

        if bucket != self._bucket:
            return None

        try:
            response = self._client.head_object(Bucket=self._bucket, Key=key)
            raw_meta = response.get("Metadata", {})
            # Reconstruct structured metadata
            result: dict[str, Any] = {
                "content_type": response.get("ContentType", ""),
                "size_bytes": response.get("ContentLength", 0),
                "hash": raw_meta.get("content-hash", ""),
            }
            # Extract user-prefixed metadata
            user_meta: dict[str, str] = {}
            for k, v in raw_meta.items():
                if k.startswith("user-"):
                    user_meta[k[5:]] = v
            if user_meta:
                result["user_metadata"] = user_meta
            return result
        except Exception:
            return None

    # ── Storage stats ──────────────────────────────────────────

    async def stats(self) -> dict[str, Any]:
        """Return storage statistics for the configured prefix.

        Returns:
            Dict with ``blob_count``, ``total_bytes``, ``bucket``,
            ``prefix``.
        """
        blob_count = 0
        total_bytes = 0

        try:
            paginator = self._client.get_paginator("list_objects_v2")
            page_kwargs: dict[str, Any] = {"Bucket": self._bucket}
            if self._prefix:
                page_kwargs["Prefix"] = self._prefix

            for page in paginator.paginate(**page_kwargs):
                for obj in page.get("Contents", []):
                    # Skip metadata sidecar markers (not used in S3
                    # store — metadata is in object headers)
                    blob_count += 1
                    total_bytes += obj.get("Size", 0)
        except Exception as e:
            logger.warning("Failed to list S3 objects for stats: %s", e)

        return {
            "blob_count": blob_count,
            "total_bytes": total_bytes,
            "bucket": self._bucket,
            "prefix": self._prefix,
        }

    # ── Internal helpers ───────────────────────────────────────

    def _object_key(self, hash_hex: str, ext: str) -> str:
        """Compute the S3 object key for a blob.

        Uses 2-level directory sharding (first 2 + next 2 hex chars)
        matching the local blob store layout.
        """
        return f"{self._prefix}{hash_hex[:2]}/{hash_hex[2:4]}/{hash_hex}.{ext}"

    async def _object_exists(self, key: str) -> bool:
        """Check if an S3 object exists by key."""
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception:
            return False

    async def _merge_metadata(self, key: str, new_metadata: dict[str, str]) -> None:
        """Merge new user metadata into an existing S3 object.

        S3 metadata replacement requires a COPY operation (metadata is
        immutable on existing objects).  This reads existing metadata,
        merges new values, and performs a copy-in-place.
        """
        try:
            response = self._client.head_object(Bucket=self._bucket, Key=key)
            existing = response.get("Metadata", {})
            content_type = response.get("ContentType", "application/octet-stream")

            for k, v in new_metadata.items():
                existing[f"user-{k}"] = str(v)

            self._client.copy_object(
                Bucket=self._bucket,
                Key=key,
                CopySource={"Bucket": self._bucket, "Key": key},
                Metadata=existing,
                ContentType=content_type,
                MetadataDirective="REPLACE",
            )
        except Exception as e:
            logger.warning("Failed to merge metadata for %s: %s", key, e)

    def __repr__(self) -> str:
        return (
            f"S3BlobStore(bucket={self._bucket!r}, "
            f"prefix={self._prefix!r})"
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_blob_store(
    config: dict[str, Any] | None = None,
) -> Any:
    """Create a blob store based on configuration.

    Reads ``blob_store`` key from config to select backend:
    - ``"local"`` (default) → :class:`LocalBlobStore`
    - ``"s3"`` → :class:`S3BlobStore`

    Args:
        config: Document configuration dict.  Expected keys:
            ``blob_store``, ``blob_store_path``, ``blob_store_bucket``,
            ``blob_store_prefix``, ``blob_store_region``,
            ``blob_store_endpoint_url``.

    Returns:
        A blob store instance.

    Raises:
        ImportError: If ``"s3"`` is selected but ``boto3`` is not installed.
        ValueError: If ``"s3"`` is selected but ``blob_store_bucket`` is
            not configured.
    """
    from .local_store import LocalBlobStore

    cfg = config or {}
    backend = cfg.get("blob_store", "local")

    if backend == "s3":
        bucket = cfg.get("blob_store_bucket", "")
        if not bucket:
            raise ValueError(
                "blob_store_bucket must be configured for S3 blob store"
            )
        return S3BlobStore(
            bucket=bucket,
            prefix=cfg.get("blob_store_prefix", ""),
            region_name=cfg.get("blob_store_region") or None,
            endpoint_url=cfg.get("blob_store_endpoint_url") or None,
        )
    else:
        # Default: local filesystem
        base_dir = cfg.get(
            "blob_store_path",
            "~/.local/share/semantiscan/blobs",
        )
        return LocalBlobStore(base_dir)
