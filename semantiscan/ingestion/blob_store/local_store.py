# semantiscan/ingestion/blob_store/local_store.py
"""
LocalBlobStore — filesystem-based content-addressed blob store.

Stores binary assets (extracted images, page rasters, original files)
in a local directory using SHA-256 content-addressing.  Identical blobs
across documents are stored once (deduplication by hash).

URI format: ``blob://<sha256_hex>.<extension>``

The extension is derived from the ``content_type`` MIME type.
Metadata is stored in a JSON sidecar file (``<hash>.meta.json``).

File permissions: restrictive (0o600 for data, 0o700 for directories)
per §21.4 of the spec.

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §15.1
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §21.4

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# MIME type → file extension mapping (common types)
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

_BLOB_URI_SCHEME = "blob://"


def _content_hash(data: bytes) -> str:
    """Compute SHA-256 hex digest of binary data."""
    return hashlib.sha256(data).hexdigest()


def _ext_from_mime(content_type: str) -> str:
    """Derive a file extension from a MIME type.

    Falls back to ``"bin"`` for unknown types.
    """
    # Normalize (strip parameters like "; charset=utf-8")
    base_type = content_type.split(";")[0].strip().lower()
    return _MIME_TO_EXT.get(base_type, "bin")


def _parse_uri(uri: str) -> tuple[str, str]:
    """Parse a blob URI into (hash, extension).

    Args:
        uri: A URI of the form ``blob://<hash>.<ext>``.

    Returns:
        ``(hash_hex, extension)`` tuple.

    Raises:
        ValueError: If the URI format is invalid.
    """
    if not uri.startswith(_BLOB_URI_SCHEME):
        raise ValueError(f"Invalid blob URI scheme: {uri!r}")
    name = uri[len(_BLOB_URI_SCHEME):]
    if "." not in name:
        raise ValueError(f"Invalid blob URI (no extension): {uri!r}")
    hash_hex, ext = name.rsplit(".", 1)
    if not hash_hex or len(hash_hex) != 64:
        raise ValueError(f"Invalid blob URI (bad hash): {uri!r}")
    return hash_hex, ext


class LocalBlobStore:
    """Filesystem-based content-addressed blob store.

    Args:
        base_dir: Root directory for blob storage.
            Created with restrictive permissions if it doesn't exist.

    Example::

        store = LocalBlobStore(Path("~/.local/share/semantiscan/blobs"))
        uri = await store.put(image_bytes, content_type="image/png")
        data = await store.get(uri)
        assert data == image_bytes
    """

    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = Path(base_dir).expanduser().resolve()
        self._ensure_dir(self._base_dir)

    # ── BlobStoreProtocol implementation ───────────────────────

    async def put(
        self,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Store binary data.  Returns a content-addressed blob URI.

        If a blob with the same hash already exists, this is a no-op
        (deduplication).  Metadata is merged if the blob already exists.
        """
        if not data:
            raise ValueError("Cannot store empty data")

        hash_hex = _content_hash(data)
        ext = _ext_from_mime(content_type)
        uri = f"{_BLOB_URI_SCHEME}{hash_hex}.{ext}"

        blob_path = self._blob_path(hash_hex, ext)
        meta_path = self._meta_path(hash_hex, ext)

        if blob_path.exists():
            # Deduplication: blob already stored.  Merge metadata if new.
            logger.debug("Blob already exists: %s", uri)
            if metadata:
                existing_meta = self._read_meta(meta_path)
                user_meta = existing_meta.get("user_metadata", {})
                user_meta.update(metadata)
                existing_meta["user_metadata"] = user_meta
                self._write_meta(meta_path, existing_meta)
            return uri

        # Write blob data with restrictive permissions
        self._ensure_dir(blob_path.parent)
        blob_path.write_bytes(data)
        os.chmod(blob_path, 0o600)

        # Write sidecar metadata
        full_meta: dict[str, Any] = {
            "content_type": content_type,
            "size_bytes": len(data),
            "hash": hash_hex,
        }
        if metadata:
            full_meta["user_metadata"] = metadata
        self._write_meta(meta_path, full_meta)

        logger.debug("Stored blob: %s (%d bytes)", uri, len(data))
        return uri

    async def get(self, uri: str) -> bytes | None:
        """Retrieve binary data by URI.  Returns None if not found."""
        try:
            hash_hex, ext = _parse_uri(uri)
        except ValueError:
            logger.warning("Invalid blob URI: %s", uri)
            return None

        blob_path = self._blob_path(hash_hex, ext)
        if not blob_path.exists():
            return None
        return blob_path.read_bytes()

    async def delete(self, uri: str) -> bool:
        """Delete a blob and its metadata sidecar."""
        try:
            hash_hex, ext = _parse_uri(uri)
        except ValueError:
            return False

        blob_path = self._blob_path(hash_hex, ext)
        meta_path = self._meta_path(hash_hex, ext)
        deleted = False

        if blob_path.exists():
            blob_path.unlink()
            deleted = True
        if meta_path.exists():
            meta_path.unlink()

        return deleted

    async def exists(self, uri: str) -> bool:
        """Check if a blob exists."""
        try:
            hash_hex, ext = _parse_uri(uri)
        except ValueError:
            return False
        return self._blob_path(hash_hex, ext).exists()

    # ── Metadata access ────────────────────────────────────────

    async def get_metadata(self, uri: str) -> dict[str, Any] | None:
        """Retrieve sidecar metadata for a blob.

        Args:
            uri: Blob URI.

        Returns:
            Metadata dict, or None if the blob doesn't exist.
        """
        try:
            hash_hex, ext = _parse_uri(uri)
        except ValueError:
            return None
        meta_path = self._meta_path(hash_hex, ext)
        if not meta_path.exists():
            return None
        return self._read_meta(meta_path)

    # ── Storage stats ──────────────────────────────────────────

    async def stats(self) -> dict[str, Any]:
        """Return storage statistics.

        Returns:
            Dict with ``blob_count``, ``total_bytes``, ``base_dir``.
        """
        blob_count = 0
        total_bytes = 0
        for path in self._base_dir.rglob("*"):
            if path.is_file() and not path.name.endswith(".meta.json"):
                blob_count += 1
                total_bytes += path.stat().st_size
        return {
            "blob_count": blob_count,
            "total_bytes": total_bytes,
            "base_dir": str(self._base_dir),
        }

    # ── Internal helpers ───────────────────────────────────────

    def _blob_path(self, hash_hex: str, ext: str) -> Path:
        """Compute the filesystem path for a blob.

        Uses 2-level directory sharding (first 2 + next 2 hex chars)
        to avoid excessive files in a single directory.
        """
        return self._base_dir / hash_hex[:2] / hash_hex[2:4] / f"{hash_hex}.{ext}"

    def _meta_path(self, hash_hex: str, ext: str) -> Path:
        """Compute the path for a blob's metadata sidecar."""
        return self._base_dir / hash_hex[:2] / hash_hex[2:4] / f"{hash_hex}.{ext}.meta.json"

    @staticmethod
    def _ensure_dir(directory: Path) -> None:
        """Create directory with restrictive permissions if needed."""
        directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(directory, 0o700)
        except OSError:
            pass  # Some filesystems don't support chmod

    @staticmethod
    def _write_meta(path: Path, meta: dict[str, Any]) -> None:
        """Write metadata to a JSON sidecar file."""
        path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _read_meta(path: Path) -> dict[str, Any]:
        """Read metadata from a JSON sidecar file."""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def __repr__(self) -> str:
        return f"LocalBlobStore(base_dir={self._base_dir!r})"
