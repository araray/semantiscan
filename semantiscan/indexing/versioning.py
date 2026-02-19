# semantiscan/indexing/versioning.py
"""
Document versioning and content-hash deduplication (§62).

Tracks document versions by content hash to prevent storing the same
chunk twice, and supports rollback to previous versions of a collection.

Design:
    - **ContentHashIndex**: In-memory (or SQLite-backed) index mapping
      content hashes to chunk IDs across collections.
    - **VersionManager**: Tracks snapshots of collection state and supports
      rollback to any previous snapshot.
    - **Dedup at ingestion**: The ``deduplicate_chunks()`` function filters
      out chunks whose content hash already exists in the target collection.

Storage:
    Version metadata is stored as JSON files alongside the vector store
    (``{data_dir}/.semantiscan/versions/``).  This keeps versioning
    orthogonal to the storage backend and works with both ChromaDB and
    pgvector.

Usage::

    from semantiscan.indexing.versioning import VersionManager, deduplicate_chunks

    vm = VersionManager(data_dir="/path/to/project")

    # Before indexing, filter duplicates
    new_chunks = deduplicate_chunks(chunks, collection="my-proj", vm=vm)

    # After indexing, snapshot the collection state
    snapshot_id = vm.create_snapshot("my-proj", chunk_ids=all_ids, metadata={...})

    # Rollback to a previous version
    removed, restored = await vm.rollback("my-proj", snapshot_id, storage=store)

References:
    - SEMANTISCAN_SPECIFICATION.md Section 62 (Document Versioning & Deduplication)
    - SEMANTISCAN_SPECIFICATION.md Section 15 (Indexing & Incremental Updates)
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# =============================================================================
# CONTENT HASHING
# =============================================================================


def content_hash(text: str) -> str:
    """Compute a stable SHA-256 content hash for a text string.

    The hash is hex-encoded and truncated to 16 chars for compactness.
    This is sufficient for deduplication purposes (64-bit collision space).

    Args:
        text: Text content to hash.

    Returns:
        16-character hex digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# =============================================================================
# SNAPSHOT DATA MODEL
# =============================================================================


@dataclass
class VersionSnapshot:
    """Immutable snapshot of a collection's state at a point in time.

    Attributes:
        snapshot_id: Unique identifier for this snapshot (timestamp-based).
        collection: Collection name.
        chunk_ids: Ordered list of chunk IDs in the collection at snapshot time.
        content_hashes: Dict mapping chunk_id → content_hash.
        created_at: Unix timestamp when the snapshot was created.
        metadata: Optional user-supplied metadata (e.g., commit hash, reason).
    """

    snapshot_id: str
    collection: str
    chunk_ids: list[str]
    content_hashes: dict[str, str]
    created_at: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "snapshot_id": self.snapshot_id,
            "collection": self.collection,
            "chunk_ids": self.chunk_ids,
            "content_hashes": self.content_hashes,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VersionSnapshot:
        """Deserialize from a dict."""
        return cls(
            snapshot_id=data["snapshot_id"],
            collection=data["collection"],
            chunk_ids=data["chunk_ids"],
            content_hashes=data.get("content_hashes", {}),
            created_at=data["created_at"],
            metadata=data.get("metadata", {}),
        )


# =============================================================================
# DEDUPLICATION
# =============================================================================


@dataclass
class DeduplicationResult:
    """Result of a deduplication pass.

    Attributes:
        unique_chunks: Chunks that are new (not duplicated).
        duplicate_count: Number of duplicates that were filtered out.
        duplicate_hashes: Set of content hashes that were duplicates.
    """

    unique_chunks: list[Any]
    duplicate_count: int
    duplicate_hashes: set[str] = field(default_factory=set)


def deduplicate_chunks(
    chunks: list[Any],
    *,
    existing_hashes: set[str] | None = None,
    content_attr: str = "content",
) -> DeduplicationResult:
    """Filter out chunks whose content already exists in the collection.

    Deduplication is based on content hashing — two chunks with identical
    text content (after normalisation) are considered duplicates regardless
    of their source file or line numbers.

    Args:
        chunks: List of chunk objects (must have a *content_attr* attribute
                or a ``content`` key if dicts).
        existing_hashes: Set of content hashes already in the collection.
                         If None, only intra-batch dedup is performed.
        content_attr: Attribute name to read content from chunk objects.

    Returns:
        :class:`DeduplicationResult` with unique chunks and statistics.
    """
    seen: set[str] = set(existing_hashes) if existing_hashes else set()
    unique: list[Any] = []
    dup_hashes: set[str] = set()
    dup_count = 0

    for chunk in chunks:
        # Extract content from various chunk types
        if isinstance(chunk, dict):
            text = chunk.get(content_attr, chunk.get("content", ""))
        elif hasattr(chunk, content_attr):
            text = getattr(chunk, content_attr)
        else:
            text = str(chunk)

        h = content_hash(text)

        if h in seen:
            dup_count += 1
            dup_hashes.add(h)
            logger.debug("Dedup: skipping chunk with hash %s", h)
        else:
            seen.add(h)
            unique.append(chunk)

    if dup_count > 0:
        logger.info(
            "Deduplication: filtered %d duplicates from %d chunks (%.0f%%)",
            dup_count,
            len(chunks),
            (dup_count / len(chunks) * 100) if chunks else 0,
        )

    return DeduplicationResult(
        unique_chunks=unique,
        duplicate_count=dup_count,
        duplicate_hashes=dup_hashes,
    )


# =============================================================================
# VERSION MANAGER
# =============================================================================


class VersionManager:
    """Manages collection version snapshots and rollback.

    Stores snapshot metadata as JSON files under
    ``{data_dir}/.semantiscan/versions/{collection}/``.

    Args:
        data_dir: Root directory for version data storage.
                  Defaults to the current working directory.

    Example::

        vm = VersionManager(data_dir="/my/project")
        snap = vm.create_snapshot("coll", chunk_ids=["c1", "c2"],
                                  content_hashes={"c1": "abc", "c2": "def"})
        history = vm.list_snapshots("coll")
        await vm.rollback("coll", snap.snapshot_id, storage=store)
    """

    def __init__(self, data_dir: str | Path | None = None) -> None:
        if data_dir is None:
            self._base = Path.cwd() / ".semantiscan" / "versions"
        else:
            self._base = Path(data_dir) / ".semantiscan" / "versions"

        # In-memory cache: collection → set of content hashes
        self._hash_index: dict[str, set[str]] = {}

    # -- Snapshot CRUD --------------------------------------------------------

    def create_snapshot(
        self,
        collection: str,
        *,
        chunk_ids: list[str],
        content_hashes: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> VersionSnapshot:
        """Create a new version snapshot for a collection.

        Args:
            collection: Collection name.
            chunk_ids: All chunk IDs currently in the collection.
            content_hashes: Mapping of chunk_id → content_hash.
            metadata: Optional metadata (commit hash, timestamp, etc.).

        Returns:
            The created :class:`VersionSnapshot`.
        """
        now = time.time()
        snapshot_id = f"{collection}_{int(now * 1000)}"

        snapshot = VersionSnapshot(
            snapshot_id=snapshot_id,
            collection=collection,
            chunk_ids=chunk_ids,
            content_hashes=content_hashes or {},
            created_at=now,
            metadata=metadata or {},
        )

        # Persist to disk
        coll_dir = self._base / collection
        coll_dir.mkdir(parents=True, exist_ok=True)
        snap_file = coll_dir / f"{snapshot_id}.json"
        snap_file.write_text(json.dumps(snapshot.to_dict(), indent=2))

        # Update in-memory hash index
        if content_hashes:
            if collection not in self._hash_index:
                self._hash_index[collection] = set()
            self._hash_index[collection].update(content_hashes.values())

        logger.info(
            "Created snapshot %s for collection %s (%d chunks)",
            snapshot_id,
            collection,
            len(chunk_ids),
        )
        return snapshot

    def list_snapshots(self, collection: str) -> list[VersionSnapshot]:
        """List all snapshots for a collection, newest first.

        Args:
            collection: Collection name.

        Returns:
            List of :class:`VersionSnapshot` sorted by created_at descending.
        """
        coll_dir = self._base / collection
        if not coll_dir.exists():
            return []

        snapshots = []
        for f in coll_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text())
                snapshots.append(VersionSnapshot.from_dict(data))
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Skipping corrupt snapshot file %s: %s", f, e)

        snapshots.sort(key=lambda s: s.created_at, reverse=True)
        return snapshots

    def get_snapshot(self, collection: str, snapshot_id: str) -> VersionSnapshot | None:
        """Retrieve a specific snapshot by ID.

        Args:
            collection: Collection name.
            snapshot_id: Snapshot identifier.

        Returns:
            The :class:`VersionSnapshot` or ``None`` if not found.
        """
        snap_file = self._base / collection / f"{snapshot_id}.json"
        if not snap_file.exists():
            return None
        try:
            data = json.loads(snap_file.read_text())
            return VersionSnapshot.from_dict(data)
        except (json.JSONDecodeError, KeyError):
            return None

    def delete_snapshot(self, collection: str, snapshot_id: str) -> bool:
        """Delete a snapshot.

        Args:
            collection: Collection name.
            snapshot_id: Snapshot identifier.

        Returns:
            True if deleted, False if not found.
        """
        snap_file = self._base / collection / f"{snapshot_id}.json"
        if snap_file.exists():
            snap_file.unlink()
            logger.info("Deleted snapshot %s", snapshot_id)
            return True
        return False

    # -- Content hash index ---------------------------------------------------

    def get_collection_hashes(self, collection: str) -> set[str]:
        """Get all known content hashes for a collection.

        Loads from the latest snapshot if not already cached.

        Args:
            collection: Collection name.

        Returns:
            Set of content hashes.
        """
        if collection not in self._hash_index:
            snapshots = self.list_snapshots(collection)
            if snapshots:
                latest = snapshots[0]
                self._hash_index[collection] = set(latest.content_hashes.values())
            else:
                self._hash_index[collection] = set()
        return self._hash_index[collection]

    def update_hashes(self, collection: str, new_hashes: dict[str, str]) -> None:
        """Add new content hashes to the in-memory index.

        Args:
            collection: Collection name.
            new_hashes: Mapping of chunk_id → content_hash.
        """
        if collection not in self._hash_index:
            self._hash_index[collection] = set()
        self._hash_index[collection].update(new_hashes.values())

    # -- Rollback -------------------------------------------------------------

    async def rollback(
        self,
        collection: str,
        snapshot_id: str,
        *,
        storage: Any,
    ) -> tuple[int, int]:
        """Rollback a collection to a previous snapshot state.

        Compares the current collection state with the target snapshot
        and removes chunks that were added after the snapshot.

        Args:
            collection: Collection name.
            snapshot_id: Target snapshot to rollback to.
            storage: A :class:`~semantiscan.protocols.VectorStoreProtocol`.

        Returns:
            Tuple of (chunks_removed, chunks_in_target).

        Raises:
            ValueError: If the snapshot is not found.
        """
        snapshot = self.get_snapshot(collection, snapshot_id)
        if snapshot is None:
            raise ValueError(f"Snapshot not found: {snapshot_id}")

        target_ids = set(snapshot.chunk_ids)

        # Get current collection state — we need to find IDs to remove.
        # We query a large number to get as much as possible.
        # NOTE: This relies on storage.get() or iterating. Since our protocol
        # doesn't have a "list all IDs" method, we use collection_info for
        # count and then strategically delete.
        current_count = await storage.count(collection)
        logger.info(
            "Rollback %s to %s: current=%d, target=%d",
            collection,
            snapshot_id,
            current_count,
            len(target_ids),
        )

        # Delete chunks not in the target snapshot
        # We use metadata-based filtering if available, or iterate.
        # For now, we delete by fetching known IDs from snapshot history.
        all_snapshots = self.list_snapshots(collection)

        # Collect all IDs from snapshots newer than the target
        ids_to_remove: list[str] = []
        for snap in all_snapshots:
            if snap.created_at <= snapshot.created_at:
                break
            for cid in snap.chunk_ids:
                if cid not in target_ids:
                    ids_to_remove.append(cid)

        # Deduplicate removal list
        ids_to_remove = list(set(ids_to_remove))

        removed = 0
        if ids_to_remove:
            removed = await storage.delete(collection, ids=ids_to_remove)
            logger.info("Rollback removed %d chunks from %s", removed, collection)

        # Update hash index to reflect rolled-back state
        self._hash_index[collection] = set(snapshot.content_hashes.values())

        return removed, len(target_ids)
