"""Exact-generation ingestion for provenance-sensitive retrieval indexes.

The ordinary vector-store contract intentionally has upsert semantics.  This
module adds a narrower API for callers that already own chunking and source
provenance and need Semantiscan to preserve that exact generation.

An exact generation is *custody sealed*, not storage immutable: this module
verifies every stored ID, document, and caller metadata value before issuing a
receipt, but a holder of direct vector-store credentials can still mutate the
collection afterwards.  Production deployments should therefore give those
credentials only to the service enforcing this contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, cast

from ..exceptions import IndexingError
from ..protocols import EmbedderProtocol, VectorStoreProtocol

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_COLLECTION_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_RESERVED_PREFIX = "semantiscan_exact_"
_CONTRACT_VERSION = "semantiscan.exact-generation.v1"
_MAX_CHUNK_BYTES = 8 * 1024 * 1024
_MAX_METADATA_BYTES = 256 * 1024
_MAX_METADATA_KEY_BYTES = 256
_MAX_METADATA_STRING_BYTES = 64 * 1024


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _same_scalar(stored: Any, expected: str | int | float | bool) -> bool:
    # Canonical JSON distinguishes booleans, integers, floats and signed zeros.
    if type(stored) is not type(expected):
        return False
    if isinstance(expected, float):
        return stored.hex() == expected.hex()
    return stored == expected


def _validate_metadata(metadata: Mapping[str, Any], *, field_name: str) -> None:
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if len(key.encode("utf-8")) > _MAX_METADATA_KEY_BYTES:
            raise ValueError(f"{field_name} key exceeds {_MAX_METADATA_KEY_BYTES} bytes")
        if key.startswith(_RESERVED_PREFIX):
            raise ValueError(f"{field_name} key uses reserved prefix {_RESERVED_PREFIX!r}")
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"{field_name}[{key!r}] must be a scalar value")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name}[{key!r}] must be finite")
        if isinstance(value, str) and len(value.encode("utf-8")) > _MAX_METADATA_STRING_BYTES:
            raise ValueError(f"{field_name}[{key!r}] exceeds {_MAX_METADATA_STRING_BYTES} bytes")
    if len(_canonical_json(dict(metadata))) > _MAX_METADATA_BYTES:
        raise ValueError(f"{field_name} exceeds {_MAX_METADATA_BYTES} encoded bytes")


@dataclass(frozen=True, slots=True)
class ExactIndexChunk:
    """A caller-chunked document with a stable ID and scalar provenance."""

    chunk_id: str
    content: str
    metadata: Mapping[str, str | int | float | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id or len(self.chunk_id.encode("utf-8")) > 512:
            raise ValueError("chunk_id must contain between 1 and 512 UTF-8 bytes")
        if not self.content:
            raise ValueError("content must not be empty")
        if len(self.content.encode("utf-8")) > _MAX_CHUNK_BYTES:
            raise ValueError(f"content exceeds {_MAX_CHUNK_BYTES} UTF-8 bytes")
        _validate_metadata(self.metadata, field_name="metadata")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def content_digest(self) -> str:
        """SHA-256 of the exact UTF-8 document stored in the vector backend."""
        return _sha256(self.content.encode("utf-8"))

    @property
    def manifest_entry(self) -> dict[str, Any]:
        """Canonical, content-addressed representation used by the generation."""
        return {
            "chunk_id": self.chunk_id,
            "content_digest": self.content_digest,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class ExactIndexGeneration:
    """A deterministic set of chunks and generation-level provenance."""

    chunks: tuple[ExactIndexChunk, ...]
    metadata: Mapping[str, str | int | float | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "chunks", tuple(self.chunks))
        if not self.chunks:
            raise ValueError("an exact index generation must contain at least one chunk")
        if any(not isinstance(chunk, ExactIndexChunk) for chunk in self.chunks):
            raise ValueError("chunks must contain only ExactIndexChunk values")
        ids = [chunk.chunk_id for chunk in self.chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("chunk_id values must be unique within a generation")
        _validate_metadata(self.metadata, field_name="generation metadata")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def manifest(self) -> dict[str, Any]:
        """The canonical generation manifest, with hashes in place of chunk text."""
        return {
            "contract": _CONTRACT_VERSION,
            "metadata": dict(self.metadata),
            "chunks": [
                chunk.manifest_entry
                for chunk in sorted(self.chunks, key=lambda candidate: candidate.chunk_id)
            ],
        }

    @property
    def digest(self) -> str:
        """Deterministic digest over metadata and chunks, independent of input order."""
        return _sha256(_canonical_json(self.manifest))

    @property
    def collection_metadata(self) -> dict[str, str | int | float | bool]:
        """Metadata written when the generation collection is first created."""
        return {
            **self.metadata,
            "semantiscan_exact_contract": _CONTRACT_VERSION,
            "semantiscan_exact_generation_digest": self.digest,
            "semantiscan_exact_generation_count": len(self.chunks),
        }


@dataclass(frozen=True, slots=True)
class ExactIndexReceipt:
    """Proof that one exact generation was verified in one collection."""

    collection: str
    generation_digest: str
    chunk_count: int
    embedding_dimension: int
    backend: str
    created: bool
    seal_scope: str = "api-custody"
    backend_immutable: bool = False

    def __post_init__(self) -> None:
        if not self.collection or not _COLLECTION_RE.fullmatch(self.collection):
            raise ValueError("collection is invalid")
        if not _DIGEST_RE.fullmatch(self.generation_digest):
            raise ValueError("generation_digest must be a lowercase SHA-256 digest")
        if (
            type(self.chunk_count) is not int
            or type(self.embedding_dimension) is not int
            or self.chunk_count <= 0
            or self.embedding_dimension <= 0
        ):
            raise ValueError("receipt counts and dimensions must be positive")
        if self.seal_scope != "api-custody" or self.backend_immutable:
            raise ValueError("exact-generation v1 receipts are API-custody seals")

    @property
    def digest(self) -> str:
        """Deterministic digest of the verified receipt fields."""
        return _sha256(
            _canonical_json(
                {
                    "contract": _CONTRACT_VERSION,
                    "collection": self.collection,
                    "generation_digest": self.generation_digest,
                    "chunk_count": self.chunk_count,
                    "embedding_dimension": self.embedding_dimension,
                    "backend": self.backend,
                    "seal_scope": self.seal_scope,
                    "backend_immutable": self.backend_immutable,
                }
            )
        )


@dataclass(frozen=True, slots=True)
class ExactIndexSelection:
    """Ordered, verified reads and the original generation's custody receipt."""

    generation: ExactIndexReceipt
    chunks: tuple[ExactIndexChunk, ...]

    @property
    def digest(self) -> str:
        return _sha256(
            _canonical_json(
                {
                    "schema": "semantiscan.exact-selection.v1",
                    "receipt": self.generation.digest,
                    "chunks": [chunk.manifest_entry for chunk in self.chunks],
                }
            )
        )


def validate_exact_manifest(receipt: ExactIndexReceipt, manifest: Mapping[str, Any]) -> None:
    """Check a stored manifest against the receipt before opening its collection."""
    if not isinstance(manifest, Mapping) or set(manifest) != {"contract", "metadata", "chunks"}:
        raise ValueError("Invalid exact-generation manifest")
    if manifest["contract"] != _CONTRACT_VERSION:
        raise ValueError("Unsupported exact-generation manifest")
    metadata, rows = manifest["metadata"], manifest["chunks"]
    if not isinstance(metadata, dict) or not isinstance(rows, list):
        raise ValueError("Invalid exact-generation metadata or entries")
    _validate_metadata(metadata, field_name="generation metadata")
    ids = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"chunk_id", "content_digest", "metadata"}:
            raise ValueError("Invalid exact-generation entry")
        key, digest = row["chunk_id"], row["content_digest"]
        if (
            not isinstance(key, str)
            or not 1 <= len(key.encode("utf-8")) <= 512
            or not isinstance(digest, str)
            or not _DIGEST_RE.fullmatch(digest)
            or not isinstance(row["metadata"], dict)
        ):
            raise ValueError("Invalid exact-generation chunk ID, digest or metadata")
        _validate_metadata(row["metadata"], field_name="chunk metadata")
        ids.append(key)
    if ids != sorted(set(ids)):
        raise ValueError("Manifest chunk IDs must be unique and in canonical order")
    if (len(rows), _sha256(_canonical_json(dict(manifest)))) != (
        receipt.chunk_count,
        receipt.generation_digest,
    ):
        raise _index_error(
            "expected manifest differs from the saved receipt",
            code="EXACT_INDEX_RECEIPT_MISMATCH",
            collection=receipt.collection,
        )


async def read_exact_chunks(
    receipt: ExactIndexReceipt,
    manifest: Mapping[str, Any],
    chunk_ids: Sequence[str],
    *,
    storage: VectorStoreProtocol,
    byte_budget: int = 65_536,
) -> ExactIndexSelection:
    """Read only selected IDs under the receipt's original API-custody boundary."""
    if type(byte_budget) is not int or not 1 <= byte_budget <= _MAX_CHUNK_BYTES:
        raise ValueError(f"byte_budget must be between 1 and {_MAX_CHUNK_BYTES}")
    if isinstance(chunk_ids, (str, bytes)) or not isinstance(chunk_ids, Sequence):
        raise ValueError("Provide an ordered selection of chunk IDs")
    chosen = tuple(chunk_ids)
    if (
        not 1 <= len(chosen) <= 128
        or any(not isinstance(key, str) for key in chosen)
        or len(set(chosen)) != len(chosen)
    ):
        raise ValueError("Select one to 128 distinct chunk IDs")
    # Freeze the caller's manifest before yielding to storage.
    validate_exact_manifest(receipt, manifest)
    expected = {
        row["chunk_id"]: {**row, "metadata": dict(row["metadata"])}
        for row in manifest["chunks"]
        if row["chunk_id"] in chosen
    }
    if len(expected) != len(chosen):
        raise ValueError("Selected chunk is outside the generation manifest")
    collection = receipt.collection
    generation_metadata = dict(manifest["metadata"])
    await _verify_read_collection(receipt, generation_metadata, storage)
    chunks = []
    remaining = byte_budget
    for key in chosen:
        # Read a single document at a time so a backend cannot force the caller
        # to materialize the entire selected content before enforcing the budget.
        rows = await storage.get(collection, [key])
        if len(rows) != 1 or not isinstance(rows[0], dict) or rows[0].get("id") != key:
            raise _index_error(
                "storage did not return exactly the selected chunk",
                code="EXACT_INDEX_CHUNK_MISSING",
                collection=collection,
            )
        chunk, remaining = _verify_selected_row(
            rows[0], expected[key], receipt.generation_digest, collection, remaining
        )
        chunks.append(chunk)
    await _verify_read_collection(receipt, generation_metadata, storage)
    return ExactIndexSelection(receipt, tuple(chunks))


async def _verify_read_collection(receipt, generation_metadata, storage):
    collection = receipt.collection
    metadata = {
        **generation_metadata,
        "semantiscan_exact_contract": _CONTRACT_VERSION,
        "semantiscan_exact_generation_digest": receipt.generation_digest,
        "semantiscan_exact_generation_count": receipt.chunk_count,
        "semantiscan_exact_embedding_dimension": receipt.embedding_dimension,
    }

    info = await _verify_collection_metadata(collection, metadata, storage)
    observed = info.get("embedding_dimension")
    if info.get("backend", "unknown") != receipt.backend or (
        observed is not None and not _same_scalar(observed, receipt.embedding_dimension)
    ):
        raise _index_error(
            "storage differs from the saved receipt",
            code="EXACT_INDEX_RECEIPT_MISMATCH",
            collection=collection,
        )
    if await storage.count(collection) != receipt.chunk_count:
        raise _index_error(
            "collection count differs from the saved receipt",
            code="EXACT_INDEX_COUNT_MISMATCH",
            collection=collection,
        )


def _verify_selected_row(row, entry, generation, collection, remaining):
    key = entry["chunk_id"]
    content = row.get("document")
    if not isinstance(content, str) or not content or len(content) > remaining:
        raise _index_error(
            "selected chunk is invalid or exceeds the byte budget",
            code="EXACT_INDEX_SELECTION_INVALID",
            collection=collection,
        )
    try:
        data = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _index_error(
            "selected chunk is not UTF-8 text",
            code="EXACT_INDEX_SELECTION_INVALID",
            collection=collection,
        ) from exc
    remaining -= len(data)
    if remaining < 0:
        raise _index_error(
            "selected chunks exceed the byte budget",
            code="EXACT_INDEX_SELECTION_INVALID",
            collection=collection,
        )
    if _sha256(data) != entry["content_digest"]:
        raise _index_error(
            "selected chunk content differs from the manifest",
            code="EXACT_INDEX_CONTENT_MISMATCH",
            collection=collection,
        )
    wanted = _manifest_chunk_metadata(generation, entry)
    stored = row.get("metadata")
    if not isinstance(stored, dict) or any(
        not _same_scalar(stored.get(name), value) for name, value in wanted.items()
    ):
        raise _index_error(
            "selected chunk metadata differs from the manifest",
            code="EXACT_INDEX_CHUNK_METADATA_MISMATCH",
            collection=collection,
        )
    return ExactIndexChunk(key, content, entry["metadata"]), remaining


@dataclass(frozen=True, slots=True)
class ExactIndexHit:
    """A backend score paired with the verified bytes observed for one result."""

    chunk: ExactIndexChunk
    score: float


@dataclass(frozen=True, slots=True)
class ExactIndexSearch:
    """An ordered ranking of an explicitly scoped generation."""

    generation: ExactIndexReceipt
    hits: tuple[ExactIndexHit, ...]
    query_sha256: str
    scope_sha256: str

    @property
    def digest(self) -> str:
        return _sha256(
            _canonical_json(
                {
                    "schema": "semantiscan.exact-search.v1",
                    "receipt": self.generation.digest,
                    "query": self.query_sha256,
                    "scope": self.scope_sha256,
                    "hits": [{**hit.chunk.manifest_entry, "score": hit.score} for hit in self.hits],
                }
            )
        )


async def search_exact_chunks(
    receipt: ExactIndexReceipt,
    manifest: Mapping[str, Any],
    query_embedding: Sequence[float],
    chunk_ids: Sequence[str],
    *,
    storage: VectorStoreProtocol,
    top_k: int = 8,
    byte_budget: int = 65_536,
) -> ExactIndexSearch:
    """Rank from a registered generation, checking the bytes of every returned hit."""
    if getattr(storage, "supports_metadata_inclusion", False) is not True:
        raise ValueError("Exact search requires backend metadata inclusion filtering")
    if type(top_k) is not int or not 1 <= top_k <= 24:
        raise ValueError("top_k must be between 1 and 24")
    if type(byte_budget) is not int or not 1 <= byte_budget <= _MAX_CHUNK_BYTES:
        raise ValueError(f"byte_budget must be between 1 and {_MAX_CHUNK_BYTES}")
    if (
        not isinstance(query_embedding, Sequence)
        or len(query_embedding) != receipt.embedding_dimension
        or any(type(value) not in (int, float) for value in query_embedding)
    ):
        raise ValueError("Query vector must match the registered embedding dimension")
    try:
        vector = [float(value) for value in query_embedding]
    except OverflowError as exc:
        raise ValueError("Query vector values must be finite") from exc
    if not all(map(math.isfinite, vector)) or not any(vector):
        raise ValueError("Query vector must be finite and nonzero")
    if not isinstance(chunk_ids, Sequence) or isinstance(chunk_ids, (str, bytes)):
        raise ValueError("Choose an explicit search scope of chunk IDs")
    selected = tuple(chunk_ids)
    if (
        not 1 <= len(selected) <= 4096
        or any(not isinstance(key, str) for key in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Choose between 1 and 4096 distinct search chunk IDs")

    validate_exact_manifest(receipt, manifest)
    keys = set(selected)
    allowed = {
        row["chunk_id"]: {**row, "metadata": dict(row["metadata"])}
        for row in manifest["chunks"]
        if row["chunk_id"] in keys
    }
    if allowed.keys() != keys:
        raise ValueError("Search scope includes a chunk outside the registered generation")
    generation_metadata = dict(manifest["metadata"])
    collection, generation = receipt.collection, receipt.generation_digest
    manifest_keys = [_sha256(_canonical_json(entry)) for entry in allowed.values()]
    # A bounded, backend-side filter keeps unrelated document text out of
    # the query response. The checks below also fence a misbehaving adapter.
    filters = {"semantiscan_exact_chunk_digest": {"$in": manifest_keys}}
    await _verify_read_collection(receipt, generation_metadata, storage)
    rows = await storage.query(collection, vector, top_k=min(top_k, len(keys)), filters=filters)
    if len(rows) > min(top_k, len(keys)):
        raise _index_error(
            "Backend returned too many exact-search results",
            code="EXACT_INDEX_SEARCH_INVALID",
            collection=collection,
        )
    hits = []
    observed = set()
    for row in rows:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key in observed or key not in allowed:
            raise _index_error(
                "Backend returned an invalid or out-of-scope exact-search result",
                code="EXACT_INDEX_SEARCH_INVALID",
                collection=collection,
            )
        score = row.get("score")
        if type(score) is not float or not math.isfinite(score):
            raise _index_error(
                "Backend returned a nonfinite or malformed search score",
                code="EXACT_INDEX_SEARCH_INVALID",
                collection=collection,
            )
        chunk, byte_budget = _verify_selected_row(
            row, allowed[key], generation, collection, byte_budget
        )
        hits.append(ExactIndexHit(chunk, score))
        observed.add(key)
    await _verify_read_collection(receipt, generation_metadata, storage)
    return ExactIndexSearch(
        receipt,
        tuple(hits),
        _sha256(_canonical_json(vector)),
        _sha256(_canonical_json(sorted(keys))),
    )


def _index_error(message: str, *, code: str, **details: Any) -> IndexingError:
    return IndexingError(message, code=code, details=details)


def _expected_collection_metadata(
    generation: ExactIndexGeneration,
    embedding_dimension: int,
) -> dict[str, str | int | float | bool]:
    return {
        **generation.collection_metadata,
        "semantiscan_exact_embedding_dimension": embedding_dimension,
    }


def _expected_chunk_metadata(
    generation_digest: str,
    chunk: ExactIndexChunk,
) -> dict[str, str | int | float | bool]:
    return _manifest_chunk_metadata(generation_digest, chunk.manifest_entry)


def _manifest_chunk_metadata(generation_digest: str, entry: dict) -> dict[str, Any]:
    return {
        **entry["metadata"],
        "semantiscan_exact_generation_digest": generation_digest,
        "semantiscan_exact_chunk_digest": _sha256(_canonical_json(entry)),
        "semantiscan_exact_content_digest": entry["content_digest"],
    }


async def _verify_collection_contract(
    collection: str,
    generation: ExactIndexGeneration,
    *,
    storage: VectorStoreProtocol,
    embedding_dimension: int,
) -> dict[str, Any]:
    """Verify the generation marker before any vector can be written."""
    return await _verify_collection_metadata(
        collection, _expected_collection_metadata(generation, embedding_dimension), storage
    )


async def _verify_collection_metadata(collection, metadata, storage):
    info = await storage.collection_info(collection)
    stored_metadata = info.get("metadata", {})
    if not isinstance(stored_metadata, dict):
        raise _index_error(
            "collection metadata is not a mapping",
            code="EXACT_INDEX_METADATA_INVALID",
            collection=collection,
        )
    for key, expected_value in metadata.items():
        if not _same_scalar(stored_metadata.get(key), expected_value):
            raise _index_error(
                "collection generation metadata does not match",
                code="EXACT_INDEX_GENERATION_MISMATCH",
                collection=collection,
                metadata_key=key,
            )
    return cast(dict[str, Any], info)


async def _verify_generation(
    collection: str,
    generation: ExactIndexGeneration,
    *,
    storage: VectorStoreProtocol,
    batch_size: int,
    embedding_dimension: int,
) -> tuple[int, str]:
    info = await _verify_collection_contract(
        collection,
        generation,
        storage=storage,
        embedding_dimension=embedding_dimension,
    )

    count = await storage.count(collection)
    if count != len(generation.chunks):
        raise _index_error(
            "collection does not contain the exact generation count",
            code="EXACT_INDEX_COUNT_MISMATCH",
            collection=collection,
            expected=len(generation.chunks),
            actual=count,
        )

    generation_digest = generation.digest
    expected_by_id = {chunk.chunk_id: chunk for chunk in generation.chunks}
    for offset in range(0, len(generation.chunks), batch_size):
        chunk_batch = generation.chunks[offset : offset + batch_size]
        stored = await storage.get(collection, [chunk.chunk_id for chunk in chunk_batch])
        expected_ids = {chunk.chunk_id for chunk in chunk_batch}
        actual_ids = {item.get("id") for item in stored if isinstance(item.get("id"), str)}
        if len(stored) != len(chunk_batch) or actual_ids != expected_ids:
            raise _index_error(
                "collection is missing one or more exact chunk IDs",
                code="EXACT_INDEX_CHUNK_MISSING",
                collection=collection,
            )
        for item in stored:
            item_id = item.get("id")
            expected_chunk = expected_by_id.get(item_id) if isinstance(item_id, str) else None
            if expected_chunk is None or item.get("document") != expected_chunk.content:
                raise _index_error(
                    "stored chunk content does not match the generation",
                    code="EXACT_INDEX_CONTENT_MISMATCH",
                    collection=collection,
                    chunk_id=item_id if isinstance(item_id, str) else None,
                )
            stored_chunk_metadata = item.get("metadata", {})
            expected_metadata = _expected_chunk_metadata(generation_digest, expected_chunk)
            if not isinstance(stored_chunk_metadata, dict) or any(
                not _same_scalar(stored_chunk_metadata.get(key), value)
                for key, value in expected_metadata.items()
            ):
                raise _index_error(
                    "stored chunk metadata does not match the generation",
                    code="EXACT_INDEX_CHUNK_METADATA_MISMATCH",
                    collection=collection,
                    chunk_id=expected_chunk.chunk_id,
                )

    dimension = info.get("embedding_dimension")
    if type(dimension) is not int or dimension <= 0:
        dimension = 0
    backend = info.get("backend", "unknown")
    return dimension, backend if isinstance(backend, str) else "unknown"


async def verify_exact_generation(
    receipt: ExactIndexReceipt,
    generation: ExactIndexGeneration,
    *,
    storage: VectorStoreProtocol,
    batch_size: int = 100,
) -> ExactIndexReceipt:
    """Read back a previously admitted generation using its original custody receipt.

    Supply the trusted receipt and caller-owned expected text and provenance.
    Missing collections propagate the backend's lookup failure. No embeddings
    or writes are requested. This verifies observed bytes, subject to the
    original API-custody assumption and the caller's current storage authority.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= 10_000:
        raise ValueError("batch_size must be between 1 and 10000")
    if receipt.generation_digest != generation.digest or receipt.chunk_count != len(
        generation.chunks
    ):
        raise _index_error(
            "expected generation differs from the saved receipt",
            code="EXACT_INDEX_RECEIPT_MISMATCH",
            collection=receipt.collection,
        )
    dimension, backend = await _verify_generation(
        receipt.collection,
        generation,
        storage=storage,
        batch_size=batch_size,
        embedding_dimension=receipt.embedding_dimension,
    )
    if (dimension and dimension != receipt.embedding_dimension) or backend != receipt.backend:
        raise _index_error(
            "backend or embedding dimension differs from the saved receipt",
            code="EXACT_INDEX_RECEIPT_MISMATCH",
            collection=receipt.collection,
        )
    # A managed index could have been removed or replaced during the batched reads.
    final_info = await _verify_collection_contract(
        receipt.collection,
        generation,
        storage=storage,
        embedding_dimension=receipt.embedding_dimension,
    )
    final_dimension = final_info.get("embedding_dimension")
    if final_info.get("backend", "unknown") != backend or (
        final_dimension is not None and final_dimension != receipt.embedding_dimension
    ):
        raise _index_error(
            "backend or embedding dimension changed during read-back",
            code="EXACT_INDEX_RECEIPT_MISMATCH",
            collection=receipt.collection,
        )
    if await storage.count(receipt.collection) != receipt.chunk_count:
        raise _index_error(
            "collection count changed during read-back",
            code="EXACT_INDEX_COUNT_MISMATCH",
            collection=receipt.collection,
        )
    return replace(receipt, created=False)


async def index_exact_generation(
    collection: str,
    generation: ExactIndexGeneration,
    *,
    storage: VectorStoreProtocol,
    embedder: EmbedderProtocol,
    batch_size: int = 100,
) -> ExactIndexReceipt:
    """Create or idempotently verify a caller-defined exact index generation.

    The collection name must be unique per generation.  An existing collection
    is never updated: it is verified and returns a receipt only when its
    generation metadata, count, IDs, documents, and caller metadata all match.

    A failed new write may leave a visibly incomplete collection.  It is not
    deleted automatically because another concurrent writer may have joined the
    idempotent operation.  Operators can inspect and explicitly remove that
    collection before retrying.
    """
    if (
        not collection
        or len(collection.encode("utf-8")) > 255
        or not _COLLECTION_RE.fullmatch(collection)
    ):
        raise ValueError("collection must be 1-255 ASCII letters, digits, underscores, or hyphens")
    if batch_size < 1 or batch_size > 10_000:
        raise ValueError("batch_size must be between 1 and 10000")

    existing = collection in await storage.list_collections()
    expected_dimension = embedder.dimension
    if type(expected_dimension) is not int or expected_dimension <= 0:
        raise _index_error(
            "embedder reports a non-positive vector dimension",
            code="EXACT_INDEX_EMBEDDING_DIMENSION_INVALID",
            collection=collection,
        )
    if not existing:
        await storage.create_collection(
            collection,
            metadata=_expected_collection_metadata(generation, expected_dimension),
        )
        await _verify_collection_contract(
            collection,
            generation,
            storage=storage,
            embedding_dimension=expected_dimension,
        )
        generation_digest = generation.digest
        for offset in range(0, len(generation.chunks), batch_size):
            chunk_batch = generation.chunks[offset : offset + batch_size]
            documents = [chunk.content for chunk in chunk_batch]
            embeddings = await embedder.embed(documents)
            if len(embeddings) != len(chunk_batch):
                raise _index_error(
                    "embedder returned the wrong vector count",
                    code="EXACT_INDEX_EMBEDDING_COUNT_MISMATCH",
                    collection=collection,
                    expected=len(chunk_batch),
                    actual=len(embeddings),
                )
            dimensions = {len(vector) for vector in embeddings}
            if dimensions != {expected_dimension} or any(
                not all(type(value) in (int, float) and math.isfinite(value) for value in vector)
                or not any(value != 0 for value in vector)
                for vector in embeddings
            ):
                raise _index_error(
                    "embedder returned inconsistent or empty vectors",
                    code="EXACT_INDEX_EMBEDDING_DIMENSION_INVALID",
                    collection=collection,
                )
            await storage.add(
                collection,
                [chunk.chunk_id for chunk in chunk_batch],
                embeddings,
                documents,
                [_expected_chunk_metadata(generation_digest, chunk) for chunk in chunk_batch],
            )

    dimension, backend = await _verify_generation(
        collection,
        generation,
        storage=storage,
        batch_size=batch_size,
        embedding_dimension=expected_dimension,
    )
    if dimension == 0:
        dimension = expected_dimension
    return ExactIndexReceipt(
        collection=collection,
        generation_digest=generation.digest,
        chunk_count=len(generation.chunks),
        embedding_dimension=dimension,
        backend=backend,
        created=not existing,
    )
