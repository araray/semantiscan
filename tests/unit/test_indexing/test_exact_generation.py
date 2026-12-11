"""Tests for provenance-preserving exact-generation ingestion."""

from __future__ import annotations

from typing import Any

import pytest

from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
from semantiscan.api import SemantiscanAPI
from semantiscan.exceptions import IndexingError
from semantiscan.indexing.exact import (
    ExactIndexChunk,
    ExactIndexGeneration,
    index_exact_generation,
)


def generation() -> ExactIndexGeneration:
    return ExactIndexGeneration(
        chunks=(
            ExactIndexChunk(
                "artifact-a:0:5",
                "hello",
                {
                    "artifact_id": "artifact-a",
                    "content_digest": "a" * 64,
                    "start_byte": 0,
                    "end_byte": 5,
                },
            ),
            ExactIndexChunk(
                "artifact-b:0:5",
                "world",
                {
                    "artifact_id": "artifact-b",
                    "content_digest": "b" * 64,
                    "start_byte": 0,
                    "end_byte": 5,
                },
            ),
        ),
        metadata={"projection_digest": "c" * 64, "embedding_model": "test-v1"},
    )


@pytest.mark.asyncio
async def test_indexes_and_verifies_an_exact_generation() -> None:
    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=8)

    receipt = await index_exact_generation(
        "sources-gen-a",
        generation(),
        storage=store,
        embedder=embedder,
        batch_size=1,
    )

    assert receipt.created is True
    assert receipt.chunk_count == 2
    assert receipt.embedding_dimension == 8
    assert receipt.backend == "memory"
    assert receipt.seal_scope == "api-custody"
    assert receipt.backend_immutable is False
    assert len(receipt.digest) == 64
    info = await store.collection_info("sources-gen-a")
    assert info["metadata"]["semantiscan_exact_generation_digest"] == generation().digest
    assert info["metadata"]["semantiscan_exact_generation_count"] == 2


@pytest.mark.asyncio
async def test_exact_generation_retry_is_read_only_and_idempotent() -> None:
    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=8)
    first = await index_exact_generation(
        "sources-gen-a", generation(), storage=store, embedder=embedder
    )
    second = await index_exact_generation(
        "sources-gen-a", generation(), storage=store, embedder=embedder
    )

    assert first.created is True
    assert second.created is False
    assert first.digest == second.digest
    assert await store.count("sources-gen-a") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [False, True], ids=["publish", "reopen"])
@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("marker", "EXACT_INDEX_GENERATION_MISMATCH"),
        ("count", "EXACT_INDEX_COUNT_MISMATCH"),
        ("backend", "EXACT_INDEX_RECEIPT_MISMATCH"),
        ("dimension_type", "EXACT_INDEX_RECEIPT_MISMATCH"),
    ],
)
async def test_issuance_rechecks_the_collection_after_the_last_chunk(
    monkeypatch, existing: bool, mutation: str, code: str
) -> None:
    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=8)
    expected = generation()
    collection = "publish"
    if existing:
        await index_exact_generation(collection, expected, storage=store, embedder=embedder)
        monkeypatch.setattr(embedder, "embed", lambda *args: pytest.fail("reopening must not embed"))

    read = store.get
    info = store.collection_info
    last_chosen = False

    async def read_then_change(name, ids):
        nonlocal last_chosen
        rows = await read(name, ids)
        if ids == [expected.chunks[-1].chunk_id]:
            last_chosen = True
            if mutation == "marker":
                store._collections[name]["metadata"]["semantiscan_exact_generation_digest"] = "d" * 64
            elif mutation == "count":
                del store._collections[name]["vectors"][expected.chunks[0].chunk_id]
        return rows

    async def changed_info(name):
        result = await info(name)
        if last_chosen and mutation == "backend":
            result["backend"] = "replacement"
        if last_chosen and mutation == "dimension_type":
            result["embedding_dimension"] = float(embedder.dimension)
        return result

    monkeypatch.setattr(store, "get", read_then_change)
    monkeypatch.setattr(store, "collection_info", changed_info)
    with pytest.raises(IndexingError) as raised:
        await index_exact_generation(collection, expected, storage=store, embedder=embedder, batch_size=1)

    assert last_chosen
    assert raised.value.code == code


@pytest.mark.asyncio
async def test_facade_exposes_exact_generation_ingestion() -> None:
    api = SemantiscanAPI(storage=InMemoryVectorStore(), embedder=SimpleEmbedder(dim=4))

    receipt = await api.index_exact_generation("sources-gen-a", generation())

    assert receipt.created is True
    assert receipt.embedding_dimension == 4


@pytest.mark.asyncio
async def test_rejects_existing_collection_with_different_generation() -> None:
    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=8)
    await index_exact_generation("sources-gen-a", generation(), storage=store, embedder=embedder)
    changed = ExactIndexGeneration(
        chunks=(ExactIndexChunk("different", "changed", {"source": "other"}),),
        metadata={"projection_digest": "d" * 64},
    )

    with pytest.raises(IndexingError) as raised:
        await index_exact_generation("sources-gen-a", changed, storage=store, embedder=embedder)

    assert raised.value.code == "EXACT_INDEX_GENERATION_MISMATCH"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("document", "EXACT_INDEX_CONTENT_MISMATCH"),
        ("metadata", "EXACT_INDEX_CHUNK_METADATA_MISMATCH"),
        ("missing", "EXACT_INDEX_COUNT_MISMATCH"),
    ],
)
async def test_detects_mutation_after_receipt(mutation: str, code: str) -> None:
    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=8)
    expected = generation()
    await index_exact_generation("sources-gen-a", expected, storage=store, embedder=embedder)
    vectors: dict[str, dict[str, Any]] = store._collections["sources-gen-a"]["vectors"]
    first = vectors[expected.chunks[0].chunk_id]
    if mutation == "document":
        first["document"] = "tampered"
    elif mutation == "metadata":
        first["metadata"]["artifact_id"] = "tampered"
    else:
        del vectors[expected.chunks[0].chunk_id]

    with pytest.raises(IndexingError) as raised:
        await index_exact_generation("sources-gen-a", expected, storage=store, embedder=embedder)

    assert raised.value.code == code


class WrongCountEmbedder(SimpleEmbedder):
    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        return []


class WrongDimensionEmbedder(SimpleEmbedder):
    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        return [[0.1], [0.1, 0.2]][: len(texts)]


class LyingDimensionEmbedder(SimpleEmbedder):
    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        return [[0.1] for _ in texts]


class RacingStore(InMemoryVectorStore):
    async def create_collection(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        await super().create_collection(
            name,
            metadata={
                "semantiscan_exact_contract": "semantiscan.exact-generation.v1",
                "semantiscan_exact_generation_digest": "f" * 64,
                "semantiscan_exact_generation_count": 1,
            },
        )


class NonFiniteEmbedder(SimpleEmbedder):
    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        return [[float("nan")] * self.dimension for _ in texts]


@pytest.mark.asyncio
async def test_rejects_wrong_embedding_count_and_leaves_partial_visible() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(IndexingError) as raised:
        await index_exact_generation(
            "sources-gen-a",
            generation(),
            storage=store,
            embedder=WrongCountEmbedder(dim=8),
        )

    assert raised.value.code == "EXACT_INDEX_EMBEDDING_COUNT_MISMATCH"
    assert "sources-gen-a" in await store.list_collections()
    assert await store.count("sources-gen-a") == 0


@pytest.mark.asyncio
async def test_rejects_inconsistent_embedding_dimensions() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(IndexingError) as raised:
        await index_exact_generation(
            "sources-gen-a",
            generation(),
            storage=store,
            embedder=WrongDimensionEmbedder(dim=8),
        )

    assert raised.value.code == "EXACT_INDEX_EMBEDDING_DIMENSION_INVALID"


@pytest.mark.asyncio
async def test_rejects_vectors_that_disagree_with_embedder_dimension() -> None:
    with pytest.raises(IndexingError) as raised:
        await index_exact_generation(
            "sources-gen-a",
            generation(),
            storage=InMemoryVectorStore(),
            embedder=LyingDimensionEmbedder(dim=8),
            batch_size=1,
        )

    assert raised.value.code == "EXACT_INDEX_EMBEDDING_DIMENSION_INVALID"


@pytest.mark.asyncio
async def test_checks_concurrent_collection_generation_before_writing() -> None:
    store = RacingStore()

    with pytest.raises(IndexingError) as raised:
        await index_exact_generation(
            "sources-gen-a",
            generation(),
            storage=store,
            embedder=SimpleEmbedder(dim=8),
        )

    assert raised.value.code == "EXACT_INDEX_GENERATION_MISMATCH"
    assert await store.count("sources-gen-a") == 0


@pytest.mark.asyncio
async def test_retry_rejects_a_different_embedding_dimension() -> None:
    store = InMemoryVectorStore()
    await index_exact_generation(
        "sources-gen-a", generation(), storage=store, embedder=SimpleEmbedder(dim=8)
    )

    with pytest.raises(IndexingError) as raised:
        await index_exact_generation(
            "sources-gen-a", generation(), storage=store, embedder=SimpleEmbedder(dim=16)
        )

    assert raised.value.code == "EXACT_INDEX_GENERATION_MISMATCH"


@pytest.mark.asyncio
async def test_rejects_nonfinite_embedding_values() -> None:
    with pytest.raises(IndexingError) as raised:
        await index_exact_generation(
            "sources-gen-a",
            generation(),
            storage=InMemoryVectorStore(),
            embedder=NonFiniteEmbedder(dim=8),
        )

    assert raised.value.code == "EXACT_INDEX_EMBEDDING_DIMENSION_INVALID"


@pytest.mark.asyncio
async def test_empty_caller_metadata_gets_portable_internal_markers() -> None:
    store = InMemoryVectorStore()
    exact = ExactIndexGeneration((ExactIndexChunk("plain", "content"),))

    await index_exact_generation(
        "sources-gen-a", exact, storage=store, embedder=SimpleEmbedder(dim=8)
    )

    item = (await store.get("sources-gen-a", ["plain"]))[0]
    assert item["metadata"]["semantiscan_exact_generation_digest"] == exact.digest
    assert item["metadata"]["semantiscan_exact_content_digest"] == exact.chunks[0].content_digest


def test_generation_digest_is_order_independent_and_input_is_frozen() -> None:
    original_metadata: dict[str, str] = {"source": "retained"}
    first = ExactIndexChunk("a", "one", original_metadata)
    second = ExactIndexChunk("b", "two")
    forward = ExactIndexGeneration((first, second), {"projection": "v1"})
    reverse = ExactIndexGeneration((second, first), {"projection": "v1"})
    original_metadata["source"] = "mutated"

    assert forward.digest == reverse.digest
    assert first.metadata["source"] == "retained"
    with pytest.raises(TypeError):
        first.metadata["source"] = "cannot-change"  # type: ignore[index]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ExactIndexChunk("", "text"),
        lambda: ExactIndexChunk("id", ""),
        lambda: ExactIndexChunk("id", "text", {"nested": {"no": "objects"}}),
        lambda: ExactIndexChunk("id", "text", {"semantiscan_exact_fake": "reserved"}),
        lambda: ExactIndexGeneration(()),
        lambda: ExactIndexGeneration(
            (ExactIndexChunk("same", "one"), ExactIndexChunk("same", "two"))
        ),
    ],
)
def test_rejects_ambiguous_exact_generation_input(factory: Any) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_size", [0, 10_001])
async def test_rejects_unsafe_batch_sizes(batch_size: int) -> None:
    with pytest.raises(ValueError):
        await index_exact_generation(
            "sources-gen-a",
            generation(),
            storage=InMemoryVectorStore(),
            embedder=SimpleEmbedder(dim=8),
            batch_size=batch_size,
        )


@pytest.mark.asyncio
async def test_rejects_collection_name_outside_protocol_alphabet() -> None:
    with pytest.raises(ValueError):
        await index_exact_generation(
            "not/a/collection",
            generation(),
            storage=InMemoryVectorStore(),
            embedder=SimpleEmbedder(dim=8),
        )


@pytest.mark.asyncio
async def test_read_back_receipt_uses_only_storage_reads_and_never_recreates_missing_evidence(
    monkeypatch,
):
    from semantiscan import verify_exact_generation
    from semantiscan.exceptions import CollectionNotFoundError

    expected = generation()
    store = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=8)
    api = SemantiscanAPI(storage=store, embedder=embedder)
    receipt = await api.index_exact_generation("previous", expected)

    def unexpected(*args, **kwargs):
        pytest.fail("a receipt check tried to write, embed or list unrelated collections")

    for method in ("add", "create_collection", "list_collections"):
        monkeypatch.setattr(store, method, unexpected)
    monkeypatch.setattr(embedder, "embed", unexpected)
    observed = await api.verify_exact_generation(receipt, expected, batch_size=1)
    assert observed.digest == receipt.digest and not observed.created
    await store.delete_collection("previous")
    with pytest.raises(CollectionNotFoundError):
        await verify_exact_generation(receipt, expected, storage=store)
    assert not store._collections


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation, code",
    [
        ("generation", "EXACT_INDEX_RECEIPT_MISMATCH"),
        ("backend", "EXACT_INDEX_RECEIPT_MISMATCH"),
        ("count", "EXACT_INDEX_RECEIPT_MISMATCH"),
        ("text", "EXACT_INDEX_CONTENT_MISMATCH"),
        ("scalar_type", "EXACT_INDEX_CHUNK_METADATA_MISMATCH"),
        ("marker_after_read", "EXACT_INDEX_GENERATION_MISMATCH"),
        ("added_after_read", "EXACT_INDEX_COUNT_MISMATCH"),
    ],
)
async def test_read_back_requires_the_original_receipt_and_generation_across_batches(
    monkeypatch, mutation, code
):
    from dataclasses import replace
    from semantiscan import verify_exact_generation

    store = InMemoryVectorStore()
    expected = generation()
    receipt = await index_exact_generation(
        "pinned", expected, storage=store, embedder=SimpleEmbedder(dim=8)
    )
    coll = store._collections["pinned"]
    if mutation == "generation":
        expected = ExactIndexGeneration(expected.chunks, {"new": True})
    elif mutation == "backend":
        receipt = replace(receipt, backend="elsewhere")
    elif mutation == "count":
        receipt = replace(receipt, chunk_count=1)
    elif mutation == "scalar_type":
        coll["vectors"][expected.chunks[0].chunk_id]["metadata"]["start_byte"] = False
    elif mutation == "text":
        coll["vectors"][expected.chunks[0].chunk_id]["document"] = "changed"
    else:
        get = store.get

        async def read_and_replace(collection, ids):
            values = await get(collection, ids)
            if ids == [expected.chunks[-1].chunk_id]:
                if mutation == "marker_after_read":
                    coll["metadata"]["semantiscan_exact_generation_digest"] = "d" * 64
                else:
                    coll["vectors"]["extra"] = {}
            return values

        monkeypatch.setattr(store, "get", read_and_replace)
    with pytest.raises(IndexingError) as raised:
        await verify_exact_generation(receipt, expected, storage=store, batch_size=1)
    assert raised.value.code == code


@pytest.mark.asyncio
async def test_read_exact_chunks_preserves_order_and_fetches_only_requested_ids():
    import json

    class ObservedStore(InMemoryVectorStore):
        def __init__(self):
            super().__init__()
            self.fetched = []

        async def get(self, collection, ids, **kwargs):
            self.fetched.extend(ids)
            return await super().get(collection, ids, **kwargs)

    store = ObservedStore()
    api = SemantiscanAPI(storage=store, embedder=SimpleEmbedder(dim=8))
    expected = generation()
    receipt = await api.index_exact_generation("sources-gen-a", expected)
    manifest = json.loads(json.dumps(expected.manifest))
    store.fetched.clear()
    a, b = expected.chunks
    vectors = store._collections[receipt.collection]["vectors"]
    vectors[a.chunk_id]["document"] = "tampered outside selection"
    selected = await api.read_exact_chunks(receipt, manifest, [b.chunk_id])
    assert selected.chunks == (b,) and selected.generation == receipt
    assert store.fetched == [b.chunk_id] and len(selected.digest) == 64
    with pytest.raises(IndexingError, match="content differs"):
        await api.read_exact_chunks(receipt, manifest, [a.chunk_id])
    vectors[a.chunk_id]["document"] = a.content
    store.fetched.clear()
    reversed_rows = await api.read_exact_chunks(receipt, manifest, [b.chunk_id, a.chunk_id])
    assert reversed_rows.chunks == (b, a)
    assert store.fetched == [b.chunk_id, a.chunk_id]
    assert reversed_rows.digest != selected.digest
    store.fetched.clear()
    manifest["metadata"]["projection_digest"] = "f" * 64
    with pytest.raises(IndexingError, match="manifest differs"):
        await api.read_exact_chunks(receipt, manifest, [b.chunk_id])
    assert store.fetched == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutation", "code"),
    [("marker", "EXACT_INDEX_GENERATION_MISMATCH"),
     ("count", "EXACT_INDEX_COUNT_MISMATCH"),
     ("metadata", "EXACT_INDEX_CHUNK_METADATA_MISMATCH"),
     ("extra", "EXACT_INDEX_CHUNK_MISSING"),
     ("budget", "EXACT_INDEX_SELECTION_INVALID")],
)
async def test_exact_selection_checks_returned_rows_and_rechecks_generation(mutation, code):
    from semantiscan import read_exact_chunks

    class ChangingStore(InMemoryVectorStore):
        armed = False

        async def get(self, collection, ids, **kwargs):
            rows = await super().get(collection, ids, **kwargs)
            if not self.armed:
                return rows
            cell = self._collections[collection]
            if mutation == "marker":
                cell["metadata"]["semantiscan_exact_generation_digest"] = "f" * 64
            elif mutation == "count":
                cell["vectors"].pop("artifact-b:0:5")
            elif mutation == "metadata":
                rows[0] = {**rows[0], "metadata": {**rows[0]["metadata"], "start_byte": False}}
            elif mutation == "extra":
                return [*rows, rows[0]]
            return rows

    store = ChangingStore()
    expected = generation()
    receipt = await index_exact_generation(
        "sources-gen-a", expected, storage=store, embedder=SimpleEmbedder(dim=8)
    )
    store.armed = True
    with pytest.raises(IndexingError) as problem:
        await read_exact_chunks(receipt, expected.manifest, [expected.chunks[0].chunk_id],
                                storage=store, byte_budget=4 if mutation == "budget" else 10)
    assert problem.value.code == code


@pytest.mark.asyncio
async def test_exact_rank_is_scoped_and_observes_the_bounded_backend_order():
    from semantiscan import search_exact_chunks

    class ObservedStore(InMemoryVectorStore):
        async def query(self, collection, vector, top_k=10, filters=None):
            rows = await super().query(collection, vector, top_k, filters)
            assert filters and len(filters["semantiscan_exact_chunk_digest"]["$in"]) == 1
            assert len(rows) == 1
            return rows

    store = ObservedStore()
    expected = generation()
    embedder = SimpleEmbedder(dim=8)
    api = SemantiscanAPI(storage=store, embedder=embedder)
    receipt = await api.index_exact_generation("rank", expected)
    a, b = expected.chunks
    [vector] = await embedder.embed([a.content])
    first = await api.search_exact_chunks(receipt, expected.manifest, vector, [b.chunk_id])
    assert [hit.chunk for hit in first.hits] == [b]
    assert first.generation.digest == receipt.digest
    assert first.digest == (
        await search_exact_chunks(receipt, expected.manifest, vector, [b.chunk_id], storage=store)
    ).digest
    with pytest.raises(ValueError, match="outside"):
        await api.search_exact_chunks(receipt, expected.manifest, vector, ["another-index"])
    with pytest.raises(ValueError, match="finite"):
        await api.search_exact_chunks(receipt, expected.manifest, [float("nan")] * 8, [b.chunk_id])


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["outside", "wrong-type", "content", "marker"])
async def test_exact_search_rejects_invalid_ranked_rows_and_mid_query_replacement(fault):
    from semantiscan import search_exact_chunks

    class MutatingStore(InMemoryVectorStore):
        async def query(self, collection, vector, top_k=10, filters=None):
            rows = await super().query(collection, vector, top_k, filters)
            if fault == "outside":
                return await super().query(collection, vector, 2)
            if fault == "wrong-type":
                rows[0] = {**rows[0], "score": float("inf")}
            elif fault == "content":
                rows[0] = {**rows[0], "document": "altered"}
            else:
                self._collections[collection]["metadata"]["semantiscan_exact_generation_digest"] = "f" * 64
            return rows

    expected = generation()
    store = MutatingStore()
    embedder = SimpleEmbedder(dim=8)
    receipt = await index_exact_generation("rank", expected, storage=store, embedder=embedder)
    [vector] = await embedder.embed([expected.chunks[0].content])
    with pytest.raises(IndexingError):
        await search_exact_chunks(
            receipt, expected.manifest, vector, [expected.chunks[1].chunk_id], storage=store
        )
