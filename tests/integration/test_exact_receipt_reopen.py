"""Verify exact evidence after the indexing process and its embedder have exited."""

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from semantiscan import (
    ExactIndexChunk,
    ExactIndexGeneration,
    ExactIndexReceipt,
    index_exact_generation,
    read_exact_chunks,
    verify_exact_generation,
)
from semantiscan.adapters.standalone import SimpleEmbedder
from semantiscan.exceptions import CollectionNotFoundError, IndexingError


def evidence():
    return ExactIndexGeneration(
        (
            ExactIndexChunk("schema", "ALTER TABLE orders", {"start_byte": 0, "generated": False}),
            ExactIndexChunk("rollback", "Restore the snapshot.", {"start_byte": 142}),
        ),
        {"revision": "test-revision"},
    )


def storage(directory):
    import chromadb
    from semantiscan.adapters._chromadb_store import ChromaDBVectorStore

    return ChromaDBVectorStore(client=chromadb.PersistentClient(path=str(directory / "store")))


@pytest.mark.requires_chromadb
@pytest.mark.asyncio
async def test_read_back_in_a_new_process_detects_modified_and_deleted_chroma_evidence(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    await asyncio.to_thread(
        subprocess.run,
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        check=True,
        capture_output=True,
        timeout=60,
        env=os.environ.copy(),
    )
    receipt = ExactIndexReceipt(**json.loads((tmp_path / "receipt.json").read_text()))
    from semantiscan.adapters import open_local_chroma

    store = open_local_chroma(tmp_path / "store")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    selected = await read_exact_chunks(receipt, manifest, ["rollback"], storage=store)
    assert selected.chunks[0].content == "Restore the snapshot."
    assert selected.generation.digest == receipt.digest
    assert "Restore the snapshot." not in json.dumps(manifest)
    checked = await verify_exact_generation(receipt, evidence(), storage=store, batch_size=1)
    assert checked.digest == receipt.digest and not checked.created
    # Exercise a direct backend writer, outside the Semantiscan custody boundary.
    await store.add(
        receipt.collection,
        ["rollback"],
        [[1.0] * 8],
        ["Different instructions."],
        [{"start_byte": 142}],
    )
    with pytest.raises(IndexingError) as changed:
        await verify_exact_generation(receipt, evidence(), storage=store)
    assert changed.value.code == "EXACT_INDEX_CONTENT_MISMATCH"
    await store.delete_collection(receipt.collection)
    with pytest.raises(CollectionNotFoundError):
        await verify_exact_generation(receipt, evidence(), storage=store)
    assert receipt.collection not in await store.list_collections()


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    receipt = asyncio.run(
        index_exact_generation(
            "review-evidence",
            evidence(),
            storage=storage(directory),
            embedder=SimpleEmbedder(dim=8),
        )
    )
    (directory / "receipt.json").write_text(json.dumps(asdict(receipt)))
    (directory / "manifest.json").write_text(json.dumps(evidence().manifest))
