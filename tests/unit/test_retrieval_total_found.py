"""Regression tests for internally consistent retrieval batch counts."""

from __future__ import annotations

import pytest

from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
from semantiscan.api import retrieve


@pytest.mark.asyncio
async def test_nonempty_vector_results_never_report_zero_total() -> None:
    storage = InMemoryVectorStore()
    embedder = SimpleEmbedder(dim=8)
    await storage.create_collection("exact-source")
    await storage.add(
        "exact-source",
        ["chunk-1"],
        await embedder.embed(["retained evidence"]),
        ["retained evidence"],
        [{"source": "artifact-1"}],
    )

    batch = await retrieve(
        "retained evidence",
        collection="exact-source",
        storage=storage,
        embedder=embedder,
        top_k=1,
        strategy="vector",
    )

    assert len(batch.results) == 1
    assert batch.total_found == 1
