# Exact-generation indexing

Semantiscan's ordinary indexing and vector-store APIs deliberately support
upserts. That is useful for changing codebases, but it is the wrong contract
when a caller already owns chunking and needs every retrieval hit to remain
traceable to an exact retained source. The exact-generation API provides that
narrower boundary.

## What the contract proves

`index_exact_generation()` accepts stable chunk IDs, exact text, scalar chunk
metadata, and scalar generation metadata. It:

1. computes a deterministic SHA-256 generation manifest independent of input
   order;
2. creates a collection marked with that manifest digest and expected count;
3. checks the collection marker before writing, including concurrent-create
   races;
4. binds the configured embedding dimension into the collection contract and
   rejects empty, non-finite, or dimensionally inconsistent vectors;
5. reads back every ID, document, and caller metadata value; and
6. checks the collection marker, count, backend, and any reported dimension
   before and after read-back before returning the receipt.

A retry verifies the already-complete generation read-only. A changed
marker, count, backend, or reported dimension returns a typed exact-index
error during first publication or retry.

## Example

```python
from semantiscan import ExactIndexChunk, ExactIndexGeneration

generation = ExactIndexGeneration(
    chunks=(
        ExactIndexChunk(
            chunk_id="sha256-source:0:128",
            content=exact_utf8_text,
            metadata={
                "artifact_id": retained_artifact_id,
                "content_digest": retained_content_digest,
                "start_byte": 0,
                "end_byte": 128,
            },
        ),
    ),
    metadata={
        "projection_digest": projection_digest,
        "embedding_model_digest": embedding_model_digest,
        "chunker_digest": chunker_digest,
    },
)

receipt = await api.index_exact_generation(
    f"sources-{generation.digest[:16]}",
    generation,
)
```

Collection names use the common `VectorStoreProtocol` alphabet: ASCII letters,
digits, underscores, and hyphens. Chunk text is limited to 8 MiB, each metadata
mapping to 256 KiB, and metadata values to backend-portable scalar types.
Semantiscan adds reserved per-chunk generation, content, and manifest digests;
these also keep empty caller metadata portable to backends that reject empty
metadata records.

## Seal boundary

The receipt has `seal_scope="api-custody"` and
`backend_immutable=False`. This distinction is intentional.

The API proves that Semantiscan handed the backend the expected vectors and
that the backend returned the exact IDs, documents, and metadata. The current
`VectorStoreProtocol.get()` does not return embeddings, so a later embedding
mutation cannot be detected by read-back. More generally, ChromaDB and pgvector
remain mutable to anyone holding direct write credentials.

For a custody seal to remain meaningful:

- use a unique collection name per generation;
- make the enforcing service the only vector-store credential holder;
- expose retrieval, generation creation, and generation verification as the
  service API rather than sharing database credentials;
- retain the source artifacts outside the vector database; and
- periodically verify receipts and source byte ranges at the caller boundary.

For database-enforced immutability, deploy separate backend controls such as a
PostgreSQL role without `UPDATE`/`DELETE`, append-only audit triggers, or an
immutable snapshot. Those controls are intentionally outside this portable
API.

## Failure and recovery

A failed new write can leave an incomplete collection. Semantiscan does not
delete it automatically because a concurrent idempotent writer may have joined
the operation. The incomplete generation remains visible and future calls fail
closed with an exact-index error. Inspect it, confirm that no writer is active,
delete that specific collection through the normal administrative path, and
retry.

Never treat an exact-generation receipt as canonical memory or source storage.
It is a verifiable derived retrieval index over caller-retained evidence.
