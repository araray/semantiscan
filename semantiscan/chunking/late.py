# semantiscan/chunking/late.py
"""
Late chunking: full-document embedding then per-chunk token pooling.

Implements the "late chunking" technique from Jina AI where the full
document is embedded to obtain token-level representations (each token
contextualized by the entire document via self-attention), then the
token embeddings are split according to chunk boundaries and mean-pooled
per chunk.  This preserves document-level semantic information in each
chunk's embedding — unlike standard chunking where each chunk is embedded
in isolation.

Algorithm
---------
1. Chunk the document normally (via any ``ChunkerProtocol`` strategy).
2. Tokenize the full document to get token-to-character offset mapping.
3. Run the full document through the embedding model to get per-token
   hidden states (last-layer outputs before pooling).
4. Map each chunk's character span to a token span.
5. Mean-pool the token embeddings within each chunk's span.
6. Assign the resulting vector as the chunk's embedding.

For documents exceeding the model's context window, the text is split
into overlapping segments.  Token embeddings in overlapping regions are
averaged to provide smooth transitions.

Provider Support
----------------
- **sentence-transformers (local):** Full support — direct access to
  model forward pass and tokenizer.
- **API providers (OpenAI, etc.):** Not supported — APIs only return
  pooled embeddings.  Falls back to standard per-chunk embedding.

References
----------
- Günther et al., "Late Chunking: Contextual Chunk Embeddings Using
  Long-Context Embedding Models", Jina AI, 2024.
  https://arxiv.org/abs/2409.04701
- SEMANTISCAN_SPECIFICATION.md §59 (Late Chunking)
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..models.chunks import ProcessedChunk

if TYPE_CHECKING:
    from .base import ChunkerProtocol

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================


@dataclass
class LateChunkingConfig:
    """Configuration for late chunking.

    Attributes:
        enabled: Whether late chunking is active.  When False, standard
            per-chunk embedding is used (``embed_chunks_standard``).
        max_tokens_per_segment: Maximum tokens per encoding segment.
            Documents exceeding this are split with overlap.  Should be
            set to the model's maximum sequence length (e.g. 512 for
            ``all-MiniLM-L6-v2``, 8192 for ``jina-embeddings-v2``).
        segment_overlap_tokens: Number of tokens overlapping between
            consecutive segments.  Overlapping token embeddings are
            averaged for smooth transitions.
        min_chunk_tokens: Minimum tokens in a chunk's span for the
            pooled embedding to be considered valid.  Chunks below
            this threshold are embedded normally as fallback.
        fallback_to_standard: If True (default), fall back to standard
            per-chunk embedding when the embedder doesn't support
            token-level access.  If False, raise an error instead.
    """

    enabled: bool = True
    max_tokens_per_segment: int = 512
    segment_overlap_tokens: int = 64
    min_chunk_tokens: int = 2
    fallback_to_standard: bool = True


# =============================================================================
# TOKEN-LEVEL EMBEDDER PROTOCOL
# =============================================================================


@runtime_checkable
class TokenLevelEmbedderProtocol(Protocol):
    """Protocol for embedders that expose token-level representations.

    Only local models (e.g. sentence-transformers) typically support
    this.  API-based providers return only pooled embeddings and
    therefore do **not** satisfy this protocol.
    """

    def tokenize(self, text: str) -> "TokenizationResult":
        """Tokenize text and return token IDs with character offsets.

        Args:
            text: Input text.

        Returns:
            TokenizationResult with token_ids and offset_mapping.
        """
        ...

    async def encode_token_embeddings(
        self,
        text: str,
        *,
        max_length: int | None = None,
    ) -> "TokenEmbeddingsResult":
        """Encode text and return per-token embeddings (last hidden state).

        Args:
            text: Input text.
            max_length: Optional maximum sequence length.

        Returns:
            TokenEmbeddingsResult with embeddings and offsets.
        """
        ...

    @property
    def max_seq_length(self) -> int:
        """Maximum sequence length the model supports."""
        ...


# =============================================================================
# RESULT DATA CLASSES
# =============================================================================


@dataclass
class TokenizationResult:
    """Result of tokenizing a text.

    Attributes:
        token_ids: List of integer token IDs.
        offset_mapping: List of ``(start_char, end_char)`` tuples mapping
            each token back to its character span in the original text.
            Special tokens (CLS, SEP, PAD) have offset ``(0, 0)``.
    """

    token_ids: list[int]
    offset_mapping: list[tuple[int, int]]


@dataclass
class TokenEmbeddingsResult:
    """Result of encoding text with per-token embeddings.

    Attributes:
        token_embeddings: 2D list ``[num_tokens, embedding_dim]``.
        offset_mapping: Character offset tuples per token.
        attention_mask: Binary mask — 1 for real tokens, 0 for padding.
    """

    token_embeddings: list[list[float]]
    offset_mapping: list[tuple[int, int]]
    attention_mask: list[int] = field(default_factory=list)


@dataclass
class LateChunkingResult:
    """Result of the late chunking pipeline.

    Attributes:
        chunks: ProcessedChunks with embeddings assigned.
        method: ``"late_chunking"`` or ``"standard"`` (fallback).
        segments_used: Number of encoding segments for the document.
        stats: Optional timing and diagnostic information.
    """

    chunks: list[ProcessedChunk]
    method: str = "late_chunking"
    segments_used: int = 1
    stats: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# SENTENCE-TRANSFORMERS TOKEN EMBEDDER
# =============================================================================


class SentenceTransformerTokenEmbedder:
    """Token-level embedder backed by a ``SentenceTransformer`` model.

    Wraps the model's tokenizer and forward pass to produce per-token
    hidden states suitable for late chunking.

    Args:
        model: A loaded ``SentenceTransformer`` instance.

    Raises:
        ImportError: If ``sentence-transformers`` or ``torch`` are not installed.
    """

    def __init__(self, model: Any) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Late chunking requires PyTorch.  Install with: pip install torch"
            ) from exc

        self._model = model
        self._tokenizer = model.tokenizer

    # ---- TokenLevelEmbedderProtocol ----

    def tokenize(self, text: str) -> TokenizationResult:
        """Tokenize *text* and return IDs with character offsets."""
        encoded = self._tokenizer(
            text,
            return_offsets_mapping=True,
            return_attention_mask=False,
            truncation=False,
            padding=False,
        )
        return TokenizationResult(
            token_ids=encoded["input_ids"],
            offset_mapping=encoded["offset_mapping"],
        )

    async def encode_token_embeddings(
        self,
        text: str,
        *,
        max_length: int | None = None,
    ) -> TokenEmbeddingsResult:
        """Forward pass returning per-token last-hidden-state embeddings.

        Runs on a thread to avoid blocking the event loop.
        """
        return await asyncio.to_thread(self._encode_token_embeddings_sync, text, max_length)

    def _encode_token_embeddings_sync(
        self,
        text: str,
        max_length: int | None,
    ) -> TokenEmbeddingsResult:
        """Synchronous implementation of token-level encoding."""
        import torch

        effective_max = max_length or self.max_seq_length
        encoded = self._tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_attention_mask=True,
            truncation=True,
            max_length=effective_max,
            padding=False,
        )
        offsets = encoded.pop("offset_mapping")  # shape: [1, seq_len, 2]

        # Move tensors to model's device
        device = next(self._model[0].auto_model.parameters()).device
        model_input = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            # SentenceTransformer wraps a list of modules.
            # Module 0 is typically the Transformer backbone.
            output = self._model[0].auto_model(**model_input)
            # last_hidden_state: [1, seq_len, hidden_dim]
            hidden = output.last_hidden_state[0]  # [seq_len, hidden_dim]

        return TokenEmbeddingsResult(
            token_embeddings=hidden.cpu().tolist(),
            offset_mapping=[tuple(o) for o in offsets[0].tolist()],
            attention_mask=encoded["attention_mask"][0].tolist()
            if "attention_mask" in encoded
            else [1] * hidden.shape[0],
        )

    @property
    def max_seq_length(self) -> int:
        """Return the model's maximum sequence length."""
        return getattr(self._model, "max_seq_length", 512)


# =============================================================================
# CORE ALGORITHM
# =============================================================================


def _map_chunks_to_token_spans(
    chunks: list[ProcessedChunk],
    document: str,
    offset_mapping: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Map each chunk's character position to a token span.

    For each chunk, find its start and end character position in the
    document, then scan the token offset mapping to find the
    corresponding token indices.

    Args:
        chunks: Chunks produced by any chunker.
        document: Full document text.
        offset_mapping: Per-token ``(start_char, end_char)`` from the
            tokenizer.

    Returns:
        List of ``(start_token_idx, end_token_idx)`` tuples (exclusive
        end), one per chunk.
    """
    spans: list[tuple[int, int]] = []

    for chunk in chunks:
        # Locate chunk text in the document.
        # Use metadata start/end byte offsets if available, else search.
        chunk_start = _find_chunk_start(chunk, document)
        chunk_end = chunk_start + len(chunk.content)

        # Find first token that overlaps with chunk start
        tok_start = _find_token_at_char(offset_mapping, chunk_start, direction="forward")
        # Find last token that overlaps with chunk end
        tok_end = _find_token_at_char(offset_mapping, chunk_end, direction="backward")

        # Ensure valid span (tok_end is exclusive)
        if tok_start is None:
            tok_start = 0
        if tok_end is None:
            tok_end = len(offset_mapping)
        else:
            tok_end = tok_end + 1  # make exclusive

        spans.append((tok_start, min(tok_end, len(offset_mapping))))

    return spans


def _find_chunk_start(chunk: ProcessedChunk, document: str) -> int:
    """Find the character offset of a chunk's content in the document.

    Uses ``metadata.start_byte`` if available, otherwise falls back
    to ``str.find()``.
    """
    # Try metadata-based offset first
    if chunk.metadata.start_byte > 0:
        return chunk.metadata.start_byte

    # Fallback: search for the chunk content in the document
    idx = document.find(chunk.content[:200])  # Match on first 200 chars
    return max(idx, 0)


def _find_token_at_char(
    offset_mapping: list[tuple[int, int]],
    char_pos: int,
    direction: str = "forward",
) -> int | None:
    """Find the token index whose span includes *char_pos*.

    Args:
        offset_mapping: Token character offset mapping.
        char_pos: Target character position.
        direction: ``"forward"`` — first token at or after char_pos.
                   ``"backward"`` — last token at or before char_pos.

    Returns:
        Token index or None if not found.
    """
    if direction == "forward":
        for i, (start, end) in enumerate(offset_mapping):
            if end == 0 and start == 0:
                continue  # skip special tokens
            if end > char_pos:
                return i
    else:  # backward
        for i in range(len(offset_mapping) - 1, -1, -1):
            start, end = offset_mapping[i]
            if end == 0 and start == 0:
                continue  # skip special tokens
            if start < char_pos:
                return i
    return None


def _pool_token_embeddings(
    token_embeddings: list[list[float]],
    spans: list[tuple[int, int]],
    attention_mask: list[int] | None = None,
    min_tokens: int = 2,
) -> list[list[float] | None]:
    """Mean-pool token embeddings within each chunk's token span.

    Args:
        token_embeddings: ``[num_tokens, dim]`` — per-token vectors.
        spans: ``(start, end)`` token index ranges per chunk.
        attention_mask: Optional mask to exclude padding tokens.
        min_tokens: Minimum real tokens in a span for the pooling
            to be valid.  Spans with fewer tokens return ``None``.

    Returns:
        List of pooled embedding vectors (or None for invalid spans).
    """
    dim = len(token_embeddings[0]) if token_embeddings else 0
    results: list[list[float] | None] = []

    for start, end in spans:
        if start >= end or end > len(token_embeddings):
            results.append(None)
            continue

        # Collect embeddings in span, respecting attention mask
        vecs: list[list[float]] = []
        for idx in range(start, end):
            if attention_mask and not attention_mask[idx]:
                continue
            vecs.append(token_embeddings[idx])

        if len(vecs) < min_tokens:
            results.append(None)
            continue

        # Mean pool
        pooled = [0.0] * dim
        for vec in vecs:
            for d in range(dim):
                pooled[d] += vec[d]
        n = len(vecs)
        pooled = [v / n for v in pooled]

        # L2 normalize (standard for embedding similarity)
        norm = sum(v * v for v in pooled) ** 0.5
        if norm > 0:
            pooled = [v / norm for v in pooled]

        results.append(pooled)

    return results


async def _encode_segmented(
    token_embedder: TokenLevelEmbedderProtocol,
    document: str,
    config: LateChunkingConfig,
) -> TokenEmbeddingsResult:
    """Encode a document that may exceed the model's context window.

    Splits the document into overlapping segments, encodes each, and
    averages the token embeddings in overlapping regions.

    Args:
        token_embedder: Token-level embedding provider.
        document: Full document text.
        config: Late chunking configuration.

    Returns:
        Merged TokenEmbeddingsResult covering the full document.
    """
    max_len = config.max_tokens_per_segment
    overlap = config.segment_overlap_tokens

    # Quick check: if document fits in one segment, encode directly
    tokenization = token_embedder.tokenize(document)
    total_tokens = len(tokenization.token_ids)

    if total_tokens <= max_len:
        return await token_embedder.encode_token_embeddings(document, max_length=max_len)

    # Split into segments based on character positions from tokenization
    # Each segment is max_len tokens with overlap_tokens overlap
    logger.info(
        "Document has %d tokens (max %d per segment); splitting into segments",
        total_tokens,
        max_len,
    )

    offsets = tokenization.offset_mapping
    segment_starts: list[int] = [0]  # character positions
    stride = max_len - overlap

    token_idx = stride
    while token_idx < total_tokens:
        # Find the character position at this token boundary
        if token_idx < len(offsets):
            char_pos = offsets[token_idx][0]
        else:
            char_pos = len(document)
        segment_starts.append(char_pos)
        token_idx += stride

    # Encode each segment
    all_embeddings: list[list[float]] = []
    all_offsets: list[tuple[int, int]] = []
    all_mask: list[int] = []
    overlap_counts: list[int] = []  # how many segments contributed to each token

    for seg_idx, seg_char_start in enumerate(segment_starts):
        seg_text = document[seg_char_start:]
        result = await token_embedder.encode_token_embeddings(seg_text, max_length=max_len)

        for tok_idx, (emb, (off_start, off_end), mask_val) in enumerate(
            zip(
                result.token_embeddings,
                result.offset_mapping,
                result.attention_mask or [1] * len(result.token_embeddings),
            )
        ):
            # Skip special tokens (offset 0,0 at non-zero position)
            if off_start == 0 and off_end == 0 and tok_idx > 0:
                continue

            # Adjust offsets to absolute document position
            abs_start = off_start + seg_char_start
            abs_end = off_end + seg_char_start

            # Check if this token already exists (overlap region)
            merged = False
            for existing_idx in range(
                len(all_offsets) - 1, max(0, len(all_offsets) - overlap * 2) - 1, -1
            ):
                if existing_idx < 0:
                    break
                e_start, e_end = all_offsets[existing_idx]
                if e_start == abs_start and e_end == abs_end:
                    # Average with existing embedding
                    count = overlap_counts[existing_idx]
                    dim = len(emb)
                    for d in range(dim):
                        all_embeddings[existing_idx][d] = (
                            all_embeddings[existing_idx][d] * count + emb[d]
                        ) / (count + 1)
                    overlap_counts[existing_idx] = count + 1
                    merged = True
                    break

            if not merged:
                all_embeddings.append(emb)
                all_offsets.append((abs_start, abs_end))
                all_mask.append(mask_val)
                overlap_counts.append(1)

    num_segments = len(segment_starts)
    logger.info("Encoded %d segments, merged to %d tokens", num_segments, len(all_embeddings))

    return TokenEmbeddingsResult(
        token_embeddings=all_embeddings,
        offset_mapping=all_offsets,
        attention_mask=all_mask,
    )


# =============================================================================
# PUBLIC API
# =============================================================================


async def late_chunk_document(
    document: str,
    chunks: list[ProcessedChunk],
    token_embedder: TokenLevelEmbedderProtocol,
    config: LateChunkingConfig | None = None,
) -> LateChunkingResult:
    """Apply late chunking to produce contextual chunk embeddings.

    This is the main entry point.  It takes pre-chunked document pieces
    and re-embeds them using the late chunking algorithm so that each
    chunk's embedding reflects the full document context.

    Args:
        document: Full document text.
        chunks: Pre-chunked ``ProcessedChunk`` objects (from any chunker).
        token_embedder: An embedder supporting
            ``TokenLevelEmbedderProtocol`` (typically
            ``SentenceTransformerTokenEmbedder``).
        config: Optional late chunking configuration.

    Returns:
        ``LateChunkingResult`` with chunks carrying their embeddings
        and diagnostic metadata.

    Raises:
        ValueError: If *chunks* is empty or *document* is empty.
    """
    cfg = config or LateChunkingConfig()

    if not document or not document.strip():
        raise ValueError("Document text must not be empty")
    if not chunks:
        raise ValueError("Chunks list must not be empty")

    logger.info(
        "Late chunking: %d chunks, document length %d chars",
        len(chunks),
        len(document),
    )

    # Step 1: Encode the full document to get per-token embeddings.
    token_result = await _encode_segmented(token_embedder, document, cfg)

    # Step 2: Map chunk character boundaries to token spans.
    spans = _map_chunks_to_token_spans(chunks, document, token_result.offset_mapping)

    # Step 3: Mean-pool token embeddings per chunk span.
    pooled = _pool_token_embeddings(
        token_result.token_embeddings,
        spans,
        attention_mask=token_result.attention_mask,
        min_tokens=cfg.min_chunk_tokens,
    )

    # Step 4: Assign embeddings to chunks; track fallbacks.
    output_chunks: list[ProcessedChunk] = []
    fallback_count = 0

    for chunk, embedding in zip(chunks, pooled):
        if embedding is not None:
            new_chunk = ProcessedChunk(
                id=chunk.id,
                content=chunk.content,
                metadata=chunk.metadata,
                embedding=embedding,
                hash=chunk.hash,
            )
            new_chunk.metadata.extra = {
                **chunk.metadata.extra,
                "embedding_method": "late_chunking",
            }
            output_chunks.append(new_chunk)
        else:
            # Embedding could not be computed (e.g. chunk too short).
            # Leave embedding as None for standard pipeline to handle.
            fallback_count += 1
            fallback_chunk = ProcessedChunk(
                id=chunk.id,
                content=chunk.content,
                metadata=chunk.metadata,
                embedding=None,
                hash=chunk.hash,
            )
            output_chunks.append(fallback_chunk)

    num_segments = 1  # may be updated by _encode_segmented
    # Infer segment count from token count vs max_tokens_per_segment
    total_tokens = len(token_result.token_embeddings)
    if total_tokens > cfg.max_tokens_per_segment:
        stride = cfg.max_tokens_per_segment - cfg.segment_overlap_tokens
        num_segments = max(1, (total_tokens + stride - 1) // stride)

    logger.info(
        "Late chunking complete: %d/%d chunks embedded, %d fallbacks",
        len(output_chunks) - fallback_count,
        len(output_chunks),
        fallback_count,
    )

    return LateChunkingResult(
        chunks=output_chunks,
        method="late_chunking",
        segments_used=num_segments,
        stats={
            "total_tokens": total_tokens,
            "chunks_embedded": len(output_chunks) - fallback_count,
            "chunks_fallback": fallback_count,
            "embedding_dim": len(token_result.token_embeddings[0])
            if token_result.token_embeddings
            else 0,
        },
    )


async def embed_chunks_with_late_chunking(
    document: str,
    chunks: list[ProcessedChunk],
    token_embedder: Any,
    *,
    standard_embedder: Any = None,
    config: LateChunkingConfig | None = None,
) -> list[ProcessedChunk]:
    """Convenience wrapper: apply late chunking with standard fallback.

    If *token_embedder* does not satisfy ``TokenLevelEmbedderProtocol``,
    this function falls back to standard per-chunk embedding using
    *standard_embedder*.

    Args:
        document: Full document text.
        chunks: Pre-chunked ``ProcessedChunk`` objects.
        token_embedder: Embedder to try for token-level access.
        standard_embedder: Fallback embedder implementing
            ``EmbedderProtocol.embed()``.  Required if fallback is
            possible.
        config: Optional late chunking configuration.

    Returns:
        Chunks with embeddings assigned.
    """
    cfg = config or LateChunkingConfig()

    # Check if the embedder supports token-level access
    if isinstance(token_embedder, TokenLevelEmbedderProtocol):
        try:
            result = await late_chunk_document(document, chunks, token_embedder, cfg)
            # For any chunks that still lack embeddings, use standard embedder
            if standard_embedder is not None:
                missing = [(i, c) for i, c in enumerate(result.chunks) if c.embedding is None]
                if missing:
                    texts = [c.content for _, c in missing]
                    embeddings = await standard_embedder.embed(texts)
                    for (idx, _), emb in zip(missing, embeddings):
                        result.chunks[idx].embedding = emb
                        result.chunks[idx].metadata.extra["embedding_method"] = "standard_fallback"
            return result.chunks
        except Exception as e:
            logger.warning("Late chunking failed, falling back to standard: %s", e)
            if not cfg.fallback_to_standard:
                raise

    # Standard fallback: embed each chunk independently
    if standard_embedder is None:
        raise ValueError(
            "Token-level embedder not available and no standard_embedder provided for fallback."
        )

    logger.info("Using standard per-chunk embedding (late chunking not available)")
    texts = [c.content for c in chunks]
    embeddings = await standard_embedder.embed(texts)

    output: list[ProcessedChunk] = []
    for chunk, emb in zip(chunks, embeddings):
        new_chunk = ProcessedChunk(
            id=chunk.id,
            content=chunk.content,
            metadata=chunk.metadata,
            embedding=emb,
            hash=chunk.hash,
        )
        output.append(new_chunk)

    return output


def create_token_embedder(model: Any) -> SentenceTransformerTokenEmbedder | None:
    """Factory: create a ``SentenceTransformerTokenEmbedder`` if possible.

    Args:
        model: A ``SentenceTransformer`` model instance, or any object
            to inspect.

    Returns:
        ``SentenceTransformerTokenEmbedder`` or ``None`` if the model
        is not a compatible SentenceTransformer.
    """
    try:
        # Check if it looks like a SentenceTransformer
        if hasattr(model, "tokenizer") and hasattr(model, "max_seq_length"):
            return SentenceTransformerTokenEmbedder(model)
    except Exception as e:
        logger.debug("Cannot create token embedder from model: %s", e)

    return None
