# semantiscan/ingestion/enrichment/image_embedder.py
"""
Image embedding adapters for visual similarity search.

Implements :class:`~semantiscan.ingestion.protocols.ImageEmbedderProtocol`
with CLIP and SigLIP models via the ``sentence-transformers`` library.

Image embeddings are stored in a **separate vector collection** (not
mixed with text embeddings) and linked to the same asset/chunk entities
in MetaStore via edges.  This enables:

    - **Text-to-image retrieval:** find images relevant to a text query.
    - **Image-to-image retrieval:** find visually similar images.
    - **Multimodal reranking:** combine text and image scores.

Algorithm (§14.2):
    1. For each asset in DocumentIR with resolved image bytes, compute
       a CLIP/SigLIP image embedding.
    2. Store ``(asset_id, embedding, metadata)`` in the image vector
       collection (``{collection}_images``).
    3. Link assets to chunks via MetaStore edges.

Supported models:

    =====================  =========  ===============
    Model                  Dimension  Notes
    =====================  =========  ===============
    clip-ViT-L-14          768        Standard CLIP
    clip-ViT-B-32          512        Lighter CLIP
    siglip-base-patch16    768        Sigmoid loss variant
    =====================  =========  ===============

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §14.2 (Image Embeddings)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §14.3 (Embedding Architecture)
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §15.2 (Vector Store)

.. versionadded:: 0.40.0
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from semantiscan.ingestion.models import Asset, AssetKind, DocumentIR
from semantiscan.ingestion.protocols import BlobStoreProtocol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

# sentence-transformers: detect availability WITHOUT importing.
# `from sentence_transformers import SentenceTransformer` pulls torch
# which is heavy (~5s) and can crash on version mismatches.
_HAS_SENTENCE_TRANSFORMERS = importlib.util.find_spec("sentence_transformers") is not None

try:
    from PIL import Image as PILImage

    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


def has_sentence_transformers() -> bool:
    """Return True if sentence-transformers is importable."""
    return _HAS_SENTENCE_TRANSFORMERS


def has_pil() -> bool:
    """Return True if Pillow is importable."""
    return _HAS_PIL


# ---------------------------------------------------------------------------
# Known model configurations
# ---------------------------------------------------------------------------

#: Model name → (embedding dimension, short description).
KNOWN_MODELS: dict[str, tuple[int, str]] = {
    "clip-ViT-L-14": (768, "OpenAI CLIP ViT-L/14"),
    "clip-ViT-B-32": (512, "OpenAI CLIP ViT-B/32"),
    "clip-ViT-B-16": (512, "OpenAI CLIP ViT-B/16"),
}


# ---------------------------------------------------------------------------
# Asset kinds eligible for image embedding
# ---------------------------------------------------------------------------

#: Asset kinds that should receive image embeddings.
_EMBEDDABLE_KINDS: frozenset[AssetKind] = frozenset({
    AssetKind.IMAGE,
    AssetKind.DIAGRAM,
    AssetKind.CHART,
    AssetKind.CHEMICAL_STRUCTURE,
    AssetKind.FORMULA_IMAGE,
    AssetKind.TABLE_IMAGE,
    AssetKind.COVER,
    AssetKind.VECTOR_DRAWING,
})


# ---------------------------------------------------------------------------
# Image embedding result
# ---------------------------------------------------------------------------


@dataclass
class ImageEmbeddingResult:
    """Result of embedding a single image asset.

    Attributes:
        asset_id: The asset's unique identifier.
        embedding: The image embedding vector.
        model: Model name used for embedding.
        dimension: Vector dimension.
    """

    asset_id: str
    embedding: list[float]
    model: str = ""
    dimension: int = 0


@dataclass
class ImageEmbeddingStats:
    """Statistics from a batch image embedding run.

    Attributes:
        assets_processed: Total assets attempted.
        assets_embedded: Successfully embedded count.
        errors: List of ``(asset_id, error_message)`` pairs.
        duration_ms: Total embedding time in milliseconds.
        model: Model name used.
        dimension: Embedding dimension.
    """

    assets_processed: int = 0
    assets_embedded: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    duration_ms: float = 0.0
    model: str = ""
    dimension: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "assets_processed": self.assets_processed,
            "assets_embedded": self.assets_embedded,
            "error_count": len(self.errors),
            "duration_ms": self.duration_ms,
            "model": self.model,
            "dimension": self.dimension,
        }


# ---------------------------------------------------------------------------
# CLIP/SigLIP image embedder
# ---------------------------------------------------------------------------


class ClipImageEmbedder:
    """CLIP/SigLIP image embedder using sentence-transformers.

    Loads a CLIP (or SigLIP) model and encodes images into fixed-size
    embedding vectors.  The model is loaded lazily on first call.
    Inference runs in a thread executor to avoid blocking the async
    event loop.

    Args:
        model_name: sentence-transformers CLIP model name.
            Defaults to ``"clip-ViT-L-14"``.
        device: Torch device (``"cpu"`` | ``"cuda"`` | ``"mps"``).
            Defaults to ``"cpu"``.

    Raises:
        ImportError: If sentence-transformers or Pillow is not installed.
    """

    def __init__(
        self,
        *,
        model_name: str = "clip-ViT-L-14",
        device: str = "cpu",
    ) -> None:
        if not _HAS_SENTENCE_TRANSFORMERS:
            raise ImportError(
                "sentence-transformers is required for ClipImageEmbedder. "
                "Install with: pip install sentence-transformers"
            )
        if not _HAS_PIL:
            raise ImportError(
                "Pillow is required for ClipImageEmbedder. "
                "Install with: pip install Pillow"
            )
        self._model_name = model_name
        self._device = device
        self._model: Any = None  # lazy init
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        """Name of the CLIP/SigLIP model."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Embedding vector dimension.

        Returns the known dimension for recognized models, or 0 if
        the model hasn't been loaded yet.
        """
        if self._dimension is not None:
            return self._dimension
        info = KNOWN_MODELS.get(self._model_name)
        if info:
            return info[0]
        return 0

    def _ensure_model(self) -> Any:
        """Lazily load the sentence-transformers CLIP model.

        The actual ``from sentence_transformers import SentenceTransformer``
        is deferred to this method because the import pulls torch which
        is heavy and can crash on version mismatches.
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy

            self._model = SentenceTransformer(
                self._model_name, device=self._device,
            )
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(
                "CLIP model loaded: %s (dim=%d, device=%s)",
                self._model_name, self._dimension, self._device,
            )
        return self._model

    def _embed_images_sync(
        self, images: list[bytes],
    ) -> list[list[float]]:
        """Synchronous batch image embedding (runs in thread)."""
        model = self._ensure_model()

        pil_images = []
        for img_bytes in images:
            try:
                pil_images.append(PILImage.open(io.BytesIO(img_bytes)))
            except Exception as e:
                logger.warning("Failed to open image: %s", e)
                pil_images.append(PILImage.new("RGB", (1, 1)))  # placeholder

        embeddings = model.encode(
            pil_images, convert_to_numpy=True, show_progress_bar=False,
        )
        return [emb.tolist() for emb in embeddings]

    async def embed_image(self, image: bytes) -> list[float]:
        """Embed a single image.

        Args:
            image: Raw image bytes (PNG, JPEG).

        Returns:
            Embedding vector as a list of floats.
        """
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None, partial(self._embed_images_sync, [image]),
        )
        return results[0]

    async def embed_images(self, images: list[bytes]) -> list[list[float]]:
        """Embed a batch of images.

        Args:
            images: List of raw image bytes.

        Returns:
            List of embedding vectors, one per input image.
        """
        if not images:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(self._embed_images_sync, images),
        )

    async def embed_assets(
        self,
        doc_ir: DocumentIR,
        *,
        blob_store: BlobStoreProtocol | None = None,
        source_path: Path | None = None,
    ) -> tuple[list[ImageEmbeddingResult], ImageEmbeddingStats]:
        """Embed all image-embeddable assets in a DocumentIR.

        Resolves asset bytes, filters for embeddable kinds, and
        produces image embeddings in batch.

        Args:
            doc_ir: The DocumentIR containing assets.
            blob_store: Optional blob store for asset byte resolution.
            source_path: Source file path for relative path resolution.

        Returns:
            Tuple of (embedding results, stats).
        """
        t0 = time.monotonic()
        stats = ImageEmbeddingStats(model=self._model_name)

        # Collect embeddable assets with resolved bytes
        asset_items: list[tuple[Asset, bytes]] = []
        for asset in doc_ir.assets:
            if asset.kind not in _EMBEDDABLE_KINDS:
                continue

            stats.assets_processed += 1
            image_bytes = await _resolve_asset_bytes(
                asset, blob_store=blob_store, source_path=source_path,
            )
            if image_bytes is None:
                stats.errors.append(
                    (asset.asset_id, "Could not resolve asset bytes"),
                )
                continue
            asset_items.append((asset, image_bytes))

        if not asset_items:
            stats.duration_ms = (time.monotonic() - t0) * 1000
            return [], stats

        # Batch embed
        try:
            images = [img for _, img in asset_items]
            embeddings = await self.embed_images(images)
            stats.dimension = len(embeddings[0]) if embeddings else 0
        except Exception as e:
            logger.error("Image embedding failed: %s", e)
            for asset, _ in asset_items:
                stats.errors.append((asset.asset_id, str(e)))
            stats.duration_ms = (time.monotonic() - t0) * 1000
            return [], stats

        # Build results
        results: list[ImageEmbeddingResult] = []
        for (asset, _), embedding in zip(asset_items, embeddings):
            results.append(ImageEmbeddingResult(
                asset_id=asset.asset_id,
                embedding=embedding,
                model=self._model_name,
                dimension=len(embedding),
            ))
            stats.assets_embedded += 1

        stats.duration_ms = (time.monotonic() - t0) * 1000
        return results, stats


# ---------------------------------------------------------------------------
# Asset byte resolution (shared helper)
# ---------------------------------------------------------------------------


async def _resolve_asset_bytes(
    asset: Asset,
    *,
    blob_store: BlobStoreProtocol | None = None,
    source_path: Path | None = None,
) -> bytes | None:
    """Resolve asset bytes from blob store or local filesystem.

    Resolution cascade:
        1. Blob store URI (``blob://...``) → blob_store.get().
        2. Local file path → read from filesystem.
        3. ``None`` if bytes_ref is empty or unresolvable.
    """
    ref = asset.bytes_ref
    if not ref:
        return None

    if ref.startswith("blob://") and blob_store is not None:
        return await blob_store.get(ref)

    try:
        path = Path(ref)
        if not path.is_absolute() and source_path is not None:
            path = source_path.parent / path
        if path.exists():
            return path.read_bytes()
    except (OSError, ValueError) as e:
        logger.debug("Failed to read asset bytes from %s: %s", ref, e)

    return None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_image_embedder(
    *,
    model: str = "clip-ViT-L-14",
    device: str = "cpu",
    config: dict[str, Any] | None = None,
) -> ClipImageEmbedder | None:
    """Create an image embedder based on configuration and availability.

    Args:
        model: CLIP/SigLIP model name.
        device: Torch device.
        config: Additional configuration.

    Returns:
        A :class:`ClipImageEmbedder` instance, or ``None`` if
        dependencies are missing.
    """
    cfg = config or {}

    # Config overrides
    model = cfg.get("model", model)
    device = cfg.get("device", device)

    if not _HAS_SENTENCE_TRANSFORMERS:
        logger.info(
            "Image embedding unavailable — sentence-transformers not installed"
        )
        return None

    if not _HAS_PIL:
        logger.info("Image embedding unavailable — Pillow not installed")
        return None

    logger.info(
        "Using CLIP image embedder (model=%s, device=%s)", model, device,
    )
    return ClipImageEmbedder(model_name=model, device=device)
