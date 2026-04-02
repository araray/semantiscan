# tests/ingestion/test_image_embedder.py
"""
Tests for the image embedder module (Phase 7).

Covers:
    - has_sentence_transformers() / has_pil() availability detection
    - ClipImageEmbedder construction and properties
    - embed_image() / embed_images() (mocked model)
    - embed_assets() full workflow with mock blob store
    - _resolve_asset_bytes() resolution cascade
    - ImageEmbeddingResult / ImageEmbeddingStats data classes
    - create_image_embedder() factory
    - _EMBEDDABLE_KINDS filtering
    - Error handling and graceful degradation

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §14.2
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §14.3
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.image_embedder import (
    ClipImageEmbedder,
    ImageEmbeddingResult,
    ImageEmbeddingStats,
    KNOWN_MODELS,
    _EMBEDDABLE_KINDS,
    _resolve_asset_bytes,
    create_image_embedder,
    has_pil,
    has_sentence_transformers,
)
from semantiscan.ingestion.models import (
    Asset,
    AssetKind,
    DocumentFormat,
    DocumentIR,
)


# =============================================================================
# Helpers
# =============================================================================


def _make_asset(
    asset_id: str = "asset-1",
    kind: AssetKind = AssetKind.IMAGE,
    bytes_ref: str | None = "blob://abc123.png",
) -> Asset:
    """Create a minimal Asset for testing."""
    return Asset(
        asset_id=asset_id,
        kind=kind,
        mime_type="image/png",
        bytes_ref=bytes_ref,
    )


def _make_doc_ir(assets: list[Asset] | None = None) -> DocumentIR:
    """Create a minimal DocumentIR with the given assets."""
    return DocumentIR(
        doc_id="doc-test",
        source_path="/tmp/test.pdf",
        format=DocumentFormat.PDF,
        content_hash="deadbeef" * 8,
        assets=assets or [],
    )


def _make_mock_embedder(
    dimension: int = 768,
) -> ClipImageEmbedder:
    """Create a ClipImageEmbedder with mocked internals."""
    with patch(
        "semantiscan.ingestion.enrichment.image_embedder._HAS_SENTENCE_TRANSFORMERS",
        True,
    ):
        with patch(
            "semantiscan.ingestion.enrichment.image_embedder._HAS_PIL",
            True,
        ):
            embedder = ClipImageEmbedder.__new__(ClipImageEmbedder)
            embedder._model_name = "clip-ViT-L-14"
            embedder._device = "cpu"
            embedder._model = None
            embedder._dimension = dimension
            return embedder


class MockBlobStore:
    """Mock blob store for testing asset byte resolution."""

    def __init__(self, data: dict[str, bytes] | None = None):
        self._data = data or {}

    async def get(self, uri: str) -> bytes | None:
        return self._data.get(uri)

    async def put(self, data: bytes, **kwargs: Any) -> str:
        return "blob://mock"

    async def delete(self, uri: str) -> bool:
        return uri in self._data

    async def exists(self, uri: str) -> bool:
        return uri in self._data


# =============================================================================
# Availability detection
# =============================================================================


class TestHasSentenceTransformers:
    def test_returns_bool(self):
        assert isinstance(has_sentence_transformers(), bool)

    def test_false_when_not_installed(self):
        if has_sentence_transformers():
            pytest.skip("sentence-transformers is installed")
        assert has_sentence_transformers() is False


class TestHasPil:
    def test_returns_bool(self):
        assert isinstance(has_pil(), bool)

    def test_true_when_installed(self):
        # Pillow is typically installed (used by other modules)
        # Just verify it returns a bool
        result = has_pil()
        assert isinstance(result, bool)


# =============================================================================
# KNOWN_MODELS
# =============================================================================


class TestKnownModels:
    def test_clip_vit_l_14(self):
        dim, desc = KNOWN_MODELS["clip-ViT-L-14"]
        assert dim == 768
        assert "CLIP" in desc

    def test_clip_vit_b_32(self):
        dim, desc = KNOWN_MODELS["clip-ViT-B-32"]
        assert dim == 512

    def test_all_have_positive_dim(self):
        for name, (dim, desc) in KNOWN_MODELS.items():
            assert dim > 0, f"{name} has invalid dimension"


# =============================================================================
# _EMBEDDABLE_KINDS
# =============================================================================


class TestEmbeddableKinds:
    def test_includes_image(self):
        assert AssetKind.IMAGE in _EMBEDDABLE_KINDS

    def test_includes_diagram(self):
        assert AssetKind.DIAGRAM in _EMBEDDABLE_KINDS

    def test_includes_chart(self):
        assert AssetKind.CHART in _EMBEDDABLE_KINDS

    def test_includes_chemical(self):
        assert AssetKind.CHEMICAL_STRUCTURE in _EMBEDDABLE_KINDS

    def test_includes_formula_image(self):
        assert AssetKind.FORMULA_IMAGE in _EMBEDDABLE_KINDS

    def test_includes_cover(self):
        assert AssetKind.COVER in _EMBEDDABLE_KINDS

    def test_is_frozenset(self):
        assert isinstance(_EMBEDDABLE_KINDS, frozenset)


# =============================================================================
# ImageEmbeddingResult
# =============================================================================


class TestImageEmbeddingResult:
    def test_basic_construction(self):
        r = ImageEmbeddingResult(
            asset_id="a1",
            embedding=[0.1, 0.2, 0.3],
            model="clip-ViT-L-14",
            dimension=3,
        )
        assert r.asset_id == "a1"
        assert len(r.embedding) == 3
        assert r.model == "clip-ViT-L-14"
        assert r.dimension == 3

    def test_defaults(self):
        r = ImageEmbeddingResult(asset_id="a1", embedding=[])
        assert r.model == ""
        assert r.dimension == 0


# =============================================================================
# ImageEmbeddingStats
# =============================================================================


class TestImageEmbeddingStats:
    def test_defaults(self):
        s = ImageEmbeddingStats()
        assert s.assets_processed == 0
        assert s.assets_embedded == 0
        assert s.errors == []
        assert s.duration_ms == 0.0

    def test_to_dict(self):
        s = ImageEmbeddingStats(
            assets_processed=5,
            assets_embedded=3,
            errors=[("a1", "err")],
            duration_ms=100.0,
            model="clip",
            dimension=768,
        )
        d = s.to_dict()
        assert d["assets_processed"] == 5
        assert d["assets_embedded"] == 3
        assert d["error_count"] == 1
        assert d["duration_ms"] == 100.0
        assert d["model"] == "clip"
        assert d["dimension"] == 768


# =============================================================================
# ClipImageEmbedder — construction
# =============================================================================


class TestClipImageEmbedderInit:
    def test_raises_without_sentence_transformers(self):
        with patch(
            "semantiscan.ingestion.enrichment.image_embedder._HAS_SENTENCE_TRANSFORMERS",
            False,
        ):
            with pytest.raises(ImportError, match="sentence-transformers"):
                ClipImageEmbedder()

    def test_raises_without_pil(self):
        with patch(
            "semantiscan.ingestion.enrichment.image_embedder._HAS_SENTENCE_TRANSFORMERS",
            True,
        ):
            with patch(
                "semantiscan.ingestion.enrichment.image_embedder._HAS_PIL",
                False,
            ):
                with pytest.raises(ImportError, match="Pillow"):
                    ClipImageEmbedder()

    def test_model_name_property(self):
        emb = _make_mock_embedder()
        assert emb.model_name == "clip-ViT-L-14"

    def test_dimension_from_known_models(self):
        emb = _make_mock_embedder()
        emb._dimension = None  # reset so it falls through to KNOWN_MODELS
        assert emb.dimension == 768

    def test_dimension_unknown_model(self):
        emb = _make_mock_embedder()
        emb._model_name = "custom-model"
        emb._dimension = None
        assert emb.dimension == 0

    def test_dimension_after_model_load(self):
        emb = _make_mock_embedder(dimension=512)
        assert emb.dimension == 512


# =============================================================================
# ClipImageEmbedder — embedding
# =============================================================================


class TestClipImageEmbedderEmbed:
    @pytest.mark.asyncio
    async def test_embed_image_returns_vector(self):
        emb = _make_mock_embedder(dimension=768)
        mock_vector = [0.1] * 768

        with patch.object(
            emb, "_embed_images_sync",
            return_value=[mock_vector],
        ):
            result = await emb.embed_image(b"fake_image")
            assert len(result) == 768
            assert result == mock_vector

    @pytest.mark.asyncio
    async def test_embed_images_batch(self):
        emb = _make_mock_embedder(dimension=768)
        mock_vectors = [[0.1] * 768, [0.2] * 768]

        with patch.object(
            emb, "_embed_images_sync",
            return_value=mock_vectors,
        ):
            results = await emb.embed_images([b"img1", b"img2"])
            assert len(results) == 2
            assert results[0][0] == 0.1
            assert results[1][0] == 0.2

    @pytest.mark.asyncio
    async def test_embed_images_empty(self):
        emb = _make_mock_embedder()
        results = await emb.embed_images([])
        assert results == []


# =============================================================================
# ClipImageEmbedder — embed_assets
# =============================================================================


class TestClipImageEmbedderEmbedAssets:
    @pytest.mark.asyncio
    async def test_embeds_image_assets(self):
        emb = _make_mock_embedder(dimension=768)
        blob_store = MockBlobStore({
            "blob://abc.png": b"\x89PNG fake image data",
        })
        doc = _make_doc_ir([
            _make_asset("a1", AssetKind.IMAGE, "blob://abc.png"),
        ])

        mock_vectors = [[0.5] * 768]
        with patch.object(emb, "embed_images", return_value=mock_vectors):
            results, stats = await emb.embed_assets(
                doc, blob_store=blob_store,
            )

        assert len(results) == 1
        assert results[0].asset_id == "a1"
        assert len(results[0].embedding) == 768
        assert stats.assets_processed == 1
        assert stats.assets_embedded == 1

    @pytest.mark.asyncio
    async def test_skips_assets_without_bytes_ref(self):
        """Assets with no bytes_ref are skipped (not embedded)."""
        emb = _make_mock_embedder(dimension=768)
        doc = _make_doc_ir([
            _make_asset("a1", AssetKind.IMAGE, bytes_ref=None),
        ])

        results, stats = await emb.embed_assets(doc)

        assert len(results) == 0
        assert stats.assets_processed == 1
        assert len(stats.errors) == 1

    @pytest.mark.asyncio
    async def test_handles_missing_bytes(self):
        emb = _make_mock_embedder()
        blob_store = MockBlobStore({})  # empty — nothing resolves
        doc = _make_doc_ir([
            _make_asset("a1", AssetKind.IMAGE, "blob://missing.png"),
        ])

        results, stats = await emb.embed_assets(
            doc, blob_store=blob_store,
        )

        assert len(results) == 0
        assert stats.assets_processed == 1
        assert len(stats.errors) == 1
        assert "resolve" in stats.errors[0][1].lower()

    @pytest.mark.asyncio
    async def test_handles_embedding_error(self):
        emb = _make_mock_embedder()
        blob_store = MockBlobStore({
            "blob://a.png": b"data",
        })
        doc = _make_doc_ir([
            _make_asset("a1", AssetKind.IMAGE, "blob://a.png"),
        ])

        with patch.object(
            emb, "embed_images",
            side_effect=RuntimeError("GPU OOM"),
        ):
            results, stats = await emb.embed_assets(
                doc, blob_store=blob_store,
            )

        assert len(results) == 0
        assert len(stats.errors) == 1

    @pytest.mark.asyncio
    async def test_empty_assets(self):
        emb = _make_mock_embedder()
        doc = _make_doc_ir([])

        results, stats = await emb.embed_assets(doc)
        assert len(results) == 0
        assert stats.assets_processed == 0

    @pytest.mark.asyncio
    async def test_multiple_assets(self):
        emb = _make_mock_embedder(dimension=768)
        blob_store = MockBlobStore({
            "blob://a.png": b"img1",
            "blob://b.png": b"img2",
            "blob://c.png": b"img3",
        })
        doc = _make_doc_ir([
            _make_asset("a1", AssetKind.IMAGE, "blob://a.png"),
            _make_asset("a2", AssetKind.DIAGRAM, "blob://b.png"),
            _make_asset("a3", AssetKind.CHART, "blob://c.png"),
        ])

        mock_vectors = [[0.1] * 768, [0.2] * 768, [0.3] * 768]
        with patch.object(emb, "embed_images", return_value=mock_vectors):
            results, stats = await emb.embed_assets(
                doc, blob_store=blob_store,
            )

        assert len(results) == 3
        assert stats.assets_embedded == 3
        assert results[0].asset_id == "a1"
        assert results[1].asset_id == "a2"
        assert results[2].asset_id == "a3"

    @pytest.mark.asyncio
    async def test_stats_has_duration(self):
        emb = _make_mock_embedder()
        doc = _make_doc_ir([])
        _, stats = await emb.embed_assets(doc)
        assert stats.duration_ms >= 0.0

    @pytest.mark.asyncio
    async def test_stats_model_name(self):
        emb = _make_mock_embedder()
        doc = _make_doc_ir([])
        _, stats = await emb.embed_assets(doc)
        assert stats.model == "clip-ViT-L-14"


# =============================================================================
# _resolve_asset_bytes
# =============================================================================


class TestResolveAssetBytes:
    @pytest.mark.asyncio
    async def test_blob_store_resolution(self):
        asset = _make_asset(bytes_ref="blob://hash.png")
        blob_store = MockBlobStore({"blob://hash.png": b"image_data"})
        result = await _resolve_asset_bytes(asset, blob_store=blob_store)
        assert result == b"image_data"

    @pytest.mark.asyncio
    async def test_local_file_resolution(self, tmp_path):
        img_file = tmp_path / "test.png"
        img_file.write_bytes(b"local_image")
        asset = _make_asset(bytes_ref=str(img_file))
        result = await _resolve_asset_bytes(asset)
        assert result == b"local_image"

    @pytest.mark.asyncio
    async def test_empty_ref_returns_none(self):
        asset = _make_asset(bytes_ref=None)
        result = await _resolve_asset_bytes(asset)
        assert result is None

    @pytest.mark.asyncio
    async def test_missing_blob_returns_none(self):
        asset = _make_asset(bytes_ref="blob://missing.png")
        blob_store = MockBlobStore({})
        result = await _resolve_asset_bytes(asset, blob_store=blob_store)
        assert result is None

    @pytest.mark.asyncio
    async def test_relative_path_resolution(self, tmp_path):
        img_file = tmp_path / "images" / "fig1.png"
        img_file.parent.mkdir()
        img_file.write_bytes(b"relative_image")
        asset = _make_asset(bytes_ref="images/fig1.png")
        source = tmp_path / "doc.pdf"
        result = await _resolve_asset_bytes(
            asset, source_path=source,
        )
        assert result == b"relative_image"


# =============================================================================
# Factory
# =============================================================================


class TestCreateImageEmbedder:
    def test_none_without_sentence_transformers(self):
        with patch(
            "semantiscan.ingestion.enrichment.image_embedder._HAS_SENTENCE_TRANSFORMERS",
            False,
        ):
            result = create_image_embedder()
            assert result is None

    def test_none_without_pil(self):
        with patch(
            "semantiscan.ingestion.enrichment.image_embedder._HAS_SENTENCE_TRANSFORMERS",
            True,
        ):
            with patch(
                "semantiscan.ingestion.enrichment.image_embedder._HAS_PIL",
                False,
            ):
                result = create_image_embedder()
                assert result is None

    def test_creates_embedder_when_available(self):
        with patch(
            "semantiscan.ingestion.enrichment.image_embedder._HAS_SENTENCE_TRANSFORMERS",
            True,
        ):
            with patch(
                "semantiscan.ingestion.enrichment.image_embedder._HAS_PIL",
                True,
            ):
                result = create_image_embedder(model="clip-ViT-B-32")
                assert isinstance(result, ClipImageEmbedder)
                assert result.model_name == "clip-ViT-B-32"

    def test_config_overrides(self):
        with patch(
            "semantiscan.ingestion.enrichment.image_embedder._HAS_SENTENCE_TRANSFORMERS",
            True,
        ):
            with patch(
                "semantiscan.ingestion.enrichment.image_embedder._HAS_PIL",
                True,
            ):
                result = create_image_embedder(config={
                    "model": "clip-ViT-B-16",
                    "device": "cuda",
                })
                assert result is not None
                assert result.model_name == "clip-ViT-B-16"
