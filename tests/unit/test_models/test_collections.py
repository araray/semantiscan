# tests/unit/test_models/test_collections.py
"""
Tests for semantiscan collection and indexing data models.
"""

from datetime import UTC

from semantiscan.models.collections import CollectionInfo, IndexStats


class TestCollectionInfo:
    """Tests for CollectionInfo dataclass."""

    def test_basic_construction(self):
        """Can construct with defaults."""
        info = CollectionInfo(name="test_collection", count=100)
        assert info.name == "test_collection"
        assert info.count == 100
        assert info.is_empty is False
        assert info.backend == "unknown"

    def test_empty_collection(self):
        """is_empty property works correctly."""
        info = CollectionInfo(name="empty", count=0)
        assert info.is_empty is True

    def test_to_dict(self):
        """to_dict() serializes all fields."""
        info = CollectionInfo(
            name="my-project",
            count=5000,
            embedding_dimension=384,
            backend="chromadb",
            metadata={"source": "/path/to/project"},
        )
        d = info.to_dict()
        assert d["name"] == "my-project"
        assert d["count"] == 5000
        assert d["embedding_dimension"] == 384
        assert d["backend"] == "chromadb"
        assert d["created_at"] is None  # Not set

    def test_to_dict_with_datetime(self):
        """to_dict() formats datetime as ISO string."""
        from datetime import datetime

        now = datetime(2026, 2, 14, 12, 0, 0, tzinfo=UTC)
        info = CollectionInfo(name="test", created_at=now)
        d = info.to_dict()
        assert d["created_at"] == "2026-02-14T12:00:00+00:00"


class TestIndexStats:
    """Tests for IndexStats dataclass."""

    def test_basic_construction(self):
        """Can construct with minimal fields."""
        stats = IndexStats(
            collection="my-project",
            files_found=50,
            files_to_process=10,
            files_processed=10,
            chunks_created=200,
            duration_seconds=5.5,
        )
        assert stats.success_rate == 100.0
        assert stats.has_errors is False

    def test_success_rate_calculation(self):
        """success_rate computes correctly with partial success."""
        stats = IndexStats(
            files_to_process=10,
            files_processed=7,
            files_errored=3,
        )
        assert stats.success_rate == 70.0

    def test_success_rate_zero_files(self):
        """success_rate returns 100% when nothing to process."""
        stats = IndexStats(files_to_process=0)
        assert stats.success_rate == 100.0

    def test_has_errors(self):
        """has_errors detects both error counts and error messages."""
        stats1 = IndexStats(files_errored=1)
        assert stats1.has_errors is True

        stats2 = IndexStats(errors=["parse failed on foo.py"])
        assert stats2.has_errors is True

        stats3 = IndexStats()
        assert stats3.has_errors is False

    def test_summary_string(self):
        """summary produces human-readable text."""
        stats = IndexStats(
            collection="my-project",
            files_to_process=10,
            files_processed=10,
            chunks_created=200,
            duration_seconds=3.2,
        )
        s = stats.summary
        assert "10/10 files" in s
        assert "200 chunks" in s
        assert "my-project" in s
        assert "3.2s" in s

    def test_to_dict(self):
        """to_dict() includes all fields."""
        stats = IndexStats(
            collection="proj",
            mode="incremental",
            errors=["err1"],
            warnings=["warn1"],
        )
        d = stats.to_dict()
        assert d["collection"] == "proj"
        assert d["mode"] == "incremental"
        assert d["errors"] == ["err1"]
        assert d["warnings"] == ["warn1"]


class TestCollectionInfoEmbeddingFields:
    """Tests for embedding_model and embedding_model_provider fields."""

    def test_embedding_model_defaults_none(self):
        """New fields default to None for backward compatibility."""
        info = CollectionInfo(name="test")
        assert info.embedding_model is None
        assert info.embedding_model_provider is None

    def test_embedding_model_only(self):
        """Can set embedding_model without provider."""
        info = CollectionInfo(
            name="proj",
            embedding_model="text-embedding-3-small",
        )
        assert info.embedding_model == "text-embedding-3-small"
        assert info.embedding_model_provider is None

    def test_embedding_model_in_to_dict(self):
        """to_dict includes embedding_model fields."""
        info = CollectionInfo(
            name="proj",
            embedding_model="text-embedding-3-small",
            embedding_model_provider="openai",
        )
        d = info.to_dict()
        assert d["embedding_model"] == "text-embedding-3-small"
        assert d["embedding_model_provider"] == "openai"

    def test_embedding_model_none_in_to_dict(self):
        """to_dict includes None for absent embedding fields."""
        info = CollectionInfo(name="proj")
        d = info.to_dict()
        assert d["embedding_model"] is None
        assert d["embedding_model_provider"] is None
