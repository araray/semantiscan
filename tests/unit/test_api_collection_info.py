# tests/unit/test_api_collection_info.py
"""
Unit tests for api.collection_info() field mapping.

Verifies that embedding_model, embedding_model_provider, and datetime
fields are correctly extracted from the storage backend's dict response.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from semantiscan.api import collection_info


class _MockStorage:
    """Minimal mock implementing VectorStoreProtocol.collection_info."""

    def __init__(self, info_dict: dict):
        self._info = info_dict

    async def collection_info(self, name: str) -> dict:
        return self._info


class TestCollectionInfoMapping:
    """Verify field mapping from storage dict → CollectionInfo."""

    @pytest.mark.asyncio
    async def test_basic_mapping(self):
        """Standard fields are mapped correctly."""
        store = _MockStorage({"name": "proj", "count": 42, "backend": "pgvector", "metadata": {}})
        info = await collection_info("proj", storage=store)
        assert info.name == "proj"
        assert info.count == 42
        assert info.backend == "pgvector"

    @pytest.mark.asyncio
    async def test_embedding_model_mapped(self):
        """embedding_model is extracted from storage info."""
        store = _MockStorage(
            {
                "name": "proj",
                "count": 10,
                "embedding_model": "text-embedding-3-small",
                "embedding_model_provider": "openai",
                "embedding_dimension": 1536,
                "backend": "pgvector",
                "metadata": {},
            }
        )
        info = await collection_info("proj", storage=store)
        assert info.embedding_model == "text-embedding-3-small"
        assert info.embedding_model_provider == "openai"
        assert info.embedding_dimension == 1536

    @pytest.mark.asyncio
    async def test_embedding_model_name_fallback(self):
        """Falls back to embedding_model_name if embedding_model is absent."""
        store = _MockStorage(
            {
                "name": "proj",
                "count": 10,
                "embedding_model_name": "all-MiniLM-L6-v2",
                "backend": "chromadb",
                "metadata": {},
            }
        )
        info = await collection_info("proj", storage=store)
        assert info.embedding_model == "all-MiniLM-L6-v2"

    @pytest.mark.asyncio
    async def test_embedding_model_none_when_absent(self):
        """embedding_model is None when not in storage dict."""
        store = _MockStorage({"name": "proj", "count": 0, "backend": "chromadb", "metadata": {}})
        info = await collection_info("proj", storage=store)
        assert info.embedding_model is None
        assert info.embedding_model_provider is None

    @pytest.mark.asyncio
    async def test_created_at_parsed_from_iso_string(self):
        """created_at ISO string from backend is parsed to datetime."""
        store = _MockStorage(
            {
                "name": "proj",
                "count": 0,
                "backend": "pgvector",
                "metadata": {},
                "created_at": "2026-02-14T12:00:00+00:00",
                "updated_at": "2026-02-15T08:30:00+00:00",
            }
        )
        info = await collection_info("proj", storage=store)
        assert isinstance(info.created_at, datetime)
        assert info.created_at.year == 2026
        assert info.created_at.month == 2
        assert info.created_at.day == 14
        assert isinstance(info.updated_at, datetime)

    @pytest.mark.asyncio
    async def test_created_at_none_when_absent(self):
        """created_at is None when not in storage dict."""
        store = _MockStorage({"name": "proj", "count": 0, "backend": "chromadb", "metadata": {}})
        info = await collection_info("proj", storage=store)
        assert info.created_at is None
        assert info.updated_at is None

    @pytest.mark.asyncio
    async def test_defaults_for_missing_fields(self):
        """Missing fields get sensible defaults."""
        store = _MockStorage({})
        info = await collection_info("proj", storage=store)
        assert info.name == "proj"  # fallback to argument
        assert info.count == 0
        assert info.backend == "unknown"
        assert info.metadata == {}
