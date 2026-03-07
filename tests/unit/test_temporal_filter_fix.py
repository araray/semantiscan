# tests/unit/test_temporal_filter_fix.py
"""Focused tests for the apply_temporal_filter() fix (P0-1).

The original implementation was a complete no-op: both the "entity found"
and "entity not found" branches appended to `filtered`, and the `excluded`
counter was never incremented.

These tests verify the corrected behavior:
- Entity exists + valid facts at as_of → INCLUDE
- Entity exists + no valid facts at as_of → EXCLUDE
- Entity does not exist in MetaStore → INCLUDE (conservative)
- MetaStore unavailable / exceptions → INCLUDE (graceful degradation)

References:
    - §40.2 (T axis)
    - AUDIT_REPORT.md P0-1
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from semantiscan.models.queries import RetrievalResult
from semantiscan.retrieval.sota import apply_temporal_filter


def _r(chunk_id: str, score: float = 0.9) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id, content=f"content-{chunk_id}", score=score, metadata={}, strategy="test"
    )


@pytest.fixture
def meta_store():
    """MetaStore mock with get_resolved_facts + get_entity."""
    store = AsyncMock()
    store.get_resolved_facts = AsyncMock(return_value={})
    store.get_entity = AsyncMock(return_value=None)
    return store


class TestTemporalFilterCorrectness:
    """Verify the temporal filter actually filters."""

    @pytest.mark.asyncio
    async def test_entity_valid_at_as_of_is_included(self, meta_store):
        """Entity with facts valid at as_of is included."""
        meta_store.get_resolved_facts.return_value = {"c1": {"lang": "python"}}
        results = [_r("c1")]
        out = await apply_temporal_filter(results, meta_store, as_of="2026-01-01")
        assert len(out) == 1
        assert out[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_entity_expired_at_as_of_is_excluded(self, meta_store):
        """Entity that exists but has no valid facts at as_of is excluded."""
        meta_store.get_resolved_facts.return_value = {}  # No valid facts
        meta_store.get_entity.return_value = {"id": "c1", "entity_type": "code"}  # Exists
        results = [_r("c1")]
        out = await apply_temporal_filter(results, meta_store, as_of="2026-01-01")
        assert len(out) == 0  # EXCLUDED — this was the bug

    @pytest.mark.asyncio
    async def test_entity_not_in_metastore_is_conservatively_included(self, meta_store):
        """Entity not tracked in MetaStore at all is conservatively included."""
        meta_store.get_resolved_facts.return_value = {}
        meta_store.get_entity.return_value = None  # Entity doesn't exist
        results = [_r("c1")]
        out = await apply_temporal_filter(results, meta_store, as_of="2026-01-01")
        assert len(out) == 1

    @pytest.mark.asyncio
    async def test_mixed_valid_and_expired(self, meta_store):
        """Mix of valid, expired, and untracked entities."""
        results = [_r("valid"), _r("expired"), _r("untracked")]

        async def mock_facts(entity_ids, as_of=None):
            eid = entity_ids[0]
            if eid == "valid":
                return {"valid": {"lang": "python"}}
            return {}

        async def mock_entity(entity_id):
            if entity_id == "expired":
                return {"id": "expired", "entity_type": "code"}
            return None  # untracked

        meta_store.get_resolved_facts.side_effect = mock_facts
        meta_store.get_entity.side_effect = mock_entity

        out = await apply_temporal_filter(results, meta_store, as_of="2026-01-01")
        ids = [r.chunk_id for r in out]
        assert "valid" in ids
        assert "expired" not in ids  # This was the bug — used to be included
        assert "untracked" in ids

    @pytest.mark.asyncio
    async def test_no_as_of_skips_filtering(self, meta_store):
        """When as_of is None, all results pass through unchanged."""
        results = [_r("c1"), _r("c2")]
        out = await apply_temporal_filter(results, meta_store, as_of=None)
        assert len(out) == 2

    @pytest.mark.asyncio
    async def test_no_meta_store_skips_filtering(self):
        """When meta_store is None, all results pass through unchanged."""
        results = [_r("c1")]
        out = await apply_temporal_filter(results, None, as_of="2026-01-01")
        assert len(out) == 1

    @pytest.mark.asyncio
    async def test_exception_in_get_entity_conservatively_includes(self, meta_store):
        """If get_entity raises, result is conservatively included."""
        meta_store.get_resolved_facts.return_value = {}
        meta_store.get_entity.side_effect = RuntimeError("db error")
        results = [_r("c1")]
        # The RuntimeError from get_entity should be caught by the outer
        # except Exception handler, conservatively including the result.
        out = await apply_temporal_filter(results, meta_store, as_of="2026-01-01")
        assert len(out) == 1

    @pytest.mark.asyncio
    async def test_excluded_counter_increments(self, meta_store, caplog):
        """The excluded counter is properly tracked and logged."""
        import logging

        meta_store.get_resolved_facts.return_value = {}
        meta_store.get_entity.return_value = {"id": "c1", "entity_type": "code"}
        results = [_r("c1"), _r("c2"), _r("c3")]

        with caplog.at_level(logging.INFO, logger="semantiscan.retrieval.sota"):
            out = await apply_temporal_filter(results, meta_store, as_of="2026-01-01")

        assert len(out) == 0
        assert "excluded 3/3" in caplog.text
