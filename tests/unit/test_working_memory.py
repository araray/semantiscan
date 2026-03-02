# tests/unit/test_working_memory.py
"""
Working Memory Buffer Tests — Phase 7C (P7C-02).

Validates the in-process FIFO buffer with capacity-based eviction,
pinning, context formatting, and stats tracking.

References:
    - Spec §81.1: Working Memory Tier
    - Spec §202.2 P7C-02: Working memory tier
"""

from __future__ import annotations

import pytest

from semantiscan.memory.models import (
    MemoryItem,
    MemoryKind,
    MemoryQuery,
    MemorySource,
    MemoryTier,
    normalize_memory_text,
)
from semantiscan.memory.working import WorkingMemoryBuffer, WorkingMemoryItem

# =============================================================================
# WORKING MEMORY BUFFER
# =============================================================================


class TestWorkingMemoryBuffer:
    """Test the FIFO working memory buffer."""

    def test_add_and_size(self):
        """Items are added and size tracked."""
        buf = WorkingMemoryBuffer(capacity=10)
        assert buf.size == 0
        buf.add("item 1")
        buf.add("item 2")
        assert buf.size == 2

    def test_capacity_enforced(self):
        """Buffer does not exceed capacity — oldest non-pinned evicted."""
        buf = WorkingMemoryBuffer(capacity=3)
        buf.add("a")
        buf.add("b")
        buf.add("c")
        assert buf.size == 3

        buf.add("d")  # Should evict "a"
        assert buf.size == 3
        texts = [item.text for item in buf.get_all()]
        assert "a" not in texts
        assert "d" in texts

    def test_fifo_order(self):
        """get_all returns chronological order (oldest first)."""
        buf = WorkingMemoryBuffer(capacity=10)
        buf.add("first")
        buf.add("second")
        buf.add("third")
        texts = [item.text for item in buf.get_all()]
        assert texts == ["first", "second", "third"]

    def test_get_recent(self):
        """get_recent returns newest first."""
        buf = WorkingMemoryBuffer(capacity=10)
        buf.add("a")
        buf.add("b")
        buf.add("c")
        recent = buf.get_recent(2)
        assert [r.text for r in recent] == ["c", "b"]

    def test_pinned_items_survive_eviction(self):
        """Pinned items are not evicted when buffer overflows."""
        buf = WorkingMemoryBuffer(capacity=3)
        buf.add("keep me", pinned=True)
        buf.add("normal 1")
        buf.add("normal 2")

        # Add a 4th — should evict "normal 1" (oldest non-pinned)
        buf.add("normal 3")
        texts = [item.text for item in buf.get_all()]
        assert "keep me" in texts
        assert "normal 1" not in texts
        assert buf.size == 3

    def test_all_pinned_force_evict(self):
        """When all items pinned, oldest is force-evicted."""
        buf = WorkingMemoryBuffer(capacity=2)
        buf.add("a", pinned=True)
        buf.add("b", pinned=True)
        buf.add("c")  # Force-evicts "a"
        assert buf.size == 2
        texts = [item.text for item in buf.get_all()]
        assert "a" not in texts

    def test_get_context_formatting(self):
        """get_context produces formatted text with newest first."""
        buf = WorkingMemoryBuffer(capacity=10)
        buf.add("alpha")
        buf.add("beta")
        buf.add("gamma", pinned=True)

        ctx = buf.get_context()
        lines = ctx.strip().split("\n")
        # Newest first
        assert "[pinned] gamma" in lines[0]
        assert "beta" in lines[1]
        assert "alpha" in lines[2]

    def test_get_context_truncation(self):
        """get_context respects max_chars limit."""
        buf = WorkingMemoryBuffer(capacity=10)
        for i in range(10):
            buf.add(f"item number {i} with some padding text here")
        ctx = buf.get_context(max_chars=100)
        assert len(ctx) <= 120  # Allow for trailing marker
        assert "[... truncated]" in ctx

    def test_clear(self):
        """clear removes all items and returns count."""
        buf = WorkingMemoryBuffer(capacity=10)
        buf.add("a")
        buf.add("b")
        cleared = buf.clear()
        assert cleared == 2
        assert buf.size == 0

    def test_remove_by_predicate(self):
        """remove filters items matching predicate."""
        buf = WorkingMemoryBuffer(capacity=10)
        buf.add("keep")
        buf.add("remove me")
        buf.add("also keep")
        removed = buf.remove(lambda item: "remove" in item.text)
        assert removed == 1
        assert buf.size == 2

    def test_pin_unpin(self):
        """pin/unpin toggle by text prefix."""
        buf = WorkingMemoryBuffer(capacity=10)
        buf.add("task: fix auth")
        assert buf.pin("task:")
        items = buf.get_all()
        assert items[0].pinned is True

        assert buf.unpin("task:")
        items = buf.get_all()
        assert items[0].pinned is False

    def test_stats(self):
        """Stats reports capacity, size, pinned, evictions."""
        buf = WorkingMemoryBuffer(capacity=3)
        buf.add("a")
        buf.add("b", pinned=True)
        buf.add("c")
        buf.add("d")  # Evicts "a"

        stats = buf.stats()
        assert stats["capacity"] == 3
        assert stats["size"] == 3
        assert stats["pinned"] == 1
        assert stats["evictions"] == 1

    def test_is_full(self):
        """is_full property is accurate."""
        buf = WorkingMemoryBuffer(capacity=2)
        assert not buf.is_full
        buf.add("a")
        assert not buf.is_full
        buf.add("b")
        assert buf.is_full

    def test_invalid_capacity_raises(self):
        """Capacity < 1 raises ValueError."""
        with pytest.raises(ValueError, match="capacity must be"):
            WorkingMemoryBuffer(capacity=0)

    def test_empty_get_context(self):
        """get_context on empty buffer returns empty string."""
        buf = WorkingMemoryBuffer(capacity=10)
        assert buf.get_context() == ""


# =============================================================================
# MEMORY MODELS
# =============================================================================


class TestMemoryModels:
    """Test memory data models."""

    def test_memory_item_defaults(self):
        """MemoryItem has sensible defaults."""
        item = MemoryItem(text="Test memory")
        assert item.kind == MemoryKind.LONG_TERM
        assert item.tier == MemoryTier.EPISODIC
        assert item.source == MemorySource.AGENT
        assert item.importance == 0.5
        assert item.tags == []

    def test_content_hash_stability(self):
        """Same normalized text → same hash (Decision D6)."""
        item1 = MemoryItem(text="The auth module uses OAuth2.")
        item2 = MemoryItem(text="the auth module uses oauth2")
        h1 = item1.compute_content_hash()
        h2 = item2.compute_content_hash()
        assert h1 == h2

    def test_content_hash_distinct(self):
        """Different content → different hash."""
        item1 = MemoryItem(text="Module A handles auth")
        item2 = MemoryItem(text="Module B handles payments")
        assert item1.compute_content_hash() != item2.compute_content_hash()

    def test_natural_key_format(self):
        """Natural key follows pattern memory_item://tenant/workspace/id."""
        item = MemoryItem(
            text="test",
            tenant_id="acme",
            workspace_id="support",
        )
        key = item.natural_key()
        assert key.startswith("memory_item://acme/support/")

    def test_collection_name_format(self):
        """Collection name follows mem_{tenant}_{workspace} (Decision D8)."""
        item = MemoryItem(text="test", tenant_id="acme", workspace_id="eng")
        assert item.collection_name() == "mem_acme_eng"

    def test_tags_from_string(self):
        """Tags can be provided as comma-separated string."""
        item = MemoryItem(text="test", tags="auth, security, oauth")
        assert item.tags == ["auth", "security", "oauth"]

    def test_importance_validation(self):
        """Importance must be in [0.0, 1.0]."""
        with pytest.raises(Exception):
            MemoryItem(text="test", importance=1.5)
        with pytest.raises(Exception):
            MemoryItem(text="test", importance=-0.1)

    def test_memory_query_defaults(self):
        """MemoryQuery has correct default weights (Decision D7)."""
        q = MemoryQuery(text="test")
        assert q.weight_vector == 0.6
        assert q.weight_importance == 0.2
        assert q.weight_recency == 0.15
        assert q.weight_access == 0.05


class TestNormalizeMemoryText:
    """Test text normalization for dedup."""

    def test_whitespace_normalization(self):
        """Extra whitespace is collapsed."""
        assert normalize_memory_text("  hello   world  ") == "hello world"

    def test_case_normalization(self):
        """Text is lowercased."""
        assert normalize_memory_text("Hello World") == "hello world"

    def test_trailing_period(self):
        """Trailing period is stripped."""
        assert normalize_memory_text("Hello world.") == "hello world"

    def test_equivalent_texts(self):
        """Semantically equivalent texts normalize to same string."""
        a = normalize_memory_text("The auth module uses OAuth2.")
        b = normalize_memory_text("the auth module uses oauth2")
        assert a == b
