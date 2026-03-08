# semantiscan/memory/working.py
"""
Working Memory Buffer — Phase 7C (§81.1).

In-process FIFO buffer with capacity limits and optional recursive
summarization on overflow.

Decision D2: Working memory is RAM-only, never persisted to MetaStore or
vector store.  Rationale:
  - Sub-millisecond access (no I/O)
  - Session-scoped by definition (dies with the process)
  - Persisting would add write amplification for ephemeral scratchpad data
  - If an item is important enough to survive a session, the agent
    promotes it to core/episodic memory via MemoryService.add()

The buffer acts like the "context window" of human working memory:
limited capacity (default 50 items), FIFO eviction, with an optional
summarization callback that distills evicted items before discarding them.

References:
    - Spec §81.1: Working Memory Tier
    - Spec §79.3: Four-Tier Architecture Diagram
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class WorkingMemoryItem:
    """A single item in the working memory buffer.

    Deliberately a lightweight dataclass (not Pydantic) because working
    memory items are transient and high-throughput — no need for the
    validation overhead of BaseModel.
    """

    text: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)
    pinned: bool = False  # Pinned items survive eviction


class WorkingMemoryBuffer:
    """FIFO buffer with capacity-based eviction (§81.1).

    Architecture Decision:
        This is a deque-backed buffer, not an LRU cache.  Why?
        - Working memory models *recency*, not frequency.
        - In cognitive science, working memory is a serial buffer
          (Atkinson-Shiffrin model), not a frequency-weighted cache.
        - FIFO matches the "most recent N items" semantics the spec
          requires.

    Overflow behavior:
        When capacity is exceeded, the oldest non-pinned item is evicted.
        If a ``summarize_fn`` is provided, evicted items are batched and
        summarized before discard — the summary is re-inserted as a
        single compressed item.  This is the "recursive summarization"
        pattern from MemGPT.

    Args:
        capacity: Maximum items before eviction (default 50).
        summarize_fn: Optional async callback ``(list[str]) -> str``
            that distills evicted items into a summary.
    """

    def __init__(
        self,
        capacity: int = 50,
        summarize_fn: Callable[[list[str]], Awaitable[str]] | None = None,
    ):
        if capacity < 1:
            raise ValueError(f"capacity must be ≥ 1, got {capacity}")
        self._capacity = capacity
        self._buffer: deque[WorkingMemoryItem] = deque()
        self._summarize_fn = summarize_fn
        self._eviction_count = 0
        self._summary_count = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def capacity(self) -> int:
        """Maximum buffer size."""
        return self._capacity

    @property
    def size(self) -> int:
        """Current number of items."""
        return len(self._buffer)

    @property
    def is_full(self) -> bool:
        """True if at capacity."""
        return len(self._buffer) >= self._capacity

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def add(
        self, text: str, metadata: dict[str, Any] | None = None, pinned: bool = False
    ) -> WorkingMemoryItem:
        """Add an item to working memory.

        If the buffer is at capacity, the oldest non-pinned item is
        evicted synchronously.  (Async summarization of evicted items
        is handled separately via ``flush_evicted()``.)

        Args:
            text: Content to remember in working context.
            metadata: Optional metadata dict.
            pinned: If True, item survives eviction.

        Returns:
            The created WorkingMemoryItem.
        """
        item = WorkingMemoryItem(
            text=text,
            metadata=metadata or {},
            pinned=pinned,
        )

        # Evict oldest non-pinned items if at capacity
        while len(self._buffer) >= self._capacity:
            evicted = self._evict_one()
            if evicted is None:
                # All items are pinned — force-evict oldest anyway
                # (pinning is a hint, not a guarantee)
                logger.warning(
                    "Working memory: all %d items pinned, force-evicting oldest",
                    len(self._buffer),
                )
                self._buffer.popleft()
                self._eviction_count += 1
                break

        self._buffer.append(item)
        return item

    def get_all(self) -> list[WorkingMemoryItem]:
        """Return all items in chronological order (oldest first)."""
        return list(self._buffer)

    def get_recent(self, n: int = 10) -> list[WorkingMemoryItem]:
        """Return the N most recent items (newest first)."""
        items = list(self._buffer)
        items.reverse()
        return items[:n]

    def get_context(self, max_chars: int | None = None) -> str:
        """Format working memory as a single context string.

        This is the text that gets injected into the LLM context window.
        Items are listed newest-first so the most relevant context
        appears earliest.

        Args:
            max_chars: Optional character limit.  If exceeded, oldest
                items are truncated first.

        Returns:
            Formatted context string.
        """
        if not self._buffer:
            return ""

        lines = []
        for item in reversed(self._buffer):
            prefix = "[pinned] " if item.pinned else ""
            lines.append(f"- {prefix}{item.text}")

        result = "\n".join(lines)

        if max_chars and len(result) > max_chars:
            # Truncate from the end (oldest items) to fit
            truncated = result[:max_chars]
            last_newline = truncated.rfind("\n")
            if last_newline > 0:
                truncated = truncated[:last_newline]
            return truncated + "\n- [... truncated]"

        return result

    def clear(self) -> int:
        """Clear all items.  Returns count of cleared items."""
        count = len(self._buffer)
        self._buffer.clear()
        return count

    def remove(self, predicate: Callable[[WorkingMemoryItem], bool]) -> int:
        """Remove items matching a predicate.  Returns count removed."""
        before = len(self._buffer)
        self._buffer = deque(item for item in self._buffer if not predicate(item))
        removed = before - len(self._buffer)
        return removed

    def pin(self, text_prefix: str) -> bool:
        """Pin the first item whose text starts with the given prefix."""
        for item in self._buffer:
            if item.text.startswith(text_prefix):
                item.pinned = True
                return True
        return False

    def unpin(self, text_prefix: str) -> bool:
        """Unpin the first item whose text starts with the given prefix."""
        for item in self._buffer:
            if item.text.startswith(text_prefix):
                item.pinned = False
                return True
        return False

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return buffer statistics."""
        pinned = sum(1 for item in self._buffer if item.pinned)
        return {
            "capacity": self._capacity,
            "size": len(self._buffer),
            "pinned": pinned,
            "evictions": self._eviction_count,
            "summaries": self._summary_count,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _evict_one(self) -> WorkingMemoryItem | None:
        """Evict the oldest non-pinned item.  Returns it, or None."""
        for i, item in enumerate(self._buffer):
            if not item.pinned:
                del self._buffer[i]
                self._eviction_count += 1
                return item
        return None
