# semantiscan/memory/__init__.py
"""
Cognitive Memory System — Phase 7C.

Four-tier memory architecture inspired by the CoALA framework
(Sumers et al., 2023) and validated across production systems
(MemGPT/Letta, Mem0, Zep).

Quick start::

    from semantiscan.memory import MemoryService, MemoryItem, MemoryTier

    service = MemoryService(meta_store=my_meta_store)

    # Remember something
    item = await service.add(MemoryItem(
        text="User prefers Python for data analysis",
        tier=MemoryTier.CORE,
    ))

    # Recall relevant memories
    from semantiscan.memory import MemoryQuery
    results = await service.search(MemoryQuery(text="programming preferences"))

    # Working memory (in-process, not persisted)
    service.working.add("Current task: fixing auth bug")

References:
    - Spec §79–92: Cognitive Memory System (Part VII)
    - Spec §202.2 Phase 7C: Implementation tasks
"""

from .factory import build_memory_service, build_meta_store
from .models import (
    ConsolidationResult,
    DecayUpdate,
    MemoryForgetReceipt,
    MemoryForgetRecord,
    MemoryItem,
    MemoryKind,
    MemoryLink,
    MemoryQuery,
    MemorySearchResponse,
    MemorySearchResult,
    MemorySource,
    MemoryTier,
    normalize_memory_text,
)
from .service import MemoryService
from .working import WorkingMemoryBuffer, WorkingMemoryItem

__all__ = [
    # Service
    "MemoryService",
    # Factory
    "build_memory_service",
    "build_meta_store",
    # Models
    "MemoryItem",
    "MemoryKind",
    "MemoryTier",
    "MemorySource",
    "MemoryQuery",
    "MemorySearchResult",
    "MemorySearchResponse",
    "MemoryForgetReceipt",
    "MemoryForgetRecord",
    "MemoryLink",
    "ConsolidationResult",
    "DecayUpdate",
    # Working memory
    "WorkingMemoryBuffer",
    "WorkingMemoryItem",
    # Helpers
    "normalize_memory_text",
]
