# semantiscan/retrieval/contextual.py

"""
Contextual Retrieval — re-export from canonical location.

The contextual chunk enrichment implementation lives in
:mod:`~semantiscan.chunking.contextual` because enrichment occurs
at chunk/ingest time, not retrieval time.  This module re-exports
the public API for spec alignment (§58) and convenience.

Reference: https://www.anthropic.com/news/contextual-retrieval
"""

from __future__ import annotations

from semantiscan.chunking.contextual import enrich_chunks_with_context

__all__ = ["enrich_chunks_with_context"]
