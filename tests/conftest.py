# tests/conftest.py
"""
Root conftest — shared fixtures and marker-based auto-skip logic.

Markers:
    requires_chromadb: Auto-skip when ``chromadb`` is not importable.
    requires_postgres: Auto-skip when PostgreSQL is not reachable.
    requires_pgvector: Auto-skip when pgvector extension is not reachable.
"""

from __future__ import annotations

import pytest


def _can_import(module_name: str) -> bool:
    """Return True if *module_name* can be imported."""
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


# ── Auto-skip logic for optional-dependency markers ──────────────────

_CHROMADB_AVAILABLE = _can_import("chromadb")


def pytest_collection_modifyitems(config, items):  # noqa: ARG001
    """Auto-skip tests bearing optional-dependency markers."""
    skip_chromadb = pytest.mark.skip(reason="chromadb not installed")
    for item in items:
        if "requires_chromadb" in item.keywords and not _CHROMADB_AVAILABLE:
            item.add_marker(skip_chromadb)
