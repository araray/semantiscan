# tests/unit/test_graph/test_factory.py
"""
Unit tests for GraphStoreFactory.

Covers:
    - graph.enabled=false → returns None
    - graph.backend=metadata_store → MetaStoreGraphAdapter
    - graph.backend=arangodb → ImportError (Phase 9B stub)
    - Unknown backend → fallback to metadata_store
    - Missing meta_store → ValueError
"""

import pytest

from semantiscan.graph.factory import GraphStoreFactory
from semantiscan.graph.metastore_adapter import MetaStoreGraphAdapter


# Minimal mock —  same as in adapter tests
class _MockMetaStore:
    async def traverse(self, *a, **kw):
        return []

    async def get_entity(self, eid):
        return None

    async def get_resolved_facts(self, eids, **kw):
        return {}

    async def apply_patch(self, patch, **kw):
        return {}

    async def get_stats(self):
        return {"entity_count": 0, "edge_count": 0, "entity_types": {}, "edge_types": {}}

    async def health(self):
        return {"status": "healthy", "backend": "mock"}

    async def close(self):
        pass


class TestGraphDisabled:
    """Graph disabled returns None."""

    def test_disabled_returns_none(self):
        result = GraphStoreFactory.create(
            config={"graph": {"enabled": False}},
            meta_store=_MockMetaStore(),
        )
        assert result is None

    def test_missing_graph_key_returns_none(self):
        """No graph section = disabled by default."""
        result = GraphStoreFactory.create(config={}, meta_store=_MockMetaStore())
        assert result is None


class TestMetaStoreBackend:
    """graph.backend=metadata_store creates MetaStoreGraphAdapter."""

    def test_creates_adapter(self):
        result = GraphStoreFactory.create(
            config={"graph": {"enabled": True, "backend": "metadata_store"}},
            meta_store=_MockMetaStore(),
        )
        assert isinstance(result, MetaStoreGraphAdapter)

    def test_default_backend_is_metadata_store(self):
        """Enabled but no explicit backend → metadata_store."""
        result = GraphStoreFactory.create(
            config={"graph": {"enabled": True}},
            meta_store=_MockMetaStore(),
        )
        assert isinstance(result, MetaStoreGraphAdapter)

    def test_missing_meta_store_raises(self):
        with pytest.raises(ValueError, match="MetaStoreProtocol"):
            GraphStoreFactory.create(
                config={"graph": {"enabled": True, "backend": "metadata_store"}},
                meta_store=None,
            )


class TestArangoDBBackend:
    """graph.backend=arangodb creates ArangoDBAdapter (Phase 9B)."""

    def test_arangodb_missing_url_raises_value_error(self):
        """Missing arangodb_url raises ValueError."""
        with pytest.raises(ValueError, match="arangodb_url"):
            GraphStoreFactory.create(
                config={
                    "graph": {
                        "enabled": True,
                        "backend": "arangodb",
                    }
                },
            )

    def test_arangodb_creates_adapter(self, monkeypatch):
        """With mocked arango and URL, creates ArangoDBAdapter."""
        import sys

        # Inject mock arango module
        mock_arango = type(sys)("arango")
        mock_arango.ArangoClient = lambda hosts: None
        monkeypatch.setitem(sys.modules, "arango", mock_arango)

        # Reset lazy import cache
        import semantiscan.adapters.arangodb_adapter as adapter_mod

        monkeypatch.setattr(adapter_mod, "_arango", None)

        from semantiscan.adapters.arangodb_adapter import ArangoDBAdapter

        result = GraphStoreFactory.create(
            config={
                "graph": {
                    "enabled": True,
                    "backend": "arangodb",
                    "arangodb_url": "http://localhost:8529",
                    "arangodb_database": "test_db",
                }
            },
        )
        assert isinstance(result, ArangoDBAdapter)

    def test_arangodb_import_error_when_not_installed(self, monkeypatch):
        """Raises ImportError when python-arango is not installed."""
        import sys

        # Setting sys.modules["arango"] = None blocks reimport from
        # site-packages when python-arango is installed.
        monkeypatch.setitem(sys.modules, "arango", None)

        import semantiscan.adapters.arangodb_adapter as adapter_mod

        monkeypatch.setattr(adapter_mod, "_arango", None)

        with pytest.raises(ImportError, match="python-arango"):
            GraphStoreFactory.create(
                config={
                    "graph": {
                        "enabled": True,
                        "backend": "arangodb",
                        "arangodb_url": "http://localhost:8529",
                    }
                },
            )


class TestUnknownBackend:
    """Unknown backend falls back to metadata_store with warning."""

    def test_unknown_backend_fallback(self):
        result = GraphStoreFactory.create(
            config={"graph": {"enabled": True, "backend": "neo4j"}},
            meta_store=_MockMetaStore(),
        )
        assert isinstance(result, MetaStoreGraphAdapter)
