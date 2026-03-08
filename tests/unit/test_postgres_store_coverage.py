# tests/unit/test_postgres_store_coverage.py
"""Coverage tests for metastore/postgres_store.py.

Target: 12.7% → ~30% coverage.
Only tests init and basic attribute access (asyncpg required).
"""

import pytest

asyncpg = pytest.importorskip("asyncpg")


class TestPostgresStoreImport:
    """Import and init coverage."""

    def test_import(self):
        from semantiscan.metastore.postgres_store import PostgresMetaStore

        assert PostgresMetaStore is not None

    def test_class_has_expected_methods(self):
        from semantiscan.metastore.postgres_store import PostgresMetaStore

        expected = [
            "ensure_schema",
            "close",
            "begin_run",
            "finish_run",
            "upsert_entities",
            "get_entity",
            "get_entity_by_key",
            "search_entities",
            "put_facts",
            "get_facts",
            "get_resolved_facts",
            "put_edges",
            "get_edges",
            "traverse",
            "put_chunks",
            "apply_patch",
            "export_patch",
            "emit_event",
        ]
        for method in expected:
            assert hasattr(PostgresMetaStore, method), f"Missing method: {method}"

    def test_instantiation(self):
        from semantiscan.metastore.postgres_store import PostgresMetaStore

        store = PostgresMetaStore(dsn="postgresql://test:test@localhost:5432/test_db")
        assert store._dsn == "postgresql://test:test@localhost:5432/test_db"
        assert store._pool is None

    def test_instantiation_pool_settings(self):
        from semantiscan.metastore.postgres_store import PostgresMetaStore

        store = PostgresMetaStore(
            dsn="postgresql://test@localhost/test",
            pool_min=5,
            pool_max=20,
        )
        assert store._pool_min == 5
        assert store._pool_max == 20

    def test_dialect(self):
        from semantiscan.metastore.dialect import SqlDialect
        from semantiscan.metastore.postgres_store import PostgresMetaStore

        store = PostgresMetaStore(dsn="postgresql://test@localhost/test")
        assert store._dialect == SqlDialect.POSTGRES


class TestPostgresStoreProtocol:
    """Check structural protocol compliance."""

    def test_satisfies_protocol(self):
        from semantiscan.metastore.postgres_store import PostgresMetaStore
        from semantiscan.metastore.protocol import MetaStoreProtocol

        # Check the class has all protocol methods
        protocol_methods = [m for m in dir(MetaStoreProtocol) if not m.startswith("_")]
        for method in protocol_methods:
            assert hasattr(PostgresMetaStore, method), (
                f"PostgresMetaStore missing protocol method: {method}"
            )
