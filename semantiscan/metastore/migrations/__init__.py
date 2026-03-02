# semantiscan/metastore/migrations/__init__.py
"""MetaStore v2 schema migrations.

Each migration module exports:
    - ``VERSION``: Integer migration version.
    - ``DESCRIPTION``: Human-readable description.
    - ``SQLITE_UP``: DDL statements for SQLite.
    - ``POSTGRES_UP``: DDL statements for PostgreSQL.
    - ``SQLITE_DOWN``: Rollback DDL for SQLite.
    - ``POSTGRES_DOWN``: Rollback DDL for PostgreSQL.

Migrations are applied in VERSION order by the ``MetaStoreMigrator``.
"""
