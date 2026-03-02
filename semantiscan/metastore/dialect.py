# semantiscan/metastore/dialect.py
"""
SQL dialect abstraction for MetaStore v2.

Encapsulates the differences between SQLite and PostgreSQL so that
both drivers can share as much logic as possible.  The dialect handles:

    - Placeholder syntax: ``?`` (SQLite) vs ``$1``, ``$2``, ... (PostgreSQL)
    - Type mappings: ``TEXT`` vs ``JSONB``, ``INTEGER`` vs ``BOOLEAN``, etc.
    - Timestamp handling: ISO 8601 text (SQLite) vs ``TIMESTAMPTZ`` (PG)
    - Boolean representation: ``0``/``1`` (SQLite) vs ``TRUE``/``FALSE`` (PG)
    - Auto-increment: ``AUTOINCREMENT`` vs ``BIGSERIAL``

References:
    - Spec §55.3: Type Mappings
    - Spec §67.4: Migration Runner dialect support
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class SqlDialect(str, Enum):
    """Supported SQL dialects."""

    SQLITE = "sqlite"
    POSTGRES = "postgres"


def placeholder(dialect: SqlDialect, index: int) -> str:
    """Return the positional placeholder for the given dialect.

    Args:
        dialect: The SQL dialect.
        index: 1-based parameter index.

    Returns:
        ``"?"`` for SQLite, ``"$N"`` for PostgreSQL.

    Examples:
        >>> placeholder(SqlDialect.SQLITE, 1)
        '?'
        >>> placeholder(SqlDialect.POSTGRES, 3)
        '$3'
    """
    if dialect == SqlDialect.SQLITE:
        return "?"
    return f"${index}"


def placeholders(dialect: SqlDialect, count: int, start: int = 1) -> str:
    """Return a comma-separated string of N placeholders.

    Args:
        dialect: The SQL dialect.
        count: Number of placeholders.
        start: Starting index (for PostgreSQL $N numbering).

    Returns:
        Comma-separated placeholder string.

    Examples:
        >>> placeholders(SqlDialect.SQLITE, 3)
        '?, ?, ?'
        >>> placeholders(SqlDialect.POSTGRES, 3, start=4)
        '$4, $5, $6'
    """
    return ", ".join(placeholder(dialect, start + i) for i in range(count))


def encode_json(value: Any, dialect: SqlDialect) -> str:
    """Encode a Python value as JSON for storage.

    Both backends store JSON as strings, but PostgreSQL will cast
    to JSONB on insertion.  This function produces the JSON text.

    Args:
        value: Any JSON-serializable Python object.
        dialect: SQL dialect (unused currently, both use json.dumps).

    Returns:
        JSON string.
    """
    if isinstance(value, str):
        # Already a JSON string? Try to detect.
        try:
            json.loads(value)
            return value
        except (json.JSONDecodeError, TypeError):
            pass
    return json.dumps(value, default=str)


def decode_json(raw: Any) -> Any:
    """Decode a JSON string from the database back to Python.

    Handles both string (SQLite) and already-decoded dict/list (PG JSONB).

    Args:
        raw: Database value — either a JSON string or already-decoded value.

    Returns:
        Decoded Python object.
    """
    if raw is None:
        return None
    if isinstance(raw, (dict, list, int, float, bool)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw
    return raw


def encode_bool(value: bool, dialect: SqlDialect) -> Any:
    """Encode a boolean for the given dialect.

    Args:
        value: Python boolean.
        dialect: SQL dialect.

    Returns:
        ``1``/``0`` for SQLite, ``True``/``False`` for PostgreSQL.
    """
    if dialect == SqlDialect.SQLITE:
        return 1 if value else 0
    return value


def decode_bool(raw: Any) -> bool:
    """Decode a boolean from the database.

    Handles SQLite's ``0``/``1`` and PostgreSQL's native booleans.

    Args:
        raw: Database value.

    Returns:
        Python boolean.
    """
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw != 0
    return bool(raw)


def encode_timestamp(value: str | datetime | None) -> str | None:
    """Normalize a timestamp to ISO 8601 UTC string.

    Args:
        value: ISO string, datetime, or None.

    Returns:
        ISO 8601 string or None.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def current_timestamp_sql(dialect: SqlDialect) -> str:
    """Return the SQL expression for current UTC timestamp.

    Args:
        dialect: SQL dialect.

    Returns:
        SQL expression string.
    """
    if dialect == SqlDialect.SQLITE:
        return "datetime('now')"
    return "NOW()"
