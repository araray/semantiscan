# semantiscan/mcp_server/pagination.py
"""
Cursor-based pagination for large result sets (spec §129).

Encodes offset into a base64 cursor for stateless paging.
"""

from __future__ import annotations

import base64
import json
from typing import Any, TypeVar

T = TypeVar("T")


def encode_cursor(offset: int) -> str:
    """Encode an offset into a base64 pagination cursor."""
    payload = json.dumps({"o": offset}).encode()
    return base64.urlsafe_b64encode(payload).decode()


def decode_cursor(cursor: str) -> int:
    """Decode a pagination cursor back to an offset.

    Returns 0 for invalid or missing cursors.
    """
    try:
        payload = base64.urlsafe_b64decode(cursor.encode())
        data = json.loads(payload)
        return int(data.get("o", 0))
    except Exception:
        return 0


def paginate(
    items: list[T],
    page_size: int = 20,
    cursor: str | None = None,
) -> dict[str, Any]:
    """Apply cursor-based pagination to a list of items.

    Args:
        items: Full result list.
        page_size: Items per page.
        cursor: Optional cursor from a previous page.

    Returns:
        Dict with ``items``, ``next_cursor`` (or None), and ``total``.
    """
    offset = decode_cursor(cursor) if cursor else 0
    page = items[offset : offset + page_size]
    has_more = (offset + page_size) < len(items)
    return {
        "items": page,
        "next_cursor": encode_cursor(offset + page_size) if has_more else None,
        "total": len(items),
    }
