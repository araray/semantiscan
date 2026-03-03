# semantiscan/graph/uri.py
"""
Entity URI builder and parser for the unified entity model.

Provides a hierarchical, human-readable addressing scheme for entities
in the knowledge graph.  URIs follow the pattern::

    memory://{domain}/{type}/{identifier}

Domains:
    - ``code``    — code artifacts (functions, classes, modules, files)
    - ``knowledge`` — concepts, facts, relationships
    - ``memory``  — cognitive memory items (episodic, semantic, …)
    - ``system``  — internal system entities (communities, sync markers)

Examples::

    memory://code/function/myrepo/src/auth.py/login
    memory://code/file/myrepo/src/auth.py
    memory://knowledge/concept/authentication
    memory://memory/episodic/conv_abc123/turn_5
    memory://system/community/cluster_42

Design Principles:
    - Human-readable: URIs should be meaningful without a lookup table.
    - Round-trippable: ``parse_entity_uri(build_entity_uri(...))`` is
      identity on the parsed components.
    - Deterministic: Same inputs produce the same URI.
    - Path-safe: No whitespace or control characters in components.

References:
    - Spec §95.3: URI-Based Entity Addressing
    - Spec V-VIII-16, V-VIII-17, V-VIII-18: Validation checklist
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# URI scheme prefix
URI_SCHEME = "memory://"

# Valid domains
VALID_DOMAINS = frozenset({"code", "knowledge", "memory", "system"})

# Entity type → domain mapping (canonical)
_TYPE_TO_DOMAIN: dict[str, str] = {
    # Code domain
    "function": "code",
    "class": "code",
    "method": "code",
    "file": "code",
    "module": "code",
    "repo": "code",
    "commit": "code",
    "chunk": "code",
    "symbol": "code",
    # Knowledge domain
    "concept": "knowledge",
    "conversation": "knowledge",
    # Memory domain
    "memory_item": "memory",
    "episodic": "memory",
    # System domain
    "community": "system",
}

# Pattern for validating URI path segments: no whitespace, no control chars
_SEGMENT_RE = re.compile(r"^[^\s\x00-\x1f]+$")


@dataclass(frozen=True)
class ParsedEntityURI:
    """Result of parsing a memory:// URI.

    Attributes:
        domain:      Top-level domain (code, knowledge, memory, system).
        entity_type: Entity type within the domain.
        identifier:  The path-style identifier (may contain ``/``).
        raw_uri:     The original URI string.
    """

    domain: str
    entity_type: str
    identifier: str
    raw_uri: str


def build_entity_uri(
    entity_type: str,
    identifier: str,
    *,
    domain: str | None = None,
) -> str:
    """Build a ``memory://`` URI for an entity.

    Args:
        entity_type: The entity type (e.g., ``"function"``, ``"concept"``).
        identifier:  The unique identifier path (e.g., ``"myrepo/src/auth.py/login"``).
        domain:      Optional domain override.  If not provided, the domain
                     is inferred from ``entity_type`` using the canonical
                     type→domain mapping.  Unknown types default to ``"code"``.

    Returns:
        A ``memory://`` URI string.

    Raises:
        ValueError: If ``entity_type`` or ``identifier`` is empty, or if
                    ``domain`` is not a valid domain.

    Examples:
        >>> build_entity_uri("function", "myrepo/src/auth.py/login")
        'memory://code/function/myrepo/src/auth.py/login'
        >>> build_entity_uri("concept", "authentication")
        'memory://knowledge/concept/authentication'
        >>> build_entity_uri("custom_type", "foo", domain="system")
        'memory://system/custom_type/foo'
    """
    if not entity_type:
        raise ValueError("entity_type must not be empty")
    if not identifier:
        raise ValueError("identifier must not be empty")

    # Resolve domain
    if domain is None:
        domain = _TYPE_TO_DOMAIN.get(entity_type, "code")
    elif domain not in VALID_DOMAINS:
        raise ValueError(f"Invalid domain '{domain}'. Valid domains: {sorted(VALID_DOMAINS)}")

    # Validate segments
    for part_name, part_value in [
        ("entity_type", entity_type),
        ("identifier", identifier),
    ]:
        if not _SEGMENT_RE.match(part_value):
            raise ValueError(
                f"{part_name} contains invalid characters "
                f"(whitespace or control chars): {part_value!r}"
            )

    # Strip leading/trailing slashes from identifier to normalize
    identifier = identifier.strip("/")

    return f"{URI_SCHEME}{domain}/{entity_type}/{identifier}"


def parse_entity_uri(uri: str) -> ParsedEntityURI:
    """Parse a ``memory://`` URI into its components.

    Args:
        uri: A URI string starting with ``memory://``.

    Returns:
        A :class:`ParsedEntityURI` with domain, entity_type, and identifier.

    Raises:
        ValueError: If the URI is malformed (wrong scheme, missing components,
                    invalid domain).

    Examples:
        >>> result = parse_entity_uri("memory://code/function/myrepo/src/auth.py/login")
        >>> result.domain
        'code'
        >>> result.entity_type
        'function'
        >>> result.identifier
        'myrepo/src/auth.py/login'
    """
    if not isinstance(uri, str):
        raise ValueError(f"URI must be a string, got {type(uri).__name__}")

    if not uri.startswith(URI_SCHEME):
        raise ValueError(f"URI must start with '{URI_SCHEME}', got: {uri!r}")

    # Strip scheme
    path = uri[len(URI_SCHEME) :]

    # Must have at least domain/type/identifier (3 parts)
    parts = path.split("/", 2)  # Split into max 3 parts
    if len(parts) < 3 or not all(parts):
        raise ValueError(
            f"URI must have format '{URI_SCHEME}{{domain}}/{{type}}/{{identifier}}', got: {uri!r}"
        )

    domain, entity_type, identifier = parts

    if domain not in VALID_DOMAINS:
        raise ValueError(
            f"Invalid domain '{domain}' in URI. Valid domains: {sorted(VALID_DOMAINS)}"
        )

    return ParsedEntityURI(
        domain=domain,
        entity_type=entity_type,
        identifier=identifier,
        raw_uri=uri,
    )


def entity_uri_from_natural_key(
    natural_key: str,
    entity_type: str,
) -> str:
    """Convenience: build a URI from a MetaStore natural_key.

    The natural_key typically already encodes the path hierarchy
    (e.g., ``repo:myrepo/file:auth.py/fn:login``).  This function
    uses it directly as the identifier.

    Args:
        natural_key: The natural_key from MetaStore.
        entity_type: The entity type.

    Returns:
        A ``memory://`` URI string.
    """
    return build_entity_uri(entity_type, natural_key)
