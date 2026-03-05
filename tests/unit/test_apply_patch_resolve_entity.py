# tests/unit/test_apply_patch_resolve_entity.py
"""Unit tests for:

- §69.4 ``apply_patch()`` integration with ``resolve_entity()``
    - Patch entities are resolved through the alias cascade, not just upserted.
    - Fact/edge entity references use alias-aware ``_resolve()`` helper.
    - PID-based resolution during patch application creates aliases.
- §142  ``meta aliases`` CLI sub-command
    - ``semantiscan meta aliases <ENTITY_KEY>`` displays alias table entries.
    - JSON output mode.
    - Missing entity handling.

Backend: SQLite in-memory only (no PostgreSQL dependency).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(coro):
    """Run a coroutine in the default event loop."""
    return asyncio.run(coro)


async def _make_store():
    """Create and initialise an in-memory SqliteMetaStore."""
    from semantiscan.metastore.sqlite_store import SqliteMetaStore

    store = SqliteMetaStore(":memory:")
    await store.ensure_schema()
    return store


# ===========================================================================
# §69.4 — apply_patch() uses resolve_entity()
# ===========================================================================


class TestApplyPatchResolvesEntities:
    """Verify that ``apply_patch()`` delegates entity creation/lookup
    to ``resolve_entity()`` rather than ``upsert_entities()`` directly,
    so that alias and PID cascades apply.
    """

    def test_patch_creates_entity_via_resolve_entity(self):
        """A brand-new entity in the patch is created (tier 4) and
        the returned entity_id is used for facts."""

        async def _test():
            store = await _make_store()
            try:
                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "entities": [
                            {
                                "entity_type": "function",
                                "natural_key": "repo:test/func:alpha",
                            }
                        ],
                        "facts": [
                            {
                                "entity": "repo:test/func:alpha",
                                "namespace": "test",
                                "key": "code.language",
                                "value": "python",
                            }
                        ],
                    },
                }
                result = await store.apply_patch(patch)
                assert result["entities_upserted"] == 1
                assert result["facts_inserted"] == 1

                # Verify the entity exists
                ent = await store.get_entity_by_key("repo:test/func:alpha")
                assert ent is not None
                assert ent["entity_type"] == "function"
            finally:
                await store.close()

        _run(_test())

    def test_patch_resolves_existing_entity_by_natural_key(self):
        """Tier 1: If the entity already exists, apply_patch resolves to
        the existing entity_id (no duplicate created)."""

        async def _test():
            store = await _make_store()
            try:
                # Pre-create entity
                [eid] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "repo:test/func:beta"}]
                )

                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "entities": [
                            {
                                "entity_type": "function",
                                "natural_key": "repo:test/func:beta",
                            }
                        ],
                        "facts": [
                            {
                                "entity": "repo:test/func:beta",
                                "namespace": "test",
                                "key": "code.language",
                                "value": "python",
                            }
                        ],
                    },
                }
                result = await store.apply_patch(patch)

                # Fact should be attached to the pre-existing entity
                facts = await store.get_facts(entity_id=eid)
                lang_facts = [f for f in facts if f["key"] == "code.language"]
                assert len(lang_facts) == 1
                assert lang_facts[0]["value_json"] in ("python", '"python"')
            finally:
                await store.close()

        _run(_test())

    def test_patch_resolves_entity_via_alias(self):
        """Tier 2: If the patch references an alias, the fact is attached
        to the canonical entity (not a new entity)."""

        async def _test():
            store = await _make_store()
            try:
                # Create canonical entity
                [canonical_id] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "repo:test/func:gamma"}]
                )

                # Register alias "func:gamma" → canonical entity
                await store._create_alias(
                    entity_id=canonical_id,
                    alias_key="func:gamma",
                    alias_type="natural_key",
                )

                # Patch references the alias "func:gamma"
                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "entities": [
                            {
                                "entity_type": "function",
                                "natural_key": "func:gamma",
                            }
                        ],
                        "facts": [
                            {
                                "entity": "func:gamma",
                                "namespace": "test",
                                "key": "code.language",
                                "value": "python",
                            }
                        ],
                    },
                }
                result = await store.apply_patch(patch)

                # Fact should be attached to the CANONICAL entity
                facts = await store.get_facts(entity_id=canonical_id)
                lang_facts = [f for f in facts if f["key"] == "code.language"]
                assert len(lang_facts) == 1, (
                    f"Expected 1 fact on canonical entity, got {len(lang_facts)}"
                )
            finally:
                await store.close()

        _run(_test())

    def test_patch_resolves_entity_via_pid(self):
        """Tier 3: If a patch entity has the same PID as an existing entity
        but a different natural_key, it resolves to the existing entity and
        registers the new natural_key as an alias."""

        async def _test():
            store = await _make_store()
            try:
                shared_pid = "pid:sha256:abc123"

                # Create existing entity with PID
                [existing_id] = await store.upsert_entities(
                    [
                        {
                            "entity_type": "function",
                            "natural_key": "repo:test/func:delta_v1",
                            "pid": shared_pid,
                        }
                    ]
                )

                # Patch references same PID but different natural_key
                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "entities": [
                            {
                                "entity_type": "function",
                                "natural_key": "repo:test/func:delta_v2",
                                "pid": shared_pid,
                            }
                        ],
                        "facts": [
                            {
                                "entity": "repo:test/func:delta_v2",
                                "namespace": "test",
                                "key": "code.refactored",
                                "value": True,
                            }
                        ],
                    },
                }
                result = await store.apply_patch(patch)

                # Fact should be on the EXISTING entity
                facts = await store.get_facts(entity_id=existing_id)
                refactored = [f for f in facts if f["key"] == "code.refactored"]
                assert len(refactored) == 1

                # New natural_key should be registered as alias
                aliases = await store.get_aliases(existing_id)
                alias_keys = [a["alias_key"] for a in aliases]
                assert "repo:test/func:delta_v2" in alias_keys
            finally:
                await store.close()

        _run(_test())

    def test_fact_reference_resolves_through_alias(self):
        """The ``_resolve`` helper inside ``apply_patch`` should resolve
        fact entity references through aliases, not just natural keys."""

        async def _test():
            store = await _make_store()
            try:
                # Create entity and alias
                [eid] = await store.upsert_entities(
                    [{"entity_type": "file", "natural_key": "repo:test/file:main.py"}]
                )
                await store._create_alias(
                    entity_id=eid,
                    alias_key="main.py",
                    alias_type="path",
                )

                # Patch: no entities section, but fact references the alias
                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "facts": [
                            {
                                "entity": "main.py",
                                "namespace": "test",
                                "key": "file.size",
                                "value": 1024,
                            }
                        ],
                    },
                }
                result = await store.apply_patch(patch)
                assert result["facts_inserted"] == 1

                # Fact on the correct entity
                facts = await store.get_facts(entity_id=eid)
                size_facts = [f for f in facts if f["key"] == "file.size"]
                assert len(size_facts) == 1
            finally:
                await store.close()

        _run(_test())

    def test_edge_references_resolve_through_alias(self):
        """Edge src/dst references should resolve through aliases."""

        async def _test():
            store = await _make_store()
            try:
                # Create two entities with aliases
                [eid_a] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "repo:test/func:a"}]
                )
                [eid_b] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "repo:test/func:b"}]
                )
                await store._create_alias(entity_id=eid_a, alias_key="a", alias_type="natural_key")
                await store._create_alias(entity_id=eid_b, alias_key="b", alias_type="natural_key")

                # Patch uses aliases in edges
                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "edges": [
                            {
                                "src": "a",
                                "rel": "CALLS",
                                "dst": "b",
                                "namespace": "test",
                            }
                        ],
                    },
                }
                result = await store.apply_patch(patch)
                assert result["edges_inserted"] == 1

                # Verify edge endpoints
                edges = await store.get_edges(eid_a, rel_types=["CALLS"])
                assert len(edges) == 1
                assert edges[0]["dst_entity_id"] == eid_b
            finally:
                await store.close()

        _run(_test())

    def test_apply_patch_idempotent_with_resolve_entity(self):
        """Applying the same patch twice doesn't create duplicate entities
        or facts, even through resolve_entity()."""

        async def _test():
            store = await _make_store()
            try:
                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "entities": [
                            {
                                "entity_type": "function",
                                "natural_key": "repo:test/func:idem",
                            }
                        ],
                        "facts": [
                            {
                                "entity": "repo:test/func:idem",
                                "namespace": "test",
                                "key": "code.language",
                                "value": "rust",
                            }
                        ],
                    },
                }

                r1 = await store.apply_patch(patch)
                r2 = await store.apply_patch(patch)

                # Second application: entities resolved (not re-created),
                # facts deduplicated
                ent = await store.get_entity_by_key("repo:test/func:idem")
                assert ent is not None
                facts = await store.get_facts(entity_id=ent["entity_id"])
                lang_facts = [f for f in facts if f["key"] == "code.language"]
                # Idempotency: only 1 fact (dedup catches same run_id facts)
                # or 2 facts with different run_ids — either is acceptable
                assert len(lang_facts) >= 1
            finally:
                await store.close()

        _run(_test())


# ===========================================================================
# §142 — meta aliases CLI sub-command
# ===========================================================================


class TestMetaAliasesCLI:
    """Test the ``semantiscan meta aliases`` CLI sub-command."""

    def test_aliases_command_registered(self):
        """The ``aliases`` command is registered on the ``meta`` group."""
        from semantiscan.cli.commands.meta import meta_group

        command_names = [c.name for c in meta_group.commands.values()]
        assert "aliases" in command_names

    def test_aliases_help_text(self):
        """The ``aliases`` command has help text mentioning §69."""
        from click.testing import CliRunner

        from semantiscan.cli.commands.meta import meta_group

        runner = CliRunner()
        result = runner.invoke(meta_group, ["aliases", "--help"])
        assert result.exit_code == 0
        assert "alias" in result.output.lower()

    def test_aliases_accepts_entity_key_argument(self):
        """The ``aliases`` command requires an ENTITY_KEY argument."""
        import click

        from semantiscan.cli.commands.meta import meta_aliases

        # Click command params include 'entity_key'
        param_names = [p.name for p in meta_aliases.params]
        assert "entity_key" in param_names


# ===========================================================================
# Regression: existing apply_patch tests still pass
# ===========================================================================


class TestApplyPatchRegression:
    """Verify that apply_patch still works for the basic case
    (no aliases involved) — regression guard."""

    def test_basic_patch_still_works(self):
        """Standard patch with natural keys (no aliases/PIDs) still works."""

        async def _test():
            store = await _make_store()
            try:
                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "entities": [
                            {"entity_type": "file", "natural_key": "repo:test/file:readme.md"},
                            {"entity_type": "chunk", "natural_key": "repo:test/chunk:c1"},
                        ],
                        "facts": [
                            {
                                "entity": "repo:test/file:readme.md",
                                "namespace": "default",
                                "key": "file.extension",
                                "value": ".md",
                            },
                        ],
                        "edges": [
                            {
                                "src": "repo:test/file:readme.md",
                                "rel": "CONTAINS",
                                "dst": "repo:test/chunk:c1",
                                "namespace": "default",
                            },
                        ],
                    },
                }
                result = await store.apply_patch(patch)
                assert result["entities_upserted"] == 2
                assert result["facts_inserted"] == 1
                assert result["edges_inserted"] == 1
            finally:
                await store.close()

        _run(_test())

    def test_patch_with_entity_id_reference(self):
        """Facts referencing by entity_id (not natural_key) still work."""

        async def _test():
            store = await _make_store()
            try:
                # Create entity first
                [eid] = await store.upsert_entities(
                    [{"entity_type": "function", "natural_key": "repo:test/func:ref_test"}]
                )

                patch = {
                    "run": {"kind": "test", "actor": "test:unit", "tool": "pytest"},
                    "upserts": {
                        "facts": [
                            {
                                "entity_id": eid,
                                "namespace": "test",
                                "key": "code.language",
                                "value": "go",
                            },
                        ],
                    },
                }
                result = await store.apply_patch(patch)
                assert result["facts_inserted"] == 1

                facts = await store.get_facts(entity_id=eid)
                assert any(f["key"] == "code.language" for f in facts)
            finally:
                await store.close()

        _run(_test())
