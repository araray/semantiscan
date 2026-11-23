# tests/unit/test_memory_cli.py
"""
Unit tests for the ``memory`` CLI command group (spec §141).

Tests verify:
- Command group structure and registration
- ``memory add`` creates items via MemoryService
- ``memory search`` delegates to MemoryService.search()
- ``memory show`` retrieves and displays single items
- ``memory tag`` adds/removes tags
- ``memory link`` creates typed edges
- ``memory forget`` tombstones with confirmation
- ``memory export`` outputs JSONL
- ``memory import`` reads JSONL and creates items
- ``memory stats`` and ``memory health`` report status
- JSON output mode for all commands

Spec references:
    V-XI-09 through V-XI-20
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from semantiscan.cli.commands.memory import memory_group
from semantiscan.memory import (
    MemoryItem,
    MemorySearchResponse,
    MemorySearchResult,
    build_memory_service,
)

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeMetaStore:
    """Minimal MetaStore fake for CLI tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._entities: dict[str, dict] = {}
        self._facts: dict[str, list[dict]] = {}

    async def ensure_schema(self) -> None:
        pass

    async def begin_run(self, kind: str = "", actor: str = "") -> str:
        self.calls.append(("begin_run", {"kind": kind, "actor": actor}))
        return "run-001"

    async def finish_run(self, run_id: str, notes: str | None = None) -> None:
        self.calls.append(("finish_run", run_id))

    async def upsert_entities(self, entities: list[dict]) -> list[str]:
        ids = []
        for e in entities:
            eid = e.get("entity_id", "e-001")
            self._entities[eid] = e
            ids.append(eid)
        return ids

    async def get_entity(self, entity_id: str) -> dict | None:
        return self._entities.get(entity_id)

    async def get_entity_by_key(self, natural_key: str) -> dict | None:
        for e in self._entities.values():
            if e.get("natural_key") == natural_key:
                return e
        return None

    async def search_entities(self, **kw: Any) -> list[dict]:
        return list(self._entities.values())

    async def put_facts(self, facts: list[dict], run_id: str, mode: str = "append") -> None:
        for f in facts:
            eid = f.get("entity_id", "?")
            self._facts.setdefault(eid, []).append(f)
        self.calls.append(("put_facts", {"facts": facts, "run_id": run_id, "mode": mode}))

    async def get_facts(self, entity_id: str, **kw: Any) -> list[dict]:
        return self._facts.get(entity_id, [])

    async def get_resolved_facts(self, **kw: Any) -> list[dict]:
        entity_id = kw.get("entity_id", "")
        return self._facts.get(entity_id, [])

    async def put_edges(self, edges: list[dict], run_id: str) -> list[str]:
        return ["edge-001"]

    async def get_edges(self, **kw: Any) -> list[dict]:
        return []

    async def apply_patch(self, patch: dict, **kw: Any) -> str:
        self.calls.append(("apply_patch", patch))
        # Create entities from patch
        for e in patch.get("entities", []):
            eid = e.get("entity_id", "e-001")
            self._entities[eid] = e
        return "run-001"

    async def export_patch(self, run_id: str) -> dict:
        return {"entities": [], "facts": [], "edges": []}

    async def emit_event(self, event_type: str, payload: dict, run_id: str = "") -> None:
        pass

    async def get_events(self, **kw: Any) -> list[dict]:
        return []

    async def get_stats(self) -> dict:
        return {"entities": len(self._entities), "facts": sum(len(v) for v in self._facts.values())}

    async def health(self) -> dict:
        return {"status": "ok"}

    async def close(self) -> None:
        pass


class FakeMemoryItem:
    """Fake MemoryItem returned by MemoryService."""

    def __init__(self, **kw: Any) -> None:
        self.entity_id = kw.get("entity_id", "mem-001")
        self.text = kw.get("text", "test memory")
        self.kind = MagicMock(value=kw.get("kind", "semantic"))
        self.tier = MagicMock(value=kw.get("tier", "semantic"))
        self.source = MagicMock(value=kw.get("source", "human"))
        self.importance = kw.get("importance", 0.5)
        self.tags = kw.get("tags", [])
        self.workspace_id = kw.get("workspace_id", "default")


class FakeMemoryService:
    """Fake MemoryService that records calls."""

    def __init__(self, meta_store: FakeMetaStore | None = None) -> None:
        self._meta_store = meta_store or FakeMetaStore()
        self.calls: list[tuple[str, Any]] = []
        self._items: dict[str, FakeMemoryItem] = {}

    async def add(self, item: Any) -> Any:
        self.calls.append(("add", item))
        item.entity_id = f"mem-{len(self._items) + 1:03d}"
        self._items[item.entity_id] = item
        return item

    async def search(self, query: Any) -> MemorySearchResponse:
        self.calls.append(("search", query))
        return MemorySearchResponse(
            query=query,
            results=[
                MemorySearchResult(
                    item=MemoryItem(entity_id="mem-001", text="test memory content", tags=["test"]),
                    score=0.92,
                )
            ],
        )

    async def close(self) -> None:
        await self._meta_store.close()

    async def preview_search(self, query: Any) -> MemorySearchResponse:
        return await self.search(query)

    async def get(self, entity_id: str) -> FakeMemoryItem | None:
        if entity_id in self._items:
            return self._items[entity_id]
        # Return a default item for tests
        if entity_id.startswith("mem-"):
            return FakeMemoryItem(
                entity_id=entity_id,
                text="Test memory content",
                tags=["existing_tag"],
            )
        return None

    async def link(self, link: Any) -> str:
        self.calls.append(("link", link))
        return "edge-001"

    async def forget(self, entity_id: str, hard: bool = False) -> bool:
        self.calls.append(("forget", entity_id))
        return True

    async def health_check(self) -> dict:
        return {"status": "ok", "total_items": 42, "working_memory": 3}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def fake_svc() -> FakeMemoryService:
    return FakeMemoryService()


@pytest.fixture
def _patch_svc(fake_svc: FakeMemoryService):
    """Patch _get_memory_service to return our fake."""
    import semantiscan.cli.commands.memory as mem_mod

    original = mem_mod._get_memory_service

    async def _mock_get_svc(ctx):
        return fake_svc

    mem_mod._get_memory_service = _mock_get_svc
    yield
    mem_mod._get_memory_service = original


# ===========================================================================
# Command structure tests
# ===========================================================================


class TestCommandStructure:
    """Verify the command group structure matches spec §141."""

    def test_memory_group_has_expected_commands(self) -> None:
        """V-XI-09: memory group has all subcommands."""
        names = {c.name for c in memory_group.commands.values()}
        expected = {
            "add",
            "search",
            "show",
            "tag",
            "link",
            "forget",
            "export",
            "import",
            "stats",
            "health",
        }
        assert expected.issubset(names), f"Missing: {expected - names}"

    def test_memory_group_help(self, runner: CliRunner) -> None:
        result = runner.invoke(memory_group, ["--help"])
        assert result.exit_code == 0
        assert "memory" in result.output.lower()


# ===========================================================================
# memory add tests
# ===========================================================================


class TestMemoryAdd:
    """V-XI-09: memory add creates a retrievable item."""

    @pytest.mark.usefixtures("_patch_svc")
    def test_add_basic(self, runner: CliRunner, fake_svc: FakeMemoryService) -> None:
        result = runner.invoke(
            memory_group,
            [
                "add",
                "--text",
                "OAuth2 tokens expire after 1 hour",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Memory created" in result.output
        assert len(fake_svc.calls) >= 1
        assert fake_svc.calls[0][0] == "add"

    @pytest.mark.usefixtures("_patch_svc")
    def test_add_with_options(self, runner: CliRunner, fake_svc: FakeMemoryService) -> None:
        result = runner.invoke(
            memory_group,
            [
                "add",
                "--text",
                "test",
                "--kind",
                "core",
                "--tags",
                "auth,sec",
                "--importance",
                "0.9",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "core" in result.output.lower() or "Memory created" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_add_json_output(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "add",
                "--text",
                "test",
                "--json",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "entity_id" in data

    @pytest.mark.usefixtures("_patch_svc")
    def test_add_with_link(self, runner: CliRunner, fake_svc: FakeMemoryService) -> None:
        result = runner.invoke(
            memory_group,
            [
                "add",
                "--text",
                "test",
                "--link-to",
                "e-target",
                "--link-rel",
                "SUPPORTS",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Linked" in result.output
        # Verify link was created
        link_calls = [c for c in fake_svc.calls if c[0] == "link"]
        assert len(link_calls) == 1


# ===========================================================================
# memory search tests
# ===========================================================================


class TestMemorySearch:
    """V-XI-10: memory search returns results with scores."""

    @pytest.mark.usefixtures("_patch_svc")
    def test_search_basic(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "search",
                "language preference",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Found" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_search_json(self, runner: CliRunner) -> None:
        """V-XI-11: JSON output is valid."""
        result = runner.invoke(
            memory_group,
            [
                "search",
                "test",
                "--json",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "total" in data
        assert "results" in data
        assert data["total"] > 0

    def test_search_real_sqlite_memory(self, runner, tmp_path):
        config = {"metastore": {"backend": "sqlite", "sqlite_path": str(tmp_path / "memories.db")}}

        async def remember():
            service = await build_memory_service(config)
            try:
                return await service.add(MemoryItem(text="SQLite backups use the local disk.", tags=["backup"]))
            finally:
                await service.close()

        saved = asyncio.run(remember())
        ctx = SimpleNamespace(raw_config=config)
        table = runner.invoke(memory_group, ["search", "SQLite backups"], obj=ctx)
        assert table.exit_code == 0, table.exception
        assert saved.entity_id in table.output and "SQLite backups use the local disk." in table.output

        result = runner.invoke(memory_group, ["search", "SQLite backups", "--json"], obj=ctx)
        assert result.exit_code == 0, result.exception
        report = json.loads(result.output)
        assert report["total"] == 1
        assert report["strategy"] == "metastore" and report["relevance_source"] == "lexical"
        assert report["results"][0]["entity_id"] == saved.entity_id

        exported = runner.invoke(memory_group, ["export"], obj=ctx)
        assert exported.exit_code == 0, exported.exception
        assert json.loads(exported.output)["entity_id"] == saved.entity_id


# ===========================================================================
# memory show tests
# ===========================================================================


class TestMemoryShow:
    """V-XI-12: memory show displays full entity details."""

    @pytest.mark.usefixtures("_patch_svc")
    def test_show_basic(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "show",
                "mem-001",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "mem-001" in result.output
        assert "Content" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_show_json(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "show",
                "mem-001",
                "--json",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["entity_id"] == "mem-001"

    @pytest.mark.usefixtures("_patch_svc")
    def test_show_not_found(self, runner: CliRunner, fake_svc: FakeMemoryService) -> None:
        # Override get to return None
        orig_get = fake_svc.get

        async def _none_get(eid):
            return None

        fake_svc.get = _none_get
        result = runner.invoke(
            memory_group,
            [
                "show",
                "nonexistent",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code != 0
        fake_svc.get = orig_get


# ===========================================================================
# memory tag tests
# ===========================================================================


class TestMemoryTag:
    """V-XI-13/14: tag add/remove operations."""

    @pytest.mark.usefixtures("_patch_svc")
    def test_tag_add(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "tag",
                "mem-001",
                "+security",
                "+auth",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Tags updated" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_tag_remove(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "tag",
                "mem-001",
                "-existing_tag",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Tags updated" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_tag_mixed(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "tag",
                "mem-001",
                "+urgent",
                "-existing_tag",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0


# ===========================================================================
# memory link tests
# ===========================================================================


class TestMemoryLink:
    """V-XI-15: memory link creates a traversable edge."""

    @pytest.mark.usefixtures("_patch_svc")
    def test_link_basic(self, runner: CliRunner, fake_svc: FakeMemoryService) -> None:
        result = runner.invoke(
            memory_group,
            [
                "link",
                "mem-001",
                "--rel",
                "SUPPORTS",
                "--to",
                "mem-002",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Link created" in result.output
        link_calls = [c for c in fake_svc.calls if c[0] == "link"]
        assert len(link_calls) == 1

    @pytest.mark.usefixtures("_patch_svc")
    def test_link_json(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "link",
                "mem-001",
                "--rel",
                "CONTRADICTS",
                "--to",
                "mem-002",
                "--confidence",
                "0.8",
                "--json",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["rel_type"] == "CONTRADICTS"
        assert data["confidence"] == 0.8


# ===========================================================================
# memory forget tests
# ===========================================================================


class TestMemoryForget:
    """V-XI-16/17: forget tombstones with optional confirmation."""

    @pytest.mark.usefixtures("_patch_svc")
    def test_forget_with_yes(self, runner: CliRunner, fake_svc: FakeMemoryService) -> None:
        result = runner.invoke(
            memory_group,
            [
                "forget",
                "mem-001",
                "--yes",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "forgotten" in result.output.lower()
        forget_calls = [c for c in fake_svc.calls if c[0] == "forget"]
        assert len(forget_calls) == 1

    @pytest.mark.usefixtures("_patch_svc")
    def test_forget_prompts_confirmation(self, runner: CliRunner) -> None:
        """V-XI-17: Without --yes, prompts for confirmation."""
        result = runner.invoke(
            memory_group,
            [
                "forget",
                "mem-001",
            ],
            input="n\n",
            obj=MagicMock(),
        )
        assert "Cancelled" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_forget_with_reason(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "forget",
                "mem-001",
                "--yes",
                "--reason",
                "Superseded by updated policy",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Reason" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_forget_json(self, runner: CliRunner) -> None:
        result = runner.invoke(
            memory_group,
            [
                "forget",
                "mem-001",
                "--yes",
                "--json",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["tombstoned"] is True


# ===========================================================================
# memory export/import tests
# ===========================================================================


class TestMemoryExportImport:
    """V-XI-18/19/20: export/import round-trip."""

    @pytest.mark.usefixtures("_patch_svc")
    def test_export_jsonl(self, runner: CliRunner) -> None:
        """V-XI-18: export produces JSONL."""
        result = runner.invoke(
            memory_group,
            [
                "export",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        # Each line should be valid JSON
        for line in result.output.strip().split("\n"):
            if line:
                data = json.loads(line)
                assert "entity_id" in data

    @pytest.mark.usefixtures("_patch_svc")
    def test_import_dry_run(self, runner: CliRunner, tmp_path) -> None:
        """V-XI-20: dry-run validates without writing."""
        f = tmp_path / "memories.jsonl"
        f.write_text(
            json.dumps({"text": "Test memory 1", "kind": "core"})
            + "\n"
            + json.dumps({"text": "Test memory 2"})
            + "\n"
        )
        result = runner.invoke(
            memory_group,
            [
                "import",
                str(f),
                "--dry-run",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "2 valid items" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_import_executes(
        self, runner: CliRunner, tmp_path, fake_svc: FakeMemoryService
    ) -> None:
        """V-XI-19: import creates items."""
        f = tmp_path / "memories.jsonl"
        f.write_text(json.dumps({"text": "Imported memory"}) + "\n")
        result = runner.invoke(
            memory_group,
            [
                "import",
                str(f),
                "--yes",
            ],
            obj=MagicMock(),
        )
        assert result.exit_code == 0
        assert "Imported 1" in result.output
        add_calls = [c for c in fake_svc.calls if c[0] == "add"]
        assert len(add_calls) == 1


# ===========================================================================
# memory stats / health tests
# ===========================================================================


class TestMemoryStatsHealth:
    @pytest.mark.usefixtures("_patch_svc")
    def test_stats(self, runner: CliRunner) -> None:
        result = runner.invoke(memory_group, ["stats"], obj=MagicMock())
        assert result.exit_code == 0
        assert "Statistics" in result.output

    @pytest.mark.usefixtures("_patch_svc")
    def test_stats_json(self, runner: CliRunner) -> None:
        result = runner.invoke(memory_group, ["stats", "--json"], obj=MagicMock())
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "status" in data

    @pytest.mark.usefixtures("_patch_svc")
    def test_health(self, runner: CliRunner) -> None:
        result = runner.invoke(memory_group, ["health"], obj=MagicMock())
        assert result.exit_code == 0
        assert "health" in result.output.lower()

    @pytest.mark.usefixtures("_patch_svc")
    def test_health_json(self, runner: CliRunner) -> None:
        result = runner.invoke(memory_group, ["health", "--json"], obj=MagicMock())
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["status"] == "ok"
