"""Tests for KG-driven synthetic benchmark generation."""

from __future__ import annotations

from typing import Any

import pytest

from semantiscan.evaluation import (
    KGBenchmarkGenerationConfig,
    generate_kg_benchmark_suite,
)
from semantiscan.evaluation.benchmarks import BenchmarkSuite


class FakeMetaStore:
    def __init__(self) -> None:
        self.search_results: dict[str, list[dict[str, Any]]] = {}
        self.facts: dict[str, dict[str, Any]] = {}
        self.traverse_results: dict[str, list[dict[str, Any]]] = {}
        self.resolved_fact_calls: list[dict[str, Any]] = []
        self.traverse_calls: list[dict[str, Any]] = []

    async def search_entities(
        self,
        entity_type: str | None = None,
        text: str | None = None,
        keys: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        del text, keys
        return list(self.search_results.get(entity_type or "", []))[:limit]

    async def get_resolved_facts(
        self,
        entity_ids: list[str],
        keys: list[str] | None = None,
        as_of: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        self.resolved_fact_calls.append({"entity_ids": entity_ids, "keys": keys, "as_of": as_of})
        return {entity_id: self.facts.get(entity_id, {}) for entity_id in entity_ids}

    async def traverse(
        self,
        entity_id: str,
        rel_types: list[str] | None = None,
        depth: int = 1,
        direction: str = "outgoing",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        self.traverse_calls.append(
            {
                "entity_id": entity_id,
                "rel_types": rel_types,
                "depth": depth,
                "direction": direction,
                "limit": limit,
            }
        )
        return list(self.traverse_results.get(entity_id, []))[:limit]


class GraphStoreStyleFake:
    def __init__(self) -> None:
        self.search_results = [
            {
                "entity_id": "e-login",
                "entity_type": "function",
                "natural_key": "repo:app/auth.py/function:login_user",
            }
        ]
        self.traverse_calls: list[dict[str, Any]] = []

    async def search_entities(
        self,
        entity_type: str | None = None,
        text: str | None = None,
        keys: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        del entity_type, text, keys
        return self.search_results[:limit]

    async def get_resolved_facts(
        self,
        entity_ids: list[str],
        keys: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        del keys
        return {entity_id: {} for entity_id in entity_ids}

    async def traverse(
        self,
        entity_id: str,
        *,
        rel_types: list[str] | None = None,
        direction: str = "both",
        max_depth: int = 2,
        expansion_limit: int = 50,
        as_of: str | None = None,
    ) -> list[dict[str, Any]]:
        self.traverse_calls.append(
            {
                "entity_id": entity_id,
                "rel_types": rel_types,
                "direction": direction,
                "max_depth": max_depth,
                "expansion_limit": expansion_limit,
                "as_of": as_of,
            }
        )
        return [
            {
                "entity_id": "e-db",
                "entity_type": "function",
                "natural_key": "repo:app/db.py/function:get_user",
                "rel_type": "CALLS",
                "depth": 1,
            }
        ][:expansion_limit]


@pytest.mark.asyncio
async def test_generate_entity_and_relation_cases() -> None:
    meta = FakeMetaStore()
    meta.search_results["function"] = [
        {
            "entity_id": "e-login",
            "entity_type": "function",
            "natural_key": "repo:app/auth.py/function:login_user",
            "pid": "pkg.auth.login_user",
        }
    ]
    meta.facts["e-login"] = {"code.language": "python", "code.symbol": "login_user"}
    meta.traverse_results["e-login"] = [
        {
            "entity_id": "e-db",
            "entity_type": "function",
            "natural_key": "repo:app/db.py/function:get_user",
            "rel_type": "CALLS",
            "depth": 1,
        }
    ]

    suite = await generate_kg_benchmark_suite(
        meta,
        config=KGBenchmarkGenerationConfig(
            entity_types=["function"],
            rel_types=["CALLS"],
            max_entities=1,
            neighbors_per_entity=1,
        ),
        as_of="2026-06-23T00:00:00Z",
    )

    assert isinstance(suite, BenchmarkSuite)
    assert suite.default_strategy == "sota"
    assert suite.default_top_k == 10
    assert [case.query for case in suite.cases] == [
        "Where is login_user defined?",
        "What does login_user call?",
    ]

    entity_case = suite.cases[0]
    assert entity_case.relevant_ids == {
        "e-login",
        "repo:app/auth.py/function:login_user",
        "pkg.auth.login_user",
    }
    assert "python" in entity_case.relevant_patterns
    assert entity_case.tags == ["kg", "synthetic", "entity", "function"]

    relation_case = suite.cases[1]
    assert relation_case.relevant_ids == {"e-db", "repo:app/db.py/function:get_user"}
    assert "get_user" in relation_case.relevant_patterns
    assert relation_case.tags == ["kg", "synthetic", "relation", "CALLS"]
    assert meta.resolved_fact_calls == [
        {
            "entity_ids": ["e-login"],
            "keys": None,
            "as_of": "2026-06-23T00:00:00Z",
        }
    ]


@pytest.mark.asyncio
async def test_generation_handles_graphstore_style_traverse_signature() -> None:
    meta = GraphStoreStyleFake()

    suite = await generate_kg_benchmark_suite(
        meta,
        config=KGBenchmarkGenerationConfig(
            entity_types=["function"],
            rel_types=["CALLS"],
            max_entities=1,
            neighbors_per_entity=1,
            include_entity_cases=False,
        ),
        as_of="2026-06-23T00:00:00Z",
    )

    assert [case.query for case in suite.cases] == ["What does login_user call?"]
    assert meta.traverse_calls == [
        {
            "entity_id": "e-login",
            "rel_types": ["CALLS"],
            "direction": "outgoing",
            "max_depth": 1,
            "expansion_limit": 1,
            "as_of": "2026-06-23T00:00:00Z",
        }
    ]


@pytest.mark.asyncio
async def test_generation_caps_cases_and_deduplicates_entities() -> None:
    meta = FakeMetaStore()
    duplicate_entity = {
        "entity_id": "e-login",
        "entity_type": "function",
        "natural_key": "repo:app/auth.py/function:login_user",
    }
    meta.search_results["function"] = [duplicate_entity, dict(duplicate_entity)]

    suite = await generate_kg_benchmark_suite(
        meta,
        config=KGBenchmarkGenerationConfig(
            entity_types=["function"],
            max_cases=1,
            include_relation_cases=False,
        ),
    )

    assert len(suite.cases) == 1
    assert suite.cases[0].query == "Where is login_user defined?"


def test_exported_from_evaluation_package() -> None:
    assert KGBenchmarkGenerationConfig().default_strategy == "sota"
    assert generate_kg_benchmark_suite.__name__ == "generate_kg_benchmark_suite"
