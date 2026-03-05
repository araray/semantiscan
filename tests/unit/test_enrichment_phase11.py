# tests/unit/test_enrichment_phase11.py
"""
Tests for Phase 11 enrichment additions: GitAnnotatorEnricher (§71.3),
LLMSummarizerEnricher (§71.4), CLI enrichment commands (§75.1),
and background enrichment loop (§72.3).

Covers validation checklist items:
    V-VI-16: GitAnnotatorEnricher.process() creates commit entities and git.* facts.
    V-VI-17: LLMSummarizerEnricher.process() generates summary and topic facts.
    V-VI-18: LLMSummarizerEnricher uses enable_rag=False (External RAG pattern).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from semantiscan.metastore.enrichment import (
    EnrichmentConfig,
    EnrichmentManager,
    EnrichmentResult,
)
from semantiscan.metastore.enrichment.enrichers.git_annotator import (
    GitAnnotatorEnricher,
)
from semantiscan.metastore.enrichment.enrichers.llm_summarizer import (
    LLMEnricherConfig,
    LLMSummarizerEnricher,
)
from semantiscan.metastore.enrichment.manager import background_enrichment_loop

# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _make_chunk_event(
    chunk_id: str = "c001",
    chunk_entity_id: str = "ent-c001",
    commit: str | None = "abc123def",
    author: str | None = "alice",
    author_email: str | None = "alice@example.com",
    commit_date: str | None = "2026-01-15T10:00:00Z",
    commit_message: str | None = "Fix auth bug",
    content: str = "def hello(): pass",
    language: str = "python",
    file_path: str = "src/main.py",
) -> dict[str, Any]:
    """Build a CHUNK_INGESTED event payload with git metadata."""
    payload: dict[str, Any] = {
        "chunk_id": chunk_id,
        "chunk_entity_id": chunk_entity_id,
        "content": content,
        "language": language,
        "file_path": file_path,
    }
    if commit is not None:
        payload["commit"] = commit
    if author is not None:
        payload["author"] = author
    if author_email is not None:
        payload["author_email"] = author_email
    if commit_date is not None:
        payload["commit_date"] = commit_date
    if commit_message is not None:
        payload["commit_message"] = commit_message
    return payload


def _make_mock_meta_store():
    """Create a mock MetaStore with all necessary async methods."""
    store = AsyncMock()
    store.get_entity_by_key = AsyncMock(return_value=None)
    store.upsert_entities = AsyncMock(return_value=["ent-sys-001"])
    store.resolve_entity = AsyncMock(return_value="ent-resolved-001")
    store.get_facts = AsyncMock(return_value=[])
    store.put_facts = AsyncMock()
    store.put_edges = AsyncMock()
    store.get_events = AsyncMock(return_value=[])
    store.emit_event = AsyncMock(return_value=1)
    store.close = AsyncMock()
    return store


# ═══════════════════════════════════════════════════════════════════════
# GitAnnotatorEnricher Tests (V-VI-16)
# ═══════════════════════════════════════════════════════════════════════


class TestGitAnnotatorEnricher:
    """Tests for GitAnnotatorEnricher (§71.3, V-VI-16)."""

    def test_protocol_attributes(self):
        """Enricher exposes required protocol attributes."""
        e = GitAnnotatorEnricher()
        assert e.name == "git_annotator"
        assert e.namespace == "git"
        assert e.event_types == ["CHUNK_INGESTED"]
        assert e.version == "1.0.0"
        assert e.inline_eligible is True

    def test_skips_when_no_commit(self):
        """Returns skipped=True when no commit SHA in payload."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(commit=None)
        result = _run(e.process(payload))
        assert result.skipped is True
        assert result.is_empty

    def test_creates_commit_entity(self):
        """Creates a commit entity with natural_key commit://<sha> (V-VI-16)."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(commit="abc123")
        result = _run(e.process(payload))

        commit_entities = [
            ent for ent in result.entities if ent["entity_type"] == "commit"
        ]
        assert len(commit_entities) == 1
        assert commit_entities[0]["natural_key"] == "commit://abc123"

    def test_creates_author_entity_with_email(self):
        """Creates an author entity keyed by email when available."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(
            author="alice", author_email="alice@example.com"
        )
        result = _run(e.process(payload))

        author_entities = [
            ent for ent in result.entities if ent["entity_type"] == "author"
        ]
        assert len(author_entities) == 1
        assert author_entities[0]["natural_key"] == "author://alice@example.com"

    def test_creates_author_entity_with_name_fallback(self):
        """Creates an author entity keyed by name when email is absent."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(author="bob", author_email=None)
        result = _run(e.process(payload))

        author_entities = [
            ent for ent in result.entities if ent["entity_type"] == "author"
        ]
        assert len(author_entities) == 1
        assert author_entities[0]["natural_key"] == "author://bob"

    def test_no_author_entity_when_no_author_info(self):
        """No author entity created when neither name nor email is present."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(author=None, author_email=None)
        result = _run(e.process(payload))

        author_entities = [
            ent for ent in result.entities if ent["entity_type"] == "author"
        ]
        assert len(author_entities) == 0

    def test_git_facts_on_chunk(self):
        """Records git.* facts on the chunk entity (V-VI-16)."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(
            chunk_entity_id="ent-c001",
            commit="sha1",
            author="alice",
            author_email="a@b.com",
            commit_date="2026-01-15",
            commit_message="initial commit",
        )
        result = _run(e.process(payload))

        # Filter facts targeting the chunk entity
        chunk_facts = [f for f in result.facts if f["entity_id"] == "ent-c001"]
        fact_keys = {f["key"] for f in chunk_facts}

        assert "git.commit" in fact_keys
        assert "git.author" in fact_keys
        assert "git.author_email" in fact_keys
        assert "git.commit_date" in fact_keys
        assert "git.commit_message" in fact_keys

        # All git facts should have valid_from = commit SHA
        for f in chunk_facts:
            assert f.get("valid_from") == "sha1"
            assert f["namespace"] == "git"
            assert f["confidence"] == 1.0

    def test_committed_in_edge(self):
        """Creates COMMITTED_IN edge: chunk → commit."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(
            chunk_entity_id="ent-c001", commit="sha1"
        )
        result = _run(e.process(payload))

        ci_edges = [e for e in result.edges if e["rel_type"] == "COMMITTED_IN"]
        assert len(ci_edges) == 1
        assert ci_edges[0]["src_entity_id"] == "ent-c001"
        assert ci_edges[0]["dst_entity_id"] == "commit://sha1"
        assert ci_edges[0]["namespace"] == "git"

    def test_authored_by_edge(self):
        """Creates AUTHORED_BY edge: commit → author."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(
            commit="sha1", author_email="a@b.com"
        )
        result = _run(e.process(payload))

        ab_edges = [e for e in result.edges if e["rel_type"] == "AUTHORED_BY"]
        assert len(ab_edges) == 1
        assert ab_edges[0]["src_entity_id"] == "commit://sha1"
        assert ab_edges[0]["dst_entity_id"] == "author://a@b.com"

    def test_no_authored_by_edge_when_no_author(self):
        """No AUTHORED_BY edge when no author info."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(
            commit="sha1", author=None, author_email=None
        )
        result = _run(e.process(payload))

        ab_edges = [e for e in result.edges if e["rel_type"] == "AUTHORED_BY"]
        assert len(ab_edges) == 0

    def test_no_facts_when_no_chunk_entity_id(self):
        """No facts produced when chunk_entity_id is missing."""
        e = GitAnnotatorEnricher()
        payload = _make_chunk_event(chunk_entity_id="", commit="sha1")
        result = _run(e.process(payload))

        chunk_facts = [f for f in result.facts if f.get("entity_id") == ""]
        assert len(chunk_facts) == 0

    def test_lifecycle_methods(self):
        """initialize() and close() are no-ops."""
        e = GitAnnotatorEnricher()
        _run(e.initialize())
        _run(e.close())


# ═══════════════════════════════════════════════════════════════════════
# LLMEnricherConfig Tests
# ═══════════════════════════════════════════════════════════════════════


class TestLLMEnricherConfig:
    """Tests for LLMEnricherConfig."""

    def test_defaults(self):
        cfg = LLMEnricherConfig()
        assert cfg.min_content_length == 50
        assert cfg.model_name is None
        assert cfg.extract_topics is True
        assert cfg.max_content_chars == 12_000

    def test_from_dict(self):
        cfg = LLMEnricherConfig.from_dict(
            {"min_content_length": 100, "model_name": "gpt-4"}
        )
        assert cfg.min_content_length == 100
        assert cfg.model_name == "gpt-4"

    def test_from_dict_ignores_unknown_keys(self):
        cfg = LLMEnricherConfig.from_dict(
            {"min_content_length": 200, "unknown_key": "value"}
        )
        assert cfg.min_content_length == 200
        assert not hasattr(cfg, "unknown_key")


# ═══════════════════════════════════════════════════════════════════════
# LLMSummarizerEnricher Tests (V-VI-17, V-VI-18)
# ═══════════════════════════════════════════════════════════════════════


class TestLLMSummarizerEnricher:
    """Tests for LLMSummarizerEnricher (§71.4, V-VI-17, V-VI-18)."""

    def _make_llm_mock(self, summary_text="This function greets the user.", topics_json=None):
        """Create a mock LLM client that returns summary then topics."""
        mock = AsyncMock()
        if topics_json is None:
            topics_json = '["authentication", "greeting"]'

        # First call = summary, second call = topics
        mock.chat = AsyncMock(side_effect=[summary_text, topics_json])
        return mock

    def test_protocol_attributes(self):
        llm = AsyncMock()
        e = LLMSummarizerEnricher(llm)
        assert e.name == "llm_summarizer"
        assert e.namespace == "llm"
        assert e.event_types == ["CHUNK_INGESTED"]
        assert e.version == "1.0.0"
        assert e.inline_eligible is False

    def test_skips_short_content(self):
        """Returns skipped=True for content shorter than min_content_length."""
        llm = AsyncMock()
        cfg = LLMEnricherConfig(min_content_length=100)
        e = LLMSummarizerEnricher(llm, cfg)
        payload = _make_chunk_event(content="short")
        result = _run(e.process(payload))
        assert result.skipped is True
        llm.chat.assert_not_called()

    def test_skips_empty_content(self):
        """Returns skipped=True for empty content."""
        llm = AsyncMock()
        e = LLMSummarizerEnricher(llm)
        payload = _make_chunk_event(content="")
        result = _run(e.process(payload))
        assert result.skipped is True

    def test_generates_summary_fact(self):
        """Produces llm.summary fact on the chunk entity (V-VI-17)."""
        llm = self._make_llm_mock()
        e = LLMSummarizerEnricher(llm)
        payload = _make_chunk_event(
            content="def authenticate(user, password):\n    return check_db(user, password)\n",
            chunk_entity_id="ent-c001",
        )
        result = _run(e.process(payload))

        summary_facts = [f for f in result.facts if f["key"] == "llm.summary"]
        assert len(summary_facts) == 1
        assert summary_facts[0]["entity_id"] == "ent-c001"
        assert summary_facts[0]["namespace"] == "llm"
        assert summary_facts[0]["confidence"] == 0.8
        assert summary_facts[0]["value"] == "This function greets the user."

    def test_generates_topic_facts_and_concept_entities(self):
        """Produces llm.topics fact + concept entities + edges (V-VI-17)."""
        llm = self._make_llm_mock(
            topics_json='["auth", "database"]'
        )
        e = LLMSummarizerEnricher(llm)
        payload = _make_chunk_event(
            content="def authenticate(user, password):\n    return check_db(user, password)\n",
            chunk_entity_id="ent-c001",
        )
        result = _run(e.process(payload))

        # Topics fact
        topic_facts = [f for f in result.facts if f["key"] == "llm.topics"]
        assert len(topic_facts) == 1
        assert topic_facts[0]["value"] == ["auth", "database"]

        # Concept entities
        concept_entities = [
            ent for ent in result.entities if ent["entity_type"] == "concept"
        ]
        concept_nks = {ent["natural_key"] for ent in concept_entities}
        assert "concept://auth" in concept_nks
        assert "concept://database" in concept_nks

        # REPRESENTS_CONCEPT edges
        rc_edges = [
            e for e in result.edges if e["rel_type"] == "REPRESENTS_CONCEPT"
        ]
        assert len(rc_edges) == 2
        for edge in rc_edges:
            assert edge["src_entity_id"] == "ent-c001"
            assert edge["namespace"] == "llm"

    def test_enable_rag_false(self):
        """All LLM calls use enable_rag=False (V-VI-18)."""
        llm = self._make_llm_mock()
        e = LLMSummarizerEnricher(llm)
        payload = _make_chunk_event(
            content="def foo():\n    pass\n" * 5,
            chunk_entity_id="ent-c001",
        )
        _run(e.process(payload))

        # Verify each chat() call used enable_rag=False
        for c in llm.chat.call_args_list:
            kwargs = c.kwargs if hasattr(c, 'kwargs') else c[1]
            assert kwargs.get("enable_rag") is False, (
                f"LLM call did NOT use enable_rag=False: {c}"
            )

    def test_handles_llm_failure_gracefully(self):
        """Returns error result when LLM call fails."""
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=RuntimeError("API error"))
        e = LLMSummarizerEnricher(llm)
        payload = _make_chunk_event(
            content="def foo():\n    pass\n" * 5,
            chunk_entity_id="ent-c001",
        )
        result = _run(e.process(payload))
        assert result.error is not None
        assert "API error" in result.error

    def test_handles_invalid_topics_json_gracefully(self):
        """Returns summary but empty topics when JSON parse fails."""
        llm = self._make_llm_mock(
            summary_text="A function.",
            topics_json="not valid json",
        )
        e = LLMSummarizerEnricher(llm)
        payload = _make_chunk_event(
            content="def foo():\n    pass\n" * 5,
            chunk_entity_id="ent-c001",
        )
        result = _run(e.process(payload))

        # Summary should still be produced
        summary_facts = [f for f in result.facts if f["key"] == "llm.summary"]
        assert len(summary_facts) == 1

        # No topics fact (parse failed)
        topic_facts = [f for f in result.facts if f["key"] == "llm.topics"]
        assert len(topic_facts) == 0

    def test_topic_extraction_disabled(self):
        """No topic extraction when config.extract_topics=False."""
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="A summary.")
        cfg = LLMEnricherConfig(extract_topics=False)
        e = LLMSummarizerEnricher(llm, cfg)
        payload = _make_chunk_event(
            content="def foo():\n    pass\n" * 5,
            chunk_entity_id="ent-c001",
        )
        result = _run(e.process(payload))

        # Only one LLM call (summary), no topics call
        assert llm.chat.call_count == 1
        assert len(result.entities) == 0  # No concept entities

    def test_content_truncation(self):
        """Content is truncated to max_content_chars before LLM call."""
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="Summary.")
        cfg = LLMEnricherConfig(max_content_chars=100, extract_topics=False)
        e = LLMSummarizerEnricher(llm, cfg)

        long_content = "x" * 500
        payload = _make_chunk_event(
            content=long_content, chunk_entity_id="ent-c001"
        )
        _run(e.process(payload))

        # The prompt should contain truncated content
        prompt_arg = llm.chat.call_args_list[0].kwargs.get(
            "message", llm.chat.call_args_list[0].args[0] if llm.chat.call_args_list[0].args else ""
        )
        # Prompt contains at most 100 chars of content
        assert "x" * 500 not in prompt_arg
        assert "x" * 100 in prompt_arg

    def test_model_name_override(self):
        """model_name config is passed through to LLM client."""
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value="Summary.")
        cfg = LLMEnricherConfig(model_name="gpt-4-turbo", extract_topics=False)
        e = LLMSummarizerEnricher(llm, cfg)
        payload = _make_chunk_event(
            content="def foo():\n    pass\n" * 5,
            chunk_entity_id="ent-c001",
        )
        _run(e.process(payload))

        kwargs = llm.chat.call_args_list[0].kwargs
        assert kwargs.get("model_name") == "gpt-4-turbo"

    def test_topics_with_markdown_fencing(self):
        """Handles topics response wrapped in markdown code fences."""
        llm = self._make_llm_mock(
            topics_json='```json\n["auth", "security"]\n```',
        )
        e = LLMSummarizerEnricher(llm)
        payload = _make_chunk_event(
            content="def foo():\n    pass\n" * 5,
            chunk_entity_id="ent-c001",
        )
        result = _run(e.process(payload))

        topic_facts = [f for f in result.facts if f["key"] == "llm.topics"]
        assert len(topic_facts) == 1
        assert topic_facts[0]["value"] == ["auth", "security"]

    def test_lifecycle_methods(self):
        """initialize() and close() are no-ops."""
        llm = AsyncMock()
        e = LLMSummarizerEnricher(llm)
        _run(e.initialize())
        _run(e.close())


# ═══════════════════════════════════════════════════════════════════════
# Manager Integration with GitAnnotator + LLMSummarizer
# ═══════════════════════════════════════════════════════════════════════


class TestManagerWithNewEnrichers:
    """Integration tests for the manager with new enrichers."""

    def test_git_annotator_end_to_end(self):
        """Manager dispatches CHUNK_INGESTED to GitAnnotator and writes results."""
        store = _make_mock_meta_store()
        event = {
            "event_id": 1,
            "event_type": "CHUNK_INGESTED",
            "payload": _make_chunk_event(commit="abc123", author_email="a@b.com"),
        }
        store.get_events = AsyncMock(return_value=[event])
        store.get_entity_by_key = AsyncMock(return_value=None)
        store.upsert_entities = AsyncMock(return_value=["ent-sys"])

        manager = EnrichmentManager(store, EnrichmentConfig(batch_size=10))
        manager.register(GitAnnotatorEnricher())

        stats = _run(manager.run_once())
        assert stats.total_processed >= 1

        # Verify resolve_entity was called for commit and author entities
        resolve_calls = store.resolve_entity.call_args_list
        nks = [c.kwargs.get("natural_key", c.args[0] if c.args else "") for c in resolve_calls]
        # At least commit and author should be resolved
        assert any("commit://" in nk for nk in nks)
        assert any("author://" in nk for nk in nks)

    def test_llm_summarizer_end_to_end(self):
        """Manager dispatches CHUNK_INGESTED to LLMSummarizer and writes results."""
        store = _make_mock_meta_store()
        event = {
            "event_id": 1,
            "event_type": "CHUNK_INGESTED",
            "payload": _make_chunk_event(
                content="def authenticate(user, password):\n"
                        "    '''Authenticate user against the database.'''\n"
                        "    result = db.query(user)\n"
                        "    return verify(result, password)\n",
                commit=None,  # No git metadata
            ),
        }
        store.get_events = AsyncMock(return_value=[event])
        store.get_entity_by_key = AsyncMock(return_value=None)
        store.upsert_entities = AsyncMock(return_value=["ent-sys"])

        llm = AsyncMock()
        llm.chat = AsyncMock(
            side_effect=["Authenticates a user.", '["auth", "security"]']
        )
        summarizer = LLMSummarizerEnricher(llm)

        manager = EnrichmentManager(store, EnrichmentConfig(batch_size=10))
        manager.register(summarizer)

        stats = _run(manager.run_once())
        assert stats.total_processed >= 1

        # Verify facts were written
        assert store.put_facts.called

    def test_protocol_compliance_git_annotator(self):
        """GitAnnotatorEnricher satisfies EnricherProtocol runtime check."""
        from semantiscan.metastore.enrichment.protocol import EnricherProtocol

        assert isinstance(GitAnnotatorEnricher(), EnricherProtocol)

    def test_protocol_compliance_llm_summarizer(self):
        """LLMSummarizerEnricher satisfies EnricherProtocol runtime check."""
        from semantiscan.metastore.enrichment.protocol import EnricherProtocol

        llm = AsyncMock()
        assert isinstance(LLMSummarizerEnricher(llm), EnricherProtocol)


# ═══════════════════════════════════════════════════════════════════════
# Manager get_status / clear_dead_letters Tests
# ═══════════════════════════════════════════════════════════════════════


class TestManagerStatusAndClear:
    """Tests for manager.get_status() and manager.clear_dead_letters()."""

    def test_get_status_returns_enricher_info(self):
        """get_status() returns checkpoint and pending info for all enrichers."""
        store = _make_mock_meta_store()
        store.get_events = AsyncMock(return_value=[{"event_id": 10}])
        store.get_facts = AsyncMock(return_value=[])

        manager = EnrichmentManager(store, EnrichmentConfig())
        manager.register(GitAnnotatorEnricher())

        status = _run(manager.get_status())
        assert "enrichers" in status
        assert "git_annotator" in status["enrichers"]
        assert "checkpoint" in status["enrichers"]["git_annotator"]
        assert "pending" in status["enrichers"]["git_annotator"]
        assert "dead_letters" in status["enrichers"]["git_annotator"]
        assert "latest_event_id" in status

    def test_clear_dead_letters_unknown_enricher(self):
        """clear_dead_letters() raises for unknown enricher."""
        store = _make_mock_meta_store()
        manager = EnrichmentManager(store, EnrichmentConfig())
        manager.register(GitAnnotatorEnricher())

        with pytest.raises(ValueError, match="Unknown enricher"):
            _run(manager.clear_dead_letters("nonexistent"))

    def test_clear_dead_letters_returns_count(self):
        """clear_dead_letters() returns the number cleared."""
        store = _make_mock_meta_store()
        # Simulate one dead letter
        dead_letter = json.dumps({"event_id": 5, "error": "fail"})
        store.get_facts = AsyncMock(
            side_effect=[
                [],  # checkpoint load
                [{"value": dead_letter}],  # get_dead_letters query
            ]
        )

        manager = EnrichmentManager(store, EnrichmentConfig())
        manager.register(GitAnnotatorEnricher())
        _run(manager.initialize())

        count = _run(manager.clear_dead_letters("git_annotator"))
        assert count == 1
        # Should have written a replace_key fact
        assert store.put_facts.called


# ═══════════════════════════════════════════════════════════════════════
# Background Enrichment Loop Tests (§72.3)
# ═══════════════════════════════════════════════════════════════════════


class TestBackgroundEnrichmentLoop:
    """Tests for background_enrichment_loop (§72.3)."""

    def test_loop_polls_and_sleeps_when_idle(self):
        """Loop calls run_once(), sleeps when nothing processed, stops on cancel."""
        call_count = 0

        async def mock_run_once(enricher_name=None):
            nonlocal call_count
            call_count += 1
            stats = MagicMock()
            stats.total_processed = 0
            return stats

        manager = MagicMock()
        manager.run_once = mock_run_once
        manager.config = EnrichmentConfig(poll_interval_seconds=0.01)

        async def _test():
            task = asyncio.create_task(background_enrichment_loop(manager))
            # Let it run a few iterations
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        _run(_test())
        assert call_count >= 2  # Should have polled at least twice

    def test_loop_continues_on_error(self):
        """Loop survives non-fatal errors and retries."""
        call_count = 0

        async def mock_run_once(enricher_name=None):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise RuntimeError("transient error")
            stats = MagicMock()
            stats.total_processed = 0
            return stats

        manager = MagicMock()
        manager.run_once = mock_run_once
        manager.config = EnrichmentConfig(
            poll_interval_seconds=0.01,
            retry_delay_seconds=0.01,
        )

        async def _test():
            task = asyncio.create_task(background_enrichment_loop(manager))
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        _run(_test())
        # Should have retried past the errors
        assert call_count >= 3

    def test_loop_stops_on_cancel(self):
        """Loop exits cleanly on CancelledError."""
        async def mock_run_once(enricher_name=None):
            await asyncio.sleep(10)  # Would hang if not cancelled
            stats = MagicMock()
            stats.total_processed = 0
            return stats

        manager = MagicMock()
        manager.run_once = mock_run_once
        manager.config = EnrichmentConfig(poll_interval_seconds=0.01)

        async def _test():
            task = asyncio.create_task(background_enrichment_loop(manager))
            await asyncio.sleep(0.02)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            assert task.done()

        _run(_test())


# ═══════════════════════════════════════════════════════════════════════
# CLI Enrichment Commands Tests
# ═══════════════════════════════════════════════════════════════════════


class TestCLIEnrichmentCommands:
    """Tests for the CLI enrichment subgroup (§75.1)."""

    def test_enrichment_group_exists(self):
        """The enrichment subgroup is registered under meta."""
        from semantiscan.cli.commands.meta import meta_group

        cmd_names = [c.name for c in meta_group.commands.values()]
        assert "enrichment" in cmd_names

    def test_enrichment_status_command_exists(self):
        """The enrichment status command is registered."""
        from semantiscan.cli.commands.meta import enrichment_group

        cmd_names = [c.name for c in enrichment_group.commands.values()]
        assert "status" in cmd_names

    def test_enrichment_replay_command_exists(self):
        """The enrichment replay command is registered."""
        from semantiscan.cli.commands.meta import enrichment_group

        cmd_names = [c.name for c in enrichment_group.commands.values()]
        assert "replay" in cmd_names

    def test_enrichment_dead_letters_command_exists(self):
        """The enrichment dead-letters command is registered."""
        from semantiscan.cli.commands.meta import enrichment_group

        cmd_names = [c.name for c in enrichment_group.commands.values()]
        assert "dead-letters" in cmd_names

    def test_enrichment_run_once_command_exists(self):
        """The enrichment run-once command is registered."""
        from semantiscan.cli.commands.meta import enrichment_group

        cmd_names = [c.name for c in enrichment_group.commands.values()]
        assert "run-once" in cmd_names


# ═══════════════════════════════════════════════════════════════════════
# Import / Package Tests
# ═══════════════════════════════════════════════════════════════════════


class TestImports:
    """Verify new enrichers are importable from the package."""

    def test_import_git_annotator_from_enrichers(self):
        from semantiscan.metastore.enrichment.enrichers import (
            GitAnnotatorEnricher,
        )

        assert GitAnnotatorEnricher is not None

    def test_import_llm_summarizer_from_enrichers(self):
        from semantiscan.metastore.enrichment.enrichers import (
            LLMEnricherConfig,
            LLMSummarizerEnricher,
        )

        assert LLMSummarizerEnricher is not None
        assert LLMEnricherConfig is not None

    def test_import_background_loop(self):
        from semantiscan.metastore.enrichment.manager import (
            background_enrichment_loop,
        )

        assert callable(background_enrichment_loop)
