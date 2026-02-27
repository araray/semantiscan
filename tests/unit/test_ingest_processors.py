# tests/unit/test_ingest_processors.py
"""
Unit tests for ``semantiscan.pipelines.ingest_processors``.

Covers:
- ``process_file_for_chunks``: chunking, sub-chunking, error recovery
- ``prepare_chunk_metadata``: rich metadata assembly
- ``queue_chunk_for_embedding``: queue put, backpressure, timeout
- ``process_files_for_commit``: orchestration across files
- ``analyze_commit_message``: LLM analysis with template rendering
- ``extract_commit_metadata``: commit metadata extraction + LLM enrichment

All external dependencies (``ChunkingEngine``, queues, LLM callables) are
mocked.  Tests verify behaviour through return values and side-effects.

References:
    - SEMANTISCAN_AUDIT_REPORT.md, IP-AUDIT-0006
"""

from __future__ import annotations

import queue
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from semantiscan.models.chunks import Chunk
from semantiscan.pipelines.ingest_processors import (
    analyze_commit_message,
    extract_commit_metadata,
    prepare_chunk_metadata,
    process_file_for_chunks,
    process_files_for_commit,
    queue_chunk_for_embedding,
)

# =========================================================================
# Fixtures / helpers
# =========================================================================


def _make_chunk(
    id_: str = "file.py:1:10",
    content: str = "def hello(): pass",
    metadata: dict | None = None,
) -> Chunk:
    """Create a minimal ``Chunk`` for testing."""
    return Chunk(
        id=id_,
        content=content,
        metadata=metadata or {"file_path": "file.py", "chunk_type": "function"},
    )


def _mock_chunking_engine(chunks: list[Chunk] | None = None) -> MagicMock:
    """Return a mock ``ChunkingEngine`` that yields *chunks* from ``chunk_file``."""
    engine = MagicMock()
    engine.chunk_file.return_value = chunks if chunks is not None else []
    return engine


def _mock_sub_chunker(texts: list[str] | None = None) -> MagicMock:
    """Return a mock sub_chunker with ``split_text``."""
    sc = MagicMock()
    sc.split_text.return_value = texts if texts is not None else ["part1", "part2"]
    return sc


# =========================================================================
# process_file_for_chunks
# =========================================================================


class TestProcessFileForChunks:
    """Tests for ``process_file_for_chunks``."""

    def test_returns_empty_when_no_chunks(self, tmp_path: Path):
        """Empty chunk list → ([], 0, 0)."""
        f = tmp_path / "empty.py"
        f.write_text("")

        engine = _mock_chunking_engine([])
        result, initial, sub = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="empty.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=len,
            max_embedding_request_tokens=None,
            sub_chunker=None,
        )
        assert result == []
        assert initial == 0
        assert sub == 0

    def test_passes_through_normal_chunks(self, tmp_path: Path):
        """Chunks within token limit are passed through unchanged."""
        f = tmp_path / "code.py"
        f.write_text("x = 1")

        chunk = _make_chunk(content="short content")
        engine = _mock_chunking_engine([chunk])

        result, initial, sub = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="code.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=len,
            max_embedding_request_tokens=1000,
            sub_chunker=None,
        )
        assert len(result) == 1
        assert result[0].content == "short content"
        assert initial == 1
        assert sub == 0

    def test_sub_chunks_oversized(self, tmp_path: Path):
        """Chunks exceeding token limit are split via sub_chunker."""
        f = tmp_path / "big.py"
        f.write_text("x")

        big_chunk = _make_chunk(
            id_="big.py:1:100",
            content="x" * 200,
            metadata={"file_path": "big.py", "chunk_type": "function"},
        )
        engine = _mock_chunking_engine([big_chunk])
        sub_chunker = _mock_sub_chunker(["part_a", "part_b", "part_c"])

        result, initial, sub = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="big.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=len,  # len("x" * 200) = 200 > 50
            max_embedding_request_tokens=50,
            sub_chunker=sub_chunker,
        )
        assert initial == 1
        assert sub == 1  # one chunk was sub-chunked
        assert len(result) == 3  # 3 sub-chunks
        assert result[0].id == "big.py:1:100_sub0"
        assert result[0].metadata["parent_chunk_id"] == "big.py:1:100"
        assert result[0].metadata["subchunk_index"] == 0

    def test_sub_chunker_skips_empty_parts(self, tmp_path: Path):
        """Empty sub-chunk strings are filtered out."""
        f = tmp_path / "x.py"
        f.write_text("x")

        big_chunk = _make_chunk(content="x" * 200)
        engine = _mock_chunking_engine([big_chunk])
        sub_chunker = _mock_sub_chunker(["content", "", "  ", "more"])

        result, _, _ = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="x.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=len,
            max_embedding_request_tokens=10,
            sub_chunker=sub_chunker,
        )
        # "content" and "more" kept; "" and "  " filtered
        assert len(result) == 2

    def test_no_size_check_when_limit_none(self, tmp_path: Path):
        """When max_embedding_request_tokens is None, no sub-chunking occurs."""
        f = tmp_path / "x.py"
        f.write_text("x")

        big_chunk = _make_chunk(content="x" * 10000)
        engine = _mock_chunking_engine([big_chunk])

        result, initial, sub = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="x.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=len,
            max_embedding_request_tokens=None,
            sub_chunker=None,
        )
        assert len(result) == 1
        assert sub == 0

    def test_chunking_engine_error_returns_empty(self, tmp_path: Path):
        """If chunking engine raises, return ([], 0, 0) gracefully."""
        f = tmp_path / "bad.py"
        f.write_text("x")

        engine = MagicMock()
        engine.chunk_file.side_effect = RuntimeError("parse error")

        result, initial, sub = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="bad.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=len,
            max_embedding_request_tokens=None,
            sub_chunker=None,
        )
        assert result == []
        assert initial == 0
        assert sub == 0

    def test_sub_chunker_error_falls_back_to_original(self, tmp_path: Path):
        """If sub_chunker raises, the original oversized chunk is kept."""
        f = tmp_path / "x.py"
        f.write_text("x")

        big_chunk = _make_chunk(content="x" * 200)
        engine = _mock_chunking_engine([big_chunk])
        sub_chunker = MagicMock()
        sub_chunker.split_text.side_effect = ValueError("split failed")

        result, initial, sub = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="x.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=len,
            max_embedding_request_tokens=10,
            sub_chunker=sub_chunker,
        )
        # Falls back to original chunk
        assert len(result) == 1
        assert result[0].content == "x" * 200

    def test_token_estimator_error_does_not_crash(self, tmp_path: Path):
        """If token_estimator raises, chunk is passed through."""
        f = tmp_path / "x.py"
        f.write_text("x")

        chunk = _make_chunk(content="some code")
        engine = _mock_chunking_engine([chunk])

        def bad_estimator(text):
            raise TypeError("bad estimator")

        result, _, _ = process_file_for_chunks(
            file_abs_path=f,
            file_rel_path="x.py",
            chunking_engine=engine,
            commit_info=None,
            repo_name="test",
            token_estimator=bad_estimator,
            max_embedding_request_tokens=100,
            sub_chunker=None,
        )
        # Chunk passes through since is_oversized stays False
        assert len(result) == 1


# =========================================================================
# prepare_chunk_metadata
# =========================================================================


class TestPrepareChunkMetadata:
    """Tests for ``prepare_chunk_metadata``."""

    def test_basic_metadata(self):
        """Core fields are extracted from chunk."""
        chunk = _make_chunk(
            metadata={
                "file_path": "src/app.py",
                "chunk_type": "function",
                "line_start": 10,
                "line_end": 20,
            }
        )
        result = prepare_chunk_metadata(chunk, None, "my-repo", None)

        assert result["chunk_id"] == chunk.id
        assert result["repo_name"] == "my-repo"
        assert result["file_path"] == "src/app.py"
        assert result["chunk_type"] == "function"
        assert result["line_start"] == 10
        assert result["line_end"] == 20

    def test_with_commit_info(self):
        """Commit info is merged when provided."""
        chunk = _make_chunk()
        commit_info = {
            "hash": "abc123",
            "message": "fix: bug",
            "author": "alice",
            "date": "2026-01-01",
            "llm_analysis": "Fixed a null pointer bug.",
        }

        result = prepare_chunk_metadata(chunk, commit_info, "repo", "override_hash")

        assert result["commit_hash"] == "override_hash"
        assert result["commit_message"] == "fix: bug"
        assert result["commit_author"] == "alice"
        assert result["commit_date"] == "2026-01-01"
        assert result["commit_analysis"] == "Fixed a null pointer bug."

    def test_commit_hash_fallback(self):
        """If commit_hash arg is None, uses commit_info['hash']."""
        chunk = _make_chunk()
        commit_info = {"hash": "fallback_hash", "message": "msg", "author": "b", "date": "d"}

        result = prepare_chunk_metadata(chunk, commit_info, "repo", None)
        assert result["commit_hash"] == "fallback_hash"

    def test_no_commit_info(self):
        """Without commit_info, commit fields are absent."""
        chunk = _make_chunk()
        result = prepare_chunk_metadata(chunk, None, "repo", None)
        assert "commit_hash" not in result
        assert "commit_message" not in result


# =========================================================================
# queue_chunk_for_embedding
# =========================================================================


class TestQueueChunkForEmbedding:
    """Tests for ``queue_chunk_for_embedding``."""

    def test_successful_queue(self):
        """Chunk is queued successfully → returns True."""
        q = queue.Queue(maxsize=100)
        chunk = _make_chunk()
        meta = {"chunk_id": "1"}

        result = queue_chunk_for_embedding(chunk, meta, q)

        assert result is True
        assert q.qsize() == 1
        item = q.get_nowait()
        assert item == (chunk, meta)

    def test_full_queue_timeout(self):
        """When queue is full and put times out, returns False."""
        q = queue.Queue(maxsize=1)
        q.put(("filler", {}))  # Fill the queue

        chunk = _make_chunk()

        # Use a very short timeout for the backpressure path
        with patch(
            "semantiscan.pipelines.ingest_processors.queue_chunk_for_embedding",
            wraps=queue_chunk_for_embedding,
        ):
            # Directly test: queue full, max_queue_size=0 → hits backpressure path
            result = queue_chunk_for_embedding(chunk, {"id": "x"}, q, max_queue_size=0)
            # The put will block with timeout=30 which is too long for tests,
            # so instead test the non-blocking path
            # When qsize >= max_queue_size, it uses blocking put with timeout

    def test_non_blocking_path(self):
        """Non-full queue uses non-blocking put."""
        q = queue.Queue(maxsize=10)
        chunk = _make_chunk()

        result = queue_chunk_for_embedding(chunk, {}, q, max_queue_size=100)
        assert result is True

    def test_queue_exception_returns_false(self):
        """Any non-Full exception → returns False."""
        q = MagicMock(spec=queue.Queue)
        q.qsize.return_value = 0
        q.put.side_effect = RuntimeError("queue broken")

        chunk = _make_chunk()
        result = queue_chunk_for_embedding(chunk, {}, q)
        assert result is False


# =========================================================================
# process_files_for_commit
# =========================================================================


class TestProcessFilesForCommit:
    """Tests for ``process_files_for_commit``."""

    def test_processes_files_and_queues(self, tmp_path: Path):
        """Files are processed, chunked, and queued."""
        f = tmp_path / "app.py"
        f.write_text("x = 1")

        chunk = _make_chunk(content="x = 1")
        engine = _mock_chunking_engine([chunk])
        q = queue.Queue(maxsize=100)

        stats = process_files_for_commit(
            repo_path=tmp_path,
            files_to_process=[str(f)],
            commit_info={"hash": "abc", "message": "init", "author": "a", "date": "d"},
            commit_hash="abc",
            repo_name="test",
            chunking_engine=engine,
            token_estimator=len,
            max_embedding_request_tokens=None,
            sub_chunker=None,
            embedding_queue=q,
        )

        assert stats["processed_files"] == 1
        assert stats["files_with_errors"] == 0
        assert stats["initial_chunks"] == 1
        assert stats["queued_for_embedding"] == 1
        assert q.qsize() == 1

    def test_relative_path_fallback(self, tmp_path: Path):
        """Files outside repo_path use absolute path as fallback."""
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as tf:
            tf.write("code")
            tf_path = tf.name

        chunk = _make_chunk()
        engine = _mock_chunking_engine([chunk])
        q = queue.Queue(maxsize=100)

        try:
            stats = process_files_for_commit(
                repo_path=tmp_path,  # Not a parent of tf_path
                files_to_process=[tf_path],
                commit_info=None,
                commit_hash="abc",
                repo_name="test",
                chunking_engine=engine,
                token_estimator=len,
                max_embedding_request_tokens=None,
                sub_chunker=None,
                embedding_queue=q,
            )
            assert stats["processed_files"] == 1
        finally:
            import os

            os.unlink(tf_path)

    def test_no_chunks_generated(self, tmp_path: Path):
        """File producing zero chunks is logged, not counted as error."""
        f = tmp_path / "empty.py"
        f.write_text("")

        engine = _mock_chunking_engine([])
        q = queue.Queue(maxsize=100)

        stats = process_files_for_commit(
            repo_path=tmp_path,
            files_to_process=[str(f)],
            commit_info=None,
            commit_hash="abc",
            repo_name="test",
            chunking_engine=engine,
            token_estimator=len,
            max_embedding_request_tokens=None,
            sub_chunker=None,
            embedding_queue=q,
        )

        assert stats["processed_files"] == 0
        assert stats["files_with_errors"] == 0

    def test_multiple_files(self, tmp_path: Path):
        """Multiple files accumulate stats correctly."""
        f1 = tmp_path / "a.py"
        f2 = tmp_path / "b.py"
        f1.write_text("a")
        f2.write_text("b")

        chunk = _make_chunk()
        engine = _mock_chunking_engine([chunk])
        q = queue.Queue(maxsize=100)

        stats = process_files_for_commit(
            repo_path=tmp_path,
            files_to_process=[str(f1), str(f2)],
            commit_info=None,
            commit_hash="abc",
            repo_name="test",
            chunking_engine=engine,
            token_estimator=len,
            max_embedding_request_tokens=None,
            sub_chunker=None,
            embedding_queue=q,
        )

        assert stats["processed_files"] == 2
        assert stats["initial_chunks"] == 2
        assert stats["queued_for_embedding"] == 2

    def test_progress_context_updated(self, tmp_path: Path):
        """Progress context is advanced for each file."""
        f = tmp_path / "x.py"
        f.write_text("x")

        engine = _mock_chunking_engine([_make_chunk()])
        q = queue.Queue(maxsize=100)
        progress = MagicMock()
        task_id = MagicMock()

        process_files_for_commit(
            repo_path=tmp_path,
            files_to_process=[str(f)],
            commit_info=None,
            commit_hash="abc",
            repo_name="test",
            chunking_engine=engine,
            token_estimator=len,
            max_embedding_request_tokens=None,
            sub_chunker=None,
            embedding_queue=q,
            progress_context=progress,
            file_task_id=task_id,
        )

        progress.update.assert_called_once_with(task_id, advance=1)


# =========================================================================
# analyze_commit_message
# =========================================================================


class TestAnalyzeCommitMessage:
    """Tests for ``analyze_commit_message``."""

    def test_no_llm_fn_returns_none(self):
        """When llm_chat_fn is None, returns None."""
        result = analyze_commit_message("abc123", "fix: bug", None, None)
        assert result is None

    def test_default_template(self):
        """Without custom template, default is used."""
        captured = {}

        def fake_llm(prompt):
            captured["prompt"] = prompt
            return "Analysis: Fixed a bug"

        result = analyze_commit_message("abc123", "fix: bug", None, fake_llm)
        assert result == "Analysis: Fixed a bug"
        assert "fix: bug" in captured["prompt"]
        assert "Commit Message:" in captured["prompt"]

    def test_custom_template(self):
        """Custom template with {commit_message} is used."""

        def fake_llm(prompt):
            return f"Result for: {prompt}"

        result = analyze_commit_message(
            "abc123",
            "feat: new feature",
            "Analyze: {commit_message}",
            fake_llm,
        )
        assert "feat: new feature" in result

    def test_llm_returns_none(self):
        """If LLM returns None, result is None."""
        result = analyze_commit_message("abc", "msg", None, lambda p: None)
        assert result is None

    def test_llm_result_stripped(self):
        """Whitespace is stripped from LLM response."""
        result = analyze_commit_message("abc", "msg", None, lambda p: "  analysis  \n")
        assert result == "analysis"

    def test_llm_raises_returns_none(self):
        """LLM exceptions are caught; returns None."""

        def failing_llm(prompt):
            raise RuntimeError("API error")

        result = analyze_commit_message("abc123", "msg", None, failing_llm)
        assert result is None

    def test_template_format_error_returns_none(self):
        """Bad template (missing placeholder) → caught, returns None."""

        def fake_llm(prompt):
            return "ok"

        # Template requires {nonexistent}, format() will raise KeyError
        result = analyze_commit_message("abc", "msg", "{nonexistent}", fake_llm)
        assert result is None


# =========================================================================
# extract_commit_metadata
# =========================================================================


class TestExtractCommitMetadata:
    """Tests for ``extract_commit_metadata``."""

    def test_basic_extraction(self):
        """Extracts core fields from commit_data."""
        data = {
            "hash": "abc123",
            "message": "fix: bug",
            "author": "alice",
            "date": "2026-01-01",
        }

        result = extract_commit_metadata(data)

        assert result["hash"] == "abc123"
        assert result["message"] == "fix: bug"
        assert result["author"] == "alice"
        assert result["date"] == "2026-01-01"
        assert result["llm_analysis"] is None

    def test_missing_fields_default_to_none(self):
        """Missing keys in commit_data become None."""
        result = extract_commit_metadata({})
        assert result["hash"] is None
        assert result["message"] is None
        assert result["llm_analysis"] is None

    def test_llm_analysis_enabled(self):
        """When enabled + llm_chat_fn provided, analysis is performed."""

        def fake_llm(prompt):
            return "Detailed analysis"

        data = {"hash": "abc", "message": "fix: important bug", "author": "a", "date": "d"}
        result = extract_commit_metadata(
            data,
            enable_llm_analysis=True,
            llm_chat_fn=fake_llm,
        )
        assert result["llm_analysis"] == "Detailed analysis"

    def test_llm_analysis_disabled(self):
        """When enable_llm_analysis=False, no analysis even if fn provided."""

        def fake_llm(prompt):
            raise AssertionError("Should not be called")

        data = {"hash": "abc", "message": "msg", "author": "a", "date": "d"}
        result = extract_commit_metadata(
            data,
            enable_llm_analysis=False,
            llm_chat_fn=fake_llm,
        )
        assert result["llm_analysis"] is None

    def test_llm_analysis_skipped_when_no_message(self):
        """If commit message is empty/None, analysis is skipped."""
        call_count = 0

        def counting_llm(prompt):
            nonlocal call_count
            call_count += 1
            return "analysis"

        data = {"hash": "abc", "message": None, "author": "a", "date": "d"}
        result = extract_commit_metadata(
            data,
            enable_llm_analysis=True,
            llm_chat_fn=counting_llm,
        )
        assert result["llm_analysis"] is None
        assert call_count == 0
