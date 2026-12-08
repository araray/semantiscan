"""Persistent keyword ranking for code identifiers and exact source receipts."""

import sqlite3

import pytest

from semantiscan.models.chunks import ChunkMetadata, ProcessedChunk
from semantiscan.retrieval.keyword_snapshot import (
    KeywordIndexUnavailableError,
    KeywordSnapshot,
    keyword_line_window,
)


def test_keyword_window_prefers_the_whole_identifier_over_earlier_components():
    lines = ["def load_project_config():", "    return None", "", "def loadProjectConfig():", "    return True"]
    assert keyword_line_window("loadProjectConfig", lines, max_lines=3) == (2, 5)
    assert keyword_line_window("project", lines, max_lines=2) == (0, 2)
    assert keyword_line_window("loadProjectConfig", lines, max_lines=20) == (0, 5)
    assert keyword_line_window("missing", lines, max_lines=3) is None
    with pytest.raises(ValueError, match="positive line limit"):
        keyword_line_window("project", lines, max_lines=0)


def test_keyword_generation_ranks_identifiers_and_reopens(tmp_path):
    path = tmp_path / "keywords.sqlite3"
    try:
        index = KeywordSnapshot.create(path)
    except KeywordIndexUnavailableError:
        pytest.skip("SQLite has no FTS5")
    rows = [
        ProcessedChunk("camel", "def loadProjectConfig(): pass", ChunkMetadata("config.py")),
        ProcessedChunk("snake", "def load_project_config(): pass", ChunkMetadata("other.py")),
        ProcessedChunk("unrelated", "def merge(x, y): pass", ChunkMetadata("merge.py")),
    ]
    index.add_chunks(rows)
    reopened = KeywordSnapshot(path)
    assert reopened.count() == 3
    assert path.stat().st_mode & 0o077 == 0
    (exact,) = reopened.search("loadProjectConfig", top_k=1, expected_count=3)
    assert (exact.chunk_id, exact.content, exact.metadata["file_path"]) == (
        "camel",
        rows[0].content,
        "config.py",
    )
    assert exact.strategy == "bm25"
    assert [hit.chunk_id for hit in reopened.search("load_project_config", top_k=2)] == [
        "snake",
        "camel",
    ]
    assert {hit.chunk_id for hit in reopened.search("project", top_k=3)} == {"camel", "snake"}
    assert reopened.search('" * - )', top_k=3) == []
    assert reopened.search('loadProjectConfig "* NOT (', top_k=1)[0].chunk_id == "camel"
    with pytest.raises(ValueError, match="published generation"):
        reopened.search("config", top_k=5, expected_count=4)

    with pytest.raises(sqlite3.IntegrityError):
        reopened.add_chunks(
            [
                ProcessedChunk("transient", "sentinel", ChunkMetadata("transient.py")),
                rows[0],
            ]
        )
    assert reopened.count() == 3
    assert reopened.search("sentinel", top_k=1) == []
