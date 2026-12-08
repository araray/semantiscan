"""Persistent BM25 ranking over one caller-owned collection generation."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path

from ..models.chunks import ProcessedChunk
from ..models.queries import RetrievalResult

_WORD = re.compile(r"\w+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SCHEMA_VERSION = 1
_QUERY_TERMS = 48


class KeywordIndexUnavailableError(RuntimeError):
    """SQLite has no FTS5 support."""


def _words(text: str) -> Iterator[tuple[str, list[str]]]:
    for match in _WORD.finditer(text):
        token = match[0]
        original = token.casefold()
        parts = [
            part.casefold()
            for component in token.split("_")
            for part in _CAMEL_BOUNDARY.split(component)
            if part and part.casefold() != original
        ]
        yield original, parts


def keyword_line_window(query: str, lines: Sequence[str], *, max_lines: int) -> tuple[int, int] | None:
    """Locate a zero-based half-open source window around the strongest matching line.

    Full identifier matches take precedence over component matches. Earlier
    lines win ties. Source text stays in the caller's custody.
    """
    if type(max_lines) is not int or max_lines < 1:
        raise ValueError("A keyword window requires a positive line limit")
    tokens = list(islice(_words(query), _QUERY_TERMS))
    originals = {token for token, _ in tokens}
    terms = originals | {part for _, parts in tokens for part in parts}
    best = (0, 0)
    anchor = None
    for index, line in enumerate(lines):
        words = list(_words(line))
        exact = {token for token, _ in words}
        components = exact | {part for _, parts in words for part in parts}
        score = (len(originals & exact), len(terms & components))
        if score > best:
            best, anchor = score, index
    if anchor is None:
        return None
    length = min(len(lines), max_lines)
    first = min(max(0, anchor - (length - 1) // 2), len(lines) - length)
    return first, first + length


class KeywordSnapshot:
    """Index acknowledged chunks in a private SQLite file chosen by the caller.

    The caller owns generation identity, staging cleanup and publication. The
    keyword index carries the original chunk text and metadata so a keyword-only
    hit can participate in fusion and later source verification.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def create(cls, path: Path) -> KeywordSnapshot:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.close(fd)
        try:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute(
                    "CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, "
                    "text TEXT NOT NULL, metadata TEXT NOT NULL)"
                )
                db.execute(
                    """CREATE VIRTUAL TABLE terms USING fts5(
                        originals, parts, content='', tokenize="unicode61 tokenchars '_'"
                    )"""
                )
                db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        except BaseException as exc:
            path.unlink(missing_ok=True)
            if isinstance(exc, sqlite3.OperationalError) and "no such module: fts5" in str(exc):
                raise KeywordIndexUnavailableError("SQLite FTS5 is unavailable") from exc
            raise
        return cls(path)

    @contextmanager
    def _connect(self, mode: str) -> Iterator[sqlite3.Connection]:
        with closing(
            sqlite3.connect(self.path.absolute().as_uri() + f"?mode={mode}", uri=True)
        ) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA_VERSION:
                raise ValueError("Unsupported keyword index version")
            yield db

    def add_chunks(self, chunks: Sequence[ProcessedChunk]) -> None:
        """Record a whole acknowledged batch, with a unique row per chunk ID."""
        with self._connect("rw") as db, db:
            for chunk in chunks:
                cursor = db.execute(
                    "INSERT INTO chunks(chunk_id, text, metadata) VALUES (?, ?, ?)",
                    (chunk.id, chunk.content, json.dumps(chunk.metadata.to_dict())),
                )
                originals, splits = [], []
                for original, parts in _words(chunk.content):
                    originals.append(original)
                    splits.extend(parts)
                db.execute(
                    "INSERT INTO terms(rowid, originals, parts) VALUES (?, ?, ?)",
                    (cursor.lastrowid, " ".join(originals), " ".join(splits)),
                )

    def count(self) -> int:
        with self._connect("ro") as db:
            return db.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def search(
        self,
        query: str,
        *,
        top_k: int,
        expected_count: int | None = None,
    ) -> list[RetrievalResult]:
        """Rank whole identifiers and their components without embedding the query."""
        if not 1 <= top_k <= 500:
            raise ValueError("Keyword search requires between 1 and 500 results")
        terms = (term for original, parts in _words(query[:8192]) for term in (original, *parts))
        expression = " OR ".join(f'"{term}"' for term in dict.fromkeys(islice(terms, _QUERY_TERMS)))
        with self._connect("ro") as db:
            db.execute("BEGIN")
            if expected_count is not None:
                count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
                if count != expected_count:
                    raise ValueError("Keyword chunk count differs from the published generation")
            if not expression:
                return []
            rows = db.execute(
                "SELECT chunks.chunk_id, chunks.text, chunks.metadata, ranked.score "
                "FROM (SELECT rowid, bm25(terms, 3.0, 1.0) AS score FROM terms "
                "WHERE terms MATCH ? ORDER BY score, rowid LIMIT ?) AS ranked "
                "JOIN chunks ON chunks.rowid = ranked.rowid ORDER BY ranked.score, ranked.rowid",
                (expression, top_k),
            )
            return [
                RetrievalResult(row[0], row[1], -row[3], json.loads(row[2]), strategy="bm25")
                for row in rows
            ]
