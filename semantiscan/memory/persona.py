"""Owner-taught persona lessons in a trusted host's SQLite transaction.

The host authenticates the owner and resolves the persona and workspace. The
same connection can fence model admission against correction or withdrawal.
Ordinary memory recall and automatic ingestion never read these tables.
"""

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4

from .lexical import memory_lexical_score, memory_query_words


@dataclass(frozen=True)
class PersonaMemoryScope:
    owner: str
    catalog: str
    persona: str
    workspace: str

    def key(self) -> tuple[str, str, str, str]:
        values = (self.owner, self.catalog, self.persona, self.workspace)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("Persona memory needs an authenticated owner, catalog, persona and workspace")
        return values


@dataclass(frozen=True)
class PersonaLesson:
    id: str
    revision: int
    state: str
    text: str
    sha256: str
    expires_at: float | None

    def receipt(self) -> dict:
        return {"id": self.id, "revision": self.revision, "sha256": self.sha256}


_FIELDS = "lesson,revision,state,text,content_sha256,expires_at"


def _write(db: sqlite3.Connection) -> None:
    if not db.in_transaction:
        raise ValueError("Persona lesson writes require a host write transaction")


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _schema(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS semantiscan_persona_spaces (
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, catalog TEXT NOT NULL,
        persona TEXT NOT NULL, workspace TEXT NOT NULL
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS semantiscan_persona_lessons (
        space TEXT NOT NULL, lesson TEXT NOT NULL, revision INTEGER NOT NULL,
        state TEXT NOT NULL, text TEXT NOT NULL, content_sha256 TEXT NOT NULL,
        expires_at REAL, changed_at REAL NOT NULL,
        PRIMARY KEY (space,lesson,revision)
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS semantiscan_persona_decisions (
        space TEXT NOT NULL, operation TEXT NOT NULL, request_sha256 TEXT NOT NULL,
        lesson TEXT NOT NULL, revision INTEGER NOT NULL,
        PRIMARY KEY (space,operation)
    ) WITHOUT ROWID""")


class PersonaMemory:
    """Explicit human teaching in one space under an exact trusted scope."""

    def __init__(self, db: sqlite3.Connection, scope: PersonaMemoryScope, space: str):
        self.db, self.scope, self.space = db, scope, space
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='semantiscan_persona_spaces'").fetchone():
            raise ValueError("Persona memory space is unavailable in this scope")
        if not db.execute("""SELECT 1 FROM semantiscan_persona_spaces
            WHERE id=? AND owner=? AND catalog=? AND persona=? AND workspace=?""", (space, *scope.key())).fetchone():
            raise ValueError("Persona memory space is unavailable in this scope")

    @classmethod
    def create(cls, db: sqlite3.Connection, scope: PersonaMemoryScope) -> str:
        _write(db)
        _schema(db)
        space = uuid4().hex
        db.execute("INSERT INTO semantiscan_persona_spaces VALUES (?,?,?,?,?)", (space, *scope.key()))
        return space

    @staticmethod
    def owner_scope(db: sqlite3.Connection, *, owner: str, workspace: str, space: str) -> PersonaMemoryScope:
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name='semantiscan_persona_spaces'").fetchone():
            row = db.execute("""SELECT catalog,persona FROM semantiscan_persona_spaces
                WHERE id=? AND owner=? AND workspace=?""", (space, owner, workspace)).fetchone()
            if row:
                return PersonaMemoryScope(owner, row[0], row[1], workspace)
        raise ValueError("Persona memory space is unavailable in this scope")

    def _lesson(self, lesson: str, revision: int | None = None) -> PersonaLesson | None:
        row = self.db.execute(f"""SELECT {_FIELDS} FROM semantiscan_persona_lessons
            WHERE space=? AND lesson=? AND (? IS NULL OR revision=?) ORDER BY revision DESC LIMIT 1""",
                              (self.space, lesson, revision, revision)).fetchone()
        return PersonaLesson(*row) if row else None

    def change(self, action: str, *, operation: str, lesson: str | None = None,
               expected_revision: int | None = None, text: str = "", expires_at: float | None = None) -> PersonaLesson:
        _write(self.db)
        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("Persona teaching needs an operation ID")
        if action not in {"teach", "correct", "withdraw"}:
            raise ValueError("Unknown persona lesson change")
        if action == "teach":
            if lesson is not None or expected_revision is not None:
                raise ValueError("Teaching creates a new persona lesson")
        elif not lesson or type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("Supply the exact persona lesson revision")
        if not isinstance(text, str) or (action == "withdraw" and (text or expires_at is not None)):
            raise ValueError("Invalid persona lesson text or expiry")
        if action != "withdraw" and not text.strip():
            raise ValueError("Persona lessons require text")
        if expires_at is not None and (type(expires_at) not in (int, float) or not math.isfinite(expires_at)):
            raise ValueError("Invalid persona lesson expiry")
        request = _digest(json.dumps((action, lesson, expected_revision, text, expires_at), ensure_ascii=False))
        prior = self.db.execute("""SELECT request_sha256,lesson,revision FROM semantiscan_persona_decisions
            WHERE space=? AND operation=?""", (self.space, operation)).fetchone()
        if prior:
            if request != prior[0]:
                raise ValueError("This operation ID was used for a different persona lesson change")
            committed = self._lesson(prior[1], prior[2])
            if committed is None:
                raise ValueError("The persona lesson decision has no committed revision")
            return committed
        now = time.time()
        if expires_at is not None and expires_at <= now:
            raise ValueError("Persona lesson expiry must be in the future")
        if lesson is not None:
            current = self._lesson(lesson)
            if current is None or current.revision != expected_revision or current.state != "accepted":
                raise ValueError("The persona lesson revision changed or is unavailable")
            if action == "correct" and expires_at is None:
                expires_at = current.expires_at
        record = PersonaLesson(lesson or uuid4().hex, (expected_revision or 0) + 1,
                               "withdrawn" if action == "withdraw" else "accepted", text, _digest(text), expires_at)
        self.db.execute("INSERT INTO semantiscan_persona_lessons VALUES (?,?,?,?,?,?,?,?)",
                        (self.space, record.id, record.revision, record.state, record.text, record.sha256, expires_at, now))
        self.db.execute("INSERT INTO semantiscan_persona_decisions VALUES (?,?,?,?,?)",
                        (self.space, operation, request, record.id, record.revision))
        return record

    def current(self) -> list[PersonaLesson]:
        rows = self.db.execute(f"""SELECT {_FIELDS} FROM semantiscan_persona_lessons r WHERE r.space=?
            AND r.revision=(SELECT max(s.revision) FROM semantiscan_persona_lessons s
                            WHERE s.space=r.space AND s.lesson=r.lesson)
            ORDER BY r.changed_at DESC, r.lesson""", (self.space,))
        return [PersonaLesson(*row) for row in rows]

    @staticmethod
    def _eligible(lesson: PersonaLesson, now: float) -> bool:
        return lesson.state == "accepted" and (lesson.expires_at is None or now < lesson.expires_at)

    def rank(self, query: str, *, limit: int, max_bytes: int) -> list[PersonaLesson]:
        if type(limit) is not int or type(max_bytes) is not int or min(limit, max_bytes) < 1:
            raise ValueError("Persona recall needs positive text and result allowances")
        words, now = memory_query_words(query), time.time()
        scored = [(memory_lexical_score(words, row.text, ""), row) for row in self.current() if self._eligible(row, now)]
        chosen = []
        for score, row in sorted(scored, key=lambda item: item[0], reverse=True):
            size = len(row.text.encode("utf-8"))
            if score > 0 and size <= max_bytes:
                chosen.append(row)
                max_bytes -= size
                if len(chosen) == limit:
                    break
        return chosen

    def resolve_current(self, pins: list[dict]) -> list[PersonaLesson]:
        now = time.time()
        result = []
        for pin in pins:
            current = self._lesson(pin["id"])
            if current is None or current.receipt() != pin or not self._eligible(current, now):
                raise ValueError("Persona memory changed before dispatch. Ask again for current lessons.")
            result.append(current)
        return result
