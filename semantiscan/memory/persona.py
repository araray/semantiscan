"""Owner-reviewed persona lessons in a trusted host's SQLite transaction.

The host authenticates the owner and resolves the persona and workspace. The
same connection can fence model admission against correction or withdrawal.
Ordinary memory recall and automatic ingestion never read these tables.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cache
from hashlib import sha256
from pathlib import PurePosixPath
from typing import ClassVar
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
class PersonaLessonPin:
    id: str
    revision: int
    sha256: str

    def record(self) -> dict:
        if (not isinstance(self.id, str) or not re.fullmatch(r"[a-f0-9]{32}", self.id)
                or type(self.revision) is not int or not 1 <= self.revision < 2**53
                or not isinstance(self.sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.sha256)):
            raise ValueError("Persona proposal source needs exact lesson revisions")
        return {"id": self.id, "revision": self.revision, "sha256": self.sha256}


@dataclass(frozen=True)
class PersonaProposalSource:
    conversation: str
    reply_id: str
    reply_sha256: str
    first_line: int
    last_line: int
    audience: str = "conversation"
    lesson_pins: tuple[PersonaLessonPin, ...] = ()
    artifact: PersonaGitSource | None = None
    quote_start: int | None = None
    quote_end: int | None = None

    @property
    def kind(self) -> str:
        return "git_extraction" if self.artifact is not None else "persona_reply"

    def record(self) -> dict:
        if (not isinstance(self.conversation, str) or not 1 <= len(self.conversation) <= 256
                or not isinstance(self.reply_id, str) or not re.fullmatch(r"[a-f0-9]{32}", self.reply_id)
                or not isinstance(self.reply_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.reply_sha256)
                or type(self.first_line) is not int or type(self.last_line) is not int
                or not 1 <= self.first_line <= self.last_line < 2**53):
            raise ValueError("Persona proposal needs an exact saved reply and line range")
        if self.audience not in ("conversation", "owner"):
            raise ValueError("Persona proposal sources need a conversation or owner audience")
        record = {"conversation": self.conversation, "reply_id": self.reply_id, "reply_sha256": self.reply_sha256,
                  "first_line": self.first_line, "last_line": self.last_line}
        if self.audience == "owner" or self.lesson_pins:
            pins = [pin.record() for pin in self.lesson_pins]
            if len({pin["id"] for pin in pins}) != len(pins):
                raise ValueError("Persona proposal source lesson IDs must be distinct")
            record.update(audience=self.audience, lesson_pins=pins)
        if self.artifact is not None:
            if (not isinstance(self.artifact, PersonaGitSource) or self.audience != "owner"
                    or self.lesson_pins or type(self.quote_start) is not int or type(self.quote_end) is not int):
                raise ValueError("Persona extraction needs an exact private artifact and quoted span")
            artifact = self.artifact.record()
            if not self.artifact.start <= self.quote_start < self.quote_end <= self.artifact.end:
                raise ValueError("Persona extraction quote is outside the verified Git excerpt")
            record.update(artifact=artifact, quote_start=self.quote_start, quote_end=self.quote_end)
        elif self.quote_start is not None or self.quote_end is not None:
            raise ValueError("Persona extraction quote needs a verified Git excerpt")
        return record

    @classmethod
    def from_record(cls, record):
        fields = {**record}
        pins = tuple(PersonaLessonPin(**pin) for pin in fields.pop("lesson_pins", ()))
        if "artifact" in fields:
            fields["artifact"] = PersonaGitSource.from_record(fields["artifact"])
        return cls(**fields, lesson_pins=pins)


@dataclass(frozen=True)
class PersonaGitSource:
    """Exact committed excerpt resolved by the trusted workspace host."""

    path: str
    commit: str
    blob: str
    first_line: int
    last_line: int
    start: int
    end: int
    excerpt_sha256: str
    kind: ClassVar[str] = "git_excerpt"
    lesson_pins: ClassVar[tuple[PersonaLessonPin, ...]] = ()

    def record(self) -> dict:
        path = PurePosixPath(self.path) if isinstance(self.path, str) else PurePosixPath()
        if (not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != self.path
                or re.search(r"[\x00-\x1f\x7f-\x9f]", self.path)):
            raise ValueError("Persona Git proposals need a workspace-relative file path")
        if (not isinstance(self.commit, str) or not isinstance(self.blob, str)
                or not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", self.commit)
                or len(self.blob) != len(self.commit) or not re.fullmatch(r"[a-f0-9]+", self.blob)):
            raise ValueError("Persona Git proposals need exact commit and blob IDs")
        if (any(type(value) is not int for value in (self.first_line, self.last_line, self.start, self.end))
                or not 1 <= self.first_line <= self.last_line < 2**53 or not 0 <= self.start < self.end < 2**53
                or not isinstance(self.excerpt_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.excerpt_sha256)):
            raise ValueError("Persona Git proposals need verified line and byte coordinates")
        return {"kind": self.kind, **asdict(self)}

    @classmethod
    def from_record(cls, record):
        if record.get("kind") != cls.kind:
            raise ValueError("Expected committed persona lesson provenance")
        return cls(**{key: value for key, value in record.items() if key != "kind"})


@dataclass(frozen=True)
class PersonaLesson:
    id: str
    revision: int
    state: str
    text: str
    sha256: str
    expires_at: float | None
    source: PersonaProposalSource | PersonaGitSource | None = None

    def receipt(self) -> dict:
        return {"id": self.id, "revision": self.revision, "sha256": self.sha256}


@dataclass(frozen=True)
class PersonaRecallOmission:
    id: str
    revision: int
    reason: str


@dataclass(frozen=True)
class PersonaRecallPreview:
    selected: tuple[PersonaLesson, ...]
    text_bytes: int
    omitted: dict[str, int]
    omission_examples: tuple[PersonaRecallOmission, ...]


_FIELDS = "r.lesson,r.revision,r.state,r.text,r.content_sha256,r.expires_at"


def _sources_schema(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS semantiscan_persona_proposal_sources (
        space TEXT NOT NULL, lesson TEXT NOT NULL, source TEXT NOT NULL,
        PRIMARY KEY (space,lesson)
    ) WITHOUT ROWID""")


def _lesson_record(row) -> PersonaLesson:
    source = None
    if row[-1] is not None:
        fields = json.loads(row[-1])
        if fields.get("kind") == PersonaGitSource.kind:
            source = PersonaGitSource.from_record(fields)
        else:
            source = PersonaProposalSource.from_record(fields)
    lesson = PersonaLesson(*row[:-1], source)
    if lesson.sha256 != _lesson_digest(lesson.text, source):
        raise ValueError("The saved persona lesson differs from its provenance digest")
    return lesson


def _write(db: sqlite3.Connection) -> None:
    if not db.in_transaction:
        raise ValueError("Persona lesson writes require a host write transaction")


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _lesson_digest(text: str, source: PersonaProposalSource | PersonaGitSource | None) -> str:
    if source is None:
        return _digest(text)
    return _digest(json.dumps({"text": text, "source": source.record()}, ensure_ascii=False, sort_keys=True))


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
    _sources_schema(db)


class PersonaMemory:
    """Human teaching and proposal review under an exact trusted scope."""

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

    def _select(self) -> str:
        if self.db.execute("SELECT 1 FROM sqlite_schema WHERE name='semantiscan_persona_proposal_sources'").fetchone():
            return f"""SELECT {_FIELDS}, p.source FROM semantiscan_persona_lessons r
            LEFT JOIN semantiscan_persona_proposal_sources p ON p.space=r.space AND p.lesson=r.lesson"""
        return f"SELECT {_FIELDS}, NULL FROM semantiscan_persona_lessons r"

    def _lesson(self, lesson: str, revision: int | None = None) -> PersonaLesson | None:
        row = self.db.execute(f"""{self._select()}
            WHERE r.space=? AND r.lesson=? AND (? IS NULL OR r.revision=?) ORDER BY r.revision DESC LIMIT 1""",
                              (self.space, lesson, revision, revision)).fetchone()
        return _lesson_record(row) if row else None

    def propose(self, *, operation: str, text: str, conversation: str, reply_id: str,
                reply_sha256: str, first_line: int, last_line: int, audience: str = "conversation",
                lesson_pins=()) -> PersonaLesson:
        pins = tuple(PersonaLessonPin(**pin) for pin in lesson_pins)
        source = PersonaProposalSource(conversation, reply_id, reply_sha256, first_line, last_line, audience, pins)
        return self.change("propose", operation=operation, text=text, source=source)

    def change(self, action: str, *, operation: str, lesson: str | None = None,
               expected_revision: int | None = None, text: str = "", expires_at: float | None = None,
               source: PersonaProposalSource | PersonaGitSource | None = None) -> PersonaLesson:
        _write(self.db)
        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("Persona teaching needs an operation ID")
        if action not in {"teach", "propose", "approve", "decline", "correct", "withdraw"}:
            raise ValueError("Unknown persona lesson change")
        if action in {"teach", "propose"}:
            if lesson is not None or expected_revision is not None:
                raise ValueError("Teaching and proposals create a new persona lesson")
        elif not lesson or type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("Supply the exact persona lesson revision")
        if ((action == "propose") != isinstance(source, (PersonaProposalSource, PersonaGitSource))
                or (action != "propose" and source is not None)):
            raise ValueError("Only a persona proposal may supply an exact source")
        takes_text = action in {"teach", "propose", "correct"}
        if not isinstance(text, str) or (not takes_text and (text or expires_at is not None)):
            raise ValueError("Invalid persona lesson text or expiry")
        if takes_text and not text.strip():
            raise ValueError("Persona lessons require text")
        if expires_at is not None and (type(expires_at) not in (int, float) or not math.isfinite(expires_at)):
            raise ValueError("Invalid persona lesson expiry")
        payload = (action, lesson, expected_revision, text, expires_at)
        source_record = source.record() if source is not None else None
        if isinstance(source, PersonaGitSource) and (
            _digest(text) != source.excerpt_sha256 or len(text.encode()) != source.end - source.start
        ):
            raise ValueError("The proposed text differs from the verified Git excerpt")
        request = _digest(json.dumps((*payload, source_record) if source_record is not None else payload, ensure_ascii=False))
        prior = self.db.execute("""SELECT request_sha256,lesson,revision FROM semantiscan_persona_decisions
            WHERE space=? AND operation=?""", (self.space, operation)).fetchone()
        if prior:
            if prior[0] == "":
                raise ValueError("This operation belongs to an erased persona lesson")
            if request != prior[0]:
                raise ValueError("This operation ID was used for a different persona lesson change")
            committed = self._lesson(prior[1], prior[2])
            if committed is None:
                raise ValueError("The persona lesson decision has no committed revision")
            return committed
        now = time.time()
        if source and source.lesson_pins:
            lessons = self.resolve_current([pin.record() for pin in source.lesson_pins])
            pins = {pin.id: pin for pin in source.lesson_pins}
            for row in lessons:
                if row.source is not None:
                    pins.update((pin.id, pin) for pin in row.source.lesson_pins)
            source = replace(source, lesson_pins=tuple(pins[key] for key in sorted(pins)))
            source_record = source.record()
        if expires_at is not None and expires_at <= now:
            raise ValueError("Persona lesson expiry must be in the future")
        if lesson is not None:
            current = self._lesson(lesson)
            required_state = "proposed" if action in {"approve", "decline"} else "accepted"
            if current is None or current.revision != expected_revision or current.state != required_state:
                raise ValueError("The persona lesson revision changed or is unavailable")
            source = current.source
            if action in {"approve", "decline"}:
                if source is None:
                    raise ValueError("The persona proposal has no source receipt")
                text = current.text
            if action in {"correct", "approve", "decline"} and expires_at is None:
                expires_at = current.expires_at
            if action == "approve" and expires_at is not None and expires_at <= now:
                raise ValueError("The persona proposal has expired")
            if action == "approve" and source and source.lesson_pins:
                self.resolve_current([pin.record() for pin in source.lesson_pins])
        state = {"propose": "proposed", "decline": "declined", "withdraw": "withdrawn"}.get(action, "accepted")
        record = PersonaLesson(lesson or uuid4().hex, (expected_revision or 0) + 1, state,
                               text, _lesson_digest(text, source), expires_at, source)
        if source_record is not None:
            _sources_schema(self.db)
            self.db.execute("INSERT INTO semantiscan_persona_proposal_sources VALUES (?,?,?)",
                            (self.space, record.id, json.dumps(source_record, ensure_ascii=False)))
        self.db.execute("INSERT INTO semantiscan_persona_lessons VALUES (?,?,?,?,?,?,?,?)",
                        (self.space, record.id, record.revision, record.state, record.text, record.sha256, expires_at, now))
        self.db.execute("INSERT INTO semantiscan_persona_decisions VALUES (?,?,?,?,?)",
                        (self.space, operation, request, record.id, record.revision))
        return record

    def erase(self, *, operation: str, lesson: str, expected_revision: int,
              include_derived: bool = False) -> dict:
        """Remove stored lesson payloads and retain a replayable, content-free receipt."""
        _write(self.db)
        if (not isinstance(operation, str) or not operation.strip()
                or not isinstance(lesson, str) or not re.fullmatch(r"[a-f0-9]{32}", lesson)
                or type(expected_revision) is not int or not 1 <= expected_revision < 2**53 - 1
                or type(include_derived) is not bool):
            raise ValueError("Persona erasure needs an operation ID and an exact lesson revision")
        request = _digest(json.dumps(("erase", lesson, expected_revision, include_derived)))
        prior = self.db.execute("""SELECT request_sha256 FROM semantiscan_persona_decisions
            WHERE space=? AND operation=?""", (self.space, operation)).fetchone()
        if prior:
            if prior[0] != request:
                raise ValueError("This operation ID was used for a different persona lesson change")
            row = self.db.execute("""SELECT receipt FROM semantiscan_persona_erasures
                WHERE space=? AND operation=?""", (self.space, operation)).fetchone()
            if row is None:
                raise ValueError("The persona erasure has no committed receipt")
            return json.loads(row[0])

        current = self._lesson(lesson)
        if current is None or current.revision != expected_revision or current.state == "erased":
            raise ValueError("The persona lesson revision changed or is unavailable")
        # Proposal provenance already contains both direct and inherited pins.
        derived = [row for row in self.current() if row.source and any(
            pin.id == lesson for pin in row.source.lesson_pins
        )]
        targets = [current, *derived] if include_derived else [current]
        retained = [] if include_derived else [{"id": row.id, "revision": row.revision} for row in derived]
        now = time.time()
        self.db.execute("SAVEPOINT persona_erasure")
        try:
            _sources_schema(self.db)
            self.db.execute("""CREATE TABLE IF NOT EXISTS semantiscan_persona_erasures (
                space TEXT NOT NULL, operation TEXT NOT NULL, receipt TEXT NOT NULL,
                PRIMARY KEY (space,operation)
            ) WITHOUT ROWID""")
            removed = [self._erase_lesson(row, now) for row in targets]
            receipt = {"operation": operation, "removed": removed, "retained_derived": retained}
            self.db.execute("INSERT INTO semantiscan_persona_decisions VALUES (?,?,?,?,?)",
                            (self.space, operation, request, lesson, removed[0]["revision"]))
            self.db.execute("INSERT INTO semantiscan_persona_erasures VALUES (?,?,?)",
                            (self.space, operation, json.dumps(receipt)))
        except BaseException:
            self.db.execute("ROLLBACK TO persona_erasure")
            raise
        finally:
            self.db.execute("RELEASE persona_erasure")
        return receipt

    def _erase_lesson(self, row: PersonaLesson, now: float) -> dict:
        key = self.space, row.id
        revisions = self.db.execute("DELETE FROM semantiscan_persona_lessons WHERE space=? AND lesson=?", key).rowcount
        sources = self.db.execute("DELETE FROM semantiscan_persona_proposal_sources WHERE space=? AND lesson=?", key).rowcount
        # Consume earlier operation IDs without retaining their payload fingerprints.
        self.db.execute("UPDATE semantiscan_persona_decisions SET request_sha256='' WHERE space=? AND lesson=?", key)
        revision = row.revision + 1
        self.db.execute("INSERT INTO semantiscan_persona_lessons VALUES (?,?,?,?,?,?,?,?)",
                        (*key, revision, "erased", "", _digest(""), None, now))
        return {"id": row.id, "revision": revision, "removed_revisions": revisions, "removed_sources": sources}

    def current(self) -> list[PersonaLesson]:
        rows = self.db.execute(f"""{self._select()} WHERE r.space=?
            AND r.revision=(SELECT max(s.revision) FROM semantiscan_persona_lessons s
                            WHERE s.space=r.space AND s.lesson=r.lesson)
            ORDER BY r.changed_at DESC, r.lesson""", (self.space,))
        return [_lesson_record(row) for row in rows]

    @staticmethod
    def _eligible(lesson: PersonaLesson, now: float) -> bool:
        return lesson.state == "accepted" and (lesson.expires_at is None or now < lesson.expires_at)

    def _recall_blocker(self, lesson: PersonaLesson, now: float, lookup) -> str | None:
        if not self._eligible(lesson, now):
            return "expired" if lesson.state == "accepted" else lesson.state
        for pin in lesson.source.lesson_pins if lesson.source else ():
            parent = lookup(pin.id)
            if parent is None or parent.receipt() != pin.record() or not self._eligible(parent, now):
                return "source_changed"
        return None

    def rank(self, query: str, *, limit: int, max_bytes: int) -> list[PersonaLesson]:
        return list(self.preview(query, limit=limit, max_bytes=max_bytes).selected)

    def preview(self, query: str, *, limit: int, max_bytes: int, detail_limit: int = 0) -> PersonaRecallPreview:
        """Explain lexical selection in this exact space without updating it."""
        if type(limit) is not int or type(max_bytes) is not int or min(limit, max_bytes) < 1:
            raise ValueError("Persona recall needs positive text and result allowances")
        if type(detail_limit) is not int or detail_limit < 0:
            raise ValueError("The persona recall omission detail allowance must be nonnegative")
        words, now = memory_query_words(query), time.time()
        current = {row.id: row for row in self.current()}
        omitted: Counter[str] = Counter()
        examples = []

        def omit(row, reason):
            omitted[reason] += 1
            if len(examples) < detail_limit:
                examples.append(PersonaRecallOmission(row.id, row.revision, reason))

        scored = []
        for row in current.values():
            if blocker := self._recall_blocker(row, now, current.get):
                omit(row, blocker)
            elif (score := memory_lexical_score(words, row.text, "")) > 0:
                scored.append((score, row))
            else:
                omit(row, "no_match")

        chosen, used_bytes = [], 0
        for _, row in sorted(scored, key=lambda item: item[0], reverse=True):
            if len(chosen) == limit:
                omit(row, "result_limit")
                continue
            size = len(row.text.encode("utf-8"))
            if used_bytes + size > max_bytes:
                omit(row, "byte_limit")
            else:
                chosen.append(row)
                used_bytes += size
        return PersonaRecallPreview(tuple(chosen), used_bytes, dict(omitted), tuple(examples))

    def resolve_current(self, pins: list[dict]) -> list[PersonaLesson]:
        now = time.time()
        result = []
        lookup = cache(self._lesson)
        for pin in pins:
            current = lookup(pin["id"])
            if current is None or current.receipt() != pin or self._recall_blocker(current, now, lookup) is not None:
                raise ValueError("Persona memory changed before dispatch. Ask again for current lessons.")
            result.append(current)
        return result

    def resolve_revisions(self, revisions: list[tuple[str, int]]) -> list[PersonaLesson]:
        """Resolve explicit current eligible revisions for a host to pin."""
        pins = []
        for identity, revision in revisions:
            current = self._lesson(identity)
            if current is None or type(revision) is not int or current.revision != revision:
                raise ValueError("Choose current accepted persona lesson revisions from this memory space.")
            pins.append(current.receipt())
        return self.resolve_current(pins)
