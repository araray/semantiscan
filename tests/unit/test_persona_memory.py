import sqlite3
from dataclasses import replace

import pytest

from semantiscan.memory.persona import PersonaMemory, PersonaMemoryScope


def test_persona_lessons_are_scoped_versioned_and_idempotent(tmp_path):
    target = tmp_path / "persona.sqlite3"
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project-a")
    db = sqlite3.connect(target)
    try:
        db.execute("BEGIN IMMEDIATE")
        key = PersonaMemory.create(db, scope)
        memory = PersonaMemory(db, scope, key)
        old = memory.change("teach", operation="teach", text="Rollback requires a schema reader test.")
        assert memory.change("teach", operation="teach", text=old.text) == old
        with pytest.raises(ValueError, match="different persona lesson change"):
            memory.change("teach", operation="teach", text="A conflicting lesson.")
        with pytest.raises(ValueError, match="unavailable"):
            PersonaMemory(db, replace(scope, workspace="project-b"), key)
        with pytest.raises(ValueError, match="unavailable"):
            PersonaMemory(db, replace(scope, persona="another"), key)
        with pytest.raises(ValueError, match="unavailable"):
            PersonaMemory.owner_scope(db, owner="bob", workspace=scope.workspace, space=key)
        with pytest.raises(ValueError, match="unavailable"):
            PersonaMemory(db, replace(scope, catalog="imported-catalog"), key)
        assert memory.rank("schema reader rollback", limit=2, max_bytes=256) == [old]
        assert memory.rank("unrelated", limit=2, max_bytes=256) == []
        assert memory.rank("schema reader rollback", limit=2, max_bytes=8) == []
        db.commit()
    finally:
        db.close()


    db = sqlite3.connect(target)
    try:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, key)
        assert memory.resolve_current([old.receipt()]) == [old]
        corrected = memory.change("correct", operation="correct", lesson=old.id, expected_revision=1,
                                  text="Rollback requires an offline migration test.")
        assert corrected.revision == 2
        assert memory.rank("schema reader", limit=2, max_bytes=256) == []
        for stale in (old.receipt(), {**corrected.receipt(), "sha256": old.sha256}):
            with pytest.raises(ValueError, match="changed before dispatch"):
                memory.resolve_current([stale])
        with pytest.raises(ValueError, match="revision changed"):
            memory.change("withdraw", operation="stale", lesson=old.id, expected_revision=1)
        removed = memory.change("withdraw", operation="withdraw", lesson=old.id, expected_revision=2)
        assert removed.state == "withdrawn" and removed.revision == 3
        assert memory.rank("rollback", limit=2, max_bytes=256) == []
        with pytest.raises(ValueError, match="changed before dispatch"):
            memory.resolve_current([corrected.receipt()])
        db.commit()
        assert not db.in_transaction
    finally:
        db.close()


def test_proposal_review_migrates_existing_spaces_and_preserves_source(tmp_path):
    path = tmp_path / "legacy-persona.sqlite3"
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project")
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        space = PersonaMemory.create(db, scope)
        db.execute("DROP TABLE semantiscan_persona_proposal_sources")
        memory = PersonaMemory(db, scope, space)
        taught = memory.change("teach", operation="teach", text="Prefer checked receipts.")
        assert memory.current() == [taught]
        proposal = {
            "operation": "propose", "text": "Require a synthetic rollback fixture.",
            "conversation": "first-session", "reply_id": "a" * 32, "reply_sha256": "b" * 64,
            "first_line": 2, "last_line": 2,
        }
        pending = memory.propose(**proposal)
        assert pending.state == "proposed" and pending.source.reply_id == proposal["reply_id"]
        assert memory.propose(**proposal) == pending
        with pytest.raises(ValueError, match="different persona lesson change"):
            memory.propose(**{**proposal, "reply_sha256": "c" * 64})
        assert memory.rank("synthetic rollback", limit=2, max_bytes=200) == []
        with pytest.raises(ValueError, match="changed before dispatch"):
            memory.resolve_current([pending.receipt()])
        declined = memory.propose(**{**proposal, "operation": "second", "text": "Use an obsolete release lane."})
        memory.change("decline", operation="decline", lesson=declined.id, expected_revision=1)

    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, space)
        assert memory.rank("obsolete release lane", limit=2, max_bytes=200) == []
        request = {"operation": "approve", "lesson": pending.id, "expected_revision": 1}
        approved = memory.change("approve", **request)
        assert approved.source == pending.source and approved.text == pending.text
        assert approved.state == "accepted" and approved.revision == 2
        assert memory.rank("synthetic rollback", limit=2, max_bytes=200) == [approved]
        assert memory.change("approve", **request) == approved
        with pytest.raises(ValueError, match="revision changed"):
            memory.change("decline", **{**request, "operation": "late-decline"})
        with pytest.raises(ValueError, match="revision changed"):
            memory.change("approve", operation="late-approve", lesson=declined.id, expected_revision=2)
        correction = memory.change("correct", operation="correct", lesson=approved.id, expected_revision=2,
                                   text="Require a synthetic rollback and cleanup fixture.")
        assert correction.source == pending.source
        assert memory.change("teach", operation="teach", text=taught.text) == taught
        db.execute("DELETE FROM semantiscan_persona_proposal_sources WHERE space=? AND lesson=?", (space, approved.id))
        with pytest.raises(ValueError, match="provenance digest"):
            memory.resolve_current([correction.receipt()])
