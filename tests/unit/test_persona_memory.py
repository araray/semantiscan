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
