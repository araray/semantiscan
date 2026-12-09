import sqlite3
from dataclasses import replace
from hashlib import sha256

import pytest

from semantiscan.memory.persona import PersonaGitSource, PersonaMemory, PersonaMemoryScope, PersonaProposalSource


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


@pytest.mark.parametrize("include_derived", [False, True])
def test_persona_erasure_removes_payloads_and_fences_replay(tmp_path, include_derived):
    path = tmp_path / "persona-erase.sqlite3"
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project")
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        space = PersonaMemory.create(db, scope)
        other_space = PersonaMemory.create(db, scope)
        memory = PersonaMemory(db, scope, space)
        other = PersonaMemory(db, scope, other_space)
        old = memory.change("teach", operation="teach", text="Private cutover receipt.")
        current = memory.change("correct", operation="correct", lesson=old.id, expected_revision=1,
                                text="Revised cutover receipt.")
        unaffected = other.change("teach", operation="teach", text=old.text)

        def derive(pin, name):
            row = memory.propose(operation=f"propose-{name}", text=f"Derived cutover receipt {name}.",
                                 conversation="owner", reply_id="a" * 32, reply_sha256="b" * 64,
                                 first_line=1, last_line=1, audience="owner", lesson_pins=[pin.receipt()])
            return memory.change("approve", operation=f"approve-{name}", lesson=row.id, expected_revision=1)

        child = derive(current, "child")
        grandchild = derive(child, "grandchild")
        request = {"lesson": old.id, "expected_revision": 2, "operation": "erase", "include_derived": include_derived}
        with pytest.raises(ValueError, match="revision changed"):
            memory.erase(**{**request, "expected_revision": 1})
        with pytest.raises(ValueError, match="revision changed"):
            other.erase(**request)
        with pytest.raises(ValueError, match="different persona lesson change"):
            memory.erase(**{**request, "operation": "teach"})
        receipt = memory.erase(**request)
        expected = {old.id, child.id, grandchild.id} if include_derived else {old.id}
        assert {row["id"] for row in receipt["removed"]} == expected
        assert all(row["revision"] == 3 and row["removed_revisions"] == 2 for row in receipt["removed"])
        assert {row["id"] for row in receipt["retained_derived"]} == ({child.id, grandchild.id} - expected)
        assert memory.rank("cutover receipt", limit=10, max_bytes=400) == []
        for item in (old, current, child, grandchild):
            with pytest.raises(ValueError, match="changed before dispatch"):
                memory.resolve_current([item.receipt()])
            if item.id in expected:
                assert db.execute("""SELECT revision,state,text,expires_at FROM semantiscan_persona_lessons
                    WHERE space=? AND lesson=?""", (space, item.id)).fetchall() == [(3, "erased", "", None)]
                assert db.execute("""SELECT 1 FROM semantiscan_persona_proposal_sources
                    WHERE space=? AND lesson=?""", (space, item.id)).fetchone() is None
        assert other.current() == [unaffected]

    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, space)
        before = db.total_changes
        assert memory.erase(**request) == receipt
        assert db.total_changes == before
        with pytest.raises(ValueError, match="erased persona lesson"):
            memory.change("teach", operation="teach", text=old.text)
        with pytest.raises(ValueError, match="different persona lesson change"):
            memory.change("teach", operation="erase", text="New text")
        with pytest.raises(ValueError, match="different persona lesson change"):
            memory.erase(**{**request, "include_derived": not include_derived})
        assert db.execute("""SELECT request_sha256 FROM semantiscan_persona_decisions
            WHERE space=? AND operation IN ('teach', 'correct') ORDER BY operation""", (space,)).fetchall() == [("",), ("",)]


def test_persona_erasure_rolls_back_every_lesson_when_a_later_write_fails():
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project")
    with sqlite3.connect(":memory:") as db:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, PersonaMemory.create(db, scope))
        lesson = memory.change("teach", operation="teach", text="Retain the original until commit.")
        child = memory.propose(operation="propose", text="A derived note.", conversation="owner", reply_id="a" * 32,
                               reply_sha256="b" * 64, first_line=1, last_line=1, lesson_pins=[lesson.receipt()])
        db.execute(f"""CREATE TRIGGER injected_erasure_failure BEFORE INSERT ON semantiscan_persona_lessons
            WHEN NEW.lesson='{child.id}' AND NEW.state='erased' BEGIN
                SELECT RAISE(ABORT,'injected failure');
            END""")
        with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
            memory.erase(operation="erase", lesson=lesson.id, expected_revision=1, include_derived=True)
        assert memory.resolve_current([lesson.receipt()]) == [lesson]
        assert set(memory.current()) == {lesson, child}
        assert memory.change("teach", operation="teach", text=lesson.text) == lesson
        assert db.execute("SELECT 1 FROM semantiscan_persona_decisions WHERE operation='erase'").fetchone() is None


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


def test_committed_excerpt_requires_review_and_retains_exact_provenance(tmp_path):
    path = tmp_path / "artifact-persona.sqlite3"
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project")
    text = "Require a vérified rollback fixture.\r\n"
    payload = text.encode()
    source = PersonaGitSource("docs/Run Book.md", "c" * 40, "b" * 40, 2, 2, 19, 19 + len(payload),
                              sha256(payload).hexdigest())
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        space = PersonaMemory.create(db, scope)
        memory = PersonaMemory(db, scope, space)
        with pytest.raises(ValueError, match="differs from the verified"):
            memory.change("propose", operation="candidate", text=text.rstrip(), source=source)
        with pytest.raises(ValueError, match="workspace-relative"):
            memory.change("propose", operation="candidate", text=text, source=replace(source, path="../outside"))
        pending = memory.change("propose", operation="candidate", text=text, source=source)
        assert memory.rank("rollback fixture", limit=1, max_bytes=200) == []
        assert memory.change("propose", operation="candidate", text=text, source=source) == pending
        with pytest.raises(ValueError, match="different persona lesson change"):
            memory.change("propose", operation="candidate", text=text, source=replace(source, commit="d" * 40))

    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, space)
        approved = memory.change("approve", operation="approve", lesson=pending.id, expected_revision=1)
        assert approved.source == source
        assert memory.resolve_current([approved.receipt()]) == [approved]
        edited = memory.change("correct", operation="edit", lesson=pending.id, expected_revision=2,
                               text="Review the rollback fixture and cleanup.")
        assert edited.source == source
        assert memory.rank("rollback fixture", limit=1, max_bytes=200) == [edited]
        receipt = memory.erase(operation="erase", lesson=pending.id, expected_revision=3)
        assert receipt["removed"][0]["removed_sources"] == 1
        assert memory.current()[0].source is None


def test_model_extraction_binds_saved_reply_and_quoted_artifact_span(tmp_path):
    path = tmp_path / "extraction.sqlite"
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project")
    artifact = PersonaGitSource("guide.md", "b" * 40, "c" * 40, 5, 6, 90, 160, "d" * 64)
    source = PersonaProposalSource("conversation", "a" * 32, "b" * 64, 1, 1, audience="owner",
                                   artifact=artifact, quote_start=95, quote_end=110)
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        space = PersonaMemory.create(db, scope)
        memory = PersonaMemory(db, scope, space)
        with pytest.raises(ValueError, match="outside the verified Git excerpt"):
            memory.change("propose", operation="lesson", text="Review the rollback fixture.",
                          source=replace(source, quote_start=89))
        with pytest.raises(ValueError, match="private artifact"):
            memory.change("propose", operation="lesson", text="Review the rollback fixture.",
                          source=replace(source, audience="conversation"))
        pending = memory.change("propose", operation="lesson", text="Review the rollback fixture.", source=source)
        assert memory.rank("rollback", limit=1, max_bytes=200) == []
        with pytest.raises(ValueError, match="different persona lesson change"):
            memory.change("propose", operation="lesson", text=pending.text, source=replace(source, quote_end=111))

    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, space)
        (row,) = memory.current()
        assert row == pending and row.source.kind == "git_extraction"
        approved = memory.change("approve", operation="approval", lesson=row.id, expected_revision=1)
        assert approved.source.artifact == artifact
        assert memory.rank("rollback", limit=1, max_bytes=200) == [approved]


@pytest.mark.parametrize("audience", ["owner", "conversation"])
def test_proposal_lineage_excludes_descendants_after_revision_change(tmp_path, audience):
    path = tmp_path / "private-persona.sqlite3"
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project")

    def stage(memory, name, parent):
        return memory.propose(operation=f"propose-{name}", text=f"Keep the {name} receipt.",
                              conversation="private-session", reply_id="a" * 32, reply_sha256="b" * 64,
                              first_line=1, last_line=1, audience=audience, lesson_pins=[parent.receipt()])

    def approve(memory, name, proposed):
        return memory.change("approve", operation=f"approve-{name}", lesson=proposed.id, expected_revision=1)

    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        space = PersonaMemory.create(db, scope)
        extra = PersonaMemory.create(db, scope)
        memory = PersonaMemory(db, scope, space)
        other = PersonaMemory(db, scope, extra)
        original = memory.change("teach", operation="teach", text="Start with evidence from the dry run.")
        assert memory.resolve_revisions([(original.id, 1)]) == [original]
        with pytest.raises(ValueError, match="current accepted"):
            other.resolve_revisions([(original.id, 1)])
        with pytest.raises(ValueError, match="changed before dispatch"):
            stage(other, "outside", original)
        first_proposed = stage(memory, "first", original)
        first = approve(memory, "first", first_proposed)
        second = approve(memory, "second", stage(memory, "second", first))
        pending = stage(memory, "pending", second)
        assert first.source.audience == audience
        assert {pin.id for pin in second.source.lesson_pins} == {first.id, original.id}
        assert {pin.id for pin in pending.source.lesson_pins} == {first.id, second.id, original.id}
        assert memory.resolve_current([second.receipt()]) == [second]

    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, space)
        corrected = memory.change("correct", operation="correct", lesson=original.id, expected_revision=1,
                                  text="Start with evidence from an isolated fixture.")
        with pytest.raises(ValueError, match="current accepted"):
            memory.resolve_revisions([(original.id, 1)])
        with pytest.raises(ValueError, match="changed before dispatch"):
            memory.resolve_revisions([(second.id, second.revision)])
        assert memory.resolve_revisions([(original.id, 2)]) == [corrected]
        assert memory.rank("keep second receipt", limit=3, max_bytes=256) == []
        preview = memory.preview("keep second receipt", limit=3, max_bytes=256, detail_limit=10)
        assert preview.omitted["source_changed"] == 2
        assert {(item.id, item.reason) for item in preview.omission_examples} >= {
            (first.id, "source_changed"), (second.id, "source_changed"), (pending.id, "proposed"),
        }
        for old in (first, second):
            with pytest.raises(ValueError, match="changed before dispatch"):
                memory.resolve_current([old.receipt()])
        with pytest.raises(ValueError, match="changed before dispatch"):
            approve(memory, "pending", pending)
        assert approve(memory, "first", first_proposed) == first
        assert stage(memory, "first", original) == first_proposed
        new = approve(memory, "fresh", stage(memory, "fresh", corrected))
        assert memory.resolve_current([new.receipt()]) == [new]
        memory.change("withdraw", operation="withdraw", lesson=original.id, expected_revision=2)
        with pytest.raises(ValueError, match="changed before dispatch"):
            memory.resolve_current([new.receipt()])


def test_recall_preview_uses_the_dispatch_ranking_and_counts_omissions(monkeypatch):
    now = 100.0
    monkeypatch.setattr("semantiscan.memory.persona.time.time", lambda: now)
    scope = PersonaMemoryScope("alice", "catalog", "reviewer", "project")
    with sqlite3.connect(":memory:") as db:
        db.execute("BEGIN IMMEDIATE")
        memory = PersonaMemory(db, scope, PersonaMemory.create(db, scope))
        memory.change("teach", operation="expire", text="Release check expired.", expires_at=103)
        memory.change("teach", operation="unrelated", text="Archive the build logs.")
        memory.change("teach", operation="backup", text="Review release fixtures.")
        now = 101
        chosen = memory.change("teach", operation="chosen", text="Release check ✓.")
        now = 102
        oversized = memory.change("teach", operation="large", text="Release check needs the complete dry run log.")
        now = 103
        writes = db.total_changes
        budget = len(chosen.text.encode("utf-8"))
        preview = memory.preview("release check", limit=1, max_bytes=budget, detail_limit=4)
        assert preview.selected == (chosen,)
        assert list(preview.selected) == memory.rank("release check", limit=1, max_bytes=budget)
        assert preview.text_bytes == budget
        assert preview.omitted == {"expired": 1, "no_match": 1, "byte_limit": 1, "result_limit": 1}
        assert (oversized.id, "byte_limit") in {(row.id, row.reason) for row in preview.omission_examples}
        limited = memory.preview("release check", limit=1, max_bytes=budget, detail_limit=1)
        assert limited.omitted == preview.omitted and len(limited.omission_examples) == 1
        assert db.total_changes == writes
