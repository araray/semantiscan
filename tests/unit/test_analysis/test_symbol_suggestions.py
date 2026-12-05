import pytest

from semantiscan.analysis import CppDeclarationSpan, DeclarationSpan, suggest_declarations


def test_suggest_declarations_stays_in_scope_and_returns_the_original_selector():
    make = CppDeclarationSpan("make", "Position::make", 10, 100, "Position::make(const Move& m) const")
    similar = CppDeclarationSpan("moves", "Position::moves", 110, 150, "Position::moves() const")
    wrong_type = CppDeclarationSpan("make_move", "Game::make_move", 151, 200, "Game::make_move(Move m)")
    suggestions = suggest_declarations([wrong_type, similar, make, make], "Position::make_move", limit=2)
    assert suggestions == (make,)
    assert suggest_declarations([make, wrong_type], "::Position::make_move(Game::Move)") == (make,)
    assert suggest_declarations([make, wrong_type], "Another::make_move") == ()


def test_suggest_declarations_preserves_cpp_namespace_components_and_absolute_scope():
    make = CppDeclarationSpan("make", "chess::Position::make", 0, 60, "chess::Position::make(Move m)")
    other = CppDeclarationSpan("make_move", "chess::OtherPosition::make_move", 60, 110, "chess::OtherPosition::make_move()")
    entries = (other, make)
    assert suggest_declarations(entries, "Position::make_move") == (make,)
    assert suggest_declarations(entries, "::chess::Position::make_move") == (make,)
    assert suggest_declarations(entries, "::Position::make_move") == ()
    assert suggest_declarations(entries, "::make_move") == ()


def test_suggest_declarations_ranks_typos_and_partial_qualification_stably():
    first = DeclarationSpan("repetition_key", "engine.State.repetition_key", 0, 40)
    second = DeclarationSpan("other_key", "engine.State.other_key", 45, 80)
    unrelated = DeclarationSpan("reset", "engine.Session.reset", 85, 110)
    suggestions = suggest_declarations([unrelated, second, first], "State.repetiton_key")
    assert suggestions == (first, second)
    assert suggest_declarations([first, second, unrelated], "State.repetiton_key", limit=1) == (first,)
    assert suggest_declarations([first, second, unrelated], "different") == ()
    with pytest.raises(ValueError, match="limit"):
        suggest_declarations([], "State.repetiton_key", limit=True)


def test_suggest_declarations_checks_the_caller_deadline_during_iteration():
    entry = DeclarationSpan("renderFrame", "renderFrame", 0, 20)
    checks = 0

    def checkpoint():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise TimeoutError("search deadline")

    with pytest.raises(TimeoutError, match="search deadline"):
        suggest_declarations((entry for _ in range(500)), "render_frame", checkpoint=checkpoint)
