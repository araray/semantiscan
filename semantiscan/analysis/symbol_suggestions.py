"""Rank nearby spellings from declarations already parsed from one source."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Protocol, TypeVar

_WORD_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORDS = re.compile(r"[^\W_]+")
_NAME_LIMIT = 256


class _Declaration(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def qualified_name(self) -> str: ...


_Span = TypeVar("_Span", bound=_Declaration)


def _scope_and_leaf(name: str) -> tuple[str, str]:
    separator = "::" if "::" in name else "."
    scope, _, leaf = name.removeprefix("::").rpartition(separator)
    return scope, leaf


def _words(name: str) -> tuple[str, ...]:
    return tuple(_WORDS.findall(_WORD_BOUNDARY.sub(" ", name).casefold()))


def _trigrams(text: str) -> set[str]:
    padded = f"^{text}$"
    return {padded[index:index + 3] for index in range(len(padded) - 2)}


def suggest_declarations(
    declarations: Iterable[_Span], spelling: str, *, limit: int = 4, checkpoint: Callable[[], object] | None = None,
) -> tuple[_Span, ...]:
    """Return up to eight suggestions from a caller-supplied declaration stream.

    A qualified spelling matches complete scope components. An initial ``::``
    requires a root-qualified match. Ranking uses identifier words and
    character trigrams. Results remain the original
    declaration records, including byte spans and overload selectors. The
    checkpoint may raise to stop a long scan. This function never opens files.
    """
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("Declaration suggestion limit must be between 1 and 8")
    if not isinstance(spelling, str) or not 0 < len(spelling) <= _NAME_LIMIT:
        return ()
    locator = spelling.partition("(")[0].strip()
    scope, leaf = _scope_and_leaf(locator)
    absolute = locator.startswith("::")
    separator = "::" if "::" in locator else "."
    words = _words(leaf)
    query = "".join(words)
    if len(query) < 3:
        return ()
    query_terms = {word for word in words if len(word) >= 3}
    query_grams = _trigrams(query)
    selected = {}
    for index, declaration in enumerate(declarations):
        if checkpoint is not None and index % 32 == 0:
            checkpoint()
        name, qualified = declaration.name, declaration.qualified_name
        if not (0 < len(name) <= _NAME_LIMIT and 0 < len(qualified) <= _NAME_LIMIT):
            continue
        candidate_scope, _ = _scope_and_leaf(qualified)
        if candidate_scope != scope and (absolute or (scope and not candidate_scope.endswith(separator + scope))):
            continue
        candidate_words = _words(name)
        candidate = "".join(candidate_words)
        if len(candidate) < 3:
            continue
        candidate_terms = {word for word in candidate_words if len(word) >= 3}
        shared = len(query_terms & candidate_terms)
        grams = _trigrams(candidate)
        similarity = 2 * len(grams & query_grams) / (len(grams) + len(query_grams))
        if query == candidate:
            tier = 0
        elif shared and (query_terms <= candidate_terms or candidate_terms <= query_terms):
            tier = 1
        elif min(len(query), len(candidate)) >= 5 and similarity >= 0.50:
            tier = 2
        elif shared and 3 * shared >= len(query_terms | candidate_terms):
            tier = 3
        else:
            continue
        identity = (qualified, getattr(declaration, "selector", None) or "")
        rank = (tier, -shared, -similarity, abs(len(query) - len(candidate)), *identity)
        selected.setdefault(identity, (rank, declaration))
        if len(selected) > limit:
            worst = max(selected, key=lambda key: selected[key][0])
            del selected[worst]
    if checkpoint is not None:
        checkpoint()
    return tuple(declaration for _, declaration in sorted(selected.values(), key=lambda row: row[0]))
