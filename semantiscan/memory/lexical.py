"""Local word matching for recall when vector retrieval supplies no candidates."""

import re
import unicodedata
from typing import NamedTuple

_WORD = re.compile(r"[^\W_]+")
_COMMON = frozenset(
    "a an about and are as at be by can could did do does for from how i in is it of on or please "
    "should that the their this to was we were what when where which who will with would you your "
    "ao aos algum como com da das de do dos e ela ele em era é esse esta este eu foi isso isto na "
    "nas no nos o os ou para pela pelo por qual quando que se sem sua um uma você".split()
)


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text.casefold()))


def memory_query_words(text: str) -> tuple[str, ...]:
    words = _words(text)
    if len(words) == 1:
        return tuple(words)
    return tuple(word for word in dict.fromkeys(words) if word not in _COMMON)[:32]


class MemoryLexicalMatch(NamedTuple):
    score: float
    matched_words: frozenset[str]


def memory_lexical_match(words: tuple[str, ...], text: str, summary: str) -> MemoryLexicalMatch:
    """Report the score and the normalized query words that the record covers."""
    if not words:
        return MemoryLexicalMatch(0.0, frozenset())
    body_tokens, summary_tokens = _words(text), _words(summary)
    query = frozenset(words)
    matched = query.intersection(body_tokens) | query.intersection(summary_tokens)
    if not matched:
        return MemoryLexicalMatch(0.0, matched)
    coverage = len(matched) / len(words)
    if coverage == 1:
        phrase = f" {' '.join(words)} "
        if any(phrase in f" {' '.join(tokens)} " for tokens in (body_tokens, summary_tokens)):
            return MemoryLexicalMatch(1.0, matched)
    return MemoryLexicalMatch(0.8 * coverage, matched)


def memory_lexical_score(words: tuple[str, ...], text: str, summary: str) -> float:
    """Weighted word coverage with a bonus for an adjacent phrase in either field."""
    return memory_lexical_match(words, text, summary).score
