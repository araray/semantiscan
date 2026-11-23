"""Select and compare exact evidence while consuming an immutable byte stream."""

from __future__ import annotations

import codecs
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .passages import _DISPLAY_END, _DISPLAY_ENDINGS, SourcePassage

SOURCE_BLOCK_BYTES = 64 * 1024
_LF = re.compile(rb"\n")


class SourceLimit(ValueError):
    """The input or retained text exceeds a declared byte limit."""


class SourceNotText(ValueError):
    """A source contains a NUL byte."""


class SourceChanged(ValueError):
    """The expected raw source revision did not match the complete input."""


@dataclass(frozen=True, slots=True)
class PassageWindow:
    """Inclusive LF lines, or display lines with half-open code-point columns."""

    first: int
    last: int
    first_column: int | None = None
    end_column: int | None = None

    def __post_init__(self) -> None:
        if type(self.first) is not int or type(self.last) is not int or not 1 <= self.first <= self.last:
            raise ValueError("Invalid source line range")
        if self.first_column is not None or self.end_column is not None:
            if any(type(column) is not int or column < 0 for column in (self.first_column, self.end_column)):
                raise ValueError("Invalid source display columns")


@dataclass(frozen=True, slots=True)
class ScannedSource:
    revision: str
    passages: tuple[SourcePassage, ...]
    comparisons: tuple[dict, ...]


@dataclass(slots=True)
class _Point:
    column: int | None
    position: int | None = None


class _RowScan:
    def __init__(self, separator: re.Pattern[bytes], endings: tuple[bytes, ...]):
        self.separator = separator
        self.endings = endings
        self.points: dict[int, list[_Point]] = defaultdict(list)
        self.row = 1
        self.column = 0
        self.open_row = False

    def add(self, row: int, column: int | None) -> _Point:
        point = _Point(column)
        self.points[row].append(point)
        return point

    def _piece(self, text: bytes, offset: int, end: int | None) -> None:
        pending = self.points.get(self.row)
        if not pending:
            return
        decoded = text.decode("utf-8") if any(point.column is not None for point in pending) else ""
        following = []
        for point in pending:
            if point.column is None:
                point.position = end
            elif point.column <= self.column + len(decoded):
                point.position = offset + len(decoded[:point.column - self.column].encode("utf-8"))
            if point.position is None:
                following.append(point)
        self.column += len(decoded)
        if following:
            self.points[self.row] = following
        else:
            del self.points[self.row]

    def feed(self, block: bytes, offset: int, *, final: bool) -> None:
        if not self.points:
            return
        first = min(self.points)
        if block and self.row < first:
            breaks = sum(block.count(ending) for ending in self.endings)
            if self.separator is _DISPLAY_END:
                breaks -= block.count(b"\r\n")
            if self.row + breaks < first:
                # The whole block precedes the next requested row.
                self.row += breaks
                self.column = 0
                self.open_row = not block.endswith(self.endings)
                return
        start = 0
        for sep in self.separator.finditer(block):
            if self.row in self.points:
                self._piece(block[start:sep.start()], offset + start, offset + sep.end())
                # An unresolved column on a completed row is invalid.
                self.points.pop(self.row, None)
                if not self.points:
                    return
            self.row += 1
            self.column = 0
            start = sep.end()
        self.open_row = start < len(block) or (start == 0 and self.open_row)
        if self.open_row and self.row in self.points:
            self._piece(block[start:], offset + start, offset + len(block) if final else None)


class _Comparison:
    def __init__(self, original: SourcePassage):
        self.original = original
        self.needle = original.text.encode("utf-8")
        self.matches: list[int] = []
        self.exact = False

    def feed(self, data: bytes, start: int, fresh: int) -> None:
        if self.exact:
            return
        index = self.original.start - start
        if index >= 0 and data.startswith(self.needle, index):
            self.exact = True
            return
        # Only count matches touching new bytes. Advance one byte for overlaps.
        index = max(0, fresh - start - len(self.needle) + 1)
        while len(self.matches) < 2:
            index = data.find(self.needle, index)
            if index < 0:
                break
            self.matches.append(index + start)
            index += 1

    def result(self, revision: str) -> dict:
        result = {"entry_id": self.original.entry_id, "revision": revision}
        if self.exact:
            return {**result, "status": "unchanged", "start": self.original.start, "end": self.original.end}
        if len(self.matches) == 1:
            start = self.matches[0]
            return {**result, "status": "reanchored", "start": start, "end": start + len(self.needle)}
        return {**result, "status": "ambiguous" if self.matches else "changed"}


class _SelectedBytes:
    def __init__(self, limit: int):
        self.limit = limit
        self.size = 0
        self.parts: list[tuple[int, bytes]] = []

    def collect(self, block: bytes, offset: int, points: list[tuple[_Point, _Point]]) -> None:
        end_of_block = offset + len(block)
        intervals: list[tuple[int, int]] = []
        for left, right in points:
            if left.position is not None:
                start = max(offset, left.position)
                end = min(end_of_block, right.position if right.position is not None else end_of_block)
                if start < end:
                    intervals.append((start, end))
        merged: list[tuple[int, int]] = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                first, last = merged[-1]
                merged[-1] = (first, max(last, end))
            else:
                merged.append((start, end))
        for start, end in merged:
            self.size += end - start
            if self.size > self.limit:
                raise SourceLimit("Selected source passages exceed their byte limit")
            self.parts.append((start, block[start - offset:end - offset]))

    def passages(self, source: str, revision: str, points: list[tuple[_Point, _Point]]) -> tuple[SourcePassage, ...]:
        spans: dict[tuple[int, int], SourcePassage] = {}
        size = 0
        for left, right in points:
            start, end = left.position, right.position
            if start is None or end is None or end <= start:
                raise ValueError("Source window exceeds its rows or columns, or is empty")
            if (start, end) in spans:
                continue
            size += end - start
            if size > self.limit:
                raise SourceLimit("Selected source passages exceed their byte limit")
            content = b"".join(data[max(0, start - pos):end - pos] for pos, data in self.parts
                               if pos < end and pos + len(data) > start)
            spans[start, end] = SourcePassage(source, revision, start, end, content.decode("utf-8"))
        return tuple(spans[left.position, right.position] for left, right in points)


def scan_source(
    source: str, revision: str, chunks: Iterable[bytes], *,
    windows: Sequence[PassageWindow] = (), comparisons: Sequence[SourcePassage] = (),
    input_limit: int, passage_limit: int, expected_revision: str | None = None,
) -> ScannedSource:
    """Consume blocks of at most 64 KiB and return evidence only after successful EOF.

    The caller owns the stream lifetime and verifies the external object identity.
    The result includes the raw SHA-256 revision for checking worker evidence.
    """
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    display, lf = _RowScan(_DISPLAY_END, _DISPLAY_ENDINGS), _RowScan(_LF, (b"\n",))
    points = []
    for window in windows:
        if window.first_column is None:
            points.append((lf.add(window.first, 0), lf.add(window.last, None)))
        else:
            points.append((display.add(window.first, window.first_column), display.add(window.last, window.end_column)))
    selected = _SelectedBytes(passage_limit)
    probes = [_Comparison(original) for original in comparisons]
    overlap_bytes = max((len(probe.needle) - 1 for probe in probes), default=0)
    if overlap_bytes >= passage_limit:
        raise SourceLimit("Compared source passage exceeds its byte limit")
    overlap = pending_cr = b""
    offset = size = 0
    for raw in chunks:
        size += len(raw)
        if len(raw) > SOURCE_BLOCK_BYTES or size > input_limit:
            raise SourceLimit("Source stream exceeds its byte limit")
        if b"\0" in raw:
            raise SourceNotText("Citation requires a text file")
        digest.update(raw)
        if probes:
            data = overlap + raw
            fresh = size - len(raw)
            for probe in probes:
                probe.feed(data, fresh - len(overlap), fresh)
            overlap = data[-overlap_bytes:] if overlap_bytes else b""
        block = pending_cr + decoder.decode(raw).encode("utf-8")
        # One byte of lookahead makes CRLF a single display separator across blocks.
        pending_cr = block[-1:] if block.endswith(b"\r") else b""
        if pending_cr:
            block = block[:-1]
        for scanner in (lf, display):
            scanner.feed(block, offset, final=False)
        selected.collect(block, offset, points)
        offset += len(block)
    block = pending_cr + decoder.decode(b"", final=True).encode("utf-8")
    for scanner in (lf, display):
        scanner.feed(block, offset, final=True)
    selected.collect(block, offset, points)
    observed = "sha256:" + digest.hexdigest()
    if expected_revision is not None and observed != expected_revision:
        raise SourceChanged("The raw source revision changed")
    return ScannedSource(
        observed, selected.passages(source, revision, points),
        tuple(probe.result(revision) for probe in probes),
    )
