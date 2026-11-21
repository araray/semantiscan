"""Freeze UTF-8 source passages and compare their coordinates in an authorized snapshot."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .exact import _canonical_json, _sha256


@dataclass(frozen=True, slots=True)
class SourcePassage:
    """Bytes actually selected from one revision of a named source."""

    source: str
    revision: str
    start: int
    end: int
    text: str

    def __post_init__(self) -> None:
        if not self.source or not self.revision or not isinstance(self.text, str):
            raise ValueError("A passage requires a source, revision and UTF-8 text")
        if (
            type(self.start) is not int
            or type(self.end) is not int
            or not 0 <= self.start < self.end
        ):
            raise ValueError("Invalid passage byte span")
        if len(self.text.encode()) != self.end - self.start:
            raise ValueError("Passage text differs from its byte span")

    @property
    def entry_id(self) -> str:
        return _sha256(_canonical_json({"schema": "semantiscan.source-passage.v1", **asdict(self)}))

    @property
    def content_sha256(self) -> str:
        return _sha256(self.text.encode())

    @classmethod
    def from_lines(
        cls, source: str, revision: str, content: bytes, first: int, last: int
    ) -> SourcePassage:
        """Select inclusive one-based LF lines. Preserve CRLF and a missing final newline."""
        if type(first) is not int or type(last) is not int or not 1 <= first <= last:
            raise ValueError("Invalid source line range")
        start = 0
        end = 0
        for line in range(1, last + 1):
            if end >= len(content):
                raise ValueError("Line range exceeds the source")
            if line == first:
                start = end
            newline = content.find(b"\n", end)
            end = len(content) if newline < 0 else newline + 1
        return cls(source, revision, start, end, content[start:end].decode("utf-8"))

    @classmethod
    def from_display_window(
        cls, source: str, revision: str, content: bytes, first: int, last: int,
        first_column: int, end_column: int,
    ) -> SourcePassage:
        """Map Python splitlines() rows and half-open code-point columns to exact UTF-8 bytes.

        Include original separators between rows. Exclude the final row's terminator.
        The two columns belong to the first and last row respectively.
        """
        if any(type(n) is not int for n in (first, last, first_column, end_column)) or not (
            1 <= first <= last and first_column >= 0 and end_column >= 0
        ):
            raise ValueError("Invalid source display window")
        text = content.decode("utf-8")
        separators = re.finditer(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]", text)
        row_start = start = 0
        for number in range(1, last + 1):
            if row_start >= len(text):
                raise ValueError("Display window exceeds source rows")
            separator = next(separators, None)
            row_end = separator.start() if separator else len(text)
            if number == first:
                if first_column > row_end - row_start:
                    raise ValueError("Starting column exceeds its row")
                start = row_start + first_column
            if number == last:
                if end_column > row_end - row_start or row_start + end_column <= start:
                    raise ValueError("Display window has no valid ending column")
                selected = text[start : row_start + end_column]
                byte_start = len(text[:start].encode())
                return cls(source, revision, byte_start, byte_start + len(selected.encode()), selected)
            row_start = separator.end() if separator else len(text)
        raise ValueError("Invalid source display window")

    def locate_quote(self, quote: str, *, offset: int | None = None) -> SourcePassage:
        """Bind a literal quote within these admitted bytes, preserving absolute source coordinates."""
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError("A source quote requires nonempty text")
        content, wanted = self.text.encode(), quote.encode()
        if offset is None:
            offset = content.find(wanted)
            if offset >= 0 and content.find(wanted, offset + 1) >= 0:
                raise ValueError("Repeated source quote requires its UTF-8 byte offset")
        if (
            type(offset) is not int
            or offset < 0
            or content[offset : offset + len(wanted)] != wanted
        ):
            raise ValueError("Source quote does not match the admitted passage")
        start = self.start + offset
        return SourcePassage(self.source, self.revision, start, start + len(wanted), quote)

    def compare(
        self, *, granted: bool, current: bytes | None = None, revision: str | None = None
    ) -> dict:
        """Compare only within this source. Withholding a grant hides all current metadata."""
        result = {"entry_id": self.entry_id}
        if not granted:
            return {**result, "status": "withdrawn"}
        if current is None and revision is None:
            return {**result, "status": "missing"}
        if not revision or not isinstance(current, bytes):
            raise ValueError("Provide the bytes and revision of the same current source")
        result["revision"] = revision
        original = self.text.encode()
        if current[self.start : self.end] == original:
            return {**result, "status": "unchanged", "start": self.start, "end": self.end}
        position = current.find(original)
        if position < 0:
            return {**result, "status": "changed"}
        if current.find(original, position + 1) >= 0:
            return {**result, "status": "ambiguous"}
        return {
            **result,
            "status": "reanchored",
            "start": position,
            "end": position + len(original),
        }
