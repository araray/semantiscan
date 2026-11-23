"""Freeze UTF-8 source passages and compare their coordinates in an authorized snapshot."""

from __future__ import annotations

import codecs
import re
from dataclasses import asdict, dataclass

from .exact import _canonical_json, _sha256

_UTF8_BLOCK = 65536
# UTF-8 encodings of str.splitlines() endings. Match CRLF before either character.
_DISPLAY_ASCII = b"\n\r\v\f\x1c\x1d\x1e"
_DISPLAY_MULTIBYTE = (b"\xc2\x85", b"\xe2\x80\xa8", b"\xe2\x80\xa9")
_DISPLAY_ENDINGS = tuple(bytes((end,)) for end in _DISPLAY_ASCII) + _DISPLAY_MULTIBYTE
_DISPLAY_END = re.compile(rb"\r\n|[" + re.escape(_DISPLAY_ASCII) + rb"]|" + b"|".join(_DISPLAY_MULTIBYTE))


def validate_utf8_source(content: bytes) -> None:
    """Check an entire source in bounded blocks, preserving absolute UTF-8 error offsets."""
    if content.isascii():
        return
    decoder = codecs.getincrementaldecoder("utf-8")()
    view = memoryview(content)
    for start in range(0, len(view), _UTF8_BLOCK):
        pending = len(decoder.getstate()[0])
        end = min(start + _UTF8_BLOCK, len(view))
        try:
            decoder.decode(view[start:end], final=end == len(view))
        except UnicodeDecodeError as exc:
            # The public error identifies the offending bytes in the original source.
            base = start - pending
            raise UnicodeDecodeError(
                exc.encoding, content, base + exc.start, base + exc.end, exc.reason
            ) from None


def _byte_column(content: bytes, start: int, end: int, column: int) -> int | None:
    """Locate one Unicode column in a validated row without decoding its entire prefix."""
    if column > end - start:
        return None
    if not column:
        return start
    while start < end:
        stop = min(start + min(column, _UTF8_BLOCK), end)
        # End the block on the boundary of the scalar crossing its final byte.
        while stop < end and content[stop] & 0xC0 == 0x80:
            stop += 1
        fragment = content[start:stop].decode("utf-8")
        if column <= len(fragment):
            return start + len(fragment[:column].encode("utf-8"))
        column -= len(fragment)
        start = stop
    return None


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
        validate_utf8_source(content)
        separators = _DISPLAY_END.finditer(content)
        row_start = start = 0
        for number in range(1, last + 1):
            if row_start >= len(content):
                raise ValueError("Display window exceeds source rows")
            separator = next(separators, None)
            row_end = separator.start() if separator else len(content)
            if number == first:
                start = _byte_column(content, row_start, row_end, first_column)
                if start is None:
                    raise ValueError("Starting column exceeds its row")
            if number == last:
                end = _byte_column(content, row_start, row_end, end_column)
                if end is None or end <= start:
                    raise ValueError("Display window has no valid ending column")
                selected = str(memoryview(content)[start:end], "utf-8")
                return cls(source, revision, start, end, selected)
            row_start = separator.end() if separator else len(content)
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
