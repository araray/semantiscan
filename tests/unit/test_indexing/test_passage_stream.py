import hashlib
import tracemalloc
from itertools import repeat

import pytest

from semantiscan.indexing.passage_stream import (
    SOURCE_BLOCK_BYTES,
    PassageWindow,
    SourceChanged,
    SourceLimit,
    SourceNotText,
    scan_source,
)
from semantiscan.indexing.passages import SourcePassage


@pytest.mark.parametrize("block_size", [1, 2, 3, 7, 37, 65536])
def test_stream_preserves_inclusive_lines_display_windows_and_overlapping_quotes(block_size):
    content = "é old\r\nα😀old\u2028\r\nnew\vあ\x85old aaaa\nfinal".encode()
    ranges = [(1, 2), (2, 2), (3, 3), (4, 4, 0, 3), (2, 6, 1, 3), (1, 4, 0, 1)]
    expected = tuple(
        (SourcePassage.from_lines if len(coords) == 2 else SourcePassage.from_display_window)(
            "file", "current", content, *coords,
        ) for coords in ranges
    )
    old = tuple(SourcePassage("file", "old", pos, pos + len(text.encode()), text)
                for pos, text in [(0, "é old"), (9, "😀old"), (0, "old"), (0, "aaa"), (1, "final"), (0, "missing")])
    blocks = (content[i:i + block_size] for i in range(0, len(content), block_size))
    result = scan_source("file", "current", blocks, windows=[PassageWindow(*coords) for coords in ranges],
                         comparisons=old, input_limit=1024, passage_limit=1024)
    assert result.passages == expected
    assert result.comparisons == tuple(p.compare(granted=True, current=content, revision="current") for p in old)
    assert result.revision == "sha256:" + hashlib.sha256(content).hexdigest()


def test_stream_checks_limits_and_late_failures_before_publication():
    def run(*blocks, limit=32, retained=32, expected_revision=None):
        return scan_source("file", "current", blocks, windows=[PassageWindow(1, 1)],
                           input_limit=limit, passage_limit=retained, expected_revision=expected_revision)

    assert run(b"line\n", b"end", limit=8, retained=5).passages[0].text == "line\n"
    with pytest.raises(SourceLimit):
        run(b"line\n", b"end", limit=7)
    with pytest.raises(SourceLimit):
        run(b"line\n", b"end", retained=4)
    with pytest.raises(SourceNotText):
        run(b"line\n", b"\0")
    with pytest.raises(UnicodeDecodeError):
        run(b"line\n", b"\xe2\x80")
    with pytest.raises(SourceChanged):
        run(b"line\n", expected_revision="sha256:" + "0" * 64)

    def failed():
        yield b"could have selected this\n"
        raise OSError("late source failure")

    with pytest.raises(OSError, match="late source failure"):
        scan_source("file", "current", failed(), windows=[PassageWindow(1, 1)],
                    input_limit=32, passage_limit=32)


def test_stream_shares_overlapping_bytes_and_interns_identical_spans():
    result = scan_source("file", "current", [b"abc", b"def"], windows=[
        PassageWindow(1, 1), PassageWindow(1, 1, 0, 6),
    ], input_limit=6, passage_limit=6)
    assert result.passages[0] is result.passages[1]
    with pytest.raises(SourceLimit):
        scan_source("file", "current", [b"abcdef"], windows=[
            PassageWindow(1, 1, 0, 4), PassageWindow(1, 1, 2, 6),
        ], input_limit=6, passage_limit=6)


def test_large_stream_selects_late_columns_with_bounded_memory():
    large = b"x" * SOURCE_BLOCK_BYTES
    prefix = len(large) * 512

    def chunks():
        yield from repeat(large, 512)
        yield "😀\u2028cité\r\n".encode()

    tracemalloc.start()
    try:
        result = scan_source("file", "current", chunks(), windows=[
            PassageWindow(1, 1, prefix - 1, prefix + 1), PassageWindow(2, 2, 0, 4),
        ], input_limit=prefix + 64, passage_limit=16)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2 * 1024 * 1024
    assert [(p.start, p.text) for p in result.passages] == [(prefix - 1, "x😀"), (prefix + 7, "cité")]


def test_dense_64_mib_prefix_preserves_lf_and_display_rows():
    block = b"x\n" * (SOURCE_BLOCK_BYTES // 2)
    count = 1024
    size = len(block) * count
    rows = size // 2
    result = scan_source("file", "current", repeat(block, count), windows=[
        PassageWindow(rows, rows), PassageWindow(rows, rows, 0, 1),
    ], input_limit=size, passage_limit=3)
    assert [(p.start, p.end, p.text) for p in result.passages] == [
        (size - 2, size, "x\n"), (size - 2, size - 1, "x"),
    ]
