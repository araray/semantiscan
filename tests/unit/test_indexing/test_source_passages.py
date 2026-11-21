import pytest

from semantiscan.indexing import SourcePassage


def test_freeze_and_compare_utf8_crlf_and_overlapping_matches():
    before = "β\r\nété".encode()
    span = SourcePassage.from_lines("doc", "b1", before, 2, 2)
    assert (span.start, span.end, span.text) == (4, 9, "été")
    same = span.compare(granted=True, current=before + b"!", revision="b2")
    assert same == {
        "entry_id": span.entry_id,
        "status": "unchanged",
        "revision": "b2",
        "start": 4,
        "end": 9,
    }
    moved = span.compare(granted=True, current=b" " + before, revision="b3")
    assert (moved["status"], moved["start"], moved["end"]) == ("reanchored", 5, 10)
    assert span.compare(granted=True, current=b"new", revision="b4")["status"] == "changed"
    assert span.compare(granted=True)["status"] == "missing"
    assert span.compare(granted=False, current=before, revision="private") == {
        "entry_id": span.entry_id,
        "status": "withdrawn",
    }
    repeated = SourcePassage("a", "b", 0, 3, "aaa")
    assert repeated.compare(granted=True, current=b"baaaa", revision="c")["status"] == "ambiguous"
    assert SourcePassage.from_lines("doc", "b1", before, 1, 1).text == "β\r\n"


@pytest.mark.parametrize(
    "data, first, last", [(b"", 1, 1), (b"x\n", 2, 2), (b"x", 0, 1), (b"x", 2, 1), (b"\xff", 1, 1)]
)
def test_require_a_real_utf8_span(data, first, last):
    with pytest.raises(ValueError):
        SourcePassage.from_lines("doc", "v1", data, first, last)


def test_literal_quote_requires_the_correct_utf8_bytes_and_unique_position():
    span = SourcePassage("doc", "v1", 30, 41, "é xx é xx")
    with pytest.raises(ValueError, match="Repeated"):
        span.locate_quote("xx")
    with pytest.raises(ValueError, match="does not match"):
        span.locate_quote("é", offset=1)
    selected = span.locate_quote("xx", offset=9)
    assert (selected.start, selected.end, selected.text) == (39, 41, "xx")
    assert span.locate_quote("xx é").start == 33


def test_display_window_maps_unicode_columns_and_original_mixed_separators():
    content = "é\x85α😀old\r\nnew\u2028終\r".encode()
    span = SourcePassage.from_display_window("rules", "v1", content, 2, 4, 1, 1)
    assert span.text == "😀old\r\nnew\u2028終"
    assert content[span.start:span.end] == span.text.encode()
    assert SourcePassage.from_display_window("rules", "v1", content, 2, 2, 1, 2).text == "😀"
    for coordinates in [(2, 2, 4, 2), (5, 5, 0, 1), (2, 3, 6, 1), (1, 1, 0, 4)]:
        with pytest.raises(ValueError):
            SourcePassage.from_display_window("rules", "v1", content, *coordinates)
