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
