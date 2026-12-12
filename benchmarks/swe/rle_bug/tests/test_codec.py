from rle import decode, encode


def test_encode_basic():
    assert encode("aaabcc") == [("a", 3), ("b", 1), ("c", 2)]


def test_single_char():
    assert encode("z") == [("z", 1)]


def test_empty():
    assert encode("") == []


def test_roundtrip():
    for s in ["", "a", "aabbbc", "xxxxxxxxxx", "abcabc"]:
        assert decode(encode(s)) == s
