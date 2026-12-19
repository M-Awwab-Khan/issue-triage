import pytest

from triage.ner import tokcls as t


def test_strip_headers_shifts_spans():
    text = "title\n\n### Godot version\n\n4.2.1\n\n### System information\n\nWindows 10\n"
    spans = [
        ("VERSION", text.index("4.2.1"), text.index("4.2.1") + 5),
        ("OS", text.index("Windows"), text.index("Windows") + 10),
    ]
    new, sp = t.strip_headers(text, spans)
    assert "###" not in new
    assert [(lab, new[a:b]) for lab, a, b in sp] == [("VERSION", "4.2.1"), ("OS", "Windows 10")]


def test_strip_headers_no_headers_is_identity_and_crossing_raises():
    assert t.strip_headers("plain", [("OS", 0, 5)]) == ("plain", [("OS", 0, 5)])
    with pytest.raises(ValueError):
        t.strip_headers("# head\nbody", [("OS", 2, 9)])


def test_token_labels_bio():
    #          Godot  4.2   on   Windows 10
    offsets = [(0, 0), (0, 5), (5, 9), (9, 12), (12, 20), (20, 23), (0, 0)]
    spans = [("VERSION", 6, 9), ("OS", 13, 23)]
    tags = [t.TAGS[i] if i >= 0 else None for i in t.token_labels(offsets, spans)]
    assert tags == [None, "O", "B-VERSION", "O", "B-OS", "I-OS", None]


def test_windows_cover_everything_with_overlap():
    assert t.make_windows(5, 10, 2) == [(0, 5)]
    w = t.make_windows(25, 10, 3)
    assert w[0] == (0, 10) and w[-1][1] == 25
    assert all(b - a <= 10 for a, b in w)
    assert all(w[i + 1][0] == w[i][1] - 3 for i in range(len(w) - 2))
    covered = {i for a, b in w for i in range(a, b)}
    assert covered == set(range(25))


def test_decode_roundtrip_and_trim():
    text = "Windows 10 and Vulkan"
    offsets = [(0, 7), (7, 10), (10, 14), (14, 21)]  # tokens carry their leading space
    ids = [t.TAG_ID["B-OS"], t.TAG_ID["I-OS"], t.TAG_ID["O"], t.TAG_ID["B-RENDERER"]]
    assert t.decode_spans(text, offsets, ids) == [("OS", 0, 10), ("RENDERER", 15, 21)]
    # an I- tag with no open entity starts one
    assert t.decode_spans(text, offsets[:1], [t.TAG_ID["I-OS"]]) == [("OS", 0, 7)]
    # a type change inside a run closes the first entity
    ids2 = [t.TAG_ID["B-OS"], t.TAG_ID["I-VERSION"], 0, 0]
    assert t.decode_spans(text, offsets, ids2) == [("OS", 0, 7), ("VERSION", 8, 10)]


def test_real_tokenizer_roundtrip():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "answerdotai/ModernBERT-base", local_files_only=True
        )
    except Exception:
        pytest.skip("ModernBERT tokenizer not cached")
    text = "Godot v4.2.1.stable on Windows 10 with Vulkan (Forward+) and Node2D 😀 crash"

    def sp(label, word):
        a = text.index(word)
        return (label, a, a + len(word))

    spans = [
        sp("VERSION", "v4.2.1.stable"),
        sp("OS", "Windows 10"),
        sp("RENDERER", "Vulkan"),
        sp("COMPONENT", "Node2D"),
    ]
    items = t.encode_windows(tok, text, spans, size=512, stride=128)
    assert len(items) == 1
    it = items[0]
    pred = [x if x >= 0 else 0 for x in it["labels"]]
    got = t.decode_spans(text, it["offsets"], pred)
    assert [(label, text[a:b]) for label, a, b in got] == [
        (label, text[a:b]) for label, a, b in spans
    ]
