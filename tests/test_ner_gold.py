import pytest

from triage.ner import gold


def test_resolve_nth_and_all():
    doc = "Vulkan crash. Works on Vulkan, not on OpenGL3."
    s = gold.resolve_spans(doc, [{"label": "RENDERER", "text": "Vulkan", "nth": "all"}])
    assert [(a, b) for _, a, b in s] == [(0, 6), (23, 29)]
    s = gold.resolve_spans(doc, [{"label": "RENDERER", "text": "Vulkan", "nth": 2}])
    assert s == [("RENDERER", 23, 29)]


def test_word_boundary():
    # "4.2" must not match inside "14.2"
    doc = "build 14.2 vs 4.2"
    s = gold.resolve_spans(doc, [{"label": "VERSION", "text": "4.2", "nth": 1}])
    assert s == [("VERSION", 14, 17)]


def test_errors():
    doc = "Godot 4.2 on Windows"
    with pytest.raises(ValueError, match="not found"):
        gold.resolve_spans(doc, [{"label": "OS", "text": "Linux"}])
    with pytest.raises(ValueError, match="unknown label"):
        gold.resolve_spans(doc, [{"label": "CPU", "text": "Windows"}])
    with pytest.raises(ValueError, match="overlap"):
        gold.resolve_spans(
            doc,
            [{"label": "VERSION", "text": "Godot 4.2"}, {"label": "VERSION", "text": "4.2"}],
        )
    with pytest.raises(ValueError, match="occurrence"):
        gold.resolve_spans(doc, [{"label": "OS", "text": "Windows", "nth": 2}])


def test_utf16_roundtrip_with_emoji():
    doc = "crash 😀 on Windows"
    ((label, a, b),) = gold.resolve_spans(doc, [{"label": "OS", "text": "Windows"}])
    assert (label, doc[a:b]) == ("OS", "Windows")
    task = gold.to_label_studio(7, doc, [(label, a, b)], who="t")
    v = task["annotations"][0]["result"][0]["value"]
    assert v["start"] == a + 1  # the emoji is two UTF-16 units but one code point
    assert gold.from_label_studio(task) == [(label, a, b)]


def test_normalize():
    assert gold.normalize_text("a\r\nb\rc") == "a\nb\nc"
