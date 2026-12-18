from triage.ner.silver import Extractor, ner_text

CLASSES = [
    "Node",
    "Node2D",
    "Timer",
    "Control",
    "Image",
    "TileMap",
    "CharacterBody2D",
    "OS",
    "int",
]
X = Extractor(CLASSES)


def got(title: str, body: str) -> dict[str, list[str]]:
    doc = ner_text(title, body)
    out: dict[str, list[str]] = {}
    for s in X.extract(title, body):
        out.setdefault(s.label, []).append(s.text(doc))
    return out


MODERN = (
    "### Tested versions\n\nReproducible in v4.4.1.stable.official [49a5bc7b6]\n\n"
    "### System information\n\nGodot v4.4.1.stable - Windows 11 (build 22621) - Multi-window, "
    "1 monitor - Vulkan (Forward+) - dedicated NVIDIA GeForce RTX 4060 Laptop GPU "
    "(NVIDIA; 31.0.15.3713) - 13th Gen Intel(R) Core(TM) i7-13700H (20 Threads)\n\n"
    "### Issue description\n\nCrash in CharacterBody2D.move_and_slide\n"
    'ERROR: Condition "x" is true. Returning: false\n   at: foo (core/a.cpp:12)\n'
)


def test_modern_template_fields() -> None:
    r = got("Crash on save", MODERN)
    assert r["VERSION"] == ["v4.4.1.stable.official", "v4.4.1.stable"]
    assert r["OS"] == ["Windows 11 (build 22621)"]
    assert r["RENDERER"] == ["Vulkan (Forward+)"]
    assert r["GPU"] == ["NVIDIA GeForce RTX 4060 Laptop GPU"]
    # the error span is the first line only, not the "at:" line
    assert r["ERROR_MESSAGE"] == ['ERROR: Condition "x" is true. Returning: false']
    assert r["COMPONENT"] == ["CharacterBody2D"]


def test_old_bold_fields_and_empty_fields() -> None:
    old = (
        "**Godot version:** 3.0.2\r\n**OS/device including version:** Windows 10 Pro 64 bit, "
        "geForce 1080, latest nVidia driver\r\n**Issue description:**\r\nText\r\n"
    )
    # "geForce 1080" is not matched: a documented recall limit
    assert got("t", old) == {"VERSION": ["3.0.2"], "OS": ["Windows 10"]}
    empty = "**Godot version:**\r\n**OS/device including version:**\r\n**Issue description:**\r\nx"
    assert got("t", empty) == {}


def test_free_form_fields() -> None:
    body = "### Godot version\n\n4.0 beta 16\n\n### System information\n\nLinux Mint 19, GTX 1060\n"
    r = got("t", body)
    assert r["VERSION"] == ["4.0 beta 16"]
    assert r["OS"] == ["Linux Mint"]
    assert r["GPU"] == ["GTX 1060"]


def test_entities_are_read_only_inside_their_fields() -> None:
    text = "no template here, but Windows 11 and Vulkan and 4.3 are mentioned"
    assert got("Windows 10 and 4.2", text) == {}


def test_error_lines() -> None:
    body = (
        'text\nSCRIPT ERROR: Parse Error: Identifier "x" not declared\n'
        "  at: GDScript::reload\nWARNING: x\nUSER ERROR: bad"
    )
    r = got("t", body)
    assert r["ERROR_MESSAGE"] == [
        'SCRIPT ERROR: Parse Error: Identifier "x" not declared',
        "USER ERROR: bad",
    ]


def test_component_precision_rules() -> None:
    body = "The Timer node fires. Control the player. `Image` is null.\nextends Node\nNode.cpp\n"
    r = got("TileMap breaks", body)
    # not the word "Control", not the file name "Node.cpp"
    assert r["COMPONENT"] == ["TileMap", "Timer", "Image", "Node"]
    assert got("t", "Node2D is fine")["COMPONENT"] == ["Node2D"]  # strong name, whole word only


def test_spans_never_overlap_and_error_wins_over_component() -> None:
    body = "ERROR: Node2D failed\n"
    doc = ner_text("t", body)
    spans = X.extract("t", body)
    assert [s.label for s in spans] == ["ERROR_MESSAGE"]
    assert spans[0].text(doc) == "ERROR: Node2D failed"
    for a, b in zip(spans, spans[1:], strict=False):
        assert a.end <= b.start


def test_ambiguous_class_names_need_code_context() -> None:
    plain = "### Godot version\n\n4.2\n\nOS: Windows, the OS is fine, int is a type"
    assert "COMPONENT" not in got("t", plain)
    assert got("t", "call OS.get_name() or `OS` here")["COMPONENT"] == ["OS", "OS"]
