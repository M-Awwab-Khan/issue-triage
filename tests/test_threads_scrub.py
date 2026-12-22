from triage.threads import scrub as s


def test_pseudonyms_stable_and_reporter():
    names = s.pseudonyms(["bob_dev", None, "alice", "bob_dev", "carol"], reporter="issueguy")
    assert names == {"issueguy": "Reporter", "bob_dev": "User1", "alice": "User2", "carol": "User3"}


def test_logins_and_mentions():
    names = s.pseudonyms(["alice-dev", "alice"], reporter="mallory")
    text = (
        "@alice-dev thanks, as alice said, see github.com/alice-dev"
        " and cc @someoneelse; mallory too"
    )
    out = s.scrub(text, names)
    assert "alice" not in out and "mallory" not in out
    assert "@User1" in out and "github.com/User1" in out and "@user" in out
    assert "User2 said" in out and "Reporter too" in out


def test_email_ip_paths_tokens():
    text = (
        "mail me at jane.doe+godot@example.com, host 192.168.0.12, "
        r"file C:\Users\JaneDoe\proj\a.gd and /home/jdoe/.cache/x, "
        "token ghp_abcdefghijklmnopqrstuvwxyz0123456789 and Bearer abcdefghijklmnopqrstuvwx1234"
    )
    out = s.scrub(text, {})
    for leak in ("jane.doe", "192.168", "JaneDoe", "jdoe", "ghp_", "abcdefghijklmnop"):
        assert leak not in out
    assert "[EMAIL]" in out and "[IP]" in out and "[SECRET]" in out
    assert r"C:\Users\[USER]\proj\a.gd" in out and "/home/[USER]/.cache/x" in out


def test_version_numbers_and_code_survive():
    text = "Godot 4.2.1 and 3.5.2.stable crash in Node2D.move_and_slide() at res://a.gd:12"
    assert s.scrub(text, {}) == text


def test_short_or_common_logins_only_as_mentions():
    names = s.pseudonyms(["test", "ab"])
    out = s.scrub("this is a test by ab; @test and @ab please", names)
    assert out.startswith("this is a test by ab;")  # ordinary words stay
    assert "@User1" in out and "@User2" in out


def test_missing_logins_from_pandas_are_ignored():
    names = s.pseudonyms([float("nan"), None, "", "carol"], reporter=None)
    assert names == {"carol": "User1"}


def test_gdscript_annotations_are_not_mentions():
    text = "use @export var speed = 1 and @onready var n = $Node, ask @someone"
    out = s.scrub(text, {})
    assert "@export var" in out and "@onready var" in out and "@user" in out
    assert "someone" not in out


def test_annotations_with_an_underscore_are_not_taken_for_a_login() -> None:
    # "@warning_ignore" used to match as the mention "@warning" and come out as "@user_ignore"
    text = '@warning_ignore("unused_variable") @static_unload @export_range(0, 1) @someone'
    out = s.scrub(text, {})
    assert "@warning_ignore" in out and "@static_unload" in out and "@export_range" in out
    assert "@someone" not in out and "@user" in out
