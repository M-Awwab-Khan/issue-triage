from triage.threads import judge as j


def test_render_summary_has_no_citation_numbers():
    d = {
        "problem": "P",
        "findings": [{"claim": "c1", "comments": [3, 4]}],
        "status": "open",
        "next_step": "",
    }
    t = j.render_summary(d)
    assert t == "Problem: P\n- c1\nStatus: open" and "3" not in t


def test_comments_by_number_splits_multiline_comments():
    th = "[0] Reporter: T\nbody\n[1] User1: a\nmore\n[3] User2: b"
    out = j.comments_by_number(th)
    assert sorted(out) == [0, 1, 3] and out[1] == "[1] User1: a\nmore"


def test_parse_rubric_and_claim():
    ok = (
        '{"faithfulness_reason":"r","faithfulness":4,"coverage_reason":"r","coverage":3,'
        '"concision_reason":"r","concision":5}'
    )
    assert j.parse_rubric(ok) == {"faithfulness": 4, "coverage": 3, "concision": 5}
    assert j.parse_rubric('{"faithfulness":9}') is None and j.parse_rubric("x") is None
    assert j.parse_claim('{"reason":"r","verdict":"partial"}') == "partial"
    assert j.parse_claim('{"verdict":"maybe"}') is None


def test_safe_blocks_closing_tags():
    assert "</summary>" not in j.safe("x </summary> y <THREAD >")
