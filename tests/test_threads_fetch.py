import json

from triage.threads import fetch


class FakeClient:
    """Serves issues with n comments; pages of `page` comments; records every query."""

    def __init__(self, counts: dict[int, int], page: int = 100, remaining: int = 4000):
        self.counts, self.page, self.remaining = counts, page, remaining
        self.queries: list[str] = []

    def _nodes(self, n: int, start: int, stop: int):
        return [
            {
                "id": f"c{n}-{i}",
                "createdAt": "2024-01-01T00:00:00Z",
                "authorAssociation": "NONE",
                "isMinimized": False,
                "minimizedReason": None,
                "body": f"comment {i}",
                "author": {"login": "someone", "__typename": "User"} if i % 7 else None,
            }
            for i in range(start, stop)
        ]

    def graphql(self, query, variables=None):
        self.queries.append(query)
        rate = {"remaining": self.remaining, "resetAt": "2030-01-01T00:00:00Z", "cost": 1}
        if "after: $cursor" in query:
            n = variables["number"]
            start = int(variables["cursor"])
            stop = min(start + self.page, self.counts[n])
            node = {
                "comments": {
                    "pageInfo": {"hasNextPage": stop < self.counts[n], "endCursor": str(stop)},
                    "nodes": self._nodes(n, start, stop),
                }
            }
            return {"rateLimit": rate, "repository": {"issue": node}}
        repo = {}
        import re

        for k, num in enumerate(map(int, re.findall(r"issue\(number: (\d+)\)", query))):
            total = self.counts.get(num)
            if total is None:
                repo[f"i{k}"] = None
                continue
            stop = min(self.page, total)
            repo[f"i{k}"] = {
                "number": num,
                "comments": {
                    "totalCount": total,
                    "pageInfo": {"hasNextPage": stop < total, "endCursor": str(stop)},
                    "nodes": self._nodes(num, 0, stop),
                },
            }
        return {"rateLimit": rate, "repository": repo}


def test_threads_to_fetch_uses_total_count():
    raw = [
        (1, json.dumps({"comments": {"totalCount": 9}})),
        (2, json.dumps({"comments": {"totalCount": 10}})),
    ]
    assert fetch.threads_to_fetch(raw) == [2]


def test_fetch_follows_pages_and_validates(tmp_path):
    c = FakeClient({5: 12, 6: 250, 7: 10}, page=100)
    out = tmp_path / "c.jsonl"
    totals = fetch.fetch_all(c, "o/r", [5, 6, 7, 999], out, batch=2, log=lambda s: None)
    assert totals == {5: 12, 6: 250, 7: 10}  # 999 does not exist: skipped, not an error
    assert fetch.validate(out, totals) == []
    rows = [json.loads(x) for x in open(out, encoding="utf-8")]
    assert sum(r["issue_number"] == 6 for r in rows) == 250
    assert [r["position"] for r in rows if r["issue_number"] == 6] == list(range(250))
    assert rows[0]["author_login"] is None  # a deleted user is kept as None, not dropped


def test_resume_skips_stored_issues(tmp_path):
    out = tmp_path / "c.jsonl"
    fetch.fetch_all(FakeClient({1: 10, 2: 10}), "o/r", [1], out, log=lambda s: None)
    c2 = FakeClient({1: 10, 2: 10})
    fetch.fetch_all(c2, "o/r", [1, 2], out, log=lambda s: None)
    assert len(c2.queries) == 1 and "issue(number: 2)" in c2.queries[0]
    assert "issue(number: 1)" not in c2.queries[0]


def test_validate_flags_a_short_thread(tmp_path):
    out = tmp_path / "c.jsonl"
    fetch.fetch_all(FakeClient({1: 10}), "o/r", [1], out, log=lambda s: None)
    assert fetch.validate(out, {1: 11}) == ["issue 1: stored 10, GitHub reports 11"]


def test_low_quota_sleeps_until_reset(tmp_path):
    slept: list[float] = []
    c = FakeClient({1: 10}, remaining=5)
    fetch.fetch_all(
        c,
        "o/r",
        [1],
        tmp_path / "c.jsonl",
        sleep=slept.append,
        now=lambda: 1_800_000_000.0,
        log=lambda s: None,
    )
    assert slept and slept[0] > 60
