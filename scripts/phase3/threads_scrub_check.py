"""Phase 3.10: how much personal data does the scrubber leave behind, measured on all threads?

Usage: python scripts/phase3/threads_scrub_check.py

Scrubs every fetched comment and counts what is still there: a known participant login written as
a whole word (only logins of 4 or more characters that are not common words can be checked and
replaced as words), e-mail addresses, and @mentions that were not replaced. Prints counts only.
Names written in prose ("thanks, Jane") are not logins and cannot be found this way: the scrubber
reduces personal data, it does not remove all of it.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from triage.threads import scrub as s


def main() -> None:
    c = pd.read_parquet("data/raw/comments.parquet")
    raw = pd.read_parquet("data/raw/issues.parquet", columns=["number", "payload"])
    rep = {
        int(n): (json.loads(p).get("author") or {}).get("login")
        for n, p in zip(raw.number, raw.payload, strict=True)
    }
    threads = comments = leak_threads = leaks = emails = at_left = unreplaceable = 0
    for n, g in c.groupby("issue_number"):
        names = s.pseudonyms(g.author_login.tolist(), rep.get(int(n)))
        unreplaceable += sum(1 for x in names if len(x) < 4 or x.lower() in s.COMMON)
        threads += 1
        bad = False
        for body in g.body:
            out = s.scrub(body, names)
            comments += 1
            emails += len(s.EMAIL.findall(out))
            at_left += sum(
                1
                # `@Name@3` is an engine-generated node name in a scene path, not a person
                for m in re.findall(r"(?<![\w@`])@([A-Za-z0-9-]+)(?![A-Za-z0-9-]*@)", out)
                if not m.startswith(("User", "Reporter", "user")) and not s.ANNOTATION.fullmatch(m)
            )
            for x in names:
                if len(x) >= 4 and x.lower() not in s.COMMON:
                    if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(x)}(?![A-Za-z0-9_-])", out):
                        leaks += 1
                        bad = True
        leak_threads += bad
    print(f"{threads} threads, {comments} comments")
    print(f"known logins left as whole words: {leaks} (in {leak_threads} threads)")
    print(f"e-mail addresses left: {emails}; @mentions left unreplaced: {at_left}")
    print(
        f"participants too short or too common to replace as plain words: {unreplaced_msg(unreplaceable)}"
    )


def unreplaced_msg(n: int) -> str:
    return f"{n} (replaced only when written as @mentions)"


if __name__ == "__main__":
    main()
