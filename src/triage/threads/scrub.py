"""Scrub personal data from thread text before it leaves the machine (Phase 3.10).

Comment text from a public repository still contains usernames, e-mail addresses, home-directory
paths (which carry a username), IP addresses and sometimes pasted tokens. Before any text is sent
to an external service:

  - every author of the thread gets a stable pseudonym (`User1`, `User2`, ... in order of first
    appearance; the issue author is `Reporter`), and their login is replaced wherever it appears
    as a whole word, including in @mentions and github.com profile links;
  - any other @mention becomes `@user`;
  - e-mail addresses, IP addresses and token-shaped strings are masked;
  - user names inside Windows and Unix home paths are masked.

The mapping from login to pseudonym is built from the thread itself and is never written out.
This reduces the personal data in the text; it does not prove there is none (names written in
prose are not found), so the evaluation reports what the scrubber catches and misses on a sample.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_TOKEN = re.compile(
    r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}\b"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{20,}"
)
_WIN_HOME = re.compile(r"(?i)([A-Z]:[\\/]+Users[\\/]+)[^\\/\s\"'<>|:*?]+")
_UNIX_HOME = re.compile(r"(/(?:home|Users)/)[^/\s\"'<>:]+")
_MENTION = re.compile(r"(?<![\w@`])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))(?![\w-]*@)")
# GDScript annotations and doc tags look like mentions but are code, which a summary needs intact.
ANNOTATION = re.compile(
    r"(?:export\w*|onready|tool|rpc|icon|static_unload|warning_ignore\w*|abstract|param|return"
    r"|brief|deprecated|since|see|override)"
)
COMMON = {"godot", "main", "master", "test", "user", "root", "admin", "bot", "none", "true"}


def pseudonyms(logins: Iterable[str | None], reporter: str | None = None) -> dict[str, str]:
    """Login -> pseudonym, in order of first appearance; the reporter is `Reporter`."""
    out: dict[str, str] = {}
    if reporter:
        out[reporter] = "Reporter"
    for login in logins:
        if isinstance(login, str) and login and login not in out:
            out[login] = f"User{sum(v.startswith('User') for v in out.values()) + 1}"
    return out


def scrub(text: str, names: dict[str, str]) -> str:
    """Return `text` with personal data masked, using the pseudonyms in `names`."""
    t = _TOKEN.sub("[SECRET]", text)
    t = EMAIL.sub("[EMAIL]", t)
    t = _IPV4.sub("[IP]", t)
    t = _WIN_HOME.sub(r"\1[USER]", t)
    t = _UNIX_HOME.sub(r"\1[USER]", t)
    # longest logins first, so that "alice-dev" is not partly replaced by "alice"
    for login in sorted(names, key=len, reverse=True):
        if len(login) < 4 or login.lower() in COMMON:
            continue
        t = re.sub(rf"(?<![A-Za-z0-9_-]){re.escape(login)}(?![A-Za-z0-9_-])", names[login], t)

    def mention(m: re.Match[str]) -> str:
        name = m.group(1)
        # a GitHub login has no underscore, but a code annotation can: "@warning_ignore" matches
        # as "@warning", so test the whole identifier that follows the "@"
        word = re.match(r"[A-Za-z0-9_]+", m.string[m.start(1) :])
        whole = word.group(0) if word else name
        if name.startswith(("User", "Reporter")) or ANNOTATION.fullmatch(whole):
            return m.group(0)
        return "@user"

    # short or common logins are only replaced when written as an @mention (done before the
    # generic step, which would turn any remaining @name into @user)
    for login, alias in names.items():
        if len(login) < 4 or login.lower() in COMMON:
            t = re.sub(rf"@{re.escape(login)}(?![A-Za-z0-9_-])", f"@{alias}", t)
    return _MENTION.sub(mention, t)
