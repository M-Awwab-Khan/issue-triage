import httpx
import pytest

from triage.ingest.github import GitHubClient, GitHubError
from triage.ingest.label_actors import is_bot


def make_client(handler: httpx.MockTransport, sleeps: list[float]) -> GitHubClient:
    return GitHubClient("test-token", transport=handler, sleep=sleeps.append, clock=lambda: 1000.0)


def test_backs_off_until_rate_limit_reset() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1030"}
            )
        return httpx.Response(200, json={"data": {"ok": True}})

    sleeps: list[float] = []
    client = make_client(httpx.MockTransport(handler), sleeps)
    assert client.graphql("query { x }") == {"ok": True}
    assert sleeps == [31.0]


def test_honors_retry_after_on_429() -> None:
    responses = iter([httpx.Response(429, headers={"retry-after": "7"})])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(responses, httpx.Response(200, json={"data": {"ok": 1}}))

    sleeps: list[float] = []
    make_client(httpx.MockTransport(handler), sleeps).graphql("query { x }")
    assert sleeps == [8.0]


def test_gives_up_after_max_retries() -> None:
    sleeps: list[float] = []
    client = make_client(httpx.MockTransport(lambda r: httpx.Response(502)), sleeps)
    with pytest.raises(GitHubError):
        client.graphql("query { x }")
    assert len(sleeps) == 5


def test_graphql_errors_raise() -> None:
    client = make_client(
        httpx.MockTransport(lambda r: httpx.Response(200, json={"errors": [{"message": "bad"}]})),
        [],
    )
    with pytest.raises(GitHubError):
        client.graphql("query { x }")


def test_missing_token_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr("triage.ingest.github.load_dotenv", lambda: None)
    with pytest.raises(GitHubError):
        GitHubClient()


def test_is_bot() -> None:
    assert is_bot("dependabot[bot]", "Bot")
    assert is_bot("vs-code-engineering", "Bot")
    assert is_bot("some-bot", "User")
    assert not is_bot("alice", "User")
