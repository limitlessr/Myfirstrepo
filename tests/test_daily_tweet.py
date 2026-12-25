import json
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from daily_tweet import main as m
from daily_tweet import x_client

MONTH = f"{datetime.now(timezone.utc):%Y-%m}"
URL = "https://example.com/a"
GOOD = {"tweet": "Agents fail most often at the handoff between tools.", "topic": "handoffs", "source_url": URL}


def usage(output=1000, searches=2):
    return NS(
        input_tokens=10_000, output_tokens=output, cache_creation_input_tokens=0,
        cache_read_input_tokens=None, server_tool_use=NS(web_search_requests=searches),
    )


def reply(draft=GOOD, stop="end_turn", container=None, used=None):
    return NS(
        usage=used or usage(),
        stop_reason=stop,
        container=container,
        content=[
            NS(type="web_search_tool_result", content=[NS(url=URL)]),
            NS(type="text", text=json.dumps(draft)),
        ],
    )


def go(live):
    now = datetime.now(timezone.utc)
    m.run(live, now, m.Budget(MONTH))


class FakeClaude:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.replies.pop(0)


class FakeX:
    """Stands in for X. Each refresh token works once, then is replaced."""

    def __init__(self):
        self.status, self.posts = 201, []
        self.valid, self.count = "first", 0
        self.scope = "tweet.read tweet.write users.read offline.access"

    def __call__(self, url, timeout, auth=None, data=None, headers=None, json=None):
        if url == x_client.TOKEN_URL:
            assert auth == ("id", "secret") and data["grant_type"] == "refresh_token"
            if data["refresh_token"] != self.valid:
                return self.answer(400, {"error": "invalid_request"})
            self.count += 1
            self.valid = f"refresh{self.count}"
            return self.answer(200, {
                "access_token": f"access{self.count}", "refresh_token": self.valid, "scope": self.scope,
            })
        assert url == x_client.POST_URL and headers == {"Authorization": f"Bearer access{self.count}"}
        self.posts.append(json)
        return self.answer(self.status, {"data": {"id": "42"}})

    @staticmethod
    def answer(status, body):
        return NS(ok=status < 400, status_code=status, text=str(body), json=lambda: body)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    history = tmp_path / "history.json"
    history.write_text("[]")
    spending = tmp_path / "spending.json"
    spending.write_text("{}")
    monkeypatch.setattr(m, "HISTORY_FILE", history)
    monkeypatch.setattr(m, "SPENDING_FILE", spending)
    monkeypatch.delenv("TWEET_MONTHLY_BUDGET", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    x = FakeX()
    monkeypatch.setattr(x_client.requests, "post", x)
    monkeypatch.setattr(x_client, "TOKEN_FILE", tmp_path / "token.enc")
    for key, value in zip(x_client.X_KEYS, ("id", "secret", "first")):
        monkeypatch.setenv(key, value)

    def use(*replies):
        claude = FakeClaude(*replies)
        monkeypatch.setattr(m.anthropic, "Anthropic", lambda: claude)
        return claude

    return NS(history=history, spending=spending, x=x, use=use)


@pytest.mark.parametrize("text, length", [("abc", 3), ("“hi” – ok", 9), ("日本", 4), ("🚀", 2)])
def test_length(text, length):
    assert m.tweet_length(text) == length


@pytest.mark.parametrize("change", [
    {"tweet": " "},
    {"tweet": "a" * 281},
    {"tweet": "Read https://t.co/x"},
    {"tweet": "Try Example.ai today"},
    {"tweet": "Nice work @someone"},
    {"tweet": "#AI and #agents"},
    {"source_url": "https://made-up.example/x"},
])
def test_bad_drafts_are_rejected(change):
    assert m.find_problem({**GOOD, **change}, [], {URL})


def test_good_draft_and_repeat():
    assert m.find_problem(GOOD, [], {URL}) is None
    assert "similar" in m.find_problem(GOOD, [{"tweet": GOOD["tweet"].upper()}], {URL})


def test_draft_mode_posts_nothing(setup):
    setup.use(reply())
    go(live=False)
    assert setup.x.posts == [] and setup.history.read_text() == "[]"


def test_live_posts_once_a_day(setup):
    claude = setup.use(reply())
    go(live=True)
    go(live=True)
    assert setup.x.posts == [{"text": GOOD["tweet"]}] and len(claude.calls) == 1
    saved = json.loads(setup.history.read_text())
    assert saved[0]["id"] == "42" and saved[0]["date"] == datetime.now(timezone.utc).date().isoformat()


def test_x_error_is_not_recorded(setup):
    setup.use(reply())
    setup.x.status = 403
    with pytest.raises(m.TweetError, match="Read and write"):
        go(live=True)
    assert setup.history.read_text() == "[]"


def test_retries_with_reason_then_gives_up(setup):
    bad = reply({**GOOD, "tweet": "a" * 300})
    claude = setup.use(bad, reply())
    go(live=True)
    assert "300 characters" in claude.calls[1]["messages"][0]["content"]
    setup.history.write_text("[]")
    setup.x.posts.clear()
    setup.use(bad, bad, bad)
    with pytest.raises(m.TweetError):
        go(live=True)
    assert setup.x.posts == []


def test_paused_turn_is_resumed(setup):
    claude = setup.use(reply(stop="pause_turn", container=NS(id="c1")), reply())
    go(live=False)
    assert claude.calls[1]["container"] == "c1" and claude.calls[1]["messages"][-1]["role"] == "assistant"


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_unusable_reply_posts_nothing(setup, stop):
    setup.use(reply(stop=stop))
    with pytest.raises(m.TweetError):
        go(live=True)
    assert setup.x.posts == []


def test_missing_keys_named(setup, monkeypatch):
    monkeypatch.setenv("X_CLIENT_ID", "")
    with pytest.raises(m.TweetError, match="X_CLIENT_ID"):
        x_client.log_in()


def test_replaced_token_is_used_next_time_and_encrypted(setup):
    assert [x_client.log_in() for _ in range(3)] == ["access1", "access2", "access3"]
    assert b"refresh3" not in x_client.TOKEN_FILE.read_bytes()


def test_new_secret_replaces_saved_token(setup, monkeypatch):
    x_client.log_in()
    setup.x.valid = "second"
    monkeypatch.setenv("X_REFRESH_TOKEN", "second\n")
    assert x_client.log_in() == "access2"
    assert x_client.log_in() == "access3"


def test_changed_client_secret_falls_back_to_secret_token(setup):
    x_client._save_refresh_token("old secret", "first", "stale")
    assert x_client.log_in() == "access1"


def test_missing_scope_is_explained_and_token_kept(setup):
    setup.x.scope = "tweet.read users.read offline.access"
    with pytest.raises(m.TweetError, match="tweet.write"):
        x_client.log_in()
    assert x_client._load_refresh_token("secret", "first") == "refresh1"


def test_refused_login(setup):
    setup.x.valid = "other"
    with pytest.raises(m.TweetError, match="refused the login"):
        go(live=True)
    assert setup.x.posts == []


def test_own_text(setup, monkeypatch):
    claude = setup.use()
    monkeypatch.setattr("sys.argv", ["main", "--text=hi"])
    m.main()
    assert setup.x.posts == []
    monkeypatch.setattr("sys.argv", ["main", "--live", "--text=hi"])
    m.main()
    assert setup.x.posts == [{"text": "hi"}]
    assert claude.calls == [] and setup.history.read_text() == "[]"
    with pytest.raises(m.TweetError):
        m.run_own_text("a" * 281, True, m.Budget(MONTH))


def spent(setup):
    return json.loads(setup.spending.read_text()).get(MONTH, 0)


def test_spending_is_recorded(setup):
    setup.use(reply(), reply())
    go(live=False)  # $0.04 input + $0.02 output + $0.02 searches
    assert spent(setup) == pytest.approx(0.08)
    go(live=True)
    assert spent(setup) == pytest.approx(0.08 + 0.08 + 0.015)


def test_stops_only_when_budget_is_used_up(setup, monkeypatch):
    monkeypatch.setenv("TWEET_MONTHLY_BUDGET", "5")
    setup.spending.write_text(json.dumps({MONTH: 4.99}))
    setup.use(reply())
    go(live=True)
    assert len(setup.x.posts) == 1
    setup.history.write_text("[]")
    claude = setup.use(reply())
    with pytest.raises(m.TweetError, match="budget is used up"):
        go(live=True)
    assert claude.calls == [] and len(setup.x.posts) == 1
    monkeypatch.setenv("TWEET_MONTHLY_BUDGET", "6")
    go(live=True)
    assert len(setup.x.posts) == 2


def test_new_month_starts_at_zero(setup):
    setup.spending.write_text(json.dumps({"2020-01": 99}))
    setup.use(reply())
    go(live=True)
    assert len(setup.x.posts) == 1


def test_no_further_draft_once_budget_is_reached(setup, monkeypatch):
    monkeypatch.setenv("TWEET_MONTHLY_BUDGET", "0.05")
    claude = setup.use(reply({**GOOD, "tweet": "a" * 300}), reply())
    with pytest.raises(m.TweetError, match="budget is used up"):
        go(live=True)
    assert len(claude.calls) == 1 and setup.x.posts == []


def test_own_text_respects_budget(setup, monkeypatch):
    monkeypatch.setenv("TWEET_MONTHLY_BUDGET", "0")
    with pytest.raises(m.TweetError, match="budget is used up"):
        m.run_own_text("hi", True, m.Budget(MONTH))
    assert setup.x.posts == []


def test_bad_budget_is_explained(setup, monkeypatch):
    monkeypatch.setenv("TWEET_MONTHLY_BUDGET", "ten")
    with pytest.raises(m.TweetError, match="must be a number"):
        m.Budget(MONTH)
