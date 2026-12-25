import json
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from daily_tweet import main as m

URL = "https://example.com/a"
GOOD = {"tweet": "Agents fail most often at the handoff between tools.", "topic": "handoffs", "source_url": URL}


def reply(draft=GOOD, stop="end_turn", container=None):
    return NS(
        stop_reason=stop,
        container=container,
        content=[
            NS(type="web_search_tool_result", content=[NS(url=URL)]),
            NS(type="text", text=json.dumps(draft)),
        ],
    )


class FakeClaude:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.replies.pop(0)


class FakeX:
    def __init__(self, status=201):
        self.status, self.posts = status, []

    def post(self, url, json, timeout):
        self.posts.append(json)
        return NS(ok=self.status < 400, status_code=self.status, text="detail", json=lambda: {"data": {"id": "42"}})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    history = tmp_path / "history.json"
    history.write_text("[]")
    monkeypatch.setattr(m, "HISTORY_FILE", history)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    x = FakeX()
    monkeypatch.setattr(m, "x_session", lambda: x)

    def use(*replies):
        claude = FakeClaude(*replies)
        monkeypatch.setattr(m.anthropic, "Anthropic", lambda: claude)
        return claude

    return NS(history=history, x=x, use=use)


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
    m.run(live=False)
    assert setup.x.posts == [] and setup.history.read_text() == "[]"


def test_live_posts_once_a_day(setup):
    claude = setup.use(reply())
    m.run(live=True)
    m.run(live=True)
    assert setup.x.posts == [{"text": GOOD["tweet"]}] and len(claude.calls) == 1
    saved = json.loads(setup.history.read_text())
    assert saved[0]["id"] == "42" and saved[0]["date"] == datetime.now(timezone.utc).date().isoformat()


def test_x_error_is_not_recorded(setup):
    setup.use(reply())
    setup.x.status = 403
    with pytest.raises(m.TweetError, match="Read and write"):
        m.run(live=True)
    assert setup.history.read_text() == "[]"


def test_retries_with_reason_then_gives_up(setup):
    bad = reply({**GOOD, "tweet": "a" * 300})
    claude = setup.use(bad, reply())
    m.run(live=True)
    assert "300 characters" in claude.calls[1]["messages"][0]["content"]
    setup.history.write_text("[]")
    setup.x.posts.clear()
    setup.use(bad, bad, bad)
    with pytest.raises(m.TweetError):
        m.run(live=True)
    assert setup.x.posts == []


def test_paused_turn_is_resumed(setup):
    claude = setup.use(reply(stop="pause_turn", container=NS(id="c1")), reply())
    m.run(live=False)
    assert claude.calls[1]["container"] == "c1" and claude.calls[1]["messages"][-1]["role"] == "assistant"


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_unusable_reply_posts_nothing(setup, stop):
    setup.use(reply(stop=stop))
    with pytest.raises(m.TweetError):
        m.run(live=True)
    assert setup.x.posts == []


def test_missing_keys_named(monkeypatch):
    for key in m.X_KEYS:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(m.TweetError, match="X_API_KEY"):
        m.x_session()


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
        m.run_own_text("a" * 281, live=True)
