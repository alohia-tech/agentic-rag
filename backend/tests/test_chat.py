import time

import pytest

from fastapi.testclient import TestClient
from jose import jwt

from app.deps import get_db
from app.main import app
from app.routers import chat
from app.services import llm
from tests.test_threads import STORE, FakeDB

client = TestClient(app)


def headers(uid="user-a"):
    token = jwt.encode(
        {"sub": uid, "aud": "authenticated", "exp": int(time.time()) + 3600},
        "test-secret",
        algorithm="HS256",
    )
    app.dependency_overrides[get_db] = lambda: FakeDB(STORE, uid)
    return {"Authorization": f"Bearer {token}"}


SEEN = {}


async def fake_stream(client, settings, history, text, *, thread_id, user_id, search=None, vocabulary=None, sql_query=None, web_search=None):
    SEEN["history"] = history
    yield {"event": "delta", "data": {"text": "Hel"}}
    yield {"event": "delta", "data": {"text": "lo"}}
    yield {"event": "done", "data": {}}


@pytest.fixture(autouse=True)
def patch_llm(monkeypatch):
    app.dependency_overrides[chat.get_openai] = lambda: object()
    monkeypatch.setattr(chat.svc, "stream_chat", fake_stream)
    yield
    app.dependency_overrides.clear()


def test_streams_and_persists():
    r = client.post("/api/chat", json={"message": "hi there"}, headers=headers())
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    body = r.text
    assert body.index("event: thread") < body.index("event: delta") < body.index("event: done")
    msgs = STORE["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["content"] == "Hello"
    assert STORE["threads"][0]["title"] == "hi there"


def test_other_users_thread_404():
    h = headers("user-a")
    tid = client.post("/api/threads", json={"title": "t"}, headers=h).json()["id"]
    h2 = headers("user-b")
    r = client.post("/api/chat", json={"thread_id": tid, "message": "hi"}, headers=h2)
    assert r.status_code == 404


def test_empty_message_422():
    assert client.post("/api/chat", json={"message": ""}, headers=headers()).status_code == 422


def test_error_event_saves_no_assistant_row(monkeypatch):
    async def bad(*a, **k):
        yield {"event": "delta", "data": {"text": "par"}}
        yield {"event": "error", "data": {"message": "boom"}}

    monkeypatch.setattr(chat.svc, "stream_chat", bad)
    r = client.post("/api/chat", json={"message": "x"}, headers=headers())
    assert "event: error" in r.text
    assert [m["role"] for m in STORE["messages"]] == ["user"]


def test_history_is_sent_on_follow_up():
    h = headers()
    r = client.post("/api/chat", json={"message": "first"}, headers=h)
    tid = STORE["threads"][0]["id"]
    assert SEEN["history"] == []  # new thread: nothing before it
    client.post("/api/chat", json={"thread_id": tid, "message": "second"}, headers=h)
    assert [(m["role"], m["content"]) for m in SEEN["history"]] == [("user", "first"), ("assistant", "Hello")]


def test_build_messages_and_delta_text():
    from types import SimpleNamespace as NS

    msgs = llm.build_messages([{"role": "user", "content": "a", "extra": 1}], "b")
    assert [m["role"] for m in msgs] == ["system", "user", "user"]
    assert msgs[1] == {"role": "user", "content": "a"}
    chunk = lambda c: NS(choices=[NS(delta=NS(content=c))])
    assert llm.delta_text(chunk("hi")) == "hi"
    assert llm.delta_text(chunk(None)) == ""
    assert llm.delta_text(NS(choices=[])) == ""
