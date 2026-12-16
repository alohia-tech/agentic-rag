"""Threads API tests against an in-memory fake of the Supabase client.

Real RLS isolation is verified separately against a live Supabase project (see T3).
"""
import time
import uuid
from types import SimpleNamespace

from fastapi.testclient import TestClient
from jose import jwt

from app.deps import get_db
from app.main import app

NOW = "2026-01-01T00:00:00+00:00"


class FakeQuery:
    def __init__(self, store, owner, table):
        self.store, self.owner, self.table = store, owner, table
        self.op, self.payload, self.filters = "select", None, []
        self.desc, self.max = False, None
        self.neqs = []

    def select(self, *_):
        return self

    def order(self, _col=None, desc=False):
        self.desc = desc
        return self

    def limit(self, n):
        self.max = n
        return self

    def eq(self, k, v):
        self.filters.append((k, v))
        return self

    def is_(self, k, v):  # only the IS NULL form is used
        self.filters.append((k, None))
        return self

    def neq(self, k, v):
        self.neqs.append((k, v))
        return self

    def insert(self, row):
        self.op, self.payload = "insert", row
        return self

    def update(self, row):
        self.op, self.payload = "update", row
        return self

    def delete(self):
        self.op = "delete"
        return self

    def _visible(self):
        rows = [r for r in self.store[self.table] if r["user_id"] == self.owner]
        rows = [r for r in rows if all(r.get(k) == v for k, v in self.filters)]
        return [r for r in rows if all(r.get(k) != v for k, v in self.neqs)]

    def execute(self):
        if self.op == "insert" and isinstance(self.payload, list):
            rows = [{"id": str(uuid.uuid4()), "created_at": NOW, **r, "user_id": self.owner} for r in self.payload]
            self.store[self.table].extend(rows)
            return SimpleNamespace(data=rows)
        if self.op == "insert":
            row = {"id": str(uuid.uuid4()), "created_at": NOW, "updated_at": NOW, **self.payload}
            row["user_id"] = self.owner  # RLS default/check
            if self.table == "documents":  # column defaults
                row = {"status": "pending", "error": None, "chunk_count": 0, "revision": 0, "content_hash": None, **row}
            self.store[self.table].append(row)
            return SimpleNamespace(data=[row])
        rows = self._visible()
        if self.op == "select":
            if self.desc:
                rows = list(reversed(rows))
            if self.max is not None:
                rows = rows[: self.max]
        if self.op == "update":
            for r in rows:
                r.update(self.payload)
        elif self.op == "delete":
            for r in rows:
                self.store[self.table].remove(r)
                if self.table == "threads":  # cascade
                    self.store["messages"] = [
                        m for m in self.store["messages"] if m["thread_id"] != r["id"]
                    ]
                if self.table == "documents":  # cascade
                    self.store["chunks"] = [
                        c for c in self.store["chunks"] if c["document_id"] != r["id"]
                    ]
        return SimpleNamespace(data=rows)


class FakeDB:
    def __init__(self, store, owner):
        self.store, self.owner = store, owner

    def table(self, name):
        return FakeQuery(self.store, self.owner, name)


STORE = {"threads": [], "messages": [], "documents": [], "chunks": []}
client = TestClient(app)


def as_user(uid):
    token = jwt.encode(
        {"sub": uid, "aud": "authenticated", "exp": int(time.time()) + 3600},
        "test-secret",
        algorithm="HS256",
    )
    app.dependency_overrides[get_db] = lambda: FakeDB(STORE, uid)
    return {"Authorization": f"Bearer {token}"}


def test_crud_and_isolation():
    a = as_user("user-a")
    tid = client.post("/api/threads", json={"title": "Hello"}, headers=a).json()["id"]
    assert [t["id"] for t in client.get("/api/threads", headers=a).json()] == [tid]
    assert client.patch(f"/api/threads/{tid}", json={"title": "Renamed"}, headers=a).json()["title"] == "Renamed"

    b = as_user("user-b")
    assert client.get("/api/threads", headers=b).json() == []
    assert client.patch(f"/api/threads/{tid}", json={"title": "x"}, headers=b).status_code == 404
    assert client.delete(f"/api/threads/{tid}", headers=b).status_code == 404
    assert client.get(f"/api/threads/{tid}/messages", headers=b).status_code == 404

    a = as_user("user-a")
    STORE["messages"].append({"id": "m1", "thread_id": tid, "user_id": "user-a"})
    assert client.delete(f"/api/threads/{tid}", headers=a).status_code == 204
    assert STORE["messages"] == []
    app.dependency_overrides.clear()


def test_requires_auth():
    assert client.get("/api/threads").status_code == 401
