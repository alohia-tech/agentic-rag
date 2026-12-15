import time

import pytest

from fastapi.testclient import TestClient
from jose import jwt

from app.deps import get_db
from app.main import app
from app.routers import documents
from tests.test_threads import STORE, FakeDB

client = TestClient(app)
STORAGE: dict[str, bytes] = {}


def headers(uid="user-a"):
    token = jwt.encode(
        {"sub": uid, "aud": "authenticated", "exp": int(time.time()) + 3600},
        "test-secret",
        algorithm="HS256",
    )
    app.dependency_overrides[get_db] = lambda: FakeDB(STORE, uid)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def fake_storage(monkeypatch):
    STORAGE.clear()
    monkeypatch.setattr(documents.storage, "upload", lambda s, t, path, data, ct: STORAGE.__setitem__(path, data))
    monkeypatch.setattr(documents.storage, "delete", lambda s, t, path: STORAGE.pop(path, None))
    monkeypatch.setattr(documents.ingestion, "process_document", lambda db, s, did, uid, data, name: None)


def upload(name, content=b"# Title\n\nhello", h=None):
    return client.post("/api/documents", files={"file": (name, content)}, headers=h or headers())


def test_upload_accepts_markdown():
    r = upload("notes.md")
    assert r.status_code == 202
    body = r.json()
    assert body["filename"] == "notes.md" and body["status"] == "pending"
    assert len(STORAGE) == 1 and list(STORAGE)[0].startswith("user-a/")


def test_rejects_unsupported_big_and_empty():
    assert upload("virus.exe").status_code == 415
    assert upload("big.txt", b"a" * (5 * 1024 * 1024 + 1)).status_code == 413
    assert upload("empty.md", b"").status_code == 422
    assert STORAGE == {}


def test_requires_auth():
    assert client.post("/api/documents", files={"file": ("a.md", b"x")}).status_code == 401


def test_list_isolation_and_delete_cascade():
    a = headers("user-a")
    doc_id = upload("a.md", h=a).json()["id"]
    STORE["chunks"].append({"id": "c1", "document_id": doc_id, "user_id": "user-a"})
    assert [d["id"] for d in client.get("/api/documents", headers=a).json()] == [doc_id]

    b = headers("user-b")
    assert client.get("/api/documents", headers=b).json() == []
    assert client.delete(f"/api/documents/{doc_id}", headers=b).status_code == 404

    a = headers("user-a")
    assert client.delete(f"/api/documents/{doc_id}", headers=a).status_code == 204
    assert STORE["documents"] == [] and STORE["chunks"] == [] and STORAGE == {}
