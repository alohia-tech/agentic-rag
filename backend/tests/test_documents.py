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
PROCESSED: list[tuple] = []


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
    PROCESSED.clear()
    monkeypatch.setattr(documents.storage, "upload", lambda s, t, path, data, ct: STORAGE.__setitem__(path, data))
    monkeypatch.setattr(documents.storage, "delete", lambda s, t, path: STORAGE.pop(path, None))
    monkeypatch.setattr(
        documents.ingestion, "process_document",
        lambda db, s, did, uid, data, name, on_success=None: PROCESSED.append((did, name, on_success)),
    )


def upload(name, content=b"# Title\n\nhello", h=None):
    return client.post("/api/documents", files={"file": (name, content)}, headers=h or headers())


def test_create():
    r = upload("notes.md")
    assert r.status_code == 202
    body = r.json()
    assert body["action"] == "create" and body["document"]["filename"] == "notes.md"
    assert body["document"]["status"] == "pending"
    assert len(STORAGE) == 1 and list(STORAGE)[0].startswith("user-a/")
    assert STORE["documents"][0]["content_hash"] and len(PROCESSED) == 1


def test_same_file_twice_is_unchanged_and_does_nothing():
    first = upload("notes.md").json()
    STORE["documents"][0]["status"] = "completed"
    PROCESSED.clear(); before = dict(STORAGE)
    r = upload("notes.md")
    assert r.status_code == 200 and r.json()["action"] == "unchanged"
    assert r.json()["document"]["id"] == first["document"]["id"]
    assert PROCESSED == [] and STORAGE == before and len(STORE["documents"]) == 1


def test_changed_content_updates_same_record():
    first = upload("notes.md", b"version one").json()["document"]
    STORE["documents"][0].update(status="completed", revision=1)
    old_path = STORE["documents"][0]["storage_path"]
    PROCESSED.clear()
    r = upload("notes.md", b"version two, longer")
    assert r.status_code == 202 and r.json()["action"] == "update"
    assert r.json()["document"]["id"] == first["id"] and len(STORE["documents"]) == 1
    assert STORE["documents"][0]["storage_path"] != old_path and old_path in STORAGE  # old kept until success
    assert STORE["documents"][0]["status"] == "pending"
    _, _, cleanup = PROCESSED[0]
    cleanup()  # what ingestion calls after a successful swap
    assert old_path not in STORAGE


def test_identical_content_new_name_is_duplicate():
    upload("a.md", b"same bytes")
    STORE["documents"][0]["status"] = "completed"
    PROCESSED.clear()
    r = upload("b.md", b"same bytes")
    assert r.status_code == 200 and r.json()["action"] == "duplicate"
    assert "a.md" in r.json()["message"] and len(STORE["documents"]) == 1 and PROCESSED == []


def test_failed_same_file_is_retried_without_reupload():
    upload("a.md", b"abc")
    STORE["documents"][0].update(status="failed", error="boom")
    PROCESSED.clear(); before = dict(STORAGE)
    r = upload("a.md", b"abc")
    assert r.status_code == 202 and r.json()["action"] == "retry"
    assert STORE["documents"][0]["status"] == "pending" and STORE["documents"][0]["error"] is None
    assert len(PROCESSED) == 1 and STORAGE == before


def test_other_users_records_are_independent():
    upload("a.md", b"abc", headers("user-a"))
    r = upload("a.md", b"abc", headers("user-b"))
    assert r.json()["action"] == "create" and len(STORE["documents"]) == 2


def test_rejects_unsupported_big_and_empty():
    assert upload("virus.exe").status_code == 415
    assert upload("big.txt", b"a" * (5 * 1024 * 1024 + 1)).status_code == 413
    assert upload("empty.md", b"").status_code == 422
    assert STORAGE == {}


def test_requires_auth():
    assert client.post("/api/documents", files={"file": ("a.md", b"x")}).status_code == 401


def test_list_isolation_and_delete_cascade():
    a = headers("user-a")
    doc_id = upload("a.md", h=a).json()["document"]["id"]
    STORE["chunks"].append({"id": "c1", "document_id": doc_id, "user_id": "user-a"})
    assert [d["id"] for d in client.get("/api/documents", headers=a).json()] == [doc_id]

    b = headers("user-b")
    assert client.get("/api/documents", headers=b).json() == []
    assert client.delete(f"/api/documents/{doc_id}", headers=b).status_code == 404

    a = headers("user-a")
    assert client.delete(f"/api/documents/{doc_id}", headers=a).status_code == 204
    assert STORE["documents"] == [] and STORE["chunks"] == [] and STORAGE == {}
