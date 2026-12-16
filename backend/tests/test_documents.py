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


# --- records ingested before Module 3 have no content_hash -------------------------------------

def add_legacy(name, content, uid="user-a"):
    import uuid as _uuid
    path = f"{uid}/legacy-{name}"
    STORAGE[path] = content
    STORE["documents"].append({
        "id": str(_uuid.uuid4()), "user_id": uid, "filename": name, "storage_path": path,
        "status": "completed", "error": None, "chunk_count": 3, "revision": 1, "content_hash": None,
        "size_bytes": len(content), "created_at": "2026-12-15T12:00:00+00:00",
        "updated_at": "2026-12-15T12:00:00+00:00",
    })


@pytest.fixture
def storage_download(monkeypatch):
    monkeypatch.setattr(documents.storage, "download", lambda s, t, path: STORAGE[path])


def test_legacy_record_is_matched_as_duplicate(storage_download):
    add_legacy("Abhimanyu_202608.pdf", b"%PDF same bytes")
    r = upload("Abhimanyu_202609.pdf", b"%PDF same bytes")
    assert r.status_code == 200 and r.json()["action"] == "duplicate"
    assert "Abhimanyu_202608.pdf" in r.json()["message"]
    assert len(STORE["documents"]) == 1 and PROCESSED == []
    assert STORE["documents"][0]["content_hash"]  # backfilled for next time


def test_legacy_same_name_same_content_is_unchanged_not_reprocessed(storage_download):
    add_legacy("cv.pdf", b"bytes")
    r = upload("cv.pdf", b"bytes")
    assert r.json()["action"] == "unchanged" and PROCESSED == []


def test_legacy_same_name_changed_content_is_update(storage_download):
    add_legacy("cv.pdf", b"old bytes")
    assert upload("cv.pdf", b"new bytes").json()["action"] == "update"


def test_legacy_with_unreadable_file_does_not_block_upload(monkeypatch):
    add_legacy("old.pdf", b"x")

    def broken(s, t, path):
        raise RuntimeError("storage down")

    monkeypatch.setattr(documents.storage, "download", broken)
    assert upload("new.pdf", b"different").json()["action"] == "create"


def test_other_users_legacy_records_are_never_compared(storage_download):
    add_legacy("cv.pdf", b"same", uid="user-b")
    assert upload("cv2.pdf", b"same", headers("user-a")).json()["action"] == "create"


# --- re-extract endpoint ---

@pytest.fixture
def completed_doc():
    import uuid as _uuid
    path = "user-a/completed.pdf"
    STORAGE[path] = b"%PDF completed"
    STORE["documents"].append({
        "id": str(_uuid.uuid4()), "user_id": "user-a", "filename": "completed.pdf",
        "storage_path": path, "status": "completed", "error": None, "chunk_count": 2,
        "revision": 1, "content_hash": "abc", "size_bytes": 14,
        "created_at": "2026-12-16T00:00:00+00:00", "updated_at": "2026-12-16T00:00:00+00:00",
        "document_type": None, "topics": [], "doc_date": None, "language": None,
        "metadata": {}, "metadata_status": "pending",
    })
    return STORE["documents"][-1]


def test_reextract_updates_metadata(completed_doc, monkeypatch, storage_download):
    from app.services.metadata_schema import DocumentMetadata
    meta = DocumentMetadata.model_validate({"document_type": "resume", "language": "en"})
    monkeypatch.setattr(documents.extract_text, "__wrapped__", None, raising=False)
    monkeypatch.setattr(documents, "extract_text", lambda name, data: "some extracted text")
    monkeypatch.setattr(documents.metadata_svc, "extract_metadata", lambda *a, **k: meta)
    r = client.post(f"/api/documents/{completed_doc['id']}/metadata", headers=headers())
    assert r.status_code == 200
    assert r.json()["metadata_status"] == "extracted"
    assert r.json()["document_type"] == "resume"


def test_reextract_404_for_missing():
    r = client.post("/api/documents/00000000-0000-0000-0000-000000000000/metadata", headers=headers())
    assert r.status_code == 404
