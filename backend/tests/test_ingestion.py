from app.config import Settings
from app.services import ingestion
from tests.test_threads import STORE, FakeDB

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k", embedding_api_key="k")


def make_doc():
    STORE["documents"].append({"id": "d1", "user_id": "u1", "status": "pending", "chunk_count": 0})
    return FakeDB(STORE, "u1")


def test_success(monkeypatch):
    monkeypatch.setattr(ingestion, "embed_texts", lambda s, texts: [[0.1] * 768 for _ in texts])
    db = make_doc()
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 80 for i in range(10))
    ingestion.process_document(db, SETTINGS, "d1", "u1", text.encode())
    doc = STORE["documents"][0]
    assert doc["status"] == "completed"
    assert doc["chunk_count"] == len(STORE["chunks"]) > 1
    assert [c["chunk_index"] for c in STORE["chunks"]] == list(range(doc["chunk_count"]))


def test_embedding_failure_leaves_no_chunks(monkeypatch):
    calls = {"n": 0}

    def flaky(s, texts):
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(ingestion, "embed_texts", flaky)
    db = make_doc()
    STORE["chunks"].append({"id": "stale", "document_id": "d1", "user_id": "u1"})
    ingestion.process_document(db, SETTINGS, "d1", "u1", b"some text here")
    doc = STORE["documents"][0]
    assert doc["status"] == "failed" and "quota exceeded" in doc["error"]
    assert STORE["chunks"] == [] and doc["chunk_count"] == 0


def test_bad_encoding_and_empty():
    db = make_doc()
    ingestion.process_document(db, SETTINGS, "d1", "u1", b"\xff\xfe\x00bad")
    assert STORE["documents"][0]["status"] == "failed"
    assert "UTF-8" in STORE["documents"][0]["error"]
