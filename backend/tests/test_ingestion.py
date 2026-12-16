import pytest

from app.config import Settings
from app.services import ingestion
from tests.test_threads import STORE, FakeDB

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k", embedding_api_key="k")
TEXT = "\n\n".join(f"Paragraph {i}. " + "word " * 80 for i in range(10)).encode()


def make_doc(revision=0, chunks_at=None):
    STORE["documents"].append(
        {"id": "d1", "user_id": "u1", "status": "completed" if revision else "pending",
         "chunk_count": 0, "revision": revision}
    )
    if chunks_at is not None:
        STORE["chunks"].extend(
            {"id": f"old{i}", "document_id": "d1", "user_id": "u1", "revision": chunks_at, "chunk_index": i}
            for i in range(3)
        )
    return FakeDB(STORE, "u1")


def fake_embed(monkeypatch):
    monkeypatch.setattr(ingestion, "embed_texts", lambda s, texts: [[0.1] * 768 for _ in texts])


def test_first_ingest(monkeypatch):
    fake_embed(monkeypatch)
    db = make_doc()
    ingestion.process_document(db, SETTINGS, "d1", "u1", TEXT, "a.md")
    doc = STORE["documents"][0]
    assert doc["status"] == "completed" and doc["revision"] == 1
    assert doc["chunk_count"] == len(STORE["chunks"]) > 1
    assert {c["revision"] for c in STORE["chunks"]} == {1}


def test_update_replaces_old_revision_and_runs_cleanup(monkeypatch):
    fake_embed(monkeypatch)
    db = make_doc(revision=1, chunks_at=1)
    called = []
    ingestion.process_document(db, SETTINGS, "d1", "u1", TEXT, "a.md", on_success=lambda: called.append(1))
    assert STORE["documents"][0]["revision"] == 2
    assert {c["revision"] for c in STORE["chunks"]} == {2}  # old revision gone
    assert not any(c["id"].startswith("old") for c in STORE["chunks"]) and called == [1]


def test_old_chunks_stay_live_until_the_switch(monkeypatch):
    """While new chunks are being written, the document still points at the old revision."""
    db = make_doc(revision=1, chunks_at=1)
    seen = {}

    def spy(settings, texts):
        seen["rev_during"] = STORE["documents"][0]["revision"]
        seen["old_present"] = any(c["id"].startswith("old") for c in STORE["chunks"])
        return [[0.1] * 768 for _ in texts]

    monkeypatch.setattr(ingestion, "embed_texts", spy)
    ingestion.process_document(db, SETTINGS, "d1", "u1", TEXT, "a.md")
    assert seen == {"rev_during": 1, "old_present": True}


def test_failed_update_leaves_previous_content_intact(monkeypatch):
    def boom(s, t):
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(ingestion, "embed_texts", boom)
    db = make_doc(revision=1, chunks_at=1)
    called = []
    ingestion.process_document(db, SETTINGS, "d1", "u1", TEXT, "a.md", on_success=lambda: called.append(1))
    doc = STORE["documents"][0]
    assert doc["status"] == "failed" and "quota exceeded" in doc["error"]
    assert doc["revision"] == 1 and len(STORE["chunks"]) == 3  # old version still live
    assert called == []  # old storage object not deleted


def test_failure_midway_removes_partial_new_chunks(monkeypatch):
    fake_embed(monkeypatch)
    db = make_doc(revision=1, chunks_at=1)
    real_insert = FakeDB.table
    state = {"n": 0}

    def flaky_table(self, name):
        q = real_insert(self, name)
        if name == "chunks":
            orig = q.execute

            def execute():
                if q.op == "insert":
                    state["n"] += 1
                    if state["n"] == 2:
                        raise RuntimeError("db hiccup")
                return orig()

            q.execute = execute
        return q

    monkeypatch.setattr(FakeDB, "table", flaky_table)
    ingestion.process_document(db, SETTINGS, "d1", "u1", TEXT * 20, "a.md")
    monkeypatch.undo()
    assert STORE["documents"][0]["status"] == "failed" and STORE["documents"][0]["revision"] == 1
    assert {c["revision"] for c in STORE["chunks"]} == {1} and len(STORE["chunks"]) == 3


@pytest.mark.parametrize("data,msg", [(b"\xff\xfe\x00bad", "UTF-8")])
def test_bad_encoding(data, msg):
    db = make_doc()
    ingestion.process_document(db, SETTINGS, "d1", "u1", data, "a.txt")
    assert STORE["documents"][0]["status"] == "failed" and msg in STORE["documents"][0]["error"]
