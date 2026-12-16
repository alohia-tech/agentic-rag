from datetime import datetime, timedelta, timezone

from app.services import records as r

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
H1, H2 = "a" * 64, "b" * 64


def doc(**kw):
    return {"id": "d1", "filename": "a.md", "content_hash": H1, "status": "completed",
            "updated_at": NOW.isoformat(), **kw}


def test_hash_is_stable_and_sensitive():
    assert r.sha256_hex(b"hello") == r.sha256_hex(b"hello")
    assert r.sha256_hex(b"hello") != r.sha256_hex(b"hello ")
    assert len(r.sha256_hex(b"")) == 64


def test_new_file_is_created():
    assert r.decide(None, None, H1, NOW).action == r.CREATE


def test_same_name_same_content_is_unchanged():
    d = r.decide(doc(), None, H1, NOW)
    assert d.action == r.UNCHANGED and d.record["id"] == "d1"


def test_in_flight_same_content_is_unchanged():
    assert r.decide(doc(status="processing"), None, H1, NOW).action == r.UNCHANGED
    assert r.decide(doc(status="pending"), None, H1, NOW).action == r.UNCHANGED


def test_failed_same_content_is_retried():
    assert r.decide(doc(status="failed"), None, H1, NOW).action == r.RETRY


def test_stale_processing_is_retried():
    old = (NOW - timedelta(minutes=11)).isoformat()
    assert r.decide(doc(status="processing", updated_at=old), None, H1, NOW).action == r.RETRY
    fresh = (NOW - timedelta(minutes=2)).isoformat()
    assert r.decide(doc(status="processing", updated_at=fresh), None, H1, NOW).action == r.UNCHANGED


def test_same_name_new_content_is_update():
    assert r.decide(doc(), None, H2, NOW).action == r.UPDATE


def test_other_name_same_content_is_duplicate():
    other = doc(id="d2", filename="other.md")
    d = r.decide(None, other, H1, NOW)
    assert d.action == r.DUPLICATE and d.record["filename"] == "other.md"


def test_filename_wins_over_hash_conflict():
    other = doc(id="d2", filename="other.md", content_hash=H2)
    assert r.decide(doc(), other, H2, NOW).action == r.UPDATE
