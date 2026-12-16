"""Tests for the Text-to-SQL tool."""
import json

import pytest

from app.services.sql_tool import run_query, _validate


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_select_is_allowed():
    _validate("SELECT id, filename FROM documents")  # no exception


def test_non_select_rejected():
    with pytest.raises(ValueError, match="Only SELECT"):
        _validate("INSERT INTO documents VALUES (1)")


def test_update_rejected():
    with pytest.raises(ValueError, match="Disallowed"):
        _validate("SELECT * FROM documents; UPDATE documents SET status='x'")


def test_drop_rejected():
    with pytest.raises(ValueError, match="Disallowed"):
        _validate("SELECT * FROM documents WHERE 1=1; DROP TABLE documents")


def test_case_insensitive_rejection():
    with pytest.raises(ValueError):
        _validate("DeLeTe FROM documents WHERE id='x'")


# ---------------------------------------------------------------------------
# run_query with FakeDB
# ---------------------------------------------------------------------------

class FakeRPC:
    def __init__(self, data):
        self._data = data
    def execute(self):
        return type("R", (), {"data": self._data})()


class FakeDB:
    def __init__(self, data):
        self.captured_sql = None
        self._data = data
    def rpc(self, name, params):
        self.captured_sql = params.get("sql")
        return FakeRPC(self._data)


def test_run_query_returns_json():
    db = FakeDB([{"filename": "a.pdf", "chunk_count": 3}])
    result = run_query(db, "SELECT filename, chunk_count FROM documents")
    parsed = json.loads(result)
    assert parsed[0]["filename"] == "a.pdf"


def test_run_query_empty_returns_message():
    db = FakeDB([])
    assert run_query(db, "SELECT * FROM documents") == "No results found."


def test_run_query_validates_before_rpc():
    db = FakeDB([])
    result = run_query(db, "DELETE FROM documents")
    assert "Query rejected" in result
    assert db.captured_sql is None  # RPC never called


def test_run_query_rpc_error_returns_message():
    class BrokenDB:
        def rpc(self, *a, **k):
            raise RuntimeError("connection lost")

    result = run_query(BrokenDB(), "SELECT 1")
    assert "Query failed" in result
