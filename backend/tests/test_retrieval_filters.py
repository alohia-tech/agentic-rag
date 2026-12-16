"""Tests for SearchFilters validation, hybrid retrieval, and reranking."""
from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings
from app.services.retrieval import SearchFilters, search

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k",
                    retrieval_top_k=5, retrieval_min_similarity=0.5,
                    reranker_enabled=False)

SETTINGS_RERANK = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k",
                           retrieval_top_k=3, reranker_enabled=True,
                           reranker_api_key="co-key", reranker_top_n=3)

FAKE_CHUNKS = [
    {"id": f"c{i}", "document_id": "d1", "filename": "a.pdf",
     "chunk_index": i, "content": f"chunk {i}", "similarity": 0.9 - i * 0.1,
     "rrf_score": 0.9 - i * 0.1}
    for i in range(6)
]


# ---------------------------------------------------------------------------
# SearchFilters validation
# ---------------------------------------------------------------------------

def test_valid_document_type_kept():
    assert SearchFilters(document_type="resume").document_type == "resume"


def test_invalid_document_type_becomes_none():
    assert SearchFilters(document_type="banana").document_type is None


def test_topics_cleaned():
    assert SearchFilters(topics=["Python", " ML "]).topics == ["python", "ml"]


def test_empty_topics_becomes_none():
    assert SearchFilters(topics=[]).topics is None


def test_valid_date_kept():
    f = SearchFilters(date_from="2024-01-01", date_to="2024-12-31")
    assert f.date_from == "2024-01-01" and f.date_to == "2024-12-31"


def test_year_only_date_padded():
    assert SearchFilters(date_from="2024").date_from == "2024-01-01"


def test_invalid_date_becomes_none():
    assert SearchFilters(date_from="not-a-date").date_from is None


# ---------------------------------------------------------------------------
# Hybrid search RPC
# ---------------------------------------------------------------------------

class FakeRPC:
    def __init__(self, data):
        self._data = data
    def execute(self):
        return type("R", (), {"data": self._data})()


class FakeDB:
    def __init__(self, data=None):
        self.captured_name = None
        self.captured_params = {}
        self._data = data or []
    def rpc(self, name, params):
        self.captured_name = name
        self.captured_params = dict(params)
        return FakeRPC(self._data)


def test_calls_hybrid_search_rpc(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])
    search(db, SETTINGS, "query")
    assert db.captured_name == "hybrid_search_chunks"


def test_query_text_included_in_params(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])
    search(db, SETTINGS, "my query")
    assert db.captured_params["query_text"] == "my query"


def test_no_filters_adds_no_filter_keys(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])
    search(db, SETTINGS, "query", filters=None)
    assert "filter_document_type" not in db.captured_params
    assert "filter_topics" not in db.captured_params


def test_active_filters_added_to_params(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])
    f = SearchFilters(document_type="resume", topics=["python"])
    search(db, SETTINGS, "query", filters=f)
    assert db.captured_params["filter_document_type"] == "resume"
    assert db.captured_params["filter_topics"] == ["python"]
    assert "filter_date_from" not in db.captured_params


def test_results_capped_at_top_k(monkeypatch):
    db = FakeDB(data=FAKE_CHUNKS)   # 6 chunks, top_k=5
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])
    results = search(db, SETTINGS, "query")
    assert len(results) == 5


def test_empty_query_returns_empty(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])
    assert search(db, SETTINGS, "   ") == []


# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------

def test_reranker_called_when_enabled(monkeypatch):
    db = FakeDB(data=FAKE_CHUNKS)
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])

    mock_hit = lambda idx, score: type("Hit", (), {"index": idx, "relevance_score": score})()
    mock_resp = MagicMock()
    mock_resp.results = [mock_hit(0, 0.95), mock_hit(2, 0.80), mock_hit(1, 0.70)]
    mock_co = MagicMock()
    mock_co.rerank.return_value = mock_resp

    with patch("app.services.retrieval.cohere.ClientV2", return_value=mock_co):
        results = search(db, SETTINGS_RERANK, "query")

    assert len(results) == 3
    assert results[0]["id"] == "c0"
    assert results[0]["rerank_score"] == pytest.approx(0.95)
    assert results[1]["id"] == "c2"


def test_reranker_fallback_on_error(monkeypatch):
    """When Cohere raises, fall back to top-n from original order."""
    db = FakeDB(data=FAKE_CHUNKS)
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])

    with patch("app.services.retrieval.cohere.ClientV2", side_effect=Exception("network")):
        results = search(db, SETTINGS_RERANK, "query")

    assert len(results) == 3  # reranker_top_n


def test_reranker_disabled_skips_cohere(monkeypatch):
    db = FakeDB(data=FAKE_CHUNKS)
    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, t: [[0.0] * 768])

    with patch("app.services.retrieval.cohere.ClientV2") as mock_client:
        search(db, SETTINGS, "query")  # reranker_enabled=False
        mock_client.assert_not_called()
