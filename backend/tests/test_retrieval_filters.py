"""Tests for SearchFilters validation and filtered retrieval."""
import pytest

from app.services.retrieval import SearchFilters, search
from app.config import Settings

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k",
                    retrieval_top_k=5, retrieval_min_similarity=0.5)


def test_valid_document_type_kept():
    f = SearchFilters(document_type="resume")
    assert f.document_type == "resume"


def test_invalid_document_type_becomes_none():
    f = SearchFilters(document_type="banana")
    assert f.document_type is None


def test_topics_cleaned():
    f = SearchFilters(topics=["Python", " ML "])
    assert f.topics == ["python", "ml"]


def test_empty_topics_becomes_none():
    assert SearchFilters(topics=[]).topics is None


def test_valid_date_kept():
    f = SearchFilters(date_from="2024-01-01", date_to="2024-12-31")
    assert f.date_from == "2024-01-01"
    assert f.date_to == "2024-12-31"


def test_year_only_date_padded():
    assert SearchFilters(date_from="2024").date_from == "2024-01-01"


def test_invalid_date_becomes_none():
    assert SearchFilters(date_from="not-a-date").date_from is None


def test_all_none_filters_add_no_params(monkeypatch):
    captured = {}

    class FakeRPC:
        def execute(self):
            return type("R", (), {"data": []})()

    class FakeDB:
        def rpc(self, name, params):
            captured.update(params)
            return FakeRPC()

    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, texts: [[0.0] * 768])
    search(FakeDB(), SETTINGS, "query", filters=None)
    assert "filter_document_type" not in captured
    assert "filter_topics" not in captured


def test_active_filters_added_to_params(monkeypatch):
    captured = {}

    class FakeRPC:
        def execute(self):
            return type("R", (), {"data": []})()

    class FakeDB:
        def rpc(self, name, params):
            captured.update(params)
            return FakeRPC()

    monkeypatch.setattr("app.services.retrieval.embed_texts", lambda s, texts: [[0.0] * 768])
    f = SearchFilters(document_type="resume", topics=["python"])
    search(FakeDB(), SETTINGS, "query", filters=f)
    assert captured["filter_document_type"] == "resume"
    assert captured["filter_topics"] == ["python"]
    assert "filter_date_from" not in captured  # only active filters added
