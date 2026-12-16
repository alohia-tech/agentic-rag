"""Tests for the web search tool."""
from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings
from app.services.web_search import format_results, search_web

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k",
                    tavily_api_key="tv-test-key")
SETTINGS_NO_KEY = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k")

FAKE_RESULTS = [
    {"title": "Python 3.14 released", "url": "https://python.org/news", "content": "Python 3.14 adds..."},
    {"title": "PEP 750 accepted", "url": "https://peps.python.org/pep-0750", "content": "Template strings..."},
]


def test_no_key_returns_empty():
    results = search_web("Python 3.14", SETTINGS_NO_KEY)
    assert results == []


def test_successful_search():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"results": FAKE_RESULTS}
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.web_search.httpx.post", return_value=mock_resp) as mock_post:
        results = search_web("Python 3.14", SETTINGS)

    assert len(results) == 2
    assert results[0]["title"] == "Python 3.14 released"
    assert results[0]["url"] == "https://python.org/news"
    # API key passed in body (not echoed in test output)
    call_json = mock_post.call_args.kwargs["json"]
    assert call_json["query"] == "Python 3.14"
    assert call_json["max_results"] == 5


def test_network_error_returns_empty():
    with patch("app.services.web_search.httpx.post", side_effect=Exception("timeout")):
        results = search_web("anything", SETTINGS)
    assert results == []


def test_format_results_non_empty():
    import json
    formatted = format_results(FAKE_RESULTS)
    parsed = json.loads(formatted)
    assert parsed[0]["title"] == "Python 3.14 released"


def test_format_results_empty():
    assert format_results([]) == "No web results found."
