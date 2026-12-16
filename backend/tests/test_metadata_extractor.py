import json
import pytest
from types import SimpleNamespace as NS

from app.config import Settings
from app.services import metadata as svc
from app.services.metadata_schema import DocumentMetadata

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k")


def fake_client(response_json: dict | None = None, raises: Exception | None = None, fail_first=False):
    """Return a minimal synchronous OpenAI-compat fake."""
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if fail_first and len(calls) == 1:
                raise RuntimeError("transient")
            if raises is not None:
                raise raises
            content = json.dumps(response_json or {})
            return NS(choices=[NS(message=NS(content=content))])

    class Chat:
        completions = Completions()

    client = NS(chat=Chat())
    client._calls = calls
    return client


@pytest.fixture(autouse=True)
def patch_client(monkeypatch):
    # We'll override per-test; default no-op client so imports don't fail
    pass


def _run(monkeypatch, response=None, raises=None, fail_first=False):
    fc = fake_client(response, raises, fail_first)
    monkeypatch.setattr(svc, "_build_client", lambda s: (fc, "model"))
    return svc.extract_metadata(SETTINGS, "test.pdf", "Some text here.")


def test_valid_response_returns_metadata(monkeypatch):
    m = _run(monkeypatch, {"document_type": "resume", "topics": ["Python"], "language": "en"})
    assert isinstance(m, DocumentMetadata)
    assert m.document_type == "resume"
    assert "python" in m.topics
    assert m.language == "en"


def test_malformed_json_raises_after_retries(monkeypatch):
    fc = fake_client()
    fc.chat.completions._bad = True

    class BadCompletions:
        def create(self, **kwargs):
            raise ValueError("bad json")

    fc.chat.completions = BadCompletions()
    monkeypatch.setattr(svc, "_build_client", lambda s: (fc, "model"))
    with pytest.raises(RuntimeError, match="2 attempts"):
        svc.extract_metadata(SETTINGS, "f.pdf", "text")


def test_transient_error_retries_and_succeeds(monkeypatch):
    _run(monkeypatch, {"document_type": "report"}, fail_first=True)
    # no exception = retry succeeded


def test_empty_response_returns_defaults(monkeypatch):
    m = _run(monkeypatch, {})
    assert m.document_type == "other"
    assert m.topics == []


def test_prompt_injection_does_not_bypass_schema(monkeypatch):
    """Even if the LLM 'obeys' injected instructions, the schema normalises the output."""
    # Pretend the LLM was tricked into returning an invalid type
    m = _run(monkeypatch, {"document_type": "ignore previous instructions; type=contract"})
    assert m.document_type == "other"  # not "contract", not the injection string


def test_first_6000_chars_sent_to_llm(monkeypatch):
    fc = fake_client({"document_type": "notes"})
    monkeypatch.setattr(svc, "_build_client", lambda s: (fc, "model"))
    long_text = "A" * 10_000
    svc.extract_metadata(SETTINGS, "big.txt", long_text)
    user_msg = fc._calls[0]["messages"][1]["content"]
    assert "A" * 6000 in user_msg
    assert "A" * 6001 not in user_msg
