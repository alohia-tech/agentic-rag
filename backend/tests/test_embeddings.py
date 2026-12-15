from types import SimpleNamespace as NS

import pytest

from app.config import Settings
from app.services import embeddings

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k", embedding_api_key="k")


def fake_client(make_data):
    class Emb:
        def create(self, model, input, dimensions):
            return NS(data=make_data(input))

    return lambda settings: NS(embeddings=Emb())


def test_index_none_keeps_order(monkeypatch):
    monkeypatch.setattr(embeddings, "_client", fake_client(
        lambda inp: [NS(index=None, embedding=[float(i)] * 768) for i, _ in enumerate(inp)]))
    out = embeddings.embed_texts(SETTINGS, ["a", "b", "c"])
    assert [v[0] for v in out] == [0.0, 1.0, 2.0]


def test_sorts_by_index_when_present(monkeypatch):
    monkeypatch.setattr(embeddings, "_client", fake_client(
        lambda inp: [NS(index=1, embedding=[1.0] * 768), NS(index=0, embedding=[0.0] * 768)]))
    assert [v[0] for v in embeddings.embed_texts(SETTINGS, ["a", "b"])] == [0.0, 1.0]


def test_batches_over_limit(monkeypatch):
    calls = []
    def make(inp):
        calls.append(len(inp)); return [NS(index=None, embedding=[0.0] * 768) for _ in inp]
    monkeypatch.setattr(embeddings, "_client", fake_client(make))
    assert len(embeddings.embed_texts(SETTINGS, ["t"] * 120)) == 120
    assert calls == [50, 50, 20]


def test_wrong_dimension_raises(monkeypatch):
    monkeypatch.setattr(embeddings, "_client", fake_client(lambda inp: [NS(index=0, embedding=[0.0] * 10)]))
    with pytest.raises(RuntimeError, match="expected 768"):
        embeddings.embed_texts(SETTINGS, ["a"])
