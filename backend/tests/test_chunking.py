import pytest

from app.services.chunking import chunk_text


def test_empty_and_whitespace():
    assert chunk_text("") == []
    assert chunk_text("  \n\n ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.") == ["Hello world."]


def test_chunks_respect_size_and_cover_text():
    paras = [f"Paragraph {i}. " + ("word " * 60) for i in range(20)]
    text = "\n\n".join(paras)
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 3
    assert all(0 < len(c) <= 500 for c in chunks)
    for i in range(20):  # nothing is lost
        assert any(f"Paragraph {i}." in c for c in chunks)


def test_overlap_between_neighbours():
    text = "\n\n".join(f"Section {i} " + "lorem ipsum " * 30 for i in range(10))
    chunks = chunk_text(text, size=400, overlap=80)
    for a, b in zip(chunks, chunks[1:]):
        assert a[-30:].strip()[-20:] in b[:120] or b[:60].strip()[:20] in a


def test_unbroken_text_is_hard_cut():
    chunks = chunk_text("x" * 3000, size=1000, overlap=0)
    assert [len(c) for c in chunks] == [1000, 1000, 1000]


def test_bad_params():
    with pytest.raises(ValueError):
        chunk_text("abc", size=100, overlap=100)
