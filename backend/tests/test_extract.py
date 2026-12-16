"""Tests for extract.py — Docling-backed extraction."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.services.extract import extract_text


# ---------------------------------------------------------------------------
# Plain text / Markdown (no Docling)
# ---------------------------------------------------------------------------

def test_txt_utf8():
    assert extract_text("note.txt", b"hello world") == "hello world"


def test_md_decoded():
    assert extract_text("readme.md", b"# Title") == "# Title"


def test_txt_bad_encoding():
    with pytest.raises(ValueError, match="UTF-8"):
        extract_text("note.txt", b"\xff\xfe\x00")


# ---------------------------------------------------------------------------
# Docling-backed formats: mock DocumentConverter
# ---------------------------------------------------------------------------

def _make_docling_mock(markdown: str):
    """Return a patched DocumentConverter that yields `markdown` for any file."""
    mock_result = MagicMock()
    mock_result.document.export_to_markdown.return_value = markdown
    mock_converter = MagicMock()
    mock_converter.convert.return_value = mock_result
    return mock_converter


def test_pdf_via_docling(monkeypatch):
    mc = _make_docling_mock("# CV\n\nSkills: Python")
    with patch("app.services.extract.DocumentConverter", return_value=mc):
        text = extract_text("cv.pdf", b"%PDF-fake")
    assert "Python" in text


def test_docx_via_docling(monkeypatch):
    mc = _make_docling_mock("## Experience\n\nData Engineer at Acme")
    with patch("app.services.extract.DocumentConverter", return_value=mc):
        text = extract_text("cv.docx", b"PK\x03\x04fake-docx-bytes")
    assert "Data Engineer" in text


def test_html_via_docling():
    mc = _make_docling_mock("# Page Title\n\nSome body text")
    with patch("app.services.extract.DocumentConverter", return_value=mc):
        text = extract_text("page.html", b"<html><body><h1>Page Title</h1></body></html>")
    assert "Page Title" in text


def test_htm_extension():
    """`.htm` is treated as HTML."""
    mc = _make_docling_mock("body text")
    with patch("app.services.extract.DocumentConverter", return_value=mc):
        text = extract_text("page.htm", b"<html></html>")
    assert "body text" in text


def test_docling_empty_output():
    """Empty markdown from Docling → ValueError (e.g. image-only PDF)."""
    mc = _make_docling_mock("   ")
    with patch("app.services.extract.DocumentConverter", return_value=mc):
        with pytest.raises(ValueError, match="No text found"):
            extract_text("scan.pdf", b"%PDF-fake")


def test_docling_raises_wrapped():
    """Docling exception is wrapped into ValueError."""
    mc = MagicMock()
    mc.convert.side_effect = RuntimeError("segfault")
    with patch("app.services.extract.DocumentConverter", return_value=mc):
        with pytest.raises(ValueError, match="Could not parse"):
            extract_text("bad.pdf", b"%PDF-fake")


def test_docling_not_installed():
    """When DocumentConverter is None (import failed), extract raises ValueError."""
    with patch("app.services.extract.DocumentConverter", None):
        with pytest.raises(ValueError, match="not installed"):
            extract_text("cv.pdf", b"%PDF-fake")


# ---------------------------------------------------------------------------
# Unsupported format
# ---------------------------------------------------------------------------

def test_unsupported():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_text("x.exe", b"MZ")
