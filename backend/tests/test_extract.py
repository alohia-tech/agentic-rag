import io

import pytest
from docx import Document

from app.services.extract import extract_text


def make_pdf(text: str) -> bytes:
    """Smallest valid single-page PDF containing `text` (built by hand to avoid extra deps)."""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs[3] = b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return out


def test_text_and_markdown():
    assert extract_text("a.md", b"# Hi") == "# Hi"
    with pytest.raises(ValueError, match="UTF-8"):
        extract_text("a.txt", b"\xff\xfe\x00")


def test_pdf():
    assert "Skills: Python and SQL" in extract_text("cv.pdf", make_pdf("Skills: Python and SQL"))


def test_bad_pdf():
    with pytest.raises(ValueError, match="Could not read PDF"):
        extract_text("cv.pdf", b"not a pdf")


def test_docx_paragraphs_and_tables():
    d = Document()
    d.add_paragraph("Abhimanyu - Data Engineer")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Skill", "Python"
    buf = io.BytesIO(); d.save(buf)
    text = extract_text("cv.docx", buf.getvalue())
    assert "Data Engineer" in text and "Skill | Python" in text


def test_unsupported():
    with pytest.raises(ValueError):
        extract_text("x.exe", b"MZ")
