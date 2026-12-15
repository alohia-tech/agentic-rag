"""Turn an uploaded file into plain text."""
import io
from pathlib import Path


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in (".txt", ".md"):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("File is not valid UTF-8 text")
    if ext == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("PDF is password-protected")
            pages = [(p.extract_text() or "").strip() for p in reader.pages]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not read PDF ({type(exc).__name__})")
        text = "\n\n".join(p for p in pages if p)
        if not text:
            raise ValueError("No text found in PDF (scanned/image-only PDFs are not supported)")
        return text
    if ext == ".docx":
        from docx import Document

        try:
            doc = Document(io.BytesIO(data))
        except Exception as exc:
            raise ValueError(f"Could not read DOCX ({type(exc).__name__})")
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n\n".join(parts)
    raise ValueError(f"Unsupported file type: {ext}")
