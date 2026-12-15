"""Background ingestion: decode -> chunk -> embed -> store vectors, tracking status."""
import logging
from datetime import datetime, timezone

from supabase import Client

from app.config import Settings
from app.services.chunking import chunk_text
from app.services.embeddings import embed_texts
from app.services.extract import extract_text

log = logging.getLogger(__name__)
INSERT_BATCH = 50


def _set(db: Client, document_id: str, **fields) -> None:
    fields["updated_at"] = datetime.now(timezone.utc).isoformat()
    db.table("documents").update(fields).eq("id", document_id).execute()


def process_document(
    db: Client, settings: Settings, document_id: str, user_id: str, data: bytes, filename: str = "file.txt"
) -> None:
    try:
        _set(db, document_id, status="processing", error=None)
        text = extract_text(filename, data)
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("File contains no text")
        vectors = embed_texts(settings, chunks)
        rows = [
            {
                "document_id": document_id,
                "user_id": user_id,
                "chunk_index": i,
                "content": c,
                "embedding": v,
            }
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        for i in range(0, len(rows), INSERT_BATCH):
            db.table("chunks").insert(rows[i : i + INSERT_BATCH]).execute()
        _set(db, document_id, status="completed", chunk_count=len(rows))
    except Exception as exc:  # any failure ends as 'failed', with no partial data left behind
        log.exception("ingestion failed for %s", document_id)
        try:
            db.table("chunks").delete().eq("document_id", document_id).execute()
            _set(db, document_id, status="failed", chunk_count=0, error=f"{type(exc).__name__}: {exc}"[:300])
        except Exception:
            log.exception("could not record failure for %s", document_id)
