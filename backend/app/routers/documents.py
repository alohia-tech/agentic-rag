import re
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response, UploadFile
from supabase import Client

from app.auth import CurrentUser, get_current_user
from app.config import Settings, get_settings
from app.deps import get_db
from app.schemas import DocumentOut
from app.services import ingestion, storage

router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
MAX_BYTES = 5 * 1024 * 1024
COLS = "id,filename,status,error,chunk_count,size_bytes,created_at,updated_at"


@router.post("", response_model=DocumentOut, status_code=202)
async def upload_document(
    file: UploadFile,
    background: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
    db: Client = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type. Allowed: {', '.join(ALLOWED)}")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 5 MB)")
    if not data:
        raise HTTPException(422, "File is empty")

    safe = re.sub(r"[^\w.\- ]", "_", name)
    path = f"{user.id}/{uuid4()}-{safe}"
    try:
        storage.upload(settings, user.token, path, data, ALLOWED[ext])
    except Exception:
        raise HTTPException(502, "Could not store the file")
    try:
        row = (
            db.table("documents")
            .insert(
                {
                    "user_id": user.id,
                    "filename": name,
                    "storage_path": path,
                    "mime_type": ALLOWED[ext],
                    "size_bytes": len(data),
                }
            )
            .execute()
            .data[0]
        )
    except Exception:
        storage.delete(settings, user.token, path)
        raise HTTPException(500, "Could not create the document record")

    background.add_task(ingestion.process_document, db, settings, row["id"], user.id, data, name)
    return row


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Client = Depends(get_db)):
    return db.table("documents").select(COLS).order("created_at", desc=True).execute().data


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: UUID,
    user: CurrentUser = Depends(get_current_user),
    db: Client = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    rows = db.table("documents").select("id,storage_path").eq("id", str(document_id)).execute().data
    if not rows:
        raise HTTPException(404, "Document not found")
    storage.delete(settings, user.token, rows[0]["storage_path"])
    db.table("documents").delete().eq("id", str(document_id)).execute()  # chunks cascade
    return Response(status_code=204)
