from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class ThreadOut(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ThreadCreate(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=200)


class ThreadUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class MessageOut(BaseModel):
    id: UUID
    thread_id: UUID
    role: str
    content: str
    created_at: datetime


class ChatRequest(BaseModel):
    thread_id: UUID | None = None
    message: str = Field(min_length=1, max_length=20000)


class DocumentOut(BaseModel):
    id: UUID
    filename: str
    status: str
    error: str | None = None
    chunk_count: int = 0
    size_bytes: int | None = None
    created_at: datetime
    updated_at: datetime


class UploadResult(BaseModel):
    document: DocumentOut
    action: str  # create | update | retry | unchanged | duplicate
    message: str
