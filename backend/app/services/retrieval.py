"""Semantic search over the user's chunks (pgvector via the match_chunks RPC; RLS applies)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, field_validator
from supabase import Client

from app.config import Settings
from app.services.embeddings import embed_texts
from app.services.metadata_schema import DOCUMENT_TYPES


class SearchFilters(BaseModel):
    document_type: Optional[str] = None
    topics: Optional[list[str]] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    filename: Optional[str] = None

    @field_validator("document_type", mode="before")
    @classmethod
    def validate_type(cls, v):
        if v is None:
            return None
        s = str(v).strip().lower()
        return s if s in DOCUMENT_TYPES else None

    @field_validator("topics", mode="before")
    @classmethod
    def clean_topics(cls, v):
        if not v:
            return None
        cleaned = [str(t).strip().lower() for t in v if str(t).strip()]
        return cleaned or None

    @field_validator("date_from", "date_to", mode="before")
    @classmethod
    def validate_date(cls, v):
        if not v:
            return None
        import re
        s = str(v).strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return s
        if re.fullmatch(r"\d{4}-\d{2}", s):
            return s + "-01"
        if re.fullmatch(r"\d{4}", s):
            return s + "-01-01"
        return None


def search(
    db: Client,
    settings: Settings,
    query: str,
    filters: Optional[SearchFilters] = None,
) -> list[dict]:
    """Return the top matching chunks above the similarity threshold, with optional metadata filters."""
    query = query.strip()
    if not query:
        return []
    [vector] = embed_texts(settings, [query])
    params: dict = {
        "query_embedding": vector,
        "match_count": settings.retrieval_top_k,
        "min_similarity": settings.retrieval_min_similarity,
    }
    if filters:
        if filters.document_type:
            params["filter_document_type"] = filters.document_type
        if filters.topics:
            params["filter_topics"] = filters.topics
        if filters.date_from:
            params["filter_date_from"] = filters.date_from
        if filters.date_to:
            params["filter_date_to"] = filters.date_to
        if filters.filename:
            params["filter_filename"] = filters.filename
    res = db.rpc("match_chunks", params).execute()
    return res.data or []
