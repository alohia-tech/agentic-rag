"""Semantic search over the user's chunks (pgvector via the match_chunks RPC; RLS applies)."""
from supabase import Client

from app.config import Settings
from app.services.embeddings import embed_texts


def search(db: Client, settings: Settings, query: str) -> list[dict]:
    """Return the top matching chunks above the similarity threshold."""
    query = query.strip()
    if not query:
        return []
    [vector] = embed_texts(settings, [query])
    res = db.rpc(
        "match_chunks",
        {
            "query_embedding": vector,
            "match_count": settings.retrieval_top_k,
            "min_similarity": settings.retrieval_min_similarity,
        },
    ).execute()
    return res.data or []
