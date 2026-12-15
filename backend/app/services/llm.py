"""Streaming chat via any OpenAI-compatible Chat Completions endpoint (Gemini here).

The API is stateless, so the caller sends the conversation history with every request.
The model may call the `search_documents` tool; we run it and feed results back (max 3 rounds).
"""
import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable

from langsmith import traceable
from openai import AsyncOpenAI

from app.config import Settings

MAX_TOOL_ROUNDS = 3

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to the user's uploaded documents through the "
    "`search_documents` tool.\n"
    "- When the question could be answered by the user's documents, call `search_documents` first "
    "(you may rephrase the query, or search again with different words).\n"
    "- Answer using only the retrieved passages and mention which document they came from.\n"
    "- If the search returns nothing relevant, say you couldn't find it in their documents "
    "instead of guessing.\n"
    "- For greetings or general chat that doesn't need the documents, answer directly without searching.\n"
    "Be clear and concise. Use Markdown when it helps."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Semantic search over the user's uploaded documents. Returns the most relevant passages.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for."}},
                "required": ["query"],
            },
        },
    }
]


def configure_tracing(settings: Settings) -> None:
    """The langsmith SDK reads its config from env vars."""
    os.environ["LANGSMITH_TRACING"] = "true" if settings.langsmith_tracing else "false"
    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project


def make_client(settings: Settings) -> AsyncOpenAI:
    # Plain client: langsmith's wrap_openai crashes on providers (Gemini) that send tool-call
    # deltas with index=None, so each model call is traced by `_complete` below instead.
    return AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)


def delta_text(chunk) -> str:
    """Text content of a streamed chunk ('' for role-only, reasoning-only or usage chunks)."""
    if not getattr(chunk, "choices", None):
        return ""
    return chunk.choices[0].delta.content or ""


def build_messages(history: list[dict], user_text: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *({"role": m["role"], "content": m["content"]} for m in history),
        {"role": "user", "content": user_text},
    ]


def _accumulate_tool_calls(chunk, calls: dict[int, dict]) -> None:
    if not getattr(chunk, "choices", None):
        return
    for tc in chunk.choices[0].delta.tool_calls or []:
        idx = tc.index if tc.index is not None else 0
        slot = calls.setdefault(idx, {"id": None, "name": "", "arguments": "", "extra": None})
        if tc.id:
            slot["id"] = tc.id
        # Gemini 3 attaches a thought signature that must be echoed back with the tool result
        extra = (getattr(tc, "model_extra", None) or {}).get("extra_content")
        if extra:
            slot["extra"] = extra
        if tc.function:
            if tc.function.name:
                slot["name"] += tc.function.name
            if tc.function.arguments:
                slot["arguments"] += tc.function.arguments


def format_results(results: list[dict]) -> str:
    if not results:
        return "No relevant passages found in the user's documents."
    return json.dumps(
        [
            {"document": r["filename"], "similarity": round(r["similarity"], 3), "passage": r["content"]}
            for r in results
        ]
    )


def _reduce_completion(chunks: list) -> dict:
    """Collapse streamed chunks into one trace output (content + tool calls)."""
    content, calls, usage = "", {}, None
    for ch in chunks:
        if getattr(ch, "usage", None):
            usage = ch.usage.model_dump() if hasattr(ch.usage, "model_dump") else None
        if not getattr(ch, "choices", None):
            continue
        d = ch.choices[0].delta
        content += d.content or ""
        for tc in d.tool_calls or []:
            slot = calls.setdefault(tc.index or 0, {"name": "", "arguments": ""})
            if tc.function:
                slot["name"] += tc.function.name or ""
                slot["arguments"] += tc.function.arguments or ""
    out = {"role": "assistant", "content": content, "tool_calls": list(calls.values()) or None}
    if usage:
        out["usage_metadata"] = {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    return out


@traceable(run_type="llm", name="chat_completion", reduce_fn=_reduce_completion)
async def _complete(client: AsyncOpenAI, model: str, messages: list[dict], tools: list | None):
    """One streamed model call; yields raw chunks."""
    kwargs = {"tools": tools} if tools else {}
    stream = await client.chat.completions.create(
        model=model, messages=messages, stream=True, stream_options={"include_usage": True}, **kwargs
    )
    async for chunk in stream:
        yield chunk


@traceable(name="chat_turn", run_type="chain")
async def stream_chat(
    client: AsyncOpenAI,
    settings: Settings,
    history: list[dict],
    text: str,
    *,
    thread_id: str,
    user_id: str,
    search: Callable[[str], list[dict]] | None = None,
) -> AsyncIterator[dict]:
    """Yield {"event", "data"} dicts for one user turn (delta / tool_call / done)."""
    messages = build_messages(history, text)
    sources: list[str] = []

    for round_no in range(MAX_TOOL_ROUNDS + 1):
        use_tools = search is not None and round_no < MAX_TOOL_ROUNDS
        calls: dict[int, dict] = {}
        content = ""
        async for chunk in _complete(
            client,
            settings.llm_model,
            messages,
            TOOLS if use_tools else None,
            langsmith_extra={"metadata": {"ls_provider": "openai-compatible", "ls_model_name": settings.llm_model}},
        ):
            piece = delta_text(chunk)
            if piece:
                content += piece
                yield {"event": "delta", "data": {"text": piece}}
            _accumulate_tool_calls(chunk, calls)
        if not calls:
            break

        tool_calls = []
        for i, c in sorted(calls.items()):
            call = {
                "id": c["id"] or f"call_{i}",
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
            }
            if c["extra"]:
                call["extra_content"] = c["extra"]
            tool_calls.append(call)
        messages.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})
        for tc in tool_calls:
            name = tc["function"]["name"]
            yield {"event": "tool_call", "data": {"name": name, "status": "searching"}}
            if name == "search_documents" and search:
                try:
                    query = json.loads(tc["function"]["arguments"]).get("query", "")
                    results = await asyncio.to_thread(search, query)
                    out = format_results(results)
                    sources.extend(r["filename"] for r in results)
                except Exception as exc:  # tell the model rather than failing the whole turn
                    results, out = [], f"Search failed: {type(exc).__name__}"
            else:
                results, out = [], f"Unknown tool: {name}"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            yield {
                "event": "tool_call",
                "data": {"name": name, "status": "completed", "count": len(results)},
            }

    yield {"event": "done", "data": {"sources": list(dict.fromkeys(sources))}}
