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

_BASE_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to the user's uploaded documents through the "
    "`search_documents` tool.\n"
    "- When the question could be answered by the user's documents, call `search_documents` first "
    "(you may rephrase the query, or search again with different words).\n"
    "- Use the optional filter arguments (document_type, topics, date_from, date_to, filename) "
    "when the user's question targets a specific kind of document, topic, date range or file. "
    "Only pass filters you are confident about; omit them when unsure.\n"
    "- If a filtered search returns nothing, retry without filters and say which filters you removed.\n"
    "- Answer using only the retrieved passages and mention which document they came from.\n"
    "- If the search returns nothing relevant, say you couldn't find it in their documents "
    "instead of guessing.\n"
    "- For greetings or general chat that doesn't need the documents, answer directly without searching.\n"
    "Be clear and concise. Use Markdown when it helps."
)


def build_system_prompt(vocabulary: dict | None = None) -> str:
    prompt = _BASE_SYSTEM_PROMPT
    if vocabulary:
        types = ", ".join(vocabulary.get("document_types") or [])
        topics = ", ".join(vocabulary.get("topics") or [])
        hint = "\n\nAvailable filter values for this user:"
        if types:
            hint += f"\n  document_type enum: {types}"
        if topics:
            hint += f"\n  known topics (use these when relevant): {topics}"
        prompt += hint
    return prompt


SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT  # backwards compat


def make_tools(vocabulary: dict | None = None) -> list:
    type_enum = (vocabulary or {}).get("document_types") or []
    type_prop: dict = {"type": "string", "description": "Filter to this document type only."}
    if type_enum:
        type_prop["enum"] = type_enum
    return [
        {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": (
                    "Semantic search over the user's uploaded documents. Returns the most relevant passages. "
                    "Use the optional filter arguments when the question targets a specific document type, "
                    "topic, date range or file."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What to look for."},
                        "document_type": type_prop,
                        "topics": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Only search documents tagged with any of these topics.",
                        },
                        "date_from": {"type": "string", "description": "ISO date lower bound (YYYY-MM-DD)."},
                        "date_to": {"type": "string", "description": "ISO date upper bound (YYYY-MM-DD)."},
                        "filename": {"type": "string", "description": "Partial filename to restrict search."},
                    },
                    "required": ["query"],
                },
            },
        }
    ]


TOOLS = make_tools()  # default (no vocabulary)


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


def build_messages(history: list[dict], user_text: str, vocabulary: dict | None = None) -> list[dict]:
    return [
        {"role": "system", "content": build_system_prompt(vocabulary)},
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
    search: Callable[..., list[dict]] | None = None,
    vocabulary: dict | None = None,
) -> AsyncIterator[dict]:
    """Yield {"event", "data"} dicts for one user turn (delta / tool_call / done)."""
    from app.services.retrieval import SearchFilters

    messages = build_messages(history, text, vocabulary)
    tools = make_tools(vocabulary)
    sources: list[str] = []

    for round_no in range(MAX_TOOL_ROUNDS + 1):
        use_tools = search is not None and round_no < MAX_TOOL_ROUNDS
        calls: dict[int, dict] = {}
        content = ""
        async for chunk in _complete(
            client,
            settings.llm_model,
            messages,
            tools if use_tools else None,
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
            if name == "search_documents" and search:
                try:
                    args = json.loads(tc["function"]["arguments"])
                    query = args.get("query", "")
                    filters = SearchFilters(
                        document_type=args.get("document_type"),
                        topics=args.get("topics"),
                        date_from=args.get("date_from"),
                        date_to=args.get("date_to"),
                        filename=args.get("filename"),
                    )
                    active_filters = {k: v for k, v in filters.model_dump().items() if v}
                    yield {"event": "tool_call", "data": {"name": name, "status": "searching", "filters": active_filters}}
                    results = await asyncio.to_thread(search, query, filters if active_filters else None)
                    out = format_results(results)
                    if not results and active_filters:
                        out += f"\n\n[Filters applied: {active_filters}. Consider retrying without filters.]"
                    sources.extend(r["filename"] for r in results)
                except Exception as exc:
                    results, out, active_filters = [], f"Search failed: {type(exc).__name__}", {}
            else:
                results, out, active_filters = [], f"Unknown tool: {name}", {}
                yield {"event": "tool_call", "data": {"name": name, "status": "searching", "filters": {}}}
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            yield {
                "event": "tool_call",
                "data": {"name": name, "status": "completed", "count": len(results), "filters": active_filters},
            }

    yield {"event": "done", "data": {"sources": list(dict.fromkeys(sources))}}
