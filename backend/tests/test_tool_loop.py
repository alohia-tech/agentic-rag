import asyncio
import json
from types import SimpleNamespace as NS

from app.config import Settings
from app.services import llm

SETTINGS = Settings(supabase_url="u", supabase_anon_key="k", llm_api_key="k")


def text_chunk(t):
    return NS(choices=[NS(delta=NS(content=t, tool_calls=None))])


def tool_chunk(idx, id_=None, name=None, args=None, extra=None):
    fn = NS(name=name, arguments=args)
    tc = NS(index=idx, id=id_, function=fn, model_extra={"extra_content": extra} if extra else {})
    return NS(choices=[NS(delta=NS(content=None, tool_calls=[tc]))])


class FakeClient:
    """Each create() call replays the next scripted list of chunks."""

    def __init__(self, scripts):
        self.scripts, self.calls = list(scripts), []
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        chunks = self.scripts.pop(0)

        async def gen():
            for c in chunks:
                yield c

        return gen()


def run(client, search, sql_query=None, web_search=None):
    async def go():
        return [
            ev
            async for ev in llm.stream_chat(
                client, SETTINGS, [], "How many sick days?", thread_id="t", user_id="u",
                search=search, sql_query=sql_query, web_search=web_search,
            )
        ]

    return asyncio.run(go())


def test_tool_round_then_answer():
    client = FakeClient([
        [tool_chunk(0, "c1", "search_documents", '{"que'), tool_chunk(0, None, None, 'ry": "sick days"}')],
        [text_chunk("You get "), text_chunk("10 days.")],
    ])
    seen = []

    def search(q, f=None):
        seen.append(q)
        return [{"filename": "handbook.md", "similarity": 0.7, "content": "10 days of sick leave"}]

    events = run(client, search)
    assert seen == ["sick days"]  # arguments reassembled from fragments
    kinds = [e["event"] for e in events]
    assert kinds == ["tool_call", "tool_call", "delta", "delta", "done"]
    assert events[1]["data"]["name"] == "search_documents"
    assert events[1]["data"]["status"] == "completed"
    assert events[1]["data"]["count"] == 1
    assert events[-1]["data"]["sources"] == ["handbook.md"]
    # second request carries the assistant tool call and the tool result
    msgs = client.calls[1]["messages"]
    assert msgs[-2]["tool_calls"][0]["id"] == "c1"
    assert msgs[-1]["role"] == "tool" and "10 days of sick leave" in msgs[-1]["content"]


def test_no_tool_for_plain_chat():
    client = FakeClient([[text_chunk("Hello!")]])
    events = run(client, lambda q, f=None: [])
    assert [e["event"] for e in events] == ["delta", "done"]
    assert events[-1]["data"]["sources"] == [] and len(client.calls) == 1
    assert "tools" in client.calls[0]


def test_empty_results_tell_the_model():
    client = FakeClient([[tool_chunk(0, "c1", "search_documents", '{"query": "x"}')], [text_chunk("Not found.")]])
    events = run(client, lambda q, f=None: [])
    assert "No relevant passages" in client.calls[1]["messages"][-1]["content"]
    assert events[-1]["data"]["sources"] == []


def test_search_failure_does_not_crash_turn():
    client = FakeClient([[tool_chunk(0, "c1", "search_documents", '{"query": "x"}')], [text_chunk("Sorry.")]])

    def boom(q, f=None):
        raise RuntimeError("embedding down")

    events = run(client, boom)
    assert events[-1]["event"] == "done"
    assert "Search failed" in client.calls[1]["messages"][-1]["content"]


def test_round_cap_stops_tool_loop():
    loop = [[tool_chunk(0, f"c{i}", "search_documents", '{"query": "x"}')] for i in range(3)]
    client = FakeClient(loop + [[text_chunk("final")]])
    events = run(client, lambda q, f=None: [])
    assert len(client.calls) == 4 and "tools" not in client.calls[3]  # last round forces an answer
    assert [e for e in events if e["event"] == "delta"][-1]["data"]["text"] == "final"


def test_gemini_style_tool_call_with_no_index():
    """Gemini sends tool-call deltas with index=None; must still be assembled."""
    client = FakeClient([[tool_chunk(None, "c1", "search_documents", '{"query": "leave"}')], [text_chunk("ok")]])
    seen = []
    events = run(client, lambda q, f=None: seen.append(q) or [])
    assert seen == ["leave"] and events[-1]["event"] == "done"


def test_thought_signature_is_echoed_back():
    sig = {"google": {"thought_signature": "abc123"}}
    client = FakeClient([[tool_chunk(None, "c1", "search_documents", '{"query": "x"}', extra=sig)], [text_chunk("ok")]])
    run(client, lambda q, f=None: [])
    echoed = client.calls[1]["messages"][-2]["tool_calls"][0]
    assert echoed["extra_content"] == sig


def test_query_data_tool_dispatched():
    """query_data tool call is routed to sql_query callable."""
    client = FakeClient([
        [tool_chunk(0, "c1", "query_data", '{"question": "how many?", "sql": "SELECT count(*) FROM documents"}')],
        [text_chunk("You have 5 documents.")],
    ])
    seen = []

    def fake_sql(sql):
        seen.append(sql)
        return '[{"count": 5}]'

    events = run(client, lambda q, f=None: [], sql_query=fake_sql)
    assert seen == ["SELECT count(*) FROM documents"]
    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert tool_events[-1]["data"]["name"] == "query_data"
    assert tool_events[-1]["data"]["status"] == "completed"
    assert '[{"count": 5}]' in client.calls[1]["messages"][-1]["content"]


def test_web_search_tool_dispatched():
    """web_search tool call is routed to web_search callable."""
    client = FakeClient([
        [tool_chunk(0, "c1", "web_search", '{"query": "Python 3.14 release"}')],
        [text_chunk("Python 3.14 was released...")],
    ])
    seen = []

    def fake_web(q):
        seen.append(q)
        return [{"title": "Python 3.14", "url": "https://python.org", "content": "New release!"}]

    events = run(client, lambda q, f=None: [], web_search=fake_web)
    assert seen == ["Python 3.14 release"]
    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert tool_events[-1]["data"]["name"] == "web_search"
    assert tool_events[-1]["data"]["status"] == "completed"


def test_query_data_error_does_not_crash():
    client = FakeClient([
        [tool_chunk(0, "c1", "query_data", '{"question": "?", "sql": "DELETE FROM documents"}')],
        [text_chunk("Sorry, that failed.")],
    ])

    def bad_sql(sql):
        raise ValueError("Only SELECT allowed")

    events = run(client, lambda q, f=None: [], sql_query=bad_sql)
    assert events[-1]["event"] == "done"
    assert "Query failed" in client.calls[1]["messages"][-1]["content"]


def test_web_search_error_does_not_crash():
    client = FakeClient([
        [tool_chunk(0, "c1", "web_search", '{"query": "anything"}')],
        [text_chunk("Could not find that.")],
    ])

    def boom(q):
        raise RuntimeError("network")

    events = run(client, lambda q, f=None: [], web_search=boom)
    assert events[-1]["event"] == "done"
    assert "Web search failed" in client.calls[1]["messages"][-1]["content"]
