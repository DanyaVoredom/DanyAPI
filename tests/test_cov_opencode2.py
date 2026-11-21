import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import danyapi.api.openai as openai_mod
import danyapi.opencode.api as opencode_api
import danyapi.opencode.client as client_mod
import danyapi.opencode.messages as om
from danyapi.api.anthropic import build_chat_request, cut_at_stop_sequence, match_stop_sequence
from danyapi.api.openai import app


def _user(content="hi"):
    return SimpleNamespace(role="user", content=content)


def _sse_response(payload: bytes) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)


class _FakeStream(httpx.Response):
    def __init__(self, chunks=(), error=None):
        super().__init__(200)
        self.chunks = list(chunks)
        self.error = error
        self.closed = False

    async def aiter_bytes(self, chunk_size=None):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def aclose(self):
        self.closed = True


class _BadClose(httpx.Response):
    async def aclose(self):
        raise RuntimeError("close exploded")


class _Chat:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    async def __call__(self, body, model, session_id=None, request_id=None):
        self.calls.append(body)
        if self.error is not None:
            raise self.error
        return self.result


class _Acct:
    def __init__(self, result=None, error=None):
        self.sem = asyncio.Semaphore(1)
        self.broken = False
        self.chat = _Chat(result, error)
        self.client = SimpleNamespace(chat=self.chat)

    def mark_broken(self):
        self.broken = True


class _NullStore:
    def set(self, key, value):
        return None

    def get(self, key):
        return None


def test_reasoning_effort_skips_junk_catalog_options(monkeypatch):
    monkeypatch.setattr(client_mod, "_CATALOG_CACHE", ({"m": {"reasoning_options": ["junk", {"type": "effort", "values": ["low", 9]}]}}, 0.0))
    assert opencode_api._reasoning_effort("opencode/m", "medium") == "low"
    assert opencode_api._reasoning_effort("opencode/m", "thinking") == "low"
    assert opencode_api._reasoning_effort("m", "   ") is None
    assert opencode_api._reasoning_effort("m", None) is None


def test_chat_request_accepts_compact_reasoning_effort_alias():
    from danyapi.api.schemas import ChatCompletionRequest

    request = ChatCompletionRequest.model_validate({"reasoningeffort": "thinking"})
    assert request.reasoning_effort == "thinking"


async def test_body_bytes_returns_empty_when_content_raises():
    resp = httpx.Response(200, stream=httpx.ByteStream(b"x"))
    resp.is_stream_consumed = True
    assert await opencode_api._body_bytes(resp) == b""


async def test_close_quietly_swallows_close_errors():
    await opencode_api._close_quietly(_BadClose(200))


def test_translate_message_and_tool_calls_drop_junk():
    assert opencode_api._translate_message({"message": "junk"}) == {"role": "assistant", "content": ""}
    calls = opencode_api._tool_calls_of({"tool_calls": ["junk", 5, {"id": "c1", "function": {"name": "f", "arguments": "{}"}}]})
    assert [call["id"] for call in calls] == ["c1"]


async def test_iter_sse_flushes_the_buffered_trailing_event():
    resp = _FakeStream([b'data: {"choices":[{"index":0,"delta":{"content":"tail"}}]}'])
    events = [event async for event in opencode_api._iter_sse(resp)]
    assert events[0]["choices"][0]["delta"]["content"] == "tail"


async def test_collect_non_stream_translates_a_client_error():
    account = _Acct(error=client_mod.OpenCodeError(401, "nope", "AuthError"))
    with pytest.raises(HTTPException) as excinfo:
        await opencode_api.collect_non_stream(account=account, messages=[_user()], model="m")
    assert excinfo.value.status_code == 401
    assert account.broken is True


async def test_stream_openai_announces_a_request_failure():
    account = _Acct(error=RuntimeError("boom"))
    lines = [line async for line in opencode_api.stream_openai(account=account, messages=[_user()], model="m")]
    text = "".join(lines)
    assert "OpenCode Zen request failed: boom" in text
    assert text.endswith("data: [DONE]\n\n")


async def test_stream_openai_keeps_the_reasoning_effort(monkeypatch):
    monkeypatch.setattr(client_mod, "_CATALOG_CACHE", ({}, 0.0))
    payload = b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    account = _Acct(result=_sse_response(payload))
    lines = [line async for line in opencode_api.stream_openai(account=account, messages=[_user()], model="m", reasoning_effort="max")]
    assert any('"content": "hi"' in line for line in lines)
    assert account.chat.calls[0]["reasoning_effort"] == "max"


async def test_stream_openai_flushes_dsml_tails_at_finish():
    payload = (
        'data: {"choices":[{"index":0,"delta":{"reasoning_content":"<"}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":"before <"}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    account = _Acct(result=_sse_response(payload.encode()))
    lines = [line async for line in opencode_api.stream_openai(account=account, messages=[_user()], model="m")]
    text = "".join(lines)
    assert '"content": "before"' in text
    assert '"reasoning_content": "<"' in text
    assert '"content": " <"' in text
    assert '"finish_reason": "stop"' in text


async def test_stream_openai_flushes_dsml_tails_at_stream_end():
    payload = 'data: {"choices":[{"index":0,"delta":{"content":"before <"}}]}\n\ndata: [DONE]\n\n'
    account = _Acct(result=_sse_response(payload.encode()))
    lines = [line async for line in opencode_api.stream_openai(account=account, messages=[_user()], model="m")]
    text = "".join(lines)
    assert '"content": " <"' in text
    assert text.endswith("data: [DONE]\n\n")


async def test_stream_openai_reraises_an_http_exception_mid_stream():
    resp = _FakeStream([b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'], HTTPException(418, "teapot"))
    account = _Acct(result=resp)
    with pytest.raises(HTTPException) as excinfo:
        [line async for line in opencode_api.stream_openai(account=account, messages=[_user()], model="m")]
    assert excinfo.value.status_code == 418
    assert resp.closed is True


async def test_stream_openai_maps_a_transport_error_mid_stream():
    resp = _FakeStream([], httpx.ReadError("cut"))
    account = _Acct(result=resp)
    with pytest.raises(HTTPException) as excinfo:
        [line async for line in opencode_api.stream_openai(account=account, messages=[_user()], model="m")]
    assert excinfo.value.status_code == 502
    assert "stream transport error" in excinfo.value.detail
    assert resp.closed is True


async def test_stream_openai_stops_the_stream_on_an_unexpected_error():
    resp = _FakeStream([b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'], RuntimeError("boom"))
    account = _Acct(result=resp)
    lines = [line async for line in opencode_api.stream_openai(account=account, messages=[_user()], model="m")]
    text = "".join(lines)
    assert '"finish_reason": "stop"' in text
    assert text.endswith("data: [DONE]\n\n")


async def test_fetch_catalog_returns_the_entry_cached_while_waiting(monkeypatch):
    monkeypatch.setattr(client_mod, "_CATALOG_CACHE", (None, 0.0))
    monkeypatch.setattr(client_mod, "_CATALOG_LOCK", asyncio.Lock())

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("the catalog must not be fetched")

    client = client_mod.OpenCodeClient()
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=client_mod.BASE_URL)
    await client_mod._CATALOG_LOCK.acquire()
    task = asyncio.create_task(client_mod.fetch_catalog(client))
    await asyncio.sleep(0)
    assert not task.done()
    client_mod._CATALOG_CACHE = ({"m": {"name": "M"}}, time.monotonic())
    client_mod._CATALOG_LOCK.release()
    assert await task == {"m": {"name": "M"}}
    await client.aclose()


def test_authorization_header_is_sent_for_a_real_key():
    client = client_mod.OpenCodeClient()
    client.key = "sk-zen-live"
    assert client._headers()["Authorization"] == "Bearer sk-zen-live"
    assert "Authorization" not in client_mod.OpenCodeClient()._headers()


def test_text_of_rejects_unsupported_types():
    assert om._text_of({"a": 1}) == ""
    assert om._text_of(object()) == ""


def test_build_messages_skips_non_dict_tool_calls():
    messages = [
        _user(),
        SimpleNamespace(role="assistant", content="", tool_calls=[42, "junk", {"id": "c1", "function": {"name": "f", "arguments": "{}"}}]),
    ]
    built = om.build_messages(messages)
    assert [call["id"] for call in built[1]["tool_calls"]] == ["c1"]


def test_match_stop_sequence_returns_the_marker():
    assert match_stop_sequence("say END now", ["NOPE", "END"]) == "END"
    assert match_stop_sequence("", ["END"]) is None
    assert match_stop_sequence("say END", "END") is None


def test_thinking_config_passes_a_boolean():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    assert build_chat_request({**base, "thinking": True}, "m")["thinking"] is True
    assert build_chat_request({**base, "thinking": False}, "m")["thinking"] is False
    assert "thinking" not in build_chat_request(base, "m")


def test_thinking_config_reads_a_string():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    assert build_chat_request({**base, "thinking": "enabled"}, "m")["thinking"] is True
    assert build_chat_request({**base, "thinking": "thinking"}, "m")["thinking"] is True
    assert build_chat_request({**base, "thinking": "off"}, "m")["thinking"] is False


def test_build_chat_request_forwards_the_reasoning_effort():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    assert build_chat_request({**base, "reasoning_effort": "thinking"}, "m")["reasoning_effort"] == "thinking"
    assert build_chat_request({**base, "reasoningEffort": "max"}, "m")["reasoning_effort"] == "max"
    assert "reasoning_effort" not in build_chat_request(base, "m")


def test_cut_at_stop_sequence_skips_blocks_after_the_match():
    blocks = [{"type": "text", "text": "a END b"}, {"type": "text", "text": "more"}]
    remaining, matched = cut_at_stop_sequence(blocks, ["END"])
    assert matched == "END"
    assert [block["text"] for block in remaining] == ["a "]


def test_providers_endpoint_reports_the_registry(monkeypatch):
    monkeypatch.setattr(app.state, "byok", False, raising=False)
    monkeypatch.setattr(app.state, "usage", None, raising=False)
    client = TestClient(app)
    resp = client.get("/v1/providers")
    client.close()
    assert resp.status_code == 200
    body = resp.json()
    assert "usage" not in body
    assert "opencode_stats" in body


def test_responses_reasoning_effort_reads_the_effort():
    req = openai_mod.ResponsesRequest(model="deepseek-v4.1-flash", input="hi", reasoning={"effort": " high "})
    assert openai_mod._responses_reasoning_effort(req) == "high"
    plain = openai_mod.ResponsesRequest(model="deepseek-v4.1-flash", input="hi", reasoning={"effort": 5})
    assert openai_mod._responses_reasoning_effort(plain) is None


def test_responses_reasoning_effort_reads_the_top_level_effort():
    req = openai_mod.ResponsesRequest.model_validate({"model": "deepseek-v4.1-flash", "input": "hi", "reasoningEffort": "thinking"})
    assert openai_mod._responses_reasoning_effort(req) == "thinking"
    nested = openai_mod.ResponsesRequest(model="deepseek-v4.1-flash", input="hi", reasoning={"effort": "high"})
    assert openai_mod._responses_reasoning_effort(nested) == "high"


async def test_create_response_abandons_a_missing_record(monkeypatch):
    async def provider_call(chat_req):
        async def body():
            yield 'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n'
            await asyncio.sleep(30)

        return SimpleNamespace(body_iterator=body())

    async def dispatcher(model, request):
        return provider_call

    monkeypatch.setattr(openai_mod, "_chat_dispatcher", dispatcher)
    monkeypatch.setattr(app.state, "responses_store", _NullStore(), raising=False)
    req = openai_mod.ResponsesRequest(model="deepseek-v4.1-flash", input="hi", stream=True)
    response = await openai_mod.create_response(req, SimpleNamespace())
    stream = response.body_iterator
    assert (await stream.__anext__()).startswith("event: response.created")
    await stream.aclose()
    assert openai_mod._INFLIGHT_RESPONSES == {}
