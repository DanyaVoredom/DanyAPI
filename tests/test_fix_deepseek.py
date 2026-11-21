import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException

import danyapi.api.deepseek as ds
import danyapi.api.retry as retry_mod
from danyapi.api.schemas import ChatMessage
from danyapi.deepseek.client import DeepSeekError
from danyapi.sseutil import MAX_BUFFER_BYTES

MODEL = "deepseek-v4.1-flash"
TOOL_CALLS_JSON = json.dumps({"tool_calls": [{"name": "get_weather", "arguments": {"city": "Moscow"}}]})
SCHEMAS = {"get_weather": {"city": "string"}}
READY = 'event: ready\ndata: {"request_message_id":1,"response_message_id":2,"model_type":"default"}\n\n'
INPUT_HTTP_BODY = '{"message":"Content is too long.","finish_reason":"input_exceeds_limit"}'


def _initial(content: str = "", frag_type: str = "RESPONSE", message_id: int = 2, accumulated: int | None = None) -> str:
    fragment: dict = {"id": message_id, "type": frag_type, "content": content}
    response: dict = {"message_id": message_id, "parent_id": 1, "status": "WIP", "fragments": [fragment]}
    if accumulated is not None:
        response["accumulated_token_usage"] = accumulated
    return "data: " + json.dumps({"v": {"response": response}}) + "\n\n"


def _append(text: str, index: int = 0) -> str:
    return "data: " + json.dumps({"p": f"response/fragments/{index}/content", "o": "APPEND", "v": text}) + "\n\n"


def _status(value: str) -> str:
    return "data: " + json.dumps({"p": "response/status", "o": "SET", "v": value}) + "\n\n"


def _hint(message: str, finish_reason: object) -> str:
    payload = {"type": "error", "content": message, "finish_reason": finish_reason}
    return "event: hint\ndata: " + json.dumps(payload) + "\n\n"


OK_SSE = READY + _initial("Hi") + _status("FINISHED")


class FakeResp:
    def __init__(self, body=None, sse_text=None, status=200, content_type="text/event-stream; charset=utf-8") -> None:
        self.status_code = status
        self.headers = {"content-type": content_type}
        self.close_calls = 0
        self.close_error: Exception | None = None
        self._b = sse_text.encode() if sse_text is not None else (body or "").encode()

    async def aiter_bytes(self):
        yield self._b

    async def aclose(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error

    async def aread(self):
        return self._b


class HugeResp(FakeResp):
    async def aiter_bytes(self):
        chunk = b"data: " + b"a" * 65536
        for _ in range((MAX_BUFFER_BYTES // len(chunk)) + 2):
            yield chunk


class FakeSession:
    def __init__(self, sid: str = "c1", last_message_id: str | None = None) -> None:
        self.id = sid
        self.last_message_id = last_message_id
        self.accumulated_tokens = 0


class FakeAccount:
    def __init__(self, responses=()) -> None:
        self.index = 0
        self.broken = False
        self.client = MagicMock()
        self.client.completion = AsyncMock(side_effect=list(responses))
        self.client.stop_stream = AsyncMock()
        self.client.upload_file = AsyncMock(return_value={"id": "f1"})
        self.pow = MagicMock()
        self.pow.make_header = AsyncMock(return_value={})
        self.pow_upload = MagicMock()
        self.pow_upload.make_header = AsyncMock(return_value={})
        self.sem = asyncio.Semaphore(1)
        self.sessions = MagicMock()
        self.sessions.obtain = AsyncMock(return_value=(FakeSession(), "s1"))
        self.sessions.touch_last_message = MagicMock()
        self.sessions.forget = MagicMock()
        self.sessions.get = MagicMock(return_value=None)

    def mark_broken(self):
        self.broken = True


@pytest.fixture(autouse=True)
def _no_real_sleeps(monkeypatch):
    async def fake_sleep(delay):
        return None

    monkeypatch.setattr(ds, "asyncio", SimpleNamespace(sleep=fake_sleep))
    monkeypatch.setattr(retry_mod, "RETRY_BACKOFF_SEC", 0.0)


@pytest.fixture(autouse=True)
def _recorded_usage(monkeypatch):
    records: list[dict] = []

    def record(provider, model, usage, user=None, session_id=None):
        records.append(dict(usage))

    monkeypatch.setattr(ds, "record_usage_dict", record)
    return records


async def _send(resp):
    client = MagicMock()
    client.completion = AsyncMock(return_value=resp)
    return await ds._send_completion(client, {}, "s", None, "p", "default", False, False)


async def _collect(account, **overrides):
    kwargs = {
        "account": account,
        "pool": MagicMock(),
        "existing_sid": None,
        "lock": account.sem,
        "prompt": "x",
        "model": MODEL,
        "model_type": "default",
        "thinking": False,
        "search": False,
    }
    kwargs.update(overrides)
    return await ds._collect_non_stream(**kwargs)


async def _stream(account, **overrides):
    kwargs = {
        "account": account,
        "pool": MagicMock(),
        "existing_sid": None,
        "lock": account.sem,
        "prompt": "x",
        "model": MODEL,
        "model_type": "default",
        "thinking": False,
        "search": False,
    }
    kwargs.update(overrides)
    out = []
    async for item in ds._stream_openai(**kwargs):
        out.append(item)
    return out


def _frames(lines):
    frames = []
    for line in lines:
        if not line.startswith("data: ") or line[6:].strip() == "[DONE]":
            continue
        frames.append(json.loads(line[6:]))
    return frames


def _client_text(lines, index=0):
    out = ""
    for frame in _frames(lines):
        for choice in frame.get("choices") or []:
            if choice.get("index") != index:
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                out += delta["content"]
    return out


def _client_finish(lines, index=0):
    finish = None
    for frame in _frames(lines):
        for choice in frame.get("choices") or []:
            if choice.get("index") == index and choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
    return finish


def test_is_retryable_hint_rejects_unhashable_finish_reasons():
    assert ds._is_retryable_hint(SimpleNamespace(hint_error={"finish_reason": {"x": 1}})) is False
    assert ds._is_retryable_hint(SimpleNamespace(hint_error={"finish_reason": ["busy"]})) is False
    assert ds._is_retryable_hint(SimpleNamespace(hint_error={"finish_reason": "server_busy"})) is True
    assert ds._is_retryable_hint(SimpleNamespace(hint_error=None)) is False


async def test_non_stream_survives_an_unhashable_hint_finish_reason():
    account = FakeAccount([FakeResp(sse_text=READY + _hint("boom", {"weird": True}))])
    with pytest.raises(HTTPException) as excinfo:
        await _collect(account)
    assert excinfo.value.status_code == 429
    assert excinfo.value.detail == {"error": {"message": "boom", "finish_reason": {"weird": True}}}


async def test_stream_survives_an_unhashable_hint_finish_reason():
    account = FakeAccount([FakeResp(sse_text=READY + _hint("boom", [1, 2]))])
    lines = await _stream(account)
    assert _frames(lines)[-1]["error"] == {"message": "boom", "finish_reason": [1, 2]}
    assert lines[-1] == "data: [DONE]\n\n"


async def test_send_completion_maps_an_unhashable_data_biz_code_to_502():
    resp = FakeResp(body=json.dumps({"data": {"biz_code": {"x": 1}, "biz_msg": "oops"}}), content_type="application/json")
    with pytest.raises(HTTPException) as excinfo:
        await _send(resp)
    assert excinfo.value.status_code == 502
    assert excinfo.value.detail == "DeepSeek error {'x': 1}: oops"


async def test_send_completion_maps_an_unhashable_code_to_502():
    resp = FakeResp(body=json.dumps({"code": {"x": 1}, "msg": "oops"}), content_type="application/json")
    with pytest.raises(HTTPException) as excinfo:
        await _send(resp)
    assert excinfo.value.status_code == 502
    assert excinfo.value.detail == "DeepSeek error {'x': 1}: oops"


async def test_prepare_session_maps_an_unhashable_biz_code_to_502():
    account = FakeAccount([])
    account.sessions.obtain = AsyncMock(side_effect=DeepSeekError({"x": 1}, "oops"))
    with pytest.raises(HTTPException) as excinfo:
        await ds._prepare_session(account, MagicMock(), None, None)
    assert excinfo.value.status_code == 502
    assert excinfo.value.detail == "DeepSeek error: DeepSeek biz error {'x': 1}: oops"
    assert account.broken is False


async def test_non_stream_rejects_a_tool_call_truncated_by_the_provider():
    account = FakeAccount([FakeResp(sse_text=READY + _initial(TOOL_CALLS_JSON) + _status("WIP"))])
    with pytest.raises(HTTPException) as excinfo:
        await _collect(account, tool_mode=True)
    assert excinfo.value.status_code == 502
    assert excinfo.value.detail == {"error": {"message": ds.TOOL_TRUNCATED_MESSAGE, "finish_reason": "length"}}


async def test_non_stream_reduced_context_marks_every_choice_incomplete(monkeypatch):
    monkeypatch.setattr(ds, "_reduced_prompt_variants", MagicMock(return_value=[("short", False, {})]))
    account = FakeAccount([HTTPException(400, INPUT_HTTP_BODY), HTTPException(404, "gone"), FakeResp(sse_text=OK_SSE)])
    result = await _collect(account, n=3, messages=[ChatMessage(role="user", content="long prompt")])
    assert [choice["index"] for choice in result["choices"]] == [0, 1, 2]
    assert [choice["finish_reason"] for choice in result["choices"]] == [ds.RESPONSE_INCOMPLETE] * 3
    assert result["error"] == {"message": ds.REDUCED_CONTEXT_MESSAGE, "finish_reason": ds.RESPONSE_INCOMPLETE}


async def test_stream_reduced_context_terminates_every_choice(monkeypatch):
    monkeypatch.setattr(ds, "_reduced_prompt_variants", MagicMock(return_value=[("short", False, {})]))
    account = FakeAccount([HTTPException(400, INPUT_HTTP_BODY), HTTPException(404, "gone"), FakeResp(sse_text=OK_SSE)])
    lines = await _stream(account, n=3, messages=[ChatMessage(role="user", content="long prompt")])
    finish_by_index = {}
    for frame in _frames(lines):
        for choice in frame.get("choices") or []:
            if choice.get("finish_reason") is not None:
                finish_by_index[choice["index"]] = choice["finish_reason"]
    assert finish_by_index == {0: ds.RESPONSE_INCOMPLETE, 1: ds.RESPONSE_INCOMPLETE, 2: ds.RESPONSE_INCOMPLETE}
    assert _client_text(lines, 0) == "Hi"
    assert [frame["error"] for frame in _frames(lines) if frame.get("error")] == [
        {"message": ds.REDUCED_CONTEXT_MESSAGE, "finish_reason": ds.RESPONSE_INCOMPLETE}
    ]
    assert lines[-1] == "data: [DONE]\n\n"


async def test_stream_keeps_the_text_before_a_tool_call():
    sse = READY + _initial("||") + _append(TOOL_CALLS_JSON) + _status("FINISHED")
    account = FakeAccount([FakeResp(sse_text=sse)])
    lines = await _stream(account, tool_mode=True, tool_schemas=SCHEMAS)
    assert _client_text(lines) == "||"
    assert _client_finish(lines) == "tool_calls"
    account2 = FakeAccount([FakeResp(sse_text=sse)])
    result = await _collect(account2, tool_mode=True, tool_schemas=SCHEMAS)
    assert result["choices"][0]["message"]["content"] == "||"


async def test_send_completion_maps_body_read_failures_to_502():
    resp = FakeResp(body="upstream exploded", status=502)

    async def boom():
        raise httpx.ReadError("reset while reading the error body")

    resp.aread = boom
    with pytest.raises(HTTPException) as excinfo:
        await _send(resp)
    assert excinfo.value.status_code == 502
    assert "DeepSeek request failed" in str(excinfo.value.detail)


async def test_send_completion_maps_body_close_failures_to_502():
    resp = FakeResp(body="upstream exploded", status=502)
    resp.close_error = httpx.ReadError("reset while closing")
    with pytest.raises(HTTPException) as excinfo:
        await _send(resp)
    assert excinfo.value.status_code == 502
    assert "DeepSeek request failed" in str(excinfo.value.detail)
    assert resp.close_calls == 1


async def test_oversized_sse_buffer_maps_to_502():
    account = FakeAccount([HugeResp()])
    with pytest.raises(HTTPException) as excinfo:
        await _collect(account)
    assert excinfo.value.status_code == 502
    assert str(excinfo.value.detail).startswith("Stream processing failed: sse buffer exceeded")


async def test_stop_and_provider_status_share_the_provider_precedence():
    content_filter = READY + _initial("Hi world") + _status("CONTENT_FILTER")
    account = FakeAccount([FakeResp(sse_text=content_filter)])
    result = await _collect(account, stop=["world"])
    assert result["choices"][0]["finish_reason"] == "content_filter"
    account2 = FakeAccount([FakeResp(sse_text=content_filter)])
    lines = await _stream(account2, stop=["world"])
    assert _client_finish(lines) == "content_filter"
    wip = READY + _initial("Hi world") + _status("WIP")
    account3 = FakeAccount([FakeResp(sse_text=wip)])
    result3 = await _collect(account3, stop=["world"])
    assert result3["choices"][0]["finish_reason"] == "length"
    account4 = FakeAccount([FakeResp(sse_text=wip)])
    lines4 = await _stream(account4, stop=["world"])
    assert _client_finish(lines4) == "length"


async def test_max_tokens_with_a_tool_call_reports_tool_calls_in_both_modes():
    sse = READY + _initial("hello world this is a long explanation " + TOOL_CALLS_JSON) + _status("FINISHED")
    account = FakeAccount([FakeResp(sse_text=sse)])
    result = await _collect(account, tool_mode=True, tool_schemas=SCHEMAS, max_tokens=1)
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    assert result["choices"][0]["message"]["content"] == "hello"
    assert [call["function"]["name"] for call in result["choices"][0]["message"]["tool_calls"]] == ["get_weather"]
    account2 = FakeAccount([FakeResp(sse_text=sse)])
    lines = await _stream(account2, tool_mode=True, tool_schemas=SCHEMAS, max_tokens=1)
    assert _client_finish(lines) == "tool_calls"
    assert _client_text(lines) == "hello"


async def test_response_usage_keeps_total_equal_to_prompt_plus_completion():
    account = FakeAccount([FakeResp(sse_text=READY + _initial("hello world content here", accumulated=1) + _status("FINISHED"))])
    result = await _collect(account)
    usage = result["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["completion_tokens"] <= usage["total_tokens"]
    assert usage["completion_tokens"] == 6
