from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException

import danyapi.api.retry as retry_mod
import danyapi.qwen.api as qwen_api
from danyapi.qwen.client import QwenSession

TOOL_JSON = '{"tool_calls":[{"name":"get_weather","arguments":{"city":"Moscow"}}]}'

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]

SCHEMAS = qwen_api.toolemu.tool_schema_map(TOOLS)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr(retry_mod, "RETRY_BACKOFF_SEC", 0.0)
    monkeypatch.setattr(retry_mod, "RETRY_BACKOFF_JITTER", 0.0)


class _Resp:
    def __init__(self, sse: str, status: int = 200, content_type: str = "text/event-stream; charset=utf-8") -> None:
        self._body = sse.encode()
        self.status_code = status
        self.headers = {"content-type": content_type}
        self.closed = 0

    async def aiter_bytes(self):
        yield self._body

    async def aread(self):
        return self._body

    async def aclose(self):
        self.closed += 1


class _ReadFailResp(_Resp):
    def __init__(self, status: int, content_type: str) -> None:
        super().__init__("", status, content_type)

    async def aread(self):
        raise httpx.ReadError("body read failed")


class _Account:
    def __init__(self, responses=(), session: QwenSession | None = None) -> None:
        self.index = 0
        self.broken = False
        self.session = session or QwenSession(id="c1")
        self.sem = asyncio.Semaphore(1)
        self.client = MagicMock()
        self.client.completion = AsyncMock(side_effect=list(responses))
        self.client.stop_stream = AsyncMock()
        self.sessions = MagicMock()
        self.sessions.obtain = AsyncMock(return_value=(self.session, "s1"))
        self.sessions.get = MagicMock(return_value=self.session)
        self.sessions.forget = MagicMock()
        self.sessions.touch_last_message = MagicMock(side_effect=self._touch)

    def _touch(self, key, message_id):
        if message_id:
            self.session.last_response_id = message_id

    def mark_broken(self):
        self.broken = True


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _answer(text: str, rid: str = "r1", phase: str = "answer") -> str:
    return _event({"choices": [{"delta": {"content": text, "phase": phase}}], "response_id": rid})


def _error(code, details: str = "boom") -> str:
    return _event({"error": {"code": code, "details": details}, "response_id": "r1"})


def _sse(*parts: str, rid: str = "r1") -> str:
    created = _event({"response.created": {"chat_id": "c1", "parent_id": "p0", "response_id": rid}})
    return created + "".join(parts)


def _args(acct, **extra):
    args = {
        "account": acct,
        "pool": MagicMock(),
        "existing_sid": "s1",
        "lock": acct.sem,
        "prompt": "p",
        "model": "m",
        "model_id": "m",
        "thinking": False,
        "search": False,
        "messages": None,
        "cached_session": acct.session,
    }
    args.update(extra)
    return args


async def _collect(gen) -> list[str]:
    return [line async for line in gen]


def _payloads(lines: list[str]) -> list[dict]:
    out = []
    for line in lines:
        if not line.startswith("data: ") or line == "data: [DONE]\n\n":
            continue
        try:
            out.append(json.loads(line[len("data: ") :]))
        except ValueError:
            pass
    return out


def _content(lines: list[str]) -> str:
    parts = []
    for payload in _payloads(lines):
        for choice in payload.get("choices", []):
            text = (choice.get("delta") or {}).get("content")
            if text:
                parts.append(text)
    return "".join(parts)


def _finish(lines: list[str]) -> str | None:
    finish = None
    for payload in _payloads(lines):
        for choice in payload.get("choices", []):
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    return finish


def _tool_names(lines: list[str]) -> list[str]:
    names = []
    for payload in _payloads(lines):
        for choice in payload.get("choices", []):
            for call in (choice.get("delta") or {}).get("tool_calls") or []:
                name = (call.get("function") or {}).get("name")
                if name:
                    names.append(name)
    return names


async def test_parent_is_committed_before_the_account_lock_is_released():
    session = QwenSession(id="c1")
    acct = _Account(session=session)
    gate = asyncio.Event()
    calls: list[dict] = []

    async def completion(**kwargs):
        calls.append(kwargs)
        index = len(calls)
        if index == 1:
            await gate.wait()
        return _Resp(_sse(_answer("A" if index == 1 else "B", rid="rA" if index == 1 else "rB")))

    acct.client.completion = AsyncMock(side_effect=completion)
    task_a = asyncio.create_task(qwen_api.collect_non_stream(**_args(acct, prompt="p1")))
    await asyncio.sleep(0)
    task_b = asyncio.create_task(qwen_api.collect_non_stream(**_args(acct, prompt="p2")))
    await asyncio.sleep(0.02)
    gate.set()
    out_a, out_b = await asyncio.gather(task_a, task_b)

    assert out_a["choices"][0]["message"]["content"] == "A"
    assert out_b["choices"][0]["message"]["content"] == "B"
    assert calls[0]["parent_message_id"] is None
    assert calls[1]["parent_message_id"] == "rA"
    assert session.last_response_id == "rB"


async def test_session_setup_transport_error_maps_to_502():
    acct = _Account()
    acct.sessions.obtain = AsyncMock(side_effect=httpx.ConnectError("dns boom"))

    with pytest.raises(HTTPException) as excinfo:
        await qwen_api.collect_non_stream(**_args(acct))
    assert excinfo.value.status_code == 502
    assert "Qwen request failed" in excinfo.value.detail

    lines = await _collect(qwen_api.stream_openai(**_args(acct)))
    joined = "".join(lines)
    assert "Qwen request failed" in joined
    assert joined.rstrip().endswith("data: [DONE]")


async def test_error_body_read_failure_closes_the_response_and_maps_to_502():
    for status, content_type in ((429, "text/event-stream"), (200, "text/html")):
        resp = _ReadFailResp(status, content_type)
        client = MagicMock()
        client.completion = AsyncMock(return_value=resp)
        with pytest.raises(HTTPException) as excinfo:
            await qwen_api._send_completion(client, QwenSession(id="c1"), "p", "m", False, False)
        assert excinfo.value.status_code == 502
        assert "Qwen request failed" in excinfo.value.detail
        assert resp.closed == 1


async def test_cancelled_stream_keeps_the_turn_in_the_chain():
    acct = _Account([_Resp(_sse(_answer("partial"))), _Resp(_sse(_answer("second", rid="r2")))])
    gen = qwen_api.stream_openai(**_args(acct))
    await gen.__anext__()
    await gen.aclose()

    assert acct.session.last_response_id == "r1"
    acct.client.stop_stream.assert_awaited_once_with("c1", "r1")

    result = await qwen_api.collect_non_stream(**_args(acct))
    assert result["choices"][0]["message"]["content"] == "second"
    assert acct.client.completion.await_args_list[1].kwargs["parent_message_id"] == "r1"


async def test_stop_sequence_still_enforces_max_tokens():
    body = _sse(_answer("aaaa bbbb cccc dddd eeee "), _answer("STOP"), _answer("tail"))
    kwargs = {"stop": "STOP", "max_tokens": 2}

    non_acct = _Account([_Resp(body)])
    choice = (await qwen_api.collect_non_stream(**_args(non_acct, **kwargs)))["choices"][0]
    stream_acct = _Account([_Resp(body)])
    lines = await _collect(qwen_api.stream_openai(**_args(stream_acct, **kwargs)))

    assert choice["message"]["content"] == "aaaa bbbb"
    assert choice["finish_reason"] == "stop"
    assert _content(lines) == "aaaa bbbb"
    assert _finish(lines) == "stop"


async def test_stream_budget_boundary_matches_the_non_stream_text():
    body = _sse(_answer("aaaa bbbb "), _answer("cccc dddd"))
    kwargs = {"max_tokens": 2}

    non_acct = _Account([_Resp(body)])
    choice = (await qwen_api.collect_non_stream(**_args(non_acct, **kwargs)))["choices"][0]
    stream_acct = _Account([_Resp(body)])
    lines = await _collect(qwen_api.stream_openai(**_args(stream_acct, **kwargs)))

    assert choice["message"]["content"] == "aaaa bbbb"
    assert _content(lines) == "aaaa bbbb"


async def test_retryable_error_after_hidden_tool_content_retries():
    truncated = _sse(_answer(TOOL_JSON[:40]), _error("Too_Many_Requests", "please slow down"))
    good = _sse(_answer(TOOL_JSON))

    non_acct = _Account([_Resp(truncated), _Resp(good)])
    result = await qwen_api.collect_non_stream(**_args(non_acct, tool_mode=True, tool_schemas=SCHEMAS))
    assert non_acct.client.completion.await_count == 2
    calls = result["choices"][0]["message"]["tool_calls"]
    assert [call["function"]["name"] for call in calls] == ["get_weather"]

    stream_acct = _Account([_Resp(truncated), _Resp(good)])
    lines = await _collect(qwen_api.stream_openai(**_args(stream_acct, tool_mode=True, tool_schemas=SCHEMAS)))
    assert stream_acct.client.completion.await_count == 2
    assert _tool_names(lines) == ["get_weather"]
    assert "please slow down" not in "".join(lines)


async def test_tool_mode_stop_sequence_applies_to_the_visible_text():
    body = _sse(_answer("hello STOP " + TOOL_JSON))
    kwargs = {"tool_mode": True, "tool_schemas": SCHEMAS, "stop": "STOP"}

    non_acct = _Account([_Resp(body)])
    choice = (await qwen_api.collect_non_stream(**_args(non_acct, **kwargs)))["choices"][0]
    stream_acct = _Account([_Resp(body)])
    lines = await _collect(qwen_api.stream_openai(**_args(stream_acct, **kwargs)))

    assert choice["message"]["content"] == "hello "
    assert choice["finish_reason"] == "tool_calls"
    assert [call["function"]["name"] for call in choice["message"]["tool_calls"]] == ["get_weather"]
    assert _content(lines) == "hello "
    assert _tool_names(lines) == ["get_weather"]


async def test_tool_mode_text_after_the_call_matches_the_non_stream_path():
    kwargs = {"tool_mode": True, "tool_schemas": SCHEMAS}
    body = _sse(_answer("Before. " + TOOL_JSON + " After."))

    non_acct = _Account([_Resp(body)])
    choice = (await qwen_api.collect_non_stream(**_args(non_acct, **kwargs)))["choices"][0]
    stream_acct = _Account([_Resp(body)])
    lines = await _collect(qwen_api.stream_openai(**_args(stream_acct, **kwargs)))

    assert choice["message"]["content"] == "Before. After."
    assert _content(lines) == "Before. After."
    assert _tool_names(lines) == ["get_weather"]


async def test_tool_mode_max_tokens_finish_reason_matches_the_non_stream_path():
    body = _sse(_answer(TOOL_JSON + " trailing words"))
    kwargs = {"tool_mode": True, "tool_schemas": SCHEMAS, "max_tokens": 1}

    non_acct = _Account([_Resp(body)])
    choice = (await qwen_api.collect_non_stream(**_args(non_acct, **kwargs)))["choices"][0]
    stream_acct = _Account([_Resp(body)])
    lines = await _collect(qwen_api.stream_openai(**_args(stream_acct, **kwargs)))

    assert choice["message"]["content"] == "trailin"
    assert choice["finish_reason"] == "length"
    assert _content(lines) == "trailin"
    assert _finish(lines) == "length"


async def test_tool_mode_withheld_prefix_stays_before_the_tool_deltas():
    body = _sse(_answer("checking <" + TOOL_JSON))
    acct = _Account([_Resp(body)])
    lines = await _collect(qwen_api.stream_openai(**_args(acct, tool_mode=True, tool_schemas=SCHEMAS)))

    seen_call = False
    for payload in _payloads(lines):
        for chunk in payload.get("choices", []):
            delta = chunk.get("delta") or {}
            if delta.get("tool_calls"):
                seen_call = True
            if seen_call:
                assert not delta.get("content")
    assert _content(lines) == "checking <"
    assert _tool_names(lines) == ["get_weather"]


async def test_upstream_error_after_hidden_content_is_surfaced():
    kwargs = {"tool_mode": True, "tool_schemas": SCHEMAS}
    body = _sse(_answer(TOOL_JSON[:40]), _error("40014", "nope"))

    non_acct = _Account([_Resp(body)])
    with pytest.raises(HTTPException) as excinfo:
        await qwen_api.collect_non_stream(**_args(non_acct, **kwargs))
    assert excinfo.value.status_code == 502
    assert excinfo.value.detail == "nope"

    stream_acct = _Account([_Resp(body)])
    joined = "".join(await _collect(qwen_api.stream_openai(**_args(stream_acct, **kwargs))))
    assert "nope" in joined
    assert TOOL_JSON[:40] not in joined
