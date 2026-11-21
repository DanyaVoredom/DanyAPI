from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fastapi import HTTPException

import danyapi.opencode.api as opencode_api
import danyapi.opencode.client as opencode_client
from danyapi.alice import api as alice_api
from danyapi.alice import client as alice_client
from danyapi.alice.client import AliceClient, AliceStream
from danyapi.api import chats as chats_mod
from danyapi.api.schemas import ChatCompletionRequest, ChatMessage
from danyapi.opencode.client import OpenCodeClient, error_message

MAX_CONTINUATIONS = alice_client.MAX_CONTINUATIONS
MAX_PENDING_FRAMES = alice_client.MAX_PENDING_FRAMES


class _AliceWS:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))


def _text_frame(text: str, is_end: bool | None = None) -> dict:
    payload: dict = {"text": text}
    if is_end is not None:
        payload["is_end"] = is_end
    return {
        "header": {"namespace": "Vins", "name": "TextOutput"},
        "payload": {"version": "v1", "response": {"directives": [{"name": "print_text", "payload": payload}]}},
    }


def _silent_frame() -> dict:
    return {"header": {"namespace": "Vins", "name": "TextOutput"}, "payload": {"version": "v1", "response": {}}}


def _system_frame(name: str) -> dict:
    return {"header": {"namespace": "System", "name": name}, "payload": {}}


def _alice_client(monkeypatch: pytest.MonkeyPatch, *frames: dict) -> tuple[AliceClient, _AliceWS]:
    client = AliceClient()
    ws = _AliceWS()
    client._ws = ws
    queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_PENDING_FRAMES)
    for frame in frames:
        queue.put_nowait(frame)
    monkeypatch.setattr(client, "_begin_exchange", lambda: queue)
    return client, ws


def test_merge_answer_prefers_the_longer_accumulated_text() -> None:
    assert alice_client.merge_answer("", "x") == "x"
    assert alice_client.merge_answer("part", "part two") == "part two"
    assert alice_client.merge_answer("part two", "two") == "part two"
    assert alice_client.merge_answer("one", "two") == "onetwo"


async def test_alice_waits_for_the_final_frame_and_joins_parts(monkeypatch) -> None:
    client, ws = _alice_client(monkeypatch, _text_frame("[part1] ", False), _text_frame("[part2]", True))
    stream = AliceStream()
    await client._pump({"event": {}}, stream)
    assert stream.content == "[part1] [part2]"
    assert stream.done is True
    assert len(ws.sent) == 1


async def test_alice_keeps_the_accumulated_answer_from_the_final_frame(monkeypatch) -> None:
    client, _ws = _alice_client(monkeypatch, _text_frame("Q1 partial", False), _text_frame("Q1 partial and complete", True))
    stream = AliceStream()
    await client._pump({"event": {}}, stream)
    assert stream.content == "Q1 partial and complete"
    assert stream.done is True


async def test_alice_completes_a_frame_without_the_end_flag(monkeypatch) -> None:
    client, _ws = _alice_client(monkeypatch, _text_frame("answer"))
    stream = AliceStream()
    await client._pump({"event": {}}, stream)
    assert stream.content == "answer"
    assert stream.done is True


async def test_alice_progress_frames_do_not_spend_the_continuation_budget(monkeypatch) -> None:
    frames = [_system_frame("Progress") for _ in range(MAX_CONTINUATIONS)]
    client, ws = _alice_client(monkeypatch, *frames, _text_frame("the real answer", True))
    stream = AliceStream()
    await client._pump({"event": {}}, stream)
    assert stream.content == "the real answer"
    assert stream.done is True
    assert len(ws.sent) == 1


async def test_alice_never_abandons_a_delivered_answer(monkeypatch) -> None:
    monkeypatch.setattr(alice_client, "CONTINUATION_DELAY", 0.0)
    silent = [_silent_frame() for _ in range(MAX_CONTINUATIONS)]
    client, ws = _alice_client(monkeypatch, _text_frame("partial answer", False), *silent)
    stream = AliceStream()
    await client._pump({"event": {}}, stream)
    assert stream.content == "partial answer"
    assert stream.done is False
    assert len(ws.sent) == MAX_CONTINUATIONS + 1


async def test_alice_returns_partial_content_when_the_stream_stalls(monkeypatch) -> None:
    client, _ws = _alice_client(monkeypatch, _text_frame("partial answer", False))
    client.frame_timeout = 0.01
    stream = AliceStream()
    await client._pump({"event": {}}, stream)
    assert stream.content == "partial answer"
    assert stream.done is False


def test_alice_reject_image_parts_allows_text_only() -> None:
    alice_api.reject_image_parts(None)
    alice_api.reject_image_parts([ChatMessage(role="user", content="hi")])
    alice_api.reject_image_parts([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    for part_type in ("image", "image_url", "input_image"):
        with pytest.raises(HTTPException) as excinfo:
            alice_api.reject_image_parts([{"role": "user", "content": [{"type": part_type, "image_url": "x"}]}])
        assert excinfo.value.status_code == 400


async def test_alice_chat_completions_rejects_image_content() -> None:
    request = ChatCompletionRequest(
        model="alice",
        messages=[ChatMessage(role="user", content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}])],
    )
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_alice(request, pool=cast(Any, SimpleNamespace()))
    assert excinfo.value.status_code == 400
    assert "image" in excinfo.value.detail


class _StreamClient:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    async def chat(self, body, model, session_id=None, request_id=None):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=self.payload)


class _JsonClient:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    async def chat(self, body, model, session_id=None, request_id=None):
        return httpx.Response(self.status, json=self.payload)


class _Account:
    def __init__(self, client) -> None:
        self.client = client
        self.sem = asyncio.Semaphore(1)
        self.broken = False

    def mark_broken(self) -> None:
        self.broken = True


def _user_message() -> SimpleNamespace:
    return SimpleNamespace(role="user", content="hi")


def _sse(payload: list[dict]) -> bytes:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in payload).encode() + b"data: [DONE]\n\n"


async def _stream_lines(account: _Account, **kwargs) -> list[str]:
    return [line async for line in opencode_api.stream_openai(account=account, messages=[_user_message()], model="m", **kwargs)]


def _delta_pieces(lines: list[str], field: str) -> str:
    pieces: list[str] = []
    for line in lines:
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        payload = json.loads(line[6:])
        for choice in payload.get("choices") or []:
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get(field), str):
                pieces.append(delta[field])
    return "".join(pieces)


def _tool_arguments(lines: list[str]) -> str:
    pieces: list[str] = []
    for line in lines:
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        payload = json.loads(line[6:])
        for choice in payload.get("choices") or []:
            delta = choice.get("delta")
            for call in (delta.get("tool_calls") if isinstance(delta, dict) else None) or []:
                arguments = (call.get("function") or {}).get("arguments")
                if isinstance(arguments, str):
                    pieces.append(arguments)
    return "".join(pieces)


async def test_opencode_stream_cuts_a_stop_marker_split_across_deltas() -> None:
    payload = _sse(
        [
            {"choices": [{"index": 0, "delta": {"content": "say x A"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "B y"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
    )
    lines = await _stream_lines(_Account(_StreamClient(payload)), stop=["AB"])
    text = "".join(lines)
    assert _delta_pieces(lines, "content") == "say x "
    assert "AB" not in text
    assert '"finish_reason": "stop"' in text


async def test_opencode_stream_serialises_dict_tool_arguments() -> None:
    payload = _sse(
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ]
    )
    lines = await _stream_lines(_Account(_StreamClient(payload)))
    assert json.loads(_tool_arguments(lines)) == {"a": 1}


async def test_opencode_stream_cleans_dsml_arguments_like_non_stream() -> None:
    arguments = '{"path": "a<||DSML||thinking>hidden</||DSML||thinking>b.py"}'
    non_stream = {
        "id": "x",
        "created": 1,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": arguments}}],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    result = await opencode_api.collect_non_stream(account=_Account(_JsonClient(non_stream)), messages=[_user_message()], model="m")
    expected = result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(expected) == {"path": "a b.py"}
    payload = _sse(
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "read", "arguments": arguments[:25]}}]},
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": arguments[25:]}}]}, "finish_reason": "tool_calls"}]},
        ]
    )
    lines = await _stream_lines(_Account(_StreamClient(payload)))
    streamed = _tool_arguments(lines)
    assert streamed == expected
    assert "DSML" not in streamed


async def test_opencode_non_stream_falls_back_when_created_is_not_numeric() -> None:
    payload = {
        "id": "x",
        "created": "yesterday",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    }
    before = int(time.time())
    result = await opencode_api.collect_non_stream(account=_Account(_JsonClient(payload)), messages=[_user_message()], model="m")
    assert before <= result["created"] <= int(time.time()) + 1


async def test_opencode_stream_surfaces_a_mid_stream_error_event() -> None:
    payload = _sse(
        [
            {"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]},
            {"error": {"type": "RateLimitError", "message": "rate limit reached mid stream"}},
        ]
    )
    lines = await _stream_lines(_Account(_StreamClient(payload)))
    text = "".join(lines)
    assert "partial" in text
    assert "rate limit reached mid stream" in text
    assert '"finish_reason": "error"' in text
    assert text.endswith("data: [DONE]\n\n")


def test_error_message_reads_flat_error_and_detail_payloads() -> None:
    assert error_message({"error": "Invalid API key"}, 401) == ("", "Invalid API key")
    assert error_message({"detail": "quota exceeded"}, 429) == ("", "quota exceeded")
    assert error_message({"error": {"type": "AuthError"}}, 401) == ("AuthError", "upstream returned 401")


async def test_opencode_non_stream_keeps_a_flat_error_reason() -> None:
    account = _Account(_JsonClient({"error": "Invalid API key"}, status=401))
    with pytest.raises(HTTPException) as excinfo:
        await opencode_api.collect_non_stream(account=account, messages=[_user_message()], model="m")
    assert excinfo.value.status_code == 401
    assert "Invalid API key" in excinfo.value.detail
    assert account.broken is True


def test_catalog_lock_works_across_event_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"opencode": {"models": {"m": {"name": "M"}}}})

    async def fetch() -> dict:
        client = OpenCodeClient()
        client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=opencode_client.BASE_URL)
        try:
            return await opencode_client.fetch_catalog(client)
        finally:
            await client.aclose()

    monkeypatch.setattr(opencode_client, "_CATALOG_CACHE", (None, 0.0))
    first = asyncio.run(fetch())
    monkeypatch.setattr(opencode_client, "_CATALOG_CACHE", (None, 0.0))
    second = asyncio.run(fetch())
    assert first == {"m": {"name": "M"}}
    assert second == {"m": {"name": "M"}}
