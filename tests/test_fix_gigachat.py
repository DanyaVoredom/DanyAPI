import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import HTTPException

from danyapi.api.schemas import ChatMessage
from danyapi.gigachat import api as ga
from danyapi.gigachat import messages as gm
from danyapi.gigachat.client import GigaChatError

MESSAGES = [ChatMessage(role="user", content="hi")]
MODEL = "GigaChat-2-Max"
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
IMAGE_MESSAGES = [ChatMessage(role="user", content=[{"type": "text", "text": "what"}, {"type": "image_url", "image_url": {"url": PNG}}])]


class _FakeResponse(httpx.Response):
    def __init__(self, chunks: list[bytes] | None = None, status_code: int = 200) -> None:
        super().__init__(status_code, content=b"".join(chunks or []))
        self._chunks = list(chunks or [])
        self.closed = False

    async def aiter_bytes(self, chunk_size: int | None = None) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class _Client:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[dict, str]] = []

    async def chat(self, body: dict, model: str) -> Any:
        self.calls.append((body, model))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _UploadClient(_Client):
    def __init__(self, error: BaseException) -> None:
        super().__init__([])
        self.error = error

    async def upload_file(self, filename: str, data: bytes, content_type: str, purpose: str = "general") -> str:
        raise self.error


class _Account:
    def __init__(self, client: Any) -> None:
        self.client = client
        self.sem = asyncio.Semaphore(1)
        self.broken = False

    def mark_broken(self) -> None:
        self.broken = True


class _Stub:
    async def upload_file(self, filename: str, data: bytes, content_type: str, purpose: str = "general") -> str:
        return "file-1"


def _sse(*payloads: Any) -> bytes:
    return b"".join(f"data: {json.dumps(p, ensure_ascii=False)}\n\n".encode() for p in payloads)


def _events(lines: list[str]) -> list[dict]:
    return [json.loads(line[len("data: ") :]) for line in lines if line.startswith("data: ") and line != ga.DONE_LINE]


def _content(events: list[dict]) -> str:
    return "".join(event["choices"][0]["delta"].get("content") or "" for event in events)


async def test_stream_stop_marker_split_across_deltas_is_enforced():
    raw = _sse(
        {"choices": [{"delta": {"role": "assistant", "content": "keep ST"}}]},
        {"choices": [{"delta": {"content": "OP drop"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    )
    client = _Client([_FakeResponse([raw])])

    events = _events([line async for line in ga.stream_openai(_Account(client), MESSAGES, MODEL, stop=["STOP"])])

    assert _content(events) == "keep "
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


async def test_stream_stop_marker_held_across_the_first_delta_leaves_nothing_to_leak():
    raw = _sse(
        {"choices": [{"delta": {"content": "ST"}}]},
        {"choices": [{"delta": {"content": "OP and more"}}]},
    )
    client = _Client([_FakeResponse([raw])])

    events = _events([line async for line in ga.stream_openai(_Account(client), MESSAGES, MODEL, stop="STOP")])

    assert _content(events) == ""
    assert "STOP" not in json.dumps(events)


async def test_stream_stop_marker_split_across_the_dsml_hold_boundary_is_enforced():
    raw = _sse(
        {"choices": [{"delta": {"content": "keep <"}}]},
        {"choices": [{"delta": {"content": "END> dropped"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    )
    client = _Client([_FakeResponse([raw])])

    events = _events([line async for line in ga.stream_openai(_Account(client), MESSAGES, MODEL, stop="<END>")])

    assert _content(events) == "keep "
    assert "<END>" not in json.dumps(events)


async def test_collect_non_stream_maps_an_upload_gigachat_error_to_http():
    account = _Account(_UploadClient(GigaChatError(429, "quota exceeded")))

    with pytest.raises(HTTPException) as exc:
        await ga.collect_non_stream(account, IMAGE_MESSAGES, MODEL)

    assert exc.value.status_code == 429
    assert exc.value.detail == "GigaChat error: quota exceeded"
    assert account.broken is False


async def test_collect_non_stream_marks_the_account_broken_on_an_upload_auth_error():
    account = _Account(_UploadClient(GigaChatError(401, "Unauthorized")))

    with pytest.raises(HTTPException) as exc:
        await ga.collect_non_stream(account, IMAGE_MESSAGES, MODEL)

    assert exc.value.status_code == 401
    assert exc.value.detail == "GigaChat error: Unauthorized"
    assert account.broken is True


async def test_collect_non_stream_maps_an_upload_transport_error_to_502():
    account = _Account(_UploadClient(httpx.ConnectError("connection refused")))

    with pytest.raises(HTTPException) as exc:
        await ga.collect_non_stream(account, IMAGE_MESSAGES, MODEL)

    assert exc.value.status_code == 502
    assert exc.value.detail == "GigaChat transport error: connection refused"


async def test_stream_maps_an_upload_auth_error_to_an_sse_frame():
    account = _Account(_UploadClient(GigaChatError(401, "Unauthorized")))

    lines = [line async for line in ga.stream_openai(account, IMAGE_MESSAGES, MODEL, session_id="s1")]

    events = _events(lines)
    assert events[0]["error"]["message"] == "GigaChat error: Unauthorized"
    assert events[0]["session_id"] == "s1"
    assert lines[-1] == ga.DONE_LINE
    assert account.broken is True


async def test_stream_maps_an_upload_transport_error_to_an_sse_frame():
    account = _Account(_UploadClient(httpx.ConnectError("connection refused")))

    lines = [line async for line in ga.stream_openai(account, IMAGE_MESSAGES, MODEL)]

    events = _events(lines)
    assert events[0]["error"]["message"] == "GigaChat transport error: connection refused"
    assert lines[-1] == ga.DONE_LINE


async def test_stream_reports_an_upstream_4xx_as_an_error_frame_instead_of_a_generic_500():
    resp = _FakeResponse([b'{"message": "rate limited"}'], 429)
    account = _Account(_Client([resp]))

    lines = [line async for line in ga.stream_openai(account, MESSAGES, MODEL)]

    events = _events(lines)
    assert events[0]["error"]["message"] == "GigaChat error: rate limited"
    assert lines[-1] == ga.DONE_LINE
    assert account.broken is False
    assert resp.closed is True


async def test_stream_marks_the_account_broken_on_an_upstream_401():
    resp = _FakeResponse([b'{"message": "token expired"}'], 401)
    account = _Account(_Client([resp]))

    lines = [line async for line in ga.stream_openai(account, MESSAGES, MODEL)]

    events = _events(lines)
    assert events[0]["error"]["message"] == "GigaChat error: token expired"
    assert lines[-1] == ga.DONE_LINE
    assert account.broken is True


async def test_build_messages_folds_parallel_tool_calls_without_losing_results():
    out, _spec, _call = await gm.build_messages(
        _Stub(),
        [
            ChatMessage(role="user", content="weather in two cities"),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Moscow"}'}},
                    {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}},
                ],
            ),
            ChatMessage(role="tool", tool_call_id="call_1", content='{"temp": 27}'),
            ChatMessage(role="tool", tool_call_id="call_2", content='{"temp": 19}'),
            ChatMessage(role="user", content="thanks"),
        ],
    )

    assert [message["role"] for message in out] == ["user", "assistant", "function", "assistant", "function", "user"]
    calls = [message["function_call"] for message in out if "function_call" in message]
    assert calls == [
        {"name": "get_weather", "arguments": {"city": "Moscow"}},
        {"name": "get_weather", "arguments": {"city": "Paris"}},
    ]
    functions = [message for message in out if message["role"] == "function"]
    assert [message["content"] for message in functions] == ['{"temp": 27}', '{"temp": 19}']
    assert [message["name"] for message in functions] == ["get_weather", "get_weather"]


async def test_build_messages_drops_a_tool_result_that_matches_no_call_instead_of_reordering_it():
    out, _spec, _call = await gm.build_messages(
        _Stub(),
        [
            ChatMessage(role="user", content="q"),
            ChatMessage(role="assistant", content="", tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]),
            ChatMessage(role="tool", name="g", tool_call_id="call_2", content='{"x":1}'),
            ChatMessage(role="user", content="next"),
        ],
    )

    assert [message["role"] for message in out] == ["user", "assistant", "user"]
    assert [message["function_call"]["name"] for message in out if "function_call" in message] == ["f"]
