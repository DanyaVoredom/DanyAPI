import asyncio
import json
import logging
import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import danyapi.api.deepseek as ds
from danyapi.alice.client import MAX_PENDING_FRAMES, AliceClient, AliceStream
from danyapi.api.schemas import ChatMessage
from danyapi.deepseek.client import DeepSeekError
from danyapi.duckai import api as duckai_api
from danyapi.duckai import attest
from danyapi.duckai.client import CATALOG_SCAN_LIMIT, DuckAIClient, DuckAIError, DuckAIEvent
from danyapi.gigachat import api as ga
from danyapi.gigachat import messages as gm

MODEL = "gpt-5.4-mini"
GIGA_MODEL = "GigaChat-2-Max"


def _frames(lines: list[str]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :].strip()
        if payload == "[DONE]":
            continue
        frames.append(json.loads(payload))
    return frames


def _pieces(frames: list[dict[str, Any]], key: str) -> str:
    parts: list[str] = []
    for frame in frames:
        for choice in frame.get("choices") or []:
            delta = choice.get("delta") or {}
            piece = delta.get(key)
            if isinstance(piece, str):
                parts.append(piece)
    return "".join(parts)


def _event(**kwargs: Any) -> DuckAIEvent:
    event = DuckAIEvent()
    for key, value in kwargs.items():
        setattr(event, key, value)
    return event


class _DuckStub:
    def __init__(self, events: list[DuckAIEvent]) -> None:
        self.events = events

    async def chat(self, messages, model=None, effort=None, *, can_use_tools=False, can_use_web_search=False):
        for event in self.events:
            yield event

    def invalidate_attestation(self) -> None:
        pass


class _GigaClient:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[dict, str]] = []

    async def chat(self, body: dict, model: str) -> Any:
        self.calls.append((body, model))
        return self.responses.pop(0)


class _GigaAccount:
    def __init__(self, client: Any) -> None:
        self.client = client
        self.sem = asyncio.Semaphore(1)
        self.broken = False

    def mark_broken(self) -> None:
        self.broken = True


class _SSEResponse:
    def __init__(self, raw: bytes) -> None:
        self.status_code = 200
        self._raw = raw
        self.closed = False

    async def aiter_bytes(self):
        yield self._raw

    async def aclose(self) -> None:
        self.closed = True


def _giga_sse(*payloads: dict) -> bytes:
    return b"".join(b"data: " + json.dumps(payload).encode() + b"\n\n" for payload in payloads)


class _AliceWS:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        self.sent.append(message)


class _UnreadableBody:
    is_stream_consumed = True

    @property
    def content(self) -> bytes:
        raise RuntimeError("body is gone")


class _RaisingPeerStream:
    def get_extra_info(self, name: str) -> Any:
        raise RuntimeError("peer is gone")


class _FixedPeerStream:
    def __init__(self, peer: Any) -> None:
        self._peer = peer

    def get_extra_info(self, name: str) -> Any:
        return self._peer


def _network_response(stream: Any) -> Any:
    return SimpleNamespace(extensions={"network_stream": stream})


class _BundleResponse:
    def __init__(self) -> None:
        self.headers: dict[str, str] = {}

    async def aiter_text(self):
        yield "x" * (CATALOG_SCAN_LIMIT + 1)


class _BundleStream:
    def __init__(self, response: _BundleResponse) -> None:
        self._response = response

    async def __aenter__(self) -> _BundleResponse:
        return self._response

    async def __aexit__(self, *exc: Any) -> bool:
        return False


class _BundleHttp:
    def stream(self, *args: Any, **kwargs: Any) -> _BundleStream:
        return _BundleStream(_BundleResponse())


def test_duckai_image_sizes_accepts_string_urls_and_skips_unusable_ones():
    first = "data:image/png;base64,AAAA"
    second = "data:image/png;base64,BBBB"
    content = [
        {"type": "image_url", "image_url": first},
        {"type": "image_url", "image_url": {"url": 7}},
        {"type": "image_url", "image_url": None},
        {"type": "image_url", "image_url": {"url": second}},
    ]
    assert duckai_api._image_sizes(content) == (2, len(first) + len(second))


def test_duckai_image_limits_reject_too_many_images_per_request():
    with pytest.raises(HTTPException) as excinfo:
        duckai_api._check_image_limits(1, duckai_api.MAX_IMAGES_PER_REQUEST + 1, 0)
    assert excinfo.value.status_code == 400
    assert "per request" in excinfo.value.detail


def test_duckai_clamp_effort_returns_none_without_ranked_efforts():
    assert duckai_api._clamp_effort("mistral-small-2603", "high") == "none"


def test_duckai_clean_call_passes_through_a_non_dict_function_and_cleans_arguments():
    raw = {"id": "c1", "function": "lookup"}
    assert duckai_api._clean_call(raw) is raw
    call = {"id": "c1", "function": {"name": "f", "arguments": '{"a": "<|DSML|>"}'}}
    cleaned = duckai_api._clean_call(call)
    assert cleaned["function"]["arguments"] == '{"a": " "}'
    assert call["function"]["arguments"] == '{"a": "<|DSML|>"}'


async def test_duckai_stream_drops_a_stop_marker_held_in_the_final_tail(monkeypatch):
    monkeypatch.setattr(duckai_api, "record_usage_dict", lambda *args, **kwargs: None)
    client = _DuckStub([_event(delta="answer <")])
    account = cast(Any, SimpleNamespace(sem=asyncio.Semaphore(1), client=client))
    lines = [line async for line in duckai_api.stream_openai(account, [ChatMessage(role="user", content="hi")], MODEL, stop=["<"])]
    frames = _frames(lines)
    assert _pieces(frames, "content") == "answer"
    assert "<" not in "".join(lines)


async def test_duckai_stream_flushes_the_reasoning_tail_held_by_the_filter(monkeypatch):
    recorded: list[str] = []
    monkeypatch.setattr(duckai_api, "record_usage_dict", lambda *args, **kwargs: recorded.append("usage"))
    client = _DuckStub([_event(reasoning="why<"), _event(finish="stop")])
    account = cast(Any, SimpleNamespace(sem=asyncio.Semaphore(1), client=client))
    lines = [line async for line in duckai_api.stream_openai(account, [ChatMessage(role="user", content="hi")], MODEL)]
    frames = _frames(lines)
    assert _pieces(frames, "reasoning_content") == "why<"
    assert _pieces(frames, "content") == ""
    assert recorded == ["usage"]


async def test_duckai_read_bundle_rejects_an_oversized_bundle():
    holder = cast(Any, SimpleNamespace(http=_BundleHttp(), _headers=lambda extra=None: {}))
    with pytest.raises(DuckAIError) as excinfo:
        await DuckAIClient._read_bundle(holder, "/bundle.js")
    assert "scan limit" in str(excinfo.value)


def test_attestation_join_drain_joins_a_live_thread(monkeypatch):
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    ticks = iter([0.0, 0.0, 1e9])
    monkeypatch.setattr(attest.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(attest, "SOLVER_JOIN_TIMEOUT_SEC", 0.01)
    attest._join_drain(thread)
    stop.set()
    thread.join(1.0)
    assert thread.is_alive() is False


async def test_gigachat_body_bytes_reports_an_unreadable_body():
    assert await ga._body_bytes(cast(Any, _UnreadableBody())) == b""


async def test_gigachat_stream_flushes_a_held_tail_when_the_finish_arrives(monkeypatch):
    monkeypatch.setattr(ga, "record_usage_dict", lambda *args, **kwargs: None)
    raw = _giga_sse(
        {"choices": [{"delta": {"role": "assistant", "content": "keep <"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    )
    client = _GigaClient([_SSEResponse(raw)])
    lines = [line async for line in ga.stream_openai(_GigaAccount(client), [ChatMessage(role="user", content="hi")], GIGA_MODEL)]
    assert _pieces(_frames(lines), "content") == "keep <"
    assert lines[-1] == ga.DONE_LINE


async def test_gigachat_stream_flushes_a_held_tail_at_the_end_of_the_stream(monkeypatch):
    monkeypatch.setattr(ga, "record_usage_dict", lambda *args, **kwargs: None)
    raw = _giga_sse({"choices": [{"delta": {"content": "tail <"}}]})
    client = _GigaClient([_SSEResponse(raw)])
    lines = [line async for line in ga.stream_openai(_GigaAccount(client), [ChatMessage(role="user", content="hi")], GIGA_MODEL)]
    assert _pieces(_frames(lines), "content") == "tail <"
    assert lines[-1] == ga.DONE_LINE


def test_peer_is_public_handles_probe_failures_and_non_ip_hosts():
    assert gm._peer_is_public(_network_response(_RaisingPeerStream())) is True
    assert gm._peer_is_public(_network_response(_FixedPeerStream(42))) is True
    assert gm._peer_is_public(_network_response(_FixedPeerStream("not-an-ip"))) is False
    assert gm._peer_is_public(_network_response(_FixedPeerStream(("8.8.8.8", 443)))) is True


async def test_prepare_session_retries_a_transport_error(monkeypatch):
    slept: list[float] = []

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr(ds, "asyncio", SimpleNamespace(sleep=fake_sleep))
    session = SimpleNamespace(last_message_id="m1")

    class _Sessions:
        def __init__(self) -> None:
            self.calls = 0

        async def obtain(self, existing_sid: str | None) -> tuple[Any, str]:
            self.calls += 1
            if self.calls == 1:
                raise DeepSeekError(ds.TRANSPORT_ERROR_CODE, "connection reset")
            return session, "s-key"

    account = cast(Any, SimpleNamespace(index=3, sessions=_Sessions()))
    pool = MagicMock()
    result = await ds._prepare_session(account, pool, None)
    assert result == (session, "s-key", "m1")
    assert account.sessions.calls == 2
    assert len(slept) == 1
    pool.register.assert_called_once_with(3, "s-key")


def test_alice_route_drops_frames_when_the_exchange_queue_is_full(caplog):
    client = AliceClient()
    queue = client._begin_exchange()
    for _ in range(MAX_PENDING_FRAMES):
        queue.put_nowait({"header": {}})
    with caplog.at_level(logging.DEBUG, logger="danyapi.alice"):
        client._route({"header": {"namespace": "Vins", "name": "TextOutput"}})
    assert caplog.messages == ["alice dropped a frame, the exchange backlog is full"]
    assert queue.qsize() == MAX_PENDING_FRAMES
    client._end_exchange()


async def test_alice_pump_continues_past_an_unrelated_system_frame(monkeypatch):
    client = AliceClient()
    ws = _AliceWS()
    client._ws = ws
    queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_PENDING_FRAMES)
    queue.put_nowait({"header": {"namespace": "System", "name": "Progress"}, "payload": {}})
    queue.put_nowait(
        {
            "header": {"namespace": "Vins", "name": "TextOutput"},
            "payload": {"version": "v1", "response": {"directives": [{"name": "print_text", "payload": {"text": "42"}}]}},
        }
    )
    monkeypatch.setattr(client, "_begin_exchange", lambda: queue)
    stream = AliceStream()
    await client._pump({"event": {}}, stream)
    assert stream.content == "42"
    assert stream.done is True
    assert len(ws.sent) == 1
