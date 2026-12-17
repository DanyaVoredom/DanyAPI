import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import HTTPException

from danyapi.api.schemas import ChatCompletionRequest
from danyapi.openai_compatible_api import collect_non_stream, prepare_payload, stream_openai


class _Account:
    def __init__(self, client: Any) -> None:
        self.client = client
        self.sem = asyncio.Semaphore(1)
        self.broken = False
        self.throttled = 0

    def mark_broken(self) -> None:
        self.broken = True

    def mark_throttle(self) -> None:
        self.throttled += 1


def _make_client(handler):
    transport = httpx.MockTransport(handler)
    http = httpx.AsyncClient(base_url="https://upstream.test/v1/", transport=transport)
    client = SimpleNamespace(
        provider="openai",
        api_key="secret-token",
        http=http,
        request_headers=lambda: {"Authorization": "Bearer secret-token"},
        upstream_model=lambda model: f"upstream-{model}",
    )
    return client


def _read_sse(lines: list[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for event in lines:
        for line in event.splitlines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            events.append(json.loads(line[5:].lstrip(" ")))
    return events


def test_prepare_payload_forwards_chat_fields_and_removes_danyapi_fields():
    req = ChatCompletionRequest(
        model="public-model",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        session_id="session",
        mcp=True,
        search=True,
        thinking=True,
        reasoning_effort="high",
        tools=[{"type": "function", "function": {"name": "lookup"}}],
    )
    client = SimpleNamespace(provider="openai", upstream_model=lambda model: f"upstream-{model}")

    payload = prepare_payload(req, "openai", client)

    assert payload["model"] == "upstream-public-model"
    assert payload["messages"] == [{"role": "user", "content": "hello"}]
    assert payload["tools"] == [{"type": "function", "function": {"name": "lookup"}}]
    assert payload["stream"] is True
    assert not {"session_id", "files", "mcp", "search", "thinking", "reasoning_effort"} & payload.keys()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n", 2),
        ("logprobs", True),
        ("logit_bias", {"1": 1}),
        ("top_logprobs", 1),
    ],
)
def test_prepare_payload_rejects_groq_unsupported_options(field, value):
    client = SimpleNamespace(provider="groq", upstream_model=lambda model: model)

    with pytest.raises(HTTPException) as exc:
        prepare_payload({"model": "llama", "messages": [], field: value}, "groq", client)

    assert exc.value.status_code == 400


def test_prepare_payload_rejects_files():
    client = SimpleNamespace(provider="openai", upstream_model=lambda model: model)

    with pytest.raises(HTTPException) as exc:
        prepare_payload({"model": "model", "messages": [], "files": [{"name": "a"}]}, "openai", client)

    assert exc.value.status_code == 400


async def test_collect_non_stream_posts_upstream_model_and_records_usage(monkeypatch):
    requests: list[httpx.Request] = []
    recorded: list[tuple] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "upstream-model",
                "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            },
        )

    client = _make_client(respond)
    account = _Account(client)
    monkeypatch.setattr(
        "danyapi.openai_compatible_api.record_usage_dict",
        lambda *args, **kwargs: recorded.append((args, kwargs)),
    )

    try:
        result = await collect_non_stream(
            account,
            "openai",
            "public-model",
            {"model": "upstream-model", "messages": [{"role": "user", "content": "hi"}]},
            user="user-1",
            session_id="session-1",
        )
    finally:
        await client.http.aclose()

    assert requests[0].url.path == "/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer secret-token"
    assert result["model"] == "public-model"
    assert recorded == [
        (
            ("openai", "public-model", {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}),
            {"user": "user-1", "session_id": "session-1"},
        )
    ]


@pytest.mark.parametrize(
    ("upstream_status", "expected_status", "broken", "throttled"),
    [(401, 401, True, 0), (403, 401, True, 0), (429, 429, False, 1), (400, 400, False, 0), (503, 502, False, 0)],
)
async def test_collect_non_stream_maps_upstream_errors_safely(upstream_status, expected_status, broken, throttled):
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(upstream_status, json={"error": {"message": "bad secret-token input"}})

    client = _make_client(respond)
    account = _Account(client)
    try:
        with pytest.raises(HTTPException) as exc:
            await collect_non_stream(account, "openai", "public-model", {"model": "upstream-model"})
    finally:
        await client.http.aclose()

    assert exc.value.status_code == expected_status
    assert "secret-token" not in str(exc.value.detail)
    assert account.broken is broken
    assert account.throttled == throttled


async def test_stream_normalizes_model_preserves_usage_and_records_usage(monkeypatch):
    recorded: list[tuple] = []
    events = [
        {
            "id": "chatcmpl-upstream",
            "object": "chat.completion.chunk",
            "model": "upstream-model",
            "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-upstream",
            "object": "chat.completion.chunk",
            "model": "upstream-model",
            "choices": [],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        },
    ]
    body = b"event: message\r\ndata: " + json.dumps(events[0]).encode() + b"\r\n\r\ndata: " + json.dumps(events[1]).encode() + b"\r\n\r\ndata: [DONE]\r\n\r\n"

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = _make_client(respond)
    account = _Account(client)
    monkeypatch.setattr(
        "danyapi.openai_compatible_api.record_usage_dict",
        lambda *args, **kwargs: recorded.append((args, kwargs)),
    )

    try:
        lines = [
            line
            async for line in stream_openai(
                account,
                "openai",
                "public-model",
                {"model": "upstream-model"},
                include_usage=True,
                user="user-1",
                session_id="session-1",
            )
        ]
    finally:
        await client.http.aclose()

    parsed = _read_sse(lines)
    assert [event["model"] for event in parsed] == ["public-model", "public-model"]
    assert parsed[0]["choices"][0]["delta"]["content"] == "hello"
    assert parsed[1]["usage"]["total_tokens"] == 3
    assert lines[-1] == "data: [DONE]\n\n"
    assert recorded == [
        (
            ("openai", "public-model", {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}),
            {"user": "user-1", "session_id": "session-1"},
        )
    ]


async def test_stream_emits_error_and_done_for_upstream_auth_error():
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": "invalid secret-token"}})

    client = _make_client(respond)
    account = _Account(client)
    try:
        lines = [line async for line in stream_openai(account, "openai", "public-model", {})]
    finally:
        await client.http.aclose()

    assert lines[-1] == "data: [DONE]\n\n"
    assert "secret-token" not in "".join(lines)
    assert account.broken is True
