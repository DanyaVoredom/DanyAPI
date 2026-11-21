from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import httpcore
import pytest
from fastapi import HTTPException

from danyapi.aistudio import api as aistudio_api
from danyapi.aistudio import client as aistudio_client
from danyapi.aistudio.accounts import AistudioAccount, AistudioClient
from danyapi.aistudio.browser import BrowserError
from danyapi.aistudio.client import (
    LIST_MODELS_URL,
    AistudioError,
    AistudioTransport,
    StreamParser,
    auth_header,
    build_contents,
    build_list_models_request,
    build_request,
    event_parts,
    parse_models,
)

CONTENTS: list[Any] = [[[[None, "hi"]], "user"]]


def _event(text: str, thought: bool = False) -> list:
    part: list[object] = [None, text]
    if thought:
        part = [None] * 12
        part.append(1)
        part[1] = text
    content = [[part], "model"]
    return [[[content, 1]]]


class _Message:
    def __init__(self, role: str, content: Any, name: str | None = None) -> None:
        self.role = role
        self.content = content
        self.name = name


def _body(*events: list) -> list[bytes]:
    raw = json.dumps(list(events)).encode()
    middle = len(raw) // 2
    return [raw[:middle], raw[middle:]]


def _sse_texts(lines: list[str]) -> list[str]:
    texts: list[str] = []
    for line in lines:
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
        if delta:
            texts.append(delta)
    return texts


def _sse_payloads(lines: list[str]) -> list[dict]:
    payloads: list[dict] = []
    for line in lines:
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            payloads.append(json.loads(line[6:]))
    return payloads


class _ChunkResponse:
    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error
        self.closed = False

    async def aiter_stream(self):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def aclose(self) -> None:
        self.closed = True


class _MintBrowser:
    def __init__(self) -> None:
        self.bindings: list[str] = []
        self.error: Exception | None = None

    async def mint_token(self, binding: str) -> str:
        self.bindings.append(binding)
        if self.error is not None:
            raise self.error
        return "tok"


class _AccountTransport:
    def __init__(self, response: _ChunkResponse | None = None, error: AistudioError | None = None) -> None:
        self.response = response
        self.error = error
        self.attempts = 0

    async def stream(self, url: str, body: bytes) -> _ChunkResponse:
        self.attempts += 1
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


class _Account:
    def __init__(self, response: _ChunkResponse | None = None, error: AistudioError | None = None) -> None:
        self.transport = _AccountTransport(response, error)
        self.browser = _MintBrowser()
        self.sem = asyncio.Semaphore(1)
        self.refresh_count = 0

    async def refresh_cookies(self) -> None:
        self.refresh_count += 1


class _AsyncioShim:
    def __init__(self) -> None:
        self.slept: list[float] = []

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)


async def test_stream_openai_caps_length_and_emits_usage():
    account = _Account(_ChunkResponse(_body(_event("abcdefghijkl"))))
    lines = [line async for line in aistudio_api.stream_openai(account, [_Message("user", "hi")], max_tokens=2, include_usage=True)]
    assert _sse_texts(lines) == ["abcdefghijk"]
    payloads = _sse_payloads(lines)
    assert payloads[-2]["choices"][0]["finish_reason"] == "length"
    assert payloads[-1]["usage"]["total_tokens"] > 0
    assert lines[-1] == aistudio_api.DONE_LINE


async def test_stream_openai_skips_thoughts_and_applies_stop():
    account = _Account(_ChunkResponse(_body(_event("hmm", thought=True), _event("hello STO"), _event("P!"), _event(" world"))))
    lines = [line async for line in aistudio_api.stream_openai(account, [_Message("user", "hi")], stop=["STOP"])]
    assert _sse_texts(lines) == ["hello "]


async def test_stream_openai_drops_tail_when_stop_completes():
    account = _Account(_ChunkResponse(_body(_event("hello STO"), _event("<"))))
    lines = [line async for line in aistudio_api.stream_openai(account, [_Message("user", "hi")], stop=["<"])]
    assert _sse_texts(lines) == ["hello STO"]


async def test_stream_openai_flushes_held_tail():
    account = _Account(_ChunkResponse(_body(_event("hi<"))))
    lines = [line async for line in aistudio_api.stream_openai(account, [_Message("user", "hi")], stop=["STOP"])]
    assert _sse_texts(lines) == ["hi<"]


async def test_stream_openai_emits_empty_delta_for_thought_only():
    account = _Account(_ChunkResponse(_body(_event("think", thought=True))))
    lines = [line async for line in aistudio_api.stream_openai(account, [_Message("user", "hi")])]
    assert _sse_texts(lines) == []
    assert _sse_payloads(lines)[-2]["choices"][0]["delta"] == {"content": ""}
    assert lines[-1] == aistudio_api.DONE_LINE


async def test_stream_openai_emits_error_sse_on_http_exception():
    account = _Account(error=AistudioError(429, "slow down"))
    lines = [line async for line in aistudio_api.stream_openai(account, [_Message("user", "hi")])]
    assert account.transport.attempts == 1
    payloads = _sse_payloads(lines)
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert payloads[1]["error"]["message"] == "slow down"
    assert lines[-1] == aistudio_api.DONE_LINE


async def test_iter_text_maps_aistudio_error_from_stream():
    response = _ChunkResponse([], AistudioError(500, "boom"))
    account = _Account(response)
    with pytest.raises(HTTPException) as excinfo:
        async for _ in aistudio_api._iter_text(account, CONTENTS, "m", {}):
            pass
    assert excinfo.value.status_code == 502
    assert response.closed is True


async def test_iter_text_reraises_http_exception_from_mint():
    account = _Account()
    account.browser.error = RuntimeError("no botguard")
    with pytest.raises(HTTPException) as excinfo:
        async for _ in aistudio_api._iter_text(account, CONTENTS, "m", {}):
            pass
    assert excinfo.value.status_code == 502
    assert "botguard" in str(excinfo.value.detail)


async def test_iter_text_wraps_unexpected_stream_error():
    response = _ChunkResponse([], ValueError("kaboom"))
    account = _Account(response)
    with pytest.raises(HTTPException) as excinfo:
        async for _ in aistudio_api._iter_text(account, CONTENTS, "m", {}):
            pass
    assert excinfo.value.status_code == 502
    assert "kaboom" in str(excinfo.value.detail)
    assert response.closed is True


async def test_open_stream_retries_auth_error_once(monkeypatch):
    shim = _AsyncioShim()
    monkeypatch.setattr(aistudio_api, "asyncio", shim)
    account = _Account(error=AistudioError(401, "bad auth"))
    with pytest.raises(HTTPException) as excinfo:
        await aistudio_api._open_stream(account, CONTENTS, "gemini-flash-latest", {})
    assert excinfo.value.status_code == 401
    assert account.transport.attempts == 2
    assert account.refresh_count == 2
    assert shim.slept == [1.0]
    assert len(set(account.browser.bindings)) == 1


async def test_open_stream_reports_failure_without_attempts(monkeypatch):
    monkeypatch.setattr(aistudio_api, "TOKEN_ATTEMPTS", 0)
    with pytest.raises(HTTPException) as excinfo:
        await aistudio_api._open_stream(_Account(), CONTENTS, "gemini-flash-latest", {})
    assert excinfo.value.status_code == 502
    assert excinfo.value.detail == "aistudio request failed"


async def test_collect_non_stream_returns_completion():
    account = _Account(_ChunkResponse(_body(_event("Hel"), _event("lo"))))
    result = await aistudio_api.collect_non_stream(account, [_Message("user", "hi")], session_id="s1", user="u")
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["total_tokens"] > 0
    assert result["session_id"] == "s1"


def test_error_flags_and_status_fallback():
    assert AistudioError(401, "x").is_auth is True
    assert AistudioError(403, "x").is_auth is True
    assert AistudioError(400, "x").is_auth is False
    assert AistudioError(429, "x").is_retryable is True
    assert AistudioError(504, "x").is_retryable is True
    assert AistudioError(400, "x").is_retryable is False
    assert aistudio_api._status_for(AistudioError(302, "x")) == 502
    assert aistudio_api._status_for(AistudioError(404, "x")) == 400


def test_build_contents_flattens_text_shapes():
    contents, system = build_contents(
        [
            _Message("system", ""),
            _Message("user", ["a", {"type": "text", "text": "b"}, {"type": "text", "text": 5}, {"type": "image", "text": "c"}, 7]),
            _Message("user", None),
            _Message("user", ""),
            _Message("assistant", 42),
            _Message("tool", 5),
        ]
    )
    assert system == []
    assert contents == [
        [[[None, "ab"]], "user"],
        [[[None, "42"]], "model"],
        [[[None, "[tool result for tool]\n5"]], "user"],
    ]
    fallback, _ = build_contents(None)
    assert fallback == [[[[None, "Hello"]], "user"]]


def test_build_contents_folds_system_prompt():
    contents, system = build_contents([_Message("system", "Be nice"), _Message("user", "hi")])
    assert system == ["Be nice"]
    assert contents == [[[[None, "Follow these instructions for the rest of the conversation:\nBe nice\n\nhi"]], "user"]]


def test_build_request_applies_generation_overrides():
    body = json.loads(build_request("models/gemini-flash-latest", CONTENTS, "tok", temperature=0.1, top_p=0.9, top_k=5))
    assert body[0] == "models/gemini-flash-latest"
    assert body[3][4] == 0.1
    assert body[3][5] == 0.9
    assert body[3][6] == 5
    assert body[4] == "tok"
    with pytest.raises(AistudioError):
        auth_header({})


def test_build_list_models_request_is_empty_array():
    assert build_list_models_request() == b"[]"


def test_stream_parser_resyncs_and_skips_broken_frames():
    parser = StreamParser()
    assert list(parser.feed(b"noise")) == []
    assert list(parser.feed(b"[[1,2],")) == [[1, 2]]
    assert list(parser.feed(b"[3]]")) == [[3]]
    assert list(StreamParser().feed(b'[["a\\"b"]]')) == [['a"b']]
    assert list(StreamParser().feed(b"[[x]]")) == []


def test_event_parts_rejects_malformed_events():
    def _wrap(content: Any) -> list:
        return [[[content, 1]]]

    assert list(event_parts(None)) == []
    assert list(event_parts([])) == []
    assert list(event_parts([None])) == []
    assert list(event_parts([[None]])) == []
    assert list(event_parts(_wrap("oops"))) == []
    assert list(event_parts(_wrap([None, "model"]))) == []
    assert list(event_parts(_wrap([["bad"], "model"]))) == []
    assert list(event_parts(_wrap([[[None, 5]], "model"]))) == []


def test_parse_models_skips_malformed_entries():
    assert parse_models(b"nope") == []
    assert parse_models(json.dumps({"models": []}).encode()) == []
    payload = json.dumps(
        [
            [
                "entry",
                [42, None, "1.0"],
                ["models/plain", None, "1.0", "Plain", "d"],
                ["models/imagen", None, "1.0", "Imagen", "d", 10, 5, ["predict"]],
                ["models/ok", None, "1.0", "Ok", "d", 10, 5, ["generateContent"]],
            ]
        ]
    ).encode()
    models = parse_models(payload)
    assert [model["id"] for model in models] == ["plain", "ok"]
    assert "context_length" not in models[0]
    assert models[1]["context_length"] == 10
    assert models[1]["max_output_tokens"] == 5


class _PoolResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body
        self.closed = False

    async def aread(self) -> bytes:
        return self._body

    async def aclose(self) -> None:
        self.closed = True


class _Pool:
    def __init__(self, response: _PoolResponse | None = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.requests: list[httpcore.Request] = []
        self.closed = False

    async def handle_async_request(self, request: httpcore.Request) -> _PoolResponse:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response

    async def aclose(self) -> None:
        self.closed = True


async def test_transport_headers_cookies_and_aclose():
    transport = AistudioTransport("A=1; SAPISID=s")
    assert transport.cookies == {"A": "1", "SAPISID": "s"}
    assert transport.visit_id.startswith("v1_")
    transport.update_cookies("SAPISID=u; B=2")
    assert transport.cookies == {"SAPISID": "u", "B": "2"}
    headers = {name.decode(): value.decode() for name, value in transport._headers("https://example.com/x/y", b"abc")}
    assert headers["host"] == "example.com"
    assert headers["content-length"] == "3"
    assert headers["authorization"].startswith("SAPISIDHASH ")
    assert headers["x-aistudio-visit-id"] == transport.visit_id
    assert headers["cookie"] == "SAPISID=u; B=2"
    await transport.aclose()


async def test_transport_uses_doh_backend_when_configured(monkeypatch):
    seen: list[Any] = []

    class _Backend:
        def __init__(self, resolver: Any) -> None:
            seen.append(resolver)

    monkeypatch.setattr(aistudio_client, "DohNetworkBackend", _Backend)
    transport = AistudioTransport("A=1", doh_url="https://xbox-dns.ru/dns-query", timeout=5.0)
    assert transport.timeout == 5.0
    assert seen and seen[0].url == "https://xbox-dns.ru/dns-query"
    await transport.aclose()


async def test_transport_request_and_stream_success():
    transport = AistudioTransport("SAPISID=s")
    response = _PoolResponse(200, b"payload")
    pool = _Pool(response)
    transport._pool = cast(Any, pool)
    assert await transport.request("https://example.com/rpc", b"[]") == b"payload"
    assert response.closed is True
    streamed = await transport.stream("https://example.com/rpc", b"[]")
    assert streamed is response
    assert len(pool.requests) == 2
    assert pool.requests[0].method == b"POST"
    await transport.aclose()
    assert pool.closed is True


async def test_transport_surfaces_network_error():
    transport = AistudioTransport("SAPISID=s")
    transport._pool = cast(Any, _Pool(error=httpcore.NetworkError("down")))
    with pytest.raises(AistudioError) as excinfo:
        await transport.stream("https://example.com/rpc", b"[]")
    assert excinfo.value.status == 502
    assert "aistudio transport error" in excinfo.value.message
    await transport.aclose()


async def test_transport_error_message_variants():
    transport = AistudioTransport("SAPISID=s")
    plain = _PoolResponse(500, b"boom")
    transport._pool = cast(Any, _Pool(plain))
    with pytest.raises(AistudioError) as excinfo:
        await transport.stream("https://example.com/rpc", b"[]")
    assert excinfo.value.message == "aistudio error 500: boom"
    assert plain.closed is True
    region = _PoolResponse(403, b'[null, "region blocked"]')
    transport._pool = cast(Any, _Pool(region))
    with pytest.raises(AistudioError) as excinfo:
        await transport.stream("https://example.com/rpc", b"[]")
    assert excinfo.value.status == 403
    assert "AISTUDIO_DOH_URL" in excinfo.value.message
    assert region.closed is True
    structured = _PoolResponse(500, b'{"detail": "x"}')
    transport._pool = cast(Any, _Pool(structured))
    with pytest.raises(AistudioError) as excinfo:
        await transport.stream("https://example.com/rpc", b"[]")
    assert excinfo.value.message == 'aistudio error 500: {"detail": "x"}'
    await transport.aclose()


class _StudioBrowserFake:
    def __init__(self) -> None:
        self.cookies_value = "SAPISID=s"
        self.cookies_error: Exception | None = None
        self.stop_error: Exception | None = None
        self.stop_count = 0

    async def cookies(self) -> str:
        if self.cookies_error is not None:
            raise self.cookies_error
        return self.cookies_value

    async def stop(self) -> None:
        self.stop_count += 1
        if self.stop_error is not None:
            raise self.stop_error


class _StudioTransportFake:
    def __init__(self) -> None:
        self.requests: list[tuple[str, bytes]] = []
        self.error: Exception | None = None
        self.close_error: Exception | None = None
        self.closed = 0

    async def request(self, url: str, body: bytes) -> bytes:
        self.requests.append((url, body))
        if self.error is not None:
            raise self.error
        return b"ok"

    async def aclose(self) -> None:
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error


async def test_aistudio_client_check_auth_paths():
    transport = _StudioTransportFake()
    client = AistudioClient(cast(Any, _StudioBrowserFake()), cast(Any, transport))
    assert await client.check_auth() is True
    assert transport.requests == [(LIST_MODELS_URL, b"[]")]
    transport.error = AistudioError(401, "nope")
    assert await client.check_auth() is False
    transport.error = RuntimeError("boom")
    assert await client.check_auth() is False


async def test_aistudio_client_aclose_swallows_failures():
    browser = _StudioBrowserFake()
    transport = _StudioTransportFake()
    client = AistudioClient(cast(Any, browser), cast(Any, transport))
    await client.aclose()
    assert transport.closed == 1
    assert browser.stop_count == 1
    transport.close_error = RuntimeError("close")
    browser.stop_error = RuntimeError("stop")
    await client.aclose()
    assert transport.closed == 2
    assert browser.stop_count == 2


async def test_aistudio_account_state_and_cookie_refresh():
    browser = _StudioBrowserFake()
    transport = AistudioTransport("A=1")
    account = AistudioAccount(3, "user@example.com:pass", cast(Any, browser), transport, stable_id="stable")
    assert account.index == 3
    assert account.login == "user@example.com:pass"
    assert account.stable_id == "stable"
    assert account.broken is False
    assert account.broken_at is None
    assert isinstance(account.client, AistudioClient)
    assert account.label == "aistudio#3"
    assert account.info() == {"index": 3, "login": "user@example.com:pass", "broken": False}
    account.mark_broken()
    account.mark_broken()
    assert account.info()["broken"] is True
    await account.refresh_cookies()
    assert transport.cookies == {"SAPISID": "s"}
    browser.cookies_value = ""
    await account.refresh_cookies()
    assert transport.cookies == {"SAPISID": "s"}
    browser.cookies_error = BrowserError("no cookies")
    with pytest.raises(AistudioError) as excinfo:
        await account.refresh_cookies()
    assert excinfo.value.status == 502
    assert excinfo.value.message == "no cookies"
    await transport.aclose()
