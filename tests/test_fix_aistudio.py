from __future__ import annotations

import asyncio
import json
import struct
import sys
import time
import types
from types import SimpleNamespace
from typing import Any, cast

import httpcore
import pytest
from httpcore._backends.anyio import AnyIOBackend

from danyapi.accounts import AccountPool, AccountPoolBusy
from danyapi.aistudio import browser as browser_module
from danyapi.aistudio import doh
from danyapi.aistudio.accounts import AistudioAccount
from danyapi.aistudio.browser import MINT_SCRIPT, MINT_TIMEOUT, READY_SCRIPT, STUDIO_URL, BrowserError, StudioBrowser
from danyapi.aistudio.client import AistudioError, AistudioTransport, StreamParser, event_parts
from danyapi.aistudio.doh import (
    DNS_CLASS_IN,
    DNS_FLAG_TC,
    DNS_TYPE_A,
    MAX_POINTER_HOPS,
    DohError,
    DohNetworkBackend,
    DohResolver,
    _encode_name,
    _read_name,
    build_query,
    parse_answers,
)


def _raw_event(text: str) -> bytes:
    part: list[Any] = [None, text]
    content = [[part], "model"]
    event = [[[content, 1]]]
    return json.dumps([event], ensure_ascii=False).encode()


def _collect_texts(chunks: list[bytes]) -> str:
    parser = StreamParser()
    texts: list[str] = []
    for chunk in chunks:
        for event in parser.feed(chunk):
            texts.extend(text for _kind, text in event_parts(event))
    return "".join(texts)


def test_stream_parser_keeps_split_multibyte_characters():
    text = "\u043f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440"
    raw = _raw_event(text)
    start = raw.index(text.encode())
    assert _collect_texts([raw[: start + 1], raw[start + 1 :]]) == text


def test_stream_parser_keeps_split_astral_characters():
    text = "a\U0001f600b"
    raw = _raw_event(text)
    start = raw.index(text.encode())
    assert _collect_texts([raw[: start + 2], raw[start + 2 :]]) == text


def test_stream_parser_still_replaces_invalid_utf8():
    assert list(StreamParser().feed(b'[["\xff\xfe"]]')) == [["\ufffd\ufffd"]]


class _StubResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body

    async def aread(self) -> bytes:
        return self._body

    async def aiter_stream(self):
        yield self._body

    async def aclose(self) -> None:
        return None


class _RecordingPool:
    def __init__(self) -> None:
        self.requests: list[httpcore.Request] = []

    async def handle_async_request(self, request: httpcore.Request) -> _StubResponse:
        self.requests.append(request)
        return _StubResponse(200, b"ok")

    async def aclose(self) -> None:
        return None


async def test_transport_applies_the_configured_timeout():
    transport = AistudioTransport("SAPISID=s", timeout=2.5)
    pool = _RecordingPool()
    transport._pool = cast(Any, pool)
    await transport.stream("https://example.com/rpc", b"[]")
    assert pool.requests[0].extensions["timeout"] == {"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}
    await transport.aclose()


async def test_transport_read_timeout_bounds_a_stalled_upstream():
    handlers: list[Any] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        handlers.append(asyncio.current_task())
        try:
            await reader.read(65536)
            await asyncio.sleep(30)
        finally:
            writer.close()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    assert server.sockets is not None
    port = server.sockets[0].getsockname()[1]
    transport = AistudioTransport("SAPISID=s", timeout=0.3)
    try:
        with pytest.raises(AistudioError) as excinfo:
            await asyncio.wait_for(transport.stream(f"http://127.0.0.1:{port}/rpc", b"[]"), timeout=10.0)
        assert excinfo.value.status == 504
    finally:
        await transport.aclose()
        server.close()
        for task in handlers:
            task.cancel()
        if handlers:
            await asyncio.gather(*handlers, return_exceptions=True)
        await server.wait_closed()


class _HangingPage:
    def __init__(self, ready: bool = True, answer_ready: bool = True) -> None:
        self.ready = ready
        self.answer_ready = answer_ready

    async def evaluate(self, script: str, arg: object = None) -> object:
        if script == READY_SCRIPT and self.answer_ready:
            return self.ready
        await asyncio.Event().wait()
        return None


async def test_mint_token_times_out_when_the_callback_never_fires(monkeypatch):
    monkeypatch.setattr(browser_module, "MINT_TIMEOUT", 0.05)
    browser = StudioBrowser()
    browser._started = True
    browser._page = _HangingPage()
    with pytest.raises(BrowserError, match="timed out"):
        await asyncio.wait_for(browser.mint_token("binding"), timeout=2.0)


async def test_ensure_ready_deadline_fires_while_evaluate_hangs(monkeypatch):
    monkeypatch.setattr(browser_module, "READY_POLL_SEC", 0.0)
    browser = StudioBrowser()
    browser._page = _HangingPage(answer_ready=False)
    with pytest.raises(BrowserError, match="did not initialize in time"):
        await asyncio.wait_for(browser.ensure_ready(timeout=0.05), timeout=2.0)


def test_mint_script_has_a_reject_timeout_path():
    assert "reject" in MINT_SCRIPT
    assert str(int(MINT_TIMEOUT * 1000)) in MINT_SCRIPT


class _PageStub:
    def __init__(self, fail_goto: bool) -> None:
        self.url = STUDIO_URL
        self.fail_goto = fail_goto

    async def goto(self, url: str, **kwargs: Any) -> None:
        if self.fail_goto:
            raise RuntimeError("net::ERR_CONNECTION_RESET")
        self.url = url

    def locator(self, selector: str) -> Any:
        raise RuntimeError("unexpected locator")

    async def evaluate(self, script: str, arg: object = None) -> object:
        return True

    async def wait_for_url(self, *args: Any, **kwargs: Any) -> None:
        return None


class _ContextStub:
    def __init__(self, page: _PageStub) -> None:
        self.page = page

    async def add_init_script(self, script: str) -> None:
        return None

    async def new_page(self) -> _PageStub:
        return self.page

    async def storage_state(self, path: str | None = None) -> dict[str, Any]:
        return {}

    async def cookies(self) -> list[dict[str, Any]]:
        return []


class _BrowserStub:
    def __init__(self, page: _PageStub) -> None:
        self.page = page
        self.closed = False

    async def new_context(self, storage_state: str | None = None, locale: str | None = None) -> _ContextStub:
        return _ContextStub(self.page)

    async def close(self) -> None:
        self.closed = True


class _ManagerStub:
    def __init__(self, browser: _BrowserStub) -> None:
        self.browser = browser
        self.exited = 0

    async def __aenter__(self) -> _BrowserStub:
        return self.browser

    async def __aexit__(self, *exc: object) -> bool:
        self.exited += 1
        return False


class _CamoufoxAsyncModule(types.ModuleType):
    AsyncCamoufox: object


class _CamoufoxPackage(types.ModuleType):
    async_api: types.ModuleType


async def test_start_closes_browser_and_manager_when_setup_fails(monkeypatch):
    created: list[tuple[_ManagerStub, _BrowserStub]] = []
    attempts = [0]

    def factory(**kwargs: Any) -> _ManagerStub:
        attempts[0] += 1
        launched = _BrowserStub(_PageStub(fail_goto=attempts[0] == 1))
        manager = _ManagerStub(launched)
        created.append((manager, launched))
        return manager

    module = _CamoufoxAsyncModule("camoufox.async_api")
    module.AsyncCamoufox = factory
    package = _CamoufoxPackage("camoufox")
    package.async_api = module
    monkeypatch.setitem(sys.modules, "camoufox", package)
    monkeypatch.setitem(sys.modules, "camoufox.async_api", module)
    browser = StudioBrowser()
    with pytest.raises(RuntimeError, match="ERR_CONNECTION_RESET"):
        await browser.start()
    manager, launched = created[0]
    assert launched.closed is True
    assert manager.exited == 1
    assert browser._manager is None
    assert browser._browser is None
    assert browser._context is None
    assert browser._page is None
    assert browser._started is False
    await browser.start()
    assert browser._started is True
    assert browser._manager is created[1][0]


class _StopStub:
    async def stop(self) -> None:
        return None


class _TransportStub:
    async def request(self, url: str, body: bytes) -> bytes:
        return b"[]"

    async def aclose(self) -> None:
        return None


class _AuthClientStub:
    def __init__(self) -> None:
        self.calls = 0

    async def check_auth(self) -> bool:
        self.calls += 1
        return True


async def test_mark_broken_stamp_keeps_the_pool_busy_then_allows_a_revive():
    account = AistudioAccount(0, "user@example.com:secret", cast(Any, _StopStub()), cast(Any, _TransportStub()))
    auth = _AuthClientStub()
    account.client = cast(Any, auth)
    pool = AccountPool([account], label="aistudio")
    assert account.broken_at is None
    account.mark_broken()
    assert account.broken is True
    assert account.broken_at is not None
    stamp = account.broken_at
    account.mark_broken()
    assert account.broken_at == stamp
    with pytest.raises(AccountPoolBusy):
        await pool.acquire(None, 0.05)
    assert auth.calls == 0
    account.broken_at = time.monotonic() - pool._REVIVE_COOLDOWN - 1.0
    assert await pool.revive_broken(1.0) is account
    assert account.broken is False
    assert account.broken_at is None
    assert auth.calls == 1


def test_read_name_rejects_self_referential_pointer():
    with pytest.raises(DohError, match="pointer"):
        _read_name(b"\xc0\x00\x00", 0)


def test_read_name_rejects_pointer_loops():
    data = struct.pack("!H", 0xC000 | 2) + struct.pack("!H", 0xC000 | 0)
    with pytest.raises(DohError, match="pointer"):
        _read_name(data, 0)


def test_read_name_rejects_pointer_chains_above_the_cap():
    hops = MAX_POINTER_HOPS + 2
    data = b"".join(struct.pack("!H", 0xC000 | (2 * ((index + 1) % hops))) for index in range(hops))
    with pytest.raises(DohError, match="pointer"):
        _read_name(data, 0)


def test_parse_answers_rejects_self_referential_question_name():
    message = (
        struct.pack("!HHHHHH", 0x1111, 0x8180, 1, 1, 0, 0)
        + struct.pack("!H", 0xC00C)
        + struct.pack("!HH", DNS_TYPE_A, DNS_CLASS_IN)
        + b"\x00"
        + struct.pack("!HHIH", DNS_TYPE_A, DNS_CLASS_IN, 60, 4)
        + b"\x01\x02\x03\x04"
    )
    with pytest.raises(DohError, match="pointer"):
        parse_answers(message)


def test_parse_answers_rejects_pointer_loop_in_answers():
    question = _encode_name("google.com") + struct.pack("!HH", DNS_TYPE_A, DNS_CLASS_IN)
    pointer_offset = 12 + len(question)
    message = (
        struct.pack("!HHHHHH", 0x1111, 0x8180, 1, 1, 0, 0)
        + question
        + struct.pack("!H", 0xC000 | pointer_offset)
        + struct.pack("!HHIH", DNS_TYPE_A, DNS_CLASS_IN, 60, 4)
        + b"\x01\x02\x03\x04"
        + struct.pack("!H", 0xC000 | pointer_offset)
    )
    with pytest.raises(DohError, match="pointer"):
        parse_answers(message)


def _dns_reply(question: str, answers: list[bytes], *, message_id: int = 0x1234, flags: int = 0x8180) -> bytes:
    header = struct.pack("!HHHHHH", message_id, flags, 1, len(answers), 0, 0)
    body = _encode_name(question) + struct.pack("!HH", DNS_TYPE_A, DNS_CLASS_IN)
    for rdata in answers:
        body += b"\xc0\x0c" + struct.pack("!HHIH", DNS_TYPE_A, DNS_CLASS_IN, 60, len(rdata)) + rdata
    return header + body


class _FakeResponse:
    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content


class _FakeAsyncClient:
    def __init__(self, response: _FakeResponse) -> None:
        self.response = response

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def post(self, url: str, content: bytes | None = None, headers: dict[str, str] | None = None) -> _FakeResponse:
        return self.response


def test_parse_answers_rejects_a_truncated_reply(monkeypatch):
    monkeypatch.setattr(doh.secrets, "randbelow", lambda upper: 0x1234)
    query = build_query("a.example")
    reply = _dns_reply("a.example", [b"\x01\x02\x03\x04"], flags=0x8180 | DNS_FLAG_TC)
    with pytest.raises(DohError, match="truncated"):
        parse_answers(reply, query)


def test_parse_answers_checks_id_and_question_against_the_query(monkeypatch):
    monkeypatch.setattr(doh.secrets, "randbelow", lambda upper: 0x1234)
    query = build_query("a.example")
    assert parse_answers(_dns_reply("a.example", [b"\x01\x02\x03\x04"]), query) == ["1.2.3.4"]
    with pytest.raises(DohError, match="does not match"):
        parse_answers(_dns_reply("a.example", [b"\x06\x06\x06\x06"], message_id=0x2222), query)
    with pytest.raises(DohError, match="does not match"):
        parse_answers(_dns_reply("evil.example", [b"\x06\x06\x06\x06"]), query)


async def test_query_rejects_a_reply_for_another_query(monkeypatch):
    monkeypatch.setattr(doh.secrets, "randbelow", lambda upper: 0x1234)
    reply = _dns_reply("evil.example", [b"\x06\x06\x06\x06"], message_id=0x2222)
    client = _FakeAsyncClient(_FakeResponse(200, reply))
    monkeypatch.setattr(doh, "httpx", SimpleNamespace(AsyncClient=lambda **kwargs: client))
    resolver = DohResolver()
    with pytest.raises(DohError, match="does not match"):
        await resolver._query("a.example")
    assert resolver._cache == {}


async def test_query_accepts_and_caches_a_matching_reply(monkeypatch):
    monkeypatch.setattr(doh.secrets, "randbelow", lambda upper: 0x1234)
    reply = _dns_reply("a.example", [b"\x01\x02\x03\x04"])
    client = _FakeAsyncClient(_FakeResponse(200, reply))
    monkeypatch.setattr(doh, "httpx", SimpleNamespace(AsyncClient=lambda **kwargs: client))
    resolver = DohResolver()
    assert await resolver._query("a.example") == ["1.2.3.4"]
    assert await resolver.resolve("a.example") == ["1.2.3.4"]


class _ResolverStub:
    def __init__(self, addresses: list[str]) -> None:
        self.addresses = addresses

    async def resolve(self, host: str) -> list[str]:
        return list(self.addresses)


def _patch_backend_connect(monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, Any]) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []

    async def connect(
        self: AnyIOBackend, host: str, port: int, timeout: float | None = None, local_address: str | None = None, socket_options: Any = None
    ) -> Any:
        calls.append((host, port))
        outcome = outcomes.get(host)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(AnyIOBackend, "connect_tcp", connect)
    return calls


async def test_backend_tries_remaining_addresses_after_a_connect_timeout(monkeypatch):
    calls = _patch_backend_connect(monkeypatch, {"10.0.0.1": httpcore.ConnectTimeout("slow"), "10.0.0.2": "stream"})
    backend = DohNetworkBackend(cast(Any, _ResolverStub(["10.0.0.1", "10.0.0.2"])))
    assert await backend.connect_tcp("www.google.com", 443) == "stream"
    assert calls == [("10.0.0.1", 443), ("10.0.0.2", 443)]


async def test_backend_raises_the_last_timeout_after_trying_every_address(monkeypatch):
    calls = _patch_backend_connect(monkeypatch, {"10.0.0.1": httpcore.ConnectTimeout("a"), "10.0.0.2": httpcore.ConnectTimeout("b")})
    backend = DohNetworkBackend(cast(Any, _ResolverStub(["10.0.0.1", "10.0.0.2"])))
    with pytest.raises(httpcore.ConnectTimeout, match="b"):
        await backend.connect_tcp("www.google.com", 443)
    assert calls == [("10.0.0.1", 443), ("10.0.0.2", 443)]
