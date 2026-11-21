from __future__ import annotations

import asyncio
import re
import ssl
import struct
from types import SimpleNamespace
from typing import Any

import httpcore
import pytest
from httpcore._backends.anyio import AnyIOBackend

from danyapi.aistudio import doh
from danyapi.aistudio.doh import (
    DEFAULT_DOH_URL,
    DNS_CLASS_IN,
    DNS_TYPE_A,
    DNS_TYPE_CNAME,
    DohError,
    DohNetworkBackend,
    DohResolver,
    _encode_name,
    _read_name,
    build_query,
    build_ssl_context,
    parse_answers,
)


def _dns_response(question: str, answers: list[tuple[int, bytes]]) -> bytes:
    header = struct.pack("!HHHHHH", 0x1234, 0x8180, 1, len(answers), 0, 0)
    body = _encode_name(question) + struct.pack("!HH", DNS_TYPE_A, DNS_CLASS_IN)
    for record_type, rdata in answers:
        body += b"\xc0\x0c" + struct.pack("!HHIH", record_type, DNS_CLASS_IN, 60, len(rdata)) + rdata
    return header + body


def _queue_resolver(monkeypatch: pytest.MonkeyPatch, resolver: DohResolver, replies: dict[str, list[str]]) -> list[str]:
    calls: list[str] = []

    async def query(host: str) -> list[str]:
        calls.append(host)
        return list(replies[host])

    monkeypatch.setattr(resolver, "_query", query)
    return calls


class _FakeResponse:
    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content


class _FakeAsyncClient:
    def __init__(self, response: _FakeResponse) -> None:
        self.response = response
        self.calls: list[tuple[str, bytes, dict[str, str]]] = []
        self.timeouts: list[float | None] = []

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None

    async def post(self, url: str, content: bytes | None = None, headers: dict[str, str] | None = None) -> _FakeResponse:
        self.calls.append((url, content or b"", dict(headers or {})))
        return self.response


def _patch_client(monkeypatch: pytest.MonkeyPatch, response: _FakeResponse) -> _FakeAsyncClient:
    client = _FakeAsyncClient(response)

    def factory(*, timeout: float | None = None) -> _FakeAsyncClient:
        client.timeouts.append(timeout)
        return client

    monkeypatch.setattr(doh, "httpx", SimpleNamespace(AsyncClient=factory))
    return client


class _FakeResolver:
    def __init__(self, addresses: list[str] | None = None, error: Exception | None = None) -> None:
        self.addresses: list[str] = list(addresses or [])
        self.error = error
        self.hosts: list[str] = []

    async def resolve(self, host: str) -> list[str]:
        self.hosts.append(host)
        if self.error is not None:
            raise self.error
        return list(self.addresses)


def _patch_super(monkeypatch: pytest.MonkeyPatch, failing: set[str] | None = None) -> list[tuple[str, int]]:
    broken = set(failing or ())
    calls: list[tuple[str, int]] = []

    async def connect(
        self: AnyIOBackend, host: str, port: int, timeout: float | None = None, local_address: str | None = None, socket_options: Any = None
    ) -> Any:
        calls.append((host, port))
        if host in broken:
            raise httpcore.ConnectError(f"connect failed for {host}")
        return object()

    monkeypatch.setattr(AnyIOBackend, "connect_tcp", connect)
    return calls


def test_encode_name_encodes_labels_and_skips_empties():
    assert _encode_name("example.com") == b"\x07example\x03com\x00"
    assert _encode_name(".example..com.") == b"\x07example\x03com\x00"
    assert _encode_name("") == b"\x00"
    assert _encode_name("...") == b"\x00"


def test_encode_name_uses_idna_for_unicode_labels():
    parts = ("münchen", "de")
    expected = b"".join(bytes([len(raw)]) + raw for raw in (part.encode("idna") for part in parts)) + b"\x00"
    assert _encode_name("münchen.de") == expected
    assert b"xn--" in expected


def test_encode_name_rejects_oversized_label():
    with pytest.raises(UnicodeEncodeError, match="label too long"):
        _encode_name("a" * 64 + ".com")
    assert _encode_name("a" * 63 + ".com") == b"\x3f" + b"a" * 63 + b"\x03com\x00"


def test_build_query_packs_header_and_question(monkeypatch):
    monkeypatch.setattr(doh.secrets, "randbelow", lambda upper: 0x1234)
    raw = build_query("a.example")
    assert raw[:12] == struct.pack("!HHHHHH", 0x1234, 0x0100, 1, 0, 0, 0)
    assert raw[12:] == b"\x01a\x07example\x00" + struct.pack("!HH", DNS_TYPE_A, DNS_CLASS_IN)


def test_read_name_reads_labels_pointers_and_replacements():
    assert _read_name(b"\x01a\x01b\x00", 0) == ("a.b", 5)
    assert _read_name(b"\x00", 0) == ("", 1)
    assert _read_name(b"\xc0\x02\x02ab\x00", 0) == ("ab", 2)
    assert _read_name(b"\xc0\x02\x00", 0) == ("", 2)
    assert _read_name(b"\x01\xff\x00", 0) == (b"\xff".decode("ascii", errors="replace"), 3)


def test_read_name_raises_on_truncated_input():
    with pytest.raises(DohError, match="truncated dns name"):
        _read_name(b"\x01a", 0)
    with pytest.raises(DohError, match="truncated dns label"):
        _read_name(b"\x03ab", 0)
    with pytest.raises(DohError, match="truncated dns pointer"):
        _read_name(b"\xc0", 0)


def test_parse_answers_reads_a_records_and_skips_others():
    payload = _dns_response("example.com", [(DNS_TYPE_A, b"\x01\x02\x03\x04"), (DNS_TYPE_CNAME, b"\x03www\x00"), (DNS_TYPE_A, b"\x05\x06\x07\x08")])
    assert parse_answers(payload) == ["1.2.3.4", "5.6.7.8"]
    assert parse_answers(_dns_response("example.com", [])) == []
    assert parse_answers(_dns_response("example.com", [(DNS_TYPE_A, b"\x01\x02\x03\x04\x05\x06")])) == []


def test_parse_answers_accepts_empty_message():
    assert parse_answers(struct.pack("!HHHHHH", 1, 0x8180, 0, 0, 0, 0)) == []


def test_parse_answers_rejects_short_and_truncated_messages():
    with pytest.raises(DohError, match="dns response is too short"):
        parse_answers(b"\x00" * 11)
    question = _encode_name("example.com") + struct.pack("!HH", DNS_TYPE_A, DNS_CLASS_IN)
    header = struct.pack("!HHHHHH", 1, 0x8180, 1, 1, 0, 0)
    with pytest.raises(DohError, match="truncated dns answer"):
        parse_answers(header + question + b"\xc0\x0c")
    record = b"\xc0\x0c" + struct.pack("!HHIH", DNS_TYPE_A, DNS_CLASS_IN, 60, 16)
    with pytest.raises(DohError, match="truncated dns record data"):
        parse_answers(header + question + record)


async def test_resolver_caches_addresses(monkeypatch):
    resolver = DohResolver()
    calls = _queue_resolver(monkeypatch, resolver, {"a.example": ["1.1.1.1"]})
    assert resolver.url == DEFAULT_DOH_URL
    assert await resolver.resolve("a.example") == ["1.1.1.1"]
    assert await resolver.resolve("a.example") == ["1.1.1.1"]
    assert calls == ["a.example"]


async def test_resolver_refreshes_expired_entries(monkeypatch):
    resolver = DohResolver(ttl=0.0)
    replies = {"a.example": ["1.1.1.1"]}
    calls = _queue_resolver(monkeypatch, resolver, replies)
    assert await resolver.resolve("a.example") == ["1.1.1.1"]
    replies["a.example"] = ["2.2.2.2"]
    assert await resolver.resolve("a.example") == ["2.2.2.2"]
    assert calls == ["a.example", "a.example"]


async def test_resolver_reuses_entry_added_while_waiting(monkeypatch):
    resolver = DohResolver()
    await resolver._lock.acquire()
    calls = _queue_resolver(monkeypatch, resolver, {"a.example": ["3.3.3.3"]})
    task = asyncio.create_task(resolver.resolve("a.example"))
    for _ in range(3):
        await asyncio.sleep(0)
    assert resolver._cache == {}
    resolver._cache["a.example"] = (doh.time.monotonic(), ["9.9.9.9"])
    resolver._lock.release()
    assert await task == ["9.9.9.9"]
    assert calls == []


async def test_resolver_evicts_oldest_entries(monkeypatch):
    monkeypatch.setattr(doh, "MAX_CACHE_ENTRIES", 2)
    resolver = DohResolver()
    replies = {f"h{index}.example": [f"10.0.0.{index}"] for index in range(4)}
    _queue_resolver(monkeypatch, resolver, replies)
    for host in replies:
        await resolver.resolve(host)
    assert sorted(resolver._cache) == ["h2.example", "h3.example"]


async def test_query_posts_dns_message(monkeypatch):
    payload = _dns_response("a.example", [(DNS_TYPE_A, b"\x5d\xb8\xd8\x22")])
    client = _patch_client(monkeypatch, _FakeResponse(200, payload))
    monkeypatch.setattr(doh, "build_query", lambda host: b"Q:" + host.encode())
    resolver = DohResolver(url="https://doh.example/query")
    assert await resolver._query("a.example") == ["93.184.216.34"]
    assert client.timeouts == [doh.RESOLVE_TIMEOUT]
    url, content, headers = client.calls[0]
    assert url == "https://doh.example/query"
    assert content == b"Q:a.example"
    assert headers == {"accept": "application/dns-message", "content-type": "application/dns-message"}


async def test_query_raises_on_bad_status(monkeypatch):
    _patch_client(monkeypatch, _FakeResponse(503, b""))
    resolver = DohResolver()
    with pytest.raises(DohError, match=re.escape("doh answered 503 for a.example")):
        await resolver._query("a.example")


async def test_query_raises_when_no_address(monkeypatch):
    monkeypatch.setattr(doh.secrets, "randbelow", lambda upper: 0x1234)
    _patch_client(monkeypatch, _FakeResponse(200, _dns_response("a.example", [])))
    resolver = DohResolver()
    with pytest.raises(DohError, match=re.escape("doh returned no address for a.example")):
        await resolver._query("a.example")


def test_backend_matches_default_and_custom_suffixes():
    backend = DohNetworkBackend(DohResolver())
    assert backend._in_scope("GOOGLE.com.") is True
    assert backend._in_scope("accounts.googleapis.com") is True
    assert backend._in_scope("googleusercontent.com") is True
    assert backend._in_scope("evilgoogle.com") is False
    assert backend._in_scope("google.com.evil.example") is False
    custom = DohNetworkBackend(DohResolver(), ["dns.test"])
    assert custom._in_scope("api.dns.test") is True
    assert custom._in_scope("other.example") is False


async def test_backend_passes_unmatched_hosts_to_super(monkeypatch):
    resolver = _FakeResolver(["1.2.3.4"])
    calls = _patch_super(monkeypatch)
    backend = DohNetworkBackend(resolver)
    assert await backend.connect_tcp("example.org", 443, timeout=1.0, local_address="0.0.0.0", socket_options=[(1, 2, 3)]) is not None
    assert calls == [("example.org", 443)]
    assert resolver.hosts == []


async def test_backend_connects_to_resolved_address(monkeypatch):
    resolver = _FakeResolver(["10.0.0.1"])
    calls = _patch_super(monkeypatch)
    backend = DohNetworkBackend(resolver)
    assert await backend.connect_tcp("dns.google.com", 443) is not None
    assert resolver.hosts == ["dns.google.com"]
    assert calls == [("10.0.0.1", 443)]


async def test_backend_falls_back_when_resolve_fails(monkeypatch, caplog):
    resolver = _FakeResolver(error=DohError("boom"))
    calls = _patch_super(monkeypatch)
    backend = DohNetworkBackend(resolver)
    with caplog.at_level("WARNING", logger="danyapi.aistudio.doh"):
        assert await backend.connect_tcp("www.google.com", 443) is not None
    assert calls == [("www.google.com", 443)]
    assert "doh resolve failed for www.google.com" in caplog.text


async def test_backend_falls_back_when_no_addresses(monkeypatch):
    resolver = _FakeResolver([])
    calls = _patch_super(monkeypatch)
    backend = DohNetworkBackend(resolver)
    assert await backend.connect_tcp("www.google.com", 443) is not None
    assert calls == [("www.google.com", 443)]


async def test_backend_tries_next_address_after_failure(monkeypatch):
    resolver = _FakeResolver(["10.0.0.1", "10.0.0.2"])
    calls = _patch_super(monkeypatch, failing={"10.0.0.1"})
    backend = DohNetworkBackend(resolver)
    assert await backend.connect_tcp("www.google.com", 443) is not None
    assert calls == [("10.0.0.1", 443), ("10.0.0.2", 443)]


async def test_backend_raises_last_connect_error(monkeypatch):
    resolver = _FakeResolver(["10.0.0.1", "10.0.0.2"])
    calls = _patch_super(monkeypatch, failing={"10.0.0.1", "10.0.0.2"})
    backend = DohNetworkBackend(resolver)
    with pytest.raises(httpcore.ConnectError, match=re.escape("connect failed for 10.0.0.2")):
        await backend.connect_tcp("www.google.com", 443)
    assert calls == [("10.0.0.1", 443), ("10.0.0.2", 443)]


def test_build_ssl_context_loads_certifi_bundle():
    context = build_ssl_context()
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
    assert context.get_ca_certs()
