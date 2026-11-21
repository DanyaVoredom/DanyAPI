import json

import httpx
import pytest

from danyapi.mistral import client as mistral
from danyapi.mistral.client import (
    BOOTSTRAP_PATH,
    CHAT_BASE,
    CHAT_PATH,
    LOGIN_FLOW_PATH,
    LOGIN_PATH,
    NEW_CHAT_PATH,
    RATE_LIMIT_CODE,
    MistralAuthError,
    MistralChatClient,
    MistralChatError,
    MistralEvent,
    _error,
    _iter_lines,
    _kratos_error,
    _new_chat_body,
    _rate_limited_code,
    _safe_json,
    _split_login,
    catalog_models,
    parse_line,
)

NEW_CHAT_URL_PATH = NEW_CHAT_PATH.split("?", 1)[0]
STREAM_HEADERS = {"content-type": "text/event-stream"}


class _Chunked:
    def __init__(self, chunks):
        self._chunks = chunks

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk


class _BadRead(httpx.Response):
    async def aread(self):
        raise httpx.ReadError("read failed")


async def _lines_then_timeout(resp):
    yield _delta_line("hi")
    raise httpx.ReadTimeout("slow")


async def _timeout_lines(resp):
    raise httpx.ReadTimeout("slow")
    yield ""


def _client(handler, **kwargs):
    client = MistralChatClient(**kwargs)
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=CHAT_BASE)
    return client


def _bootstrap_ok(request):
    return httpx.Response(200, json={})


def _sse(*lines):
    return ("\n".join(lines) + "\n").encode()


def _line(payload):
    return "15:" + json.dumps(payload)


def _delta_line(text):
    return _line({"json": {"type": "message", "patches": [{"op": "append", "path": "/text", "value": text}]}})


def _chat_payload(chat_id):
    return {"result": {"json": {"chatId": chat_id}}}


def test_chat_error_stores_flags():
    err = MistralChatError(429, "slow", rate_limited=True, auth=True, retryable=True)
    assert err.code == 429
    assert err.message == "slow"
    assert err.rate_limited is True
    assert err.is_auth is True
    assert err.is_retryable is True
    assert str(err) == "Mistral Le Chat error 429: slow"


def test_error_helper_extracts_detail_and_flags():
    err = _error(503, {"detail": "down"}, "ignored")
    assert err.code == 503
    assert err.message == "down"
    assert err.rate_limited is False
    assert err.is_retryable is True
    assert err.is_auth is False


def test_error_helper_extracts_nested_message_and_fallbacks():
    assert _error(400, {"detail": {"message": "inner"}}).message == "inner"
    assert _error(400, {"message": "top"}).message == "top"
    assert _error(400, {"message": {"message": 5}}).message == "upstream returned 400"
    assert _error(400, {"message": {"message": ""}}).message == "upstream returned 400"
    assert _error(400, {}, "custom").message == "custom"
    assert _error(500, None).message == "upstream returned 500"
    assert _error(500, None).is_retryable is True
    rate = _error(429, {"detail": "slow"})
    assert rate.rate_limited is True
    assert rate.is_retryable is False
    assert _error(401, {"detail": "nope"}).is_auth is True


def test_safe_json_returns_payload_or_none():
    assert _safe_json(httpx.Response(200, json={"a": 1})) == {"a": 1}
    assert _safe_json(httpx.Response(200, text="<html>")) is None


def test_event_defaults():
    event = MistralEvent()
    assert event.delta == ""
    assert event.finish is None


def test_new_chat_body_wraps_message_and_files():
    body = _new_chat_body("hi")
    assert body["0"]["json"]["files"] == []
    assert body["0"]["json"]["content"] == [{"type": "text", "text": "hi"}]
    assert body["0"]["json"]["productType"] == "chat"
    assert body["0"]["json"]["incognito"] is True
    files = [{"name": "a.txt"}]
    assert _new_chat_body("hi", files)["0"]["json"]["files"] == files


def test_parse_line_ignores_noise():
    assert parse_line("", {}) is None
    assert parse_line("   ", {}) is None
    assert parse_line("no colon here", {}) is None
    assert parse_line("abc:1", {}) is None
    assert parse_line("1:{bad json", {}) is None
    assert parse_line("1:[1,2]", {}) is None
    assert parse_line('1:{"json": [1,2]}', {}) is None
    assert parse_line('2:{"json":{}}', {}) is None
    assert parse_line('15:{"json":{"type":"presence"}}', {}) is None


def test_parse_line_null_payloads():
    assert parse_line("7:null", {}) is None
    assert parse_line("15:null", {}) is None
    event = parse_line("8:null", {})
    assert event is not None
    assert event.finish == "stop"
    assert event.delta == ""
    assert parse_line("8:", {}) is not None


def test_parse_line_finish_frame_with_payload():
    event = parse_line('8:{"json":{"anything":1}}', {})
    assert event is not None
    assert event.finish == "stop"


def test_parse_line_raises_rate_limit():
    with pytest.raises(MistralChatError) as excinfo:
        parse_line('6:{"json":{"internalCode":6200}}', {})
    assert excinfo.value.code == 429
    assert excinfo.value.rate_limited is True
    assert "rate limited" in excinfo.value.message
    with pytest.raises(MistralChatError) as excinfo:
        parse_line('6:{"json":{"message":"slow down","retryAfterSeconds":5}}', {})
    assert excinfo.value.code == 429
    assert "5 seconds" in excinfo.value.message


def test_parse_line_raises_chat_error():
    with pytest.raises(MistralChatError) as excinfo:
        parse_line('6:{"json":{"message":"upstream kaput"}}', {})
    assert excinfo.value.code == 502
    assert excinfo.value.message == "upstream kaput"
    assert excinfo.value.is_retryable is False
    with pytest.raises(MistralChatError) as excinfo:
        parse_line('6:{"json":{"internalCode":7}}', {})
    assert excinfo.value.message == "{'internalCode': 7}"


def test_parse_line_bootstrap_sets_chat_id():
    state = {}
    assert parse_line('15:{"json":{"type":"bootstrap","chat":{"id":"c9"}}}', state) is None
    assert state["chat_id"] == "c9"
    state2 = {}
    assert parse_line('15:{"json":{"type":"bootstrap","chat":"nope"}}', state2) is None
    assert parse_line('15:{"json":{"type":"bootstrap"}}', state2) is None
    assert "chat_id" not in state2


def test_parse_line_message_patches():
    patches = [
        42,
        {"op": "replace"},
        {"op": "replace", "path": "/"},
        {"op": "replace", "path": "/contentChunks/0", "value": [{"type": "text", "text": "he"}, {"type": "text"}, {"type": "text", "text": 5}]},
        {"op": "replace", "path": "/contentChunks", "value": "not-a-list"},
        {"op": "append", "path": "/message/text", "value": "llo"},
        {"op": "append", "path": "/message/text", "value": 7},
        {"op": "append", "path": "/other", "value": "z"},
    ]
    state = {}
    event = parse_line(_line({"json": {"type": "message", "patches": patches}}), state)
    assert event is not None
    assert event.delta == "llo"
    assert state["assistant_seen"] is True
    assert state["chunks"] == ["llo"]


def test_parse_line_message_without_patches():
    state = {}
    event = parse_line('15:{"json":{"type":"message"}}', state)
    assert event is not None
    assert event.delta == ""
    assert "chunks" not in state


def test_split_login_variants():
    assert _split_login("a@b.c:pw") == ("a@b.c", "pw")
    assert _split_login("  a@b.c  :pw") == ("a@b.c", "pw")
    assert _split_login("a:b:c") == ("a", "b:c")
    assert _split_login("nopass") == ("", "")
    assert _split_login(":pw") == ("", "")
    assert _split_login("a@b.c:") == ("", "")
    assert _split_login("") == ("", "")


async def test_iter_lines_splits_chunks_and_flushes_tail():
    lines = [line async for line in _iter_lines(_Chunked([b"", b"a\n\n", b"b", b"c\n\xd0", b"\x94d"]))]
    assert lines == ["a", "bc", "\u0414d"]


async def test_iter_lines_raises_on_oversized_line(monkeypatch):
    monkeypatch.setattr(mistral, "MAX_SSE_LINE_CHARS", 8)
    with pytest.raises(MistralChatError) as excinfo:
        _ = [line async for line in _iter_lines(_Chunked([b"123456789"]))]
    assert excinfo.value.code == 502
    assert "8 character limit" in excinfo.value.message


def test_kratos_error_collects_messages():
    payload = {
        "ui": {
            "messages": [{"type": "error", "text": "a"}, {"type": "error"}, {"type": "info", "text": "b"}, "junk"],
            "nodes": [{"messages": [{"type": "error", "text": "c"}, {"type": "error", "text": 5}]}, "junk", {}],
        }
    }
    assert _kratos_error(httpx.Response(400, json=payload)) == "a; c"
    assert _kratos_error(httpx.Response(400, json="nope")) == ""
    assert _kratos_error(httpx.Response(400, json={"ui": 5})) == ""
    assert _kratos_error(httpx.Response(400, json={"ui": {"messages": None, "nodes": None}})) == ""


def test_rate_limited_code_checks_the_payload():
    assert _rate_limited_code(None) is False
    assert _rate_limited_code({"code": RATE_LIMIT_CODE}) is True
    assert _rate_limited_code({"code": 1}) is False


def test_can_auth_variants():
    assert MistralChatClient().can_auth is False
    assert MistralChatClient(session_token="tok").can_auth is True
    assert MistralChatClient(login="a@b.c:pw").can_auth is True


async def test_bootstrap_runs_once():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={})

    client = _client(handler)
    try:
        await client._bootstrap()
        await client._bootstrap()
        assert calls == [BOOTSTRAP_PATH]
        assert client._bootstrapped is True
    finally:
        await client.aclose()


async def test_bootstrap_tolerates_transport_failure():
    def handler(request):
        raise httpx.ConnectError("no route", request=request)

    client = _client(handler)
    try:
        await client._bootstrap()
        assert client._bootstrapped is True
    finally:
        await client.aclose()


async def test_token_uses_cache_and_invalidate_forces_login():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == LOGIN_FLOW_PATH:
            return httpx.Response(200, json={"id": "flow-1"})
        if request.url.path == LOGIN_PATH:
            return httpx.Response(200, json={"session_token": "tok-2"})
        return httpx.Response(200, json={})

    client = _client(handler, session_token="tok-1", login="a@b.c:pw")
    try:
        assert await client.token() == "tok-1"
        client.invalidate_token()
        assert await client.token() == "tok-2"
        assert calls == [("GET", BOOTSTRAP_PATH), ("GET", LOGIN_FLOW_PATH), ("POST", LOGIN_PATH)]
    finally:
        await client.aclose()


async def test_login_requires_credentials():
    client = MistralChatClient()
    try:
        with pytest.raises(MistralAuthError):
            await client.login()
    finally:
        await client.aclose()


async def test_login_exchanges_credentials_for_a_session_token():
    seen = []

    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == LOGIN_FLOW_PATH:
            return httpx.Response(200, json={"id": "flow-1"})
        seen.append(request)
        return httpx.Response(200, json={"session_token": "tok-2"})

    client = _client(handler, login=" a@b.c :pw")
    try:
        assert await client.login() == "tok-2"
        assert client._token == "tok-2"
        assert client.can_auth is True
        request = seen[0]
        assert request.url.params["flow"] == "flow-1"
        sent = json.loads(request.content)
        assert sent == {"method": "password", "identifier": "a@b.c", "password": "pw", "csrf_token": ""}
    finally:
        await client.aclose()


async def test_login_flow_status_error():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(503, json={})

    client = _client(handler, login="a@b.c:pw")
    try:
        with pytest.raises(MistralAuthError) as excinfo:
            await client.login()
        assert "503" in str(excinfo.value)
    finally:
        await client.aclose()


async def test_login_flow_without_id():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(200, text="not json")

    client = _client(handler, login="a@b.c:pw")
    try:
        with pytest.raises(MistralAuthError) as excinfo:
            await client.login()
        assert "no flow id" in str(excinfo.value)
    finally:
        await client.aclose()


async def test_login_flow_json_without_id():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"error": "x"})

    client = _client(handler, login="a@b.c:pw")
    try:
        with pytest.raises(MistralAuthError) as excinfo:
            await client.login()
        assert "no flow id" in str(excinfo.value)
    finally:
        await client.aclose()


async def test_login_post_error_uses_kratos_detail():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == LOGIN_FLOW_PATH:
            return httpx.Response(200, json={"id": "flow-1"})
        return httpx.Response(400, json={"ui": {"messages": [{"type": "error", "text": "bad creds"}]}})

    client = _client(handler, login="a@b.c:pw")
    try:
        with pytest.raises(MistralAuthError) as excinfo:
            await client.login()
        assert str(excinfo.value) == "bad creds"
    finally:
        await client.aclose()


async def test_login_post_error_without_detail():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == LOGIN_FLOW_PATH:
            return httpx.Response(200, json={"id": "flow-1"})
        return httpx.Response(400, text="<html>")

    client = _client(handler, login="a@b.c:pw")
    try:
        with pytest.raises(MistralAuthError) as excinfo:
            await client.login()
        assert "login failed with 400" in str(excinfo.value)
    finally:
        await client.aclose()


async def test_login_post_non_json():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == LOGIN_FLOW_PATH:
            return httpx.Response(200, json={"id": "flow-1"})
        return httpx.Response(200, text="nope")

    client = _client(handler, login="a@b.c:pw")
    try:
        with pytest.raises(MistralAuthError) as excinfo:
            await client.login()
        assert "non-JSON" in str(excinfo.value)
    finally:
        await client.aclose()


async def test_login_post_without_session_token():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == LOGIN_FLOW_PATH:
            return httpx.Response(200, json={"id": "flow-1"})
        return httpx.Response(200, json={"session_token": ""})

    client = _client(handler, login="a@b.c:pw")
    try:
        with pytest.raises(MistralAuthError) as excinfo:
            await client.login()
        assert "no session token" in str(excinfo.value)
    finally:
        await client.aclose()


async def test_auth_headers_use_the_token():
    client = MistralChatClient(session_token="tok")
    try:
        assert await client._auth_headers() == {"Authorization": "Bearer tok"}
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "payload, chat_id",
    [
        ({"result": {"data": {"json": {"chatId": "c1"}}}}, "c1"),
        ([{"result": {"json": {"id": "c2"}}}], "c2"),
        ({"chat": {"id": "c3"}}, "c3"),
    ],
)
async def test_new_chat_extracts_the_chat_id(payload, chat_id):
    seen = []

    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        seen.append(request)
        return httpx.Response(200, json=payload)

    client = _client(handler, session_token="tok")
    try:
        assert await client._new_chat("hi", [{"name": "a.txt"}]) == chat_id
        request = seen[0]
        assert request.url.path == NEW_CHAT_URL_PATH
        assert request.headers["authorization"] == "Bearer tok"
        sent = json.loads(request.content)
        assert sent["0"]["json"]["files"] == [{"name": "a.txt"}]
        assert sent["0"]["json"]["content"] == [{"type": "text", "text": "hi"}]
    finally:
        await client.aclose()


async def test_new_chat_without_id_raises():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"json": {"other": 1}})

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._new_chat("hi")
        assert excinfo.value.code == 502
        assert "no chat id" in excinfo.value.message
    finally:
        await client.aclose()


async def test_new_chat_non_dict_payload_raises():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(200, json=5)

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError):
            await client._new_chat("hi")
    finally:
        await client.aclose()


async def test_new_chat_auth_rejection():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(403, json={})

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._new_chat("hi")
        assert excinfo.value.code == 403
        assert excinfo.value.is_auth is True
    finally:
        await client.aclose()


async def test_new_chat_error_status():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(503, json={"detail": "down"})

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._new_chat("hi")
        assert excinfo.value.code == 503
        assert excinfo.value.message == "down"
        assert excinfo.value.is_retryable is True
    finally:
        await client.aclose()


async def test_new_chat_non_json_returns_502():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(200, text="no")

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._new_chat("hi")
        assert excinfo.value.code == 502
        assert "non-JSON" in excinfo.value.message
    finally:
        await client.aclose()


async def test_post_chat_streams_and_sends_the_mobile_body():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, content=_sse("8:null"), headers=STREAM_HEADERS)

    client = _client(handler, session_token="tok")
    try:
        resp = await client._post_chat("c1")
        try:
            assert resp.status_code == 200
            request = seen[0]
            assert request.url.path == CHAT_PATH
            assert request.headers["accept"] == "text/event-stream"
            assert request.headers["authorization"] == "Bearer tok"
            sent = json.loads(request.content)
            assert sent["mode"] == "start"
            assert sent["chatId"] == "c1"
            assert sent["platform"] == "mobile"
            assert sent["disabledFeatures"] == ["memory-inference"]
            assert sent["clientPromptData"]["currentDate"].endswith("Z")
        finally:
            await resp.aclose()
    finally:
        await client.aclose()


async def test_post_chat_auth_rejection():
    def handler(request):
        return httpx.Response(401, json={})

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._post_chat("c1")
        assert excinfo.value.code == 401
        assert excinfo.value.is_auth is True
    finally:
        await client.aclose()


async def test_post_chat_rate_limit_with_code():
    def handler(request):
        return httpx.Response(429, json={"code": RATE_LIMIT_CODE})

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._post_chat("c1")
        assert excinfo.value.code == 429
        assert excinfo.value.rate_limited is True
        assert excinfo.value.message == "upstream returned 429"
    finally:
        await client.aclose()


async def test_post_chat_rate_limit_without_code():
    def handler(request):
        return httpx.Response(429, json={})

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._post_chat("c1")
        assert excinfo.value.code == 429
        assert excinfo.value.rate_limited is True
    finally:
        await client.aclose()


async def test_post_chat_error_status():
    def handler(request):
        return httpx.Response(500, json={"message": "boom"})

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._post_chat("c1")
        assert excinfo.value.code == 500
        assert excinfo.value.message == "boom"
        assert excinfo.value.is_retryable is True
    finally:
        await client.aclose()


async def test_post_chat_error_body_that_cannot_be_read():
    def handler(request):
        return _BadRead(500, content=b"x")

    client = _client(handler, session_token="tok")
    try:
        with pytest.raises(MistralChatError) as excinfo:
            await client._post_chat("c1")
        assert excinfo.value.message == "upstream returned 500"
        assert excinfo.value.is_retryable is True
    finally:
        await client.aclose()


async def test_chat_streams_events_and_closes_the_response():
    streamed = []

    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == NEW_CHAT_URL_PATH:
            return httpx.Response(200, json=_chat_payload("c1"))
        streamed.append(httpx.Response(200, content=_sse(_delta_line("he"), "8:null"), headers=STREAM_HEADERS))
        return streamed[-1]

    client = _client(handler, session_token="tok")
    try:
        events = []
        async with client.chat("hi") as stream:
            async for event in stream:
                events.append(event)
        assert [event.delta for event in events] == ["he", ""]
        assert events[-1].finish == "stop"
        assert streamed[0].is_closed is True
    finally:
        await client.aclose()


async def test_events_yields_events_and_stops_at_finish():
    client = MistralChatClient()
    try:
        body = _sse("99:{}", _delta_line("he"), _delta_line("llo"), "8:null", _delta_line("late"))
        events = [event async for event in client._events(httpx.Response(200, content=body))]
        assert [event.delta for event in events] == ["he", "llo", ""]
        assert events[-1].finish == "stop"
    finally:
        await client.aclose()


async def test_events_breaks_after_read_timeout_when_chunks_arrived(monkeypatch):
    client = MistralChatClient()
    try:
        monkeypatch.setattr(mistral, "_iter_lines", _lines_then_timeout)
        events = [event async for event in client._events(httpx.Response(200, content=b""))]
        assert [event.delta for event in events] == ["hi"]
    finally:
        await client.aclose()


async def test_events_raises_read_timeout_without_chunks(monkeypatch):
    client = MistralChatClient()
    try:
        monkeypatch.setattr(mistral, "_iter_lines", _timeout_lines)
        with pytest.raises(httpx.ReadTimeout):
            _ = [event async for event in client._events(httpx.Response(200, content=b""))]
    finally:
        await client.aclose()


async def test_events_raises_signin_wall():
    client = MistralChatClient()
    try:
        body = _sse(_delta_line("An account is now required to continue"))
        with pytest.raises(MistralChatError) as excinfo:
            _ = [event async for event in client._events(httpx.Response(200, content=body))]
        assert excinfo.value.code == 401
        assert excinfo.value.is_auth is True
    finally:
        await client.aclose()


async def test_check_auth_without_credentials():
    client = _client(_bootstrap_ok)
    try:
        assert await client.check_auth() is False
    finally:
        await client.aclose()


async def test_check_auth_reports_login_failure():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(500, json={})

    client = _client(handler, login="a@b.c:pw")
    try:
        assert await client.check_auth() is False
    finally:
        await client.aclose()


async def test_check_auth_probe_success():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == NEW_CHAT_URL_PATH:
            return httpx.Response(200, json=_chat_payload("c1"))
        return httpx.Response(200, content=_sse(_delta_line("hi"), "8:null"), headers=STREAM_HEADERS)

    client = _client(handler, session_token="tok")
    try:
        assert await client.check_auth() is True
    finally:
        await client.aclose()


async def test_check_auth_probe_failure():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(401, json={})

    client = _client(handler, session_token="tok")
    try:
        assert await client.check_auth() is False
    finally:
        await client.aclose()


async def test_check_auth_returns_true_when_the_probe_has_no_events():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == NEW_CHAT_URL_PATH:
            return httpx.Response(200, json=_chat_payload("c1"))
        return httpx.Response(200, content=_sse("2:{}"), headers=STREAM_HEADERS)

    client = _client(handler, session_token="tok")
    try:
        assert await client.check_auth() is True
    finally:
        await client.aclose()


async def test_relogin_without_credentials():
    client = _client(_bootstrap_ok, session_token="tok")
    try:
        assert await client.relogin() is False
    finally:
        await client.aclose()


async def test_relogin_refreshes_the_token():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        if request.url.path == LOGIN_FLOW_PATH:
            return httpx.Response(200, json={"id": "flow-1"})
        return httpx.Response(200, json={"session_token": "fresh"})

    client = _client(handler, session_token="old", login="a@b.c:pw")
    try:
        assert await client.relogin() is True
        assert client._token == "fresh"
    finally:
        await client.aclose()


async def test_relogin_reports_failure():
    def handler(request):
        if request.url.path == BOOTSTRAP_PATH:
            return httpx.Response(200, json={})
        return httpx.Response(503, json={})

    client = _client(handler, login="a@b.c:pw")
    try:
        assert await client.relogin() is False
        assert client._token is None
    finally:
        await client.aclose()


async def test_fetch_models_returns_copies_of_the_catalog():
    client = MistralChatClient()
    try:
        models = await client.fetch_models()
        assert models == list(catalog_models())
        models[0]["id"] = "mutated"
        assert catalog_models()[0]["id"] == "mistral-small-latest"
    finally:
        await client.aclose()
