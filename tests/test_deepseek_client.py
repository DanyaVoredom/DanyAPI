import time
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from danyapi.deepseek.client import (
    BROWSER_HEADERS,
    CLIENT_HEADERS,
    DEFAULT_MAX_PER_DAY,
    DEFAULT_MAX_PER_HOUR,
    DEFAULT_MIN_INTERVAL,
    DEFAULT_WARMUP_FACTOR,
    DEFAULT_WARMUP_REQUESTS,
    HTTP2_AVAILABLE,
    LOCALES_ENV,
    MAX_DAILY_REQUESTS,
    MAX_WARMUP_FACTOR,
    MAX_WARMUP_REQUESTS,
    PACING_ENV,
    PROXY_ENV,
    WARMUP_ENV,
    WARMUP_FACTOR_ENV,
    DeepSeekClient,
    DeepSeekError,
    DeepSeekSession,
    accept_language_for,
    client_headers_for,
    device_id_for_token,
    http2_enabled,
    is_risk_control_detail,
    is_risk_text,
    locale_for_token,
    locales_from_env,
    max_per_day_from_env,
    max_per_hour_from_env,
    min_interval_from_env,
    new_device_id,
    proxies_from_env,
    proxy_for_token,
    token_fingerprint,
    warmup_factor_from_env,
    warmup_requests_from_env,
)


def make_resp(payload=None, status=200, text=""):
    resp = SimpleNamespace(status_code=status, text=text)
    if payload is not None:
        resp.json = MagicMock(return_value=payload)
    else:
        resp.json = MagicMock(side_effect=ValueError("no json"))
    resp.raise_for_status = MagicMock()
    return resp


def make_client():
    client = DeepSeekClient(token="tok")
    client.http = MagicMock()
    return client


async def test_new_device_id_is_uuid():
    value = new_device_id()
    assert str(uuid.UUID(value)) == value


async def test_device_id_is_stable_per_token():
    first = DeepSeekClient(token="abc")
    second = DeepSeekClient(token="abc")
    other = DeepSeekClient(token="other")
    assert first.device_id == second.device_id == device_id_for_token("abc")
    assert other.device_id != first.device_id
    assert uuid.UUID(first.device_id).version == 4


def test_min_interval_from_env(monkeypatch):
    monkeypatch.delenv(PACING_ENV, raising=False)
    assert min_interval_from_env() == DEFAULT_MIN_INTERVAL
    monkeypatch.setenv(PACING_ENV, "0")
    assert min_interval_from_env() == 0.0
    monkeypatch.setenv(PACING_ENV, "999")
    assert min_interval_from_env() == 30.0
    monkeypatch.setenv(PACING_ENV, "bogus")
    assert min_interval_from_env() == DEFAULT_MIN_INTERVAL
    monkeypatch.setenv(PACING_ENV, "nan")
    assert min_interval_from_env() == DEFAULT_MIN_INTERVAL


async def test_pacing_is_skipped_when_disabled():
    client = DeepSeekClient(token="abc")
    client.min_interval = 0.0
    with patch("danyapi.deepseek.client.asyncio.sleep", new=AsyncMock()) as sleeper:
        await client._pace()
    sleeper.assert_not_awaited()


async def test_pacing_sleeps_between_calls():
    client = DeepSeekClient(token="abc")
    client.min_interval = 1.0
    client._last_call = time.monotonic()
    with patch("danyapi.deepseek.client.asyncio.sleep", new=AsyncMock()) as sleeper:
        await client._pace()
    sleeper.assert_awaited()
    assert sleeper.await_args.args[0] > 0


def test_token_fingerprint_is_stable():
    first = token_fingerprint("abc")
    assert first == token_fingerprint("abc")
    assert first != token_fingerprint("other")
    assert len(first) == 12


def test_proxies_from_env_parsing(monkeypatch):
    monkeypatch.setenv(PROXY_ENV, "abcdef12=http://p1, bad, 12345678=socks5://p2")
    assert proxies_from_env() == {"abcdef12": "http://p1", "12345678": "socks5://p2"}
    monkeypatch.setenv(PROXY_ENV, "")
    assert proxies_from_env() == {}


def test_proxy_for_token_matches_prefix(monkeypatch):
    fingerprint = token_fingerprint("abc")
    monkeypatch.setenv(PROXY_ENV, f"{fingerprint}=http://p1,deadbeef=http://p2")
    assert proxy_for_token("abc") == "http://p1"
    assert proxy_for_token("other") is None
    assert proxy_for_token(None) is None


def test_http2_toggle(monkeypatch):
    monkeypatch.delenv("DANYAPI_DEEPSEEK_HTTP2", raising=False)
    assert http2_enabled() == HTTP2_AVAILABLE
    monkeypatch.setenv("DANYAPI_DEEPSEEK_HTTP2", "0")
    assert http2_enabled() is False


async def test_client_snapshot_counts_requests_and_errors():
    client = DeepSeekClient(token="abc")
    client.min_interval = 0.0
    await client._pace()
    client.record_error(40001)
    snapshot = client.snapshot()
    assert snapshot["requests"] == 1
    assert snapshot["errors"] == 1
    assert snapshot["last_error_code"] == 40001
    assert snapshot["proxy"] is False
    assert snapshot["device_id"] == device_id_for_token("abc")


def test_account_and_pool_snapshots():
    from danyapi.accounts import AccountPool, DeepSeekAccount

    client = DeepSeekClient(token="abc")
    account = DeepSeekAccount(0, client)
    snapshot = account.snapshot()
    assert snapshot["index"] == 0
    assert snapshot["broken"] is False
    assert snapshot["requests"] == 0
    pool = AccountPool([account])
    assert pool.snapshots() == [snapshot]


async def test_device_id_override_wins():
    client = DeepSeekClient(token="abc", device_id="fixed-device")
    assert client.device_id == "fixed-device"


async def test_browser_headers_are_present():
    client = DeepSeekClient(token="abc")
    for key, value in BROWSER_HEADERS.items():
        assert client.http.headers[key] == value


async def test_session_defaults():
    s = DeepSeekSession(id="c1")
    assert s.title == ""
    assert s.last_message_id is None
    assert s.accumulated_tokens == 0
    assert not hasattr(s, "extra")


async def test_error_attrs():
    err = DeepSeekError(40001, "bad token")
    assert err.biz_code == 40001
    assert err.biz_msg == "bad token"
    assert "40001" in str(err)


async def test_headers_with_token():
    client = DeepSeekClient(token="abc")
    assert client.http.headers["Authorization"] == "Bearer abc"
    for key in CLIENT_HEADERS:
        assert client.http.headers[key] == CLIENT_HEADERS[key]


async def test_aclose():
    client = DeepSeekClient()
    client.http = MagicMock()
    client.http.aclose = AsyncMock()

    await client.aclose()
    client.http.aclose.assert_awaited_once()


async def test_post_success():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {"x": 1}}})
    client.http.post = AsyncMock(return_value=resp)

    result = await client._post("/api/x", {"a": 1})
    assert result == {"code": 0, "data": {"biz_data": {"x": 1}}}
    client.http.post.assert_awaited_once_with("/api/x", json={"a": 1})


async def test_post_http_error():
    client = make_client()
    client.http.post = AsyncMock(side_effect=httpx.ConnectError("boom"))

    with pytest.raises(DeepSeekError) as excinfo:
        await client._post("/api/x")
    assert excinfo.value.biz_code == -1


async def test_post_status_error():
    client = make_client()
    resp = make_resp(status=401, text="denied")
    resp.raise_for_status = MagicMock(side_effect=httpx.HTTPStatusError("401", request=MagicMock(), response=resp))
    client.http.post = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError) as excinfo:
        await client._post("/api/x")
    assert excinfo.value.biz_code == 401


async def test_code_raises():
    with pytest.raises(DeepSeekError) as excinfo:
        DeepSeekClient._biz({"code": 123, "msg": "oops"})
    assert excinfo.value.biz_code == 123


async def test_biz_code_raises():
    with pytest.raises(DeepSeekError) as excinfo:
        DeepSeekClient._biz({"code": 0, "data": {"biz_code": 40002, "biz_msg": "nope"}})
    assert excinfo.value.biz_code == 40002


async def test_success_returns_biz_data():
    assert DeepSeekClient._biz({"code": 0, "data": {"biz_data": {"k": 1}}}) == {"k": 1}


async def test_empty_returns_empty():
    assert DeepSeekClient._biz({"code": 0}) == {}


async def test_check_auth_ok():
    client = make_client()
    resp = make_resp({"code": 0})
    client.http.get = AsyncMock(return_value=resp)

    assert await client.check_auth()


async def test_check_auth_bad_code():
    client = make_client()
    resp = make_resp({"code": 500})
    client.http.get = AsyncMock(return_value=resp)

    assert not await client.check_auth()


async def test_check_auth_non_200():
    client = make_client()
    resp = make_resp({"code": 0}, status=503)
    client.http.get = AsyncMock(return_value=resp)

    assert not await client.check_auth()


async def test_check_auth_exception():
    client = make_client()
    client.http.get = AsyncMock(side_effect=httpx.ConnectError("boom"))

    assert not await client.check_auth()


def test_client_timeout_read_extended():
    client = DeepSeekClient(token="tok", timeout=10.0)
    assert client.http.timeout.read == 300.0
    assert client.http.timeout.connect == 10.0
    assert client.http.timeout.write == 10.0
    assert client.http.timeout.pool == 10.0


async def test_get_user():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {"user": {"id": 7}}}})
    client.http.post = AsyncMock(return_value=resp)

    result = await client.get_user()
    assert result == {"user": {"id": 7}}


async def test_create_pow_challenge_ok():
    client = make_client()
    challenge = {"challenge": "x", "salt": "s", "difficulty": 5}
    resp = make_resp({"code": 0, "data": {"biz_data": {"challenge": challenge}}})
    client.http.post = AsyncMock(return_value=resp)

    result = await client.create_pow_challenge("/api/v0/chat/completion")
    assert result == challenge
    client.http.post.assert_awaited_once_with(
        "/api/v0/chat/create_pow_challenge",
        json={"target_path": "/api/v0/chat/completion"},
    )


async def test_create_pow_challenge_missing():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {}}})
    client.http.post = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError) as excinfo:
        await client.create_pow_challenge()
    assert excinfo.value.biz_code == -1


async def test_create_session():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {"chat_session": {"id": "cs1", "title": "T"}}}})
    client.http.post = AsyncMock(return_value=resp)

    session = await client.create_session()
    assert session.id == "cs1"
    assert session.title == "T"


async def test_fetch_page():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {"chat_sessions": [{"id": "a"}, {"id": "b"}]}}})
    client.http.post = AsyncMock(return_value=resp)

    result = await client.fetch_page(pinned=True, count=5)
    assert len(result) == 2
    client.http.post.assert_awaited_once_with("/api/v0/chat_session/fetch_page", json={"pinned": True, "count": 5, "mode": "lte"})


async def test_rename_session():
    client = make_client()
    resp = make_resp({"code": 0})
    client.http.post = AsyncMock(return_value=resp)

    await client.rename_session("cs1", "New title")
    client.http.post.assert_awaited_once_with(
        "/api/v0/chat_session/update_title",
        json={"chat_session_id": "cs1", "title": "New title"},
    )


async def test_delete_session():
    client = make_client()
    resp = make_resp({"code": 0})
    client.http.post = AsyncMock(return_value=resp)

    await client.delete_session("cs1")
    client.http.post.assert_awaited_once_with("/api/v0/chat_session/delete", json={"chat_session_id": "cs1"})


def test_warmup_env_parsing(monkeypatch):
    monkeypatch.delenv(WARMUP_ENV, raising=False)
    monkeypatch.delenv(WARMUP_FACTOR_ENV, raising=False)
    assert warmup_requests_from_env() == DEFAULT_WARMUP_REQUESTS
    assert warmup_factor_from_env() == DEFAULT_WARMUP_FACTOR
    monkeypatch.setenv(WARMUP_ENV, "0")
    monkeypatch.setenv(WARMUP_FACTOR_ENV, "0")
    assert warmup_requests_from_env() == 0
    assert warmup_factor_from_env() == 1.0
    monkeypatch.setenv(WARMUP_ENV, "99999")
    monkeypatch.setenv(WARMUP_FACTOR_ENV, "999")
    assert warmup_requests_from_env() == MAX_WARMUP_REQUESTS
    assert warmup_factor_from_env() == MAX_WARMUP_FACTOR
    monkeypatch.setenv(WARMUP_ENV, "bogus")
    monkeypatch.setenv(WARMUP_FACTOR_ENV, "bogus")
    assert warmup_requests_from_env() == DEFAULT_WARMUP_REQUESTS
    assert warmup_factor_from_env() == DEFAULT_WARMUP_FACTOR


def test_budget_env_parsing(monkeypatch):
    monkeypatch.delenv("DANYAPI_DEEPSEEK_MAX_PER_HOUR", raising=False)
    monkeypatch.delenv("DANYAPI_DEEPSEEK_MAX_PER_DAY", raising=False)
    assert max_per_hour_from_env() == DEFAULT_MAX_PER_HOUR
    assert max_per_day_from_env() == DEFAULT_MAX_PER_DAY
    monkeypatch.setenv("DANYAPI_DEEPSEEK_MAX_PER_HOUR", "0")
    monkeypatch.setenv("DANYAPI_DEEPSEEK_MAX_PER_DAY", "999999")
    assert max_per_hour_from_env() == 0
    assert max_per_day_from_env() == MAX_DAILY_REQUESTS
    monkeypatch.setenv("DANYAPI_DEEPSEEK_MAX_PER_DAY", "-5")
    assert max_per_day_from_env() == 0


async def test_warmup_scales_the_interval():
    client = DeepSeekClient(token="abc")
    client.min_interval = 1.0
    client.warmup_requests = 5
    client.warmup_factor = 3.0
    client.requests_total = 0
    assert client.effective_interval() == 3.0
    client.requests_total = 5
    assert client.effective_interval() == 1.0


async def test_request_budget_blocks_calls():
    client = DeepSeekClient(token="abc")
    client.min_interval = 0.0
    client.max_per_hour = 1
    client.max_per_day = 0
    await client._pace()
    with pytest.raises(DeepSeekError) as excinfo:
        await client._pace()
    assert excinfo.value.biz_code == 429
    assert "budget" in excinfo.value.biz_msg
    snapshot = client.snapshot()
    assert snapshot["requests"] == 1
    assert snapshot["requests_hour"] == 1
    assert snapshot["requests_day"] == 1


def test_locale_mapping_and_headers(monkeypatch):
    fingerprint = token_fingerprint("abc")
    monkeypatch.delenv("DANYAPI_DEEPSEEK_LOCALE", raising=False)
    monkeypatch.delenv("DANYAPI_DEEPSEEK_TIMEZONE_OFFSET", raising=False)
    monkeypatch.setenv(LOCALES_ENV, f"{fingerprint}=ru-RU:10800")
    assert locale_for_token("abc") == ("ru-RU", 10800)
    assert locale_for_token("other") == ("en-US", 0)
    headers = client_headers_for("ru-RU", 10800)
    assert headers["x-client-locale"] == "ru-RU"
    assert headers["x-client-timezone-offset"] == "10800"
    assert accept_language_for("ru-RU") == "ru-RU,ru;q=0.9,en;q=0.8"
    assert accept_language_for("en-US") == "en-US,en;q=0.9"


def test_locales_from_env_rejects_bad_entries(monkeypatch):
    fingerprint = token_fingerprint("abc")
    monkeypatch.setenv(LOCALES_ENV, f"short=ru-RU:1,{fingerprint}=ru_RU:10,{fingerprint}=ru-RU:999999,deadbeef=de-DE:-3600")
    locales = locales_from_env()
    assert locales[fingerprint] == ("ru-RU", 86400)
    assert locales["deadbeef"] == ("de-DE", -3600)
    assert "short" not in locales


def test_risk_markers():
    assert is_risk_text("risk control triggered")
    assert is_risk_text("请求频繁")
    assert not is_risk_text("Message too frequent")
    assert is_risk_control_detail("DeepSeek risk control: biz 40003")
    assert not is_risk_control_detail("DeepSeek error 5000: message too frequent")


async def test_upload_ok():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {"id": "file-1"}}})
    client.http.post = AsyncMock(return_value=resp)

    info = await client.upload_file(b"data", "a.txt", "text/plain", "default", thinking_enabled=True, pow_headers={"X-DS-PoW-Response": "x"})
    assert info == {"id": "file-1"}
    _, kwargs = client.http.post.call_args
    assert kwargs["headers"]["X-File-Size"] == "4"
    assert kwargs["headers"]["X-Model-Type"] == "default"
    assert kwargs["headers"]["X-Thinking-Enabled"] == "1"
    assert kwargs["headers"]["X-DS-PoW-Response"] == "x"


async def test_upload_status_error():
    client = make_client()
    resp = make_resp(status=502, text="bad")
    resp.raise_for_status = MagicMock(side_effect=httpx.HTTPStatusError("502", request=MagicMock(), response=resp))
    client.http.post = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError) as excinfo:
        await client.upload_file(b"d", "a", "text/plain", "default")
    assert excinfo.value.biz_code == 502


async def test_upload_http_error():
    client = make_client()
    client.http.post = AsyncMock(side_effect=httpx.ConnectError("boom"))

    with pytest.raises(DeepSeekError):
        await client.upload_file(b"d", "a", "text/plain", "default")


async def test_upload_invalid_json():
    client = make_client()
    resp = make_resp(status=200)
    resp.json = MagicMock(side_effect=ValueError("bad"))
    client.http.post = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError):
        await client.upload_file(b"d", "a", "text/plain", "default")


async def test_upload_no_file_id():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {}}})
    client.http.post = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError) as excinfo:
        await client.upload_file(b"d", "a", "text/plain", "default")
    assert "no file id" in str(excinfo.value)


async def test_fetch_files_empty():
    client = make_client()

    result = await client.fetch_files([])
    assert result == []


async def test_fetch_files_ok():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {"files": [{"id": "f1"}]}}})
    client.http.get = AsyncMock(return_value=resp)

    result = await client.fetch_files(["f1", "f2"])
    assert result == [{"id": "f1"}]
    client.http.get.assert_awaited_once_with("/api/v0/file/fetch_files", params={"file_ids": "f1,f2"})


async def test_fetch_files_status_error():
    client = make_client()
    resp = make_resp(status=500, text="x")
    resp.raise_for_status = MagicMock(side_effect=httpx.HTTPStatusError("500", request=MagicMock(), response=resp))
    client.http.get = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError) as excinfo:
        await client.fetch_files(["f1"])
    assert excinfo.value.biz_code == 500


async def test_fetch_files_http_error():
    client = make_client()
    client.http.get = AsyncMock(side_effect=httpx.ConnectError("boom"))

    with pytest.raises(DeepSeekError):
        await client.fetch_files(["f1"])


async def test_fetch_files_invalid_json():
    client = make_client()
    resp = SimpleNamespace(status_code=200)
    resp.raise_for_status = MagicMock()
    resp.json = MagicMock(side_effect=ValueError("bad"))
    client.http.get = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError):
        await client.fetch_files(["f1"])


async def test_history_ok():
    client = make_client()
    resp = make_resp({"code": 0, "data": {"biz_data": {"chat_messages": [{"id": "m1"}]}}})
    client.http.get = AsyncMock(return_value=resp)

    result = await client.history_messages("cs1")
    assert result == [{"id": "m1"}]


async def test_history_status_error():
    client = make_client()
    resp = make_resp(status=500, text="x")
    resp.raise_for_status = MagicMock(side_effect=httpx.HTTPStatusError("500", request=MagicMock(), response=resp))
    client.http.get = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError) as excinfo:
        await client.history_messages("cs1")
    assert excinfo.value.biz_code == 500


async def test_history_http_error():
    client = make_client()
    client.http.get = AsyncMock(side_effect=httpx.ConnectError("boom"))

    with pytest.raises(DeepSeekError):
        await client.history_messages("cs1")


async def test_history_invalid_json():
    client = make_client()
    resp = SimpleNamespace(status_code=200)
    resp.raise_for_status = MagicMock()
    resp.json = MagicMock(side_effect=ValueError("bad"))
    client.http.get = AsyncMock(return_value=resp)

    with pytest.raises(DeepSeekError):
        await client.history_messages("cs1")


async def test_completion_builds_request():
    client = make_client()
    sent = SimpleNamespace(status_code=200)
    client.http.build_request = MagicMock(return_value=object())
    client.http.send = AsyncMock(return_value=sent)

    result = await client.completion(
        chat_session_id="cs1",
        prompt="hi",
        parent_message_id="p1",
        model_type="default",
        thinking_enabled=True,
        search_enabled=True,
        ref_file_ids=["f1"],
        pow_headers={"X-DS-PoW-Response": "hdr"},
    )
    assert result is sent
    _, kwargs = client.http.build_request.call_args
    assert kwargs["json"]["chat_session_id"] == "cs1"
    assert kwargs["json"]["prompt"] == "hi"
    assert kwargs["json"]["parent_message_id"] == "p1"
    assert kwargs["json"]["thinking_enabled"] is True
    assert kwargs["json"]["search_enabled"] is True
    assert kwargs["json"]["ref_file_ids"] == ["f1"]
    assert kwargs["headers"]["X-DS-PoW-Response"] == "hdr"
    assert kwargs["headers"]["Accept"] == "text/event-stream"
    client.http.send.assert_awaited_once()
    assert client.http.send.call_args.kwargs["stream"]


async def test_completion_no_ref_files():
    client = make_client()
    client.http.build_request = MagicMock(return_value=object())
    client.http.send = AsyncMock(return_value=SimpleNamespace())
    client.http.send.return_value.status_code = 200

    await client.completion(chat_session_id="cs1", prompt="hi", parent_message_id=None)
    _, kwargs = client.http.build_request.call_args
    assert kwargs["json"]["ref_file_ids"] == []


def test_client_does_not_keep_token_attribute():
    client = DeepSeekClient(token="secret")
    assert not hasattr(client, "token")
    assert client.http.headers["Authorization"] == "Bearer secret"


def test_completion_never_raises_for_status_codes():
    assert "raise_for_status" not in DeepSeekClient.completion.__code__.co_names


async def test_stop_stream():
    client = make_client()
    resp = make_resp({"code": 0})
    client.http.post = AsyncMock(return_value=resp)

    await client.stop_stream("cs1", "m1")
    client.http.post.assert_awaited_once_with("/api/v0/chat/stop_stream", json={"chat_session_id": "cs1", "message_id": "m1"})


async def test_biz_non_dict_raises():
    with pytest.raises(DeepSeekError):
        DeepSeekClient._biz(["not", "a", "dict"])


async def test_biz_data_not_dict_returns_empty():
    assert DeepSeekClient._biz({"code": 0, "data": ["weird"]}) == {}


async def test_create_session_missing_raises():
    client = make_client()
    client._post = AsyncMock(return_value={"code": 0, "data": {"biz_data": {}}})
    with pytest.raises(DeepSeekError, match="no chat_session"):
        await client.create_session()


async def test_create_session_success():
    client = make_client()
    client._post = AsyncMock(return_value={"code": 0, "data": {"biz_data": {"chat_session": {"id": "s1", "title": "T"}}}})
    session = await client.create_session()
    assert session.id == "s1"
    assert session.title == "T"


async def test_rename_session_biz_error():
    client = make_client()
    client._post = AsyncMock(return_value={"code": 40001, "msg": "expired"})
    with pytest.raises(DeepSeekError):
        await client.rename_session("cs1", "title")


async def test_delete_session_biz_error():
    client = make_client()
    client._post = AsyncMock(return_value={"code": 40001, "msg": "expired"})
    with pytest.raises(DeepSeekError):
        await client.delete_session("cs1")


async def test_stop_stream_biz_error():
    client = make_client()
    client._post = AsyncMock(return_value={"code": 40001, "msg": "expired"})
    with pytest.raises(DeepSeekError):
        await client.stop_stream("cs1", "m1")


async def test_rename_delete_success():
    client = make_client()
    client._post = AsyncMock(return_value={"code": 0})
    await client.rename_session("cs1", "title")
    await client.delete_session("cs1")
    assert client._post.await_count == 2
