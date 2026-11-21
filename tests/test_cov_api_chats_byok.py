import asyncio
import base64 as b64
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import danyapi.api.byok as byok_mod
import danyapi.api.chats as chats_mod
from danyapi.accounts import AccountPoolBusy
from danyapi.api.schemas import ChatCompletionRequest, ChatMessage, FileSpec
from danyapi.api.state import BYOK_PROVIDERS, app
from danyapi.config import settings


class _FakeClient:
    def __init__(self, ok: bool = True, auth_error: BaseException | None = None) -> None:
        self.ok = ok
        self.auth_error = auth_error
        self.auth_calls = 0
        self.closed = 0

    async def check_auth(self) -> bool:
        self.auth_calls += 1
        if self.auth_error is not None:
            raise self.auth_error
        return self.ok

    async def aclose(self) -> None:
        self.closed += 1


_BROWSERS: list[Any] = []
_AISTUDIO_CLIENTS: list[Any] = []


class _FakeBrowser:
    start_error: BaseException | None = None

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.started = 0
        self.stopped = 0
        _BROWSERS.append(self)

    async def start(self) -> None:
        self.started += 1
        if _FakeBrowser.start_error is not None:
            raise _FakeBrowser.start_error

    async def stop(self) -> None:
        self.stopped += 1

    async def cookies(self) -> dict[str, str]:
        return {"session": "cookie"}


class _FakeTransport:
    def __init__(self, cookies: Any, **kwargs: Any) -> None:
        self.cookies = cookies
        self.kwargs = kwargs
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


class _FakeAistudioClient:
    ok = True
    error: BaseException | None = None
    init_error: BaseException | None = None

    def __init__(self, browser: Any, transport: Any) -> None:
        if _FakeAistudioClient.init_error is not None:
            error = _FakeAistudioClient.init_error
            _FakeAistudioClient.init_error = None
            raise error
        self.browser = browser
        self.transport = transport
        self.closed = 0
        _AISTUDIO_CLIENTS.append(self)

    async def check_auth(self) -> bool:
        if _FakeAistudioClient.error is not None:
            raise _FakeAistudioClient.error
        return _FakeAistudioClient.ok

    async def aclose(self) -> None:
        self.closed += 1


class _RefreshRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def __call__(self, provider: str, client: Any) -> list[dict[str, str]]:
        self.calls.append((provider, client))
        return []


class _Sessions:
    def can_reuse(self, session_id: Any, **kwargs: Any) -> bool:
        return False

    def get(self, session_id: Any) -> None:
        return None


class _Account:
    def __init__(self) -> None:
        self.sem = MagicMock()
        self.sessions = _Sessions()
        self.label = "acct#0"
        self.client = MagicMock()


class _Pool:
    def __init__(self, account: Any = None, sid: str | None = None) -> None:
        self.account = account or _Account()
        self.sid = sid
        self.acquire = AsyncMock(return_value=(self.account, self.sid))
        self.resolve_context = MagicMock(return_value=None)
        self.accounts = [self.account]


def _file(name: str = "notes.txt", content: bytes = b"file") -> FileSpec:
    return FileSpec(name=name, content=b64.b64encode(content).decode(), content_type="text/plain")


def _chat(model: str = "GigaChat-Pro", messages: list[ChatMessage] | None = None, **kwargs: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest(model=model, messages=messages if messages is not None else [ChatMessage(role="user", content="hi")], **kwargs)


async def _drain(stream: Any) -> list[Any]:
    return [line async for line in stream]


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch):
    saved = dict(app.state._state)
    app.state.byok = False
    app.state.byok_auth = {provider: {} for provider in BYOK_PROVIDERS}
    app.state.byok_pools = {provider: {} for provider in BYOK_PROVIDERS}
    app.state.byok_stores = {provider: {} for provider in BYOK_PROVIDERS}
    for attr in ("mistral_pool", "aistudio_pool", "aihorde_pool"):
        app.state._state.pop(attr, None)
    monkeypatch.setattr(settings, "cache_enabled", False)
    monkeypatch.setattr(byok_mod, "_KEY_LOCKS", {})
    chats_mod._SESSION_OWNERS.clear()
    _BROWSERS.clear()
    _AISTUDIO_CLIENTS.clear()
    _FakeBrowser.start_error = None
    _FakeAistudioClient.ok = True
    _FakeAistudioClient.error = None
    _FakeAistudioClient.init_error = None
    yield
    chats_mod._SESSION_OWNERS.clear()
    _BROWSERS.clear()
    _AISTUDIO_CLIENTS.clear()
    _FakeBrowser.start_error = None
    _FakeAistudioClient.ok = True
    _FakeAistudioClient.error = None
    _FakeAistudioClient.init_error = None
    app.state._state.clear()
    app.state._state.update(saved)


async def test_dispatch_chat_routes_mcp_requests_through_the_agent(monkeypatch):
    seen: dict[str, Any] = {}

    async def dispatcher(model: str, request: Any) -> str:
        seen["model"] = model
        return "handler"

    async def run_mcp_chat(req: Any, dispatch: Any) -> str:
        seen["dispatch"] = dispatch
        return "mcp-result"

    monkeypatch.setattr(chats_mod, "mcp_enabled", lambda req: True)
    monkeypatch.setattr(chats_mod, "_chat_dispatcher", dispatcher)
    monkeypatch.setattr(chats_mod, "run_mcp_chat", run_mcp_chat)
    assert await chats_mod._dispatch_chat(_chat(model="mistral-small"), None) == "mcp-result"
    assert seen == {"model": "mistral-small", "dispatch": "handler"}


async def test_opencode_maps_a_busy_pool_to_a_rate_limit(monkeypatch):
    async def collect_non_stream(**kwargs: Any) -> Any:
        raise AccountPoolBusy("busy")

    monkeypatch.setattr(chats_mod.opencode_api, "collect_non_stream", collect_non_stream)
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_opencode(_chat(model="opencode-zen"), pool=_Pool())
    assert excinfo.value.status_code == 429
    assert excinfo.value.detail == "all accounts are busy, try again later"


async def test_mistral_reports_a_missing_pool():
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_mistral(_chat(model="mistral-small"), pool=None)
    assert excinfo.value.status_code == 503
    assert excinfo.value.detail == "mistral provider is not configured (set MISTRAL_LOGINS to enable)"


async def test_mistral_rejects_files_and_the_unsupported_params():
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_mistral(_chat(model="mistral-small", files=[_file()]), pool=_Pool())
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "mistral does not support file attachments, send images inline instead"
    for name, value in (
        ("n", 2),
        ("top_p", 0.5),
        ("presence_penalty", 0.5),
        ("frequency_penalty", 0.5),
        ("logit_bias", {"a": 1}),
        ("logprobs", True),
        ("top_logprobs", 3),
    ):
        params: dict[str, Any] = {name: value}
        with pytest.raises(HTTPException) as param_exc:
            await chats_mod._chat_completions_mistral(_chat(model="mistral-small", **params), pool=_Pool())
        assert param_exc.value.status_code == 400
        assert param_exc.value.detail == f"mistral does not support the {name} parameter"


async def test_mistral_uses_the_state_pool_and_forwards_supported_params(monkeypatch):
    captured: dict[str, Any] = {}

    async def collect_non_stream(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"id": "c1", "choices": []}

    monkeypatch.setattr(chats_mod.mistral_api, "collect_non_stream", collect_non_stream)
    app.state.mistral_pool = _Pool(sid="s1")
    req = _chat(model="mistral-small", stop=["x"], max_tokens=64, user="alice", session_id="s1")
    body = await chats_mod._chat_completions_mistral(req, pool=None)
    assert body == {"id": "c1", "choices": []}
    assert captured["session_id"] == "s1"
    assert captured["max_tokens"] == 64
    assert captured["stop"] == ["x"]
    assert captured["user"] == "alice"


async def test_mistral_stream_wraps_the_provider_stream(monkeypatch):
    async def stream_openai(**kwargs: Any):
        yield 'data: {"id": "c1", "choices": []}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(chats_mod.mistral_api, "stream_openai", stream_openai)
    response = await chats_mod._chat_completions_mistral(_chat(model="mistral-small", stream=True), pool=_Pool())
    assert response.media_type == "text/event-stream"
    assert await _drain(response.body_iterator) == ['data: {"id": "c1", "choices": []}\n\n', "data: [DONE]\n\n"]


async def test_mistral_maps_a_busy_pool_to_a_rate_limit(monkeypatch):
    async def collect_non_stream(**kwargs: Any) -> Any:
        raise AccountPoolBusy("busy")

    monkeypatch.setattr(chats_mod.mistral_api, "collect_non_stream", collect_non_stream)
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_mistral(_chat(model="mistral-small"), pool=_Pool())
    assert excinfo.value.status_code == 429
    assert excinfo.value.detail == "all accounts are busy, try again later"


async def test_aistudio_reports_a_missing_pool():
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_aistudio(_chat(model="gemini-2.5-pro"), pool=None)
    assert excinfo.value.status_code == 503
    assert excinfo.value.detail == "aistudio provider is not configured (set AISTUDIO_LOGINS to enable)"


async def test_aistudio_rejects_files_and_the_unsupported_params():
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_aistudio(_chat(model="gemini-2.5-pro", files=[_file()]), pool=_Pool())
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "aistudio does not support file attachments"
    for name, value in (
        ("n", 2),
        ("presence_penalty", 0.5),
        ("frequency_penalty", 0.5),
        ("logit_bias", {"a": 1}),
        ("logprobs", True),
        ("top_logprobs", 3),
        ("seed", 7),
        ("response_format", {"type": "json_object"}),
    ):
        params: dict[str, Any] = {name: value}
        with pytest.raises(HTTPException) as param_exc:
            await chats_mod._chat_completions_aistudio(_chat(model="gemini-2.5-pro", **params), pool=_Pool())
        assert param_exc.value.status_code == 400
        assert param_exc.value.detail == f"aistudio does not support the {name} parameter"


async def test_aistudio_forwards_top_k_and_supported_params(monkeypatch):
    captured: dict[str, Any] = {}

    async def collect_non_stream(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"id": "c1", "choices": []}

    monkeypatch.setattr(chats_mod.aistudio_api, "collect_non_stream", collect_non_stream)
    req = cast(
        ChatCompletionRequest,
        SimpleNamespace(
            model="gemini-2.5-pro",
            messages=[ChatMessage(role="user", content="hi")],
            session_id="s1",
            stream=False,
            top_k=4,
        ),
    )
    body = await chats_mod._chat_completions_aistudio(req, pool=_Pool(sid="s1"))
    assert body == {"id": "c1", "choices": []}
    assert captured["top_k"] == 4
    assert captured["session_id"] == "s1"
    assert captured["messages"][0].content == "hi"


async def test_aistudio_stream_wraps_the_provider_stream(monkeypatch):
    async def stream_openai(**kwargs: Any):
        yield 'data: {"id": "c1", "choices": []}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(chats_mod.aistudio_api, "stream_openai", stream_openai)
    response = await chats_mod._chat_completions_aistudio(_chat(model="gemini-2.5-pro", stream=True), pool=_Pool())
    assert response.media_type == "text/event-stream"
    assert await _drain(response.body_iterator) == ['data: {"id": "c1", "choices": []}\n\n', "data: [DONE]\n\n"]


async def test_aistudio_maps_a_busy_pool_to_a_rate_limit(monkeypatch):
    async def collect_non_stream(**kwargs: Any) -> Any:
        raise AccountPoolBusy("busy")

    monkeypatch.setattr(chats_mod.aistudio_api, "collect_non_stream", collect_non_stream)
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_aistudio(_chat(model="gemini-2.5-pro"), pool=_Pool())
    assert excinfo.value.status_code == 429
    assert excinfo.value.detail == "all accounts are busy, try again later"


async def test_aihorde_reports_a_missing_pool():
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_aihorde(_chat(model="horde-model"), pool=None)
    assert excinfo.value.status_code == 503
    assert excinfo.value.detail == "aihorde provider is not configured"


async def test_aihorde_rejects_files_and_the_unsupported_params():
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_aihorde(_chat(model="horde-model", files=[_file()]), pool=_Pool())
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "aihorde does not support file attachments"
    for name, value in (
        ("n", 2),
        ("top_p", 0.5),
        ("presence_penalty", 0.5),
        ("frequency_penalty", 0.5),
        ("logit_bias", {"a": 1}),
        ("logprobs", True),
        ("top_logprobs", 3),
        ("response_format", {"type": "json_object"}),
        ("seed", 7),
    ):
        params: dict[str, Any] = {name: value}
        with pytest.raises(HTTPException) as param_exc:
            await chats_mod._chat_completions_aihorde(_chat(model="horde-model", **params), pool=_Pool())
        assert param_exc.value.status_code == 400
        assert param_exc.value.detail == f"aihorde does not support the {name} parameter"


async def test_aihorde_forwards_supported_params(monkeypatch):
    captured: dict[str, Any] = {}

    async def collect_non_stream(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"id": "c1", "choices": []}

    monkeypatch.setattr(chats_mod.aihorde_api, "collect_non_stream", collect_non_stream)
    req = _chat(model="horde-model", stop=["x"], max_tokens=16, user="alice", session_id="s1")
    body = await chats_mod._chat_completions_aihorde(req, pool=_Pool(sid="s1"))
    assert body == {"id": "c1", "choices": []}
    assert captured["session_id"] == "s1"
    assert captured["max_tokens"] == 16
    assert captured["user"] == "alice"


async def test_aihorde_stream_wraps_the_provider_stream(monkeypatch):
    async def stream_openai(**kwargs: Any):
        yield 'data: {"id": "c1", "choices": []}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(chats_mod.aihorde_api, "stream_openai", stream_openai)
    response = await chats_mod._chat_completions_aihorde(_chat(model="horde-model", stream=True), pool=_Pool())
    assert response.media_type == "text/event-stream"
    assert await _drain(response.body_iterator) == ['data: {"id": "c1", "choices": []}\n\n', "data: [DONE]\n\n"]


async def test_aihorde_maps_a_busy_pool_to_a_rate_limit(monkeypatch):
    async def collect_non_stream(**kwargs: Any) -> Any:
        raise AccountPoolBusy("busy")

    monkeypatch.setattr(chats_mod.aihorde_api, "collect_non_stream", collect_non_stream)
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_aihorde(_chat(model="horde-model"), pool=_Pool())
    assert excinfo.value.status_code == 429
    assert excinfo.value.detail == "all accounts are busy, try again later"


@pytest.mark.parametrize(("value", "expected"), [(None, None), (4, 4), ("7", 7), (0, None), (-2, None), ("abc", None)])
def test_top_k_of_parses_positive_integers_only(value, expected):
    req = cast(ChatCompletionRequest, SimpleNamespace(top_k=value))
    assert chats_mod._top_k_of(req) == expected


def test_top_k_of_ignores_unparsable_values():
    req = cast(ChatCompletionRequest, SimpleNamespace(top_k=object()))
    assert chats_mod._top_k_of(req) is None


def test_live_pool_entries_skips_broken_caches_and_empty_slots(monkeypatch):
    pool = object()
    monkeypatch.setattr(app.state, "byok_pools", {"deepseek": "not-a-dict", "qwen": {"empty": None, "live": pool}}, raising=False)
    entries = byok_mod._live_pool_entries()
    assert [(provider, key) for _touched, provider, key, _pool in entries] == [("qwen", "live")]


def test_evictable_pool_entries_returns_empty_for_nonpositive_limits():
    assert byok_mod._evictable_pool_entries(0, ("deepseek", "k")) == []
    assert byok_mod._evictable_pool_entries(-1, ("deepseek", "k"), reserve=0) == []


def test_evictable_pool_entries_skips_the_protected_entry(monkeypatch):
    monkeypatch.setattr(app.state, "byok_pools", {"deepseek": {"k": object()}}, raising=False)
    assert byok_mod._evictable_pool_entries(1, ("deepseek", "k")) == []


def test_evict_pools_skips_a_replaced_pool_entry(monkeypatch):
    current = object()
    stale = object()
    monkeypatch.setattr(app.state, "byok_pools", {"deepseek": {"k": current}}, raising=False)
    monkeypatch.setattr(app.state, "byok_stores", {"deepseek": {"k": ["store"]}}, raising=False)
    byok_mod._evict_pools([("deepseek", "k", stale)])
    assert app.state.byok_pools["deepseek"]["k"] is current
    assert app.state.byok_stores["deepseek"]["k"] == ["store"]


@pytest.mark.parametrize("token", ["no-colon", ":secret", "a@b.c:"])
async def test_byok_aistudio_accounts_rejects_malformed_logins(token):
    with pytest.raises(HTTPException) as excinfo:
        await byok_mod._byok_aistudio_accounts([token], "byok")
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "aistudio api key must be an email:password pair"


def _install_aistudio_fakes(monkeypatch):
    monkeypatch.setattr(byok_mod, "StudioBrowser", _FakeBrowser)
    monkeypatch.setattr(byok_mod, "AistudioTransport", _FakeTransport)
    monkeypatch.setattr(byok_mod, "AistudioClient", _FakeAistudioClient)


async def test_byok_aistudio_accounts_builds_an_account(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    accounts = await byok_mod._byok_aistudio_accounts(["a@b.c:pw"], "byok")
    assert len(accounts) == 1
    assert accounts[0].login == "a@b.c:pw"
    assert accounts[0].stable_id == byok_mod._byok_stable_id("a@b.c:pw")
    assert _BROWSERS[0].started == 1
    assert _AISTUDIO_CLIENTS[0].closed == 0


async def test_byok_aistudio_accounts_closes_a_rejected_login(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    _FakeAistudioClient.ok = False
    accounts = await byok_mod._byok_aistudio_accounts(["a@b.c:pw"], "byok")
    assert accounts == []
    assert _AISTUDIO_CLIENTS[0].closed == 1


async def test_byok_aistudio_accounts_stops_the_browser_on_cancellation(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    _FakeBrowser.start_error = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await byok_mod._byok_aistudio_accounts(["a@b.c:pw"], "byok")
    assert _BROWSERS[0].stopped == 1


async def test_byok_aistudio_accounts_closes_the_client_on_cancellation(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    _FakeAistudioClient.error = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await byok_mod._byok_aistudio_accounts(["a@b.c:pw"], "byok")
    assert _AISTUDIO_CLIENTS[-1].closed == 1


async def test_byok_aistudio_accounts_stops_the_browser_on_a_startup_error(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    _FakeBrowser.start_error = OSError("browser died")
    accounts = await byok_mod._byok_aistudio_accounts(["a@b.c:pw"], "byok")
    assert accounts == []
    assert _BROWSERS[0].stopped == 1


async def test_byok_aistudio_accounts_closes_the_transport_client_on_an_error(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    _FakeAistudioClient.init_error = OSError("client factory died")
    accounts = await byok_mod._byok_aistudio_accounts(["a@b.c:pw"], "byok")
    assert accounts == []
    assert _AISTUDIO_CLIENTS[-1].closed == 1


async def test_build_byok_pool_builds_an_aistudio_pool(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    recorder = _RefreshRecorder()
    monkeypatch.setattr(byok_mod, "refresh_provider_models", recorder)
    pool, created = await byok_mod._build_byok_pool("aistudio", ["a@b.c:pw"], None)
    assert created == []
    assert pool.label == "aistudio"
    assert len(pool.accounts) == 1
    assert recorder.calls == [("aistudio", pool.accounts[0].client)]


async def test_build_byok_pool_reports_no_valid_aistudio_login(monkeypatch):
    _install_aistudio_fakes(monkeypatch)
    _FakeAistudioClient.ok = False
    with pytest.raises(HTTPException) as excinfo:
        await byok_mod._build_byok_pool("aistudio", ["a@b.c:pw"], None)
    assert excinfo.value.status_code == 401
    assert excinfo.value.detail == byok_mod._INVALID_KEY_DETAIL.format(provider="aistudio")


async def test_byok_aihorde_accounts_falls_back_to_the_anonymous_key(monkeypatch):
    seen: list[Any] = []

    def factory(**kwargs: Any) -> _FakeClient:
        seen.append(kwargs.get("api_key"))
        return _FakeClient()

    monkeypatch.setattr(byok_mod, "AIHordeClient", factory)
    anonymous = await byok_mod._byok_aihorde_accounts([], "test")
    assert seen == [byok_mod.AIHORDE_ANON_KEY]
    assert len(anonymous) == 1
    assert anonymous[0].stable_id == byok_mod._byok_stable_id(byok_mod.AIHORDE_ANON_KEY)
    named = await byok_mod._byok_aihorde_accounts(["h1"], "test")
    assert seen == [byok_mod.AIHORDE_ANON_KEY, "h1"]
    assert named[0].stable_id == byok_mod._byok_stable_id("h1")


async def test_build_byok_pool_builds_an_aihorde_pool(monkeypatch):
    monkeypatch.setattr(byok_mod, "AIHordeClient", lambda **kwargs: _FakeClient())
    recorder = _RefreshRecorder()
    monkeypatch.setattr(byok_mod, "refresh_provider_models", recorder)
    pool, created = await byok_mod._build_byok_pool("aihorde", ["h1", "h2"], None)
    assert created == []
    assert pool.label == "aihorde"
    assert [account.index for account in pool.accounts] == [0, 1]
    assert recorder.calls == [("aihorde", pool.accounts[0].client)]


async def test_build_byok_pool_reports_a_rejected_aihorde_key(monkeypatch):
    monkeypatch.setattr(byok_mod, "AIHordeClient", lambda **kwargs: _FakeClient(ok=False))
    monkeypatch.setattr(byok_mod, "refresh_provider_models", _RefreshRecorder())
    with pytest.raises(HTTPException) as excinfo:
        await byok_mod._build_byok_pool("aihorde", ["bad"], None)
    assert excinfo.value.status_code == 401
    assert excinfo.value.detail == byok_mod._INVALID_KEY_DETAIL.format(provider="aihorde")
