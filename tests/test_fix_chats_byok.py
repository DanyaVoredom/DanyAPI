import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import danyapi.api.byok as byok_mod
import danyapi.api.chats as chats_mod
import danyapi.api.envtokens as envtokens_mod
from danyapi import config as config_mod
from danyapi.api import openai as openai_mod
from danyapi.api.core import _token_stable_id
from danyapi.api.schemas import ChatCompletionRequest, ChatMessage, CompletionRequest, FileSpec
from danyapi.api.state import BYOK_PROVIDERS, app, provider_needs_api_key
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


class _RefreshRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    async def __call__(self, provider: str, client: object) -> list[dict]:
        self.calls.append((provider, client))
        return []


class _StubPool:
    def __init__(self, session_id: str | None = None) -> None:
        self.account = SimpleNamespace(sem=asyncio.Semaphore(1), client=SimpleNamespace(), sessions=None, label="acct#0")
        self.session_id = session_id

    async def acquire(self, session_id: str | None, max_wait: float | None = None) -> tuple[object, str | None]:
        return self.account, self.session_id


def _chat(**kwargs: Any) -> ChatCompletionRequest:
    payload: dict[str, Any] = {"model": "GigaChat-Pro", "messages": [ChatMessage(role="user", content="hi")]}
    payload.update(kwargs)
    return ChatCompletionRequest(**payload)


async def _settle_tasks(tasks: set[asyncio.Task]) -> None:
    for _ in range(6):
        pending = [task for task in list(tasks) if not task.done()]
        if not pending:
            break
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.sleep(0)


@pytest.fixture(autouse=True)
def _state(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    saved = dict(app.state._state)
    app.state.byok = False
    app.state.byok_auth = {provider: {} for provider in BYOK_PROVIDERS}
    app.state.byok_pools = {provider: {} for provider in BYOK_PROVIDERS}
    app.state.byok_stores = {provider: {} for provider in BYOK_PROVIDERS}
    app.state.pool = None
    app.state.qwen_pool = None
    monkeypatch.setattr(config_mod, "_ENV_PATH", env_file)
    monkeypatch.setattr(settings, "cache_enabled", False)
    monkeypatch.setattr(settings, "deepseek_tokens", [])
    monkeypatch.setattr(settings, "qwen_tokens", [])
    monkeypatch.setattr(envtokens_mod, "_TOKENS_LOCK", asyncio.Lock())
    monkeypatch.setattr(envtokens_mod, "_CLOSE_TASKS", set())
    monkeypatch.setattr(byok_mod, "_KEY_LOCKS", {})
    monkeypatch.setattr(byok_mod, "_deferred_close_tasks", set())
    monkeypatch.setattr(byok_mod, "_ALICE_BYOK_POOL", [None])
    monkeypatch.setattr(byok_mod, "_DUCKAI_BYOK_POOL", [None])
    yield env_file
    app.state._state.clear()
    app.state._state.update(saved)


async def test_acquire_session_account_falls_back_to_the_caller_session_id():
    pool = _StubPool()
    account, session_id = await chats_mod._acquire_session_account(pool, _chat(session_id="s1", model="GigaChat-Pro"))
    assert account is pool.account
    assert session_id == "s1"


async def test_gigachat_echoes_the_caller_session_id(monkeypatch):
    seen: dict[str, object] = {}

    async def collect_non_stream(**kwargs):
        seen.update(kwargs)
        return {"id": "c1", "choices": [], "session_id": kwargs.get("session_id")}

    monkeypatch.setattr(chats_mod.gigachat_api, "collect_non_stream", collect_non_stream)
    result = await chats_mod._chat_completions_gigachat(_chat(session_id="s1"), pool=_StubPool())
    assert seen["session_id"] == "s1"
    assert result["session_id"] == "s1"


async def test_gigachat_rejects_file_attachments():
    req = _chat(files=[FileSpec(name="notes.txt", content="aGk=", content_type="text/plain")])
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_gigachat(req, pool=_StubPool())
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "gigachat does not support file attachments"


async def test_completions_rejects_a_suffix_for_streaming_requests():
    req = CompletionRequest(model="deepseek-v4.1-flash", prompt="a", suffix="x", stream=True)
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod.completions(req, None)
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "suffix is not supported by the upstream providers"


def test_write_env_tokens_escapes_commas_so_the_read_round_trips(_state):
    _state.write_text("DEEPSEEK_TOKENS=ab\\,cd,ef\nQWEN_TOKENS=q1\n", encoding="utf-8")
    ds_tokens, qw_tokens = envtokens_mod._read_env_tokens_sync()
    assert ds_tokens == ["ab,cd", "ef"]
    envtokens_mod._write_env_tokens_sync(ds_tokens, [*qw_tokens, "q2"])
    assert envtokens_mod._read_env_tokens_sync() == (["ab,cd", "ef"], ["q1", "q2"])
    assert _state.read_text(encoding="utf-8") == "DEEPSEEK_TOKENS=ab\\,cd,ef\nQWEN_TOKENS=q1,q2\n"


async def test_add_tokens_closes_validated_clients_when_the_env_write_fails(monkeypatch, _state):
    clients: list[_FakeClient] = []

    def make_client(**_kwargs):
        client = _FakeClient()
        clients.append(client)
        return client

    async def boom(_ds_tokens, _qw_tokens):
        raise HTTPException(500, "cannot write the credentials file")

    monkeypatch.setattr(envtokens_mod, "DeepSeekClient", make_client)
    monkeypatch.setattr(envtokens_mod, "_write_env_tokens", boom)
    with pytest.raises(HTTPException) as excinfo:
        await envtokens_mod.add_tokens(envtokens_mod.AddTokensRequest(deepseek_tokens=["d1"]))
    assert excinfo.value.status_code == 500
    await _settle_tasks(envtokens_mod._CLOSE_TASKS)
    assert [client.closed for client in clients] == [1]


async def test_add_tokens_closes_the_deepseek_clients_when_the_qwen_check_fails(monkeypatch, _state):
    ds_clients: list[_FakeClient] = []

    def make_ds(**_kwargs):
        client = _FakeClient()
        ds_clients.append(client)
        return client

    def make_qw(**_kwargs):
        return _FakeClient(auth_error=OSError("no route"))

    monkeypatch.setattr(envtokens_mod, "DeepSeekClient", make_ds)
    monkeypatch.setattr(envtokens_mod, "QwenClient", make_qw)
    with pytest.raises(HTTPException) as excinfo:
        await envtokens_mod.add_tokens(envtokens_mod.AddTokensRequest(deepseek_tokens=["d1"], qwen_tokens=["q1"]))
    assert excinfo.value.status_code == 503
    await _settle_tasks(envtokens_mod._CLOSE_TASKS)
    assert [client.closed for client in ds_clients] == [1]


async def test_apply_deepseek_closes_the_fresh_client_when_a_broken_account_is_revived():
    token = "persisted-token"
    pool = envtokens_mod.AccountPool([], label="deepseek")
    broken = envtokens_mod.DeepSeekAccount(0, _FakeClient(), stable_id=_token_stable_id(token))
    broken.mark_broken()
    pool.accounts.append(broken)
    fresh = _FakeClient()
    pool, counts = envtokens_mod._apply_deepseek([(token, envtokens_mod._PLAN_UNTRACKED, None, fresh)], pool, {token}, None, None, None)
    await _settle_tasks(envtokens_mod._CLOSE_TASKS)
    assert counts["reactivated"] == 1
    assert broken.broken is False
    assert fresh.closed == 1


async def test_apply_qwen_closes_the_fresh_client_when_a_broken_account_is_revived():
    token = "persisted-token"
    pool = envtokens_mod.AccountPool([], label="qwen")
    broken = envtokens_mod.QwenAccount(0, _FakeClient(), stable_id=_token_stable_id(token))
    broken.mark_broken()
    pool.accounts.append(broken)
    fresh = _FakeClient()
    pool, counts = envtokens_mod._apply_qwen([(token, envtokens_mod._PLAN_NEW, None, fresh)], pool, set(), None, None, None)
    await _settle_tasks(envtokens_mod._CLOSE_TASKS)
    assert counts["reactivated"] == 1
    assert broken.broken is False
    assert fresh.closed == 1


class _FakeBrowser:
    def __init__(self, login: str = "", **_kwargs) -> None:
        self.login = login
        self.stopped = 0

    async def start(self) -> None:
        return None

    async def cookies(self) -> str:
        return "cookie"

    async def stop(self) -> None:
        self.stopped += 1


class _FakeTransport:
    def __init__(self, cookies: str, **_kwargs) -> None:
        self.cookies = cookies


class _FakeBrowserClient:
    def __init__(self, browser: _FakeBrowser, transport: _FakeTransport) -> None:
        self.browser = browser
        self.transport = transport

    async def check_auth(self) -> bool:
        return True

    async def aclose(self) -> None:
        await self.browser.stop()


class _FakeAistudioAccount:
    def __init__(self, index: int, token: str, browser: _FakeBrowser, transport: _FakeTransport, stable_id: str | None = None) -> None:
        self.index = index
        self.token = token
        self.browser = browser
        self.transport = transport
        self.stable_id = stable_id
        self.client = _FakeBrowserClient(browser, transport)


async def test_aistudio_cancellation_stops_every_created_browser(monkeypatch):
    browsers: list[_FakeBrowser] = []

    def make_browser(login: str = "", **kwargs):
        browser = _FakeBrowser(login, **kwargs)
        browsers.append(browser)
        return browser

    async def validate(provider, token, client):
        if token.startswith("a@"):
            return True
        await asyncio.sleep(0)
        raise asyncio.CancelledError

    monkeypatch.setattr(byok_mod, "StudioBrowser", make_browser)
    monkeypatch.setattr(byok_mod, "AistudioTransport", _FakeTransport)
    monkeypatch.setattr(byok_mod, "AistudioClient", _FakeBrowserClient)
    monkeypatch.setattr(byok_mod, "AistudioAccount", _FakeAistudioAccount)
    monkeypatch.setattr(byok_mod, "_byok_validate", validate)
    with pytest.raises(asyncio.CancelledError):
        await byok_mod._byok_aistudio_accounts(["a@b.c:pw1", "d@e.f:pw2"], "byok")
    await _settle_tasks(byok_mod._deferred_close_tasks)
    assert len(browsers) == 2
    assert [browser.stopped for browser in browsers] == [1, 1]


async def test_a_pool_handed_to_a_live_request_survives_eviction(monkeypatch):
    monkeypatch.setattr(byok_mod, "BYOK_POOL_LIMIT", 1)
    monkeypatch.setattr(byok_mod, "BYOK_TOTAL_POOL_LIMIT", 512)
    monkeypatch.setattr(byok_mod, "DeepSeekClient", lambda **_kwargs: _FakeClient())
    monkeypatch.setattr(byok_mod, "refresh_provider_models", _RefreshRecorder())
    first = await byok_mod._byok_pool("deepseek", ["a"])
    first_key = byok_mod._byok_cache_key(["a"])
    first_client = first.accounts[0].client
    second = await byok_mod._byok_pool("deepseek", ["b"])
    await _settle_tasks(byok_mod._deferred_close_tasks)
    assert first is not second
    assert first_client.closed == 0
    assert byok_mod._byok_pools_state()["deepseek"][first_key] is first


async def test_a_pool_checked_out_by_a_finished_task_can_be_evicted(monkeypatch):
    monkeypatch.setattr(byok_mod, "BYOK_POOL_LIMIT", 1)
    monkeypatch.setattr(byok_mod, "BYOK_TOTAL_POOL_LIMIT", 512)
    monkeypatch.setattr(byok_mod, "DeepSeekClient", lambda **_kwargs: _FakeClient())
    monkeypatch.setattr(byok_mod, "refresh_provider_models", _RefreshRecorder())

    async def acquire_first():
        return await byok_mod._byok_pool("deepseek", ["a"])

    first = await asyncio.create_task(acquire_first())
    first_key = byok_mod._byok_cache_key(["a"])
    first_client = first.accounts[0].client
    second = await byok_mod._byok_pool("deepseek", ["b"])
    await _settle_tasks(byok_mod._deferred_close_tasks)
    assert first is not second
    assert first_key not in byok_mod._byok_pools_state()["deepseek"]
    assert first_client.closed == 1


def _make_request(headers: dict[str, str] | None = None):
    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    pairs = [(key.lower().encode(), value.encode()) for key, value in (headers or {}).items()]
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": pairs,
        "client": ("127.0.0.1", 5555),
        "server": ("testserver", 80),
        "scheme": "http",
    }
    return Request(scope, receive=receive)


async def test_key_optional_providers_forward_caller_keys(monkeypatch):
    captured: dict[str, list[str]] = {}

    async def fake_pool(provider: str, tokens: list[str]):
        captured[provider] = list(tokens)
        return object()

    monkeypatch.setattr(byok_mod, "_byok_pool", fake_pool)
    for provider in ("opencode", "aihorde"):
        captured.clear()
        await byok_mod._byok_pool_for(provider, _make_request({"Authorization": "Bearer caller-key"}))
        assert captured[provider] == ["caller-key"]
        await byok_mod._byok_pool_for(provider, _make_request())
        assert captured[provider] == [byok_mod.EMPTY_CREDENTIAL]


def test_key_optional_providers_do_not_require_an_api_key():
    assert provider_needs_api_key("opencode") is False
    assert provider_needs_api_key("aihorde") is False
    assert provider_needs_api_key("deepseek") is True


def test_health_reports_key_optional_providers_as_optional():
    detail = openai_mod._health_detail(True, app.state.byok_pools)
    required = detail["byok_api_key_required"]
    assert required["opencode"] is False
    assert required["aihorde"] is False
    assert required["deepseek"] is True
