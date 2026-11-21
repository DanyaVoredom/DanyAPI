import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import danyapi.api.attachments as attachments_mod
import danyapi.api.core as core
import danyapi.api.envtokens as envtokens_mod
import danyapi.api.models as models_mod
import danyapi.api.retry as retry_mod
import danyapi.api.state as state_mod
from danyapi.api.core import app


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch):
    saved = dict(app.state._state)
    app.state._state.clear()
    monkeypatch.setattr(core.settings, "cache_enabled", False)
    monkeypatch.setattr(core.settings, "usage_enabled", False)
    yield
    app.state._state.clear()
    app.state._state.update(saved)


def _request(method="POST", path="/v1/chat/completions", body=b"", headers=None, client_host="10.0.0.5"):
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    raw = [(b"content-type", b"application/json")]
    supplied = dict(headers or {})
    if "content-length" not in supplied:
        supplied["content-length"] = str(len(body))
    for key, value in supplied.items():
        raw.append((key.encode(), str(value).encode()))
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": raw,
        "client": (client_host, 1234) if client_host else None,
        "server": ("localhost", 8008),
        "scheme": "http",
        "query_string": b"",
        "root_path": "",
    }
    return Request(scope, receive=receive)


@asynccontextmanager
async def _run_lifespan():
    async with core.lifespan(app):
        yield


class _Spec:
    def __init__(self, auth=True, auth_exc=None, start_error=None):
        self.auth = auth
        self.auth_exc = auth_exc
        self.start_error = start_error


class _FakeClient:
    def __init__(self, spec):
        self.spec = spec
        self.closed = 0

    async def check_auth(self):
        if self.spec.auth_exc is not None:
            raise self.spec.auth_exc
        return self.spec.auth

    async def aclose(self):
        self.closed += 1


def _install_clients(monkeypatch, attr, specs):
    pending = list(specs)
    clients = []

    def build(**kwargs):
        client = _FakeClient(pending.pop(0))
        clients.append(client)
        return client

    monkeypatch.setattr(core, attr, build)
    return clients


def _patch_lifespan(monkeypatch):
    async def refresh_models():
        return None

    async def model_refresh_loop():
        await asyncio.Event().wait()

    monkeypatch.setattr(core, "refresh_models", refresh_models)
    monkeypatch.setattr(core, "model_refresh_loop", model_refresh_loop)


def _only_provider(monkeypatch, provider):
    monkeypatch.setattr(core.settings, "disabled_providers", frozenset(name for name in state_mod.BYOK_PROVIDERS if name != provider))


def test_warm_pow_headers_skips_duplicates_and_logs_failures(caplog):
    class _Pow:
        def warm(self, create):
            raise RuntimeError("warm boom")

    class _Client:
        create_pow_challenge = object()

    acct = SimpleNamespace(pow=_Pow(), client=_Client(), label="acct#0")
    with caplog.at_level(logging.DEBUG, logger="danyapi.api"):
        core._warm_pow_headers([acct, acct])
    assert [record.getMessage() for record in caplog.records] == ["pow warm-up failed for acct#0: warm boom"]


async def test_lifespan_skips_opencode_keys_that_cannot_reach_the_catalog(monkeypatch, caplog):
    _only_provider(monkeypatch, "opencode")
    monkeypatch.setattr(core.settings, "opencode_keys", ["bad", "good"])
    clients = _install_clients(monkeypatch, "OpenCodeClient", [_Spec(auth=False), _Spec()])
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.INFO, logger="danyapi.api"):
        async with _run_lifespan():
            assert len(app.state.opencode_pool.accounts) == 1
            assert app.state.opencode_pool.accounts[0].stable_id == core._token_stable_id("good")
    messages = [record.getMessage() for record in caplog.records]
    assert "opencode key #0 could not reach the Zen catalog, skipping" in messages
    assert "opencode accounts ready: 1" in messages
    assert [client.closed for client in clients] == [1, 1]


async def test_lifespan_builds_a_keyless_opencode_client(monkeypatch, caplog):
    _only_provider(monkeypatch, "opencode")
    monkeypatch.setattr(core.settings, "opencode_keys", [])
    clients = _install_clients(monkeypatch, "OpenCodeClient", [_Spec()])
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.INFO, logger="danyapi.api"):
        async with _run_lifespan():
            assert len(app.state.opencode_pool.accounts) == 1
            assert app.state.opencode_pool.accounts[0].stable_id == "opencode"
    assert "opencode accounts ready: 1" in [record.getMessage() for record in caplog.records]
    assert [client.closed for client in clients] == [1]


async def test_lifespan_builds_mistral_accounts_from_logins(monkeypatch, caplog):
    _only_provider(monkeypatch, "mistral")
    monkeypatch.setattr(core.settings, "mistral_logins", ["one", "two"])
    clients = _install_clients(monkeypatch, "MistralChatClient", [_Spec(auth=False), _Spec()])
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.INFO, logger="danyapi.api"):
        async with _run_lifespan():
            assert len(app.state.mistral_pool.accounts) == 1
            assert app.state.mistral_pool.accounts[0].stable_id == "mistral"
    messages = [record.getMessage() for record in caplog.records]
    assert "mistral le chat unreachable on account #0, skipping it" in messages
    assert "mistral accounts ready: 1" in messages
    assert [client.closed for client in clients] == [1, 1]


async def test_lifespan_builds_aihorde_accounts_from_keys(monkeypatch, caplog):
    _only_provider(monkeypatch, "aihorde")
    monkeypatch.setattr(core.settings, "aihorde_api_keys", ["bad", "good"])
    clients = _install_clients(monkeypatch, "AIHordeClient", [_Spec(auth=False), _Spec()])
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.INFO, logger="danyapi.api"):
        async with _run_lifespan():
            assert len(app.state.aihorde_pool.accounts) == 1
            assert app.state.aihorde_pool.accounts[0].stable_id == core._token_stable_id("good")
    messages = [record.getMessage() for record in caplog.records]
    assert "aihorde api key #0 could not reach the horde, skipping" in messages
    assert "aihorde accounts ready: 1" in messages
    assert [client.closed for client in clients] == [1, 1]


async def test_lifespan_builds_aistudio_accounts_and_skips_unusable_logins(monkeypatch, caplog):
    _only_provider(monkeypatch, "aistudio")
    monkeypatch.setattr(core.settings, "aistudio_logins", ["a", "b", "c", "d"])
    specs = [_Spec(auth=False), _Spec(auth_exc=RuntimeError("auth boom")), _Spec(start_error=RuntimeError("browser boom")), _Spec()]

    class _Browser:
        def __init__(self, spec):
            self.spec = spec
            self.stopped = 0

        async def start(self):
            if self.spec.start_error is not None:
                raise self.spec.start_error

        async def cookies(self):
            return {"sid": "x"}

        async def stop(self):
            self.stopped += 1

    class _Transport:
        def __init__(self, cookies, doh_url=None, timeout=None):
            self.cookies = cookies
            self.closed = 0

        async def aclose(self):
            self.closed += 1

    class _BrowserClient:
        def __init__(self, browser, transport):
            self.browser = browser
            self.transport = transport

        async def check_auth(self):
            spec = self.browser.spec
            if spec.auth_exc is not None:
                raise spec.auth_exc
            return spec.auth

    pending = list(specs)
    browsers = []

    def build_browser(login, state_dir, headless, doh_url):
        browser = _Browser(pending.pop(0))
        browsers.append(browser)
        return browser

    monkeypatch.setattr(core, "StudioBrowser", build_browser)
    monkeypatch.setattr(core, "AistudioTransport", _Transport)
    monkeypatch.setattr(core, "AistudioClient", _BrowserClient)
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.INFO, logger="danyapi.api"):
        async with _run_lifespan():
            assert len(app.state.aistudio_pool.accounts) == 1
            assert app.state.aistudio_pool.accounts[0].stable_id == core._token_stable_id("d")
    messages = [record.getMessage() for record in caplog.records]
    assert "aistudio login a could not reach the model list, skipping it" in messages
    assert "aistudio login b unusable: auth boom" in messages
    assert "aistudio login c unusable: browser boom" in messages
    assert "aistudio accounts ready: 1" in messages
    assert [browser.stopped for browser in browsers] == [1, 1, 1, 1]


async def test_lifespan_registers_mcp_servers(monkeypatch, caplog):
    monkeypatch.setattr(core.settings, "byok", True)
    monkeypatch.setattr(core.settings, "mcp_search_enabled", True)
    monkeypatch.setattr(core.settings, "mcp_servers", [("srv", "spec")])

    class _Registry:
        def __init__(self):
            self.added = []

        async def add(self, server):
            self.added.append(server)
            return True

        def enabled(self):
            return True

        def all_tools(self):
            return ["a", "b"]

        async def close(self):
            return None

    monkeypatch.setattr(core, "McpRegistry", _Registry)
    monkeypatch.setattr(core, "BuiltinSearchServer", lambda: "builtin")
    monkeypatch.setattr(core, "server_from_config", lambda name, spec: f"{name}:{spec}")
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.INFO, logger="danyapi.api"):
        async with _run_lifespan():
            assert app.state.mcp_registry.added == ["builtin", "srv:spec"]
    assert "mcp tool execution ready: 2 tool(s)" in [record.getMessage() for record in caplog.records]


async def test_run_lifespan_cleanup_logs_a_failed_cleanup(monkeypatch, caplog):
    async def boom(accounts):
        raise RuntimeError("cleanup boom")

    monkeypatch.setattr(core, "_close_everything", boom)
    with caplog.at_level(logging.WARNING, logger="danyapi.api"):
        await core._run_lifespan_cleanup([])
    assert "lifespan cleanup failed: cleanup boom" in [record.getMessage() for record in caplog.records]


async def test_close_everything_logs_a_state_flush_failure(monkeypatch, caplog):
    def boom():
        raise RuntimeError("flush boom")

    monkeypatch.setattr(core, "_flush_state_stores", boom)
    with caplog.at_level(logging.WARNING, logger="danyapi.api"):
        await core._close_everything([])
    assert "state store flush failed during shutdown: flush boom" in [record.getMessage() for record in caplog.records]


async def test_extract_request_body_rejects_when_the_limit_was_exceeded(monkeypatch):
    request = _request(body=b"data")

    async def fake_detail(request, state):
        state.exceeded = True
        return b""

    monkeypatch.setattr(core, "_read_request_body_detail", fake_detail)
    with pytest.raises(HTTPException) as excinfo:
        await core._extract_request_body(request)
    assert excinfo.value.status_code == 413
    assert "request body too large" in excinfo.value.detail


def test_log_request_failure_uses_the_http_status(caplog):
    request = SimpleNamespace(method="POST", headers={}, client=SimpleNamespace(host="10.0.0.5"), url=SimpleNamespace(path="/v1/chat/completions"))
    with caplog.at_level(logging.WARNING, logger="danyapi.api"):
        core._log_request_failure(request, {}, 1.0, exc=HTTPException(503, "up"))
    assert "status=503" in caplog.records[0].getMessage()


async def test_log_requests_unwraps_a_grouped_http_exception():
    class _Group(Exception):
        def __init__(self, nested):
            super().__init__("group")
            self.exceptions = nested

    async def call_next(request):
        raise _Group([HTTPException(503, "upstream down")])

    response = await core._log_requests(_request(body=b"{}"), call_next)
    assert response.status_code == 503
    assert json.loads(response.body)["error"]["type"] == "api_error"


def test_probe_client_builds_the_keyless_providers(monkeypatch):
    calls = []

    class _Recorder:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(models_mod, "DuckAIClient", _Recorder)
    monkeypatch.setattr(models_mod.opencode_zen, "OpenCodeClient", _Recorder)
    monkeypatch.setattr(models_mod, "AIHordeClient", _Recorder)
    assert isinstance(models_mod._probe_client("duckai", "ignored"), _Recorder)
    assert isinstance(models_mod._probe_client("opencode", None), _Recorder)
    assert isinstance(models_mod._probe_client("opencode", "key-1"), _Recorder)
    assert isinstance(models_mod._probe_client("aihorde", None), _Recorder)
    assert isinstance(models_mod._probe_client("aihorde", "key-2"), _Recorder)
    assert calls[0] == {"timeout": core.settings.timeout}
    assert calls[1]["key"] == ""
    assert calls[2]["key"] == "key-1"
    assert calls[3]["api_key"] == models_mod.AIHORDE_ANON_KEY
    assert calls[4]["api_key"] == "key-2"


async def test_fetch_opencode_models_filters_paid_and_non_chat_formats(monkeypatch):
    raw = ["junk", {}, {"id": "paid-model"}, {"id": "chat-free", "name": "Chat"}, {"id": "vision-free"}]
    client = SimpleNamespace(fetch_models=AsyncMock(return_value=raw))
    catalog = {"chat-free": {"name": "Chat Free"}, "vision-free": {"provider": {"npm": "@ai-sdk/anthropic"}}}

    async def fetch_catalog(probe):
        return catalog

    monkeypatch.setattr(models_mod.opencode_zen, "fetch_catalog", fetch_catalog)
    models = await models_mod._fetch_opencode_models(client)
    assert [model["id"] for model in models] == ["chat-free"]
    assert models[0]["name"] == "Chat Free"


async def test_fetch_mistral_models_skips_invalid_entries():
    client = SimpleNamespace(fetch_models=AsyncMock(return_value=[None, {"id": ""}, {"id": "m1", "name": "Mistral One"}]))
    models = await models_mod._fetch_mistral_models(client)
    assert [model["id"] for model in models] == ["m1"]
    assert models[0]["owned_by"] == "mistral"


async def test_fetch_aistudio_models_without_a_transport():
    assert await models_mod._fetch_aistudio_models(SimpleNamespace()) == []


async def test_fetch_aistudio_models_parses_the_listing(monkeypatch):
    calls = []

    class _Transport:
        async def request(self, url, payload):
            calls.append((url, payload))
            return {"models": []}

    monkeypatch.setattr(models_mod, "build_list_models_request", lambda: {"action": "list"})
    monkeypatch.setattr(models_mod, "aistudio_parse_models", lambda payload: [{"id": "parsed"}])
    models = await models_mod._fetch_aistudio_models(SimpleNamespace(transport=_Transport()))
    assert models == [{"id": "parsed"}]
    assert calls == [(models_mod.LIST_MODELS_URL, {"action": "list"})]


async def test_fetch_aihorde_models_shapes_entries():
    raw = [None, "x", {"no_id": True}, {"id": "h1", "name": "Horde"}, {"id": "h2", "model_type": "image"}]
    client = SimpleNamespace(fetch_models=AsyncMock(return_value=raw))
    models = await models_mod._fetch_aihorde_models(client)
    assert [model["id"] for model in models] == ["h1", "h2"]
    assert models[0]["name"] == "Horde"
    assert models[1]["name"] == "h2"
    assert models[1]["model_type"] == "image"


async def test_store_models_seed_only_keeps_known_models(monkeypatch):
    app.state.qwen_models = [{"id": "known", "name": "Known", "owned_by": "qwen", "model_type": "chat"}]

    async def fetcher(client):
        return [{"id": "fetched"}]

    monkeypatch.setitem(models_mod.MODEL_FETCHERS, "qwen", fetcher)
    monkeypatch.setitem(models_mod._REFRESH_LOCKS, "qwen", asyncio.Lock())
    kept = await models_mod._store_models("qwen", None, seed_only=True)
    assert [model["id"] for model in kept] == ["known"]


def test_resolve_provider_routes_mistral_and_aihorde_prefixes():
    assert models_mod._resolve_provider("mistral-large-latest") == "mistral"
    assert models_mod._resolve_provider("cydonia-24b") == "aihorde"


def test_provider_enabled_false_when_the_settings_disable_it(monkeypatch):
    monkeypatch.setattr(models_mod.settings, "provider_enabled", lambda name: False)
    assert models_mod.provider_enabled("qwen") is False


def test_provider_pool_returns_none_for_a_disabled_provider(monkeypatch):
    monkeypatch.setattr(state_mod.settings, "provider_enabled", lambda name: False)
    assert state_mod.provider_pool("qwen") is None


def test_retry_after_header_without_a_getter():
    assert retry_mod._retry_after_header(SimpleNamespace(headers=SimpleNamespace())) is None


def test_env_token_list_rejects_a_deduplicated_overflow():
    class _Shortlist(list):
        def __len__(self):
            return 1

    tokens = _Shortlist(f"tok{index}" for index in range(envtokens_mod.MAX_TOKENS_PER_REQUEST + 1))
    with pytest.raises(HTTPException) as excinfo:
        envtokens_mod._env_token_list(tokens, "deepseek_tokens")
    assert excinfo.value.status_code == 400
    assert "too many tokens" in excinfo.value.detail


def test_collect_attachments_rejects_a_single_file_over_the_cap(monkeypatch):
    monkeypatch.setattr(attachments_mod, "MAX_FILE_SIZE", 4)
    encoded = base64.b64encode(b"12345678").decode()
    message = SimpleNamespace(content=[{"type": "image_url", "image_url": f"data:image/png;base64,{encoded}"}])
    req = SimpleNamespace(messages=[message], files=[])
    with pytest.raises(HTTPException) as excinfo:
        attachments_mod._collect_attachments(req)
    assert excinfo.value.status_code == 413
