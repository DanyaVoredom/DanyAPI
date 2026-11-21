import asyncio
import logging
import sys
import time

import pytest

import danyapi.api.core as core
import danyapi.api.state as state_mod
from danyapi.api.core import app
from danyapi.mcp import McpError, McpTool
from danyapi.mcp.transport import (
    CALL_TIMEOUT_SEC,
    MAX_LINE_BYTES,
    PROTOCOL_VERSION,
    HttpTransport,
    StdioTransport,
)


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch):
    saved = dict(app.state._state)
    app.state._state.clear()
    monkeypatch.setattr(core.settings, "cache_enabled", False)
    monkeypatch.setattr(core.settings, "usage_enabled", False)
    yield
    app.state._state.clear()
    app.state._state.update(saved)


class _Stdin:
    def __init__(self):
        self.data = b""
        self.closed = False

    def write(self, chunk):
        self.data += chunk

    async def drain(self):
        return None

    def close(self):
        self.closed = True


class _BlockingStdin(_Stdin):
    async def drain(self):
        await asyncio.sleep(30)


class _Stdout:
    def __init__(self, lines):
        self._lines = list(lines)

    async def readline(self):
        if not self._lines:
            return b""
        item = self._lines.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _Proc:
    def __init__(self, stdin=None, stdout=None):
        self.stdin = stdin
        self.stdout = stdout
        self.returncode = None

    async def wait(self):
        self.returncode = 0
        return 0

    def kill(self):
        self.returncode = -9


class _HttpResponse:
    def __init__(self, text="{}", status_code=200, headers=None):
        self.status_code = status_code
        self.text = text
        self.headers = dict(headers or {})


class _HttpClient:
    def __init__(self, results):
        self.results = list(results)
        self.posts = []
        self.closed = False

    async def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append({"json": json, "headers": dict(headers or {}), "timeout": timeout})
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self):
        self.closed = True


def _http_client(monkeypatch, results):
    client = _HttpClient(results)
    monkeypatch.setattr("danyapi.mcp.transport.httpx.AsyncClient", lambda *args, **kwargs: client)
    return client


def _patch_lifespan(monkeypatch):
    async def refresh_models():
        return None

    async def model_refresh_loop():
        await asyncio.Event().wait()

    monkeypatch.setattr(core, "refresh_models", refresh_models)
    monkeypatch.setattr(core, "model_refresh_loop", model_refresh_loop)


class _Server:
    def __init__(self, name):
        self.name = name
        self.server_label = f"mcp:{name}"
        self.tools = [McpTool(name=f"{name}_tool", input_schema={"type": "object"})]
        self.started = False
        self.closed = 0

    async def start(self):
        self.started = True

    async def call(self, name, arguments):
        return "{}"

    async def close(self):
        self.closed += 1


def test_stdio_command_split_keeps_windows_backslashes():
    transport = StdioTransport(r"C:\tools\mcp-server.exe --flag")
    assert transport._argv == ["C:\\tools\\mcp-server.exe", "--flag"]


def test_stdio_command_split_keeps_quoted_windows_paths():
    transport = StdioTransport(r'"C:\Program Files\x\mcp.exe" run')
    assert transport._argv == ["C:\\Program Files\\x\\mcp.exe", "run"]


@pytest.mark.asyncio
async def test_stdio_start_sets_stream_limit(monkeypatch):
    captured = {}
    proc = _Proc(stdin=_Stdin(), stdout=_Stdout([]))

    async def fake_exec(*argv, **kwargs):
        captured["kwargs"] = kwargs
        return proc

    monkeypatch.setattr("danyapi.mcp.transport.asyncio.create_subprocess_exec", fake_exec)
    transport = StdioTransport("fake")
    await transport.start()
    assert captured["kwargs"]["limit"] == MAX_LINE_BYTES
    await transport.close()


@pytest.mark.asyncio
async def test_stdio_read_loop_fails_pending_calls_on_eof():
    transport = StdioTransport("fake")
    transport._proc = _Proc(stdin=_Stdin(), stdout=_Stdout([]))
    future = asyncio.get_running_loop().create_future()
    transport._pending[1] = future
    await transport._read_loop()
    with pytest.raises(McpError, match="connection ended"):
        await asyncio.wait_for(future, 2.0)
    assert transport._pending == {}


@pytest.mark.asyncio
async def test_stdio_read_loop_fails_pending_calls_on_oversized_line():
    transport = StdioTransport("fake")
    transport._proc = _Proc(stdin=_Stdin(), stdout=_Stdout([ValueError("Separator is not found, and chunk exceed the limit")]))
    future = asyncio.get_running_loop().create_future()
    transport._pending[1] = future
    await transport._read_loop()
    with pytest.raises(McpError, match="connection ended"):
        await asyncio.wait_for(future, 2.0)


@pytest.mark.asyncio
async def test_stdio_request_bounds_stalled_write():
    transport = StdioTransport("fake")
    transport._proc = _Proc(stdin=_BlockingStdin(), stdout=_Stdout([]))
    started = time.monotonic()
    with pytest.raises(McpError, match="timed out"):
        await asyncio.wait_for(transport.request("tools/list", {"blob": "x" * 1000}, timeout=0.1), 5.0)
    assert time.monotonic() - started < 4.0
    await transport.close()


@pytest.mark.asyncio
async def test_stdio_request_fails_fast_after_reader_exit():
    transport = StdioTransport("fake")
    transport._proc = _Proc(stdin=_Stdin(), stdout=_Stdout([]))
    transport._reader_task = asyncio.create_task(transport._read_loop())
    await asyncio.sleep(0)
    assert transport._reader_task.done() is True
    with pytest.raises(McpError, match="not running"):
        await transport.request("tools/list", {}, timeout=5.0)
    await transport.close()


CHILD_LARGE_LINE = (
    "import json, sys\n"
    "message = json.loads(sys.stdin.readline())\n"
    "result = {'jsonrpc': '2.0', 'id': message['id'], 'result': {'payload': 'x' * 200000}}\n"
    "sys.stdout.write(json.dumps(result) + '\\n')\n"
    "sys.stdout.flush()\n"
)

CHILD_EXITS = "import sys\nsys.stdin.readline()\nsys.exit(3)\n"


@pytest.mark.asyncio
async def test_stdio_reads_line_larger_than_default_limit(tmp_path):
    script = tmp_path / "child_large.py"
    script.write_text(CHILD_LARGE_LINE, encoding="utf-8")
    transport = StdioTransport(f'"{sys.executable}" "{script}"')
    await transport.start()
    try:
        result = await transport.request("tools/list", {}, timeout=10.0)
        assert len(result["payload"]) == 200000
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_stdio_fails_call_when_child_exits(tmp_path):
    script = tmp_path / "child_exit.py"
    script.write_text(CHILD_EXITS, encoding="utf-8")
    transport = StdioTransport(f'"{sys.executable}" "{script}"')
    await transport.start()
    try:
        started = time.monotonic()
        with pytest.raises(McpError):
            await transport.request("tools/list", {}, timeout=5.0)
        assert time.monotonic() - started < 4.0
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_http_request_timeout_defaults_to_configured(monkeypatch):
    client = _http_client(monkeypatch, [_HttpResponse('{"jsonrpc":"2.0","id":1,"result":1}')])
    transport = HttpTransport("https://mcp.example.com/mcp", timeout=0.25)
    assert await transport.request("tools/list") == 1
    assert client.posts[0]["timeout"] == 0.25
    await transport.close()


@pytest.mark.asyncio
async def test_http_request_timeout_uses_module_default(monkeypatch):
    client = _http_client(monkeypatch, [_HttpResponse('{"jsonrpc":"2.0","id":1,"result":1}')])
    transport = HttpTransport("https://mcp.example.com/mcp")
    await transport.request("tools/list")
    assert client.posts[0]["timeout"] == CALL_TIMEOUT_SEC
    await transport.close()


@pytest.mark.asyncio
async def test_http_start_captures_session_header_and_bounds_initialize(monkeypatch):
    client = _http_client(
        monkeypatch,
        [
            _HttpResponse('{"jsonrpc":"2.0","id":1,"result":{}}', headers={"Mcp-Session-Id": "sess-123"}),
            _HttpResponse("{}"),
        ],
    )
    transport = HttpTransport("https://mcp.example.com/mcp", timeout=0.5)
    await transport.start()
    assert client.posts[0]["json"]["method"] == "initialize"
    assert client.posts[0]["timeout"] == 0.5
    assert client.posts[1]["json"]["method"] == "notifications/initialized"
    assert client.posts[1]["headers"]["Mcp-Session-Id"] == "sess-123"
    assert client.posts[1]["headers"]["MCP-Protocol-Version"] == PROTOCOL_VERSION
    await transport.close()


@pytest.mark.asyncio
async def test_http_request_echoes_session_header(monkeypatch):
    client = _http_client(
        monkeypatch,
        [
            _HttpResponse('{"jsonrpc":"2.0","id":1,"result":{}}', headers={"Mcp-Session-Id": "sess-9"}),
            _HttpResponse("{}"),
            _HttpResponse('{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}'),
        ],
    )
    transport = HttpTransport("https://mcp.example.com/mcp")
    await transport.start()
    await transport.request("tools/list")
    assert client.posts[2]["headers"]["Mcp-Session-Id"] == "sess-9"
    await transport.close()


def test_mask_login_hides_password():
    assert core._mask_login("alice@example.com:hunter2") == "alice@example.com:***"
    assert core._mask_login("plain") == "plain"


class _FakeBrowser:
    def __init__(self, login, state_dir=None, headless=True, doh_url=None):
        self.login = login
        self.stopped = 0

    async def start(self):
        if "hunter2" in self.login:
            raise RuntimeError("browser failed to start")

    async def cookies(self):
        return {"sid": "x"}

    async def stop(self):
        self.stopped += 1


class _FakeTransport:
    def __init__(self, cookies, doh_url=None, timeout=None):
        self.cookies = cookies

    async def aclose(self):
        return None


class _FakeAistudioClient:
    def __init__(self, browser, transport):
        self.browser = browser
        self.transport = transport

    async def check_auth(self):
        return True


@pytest.mark.asyncio
async def test_lifespan_aistudio_log_masks_password(monkeypatch, caplog):
    monkeypatch.setattr(core.settings, "disabled_providers", frozenset(name for name in state_mod.BYOK_PROVIDERS if name != "aistudio"))
    monkeypatch.setattr(core.settings, "aistudio_logins", ["alice@example.com:hunter2", "bob@example.com:secret"])
    monkeypatch.setattr(core, "StudioBrowser", lambda login, state_dir, headless, doh_url: _FakeBrowser(login))
    monkeypatch.setattr(core, "AistudioTransport", _FakeTransport)
    monkeypatch.setattr(core, "AistudioClient", _FakeAistudioClient)
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.INFO, logger="danyapi.api"):
        async with core.lifespan(app):
            assert len(app.state.aistudio_pool.accounts) == 1
    messages = [record.getMessage() for record in caplog.records]
    assert not any("hunter2" in message or "secret" in message for message in messages)
    assert any("alice@example.com:***" in message for message in messages)


@pytest.mark.asyncio
async def test_lifespan_skips_broken_mcp_server_config(monkeypatch, caplog):
    monkeypatch.setattr(core.settings, "byok", True)
    monkeypatch.setattr(core.settings, "mcp_search_enabled", False)
    monkeypatch.setattr(core.settings, "mcp_servers", [("bad", 'python -c "unclosed'), ("good", "spec")])
    good = _Server("good")

    def build(name, spec):
        if name == "bad":
            raise McpError("mcp stdio command is not parseable: No closing quotation")
        return good

    monkeypatch.setattr(core, "server_from_config", build)
    _patch_lifespan(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="danyapi.api"):
        async with core.lifespan(app):
            assert app.state.mcp_registry.servers == [good]
            assert good.started is True
    messages = [record.getMessage() for record in caplog.records]
    assert any("mcp server bad is misconfigured and is skipped" in message for message in messages)
    assert good.closed == 1


@pytest.mark.asyncio
async def test_lifespan_closes_started_mcp_servers_on_failure(monkeypatch):
    monkeypatch.setattr(core.settings, "byok", True)
    monkeypatch.setattr(core.settings, "mcp_search_enabled", False)
    monkeypatch.setattr(core.settings, "mcp_servers", [("good", "spec")])
    good = _Server("good")

    class _Registry(core.McpRegistry):
        def all_tools(self):
            raise RuntimeError("all_tools boom")

    monkeypatch.setattr(core, "McpRegistry", _Registry)
    monkeypatch.setattr(core, "server_from_config", lambda name, spec: good)
    _patch_lifespan(monkeypatch)
    with pytest.raises(RuntimeError, match="all_tools boom"):
        async with core.lifespan(app):
            pass
    assert good.started is True
    assert good.closed == 1
