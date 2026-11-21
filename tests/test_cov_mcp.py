import asyncio
from typing import Any, cast

import httpx
import pytest
from fastapi import HTTPException

from danyapi.api import mcpagent
from danyapi.api.schemas import ChatCompletionRequest
from danyapi.mcp import McpError, McpRegistry, McpServer, McpTool
from danyapi.mcp import transport as transport_module
from danyapi.mcp.registry import BuiltinSearchServer, duckduckgo_search
from danyapi.mcp.transport import (
    STARTUP_TIMEOUT_SEC,
    HttpTransport,
    McpTransport,
    StdioTransport,
    _error_text,
    _parse_http_payload,
    _parse_tools,
    _render_result,
)
from danyapi.tools import strip_dsml


class FakeStdin:
    def __init__(self, fail=False, close_fail=False):
        self.data = b""
        self.fail = fail
        self.close_fail = close_fail
        self.closed = False

    def write(self, chunk):
        if self.fail:
            raise OSError("write failed")
        self.data += chunk

    async def drain(self):
        return None

    def close(self):
        if self.close_fail:
            raise OSError("close failed")
        self.closed = True


class FakeStdout:
    def __init__(self, lines):
        self._lines = list(lines)

    async def readline(self):
        if not self._lines:
            return b""
        item = self._lines.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeProc:
    def __init__(self, stdin=None, stdout=None, returncode=None):
        self.stdin = stdin
        self.stdout = stdout
        self.returncode = returncode
        self.killed = False
        self.wait_calls = 0

    async def wait(self):
        self.wait_calls += 1
        self.returncode = 0
        return 0

    def kill(self):
        self.killed = True


class HangingProc(FakeProc):
    async def wait(self):
        self.wait_calls += 1
        if self.wait_calls == 1:
            raise asyncio.TimeoutError
        self.returncode = 0
        return 0


def _attach(transport, proc, reader=None):
    transport._proc = proc
    transport._reader_task = reader


class FakeHttpResponse:
    def __init__(self, status_code=200, text=""):
        self.status_code = status_code
        self.text = text


class FakeHttpClient:
    def __init__(self, results):
        self.results = list(results)
        self.posts = []
        self.closed = False

    async def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append({"url": url, "json": json, "headers": dict(headers or {}), "timeout": timeout})
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self):
        self.closed = True


def _http(monkeypatch, results, headers=None):
    client = FakeHttpClient(results)
    monkeypatch.setattr("danyapi.mcp.transport.httpx.AsyncClient", lambda *args, **kwargs: client)
    return client, HttpTransport("https://mcp.example.com/mcp", headers=headers)


class ServerTransport:
    def __init__(self, tools, call_result=None):
        self.tools = tools
        self.call_result = call_result
        self.calls = []
        self.close_error: Exception | None = None

    async def start(self):
        self.calls.append(("start",))

    async def request(self, method, params=None, timeout=None):
        self.calls.append((method, timeout))
        if method == "tools/list":
            return {"tools": self.tools}
        return self.call_result

    async def notify(self, method, params=None):
        self.calls.append((method,))

    async def close(self):
        self.calls.append(("close",))
        if self.close_error is not None:
            raise self.close_error


def test_mcp_tool_openai_schema_adds_object_type():
    tool = McpTool("t", description="desc", input_schema={"properties": {"a": {"type": "string"}}})
    schema = tool.openai_schema()
    assert schema["function"]["description"] == "desc"
    assert schema["function"]["parameters"]["type"] == "object"
    assert schema["function"]["parameters"]["properties"] == {"a": {"type": "string"}}


def test_stdio_transport_command_errors():
    with pytest.raises(McpError, match="not parseable"):
        StdioTransport('python -c "unclosed')
    with pytest.raises(McpError, match="is empty"):
        StdioTransport("   ")


@pytest.mark.asyncio
async def test_stdio_request_before_start_raises():
    with pytest.raises(McpError, match="not started"):
        await StdioTransport("fake").request("tools/list")


@pytest.mark.asyncio
async def test_mcp_transport_abstract_methods_raise():
    transport = cast(Any, None)
    for name, args in (("start", ()), ("request", ("x",)), ("notify", ("x",)), ("close", ())):
        with pytest.raises(NotImplementedError):
            await getattr(McpTransport, name)(transport, *args)


def test_stdio_message_env_merges(monkeypatch):
    monkeypatch.setenv("DANYAPI_MCP_COV_ENV", "base")
    transport = StdioTransport("fake", env={"DANYAPI_MCP_COV_ENV": "extra"})
    assert transport._message_env()["DANYAPI_MCP_COV_ENV"] == "extra"


@pytest.mark.asyncio
async def test_stdio_start_failure(monkeypatch):
    async def fake_exec(*argv, **kwargs):
        raise OSError("boom")

    monkeypatch.setattr("danyapi.mcp.transport.asyncio.create_subprocess_exec", fake_exec)
    transport = StdioTransport("fake")
    with pytest.raises(McpError, match="failed to start"):
        await transport.start()


@pytest.mark.asyncio
async def test_stdio_start_and_request_roundtrip(monkeypatch):
    proc = FakeProc(stdin=FakeStdin(), stdout=FakeStdout([b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n']))
    captured = {}

    async def fake_exec(*argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return proc

    monkeypatch.setattr("danyapi.mcp.transport.asyncio.create_subprocess_exec", fake_exec)
    transport = StdioTransport("fake --flag", env={"EXTRA": "1"}, cwd="C:/tmp")
    await transport.start()
    assert transport.alive() is True
    assert await transport.request("tools/list", {"a": 1}) == {"ok": True}
    await transport.close()
    assert captured["argv"] == ("fake", "--flag")
    assert captured["kwargs"]["env"]["EXTRA"] == "1"
    assert captured["kwargs"]["cwd"] == "C:/tmp"
    assert b'"method":"tools/list"' in proc.stdin.data
    assert b'"params":{"a":1}' in proc.stdin.data
    assert proc.stdin.closed is True
    assert transport.alive() is False


@pytest.mark.asyncio
async def test_stdio_request_propagates_server_error(monkeypatch):
    proc = FakeProc(stdin=FakeStdin(), stdout=FakeStdout([b'{"jsonrpc":"2.0","id":1,"error":{"message":"bad tool"}}\n']))

    async def fake_exec(*argv, **kwargs):
        return proc

    monkeypatch.setattr("danyapi.mcp.transport.asyncio.create_subprocess_exec", fake_exec)
    transport = StdioTransport("fake")
    await transport.start()
    with pytest.raises(McpError, match="bad tool"):
        await transport.request("tools/call", {"name": "x"})
    await transport.close()


@pytest.mark.asyncio
async def test_stdio_request_times_out(monkeypatch):
    monkeypatch.setattr(transport_module, "CALL_TIMEOUT_SEC", 0.01)
    transport = StdioTransport("fake")
    _attach(transport, FakeProc(stdin=FakeStdin(), stdout=FakeStdout([])))
    with pytest.raises(McpError, match="timed out"):
        await transport.request("tools/list")
    assert transport._pending == {}


@pytest.mark.asyncio
async def test_stdio_notify_paths():
    transport = StdioTransport("fake")
    await transport.notify("notifications/initialized")
    _attach(transport, FakeProc(stdin=None, stdout=None))
    await transport.notify("notifications/initialized")
    proc = FakeProc(stdin=FakeStdin(), stdout=FakeStdout([]))
    _attach(transport, proc)
    await transport.notify("notifications/initialized", {"a": 1})
    assert b'"method":"notifications/initialized"' in proc.stdin.data
    assert b'"params":{"a":1}' in proc.stdin.data
    proc.stdin.fail = True
    await transport.notify("notifications/initialized")


@pytest.mark.asyncio
async def test_stdio_read_loop_returns_without_stdout():
    transport = StdioTransport("fake")
    await transport._read_loop()
    _attach(transport, FakeProc(stdin=FakeStdin(), stdout=None))
    await transport._read_loop()


@pytest.mark.asyncio
async def test_stdio_read_loop_stops_on_read_error():
    transport = StdioTransport("fake")
    _attach(transport, FakeProc(stdin=FakeStdin(), stdout=FakeStdout([OSError("broken")])))
    await transport._read_loop()


@pytest.mark.asyncio
async def test_stdio_read_loop_skips_junk_and_unknown_ids():
    lines = [b"\n", b"garbage\n", b"[1, 2]\n", b'{"id": true, "result": 1}\n', b'{"id": "x", "result": 1}\n', b'{"id": 5, "result": 1}\n']
    transport = StdioTransport("fake")
    _attach(transport, FakeProc(stdin=FakeStdin(), stdout=FakeStdout(lines)))
    await transport._read_loop()
    assert transport._pending == {}


@pytest.mark.asyncio
async def test_stdio_read_loop_resolves_and_fails_futures():
    loop = asyncio.get_running_loop()
    finished = loop.create_future()
    finished.set_result("done")
    ok = loop.create_future()
    bad = loop.create_future()
    lines = [b'{"id": 1, "result": "ignored"}\n', b'{"id": 2, "result": {"a": 1}}\n', b'{"id": 3, "error": "plain"}\n']
    transport = StdioTransport("fake")
    _attach(transport, FakeProc(stdin=FakeStdin(), stdout=FakeStdout(lines)))
    transport._pending = {1: finished, 2: ok, 3: bad}
    await transport._read_loop()
    assert await ok == {"a": 1}
    with pytest.raises(McpError, match="plain"):
        await bad


@pytest.mark.asyncio
async def test_stdio_close_sets_pending_errors_and_is_idempotent():
    transport = StdioTransport("fake")
    proc = FakeProc(stdin=FakeStdin(), stdout=FakeStdout([]))
    _attach(transport, proc)
    transport._reader_task = asyncio.create_task(transport._read_loop())
    future = asyncio.get_running_loop().create_future()
    transport._pending[9] = future
    await transport.close()
    assert proc.stdin.closed is True
    assert future.done() is True
    with pytest.raises(McpError, match="closed"):
        future.result()
    assert transport.alive() is False
    await transport.close()


@pytest.mark.asyncio
async def test_stdio_close_ignores_stdin_close_error():
    transport = StdioTransport("fake")
    proc = FakeProc(stdin=FakeStdin(close_fail=True), stdout=None)
    _attach(transport, proc)
    await transport.close()
    assert proc.wait_calls == 1
    assert proc.killed is False


@pytest.mark.asyncio
async def test_stdio_close_kills_proc_on_wait_timeout():
    transport = StdioTransport("fake")
    proc = HangingProc(stdin=FakeStdin(), stdout=None)
    _attach(transport, proc)
    await transport.close()
    assert proc.killed is True
    assert proc.wait_calls == 2


def test_stdio_alive_without_proc():
    assert StdioTransport("fake").alive() is False


@pytest.mark.asyncio
async def test_http_transport_request_notify_close(monkeypatch):
    results = [FakeHttpResponse(200, '{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'), FakeHttpResponse(200, "{}")]
    client, transport = _http(monkeypatch, results, headers={"X-Extra": "1"})
    assert await transport.request("tools/list", {"a": 1}) == {"ok": True}
    await transport.notify("notifications/initialized", {"a": 1})
    await transport.close()
    assert client.posts[0]["headers"]["X-Extra"] == "1"
    assert client.posts[0]["json"]["method"] == "tools/list"
    assert client.posts[1]["json"]["method"] == "notifications/initialized"
    assert client.closed is True


@pytest.mark.asyncio
async def test_http_transport_start_with_session(monkeypatch):
    results = [FakeHttpResponse(200, '{"jsonrpc":"2.0","id":1,"result":{"session":"sess-1"}}'), FakeHttpResponse(200, "{}")]
    client, transport = _http(monkeypatch, results)
    await transport.start()
    assert client.posts[0]["json"]["method"] == "initialize"
    assert client.posts[0]["json"]["params"]["protocolVersion"]
    assert client.posts[1]["headers"]["Mcp-Session-Id"] == "sess-1"


@pytest.mark.asyncio
async def test_http_transport_request_status_error(monkeypatch):
    _, transport = _http(monkeypatch, [FakeHttpResponse(500, "boom")])
    with pytest.raises(McpError, match="answered 500"):
        await transport.request("tools/list")


@pytest.mark.asyncio
async def test_http_transport_request_network_error(monkeypatch):
    _, transport = _http(monkeypatch, [httpx.ConnectError("down")])
    with pytest.raises(McpError, match="http request failed"):
        await transport.request("tools/list")


@pytest.mark.asyncio
async def test_http_transport_notify_swallows_network_error(monkeypatch):
    client, transport = _http(monkeypatch, [httpx.ConnectError("down")])
    await transport.notify("notifications/initialized")
    assert len(client.posts) == 1


def test_parse_http_payload_invalid_json():
    with pytest.raises(McpError, match="invalid JSON"):
        _parse_http_payload("{broken")


def test_parse_http_payload_empty_and_error():
    with pytest.raises(McpError, match="empty body"):
        _parse_http_payload("   ")
    with pytest.raises(McpError, match="nope"):
        _parse_http_payload('{"jsonrpc":"2.0","id":1,"error":{"message":"nope"}}')


def test_parse_http_payload_ignores_bad_sse_lines():
    text = 'event: message\ndata:\ndata: [DONE]\ndata: not-json\ndata: {"x": 1}\n'
    with pytest.raises(McpError, match="no JSON-RPC result"):
        _parse_http_payload(text)


def test_parse_http_payload_sse_result():
    assert _parse_http_payload('data: {"jsonrpc": "2.0", "id": 1, "result": {"content": []}}\n') == {"content": []}


def test_parse_tools_handles_shapes():
    assert _parse_tools(None) == []
    assert _parse_tools({"tools": "junk"}) == []
    raw = ["junk", {"name": ""}, {"name": "ok", "description": "d", "inputSchema": {"type": "object"}}]
    assert _parse_tools({"tools": raw}) == [McpTool("ok", "d", {"type": "object"})]


def test_error_text_variants():
    assert _error_text({"message": "m"}) == "m"
    assert _error_text({"message": ""}) == "mcp server error"
    assert _error_text("boom") == "boom"
    assert _error_text("") == "mcp server error"
    assert _error_text(12) == "mcp server error"


def test_render_result_skips_non_dict_items():
    result = {"content": [1, "x", {"type": "text", "text": "ok"}]}
    assert _render_result(result) == "ok"


def test_render_result_reads_resource_content():
    result = {"content": [{"type": "resource", "resource": {"text": "res"}}, {"type": "resource", "resource": {}}]}
    assert _render_result(result) == "res"
    assert _render_result({"structuredContent": {"a": 1}}) == '{"a": 1}'


def test_render_result_falls_back_for_circular_data():
    value: list[Any] = []
    value.append(value)
    assert _render_result(value) == str(value)


@pytest.mark.asyncio
async def test_mcp_server_start_http_transport():
    transport = ServerTransport([{"name": "fetch", "description": "d", "inputSchema": {"type": "object"}}])
    server = McpServer("remote", transport)
    await server.start()
    assert server.server_label == "mcp:remote"
    assert [tool.name for tool in server.tools] == ["fetch"]
    assert transport.calls == [("start",), ("tools/list", STARTUP_TIMEOUT_SEC)]


@pytest.mark.asyncio
async def test_mcp_server_start_stdio_initializes(monkeypatch):
    transport = StdioTransport("fake")
    recorded: list[Any] = []

    async def fake_start():
        recorded.append("start")

    async def fake_request(method, params=None, timeout=None):
        recorded.append((method, timeout))
        if method == "initialize":
            return {}
        return {"tools": [{"name": "fetch"}]}

    async def fake_notify(method, params=None):
        recorded.append(method)

    monkeypatch.setattr(transport, "start", fake_start)
    monkeypatch.setattr(transport, "request", fake_request)
    monkeypatch.setattr(transport, "notify", fake_notify)
    server = McpServer("local", transport)
    await server.start()
    expected = ["start", ("initialize", STARTUP_TIMEOUT_SEC), "notifications/initialized", ("tools/list", STARTUP_TIMEOUT_SEC)]
    assert recorded == expected
    assert server.tools[0].name == "fetch"


@pytest.mark.asyncio
async def test_mcp_server_start_without_tools_raises():
    server = McpServer("empty", ServerTransport([]))
    with pytest.raises(McpError, match="exposes no tools"):
        await server.start()


@pytest.mark.asyncio
async def test_mcp_server_call_renders_text():
    transport = ServerTransport([], call_result={"content": [{"type": "text", "text": "hi"}]})
    server = McpServer("remote", transport)
    assert await server.call("fetch", {"url": "u"}) == "hi"
    assert transport.calls == [("tools/call", None)]


@pytest.mark.asyncio
async def test_mcp_server_close_swallows_transport_error():
    transport = ServerTransport([])
    transport.close_error = RuntimeError("down")
    server = McpServer("remote", transport)
    await server.close()
    assert transport.calls == [("close",)]


@pytest.mark.asyncio
async def test_builtin_search_lifecycle_and_label():
    server = BuiltinSearchServer()
    assert server.server_label == "builtin:search"
    assert await server.start() is None
    assert await server.close() is None


@pytest.mark.asyncio
async def test_duckduckgo_search_blank_query_returns_empty():
    assert await duckduckgo_search("   ") == []


@pytest.mark.asyncio
async def test_duckduckgo_search_raises_on_error_status(monkeypatch):
    class FakeResp:
        status_code = 503
        text = ""

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            return FakeResp()

    monkeypatch.setattr("danyapi.mcp.registry.httpx.AsyncClient", FakeClient)
    with pytest.raises(McpError, match="duckduckgo answered 503"):
        await duckduckgo_search("q")


@pytest.mark.asyncio
async def test_registry_servers_property_returns_copy():
    registry = McpRegistry()
    assert registry.servers == []
    server = BuiltinSearchServer()
    assert await registry.add(server) is True
    assert registry.servers == [server]
    snapshot = registry.servers
    snapshot.clear()
    assert registry.enabled() is True


class LoopRegistry:
    def __init__(self):
        self.iterations = 4
        self.calls: list[Any] = []

    def enabled(self):
        return True

    def all_tools(self):
        return [(self, McpTool(name="echo", input_schema={"type": "object"}))]

    def resolve(self, name):
        if name in ("echo", "boom"):
            return self, McpTool(name=name)
        return None

    async def call(self, server, tool, arguments):
        self.calls.append(arguments)
        if tool.name == "boom":
            raise RuntimeError("exploded")
        return "ok"


@pytest.fixture
def loop_registry(monkeypatch):
    fake = LoopRegistry()
    monkeypatch.setattr(mcpagent, "_registry", lambda: fake)
    monkeypatch.setattr(mcpagent, "registry_iterations", lambda: fake.iterations)
    return fake


def _request(messages=None, stream=False, mcp=None):
    return ChatCompletionRequest(model="m", messages=messages or [{"role": "user", "content": "hi"}], stream=stream, mcp=mcp)


def test_mcp_enabled_flag_overrides_registry(monkeypatch):
    monkeypatch.setattr(mcpagent, "_registry", lambda: None)
    assert mcpagent.mcp_enabled(_request()) is False
    assert mcpagent.mcp_enabled(_request(mcp=True)) is True
    assert mcpagent.mcp_enabled(_request(mcp=False)) is False


def test_mcp_tools_openai_empty_without_registry(monkeypatch):
    monkeypatch.setattr(mcpagent, "_registry", lambda: None)
    assert mcpagent.mcp_tools_openai() == []


def test_registry_iterations_reads_settings(monkeypatch):
    monkeypatch.setattr(mcpagent.settings, "mcp_iterations", 5)
    assert mcpagent.registry_iterations() == 5


def test_registry_reads_app_state(monkeypatch):
    from danyapi.api import state

    monkeypatch.setattr(state.app.state, "mcp_registry", "junk", raising=False)
    assert mcpagent._registry() is None
    registry = McpRegistry()
    monkeypatch.setattr(state.app.state, "mcp_registry", registry, raising=False)
    assert mcpagent._registry() is registry


@pytest.mark.asyncio
async def test_execute_tool_calls_argument_shapes():
    registry = LoopRegistry()
    calls = [
        {"id": "1", "function": {"name": "echo", "arguments": "{not json"}},
        {"id": "2", "function": {"name": "echo", "arguments": {"a": 1}}},
        {"id": "3", "function": {"name": "echo", "arguments": 7}},
        {"id": "4", "function": {"name": "ghost", "arguments": "{}"}},
        {"id": "5", "function": {"name": "boom", "arguments": "{}"}},
    ]
    messages = await mcpagent._execute_tool_calls(cast(Any, registry), calls)
    assert registry.calls == [{}, {"a": 1}, {}, {}]
    assert [message["tool_call_id"] for message in messages] == ["1", "2", "3", "4", "5"]
    assert all(message["role"] == "tool" for message in messages)
    assert messages[3]["content"] == "error: tool ghost is not available"
    assert messages[4]["content"] == "error: RuntimeError: exploded"


def test_extract_tool_calls_skips_invalid_entries():
    calls = mcpagent._extract_tool_calls({"tool_calls": [1, "x", {"function": {"name": ""}}, {"function": {"name": "ok"}}]})
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "ok"


def test_clean_message_strips_content_and_reasoning():
    message = {"content": "  hello  ", "reasoning_content": "  think  "}
    cleaned = mcpagent._clean_message(message)
    assert cleaned is message
    assert cleaned["content"] == strip_dsml("  hello  ")
    assert cleaned["reasoning_content"] == strip_dsml("  think  ")


def test_assistant_history_entry_keeps_tool_calls_and_reasoning():
    source = {"content": "", "tool_calls": [{"id": "1", "function": {"name": "echo", "arguments": "{}"}}], "reasoning_content": "why"}
    entry = mcpagent._assistant_history_entry(source)
    assert entry["role"] == "assistant"
    assert entry["tool_calls"][0]["id"] == "1"
    assert entry["reasoning_content"] == "why"


def test_provider_finish_reason_variants():
    assert mcpagent._provider_finish_reason({"choices": [{"finish_reason": "length"}]}) == "length"
    assert mcpagent._provider_finish_reason({"choices": []}) == "stop"
    assert mcpagent._provider_finish_reason("nope") == "stop"


def test_provider_message_variants():
    result = {"choices": [{"message": {"role": "assistant", "content": "x"}}]}
    assert mcpagent._provider_message(result)["content"] == "x"
    assert mcpagent._provider_message("nope") == {"role": "assistant", "content": ""}


def test_provider_usage_variants():
    assert mcpagent._provider_usage({"usage": {"total_tokens": 1}}) == {"total_tokens": 1}
    assert mcpagent._provider_usage(None) == {}


def test_merge_usage_details_and_zero_totals():
    details = {"prompt_tokens_details": {"cached_tokens": 2}, "completion_tokens_details": {"reasoning_tokens": 3}}
    total = mcpagent._merge_usage({}, details)
    assert total["prompt_tokens_details"] == {"cached_tokens": 2}
    assert total["completion_tokens_details"] == {"reasoning_tokens": 3}
    assert total["total_tokens"] == 0
    scalars = mcpagent._merge_usage({}, {"prompt_tokens": 2, "completion_tokens": 3})
    assert scalars["total_tokens"] == 5
    assert mcpagent._merge_usage({}, {}) == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_final_response_variants():
    assert mcpagent._final_response({"id": "x"}, {"total_tokens": 4}) == {"id": "x", "usage": {"total_tokens": 4}}
    assert mcpagent._final_response("raw", {}) == "raw"


@pytest.mark.asyncio
async def test_iteration_limit_zero_uses_defaults(loop_registry):
    loop_registry.iterations = 0

    async def dispatch(req):
        raise AssertionError("dispatch must not be called")

    result = await mcpagent.run_mcp_chat(_request(), dispatch)
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["choices"][0]["message"]["content"] == "[mcp iteration limit of 0 reached, answer with what you have]"
    assert result["id"].startswith("chatcmpl-")
    assert isinstance(result["created"], int)
    assert result["session_id"] is None


@pytest.mark.asyncio
async def test_iteration_limit_keeps_non_string_content(loop_registry):
    loop_registry.iterations = 1

    async def dispatch(req):
        message = {"role": "assistant", "content": {"a": 1}, "tool_calls": [{"id": "1", "function": {"name": "echo", "arguments": "{}"}}]}
        return {"id": "chatcmpl-7", "created": 7, "session_id": "s-7", "choices": [{"message": message, "finish_reason": "tool_calls"}]}

    result = await mcpagent.run_mcp_chat(_request(), dispatch)
    assert result["choices"][0]["message"]["content"] == {"a": 1}
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    assert result["id"] == "chatcmpl-7"
    assert result["created"] == 7
    assert result["session_id"] == "s-7"


@pytest.mark.asyncio
async def test_run_mcp_chat_rejects_unconfigured_and_streaming(loop_registry, monkeypatch):
    with pytest.raises(HTTPException) as streaming:
        await mcpagent.run_mcp_chat(_request(stream=True), None)
    assert streaming.value.status_code == 400
    monkeypatch.setattr(mcpagent, "_registry", lambda: None)
    with pytest.raises(HTTPException) as missing:
        await mcpagent.run_mcp_chat(_request(), None)
    assert missing.value.status_code == 503


@pytest.mark.asyncio
async def test_run_mcp_chat_returns_plain_answer(loop_registry):
    async def dispatch(req):
        message = {"role": "assistant", "content": "plain"}
        return {"id": "chatcmpl-9", "created": 5, "session_id": "s-9", "usage": {"total_tokens": 2}, "choices": [{"message": message, "finish_reason": "stop"}]}

    result = await mcpagent.run_mcp_chat(_request(), dispatch)
    assert result["choices"][0]["message"]["content"] == "plain"
    assert result["id"] == "chatcmpl-9"
    assert result["created"] == 5
    assert result["session_id"] == "s-9"
