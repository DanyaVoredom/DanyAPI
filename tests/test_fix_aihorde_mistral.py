import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

import danyapi.api.chats as chats_mod
from danyapi.aihorde import api as aihorde_api
from danyapi.aihorde.client import AIHordeClient, AIHordeError
from danyapi.api.schemas import ChatCompletionRequest, ChatMessage
from danyapi.mistral import api as mistral_api
from danyapi.mistral.client import MistralAuthError, MistralChatError, MistralEvent, parse_line
from danyapi.tools import ToolCall

TOOL_MARKUP = '<tool-call name="get_weather" arguments="{&quot;city&quot;:&quot;Paris&quot;}"></tool-call>'
TOOL_MARKUP_HEAD = '<tool-call name="get_weather" arguments="{&quot;ci'
TOOL_MARKUP_TAIL = 'ty&quot;:&quot;Paris&quot;}"></tool-call>'

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "weather lookup",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]

_WEATHER_ONLY = {"get_weather": {"city": "string"}}


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    async def _instant(attempt: int) -> None:
        return None

    monkeypatch.setattr(aihorde_api, "_sleep_backoff", _instant)
    monkeypatch.setattr(mistral_api, "_sleep_backoff", _instant)
    monkeypatch.setattr(mistral_api.settings, "acquire_timeout", None)


def _msg(role, content):
    return SimpleNamespace(role=role, content=content)


def _event(delta="", finish=None):
    event = MistralEvent()
    event.delta = delta
    event.finish = finish
    return event


def _horde_client(handler):
    client = AIHordeClient()
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def _horde_router(submit_response, status_response):
    def handler(request):
        if request.url.path.endswith("/async"):
            return submit_response
        return status_response

    return handler


class _HordeAccount:
    def __init__(self, client):
        self.client = client
        self.sem = asyncio.Semaphore(1)
        self.broken = False

    def mark_broken(self):
        self.broken = True


class _RaisingGenerate:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    async def generate(self, prompt, model, **kwargs):
        self.calls += 1
        raise self.error


class _CapturingGenerate:
    def __init__(self):
        self.calls = []

    async def generate(self, prompt, model, **kwargs):
        self.calls.append(kwargs)
        return "ok"


async def test_aihorde_submit_non_json_is_an_error():
    client = _horde_client(lambda request: httpx.Response(200, text="<html>portal</html>"))
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 502
    assert "non-JSON" in excinfo.value.message


async def test_aihorde_submit_list_payload_is_an_error():
    client = _horde_client(lambda request: httpx.Response(202, json=["queued"]))
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 502
    assert "unexpected shape" in excinfo.value.message


async def test_aihorde_status_list_payload_is_an_error():
    handler = _horde_router(httpx.Response(202, json={"id": "t1"}), httpx.Response(200, json=["nope"]))
    client = _horde_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 502
    assert "status payload" in excinfo.value.message


async def test_aihorde_generation_item_not_a_dict_is_an_error():
    handler = _horde_router(httpx.Response(202, json={"id": "t1"}), httpx.Response(200, json={"done": True, "generations": ["plain string"]}))
    client = _horde_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 502
    assert "generation payload" in excinfo.value.message


async def test_aihorde_null_generation_text_is_an_error():
    handler = _horde_router(httpx.Response(202, json={"id": "t1"}), httpx.Response(200, json={"done": True, "generations": [{"text": None}]}))
    client = _horde_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 502
    assert "no text" in excinfo.value.message


async def test_aihorde_api_maps_a_malformed_submit_to_502():
    client = _horde_client(lambda request: httpx.Response(200, text="<html>portal</html>"))
    account = SimpleNamespace(client=client, sem=asyncio.Semaphore(1))
    try:
        with pytest.raises(HTTPException) as excinfo:
            await aihorde_api.collect_non_stream(account, [_msg("user", "hi")])
    finally:
        await client.aclose()
    assert excinfo.value.status_code == 502
    assert "aihorde error" in excinfo.value.detail


async def test_aihorde_auth_error_marks_the_account_broken():
    client = _RaisingGenerate(AIHordeError(401, "bad key"))
    account = _HordeAccount(client)
    with pytest.raises(HTTPException) as excinfo:
        await aihorde_api.collect_non_stream(account, [_msg("user", "hi")])
    assert excinfo.value.status_code == 401
    assert account.broken is True
    assert client.calls == 1


async def test_aihorde_collect_forwards_temperature():
    client = _CapturingGenerate()
    account = SimpleNamespace(client=client, sem=asyncio.Semaphore(1))
    result = await aihorde_api.collect_non_stream(account, [_msg("user", "hi")], temperature=1.3)
    assert result["choices"][0]["message"]["content"] == "ok"
    assert client.calls[0]["temperature"] == 1.3


async def test_aihorde_stream_forwards_temperature():
    client = _CapturingGenerate()
    account = SimpleNamespace(client=client, sem=asyncio.Semaphore(1))
    lines = [line async for line in aihorde_api.stream_openai(account, [_msg("user", "hi")], temperature=0.2)]
    assert lines[-1] == aihorde_api.DONE_LINE
    assert client.calls[0]["temperature"] == 0.2


class _ChatStream:
    def __init__(self, script):
        self.script = script

    async def __aenter__(self):
        async def gen():
            for item in self.script:
                if isinstance(item, BaseException):
                    raise item
                yield item

        return gen()

    async def __aexit__(self, *exc_info):
        return False


class _ScriptedChatClient:
    def __init__(self, scripts, relogin_result=False, relogin_error=None):
        self.scripts = list(scripts)
        self.prompts = []
        self.relogin_calls = 0
        self.relogin_result = relogin_result
        self.relogin_error = relogin_error

    def chat(self, prompt):
        self.prompts.append(prompt)
        return _ChatStream(self.scripts.pop(0))

    async def relogin(self):
        self.relogin_calls += 1
        if self.relogin_error is not None:
            raise self.relogin_error
        return self.relogin_result


class _CountingChatClient:
    def __init__(self, deltas):
        self.deltas = deltas
        self.pulled = 0

    def chat(self, prompt):
        outer = self

        class _Stream:
            async def __aenter__(self):
                async def gen():
                    for text in outer.deltas:
                        outer.pulled += 1
                        yield _event(text)
                    outer.pulled += 1
                    yield _event(finish="stop")

                return gen()

            async def __aexit__(self, *exc_info):
                return False

        return _Stream()


class _MistralAccount:
    def __init__(self, client):
        self.client = client
        self.sem = asyncio.Semaphore(1)
        self.broken = False

    def mark_broken(self):
        self.broken = True


def _payloads(lines):
    out = []
    for line in lines:
        if line.startswith("data: ") and line != mistral_api.DONE_LINE:
            out.append(json.loads(line[len("data: ") :]))
    return out


def _content(lines):
    return "".join(payload["choices"][0]["delta"].get("content") or "" for payload in _payloads(lines))


def test_mistral_parse_line_joins_content_chunk_texts():
    line = "15:" + json.dumps(
        {
            "json": {
                "type": "message",
                "patches": [
                    {"op": "replace", "path": "/contentChunks", "value": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]},
                ],
            }
        }
    )
    state = {}
    event = parse_line(line, state)
    assert event.delta == "Hello world"
    assert state["chunks"] == ["Hello world"]


async def test_mistral_auth_error_maps_to_401_and_marks_broken():
    client = _ScriptedChatClient([[MistralAuthError("bad creds")]])
    account = _MistralAccount(client)
    with pytest.raises(HTTPException) as excinfo:
        await mistral_api.collect_non_stream(account, [_msg("user", "hi")])
    assert excinfo.value.status_code == 401
    assert "mistral auth error" in excinfo.value.detail
    assert account.broken is True


async def test_mistral_relogin_transport_error_maps_to_502():
    client = _ScriptedChatClient([[MistralChatError(401, "expired", auth=True)]], relogin_error=httpx.ConnectError("down"))
    account = _MistralAccount(client)
    with pytest.raises(HTTPException) as excinfo:
        await mistral_api.collect_non_stream(account, [_msg("user", "hi")])
    assert excinfo.value.status_code == 502
    assert "mistral transport error" in excinfo.value.detail
    assert client.relogin_calls == 1


async def test_mistral_unrecovered_auth_error_marks_broken():
    client = _ScriptedChatClient([[MistralChatError(401, "expired", auth=True)]], relogin_result=False)
    account = _MistralAccount(client)
    with pytest.raises(HTTPException) as excinfo:
        await mistral_api.collect_non_stream(account, [_msg("user", "hi")])
    assert excinfo.value.status_code == 401
    assert account.broken is True
    assert client.relogin_calls == 1


async def test_mistral_successful_relogin_keeps_the_account_healthy():
    scripts = [[MistralChatError(401, "expired", auth=True)], [_event("back"), _event(finish="stop")]]
    client = _ScriptedChatClient(scripts, relogin_result=True)
    account = _MistralAccount(client)
    result = await mistral_api.collect_non_stream(account, [_msg("user", "hi")])
    assert result["choices"][0]["message"]["content"] == "back"
    assert account.broken is False


def test_mistral_unwrap_call_arguments_keeps_schema_named_arguments():
    call = ToolCall("call_1", "echo", '{"arguments": "hello"}')
    assert mistral_api._unwrap_call_arguments(call, {"echo": {"arguments": "string"}}) is call


def test_mistral_unwrap_call_arguments_unwraps_a_json_string_alias():
    call = ToolCall("call_1", "get_weather", '{"arguments": "{\\"city\\": \\"Paris\\"}"}')
    unwrapped = mistral_api._unwrap_call_arguments(call, _WEATHER_ONLY)
    assert json.loads(unwrapped.arguments) == {"city": "Paris"}


async def test_mistral_collect_parses_tool_call_markup():
    client = _ScriptedChatClient([[_event(TOOL_MARKUP), _event(finish="stop")]])
    account = _MistralAccount(client)
    result = await mistral_api.collect_non_stream(account, [_msg("user", "weather in paris?")], tools=TOOLS)
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == ""
    assert "<tool-call" not in choice["message"]["content"]
    calls = choice["message"]["tool_calls"]
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}


async def test_mistral_collect_keeps_markup_when_no_tools_were_requested():
    client = _ScriptedChatClient([[_event(TOOL_MARKUP), _event(finish="stop")]])
    account = _MistralAccount(client)
    result = await mistral_api.collect_non_stream(account, [_msg("user", "hi")])
    assert result["choices"][0]["finish_reason"] == "stop"
    assert "tool-call" in result["choices"][0]["message"]["content"]


async def test_mistral_stream_emits_tool_call_deltas_without_markup():
    client = _ScriptedChatClient([[_event(TOOL_MARKUP_HEAD), _event(TOOL_MARKUP_TAIL), _event(finish="stop")]])
    account = _MistralAccount(client)
    lines = [line async for line in mistral_api.stream_openai(account, [_msg("user", "hi")], tools=TOOLS)]
    payloads = _payloads(lines)
    assert "tool-call" not in _content(lines)
    names = [
        call["function"].get("name")
        for payload in payloads
        for call in (payload["choices"][0]["delta"].get("tool_calls") or [])
        if call["function"].get("name")
    ]
    assert names == ["get_weather"]
    arguments = "".join(call["function"]["arguments"] or "" for payload in payloads for call in (payload["choices"][0]["delta"].get("tool_calls") or []))
    assert json.loads(arguments) == {"city": "Paris"}
    assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert lines[-1] == mistral_api.DONE_LINE


async def test_mistral_stream_stops_pulling_upstream_when_budget_is_done():
    client = _CountingChatClient([f"w{index} " for index in range(200)])
    account = _MistralAccount(client)
    lines = [line async for line in mistral_api.stream_openai(account, [_msg("user", "hi")], max_tokens=1)]
    payloads = _payloads(lines)
    assert _content(lines) == "w0 w1 "
    assert payloads[-1]["choices"][0]["finish_reason"] == "length"
    assert client.pulled < 200


class _Sessions:
    def can_reuse(self, session_id, **kwargs):
        return False

    def get(self, session_id):
        return None


class _RouteAccount:
    def __init__(self):
        self.sem = asyncio.Semaphore(1)
        self.sessions = _Sessions()
        self.label = "acct#0"
        self.client = SimpleNamespace()


class _Pool:
    def __init__(self, sid=None):
        self.sid = sid
        self.account = _RouteAccount()
        self.accounts = [self.account]

    async def acquire(self, session_id=None, timeout=None):
        return self.account, self.sid

    def resolve_context(self, sequence):
        return None


def _chat_request(**kwargs):
    return ChatCompletionRequest(model="m", messages=[ChatMessage(role="user", content="hi")], **kwargs)


async def test_aihorde_route_forwards_temperature(monkeypatch):
    captured = {}

    async def collect_non_stream(**kwargs):
        captured.update(kwargs)
        return {"id": "c1", "choices": []}

    monkeypatch.setattr(chats_mod.aihorde_api, "collect_non_stream", collect_non_stream)
    body = await chats_mod._chat_completions_aihorde(_chat_request(temperature=1.2), pool=_Pool())
    assert body == {"id": "c1", "choices": []}
    assert captured["temperature"] == 1.2


@pytest.mark.parametrize(("param", "value"), [("thinking", True), ("reasoning_effort", "high")])
async def test_aihorde_route_rejects_unplumbed_params(param, value):
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_aihorde(_chat_request(**{param: value}), pool=_Pool())
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == f"aihorde does not support the {param} parameter"


@pytest.mark.parametrize(
    ("param", "value"),
    [("temperature", 1.3), ("seed", 7), ("response_format", {"type": "json_object"}), ("thinking", True), ("reasoning_effort", "high")],
)
async def test_mistral_route_rejects_unplumbed_params(param, value):
    with pytest.raises(HTTPException) as excinfo:
        await chats_mod._chat_completions_mistral(_chat_request(**{param: value}), pool=_Pool())
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == f"mistral does not support the {param} parameter"
