import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

from danyapi.mistral import api as mistral_api
from danyapi.mistral.accounts import MistralChatAccount
from danyapi.mistral.client import MistralChatError, MistralEvent


def _event(delta="", finish=None):
    event = MistralEvent()
    event.delta = delta
    event.finish = finish
    return event


def _msg(role, content=None, **extra):
    return SimpleNamespace(role=role, content=content, **extra)


def _status_error(status):
    request = httpx.Request("POST", "https://chat.mistral.ai/api/chat")
    return httpx.HTTPStatusError("boom", request=request, response=httpx.Response(status, request=request))


class FakeChat:
    def __init__(self, script):
        self.script = script

    async def __aenter__(self):
        return self._events()

    async def __aexit__(self, *exc_info):
        return False

    async def _events(self):
        for item in self.script:
            if isinstance(item, BaseException):
                raise item
            yield item


class FakeClient:
    def __init__(self, scripts, relogin=True):
        self.scripts = list(scripts)
        self.prompts = []
        self.relogin_calls = 0
        self.relogin_ok = relogin

    def chat(self, prompt):
        self.prompts.append(prompt)
        return FakeChat(self.scripts.pop(0))

    async def relogin(self):
        self.relogin_calls += 1
        return self.relogin_ok


class FakeAccount:
    def __init__(self, scripts, relogin=True):
        self.index = 0
        self.client = FakeClient(scripts, relogin)
        self.sem = asyncio.Semaphore(1)
        self.broken = False
        self.broken_at = None


async def _collect(agen):
    return [item async for item in agen]


def _sse_payloads(lines):
    payloads = []
    for line in lines:
        if line.startswith("data: ") and line != mistral_api.DONE_LINE:
            payloads.append(json.loads(line[len("data: ") :]))
    return payloads


def _stream_content(lines):
    parts = []
    for payload in _sse_payloads(lines):
        parts.append(payload["choices"][0]["delta"].get("content") or "")
    return "".join(parts)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(mistral_api, "_retry_delay", lambda attempt: 0.0)
    monkeypatch.setattr(mistral_api.settings, "acquire_timeout", None)


def test_status_for_maps_error_kinds():
    assert mistral_api._status_for(MistralChatError(401, "x", auth=True)) == 401
    assert mistral_api._status_for(MistralChatError(429, "x", rate_limited=True)) == 429
    assert mistral_api._status_for(MistralChatError(503, "x")) == 502
    assert mistral_api._status_for(MistralChatError(404, "x")) == 400
    assert mistral_api._status_for(MistralChatError(200, "x")) == 502


def test_status_for_treats_a_non_int_code_as_502():
    error = MistralChatError(500, "x")
    cast(Any, error).code = "weird"
    assert mistral_api._status_for(error) == 502


def test_detail_for_rate_limit_and_plain_errors():
    limited = mistral_api._detail_for(MistralChatError(429, "cap reached", rate_limited=True))
    assert mistral_api.RATE_LIMIT_HINT in limited
    assert "cap reached" in limited
    assert mistral_api._detail_for(MistralChatError(500, "boom")) == "mistral error: boom"
    assert mistral_api._detail_for(MistralChatError(500, "")) == "mistral error: 500"


def test_http_error_builds_http_exception():
    error = mistral_api._http_error(MistralChatError(404, "gone"))
    assert error.status_code == 400
    assert error.detail == "mistral error: gone"


def test_text_of_reads_all_content_shapes():
    assert mistral_api._text_of("plain") == "plain"
    assert mistral_api._text_of(None) == ""
    assert mistral_api._text_of(7) == "7"
    content = [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}, {"type": "tool_use", "text": "x"}, {"type": "text", "text": 5}, "c", 5]
    assert mistral_api._text_of(content) == "abc"


def test_tool_specs_merges_tools_and_functions():
    tools = [
        {"type": "function", "function": {"name": "weather", "description": "w", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "bare"}},
        {"function": "nope"},
        "junk",
        {"type": "function", "function": {"description": "nameless"}},
    ]
    functions = [{"name": "weather", "description": "dup"}, {"name": "lookup", "parameters": {"type": "string"}}, {"description": "nameless"}, "junk"]
    specs = mistral_api._tool_specs(tools, functions)
    assert [spec["name"] for spec in specs] == ["weather", "bare", "lookup"]
    assert specs[0]["parameters"] == {"type": "object"}
    assert specs[1]["description"] == ""
    assert specs[1]["parameters"] == {}
    assert specs[2]["description"] == ""
    assert specs[2]["parameters"] == {"type": "string"}


def test_tool_calls_of_normalises_dict_and_object_messages():
    message = {
        "tool_calls": [
            {"id": "call_1", "function": {"name": "f", "arguments": '{"a":1}'}},
            {"function": {"name": "g", "arguments": {"b": 2}}},
            {"function": {"name": "h"}},
            {"function": {"arguments": "{}"}},
            {"id": "call_x"},
            "junk",
        ]
    }
    calls = mistral_api._tool_calls_of(message)
    assert calls[0] == {"id": "call_1", "name": "f", "arguments": '{"a":1}'}
    assert calls[1]["id"].startswith("call_")
    assert calls[1]["arguments"] == '{"b":2}'
    assert calls[2]["arguments"] == "{}"
    assert len(calls) == 3
    obj = SimpleNamespace(tool_calls=[{"function": {"name": "obj", "arguments": {"x": 1}}}])
    assert mistral_api._tool_calls_of(obj)[0]["name"] == "obj"
    assert mistral_api._tool_calls_of({"tool_calls": "nope"}) == []
    assert mistral_api._tool_calls_of(SimpleNamespace()) == []
    assert mistral_api._tool_calls_of(SimpleNamespace(tool_calls=["junk"])) == []


def test_tools_disabled_only_for_none_choice():
    assert mistral_api._tools_disabled("none") is True
    assert mistral_api._tools_disabled({"type": "none"}) is True
    assert mistral_api._tools_disabled("auto") is False
    assert mistral_api._tools_disabled({"function": {"name": "f"}}) is False
    assert mistral_api._tools_disabled(None) is False


def test_render_tools_renders_names_descriptions_and_schemas():
    assert mistral_api._render_tools([]) == ""
    text = mistral_api._render_tools(
        [
            {"name": "weather", "description": "does weather", "parameters": {"type": "object"}},
            {"name": "bare", "description": "", "parameters": {}},
        ]
    )
    assert "You can call these tools when they help." in text
    assert "- weather: does weather" in text
    assert 'arguments schema: {"type":"object"}' in text
    assert "- bare:" in text


def test_render_history_covers_every_role():
    messages = [
        _msg("system", "be terse"),
        _msg("developer", "   "),
        _msg("tool", "42", name="lookup"),
        _msg("function", "res"),
        _msg("assistant", "answer", tool_calls=[{"id": "c1", "function": {"name": "f", "arguments": '{"a":1}'}}]),
        _msg("assistant", None, tool_calls=[{"function": {"name": "g", "arguments": {}}}]),
        _msg("assistant", ""),
        _msg("user", ""),
        _msg("user", "hi"),
    ]
    prompt = mistral_api._render_history(messages, None, None, None)
    assert "Follow these instructions for the rest of the conversation:\nbe terse" in prompt
    assert "[tool result for lookup]\n42" in prompt
    assert "[tool result for tool]\nres" in prompt
    assert '<tool-call name="f" arguments="{"a":1}"></tool-call>' in prompt
    assert '<tool-call name="g"' in prompt
    assert "answer" in prompt
    assert prompt.endswith("<user>\nhi\n</user>")


def test_render_history_drops_unused_tools_and_defaults_to_hello():
    tools = [{"function": {"name": "f", "description": "d"}}]
    disabled = mistral_api._render_history([_msg("user", "hi")], tools, None, "none")
    assert "You can call these tools" not in disabled
    enabled = mistral_api._render_history([_msg("user", "hi")], tools, None, "auto")
    assert "You can call these tools" in enabled
    assert "- f: d" in enabled
    assert mistral_api._render_history([], None, None, None) == "<user>\nHello\n</user>"


def test_usage_for_counts_tokens():
    usage = mistral_api._usage_for("hello world", "hi")
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens_details"] == {"cached_tokens": 0}
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 0}


async def test_collect_non_stream_returns_openai_shape(monkeypatch):
    recorded = []
    monkeypatch.setattr(mistral_api, "record_usage_dict", lambda *args, **kwargs: recorded.append((args, kwargs)))
    account = FakeAccount([[_event("Hel"), _event("lo"), _event(finish="stop")]])
    result = await mistral_api.collect_non_stream(account, [_msg("user", "hi")], model="m", user="u1", session_id="s1")
    assert result["object"] == "chat.completion"
    assert result["model"] == "m"
    assert result["choices"][0]["message"] == {"role": "assistant", "content": "Hello"}
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["total_tokens"] > 0
    assert result["session_id"] == "s1"
    assert account.client.prompts[0].endswith("<user>\nhi\n</user>")
    assert recorded[0][0][0] == "mistral"
    assert recorded[0][0][1] == "m"
    assert recorded[0][1] == {"user": "u1", "session_id": "s1"}


async def test_collect_non_stream_reports_length_limit():
    account = FakeAccount([[_event("one two three four five six seven"), _event(finish="stop")]])
    result = await mistral_api.collect_non_stream(account, [_msg("user", "hi")], max_tokens=1)
    assert result["choices"][0]["message"]["content"] == "one two"
    assert result["choices"][0]["finish_reason"] == "length"


async def test_collect_non_stream_applies_stop():
    account = FakeAccount([[_event("keep this DROP tail"), _event(finish="stop")]])
    result = await mistral_api.collect_non_stream(account, [_msg("user", "hi")], stop=["DROP"])
    assert result["choices"][0]["message"]["content"] == "keep this "
    assert result["choices"][0]["finish_reason"] == "stop"


async def test_stream_openai_emits_content_finish_and_usage(monkeypatch):
    recorded = []
    monkeypatch.setattr(mistral_api, "record_usage_dict", lambda *args, **kwargs: recorded.append((args, kwargs)))
    account = FakeAccount([[_event("He"), _event("llo"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")], model="m", include_usage=True, user="u1", session_id="s1"))
    payloads = _sse_payloads(lines)
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert _stream_content(lines) == "Hello"
    assert payloads[-2]["choices"][0]["finish_reason"] == "stop"
    assert payloads[-1]["usage"]["total_tokens"] > 0
    assert lines[-1] == mistral_api.DONE_LINE
    assert recorded[0][1] == {"user": "u1", "session_id": "s1"}


async def test_stream_openai_emits_empty_delta_when_no_content():
    account = FakeAccount([[_event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    payloads = _sse_payloads(lines)
    assert payloads[-2]["choices"][0]["delta"] == {"content": ""}
    assert payloads[-2]["choices"][0]["finish_reason"] is None
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"


async def test_stream_openai_limits_output_to_max_tokens():
    account = FakeAccount([[_event("aaaa bbbb cccc dddd"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")], max_tokens=1))
    assert _stream_content(lines) == "aaaa"
    assert _sse_payloads(lines)[-1]["choices"][0]["finish_reason"] == "length"


async def test_stream_openai_truncates_at_the_stop_marker():
    account = FakeAccount([[_event("one<END>"), _event("two"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")], stop="<END>"))
    joined = "".join(lines)
    assert _stream_content(lines) == "one"
    assert "two" not in joined
    assert _sse_payloads(lines)[-1]["choices"][0]["finish_reason"] == "stop"


async def test_stream_openai_flushes_a_partial_stop_marker():
    account = FakeAccount([[_event("ab<HA"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")], stop="<HALT>"))
    assert _stream_content(lines) == "ab<HA"


async def test_stream_openai_drops_a_tail_that_matches_stop(monkeypatch):
    class _FlushingFilter:
        def feed(self, text):
            return text or ""

        def flush(self):
            return "DROP"

    monkeypatch.setattr(mistral_api, "DsmlFilter", _FlushingFilter)
    account = FakeAccount([[_event("hello"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")], stop="DROP"))
    joined = "".join(lines)
    assert _stream_content(lines) == "he"
    assert "DROP" not in joined
    assert "llo" not in joined


async def test_stream_openai_retries_a_retryable_transport_error():
    account = FakeAccount([[_status_error(503)], [_event("ok"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    assert _stream_content(lines) == "ok"
    assert len(account.client.prompts) == 2
    assert sum(1 for payload in _sse_payloads(lines) if payload["choices"][0]["delta"] == {"role": "assistant"}) == 1


async def test_stream_openai_maps_a_non_retryable_transport_error_to_sse():
    account = FakeAccount([[httpx.ConnectError("no route")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    joined = "".join(lines)
    assert "mistral transport error" in joined
    assert joined.rstrip().endswith("data: [DONE]")


async def test_stream_openai_does_not_retry_after_a_delta_was_delivered():
    account = FakeAccount([[_event("partial"), _status_error(503)]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    joined = "".join(lines)
    assert _stream_content(lines) == "partial"
    assert "mistral transport error" in joined
    assert len(account.client.prompts) == 1


async def test_stream_openai_relogins_and_retries_an_auth_error():
    account = FakeAccount([[MistralChatError(401, "expired", auth=True)], [_event("back"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    assert _stream_content(lines) == "back"
    assert account.client.relogin_calls == 1


async def test_stream_openai_surfaces_an_auth_error_when_relogin_fails():
    account = FakeAccount([[MistralChatError(401, "expired", auth=True)]], relogin=False)
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    joined = "".join(lines)
    assert account.client.relogin_calls == 1
    assert "mistral error: expired" in joined
    assert joined.rstrip().endswith("data: [DONE]")


async def test_stream_openai_retries_a_rate_limited_error():
    account = FakeAccount([[MistralChatError(429, "cap", rate_limited=True)], [_event("second"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    assert _stream_content(lines) == "second"
    assert len(account.client.prompts) == 2


async def test_stream_openai_reports_a_rate_limit_that_arrives_mid_stream():
    account = FakeAccount([[_event("part"), MistralChatError(429, "cap", rate_limited=True)]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    joined = "".join(lines)
    assert _stream_content(lines) == "part"
    assert mistral_api.RATE_LIMIT_HINT in joined
    assert len(account.client.prompts) == 1


async def test_stream_openai_retries_a_retryable_chat_error():
    account = FakeAccount([[MistralChatError(503, "down", retryable=True)], [_event("up"), _event(finish="stop")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    assert _stream_content(lines) == "up"
    assert len(account.client.prompts) == 2


async def test_stream_openai_reports_a_client_chat_error():
    account = FakeAccount([[MistralChatError(404, "gone")]])
    lines = await _collect(mistral_api.stream_openai(account, [_msg("user", "hi")]))
    assert "mistral error: gone" in "".join(lines)


async def test_sleep_backoff_waits_for_a_positive_delay(monkeypatch):
    slept = []

    async def _fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(mistral_api, "_retry_delay", lambda attempt: 8.0)
    monkeypatch.setattr(mistral_api.asyncio, "sleep", _fake_sleep)
    await mistral_api._sleep_backoff(0)
    assert len(slept) == 1
    assert 4.0 <= slept[0] <= 8.0


async def test_sleep_backoff_returns_immediately_without_a_delay():
    assert await mistral_api._sleep_backoff(3) is None


def test_mistral_account_label_and_mark_broken():
    account = MistralChatAccount(3, FakeClient([]), stable_id="m1")
    assert account.label == "mistral-acct#3"
    assert account.stable_id == "m1"
    assert account.broken is False
    assert account.broken_at is None
    account.mark_broken()
    assert account.broken is True
    assert account.broken_at is not None
    account.mark_broken()
    assert account.broken is True
