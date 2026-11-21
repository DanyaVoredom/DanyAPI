import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

import danyapi.usage as usage_mod
from danyapi.aihorde import api as aihorde_api
from danyapi.aihorde.api import (
    DONE_LINE,
    _chunk,
    _detail_for,
    _HordeText,
    _http_error,
    _render_messages,
    _status_for,
    _text_of,
    _usage_for,
    collect_non_stream,
    stream_openai,
)
from danyapi.aihorde.client import DEFAULT_MODEL, AIHordeError

MODEL = DEFAULT_MODEL
PIPE = "\uff5c\uff5c"

_REAL_SLEEP_BACKOFF = aihorde_api._sleep_backoff


class TransportError(httpx.HTTPError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"transport failed with {status_code}")
        self.response = SimpleNamespace(status_code=status_code)


class FakeClient:
    def __init__(self, results: list) -> None:
        self.results = list(results)
        self.calls: list[dict] = []

    async def generate(self, prompt, model, *, max_tokens=500, max_context_length=3072, temperature=0.7, stop_sequences=None):
        self.calls.append(
            {
                "prompt": prompt,
                "model": model,
                "max_tokens": max_tokens,
                "max_context_length": max_context_length,
                "temperature": temperature,
                "stop_sequences": stop_sequences,
            }
        )
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeAccount:
    def __init__(self, results: list) -> None:
        self.client = FakeClient(results)
        self.sem = asyncio.Semaphore(1)


def _account(*results) -> FakeAccount:
    return FakeAccount(list(results))


async def _collect(agen) -> list[str]:
    return [item async for item in agen]


def _payloads(joined: str) -> list[dict]:
    out: list[dict] = []
    for line in joined.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        try:
            payload = json.loads(line[len("data: ") :])
        except ValueError:
            continue
        if isinstance(payload, dict):
            out.append(payload)
    return out


def _contents(joined: str) -> str:
    parts: list[str] = []
    for payload in _payloads(joined):
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            parts.append(choices[0]["delta"].get("content") or "")
    return "".join(parts)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    async def _instant(attempt: int) -> None:
        return None

    monkeypatch.setattr(aihorde_api, "_sleep_backoff", _instant)


def test_status_for_maps_error_codes():
    assert _status_for(AIHordeError(401, "x")) == 401
    assert _status_for(AIHordeError(403, "x")) == 401
    assert _status_for(AIHordeError(429, "x")) == 429
    assert _status_for(AIHordeError(400, "x")) == 400
    assert _status_for(AIHordeError(418, "x")) == 400
    assert _status_for(AIHordeError(500, "x")) == 502
    assert _status_for(AIHordeError(503, "x")) == 502
    assert _status_for(AIHordeError(200, "x")) == 502


def test_detail_and_http_error_shape():
    assert _detail_for(AIHordeError(500, "boom")) == "aihorde error: boom"
    assert _detail_for(AIHordeError(418, "")) == "aihorde error: 418"
    exc = _http_error(AIHordeError(403, "nope"))
    assert exc.status_code == 401
    assert exc.detail == "aihorde error: nope"


def test_text_of_reads_strings_lists_and_content_parts():
    assert _text_of("plain") == "plain"
    content = ["a", 5, {"type": "text", "text": "b"}, None, {"type": "input_text", "text": "c"}, {"type": "text", "text": 7}, "d"]
    assert _text_of(content) == "abcd"
    assert _text_of([{"type": "text"}]) == ""
    assert _text_of(None) == ""
    assert _text_of(12) == "12"


def test_render_messages_reads_role_content_and_reasoning():
    messages = [
        SimpleNamespace(role=None, content=["a", {"type": "text", "text": "b"}]),
        SimpleNamespace(role="assistant", content=None, reasoning_content="why"),
        SimpleNamespace(role="assistant", content="c", thinking="think"),
    ]
    assert _render_messages(messages) == [
        {"role": "user", "content": "ab"},
        {"role": "assistant", "content": "", "reasoning_content": "why"},
        {"role": "assistant", "content": "c", "reasoning_content": "think"},
    ]
    assert _render_messages(None) == []
    assert _render_messages([]) == []


def test_usage_for_counts_prompt_and_content():
    usage = _usage_for("hello", "world!")
    assert usage["prompt_tokens"] == 1
    assert usage["completion_tokens"] == 1
    assert usage["total_tokens"] == 2
    assert usage["prompt_tokens_details"] == {"cached_tokens": 0}
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 0}


def test_horde_text_wrapper_keeps_the_text():
    wrapper = _HordeText("hi")
    assert wrapper.text == "hi"
    assert _HordeText.__slots__ == ("text",)


def test_chunk_payload_includes_usage_only_when_given():
    plain = _chunk("id1", 1, "m", {"role": "assistant"})
    assert plain.startswith("data: ")
    assert plain.endswith("\n\n")
    payload = json.loads(plain[len("data: ") :])
    assert payload["object"] == "chat.completion.chunk"
    assert payload["choices"][0]["delta"] == {"role": "assistant"}
    assert payload["choices"][0]["finish_reason"] is None
    assert "usage" not in payload

    with_usage = _chunk("id1", 1, "m", {}, "stop", {"total_tokens": 3})
    payload2 = json.loads(with_usage[len("data: ") :])
    assert payload2["usage"] == {"total_tokens": 3}
    assert payload2["choices"][0]["finish_reason"] == "stop"


async def test_sleep_backoff_uses_retry_delay(monkeypatch):
    monkeypatch.setattr(aihorde_api, "_retry_delay", lambda attempt: 0.0)
    await _REAL_SLEEP_BACKOFF(0)

    monkeypatch.setattr(aihorde_api, "_retry_delay", lambda attempt: 0.0001)
    monkeypatch.setattr(aihorde_api.random, "random", lambda: 0.0)
    await _REAL_SLEEP_BACKOFF(0)


async def test_collect_non_stream_returns_openai_shape():
    account = _account("hello world")
    result = await collect_non_stream(account, [SimpleNamespace(role="user", content="hi")], model=MODEL)
    assert result["id"].startswith("chatcmpl-")
    assert result["object"] == "chat.completion"
    assert result["model"] == MODEL
    assert result["system_fingerprint"] == "fp_aihorde"
    assert result["choices"][0]["message"] == {"role": "assistant", "content": "hello world"}
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["choices"][0]["logprobs"] is None
    assert result["usage"]["total_tokens"] > 0
    assert result["session_id"] is None
    call = account.client.calls[0]
    assert call["model"] == MODEL
    assert call["max_tokens"] == 500
    assert call["max_context_length"] == 3072
    assert call["temperature"] == 0.7
    assert call["stop_sequences"] == []
    assert "### User:" in call["prompt"]


async def test_collect_non_stream_trims_for_length_and_stop():
    limited = await collect_non_stream(_account("alpha beta gamma delta"), [SimpleNamespace(role="user", content="hi")], max_tokens=1)
    assert limited["choices"][0]["finish_reason"] == "length"
    assert limited["choices"][0]["message"]["content"] == "alpha"

    stopped = await collect_non_stream(_account("keep DROP tail"), [SimpleNamespace(role="user", content="hi")], stop="DROP")
    assert stopped["choices"][0]["message"]["content"] == "keep "
    assert stopped["choices"][0]["finish_reason"] == "stop"


async def test_collect_non_stream_strips_dsml_blocks():
    content = f"before\n<{PIPE}DSML{PIPE}thinking>secret</{PIPE}DSML{PIPE}thinking>\nafter"
    result = await collect_non_stream(_account(content), [SimpleNamespace(role="user", content="hi")])
    text = result["choices"][0]["message"]["content"]
    assert "secret" not in text
    assert "before" in text
    assert "after" in text


async def test_collect_non_stream_retries_retryable_errors():
    account = _account(AIHordeError(503, "busy"), "ok")
    result = await collect_non_stream(account, [SimpleNamespace(role="user", content="hi")])
    assert result["choices"][0]["message"]["content"] == "ok"
    assert len(account.client.calls) == 2


async def test_collect_non_stream_retries_transport_errors():
    account = _account(TransportError(429), "ok")
    result = await collect_non_stream(account, [SimpleNamespace(role="user", content="hi")])
    assert result["choices"][0]["message"]["content"] == "ok"
    assert len(account.client.calls) == 2


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (AIHordeError(401, "bad key"), 401),
        (AIHordeError(403, "bad key"), 401),
        (AIHordeError(429, "slow"), 429),
        (AIHordeError(400, "bad request"), 400),
        (AIHordeError(500, "boom"), 502),
    ],
)
async def test_collect_non_stream_maps_errors(error, status):
    account = _account(*([error] * (aihorde_api.MAX_RETRIES + 1)))
    with pytest.raises(HTTPException) as excinfo:
        await collect_non_stream(account, [SimpleNamespace(role="user", content="hi")])
    assert excinfo.value.status_code == status
    assert str(excinfo.value.detail).startswith("aihorde error:")
    expected_calls = aihorde_api.MAX_RETRIES + 1 if error.code in aihorde_api.RETRYABLE_HTTP_STATUSES else 1
    assert len(account.client.calls) == expected_calls


async def test_collect_non_stream_maps_transport_error():
    account = _account(TransportError(400))
    with pytest.raises(HTTPException) as excinfo:
        await collect_non_stream(account, [SimpleNamespace(role="user", content="hi")])
    assert excinfo.value.status_code == 502
    assert "aihorde transport error" in str(excinfo.value.detail)


async def test_collect_non_stream_gives_up_on_transport_retries():
    account = _account(*[TransportError(503)] * (aihorde_api.MAX_RETRIES + 1))
    with pytest.raises(HTTPException) as excinfo:
        await collect_non_stream(account, [SimpleNamespace(role="user", content="hi")])
    assert excinfo.value.status_code == 502
    assert len(account.client.calls) == aihorde_api.MAX_RETRIES + 1


async def test_collect_non_stream_records_usage():
    tracker = usage_mod.init_tracker()
    try:
        await collect_non_stream(_account("recorded text"), [SimpleNamespace(role="user", content="hi")], user="u1", session_id="s1")
        snapshot = tracker.snapshot()
    finally:
        usage_mod.reset_tracker()
    assert snapshot["totals"]["requests"] == 1
    assert snapshot["by_provider"]["aihorde"]["requests"] == 1
    assert snapshot["recent"][0]["user"] == "u1"
    assert snapshot["recent"][0]["session_id"] == "s1"


async def test_stream_openai_emits_content_and_done():
    account = _account("hello world")
    lines = await _collect(stream_openai(account, [SimpleNamespace(role="user", content="hi")], model=MODEL))
    joined = "".join(lines)
    payloads = _payloads(joined)
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert payloads[-1]["choices"][0]["delta"] == {}
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"
    assert _contents(joined) == "hello world"
    assert '"usage"' not in joined
    assert lines[-1] == DONE_LINE
    assert account.client.calls[0]["stop_sequences"] == []


async def test_stream_openai_include_usage_adds_final_chunk():
    lines = await _collect(stream_openai(_account("hi"), [SimpleNamespace(role="user", content="hi")], model=MODEL, include_usage=True))
    joined = "".join(lines)
    payloads = _payloads(joined)
    assert payloads[-1]["usage"]["total_tokens"] > 0
    assert payloads[-1]["choices"][0]["finish_reason"] is None
    assert lines[-1] == DONE_LINE


async def test_stream_openai_empty_completion_still_emits_a_delta():
    lines = await _collect(stream_openai(_account(""), [SimpleNamespace(role="user", content="hi")], model=MODEL))
    payloads = _payloads("".join(lines))
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert payloads[1]["choices"][0]["delta"] == {"content": ""}
    assert payloads[2]["choices"][0]["finish_reason"] == "stop"
    assert lines[-1] == DONE_LINE


async def test_stream_openai_truncates_on_stop_marker():
    account = _account("keep DROP tail")
    lines = await _collect(stream_openai(account, [SimpleNamespace(role="user", content="hi")], model=MODEL, stop=["DROP"]))
    joined = "".join(lines)
    assert _contents(joined) == "keep "
    assert account.client.calls[0]["stop_sequences"] == ["DROP"]
    assert _payloads(joined)[-1]["choices"][0]["finish_reason"] == "stop"


async def test_stream_openai_budget_sets_length_finish():
    lines = await _collect(stream_openai(_account("alpha beta gamma delta"), [SimpleNamespace(role="user", content="hi")], model=MODEL, max_tokens=1))
    joined = "".join(lines)
    assert _contents(joined) == "alpha"
    assert _payloads(joined)[-1]["choices"][0]["finish_reason"] == "length"


async def test_stream_openai_rechecks_stop_in_dsml_tail(monkeypatch):
    class _HoldAll:
        def feed(self, text):
            return ""

        def flush(self):
            return "held DROP rest"

    monkeypatch.setattr(aihorde_api, "DsmlFilter", _HoldAll)
    lines = await _collect(stream_openai(_account("ignored"), [SimpleNamespace(role="user", content="hi")], model=MODEL, stop=["DROP"]))
    joined = "".join(lines)
    payloads = _payloads(joined)
    assert _contents(joined) == ""
    assert payloads[-2]["choices"][0]["delta"] == {"content": ""}
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"
    assert lines[-1] == DONE_LINE


async def test_stream_openai_flushes_held_stop_tail(monkeypatch):
    class _HoldAll:
        def feed(self, text):
            return ""

        def flush(self):
            return "abc HAL"

    monkeypatch.setattr(aihorde_api, "DsmlFilter", _HoldAll)
    lines = await _collect(stream_openai(_account("ignored"), [SimpleNamespace(role="user", content="hi")], model=MODEL, stop=["HALT"]))
    joined = "".join(lines)
    assert _contents(joined) == "abc HAL"
    assert _payloads(joined)[-1]["choices"][0]["finish_reason"] == "stop"


async def test_stream_openai_drops_events_after_a_stop_hit(monkeypatch):
    async def _events(*args, **kwargs):
        yield "data: prelude\n\n"
        yield _HordeText("one STOP rest")
        yield _HordeText("two")

    monkeypatch.setattr(aihorde_api, "_stream_events", _events)
    lines = await _collect(stream_openai(_account(), [SimpleNamespace(role="user", content="hi")], model=MODEL, stop=["STOP"]))
    joined = "".join(lines)
    assert lines[0] == "data: prelude\n\n"
    assert _contents(joined) == "one "
    assert lines[-1] == DONE_LINE


async def test_stream_openai_reports_http_error_as_sse():
    account = _account(AIHordeError(401, "bad key"))
    lines = await _collect(stream_openai(account, [SimpleNamespace(role="user", content="hi")], model=MODEL))
    joined = "".join(lines)
    assert "aihorde error: bad key" in joined
    payloads = _payloads(joined)
    assert payloads[-1]["error"]["message"] == "aihorde error: bad key"
    assert payloads[-1]["choices"][0]["finish_reason"] == "error"
    assert lines[-1] == DONE_LINE


async def test_stream_openai_records_usage():
    tracker = usage_mod.init_tracker()
    try:
        await _collect(stream_openai(_account("hi"), [SimpleNamespace(role="user", content="hi")], model=MODEL))
        snapshot = tracker.snapshot()
    finally:
        usage_mod.reset_tracker()
    assert snapshot["totals"]["requests"] == 1
    assert snapshot["by_model"][MODEL]["requests"] == 1
