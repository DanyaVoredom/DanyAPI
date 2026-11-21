from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

import httpx
from fastapi import HTTPException

from ..accounts import account_lock
from ..api.retry import MAX_RETRIES, RETRYABLE_HTTP_STATUSES, _retry_delay
from ..api.shaping import _apply_limits
from ..api.sse import _sse, _stream_error_sse
from ..config import settings
from ..sseutil import StreamStopFilter, split_stop
from ..tokens import StreamBudget, estimate_tokens, trim_to_tokens
from ..tools import (
    _ARGS_ALIASES,
    DsmlFilter,
    ToolCall,
    _choice_name,
    dumps_arguments,
    format_tool_message,
    parse_tool_calls,
    strip_dsml,
    tool_call_deltas,
    tool_schema_map,
    tool_visible,
)
from ..usage import record_usage_dict
from .client import DEFAULT_MODEL, MistralAuthError, MistralChatClient, MistralChatError, MistralEvent

log = logging.getLogger("danyapi.mistral.api")

RETRY_JITTER = 0.5

DONE_LINE = "data: [DONE]\n\n"

PROVIDER = "mistral"

RATE_LIMIT_HINT = "le chat rate limited this session. Free accounts are capped per message count and the cap clears with time. Other providers are unaffected."


def _mark_broken(account: Any) -> None:
    marker = getattr(account, "mark_broken", None)
    if callable(marker):
        marker()


def _status_for(error: MistralChatError) -> int:
    if error.is_auth:
        return 401
    if error.rate_limited:
        return 429
    code = error.code if isinstance(error.code, int) else 502
    if code in RETRYABLE_HTTP_STATUSES:
        return 502
    if 400 <= code < 500:
        return 400
    return 502


def _detail_for(error: MistralChatError) -> str:
    if error.rate_limited:
        return f"{RATE_LIMIT_HINT} ({error.message})"
    return f"mistral error: {error.message or error.code}"


def _http_error(error: MistralChatError) -> HTTPException:
    return HTTPException(_status_for(error), _detail_for(error))


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _tool_specs(tools: Any, functions: Any) -> list[dict]:
    specs: list[dict] = []
    for entry in tools or []:
        function = entry.get("function") if isinstance(entry, dict) else None
        if isinstance(function, dict) and function.get("name"):
            specs.append({"name": str(function["name"]), "description": str(function.get("description") or ""), "parameters": function.get("parameters") or {}})
    for entry in functions or []:
        if isinstance(entry, dict) and entry.get("name") and not any(spec["name"] == entry["name"] for spec in specs):
            specs.append({"name": str(entry["name"]), "description": str(entry.get("description") or ""), "parameters": entry.get("parameters") or {}})
    return specs


def _tool_calls_of(message: Any) -> list[dict]:
    if isinstance(message, dict):
        calls = message.get("tool_calls")
    else:
        calls = getattr(message, "tool_calls", None)
    if not isinstance(calls, list):
        return []
    out: list[dict] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            continue
        raw_arguments = function.get("arguments")
        arguments = raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments or {}, separators=(",", ":"))
        out.append(
            {
                "id": str(call.get("id") or f"call_{uuid.uuid4().hex[:24]}"),
                "name": str(function["name"]),
                "arguments": arguments,
            }
        )
    return out


def _tools_disabled(tool_choice: Any) -> bool:
    return _choice_name(tool_choice) == "none"


def _tool_schemas(tools: Any, functions: Any, tool_choice: Any) -> dict[str, dict[str, Any]]:
    if _tools_disabled(tool_choice):
        return {}
    merged: list[Any] = list(tools) if isinstance(tools, (list, tuple)) else []
    for entry in functions or []:
        if isinstance(entry, dict) and entry.get("name"):
            merged.append({"type": "function", "function": entry})
    return tool_schema_map(merged)


def _unwrap_call_arguments(call: ToolCall, tool_schemas: dict[str, dict[str, Any]]) -> ToolCall:
    if not isinstance(call.arguments, str) or not call.arguments.strip():
        return call
    try:
        bag = json.loads(call.arguments)
    except ValueError:
        return call
    if not isinstance(bag, dict) or len(bag) != 1:
        return call
    key, value = next(iter(bag.items()))
    properties = tool_schemas.get(call.name) or {}
    if key not in _ARGS_ALIASES or key in properties or not isinstance(value, str):
        return call
    try:
        inner = json.loads(value)
    except ValueError:
        return call
    if not isinstance(inner, dict):
        return call
    return ToolCall(call.id, call.name, dumps_arguments(inner))


def _parse_reply_calls(text: str, tool_schemas: dict[str, dict[str, Any]]) -> tuple[list[ToolCall], str] | None:
    if not tool_schemas:
        return None
    parsed = parse_tool_calls(text, tool_schemas, provider="mistral")
    if parsed is None or not parsed[0]:
        return None
    calls, wrapper = parsed
    return [_unwrap_call_arguments(call, tool_schemas) for call in calls], wrapper


def _render_tools(specs: list[dict]) -> str:
    if not specs:
        return ""
    lines = ["You can call these tools when they help. Reply with a call instead of guessing.", ""]
    for spec in specs:
        lines.append(f"- {spec['name']}: {spec['description']}".rstrip())
        if spec["parameters"]:
            lines.append(f"  arguments schema: {json.dumps(spec['parameters'], separators=(',', ':'))}")
    return "\n".join(lines)


def _render_history(messages: Any, tools: Any, functions: Any, tool_choice: Any) -> str:
    if _tools_disabled(tool_choice):
        tools = None
        functions = None
    preamble = _render_tools(_tool_specs(tools, functions))
    system_chunks: list[str] = []
    turns: list[tuple[str, str]] = []
    for message in messages or []:
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        if role in ("system", "developer"):
            text = _text_of(content).strip()
            if text:
                system_chunks.append(text)
            continue
        if role in ("tool", "function"):
            name = getattr(message, "name", None) or "tool"
            turns.append(("user", f"[tool result for {name}]\n{_text_of(content)}"))
            continue
        if role == "assistant":
            text = _text_of(content)
            calls = _tool_calls_of(message)
            if calls:
                rendered = "\n".join(f'<tool-call name="{call["name"]}" arguments="{call["arguments"]}"></tool-call>' for call in calls)
                text = f"{rendered}\n{text}".strip()
            if text:
                turns.append(("assistant", text))
            continue
        text = _text_of(content)
        if text:
            turns.append(("user", text))
    lead: list[str] = []
    if system_chunks:
        lead.append("Follow these instructions for the rest of the conversation:\n" + "\n\n".join(system_chunks))
    if preamble:
        lead.append(preamble)
    if not turns:
        turns = [("user", "Hello")]
    rendered_turns = [f"<{role}>\n{text}\n</{role}>" for role, text in turns]
    return "\n\n".join(lead + rendered_turns)


def _usage_for(prompt: str, content: str) -> dict:
    prompt_tokens = estimate_tokens(prompt)
    completion_tokens = estimate_tokens(content)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }


class _Retry(Exception):
    pass


async def _stream_events(
    account: Any,
    prompt: str,
    prelude: tuple[str, ...] = (),
) -> AsyncGenerator[Any, None]:
    attempt = 0
    started = False
    while True:
        async with contextlib.AsyncExitStack() as stack:
            await stack.enter_async_context(account_lock(account.sem, settings.acquire_timeout))
            if not started:
                started = True
                for line in prelude:
                    yield line
            try:
                async for event in _open_stream(account, prompt, attempt):
                    yield event
                return
            except _Retry:
                pass
        await _sleep_backoff(attempt)
        attempt += 1


async def _open_stream(account: Any, prompt: str, attempt: int) -> AsyncIterator[MistralEvent]:
    delivered = False
    client: MistralChatClient = account.client
    try:
        async with client.chat(prompt) as events:
            async for event in events:
                delivered = True
                yield event
    except httpx.HTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", 0) or 0
        if not delivered and status in RETRYABLE_HTTP_STATUSES and attempt < MAX_RETRIES:
            raise _Retry() from exc
        raise HTTPException(502, f"mistral transport error: {exc}") from exc
    except MistralAuthError as exc:
        _mark_broken(account)
        raise HTTPException(401, f"mistral auth error: {exc}") from exc
    except MistralChatError as exc:
        if exc.is_auth:
            if not delivered and attempt < MAX_RETRIES:
                try:
                    recovered = await client.relogin()
                except httpx.HTTPError as login_exc:
                    raise HTTPException(502, f"mistral transport error: {login_exc}") from login_exc
                if recovered:
                    raise _Retry() from exc
            _mark_broken(account)
        elif exc.rate_limited and not delivered and attempt < MAX_RETRIES:
            raise _Retry() from exc
        elif exc.is_retryable and not delivered and attempt < MAX_RETRIES:
            raise _Retry() from exc
        raise _http_error(exc) from exc


async def _sleep_backoff(attempt: int) -> None:
    base = _retry_delay(attempt + 1)
    if base <= 0:
        return
    await asyncio.sleep(base * (1.0 - RETRY_JITTER + random.random() * RETRY_JITTER))


async def collect_non_stream(
    account,
    messages,
    model: str = DEFAULT_MODEL,
    tools=None,
    tool_choice=None,
    functions=None,
    stop: Any = None,
    max_tokens: int | None = None,
    user: str | None = None,
    session_id: str | None = None,
) -> dict:
    prompt = _render_history(messages, tools, functions, tool_choice)
    tool_schemas = _tool_schemas(tools, functions, tool_choice)
    content: list[str] = []
    finish = "stop"

    async for event in _stream_events(account, prompt):
        if event.delta:
            content.append(event.delta)
        if event.finish is not None:
            finish = event.finish

    raw = "".join(content)
    parsed = _parse_reply_calls(raw, tool_schemas)
    message: dict[str, Any]
    if parsed is not None:
        calls, wrapper = parsed
        message = format_tool_message(calls, wrapper)
        tail = message.get("content")
        if isinstance(tail, str):
            trimmed = trim_to_tokens(tail, max_tokens)
            if trimmed != tail:
                message["content"] = trimmed
                finish = "length"
            else:
                finish = "tool_calls"
        else:
            finish = "tool_calls"
    else:
        text, limit_finish = _apply_limits(strip_dsml(raw), max_tokens, stop)
        if limit_finish == "length":
            finish = "length"
        message = {"role": "assistant", "content": text}
    usage = _usage_for(prompt, message.get("content") or "")
    record_usage_dict(PROVIDER, model, usage, user=user, session_id=session_id)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": "fp_mistral_chat",
        "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
        "usage": usage,
        "session_id": session_id,
    }


def _chunk(chunk_id: str, created: int, model: str, delta: dict, finish: str | None = None, usage: dict | None = None) -> str:
    payload: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage is not None:
        payload["usage"] = usage
    return _sse(payload)


async def stream_openai(
    account,
    messages,
    model: str = DEFAULT_MODEL,
    tools=None,
    tool_choice=None,
    functions=None,
    stop: Any = None,
    max_tokens: int | None = None,
    include_usage: bool = False,
    user: str | None = None,
    session_id: str | None = None,
) -> AsyncIterator[str]:
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    prompt = _render_history(messages, tools, functions, tool_choice)
    tool_schemas = _tool_schemas(tools, functions, tool_choice)
    content: list[str] = []
    emitted = False
    finish = "stop"
    stop_markers = split_stop(stop)
    stop_filter = StreamStopFilter(stop_markers) if stop_markers else None
    budget = StreamBudget(max_tokens, trim_to_tokens)
    stop_hit = False
    content_filter = DsmlFilter()
    content_buf = ""
    content_shown = 0
    tool_hidden = False

    def _visible_piece() -> str:
        nonlocal content_shown, tool_hidden
        if tool_hidden:
            return ""
        shown_before = content_shown
        readable, content_shown, hidden = tool_visible(content_buf, shown_before, False, tool_schemas)
        if hidden:
            tool_hidden = True
            return ""
        start = content_buf.find("<tool-call", shown_before)
        if start == -1:
            return readable
        if start >= content_shown:
            readable += content_buf[content_shown:start]
        else:
            readable = content_buf[shown_before:start]
        content_shown = start
        tool_hidden = True
        return readable

    try:
        async with contextlib.aclosing(
            _stream_events(
                account,
                prompt,
                prelude=(_chunk(chunk_id, created, model, {"role": "assistant"}),),
            )
        ) as events:
            async for item in events:
                if isinstance(item, str):
                    yield item
                    continue
                event = item
                if event.delta:
                    piece = content_filter.feed(event.delta)
                    if tool_schemas:
                        content_buf += piece
                        piece = _visible_piece()
                    if stop_filter is not None and not stop_hit:
                        piece, hit = stop_filter.feed(piece)
                        stop_hit = stop_hit or hit
                    elif stop_hit:
                        piece = ""
                    piece = budget.feed(piece)
                    if piece:
                        content.append(piece)
                        emitted = True
                        yield _chunk(chunk_id, created, model, {"content": piece})
                    if budget.done:
                        break
                if event.finish is not None:
                    finish = event.finish
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        record_usage_dict(PROVIDER, model, _usage_for(prompt, "".join(content)), user=user, session_id=session_id)
        for line in _stream_error_sse(chunk_id, created, model, detail, session_id):
            yield line
        return

    tail = content_filter.flush()
    if tool_schemas:
        content_buf += tail
        tail = _visible_piece()
    if stop_filter is not None and not stop_hit:
        tail, hit = stop_filter.feed(tail)
        stop_hit = stop_hit or hit
        if stop_hit:
            tail = ""
        else:
            tail += stop_filter.flush()
    else:
        tail = "" if stop_hit else tail
    tail = budget.feed(tail)
    if tail:
        content.append(tail)
        emitted = True
        yield _chunk(chunk_id, created, model, {"content": tail})
    tool_calls: list[Any] = []
    if tool_schemas:
        parsed = _parse_reply_calls(content_buf, tool_schemas)
        if parsed is not None:
            tool_calls = parsed[0]
            for delta in tool_call_deltas(tool_calls):
                emitted = True
                yield _chunk(chunk_id, created, model, delta)
        elif content_shown < len(content_buf):
            remainder = budget.feed(content_buf[content_shown:])
            if remainder:
                content.append(remainder)
                emitted = True
                yield _chunk(chunk_id, created, model, {"content": remainder})
    if tool_calls:
        finish = "tool_calls"
    elif budget.done:
        finish = "length"
    if not emitted:
        yield _chunk(chunk_id, created, model, {"content": ""})
    yield _chunk(chunk_id, created, model, {}, finish)
    usage = _usage_for(prompt, "".join(content))
    record_usage_dict(PROVIDER, model, usage, user=user, session_id=session_id)
    if include_usage:
        yield _chunk(chunk_id, created, model, {}, None, usage=usage)
    yield DONE_LINE
