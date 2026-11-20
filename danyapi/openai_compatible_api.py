from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import HTTPException

from .accounts import AccountPoolBusy, account_lock
from .api.sse import DONE_SENTINEL, _stream_error_sse
from .config import settings
from .openai_compat import OPENAI_COMPATIBLE_PROVIDERS, OpenAICompatibleAccount, OpenAICompatibleClient
from .usage import record_usage_dict

MAX_UPSTREAM_ERROR_CHARS = 500
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INTERNAL_FIELDS = frozenset({"session_id", "files", "mcp", "search", "thinking", "reasoning_effort"})


def _request_dict(req: Any) -> dict[str, Any]:
    if isinstance(req, dict):
        return dict(req)
    model_dump = getattr(req, "model_dump", None)
    if callable(model_dump):
        value = model_dump(exclude_none=True)
        if isinstance(value, dict):
            return value
    dump = getattr(req, "dict", None)
    if callable(dump):
        value = dump(exclude_none=True)
        if isinstance(value, dict):
            return value
    try:
        return dict(vars(req))
    except TypeError:
        return {}


def _mapping_value(value: Any) -> Any:
    if isinstance(value, dict):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(exclude_none=True)
        if isinstance(dumped, dict):
            return dumped
    dump = getattr(value, "dict", None)
    if callable(dump):
        dumped = dump(exclude_none=True)
        if isinstance(dumped, dict):
            return dumped
    return value


def _provider_name(provider: Any, client: OpenAICompatibleClient) -> str:
    if isinstance(provider, str) and provider:
        name = provider.lower()
        if name in {str(key).lower() for key in OPENAI_COMPATIBLE_PROVIDERS}:
            return name
    client_provider = getattr(client, "provider", None)
    if isinstance(client_provider, str) and client_provider:
        return client_provider.lower()
    return str(provider).lower()


def prepare_payload(req: Any, provider: str, client: OpenAICompatibleClient) -> dict[str, Any]:
    body = _request_dict(req)
    files = body.get("files", getattr(req, "files", None))
    if files:
        raise HTTPException(400, "files are not supported by OpenAI-compatible providers")

    provider_name = _provider_name(provider, client)
    if provider_name == "groq" and provider_name in {str(key).lower() for key in OPENAI_COMPATIBLE_PROVIDERS}:
        count = body.get("n")
        if count is not None and (isinstance(count, bool) or count != 1):
            raise HTTPException(400, "Groq supports only n=1")
        unsupported = ("logprobs", "logit_bias", "top_logprobs")
        if any(body.get(field) is not None for field in unsupported):
            raise HTTPException(400, "Groq does not support logprobs, logit_bias, or top_logprobs")

    model_id = body.get("model", getattr(req, "model", None))
    if not isinstance(model_id, str) or not model_id.strip():
        raise HTTPException(400, "model is required")

    payload = {key: _mapping_value(value) for key, value in body.items() if key not in _INTERNAL_FIELDS}
    payload["model"] = client.upstream_model(model_id)
    messages = payload.get("messages")
    if isinstance(messages, list):
        payload["messages"] = [_mapping_value(message) for message in messages]
    tools = payload.get("tools")
    if isinstance(tools, list):
        payload["tools"] = [_mapping_value(tool) for tool in tools]
    if getattr(getattr(client, "spec", None), "use_responses_api", False):
        if "max_tokens" in payload and "max_output_tokens" not in payload:
            payload["max_output_tokens"] = payload.pop("max_tokens")
        if "input" not in payload and "messages" in payload:
            payload["input"] = payload.pop("messages")
        elif "messages" in payload:
            payload.pop("messages", None)
    return payload


def _secret_values(client: OpenAICompatibleClient) -> tuple[str, ...]:
    values: list[str] = []
    for name in ("api_key", "_credential"):
        key = getattr(client, name, None)
        if isinstance(key, str) and key and key not in values:
            values.append(key)
    try:
        headers = client.request_headers()
    except Exception:
        headers = {}
    if isinstance(headers, dict):
        authorization = headers.get("Authorization") or headers.get("authorization")
        if isinstance(authorization, str):
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() == "bearer" and token and token not in values:
                values.append(token)
    return tuple(values)


def _safe_error_message(body: bytes, status_code: int, client: OpenAICompatibleClient) -> str:
    try:
        value = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        value = None
    message: Any = None
    if isinstance(value, dict):
        error = value.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("detail")
        elif isinstance(error, str):
            message = error
        if not isinstance(message, str):
            message = value.get("message") or value.get("detail")
    if not isinstance(message, str) or not message.strip():
        message = body.decode("utf-8", errors="replace").strip()
    if not message:
        message = f"upstream returned HTTP {status_code}"
    message = _CONTROL_RE.sub(" ", message)
    for secret in _secret_values(client):
        message = message.replace(secret, "[redacted]")
    message = _BEARER_RE.sub("Bearer [redacted]", message)
    message = _KEY_RE.sub("[redacted]", message)
    return message[:MAX_UPSTREAM_ERROR_CHARS] or f"upstream returned HTTP {status_code}"


async def _read_error_body(response: httpx.Response) -> bytes:
    try:
        return await response.aread()
    except httpx.HTTPError:
        return b""


def _raise_upstream_error(account: OpenAICompatibleAccount, response: httpx.Response, client: OpenAICompatibleClient, body: bytes) -> None:
    status = response.status_code
    detail = _safe_error_message(body, status, client)
    if status in (401, 403):
        marker = getattr(account, "mark_broken", None)
        if callable(marker):
            marker()
        raise HTTPException(401, detail)
    if status == 429:
        marker = getattr(account, "mark_throttle", None)
        if callable(marker):
            marker()
        raise HTTPException(429, detail)
    if 400 <= status < 500:
        raise HTTPException(status, detail)
    if status >= 500:
        raise HTTPException(502, detail)
    raise HTTPException(502, f"upstream returned HTTP {status}")


def _client_of(account: OpenAICompatibleAccount) -> OpenAICompatibleClient:
    client = getattr(account, "client", None)
    if client is None:
        raise HTTPException(502, "OpenAI-compatible client is unavailable")
    return client


def _extract_responses_text(data: dict[str, Any]) -> str:
    text = data.get("output_text")
    if isinstance(text, str) and text:
        return text
    output = data.get("output")
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict):
                        t = c.get("text") or c.get("output_text")
                        if isinstance(t, str) and t:
                            parts.append(t)
                        elif isinstance(c.get("value"), str):
                            parts.append(c["value"])
                    elif isinstance(c, str):
                        parts.append(c)
            elif isinstance(content, str):
                parts.append(content)
        if parts:
            return "".join(parts)
    return ""


def _responses_to_chat_completion(data: dict[str, Any], public_model: str) -> dict[str, Any]:
    content = _extract_responses_text(data)
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = None
    out: dict[str, Any] = {
        "id": data.get("id") or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": data.get("created") if isinstance(data.get("created"), int) else int(time.time()),
        "model": public_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    if usage:
        out["usage"] = usage
    return out


def _as_response(value: Any, public_model: str, responses_api: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HTTPException(502, "upstream returned an invalid response")
    if responses_api:
        return _responses_to_chat_completion(value, public_model)
    result = dict(value)
    result["model"] = public_model
    return result


async def collect_non_stream(
    account: OpenAICompatibleAccount,
    provider: str,
    public_model: str,
    payload: dict[str, Any],
    user: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    client = _client_of(account)
    try:
        async with account_lock(account.sem, settings.acquire_timeout):
            try:
                headers = client.request_headers()
                path = "responses" if getattr(getattr(client, "spec", None), "use_responses_api", False) else "chat/completions"
                response = await client.http.post(path, headers=headers, json=payload)
            except httpx.HTTPError:
                raise HTTPException(502, "upstream request failed") from None
            if response.status_code >= 400:
                body = await _read_error_body(response)
                _raise_upstream_error(account, response, client, body)
            if response.status_code >= 300:
                raise HTTPException(502, f"upstream returned HTTP {response.status_code}")
            try:
                value = response.json()
            except (ValueError, json.JSONDecodeError):
                raise HTTPException(502, "upstream returned an invalid response") from None
            responses_api = bool(getattr(getattr(client, "spec", None), "use_responses_api", False))
            result = _as_response(value, public_model, responses_api=responses_api)
            usage = result.get("usage")
            if isinstance(usage, dict):
                record_usage_dict(provider, public_model, usage, user=user, session_id=session_id)
            return result
    except AccountPoolBusy:
        raise HTTPException(429, "account is busy, try again later") from None


def _normalized_event(lines: list[str], public_model: str) -> str | None:
    if not lines:
        return None
    data_lines = [line for line in lines if line.startswith("data:")]
    if not data_lines:
        return "\n".join(lines) + "\n\n"
    data = "\n".join(line[5:].lstrip(" ") for line in data_lines)
    if data.strip() == "[DONE]":
        return DONE_SENTINEL
    try:
        payload = json.loads(data)
    except (json.JSONDecodeError, TypeError):
        return "\n".join(lines) + "\n\n"
    if not isinstance(payload, dict):
        return "\n".join(lines) + "\n\n"
    payload["model"] = public_model
    output: list[str] = []
    inserted = False
    for line in lines:
        if line.startswith("data:"):
            if not inserted:
                output.append(f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}")
                inserted = True
        else:
            output.append(line)
    return "\n".join(output) + "\n\n"


def _usage_from_event(event: str) -> dict[str, Any] | None:
    for line in event.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            payload = json.loads(line[5:].lstrip(" "))
        except (json.JSONDecodeError, TypeError):
            return None
        usage = payload.get("usage") if isinstance(payload, dict) else None
        return usage if isinstance(usage, dict) else None
    return None


async def stream_openai(
    account: OpenAICompatibleAccount,
    provider: str,
    public_model: str,
    payload: dict[str, Any],
    include_usage: bool = False,
    user: str | None = None,
    session_id: str | None = None,
) -> AsyncIterator[str]:
    client = _client_of(account)
    request_payload = dict(payload)
    request_payload["stream"] = True
    if include_usage and not getattr(getattr(client, "spec", None), "use_responses_api", False):
        stream_options = request_payload.get("stream_options")
        if isinstance(stream_options, dict):
            request_payload["stream_options"] = dict(stream_options) | {"include_usage": True}
        else:
            request_payload["stream_options"] = {"include_usage": True}
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    finished = False
    responses_api = bool(getattr(getattr(client, "spec", None), "use_responses_api", False))
    try:
        async with account_lock(account.sem, settings.acquire_timeout):
            headers = client.request_headers() | {"Accept": "text/event-stream"}
            path = "responses" if responses_api else "chat/completions"
            async with client.http.stream("POST", path, headers=headers, json=request_payload) as response:
                if response.status_code >= 400:
                    body = await _read_error_body(response)
                    _raise_upstream_error(account, response, client, body)
                if response.status_code >= 300:
                    raise HTTPException(502, f"upstream returned HTTP {response.status_code}")
                if responses_api:
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].lstrip(" ")
                        if data_str == "[DONE]":
                            yield DONE_SENTINEL
                            finished = True
                            return
                        try:
                            ev = json.loads(data_str)
                        except Exception:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        ev_type = ev.get("type", "")
                        if ev_type in ("response.output_text.delta", "response.content_part.delta"):
                            delta_text = ev.get("delta") or ev.get("text") or ""
                            if isinstance(delta_text, dict):
                                delta_text = delta_text.get("text") or ""
                            if delta_text:
                                chunk = {
                                    "id": chunk_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": public_model,
                                    "choices": [{"index": 0, "delta": {"content": str(delta_text)}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif ev_type in ("response.completed", "response.done", "response.output_text.done"):
                            usage = None
                            if isinstance(ev.get("response"), dict):
                                usage = ev["response"].get("usage")
                            if usage is None and isinstance(ev.get("usage"), dict):
                                usage = ev.get("usage")
                            if isinstance(usage, dict):
                                record_usage_dict(provider, public_model, usage, user=user, session_id=session_id)
                            if ev_type != "response.output_text.done":
                                final_chunk = {
                                    "id": chunk_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": public_model,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                }
                                yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                                yield DONE_SENTINEL
                                finished = True
                                return
                    if not finished:
                        yield DONE_SENTINEL
                        finished = True
                else:
                    event_lines: list[str] = []
                    async for line in response.aiter_lines():
                        if line:
                            event_lines.append(line)
                            continue
                        event = _normalized_event(event_lines, public_model)
                        event_lines.clear()
                        if event is None:
                            continue
                        usage = _usage_from_event(event)
                        if usage is not None:
                            record_usage_dict(provider, public_model, usage, user=user, session_id=session_id)
                        yield event
                        if event == DONE_SENTINEL:
                            finished = True
                            return
                    event = _normalized_event(event_lines, public_model)
                    if event is not None:
                        usage = _usage_from_event(event)
                        if usage is not None:
                            record_usage_dict(provider, public_model, usage, user=user, session_id=session_id)
                        yield event
                        if event == DONE_SENTINEL:
                            finished = True
                    if not finished:
                        yield DONE_SENTINEL
                        finished = True
    except asyncio.CancelledError:
        raise
    except AccountPoolBusy:
        for line in _stream_error_sse(chunk_id, created, public_model, "account is busy, try again later", session_id):
            yield line
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "upstream request failed"
        for line in _stream_error_sse(chunk_id, created, public_model, detail[:MAX_UPSTREAM_ERROR_CHARS], session_id):
            yield line
    except httpx.HTTPError:
        for line in _stream_error_sse(chunk_id, created, public_model, "upstream request failed", session_id):
            yield line
    except Exception:
        for line in _stream_error_sse(chunk_id, created, public_model, "upstream request failed", session_id):
            yield line
