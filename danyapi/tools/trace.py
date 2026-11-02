from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

TRACE_ENV = "DANYAPI_TOOL_TRACE"
TRACE_DIR_ENV = "DANYAPI_TOOL_TRACE_DIR"
TRACE_FILE_ENV = "DANYAPI_TOOL_TRACE_FILE"

MAX_LINES = 10
MAX_BYTES = 2048
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_BACKUPS = 3
REGISTRY_MAX = 1024

_OFF_MODES = frozenset({"", "0", "off", "false", "no", "none", "disabled"})
_ON_MODES = frozenset({"1", "on", "true", "yes", "file", "jsonl"})
_STDERR_MODES = frozenset({"stderr", "console", "-"})

_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{6,}")
_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password|passwd|authorization)"
    r"(\s*[:=]\s*)(\"[^\"]{4,}\"|'[^']{4,}'|[^\s,;}\]]{6,})"
)
_B64_RE = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")
_DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+")

_state_lock = threading.Lock()
_registry: OrderedDict[str, dict[str, Any]] = OrderedDict()


def trace_mode() -> str | None:
    raw = os.environ.get(TRACE_ENV, "").strip()
    if not raw:
        return None
    low = raw.lower()
    if low in _OFF_MODES:
        return None
    if low in _STDERR_MODES:
        return "stderr"
    return "file"


def enabled() -> bool:
    return trace_mode() is not None


def trace_dir() -> Path:
    raw = os.environ.get(TRACE_DIR_ENV, "").strip()
    if raw:
        return Path(raw)
    return Path(tempfile.gettempdir()) / "danyapi-tool-trace"


def _explicit_file() -> Path | None:
    raw = os.environ.get(TRACE_FILE_ENV, "").strip()
    if not raw:
        return None
    return Path(raw)


def target_paths() -> tuple[Path, Path]:
    explicit = _explicit_file()
    if explicit is not None:
        return explicit.with_suffix(".jsonl"), explicit.with_suffix(".log")
    stamp = time.strftime("%Y%m%d")
    base = trace_dir()
    return base / f"tool-trace-{stamp}.jsonl", base / f"tool-trace-{stamp}.log"


def mask_secrets(text: str) -> str:
    if not text:
        return text
    masked = _DATA_URI_RE.sub("[data-uri]", text)
    masked = _BEARER_RE.sub(r"\1[redacted]", masked)
    masked = _SK_RE.sub("[redacted]", masked)
    masked = _KV_RE.sub(r"\1\2[redacted]", masked)
    return _B64_RE.sub(lambda match: f"[base64 {len(match.group(0))} chars]", masked)


def truncate_preview(value: Any, max_lines: int = MAX_LINES, max_bytes: int = MAX_BYTES) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError, RecursionError):
            text = str(value)
    text = mask_secrets(text)
    lines = text.splitlines()
    clipped = len(lines) > max_lines
    if clipped:
        lines = lines[:max_lines]
    preview = "\n".join(lines)
    encoded = preview.encode("utf-8", "replace")
    if len(encoded) > max_bytes:
        preview = encoded[:max_bytes].decode("utf-8", "ignore")
        clipped = True
    if clipped:
        preview = preview.rstrip() + "\n... [truncated]"
    return preview


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()) + f".{int(time.time() * 1000) % 1000:03d}"


def _rotate(path: Path) -> None:
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size < MAX_FILE_BYTES:
        return
    for index in range(MAX_BACKUPS - 1, 0, -1):
        source = path.with_name(f"{path.name}.{index}")
        if source.exists():
            os.replace(source, path.with_name(f"{path.name}.{index + 1}"))
    os.replace(path, path.with_name(f"{path.name}.1"))


def _append(path: Path, payload: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _rotate(path)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
    except OSError:
        return


def _emit(event: str, stage: str, provider: str, data: dict[str, Any], mode: str | None = None) -> None:
    mode = mode or trace_mode()
    if mode is None:
        return
    record = {
        "ts": _now(),
        "event": event,
        "stage": stage,
        "provider": provider,
        "pid": os.getpid(),
        "data": data,
    }
    try:
        line = json.dumps(record, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        line = json.dumps({"ts": record["ts"], "event": event, "stage": stage, "provider": provider, "data": {"error": "unserializable"}})
    if mode == "stderr":
        try:
            sys.stderr.write(line + "\n")
        except (OSError, ValueError):
            return
        return
    with _state_lock:
        jsonl, text = target_paths()
        _append(jsonl, line + "\n")
        _append(text, f"{record['ts']} {provider} {event}/{stage} {line}\n")


def register_call(call_id: str, name: str, arguments: Any) -> None:
    if not call_id:
        return
    with _state_lock:
        _registry[call_id] = {"name": name, "arguments": truncate_preview(arguments)}
        _registry.move_to_end(call_id)
        while len(_registry) > REGISTRY_MAX:
            _registry.popitem(last=False)


def lookup_call(call_id: str) -> dict[str, Any] | None:
    if not call_id:
        return None
    with _state_lock:
        entry = _registry.get(call_id)
        return dict(entry) if entry else None


def reset() -> None:
    with _state_lock:
        _registry.clear()


def _call_field(call: Any, key: str) -> Any:
    if isinstance(call, dict):
        return call.get(key)
    return getattr(call, key, None)


def capture_parse(provider: str, raw: str, parsed: Any, tool_schemas: Any = None) -> None:
    mode = trace_mode()
    if mode is None:
        return
    calls: list[Any] = []
    tail = ""
    if parsed is not None:
        try:
            calls = list(parsed[0] or [])
            tail = parsed[1] or ""
        except (TypeError, IndexError, KeyError):
            calls = []
    schemas = list(tool_schemas) if isinstance(tool_schemas, dict) else []
    _emit("parse", "raw", provider, {"chars": len(raw or ""), "schemas": schemas, "text": truncate_preview(raw)}, mode)
    entries: list[dict[str, Any]] = []
    for call in calls:
        call_id = _call_field(call, "id") or ""
        name = _call_field(call, "name") or ""
        arguments = _call_field(call, "arguments")
        register_call(call_id, name, arguments)
        entries.append({"id": call_id, "name": name, "arguments": truncate_preview(arguments)})
    _emit("parse", "parsed", provider, {"count": len(entries), "calls": entries, "text": truncate_preview(tail)}, mode)
    if entries:
        formatted = {
            "role": "assistant",
            "tool_calls": [{"id": item["id"], "type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}} for item in entries],
        }
        _emit("parse", "formatted", provider, {"message": formatted}, mode)
        _emit("parse", "dispatch", provider, {"ids": [item["id"] for item in entries]}, mode)
    elif raw:
        _emit("parse", "unparsed", provider, {"text": truncate_preview(raw)}, mode)


def capture_tool_message(provider: str, message: dict[str, Any]) -> None:
    mode = trace_mode()
    if mode is None:
        return
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list) or not calls:
        return
    payload = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        payload.append(
            {
                "id": call.get("id"),
                "name": function.get("name"),
                "arguments": truncate_preview(function.get("arguments")),
            }
        )
    _emit("dispatch", "tool_calls", provider, {"calls": payload, "count": len(payload)}, mode)


def _message_field(msg: Any, key: str) -> Any:
    if isinstance(msg, dict):
        return msg.get(key)
    return getattr(msg, key, None)


def capture_tool_results(messages: Any, provider: str = "client") -> None:
    mode = trace_mode()
    if mode is None or not messages:
        return
    for msg in messages:
        role = _message_field(msg, "role")
        if role not in ("tool", "function"):
            continue
        call_id = _message_field(msg, "tool_call_id") or ""
        name = _message_field(msg, "name") or ""
        if not name and call_id:
            known = lookup_call(call_id)
            if known:
                name = known.get("name") or ""
        content = _message_field(msg, "content")
        _emit("output", "result", provider, {"call_id": call_id, "name": name, "text": truncate_preview(content)}, mode)
