from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

from ..request_context import get_request_id

TRACE_ENV = "DANYAPI_TOOL_TRACE"
TRACE_DIR_ENV = "DANYAPI_TOOL_TRACE_DIR"
TRACE_FILE_ENV = "DANYAPI_TOOL_TRACE_FILE"
CAPTURE_ENV = "TOOL_CAPTURE_ON"

MAX_LINES = 10
MAX_BYTES = 2048
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_BACKUPS = 3
MAX_EVENT_BYTES = 64 * 1024
MAX_RAW_CHARS = 32 * 1024
MAX_SCHEMA_CHARS = 16 * 1024
REGISTRY_MAX = 1024
RESULT_CACHE_MAX = 4096
RETENTION_DAYS = 7

_OFF_MODES = frozenset({"", "0", "off", "false", "no", "none", "disabled"})
_ON_MODES = frozenset({"1", "on", "true", "yes", "file", "jsonl"})
_STDERR_MODES = frozenset({"stderr", "console", "-"})
_TRUE_MODES = frozenset({"1", "on", "true", "yes", "file", "jsonl", "stderr", "console", "-"})

_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{6,}")
_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password|passwd|authorization)"
    r"(\s*[:=]\s*)(\"[^\"]{4,}\"|'[^']{4,}'|[^\s,;}\]]{6,})"
)
_B64_RE = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")
_DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+")
_UNPARSED_MARKER_RE = re.compile(r"(?i)(?:dsml|\uff5c|<\s*/?\s*(?:tool_calls?|invoke|parameter|function_calls?|tool_result)\b)")

logger = logging.getLogger(__name__)

_state_lock = threading.Lock()
_write_lock = threading.Lock()
_registry: OrderedDict[str, dict[str, Any]] = OrderedDict()
_results: OrderedDict[tuple[str, str, str], None] = OrderedDict()
_cleaned: list[bool] = []
_session: contextvars.ContextVar[str] = contextvars.ContextVar("danyapi_tool_trace_session", default="")


def bind_session(value: str | None) -> None:
    _session.set(value or "")


def capture_enabled() -> bool:
    return os.environ.get(CAPTURE_ENV, "").strip().lower() in _TRUE_MODES


def trace_mode() -> str | None:
    if not capture_enabled():
        return None
    raw = os.environ.get(TRACE_ENV, "").strip().lower()
    if not raw or raw in _ON_MODES:
        return "file"
    if raw in _OFF_MODES:
        return None
    if raw in _STDERR_MODES:
        return "stderr"
    _warn_once(f"unknown {TRACE_ENV}={raw!r}, writing to files")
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


_warned: set[str] = set()


def _warn_once(message: str) -> None:
    if message in _warned:
        return
    _warned.add(message)
    logger.warning("%s", message)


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
    stamp = time.time()
    seconds = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stamp))
    return f"{seconds}.{int(stamp * 1000) % 1000:03d}"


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


def _write(path: Path, payload: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if nofollow:
        flags |= nofollow
    try:
        fd = os.open(path, flags, 0o600)
    except OSError:
        return
    try:
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(payload)
    except OSError:
        return
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _cleanup(base: Path) -> None:
    if _cleaned:
        return
    _cleaned.append(True)
    cutoff = time.time() - RETENTION_DAYS * 86400
    try:
        entries = list(base.iterdir())
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith("tool-trace-"):
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink()
        except OSError:
            continue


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
        "session": _session.get(),
        "request_id": get_request_id(),
        "data": data,
    }
    try:
        line = json.dumps(record, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        line = json.dumps({"ts": record["ts"], "event": event, "stage": stage, "provider": provider, "data": {"error": "unserializable"}})
    if len(line.encode("utf-8")) > MAX_EVENT_BYTES:
        line = json.dumps(
            {
                "ts": record["ts"],
                "event": event,
                "stage": stage,
                "provider": provider,
                "pid": record["pid"],
                "session": record["session"],
                "request_id": record["request_id"],
                "data": {"error": "event too large", "bytes": len(line.encode("utf-8"))},
            }
        )
    if mode == "stderr":
        with _write_lock:
            try:
                sys.stderr.write(line + "\n")
            except (OSError, ValueError):
                return
        return
    with _write_lock:
        jsonl, text = target_paths()
        if not jsonl.parent.exists():
            try:
                jsonl.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            except OSError:
                return
        _cleanup(jsonl.parent)
        _rotate(jsonl)
        _rotate(text)
        _write(jsonl, line + "\n")
        _write(text, f"{record['ts']} {provider} {event}/{stage} {line}\n")


def register_call(call_id: str, name: str, arguments: Any) -> None:
    if not call_id:
        return
    entry = {"name": name, "arguments": truncate_preview(arguments)}
    with _state_lock:
        _registry[call_id] = entry
        _registry.move_to_end(call_id)
        while len(_registry) > REGISTRY_MAX:
            _registry.popitem(last=False)


def lookup_call(call_id: str) -> dict[str, Any] | None:
    if not call_id:
        return None
    with _state_lock:
        entry = _registry.get(call_id)
        return dict(entry) if entry else None


def _result_seen(key: tuple[str, str, str]) -> bool:
    with _state_lock:
        if key in _results:
            _results.move_to_end(key)
            return True
        _results[key] = None
        while len(_results) > RESULT_CACHE_MAX:
            _results.popitem(last=False)
        return False


def reset() -> None:
    with _state_lock:
        _registry.clear()
        _results.clear()


def _call_field(call: Any, key: str) -> Any:
    if isinstance(call, dict):
        return call.get(key)
    return getattr(call, key, None)


def _schema_map(tool_schemas: Any) -> dict[str, Any] | None:
    if not isinstance(tool_schemas, dict) or not tool_schemas:
        return None
    try:
        encoded = json.dumps(tool_schemas, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return None
    if len(encoded) > MAX_SCHEMA_CHARS:
        return None
    try:
        decoded = json.loads(encoded)
    except ValueError:
        return None
    return decoded if isinstance(decoded, dict) else None


def capture_parse(provider: str, raw: str, parsed: Any, tool_schemas: Any = None, error: str | None = None) -> None:
    mode = trace_mode()
    if mode is None:
        return
    calls: list[Any] = []
    wrapper = ""
    if parsed is not None:
        try:
            calls = list(parsed[0] or [])
            wrapper = parsed[1] or ""
        except (TypeError, IndexError, KeyError):
            calls = []
    schemas = list(tool_schemas) if isinstance(tool_schemas, dict) else []
    _emit(
        "parse",
        "raw",
        provider,
        {
            "chars": len(raw or ""),
            "schemas": schemas,
            "schema_map": _schema_map(tool_schemas),
            "text": truncate_preview(raw),
            "raw": mask_secrets(raw or "")[:MAX_RAW_CHARS],
        },
        mode,
    )
    entries: list[dict[str, Any]] = []
    for call in calls:
        call_id = _call_field(call, "id") or ""
        name = _call_field(call, "name") or ""
        arguments = _call_field(call, "arguments")
        register_call(call_id, name, arguments)
        entries.append({"id": call_id, "name": name, "arguments": truncate_preview(arguments)})
    summary: dict[str, Any] = {"count": len(entries), "calls": entries, "wrapper": truncate_preview(wrapper)}
    if error:
        summary["error"] = error
    _emit("parse", "parsed", provider, summary, mode)
    if entries:
        formatted = {
            "role": "assistant",
            "tool_calls": [{"id": item["id"], "type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}} for item in entries],
        }
        _emit("parse", "formatted", provider, {"message": formatted}, mode)
        _emit("parse", "dispatch", provider, {"ids": [item["id"] for item in entries]}, mode)
    elif raw:
        _emit("parse", "unparsed", provider, {"error": error or "unparsed", "text": truncate_preview(raw)}, mode)


def capture_fix(provider: str, before: Any, after: Any) -> None:
    mode = trace_mode()
    if mode is None:
        return
    try:
        before_map = {str(item[0]): item[1] for item in before}
        after_map = {str(item[0]): item[1] for item in after}
    except (TypeError, IndexError, KeyError):
        return
    renamed = [{"id": key, "from": value, "to": after_map[key]} for key, value in before_map.items() if key in after_map and after_map[key] != value]
    dropped = [key for key in before_map if key not in after_map]
    if not renamed and not dropped:
        return
    _emit("fix", "calls", provider, {"renamed": renamed, "dropped": dropped}, mode)


def capture_trim(provider: str, kind: str, kept: int, total: int) -> None:
    mode = trace_mode()
    if mode is None or kept >= total:
        return
    _emit("trim", kind, provider, {"kept": kept, "total": total, "dropped": total - kept}, mode)


def capture_prompt(provider: str, messages: Any, tools: Any, tool_choice: Any, prompt: str, tool_mode: bool) -> None:
    mode = trace_mode()
    if mode is None:
        return
    try:
        count = len(messages) if messages is not None else 0
    except TypeError:
        count = 0
    tool_count = len(tools) if isinstance(tools, list) else 0
    choice = tool_choice if isinstance(tool_choice, str) else None
    data = {
        "messages": count,
        "tools": tool_count,
        "tool_choice": choice,
        "tool_mode": bool(tool_mode),
        "chars": len(prompt or ""),
        "text": truncate_preview(prompt),
    }
    _emit("prompt", "rendered", provider, data, mode)


def _message_field(msg: Any, key: str) -> Any:
    if isinstance(msg, dict):
        return msg.get(key)
    return getattr(msg, key, None)


def _content_digest(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError, RecursionError):
            text = str(value)
    masked = mask_secrets(text)
    digest = hashlib.blake2b(masked.encode("utf-8", "replace"), digest_size=16).hexdigest()
    return f"{len(masked)}:{digest}"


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
        text = truncate_preview(content)
        digest = _content_digest(content)
        if _result_seen((str(call_id), str(name), digest)):
            continue
        _emit("output", "result", provider, {"call_id": call_id, "name": name, "text": text}, mode)


def read_trace(
    path: Path | str | None = None,
    tail: int = 50,
    event: str | None = None,
    stage: str | None = None,
    provider: str | None = None,
) -> list[dict[str, Any]]:
    target = Path(path) if path else target_paths()[0]
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        if event and record.get("event") != event:
            continue
        if stage and record.get("stage") != stage:
            continue
        if provider and record.get("provider") != provider:
            continue
        records.append(record)
    if tail > 0:
        return records[-tail:]
    return records


def format_record(record: dict[str, Any]) -> str:
    stamp = record.get("ts") or ""
    provider = record.get("provider") or ""
    event = record.get("event") or ""
    stage = record.get("stage") or ""
    raw_data = record.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    head = f"{stamp} {provider} {event}/{stage}"
    if event == "parse" and stage == "parsed":
        calls = data.get("calls") or []
        names = ",".join(str(item.get("name")) for item in calls if isinstance(item, dict))
        return f"{head} count={data.get('count')} calls={names}"
    if event == "parse" and stage in ("unparsed", "raw"):
        return f"{head} {str(data.get('text') or '')[:120]!r}"
    if event == "output":
        return f"{head} {data.get('name') or data.get('call_id')}: {str(data.get('text') or '')[:120]!r}"
    if event == "prompt":
        return f"{head} messages={data.get('messages')} tools={data.get('tools')} mode={data.get('tool_mode')} chars={data.get('chars')}"
    if event in ("fix", "trim"):
        return f"{head} {json.dumps(data, ensure_ascii=False, default=str)[:160]}"
    return head


def stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "events": len(records),
        "raw": 0,
        "parsed": 0,
        "unparsed": 0,
        "unparsed_text": 0,
        "unparsed_suspicious": 0,
        "calls": 0,
        "fix": 0,
        "renamed": 0,
        "dropped": 0,
        "trim": 0,
        "trimmed": 0,
        "outputs": 0,
        "prompts": 0,
        "providers": {},
    }
    providers: dict[str, dict[str, int]] = summary["providers"]
    for record in records:
        event = record.get("event")
        stage = record.get("stage")
        raw_data = record.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
        provider = str(record.get("provider") or "")
        bucket = providers.setdefault(
            provider,
            {"raw": 0, "parsed": 0, "unparsed": 0, "unparsed_text": 0, "unparsed_suspicious": 0, "calls": 0, "fix": 0, "trim": 0, "outputs": 0},
        )
        if event == "parse" and stage == "raw":
            summary["raw"] += 1
            bucket["raw"] += 1
        elif event == "parse" and stage == "parsed":
            summary["parsed"] += 1
            bucket["parsed"] += 1
            calls = data.get("calls")
            if isinstance(calls, list):
                summary["calls"] += len(calls)
                bucket["calls"] += len(calls)
        elif event == "parse" and stage == "unparsed":
            summary["unparsed"] += 1
            bucket["unparsed"] += 1
            text = data.get("raw") or data.get("text") or ""
            kind = "unparsed_suspicious" if isinstance(text, str) and _UNPARSED_MARKER_RE.search(text) else "unparsed_text"
            summary[kind] += 1
            bucket[kind] += 1
        elif event == "fix":
            summary["fix"] += 1
            bucket["fix"] += 1
            renamed = data.get("renamed")
            dropped = data.get("dropped")
            summary["renamed"] += len(renamed) if isinstance(renamed, list) else 0
            summary["dropped"] += len(dropped) if isinstance(dropped, list) else 0
        elif event == "trim":
            summary["trim"] += 1
            bucket["trim"] += 1
            dropped = data.get("dropped")
            summary["trimmed"] += dropped if isinstance(dropped, int) else 0
        elif event == "output":
            summary["outputs"] += 1
            bucket["outputs"] += 1
        elif event == "prompt":
            summary["prompts"] += 1
    return summary


def format_stats(summary: dict[str, Any]) -> str:
    lines = [
        f"events {summary.get('events', 0)} raw {summary.get('raw', 0)} parsed {summary.get('parsed', 0)} unparsed {summary.get('unparsed', 0)}",
        f"unparsed text {summary.get('unparsed_text', 0)} suspicious {summary.get('unparsed_suspicious', 0)}",
        f"calls {summary.get('calls', 0)} fix {summary.get('fix', 0)} renamed {summary.get('renamed', 0)} dropped {summary.get('dropped', 0)}",
        f"trim {summary.get('trim', 0)} trimmed {summary.get('trimmed', 0)} outputs {summary.get('outputs', 0)} prompts {summary.get('prompts', 0)}",
    ]
    providers = summary.get("providers")
    if isinstance(providers, dict):
        for provider, counts in sorted(providers.items()):
            if not isinstance(counts, dict):
                continue
            lines.append(
                "{name}: raw={raw} parsed={parsed} unparsed={unparsed} text={utext} "
                "suspicious={ususp} calls={calls} fix={fix} trim={trim} outputs={outputs}".format(
                    name=provider or "-",
                    raw=counts.get("raw", 0),
                    parsed=counts.get("parsed", 0),
                    unparsed=counts.get("unparsed", 0),
                    utext=counts.get("unparsed_text", 0),
                    ususp=counts.get("unparsed_suspicious", 0),
                    calls=counts.get("calls", 0),
                    fix=counts.get("fix", 0),
                    trim=counts.get("trim", 0),
                    outputs=counts.get("outputs", 0),
                )
            )
    return "\n".join(lines)


def _replay_signature(items: Any, strict: bool) -> list[Any]:
    signature: list[Any] = []
    if not isinstance(items, list):
        return signature
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("name") or "")
            arguments = str(item.get("arguments") or "")
        else:
            name = str(getattr(item, "name", ""))
            arguments = str(getattr(item, "arguments", ""))
        signature.append((name, arguments) if strict else name)
    return signature


def replay(records: list[dict[str, Any]], provider: str | None = None, strict: bool = False) -> dict[str, Any]:
    from .callparse import parse_tool_calls

    matched = 0
    mismatched = 0
    skipped = 0
    errors = 0
    samples: list[dict[str, Any]] = []
    pending: dict[tuple[Any, Any], deque[dict[str, Any]]] = {}
    saved = os.environ.pop(CAPTURE_ENV, None)
    try:
        for record in records:
            if provider and record.get("provider") != provider:
                continue
            event = record.get("event")
            stage = record.get("stage")
            key = (record.get("pid"), record.get("request_id"))
            if event == "parse" and stage == "raw":
                pending.setdefault(key, deque()).append(record)
                continue
            if event != "parse" or stage != "parsed":
                continue
            queue = pending.get(key)
            if not queue:
                continue
            raw_record = queue.popleft()
            if not queue:
                pending.pop(key, None)
            raw_data = raw_record.get("data")
            raw: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
            parsed_data = record.get("data")
            parsed: dict[str, Any] = parsed_data if isinstance(parsed_data, dict) else {}
            text = raw.get("raw") or raw.get("text") or ""
            full_chars = raw.get("chars")
            if raw.get("error") or (isinstance(full_chars, int) and full_chars > len(text)):
                skipped += 1
                continue
            expected_calls = parsed.get("calls")
            expected = _replay_signature(expected_calls, strict)
            schemas = raw.get("schema_map")
            try:
                result = parse_tool_calls(str(text), schemas if isinstance(schemas, dict) else None, provider="replay")
            except Exception:
                errors += 1
                continue
            actual_calls = result[0] if result is not None else []
            actual = _replay_signature(actual_calls, strict)
            wrapper_ok = True
            if strict:
                wrapper_ok = str(result[1] if result is not None else "") == str(parsed.get("wrapper") or "")
            if actual == expected and wrapper_ok:
                matched += 1
            else:
                mismatched += 1
                if len(samples) < 10:
                    samples.append({"expected": expected, "actual": actual, "provider": record.get("provider")})
    finally:
        if saved is not None:
            os.environ[CAPTURE_ENV] = saved
    return {"matched": matched, "mismatched": mismatched, "skipped": skipped, "errors": errors, "samples": samples}


def dump_fixtures(records: list[dict[str, Any]], out_dir: Path | str) -> int:
    target = Path(out_dir)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        return 0
    written = 0
    for index, record in enumerate(records):
        if record.get("event") != "parse" or record.get("stage") != "raw":
            continue
        raw_data = record.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
        text = data.get("raw") or data.get("text")
        if not isinstance(text, str) or not text:
            continue
        provider = str(record.get("provider") or "trace").replace("/", "_")
        name = f"{provider}-{index:03d}.txt"
        try:
            (target / name).write_text(text, encoding="utf-8")
        except OSError:
            continue
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] not in ("tail", "stats", "replay", "fixtures") and not args_list[0].startswith("-"):
        args_list.insert(0, "tail")
    parser = argparse.ArgumentParser(prog="danyapi.tools.trace", description="Read, summarise, replay and export a tool call trace")
    parser.add_argument("command", nargs="?", default="tail", choices=("tail", "stats", "replay", "fixtures"))
    parser.add_argument("path", nargs="?", help="jsonl file, defaults to today's file")
    parser.add_argument("-n", "--tail", type=int, default=50, help="show the last N matching records, 0 for all")
    parser.add_argument("--event", help="filter by event, for example parse or output")
    parser.add_argument("--stage", help="filter by stage, for example raw or result")
    parser.add_argument("--provider", help="filter by provider")
    parser.add_argument("--strict", action="store_true", help="also compare arguments and the wrapper text")
    parser.add_argument("--out", default="trace-fixtures", help="output directory for the fixtures command")
    args = parser.parse_args(args_list)
    if args.command == "stats":
        print(format_stats(stats(read_trace(args.path, 0, provider=args.provider))))
        return 0
    if args.command == "replay":
        summary = replay(read_trace(args.path, 0, provider=args.provider), args.provider, strict=args.strict)
        print(f"matched {summary['matched']} mismatched {summary['mismatched']} skipped {summary['skipped']} errors {summary['errors']}")
        for sample in summary["samples"]:
            print(f"mismatch provider={sample['provider']} expected={sample['expected']} actual={sample['actual']}")
        return 0 if summary["mismatched"] == 0 and summary["errors"] == 0 else 1
    if args.command == "fixtures":
        written = dump_fixtures(read_trace(args.path, 0, provider=args.provider), args.out)
        print(f"wrote {written} fixtures to {args.out}")
        return 0 if written else 1
    for record in read_trace(args.path, args.tail, args.event, args.stage, args.provider):
        print(format_record(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
