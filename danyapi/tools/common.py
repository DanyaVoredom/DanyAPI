from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

_ARGS_ALIASES = ("arguments", "args", "params", "parameters", "input")
_NAME_ALIASES = ("name", "tool", "action", "tool_name", "call")
_JSON_TYPE_ATTRS = frozenset({"string", "boolean", "integer", "number", "object", "array", "null"})
_TAG_ATTR_MAX = 512
_INF = float("inf")
_MAX_SAFE_DEPTH = 64

_FENCES_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^```[a-zA-Z0-9_-]*[ \t]*\r?\n?")
_FENCE_CLOSE = "```"
_XML_PARAM_RE = re.compile(
    rf'<\s*parameter\b[^>]{{0,{_TAG_ATTR_MAX}}}?\bname\s*=\s*(["\'])([^"\']+)\1[^>]{{0,{_TAG_ATTR_MAX}}}?>'
    r"(.*?)"
    r"(?:</\s*parameter\s*>|(?=</?\s*(?:tool\s+calls|tool_calls|tool_call|function_calls|function_call|calls|invoke|parameter)\b)|$)",
    re.DOTALL | re.IGNORECASE,
)
_XML_ATTR_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_.-]*)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+)", re.IGNORECASE)
_XML_NESTED_RE = re.compile(r"<[a-zA-Z_]")
_XML_WRAPPER_CLOSE_RE = re.compile(r"</(?:tool\s+calls|tool_calls|tool_call|function_calls|function_call|tools|calls|_calls)\s*>", re.IGNORECASE)
_XML_STRAY_TOOL_CLOSE_RE = re.compile(
    r"</\s*(?:invoke|toolinvoke|tool_invoke|use_tool|tool_use|call|function|tool)\s*>",
    re.IGNORECASE,
)
_XML_TOOL_NAMES = r"invoke|toolinvoke|tool_invoke|use_tool|tool_use|call|function|tool"
_TOOL_TAG_NAMES = frozenset(name.strip().lower() for name in _XML_TOOL_NAMES.split("|"))


def _json_safe(value: Any, depth: int = 0) -> Any:
    if isinstance(value, float):
        return value if value == value and value not in (_INF, -_INF) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if depth >= _MAX_SAFE_DEPTH:
        return None
    if isinstance(value, dict):
        return {(key if isinstance(key, str) else str(key)): _json_safe(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth + 1) for item in value]
    return str(value)


def dumps_arguments(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if not text.isascii():
            text.encode("utf-8")
        return text
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError):
        pass
    try:
        return json.dumps(_json_safe(value), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError):
        return json.dumps({"value": str(type(value).__name__)})


_XML_TOOL_SELFCLOSE_RE = re.compile(
    rf"<(?:invoke|toolinvoke|tool_invoke|use_tool|tool_use|call|function|tool)\b([^>]{{0,{_TAG_ATTR_MAX}}}?)/>",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_TAG_RE = re.compile(rf"</?\s*parameter\b[^>]{{0,{_TAG_ATTR_MAX}}}?>", re.IGNORECASE)
_XML_NAME_ATTR_RE = re.compile(r"\bname\s*=\s*([\"']?)([^\s>\"']+)\1", re.IGNORECASE)
_XML_NAME_ATTR_STRIP_RE = re.compile(r"\bname\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE)
_XML_TOOL_CALL_BLOCK_RE = re.compile(
    r"<(?:tool_call|function_call)>(.*?)</(?:tool_call|function_call)>",
    re.DOTALL | re.IGNORECASE,
)
_XML_TOOL_CALL_BLOCK_OPEN_RE = re.compile(r"<(?:tool_call|function_call)>", re.IGNORECASE)
_XML_TOOL_CALL_BLOCK_CLOSE_RE = re.compile(r"</(?:tool_call|function_call)>", re.IGNORECASE)
_XML_CHILD_NAME_RE = re.compile(r"<name\b[^>]*>(.*?)</name\s*>", re.DOTALL | re.IGNORECASE)


def _iter_tool_call_blocks(text: str) -> Iterator[tuple[int, int, str]]:
    pos = 0
    while True:
        open_match = _XML_TOOL_CALL_BLOCK_OPEN_RE.search(text, pos)
        if open_match is None:
            return
        close = _XML_TOOL_CALL_BLOCK_CLOSE_RE.search(text, open_match.end())
        if close is None:
            return
        yield open_match.start(), close.end(), text[open_match.end() : close.start()]
        pos = close.end()


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str

    @classmethod
    def _normalise_arguments(cls, name: str, arguments: Any) -> Any:
        if not isinstance(arguments, dict) or name.strip().casefold() != "edit":
            return arguments
        coerced: dict | None = None
        for key in ("oldString", "newString"):
            if key in arguments and not isinstance(arguments[key], str):
                if coerced is None:
                    coerced = dict(arguments)
                coerced[key] = dumps_arguments(arguments[key])
        return arguments if coerced is None else coerced

    @classmethod
    def create(cls, name: str, arguments: Any) -> ToolCall:
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        if not isinstance(name, str):
            name = str(name)
        else:
            stripped = name.strip()
            if stripped:
                name = stripped
        arguments = cls._normalise_arguments(name, arguments)
        if isinstance(arguments, str):
            args_text = arguments
            if not args_text.strip():
                args_text = "{}"
            elif not args_text.isascii():
                try:
                    args_text.encode("utf-8")
                except UnicodeEncodeError:
                    try:
                        parsed = json.loads(args_text)
                    except (ValueError, RecursionError):
                        parsed = None
                    if isinstance(parsed, (dict, list)):
                        args_text = dumps_arguments(parsed)
                    else:
                        args_text = dumps_arguments(arguments)
        elif isinstance(arguments, dict) or arguments is not None:
            args_text = dumps_arguments(arguments)
        else:
            args_text = "{}"
        return cls(call_id, name, args_text)


def _dedupe_calls(calls: list[ToolCall]) -> tuple[list[ToolCall], list[ToolCall]]:
    seen: set[tuple[str, str]] = set()
    unique: list[ToolCall] = []
    dropped: list[ToolCall] = []
    for call in calls:
        key = (call.name, call.arguments)
        if key in seen:
            dropped.append(call)
            continue
        seen.add(key)
        unique.append(call)
    return unique, dropped


def _unwrap_self_named(
    arguments: dict[str, Any],
    tool_name: str | None,
    param_types: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not arguments or not tool_name:
        return arguments
    target = tool_name.casefold()
    for key in list(arguments):
        if not isinstance(key, str) or key.casefold() != target:
            continue
        nested = arguments.pop(key)
        if isinstance(nested, dict):
            for nested_key, nested_value in nested.items():
                if nested_key not in arguments:
                    arguments[nested_key] = nested_value
        elif param_types is not None and key not in param_types:
            continue
        else:
            arguments[key] = nested
        break
    return arguments


def _tool_function(tool: Any) -> dict | None:
    if not isinstance(tool, dict):
        return None
    if "function" in tool:
        fn = tool["function"]
        return fn if isinstance(fn, dict) else None
    if isinstance(tool.get("name"), str):
        return tool
    return None
