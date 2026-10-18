from __future__ import annotations

import re

from .common import ToolCall

_LT = "<"
_GT = ">"
_SLASH = "/"

_TAG_RE = re.compile(
    _LT + r"(?P<close>/?)\s*(?:[|]|[^\x00-\x7f]){0,8}\s*[Dd][Ss][Mm][Ll]\s*(?:[|]|[^\x00-\x7f]){0,8}"
    r"\s*(?P<name>[a-zA-Z_][a-zA-Z0-9_-]*)(?P<attrs>[^" + _LT + _GT + r"]*)" + _GT,
)
_ATTR_MARKER_RE = re.compile("^\\s*[" + re.escape("|\u00a6\u01c0\u01c1\u05c0\u2016\u2223\u2502\u2551\u2758\ufe31\uff5c") + "]{1,8}")
_INVOKE_ALIASES = frozenset({"inv", "invok", "invoke", "invoike", "invokee"})
_HEAD_RE = re.compile(r"^\s*invoke\b(?!\s*=)", re.IGNORECASE)


def _open(name: str, attrs: str) -> str:
    return _LT + name + attrs + _GT


def _close(name: str) -> str:
    return _LT + _SLASH + name + _GT


def _looks_toolish(text: str) -> bool:
    lowered = text.lower()
    return "dsml" in lowered or "invoke" in lowered or "parameter" in lowered


def _canonical(name: str) -> str | None:
    lowered = name.casefold()
    if lowered == "parameter":
        return "parameter"
    if lowered in _INVOKE_ALIASES:
        return "invoke"
    return None


def repair_tool_text(text: str) -> str:
    if not text or not _looks_toolish(text):
        return text
    out: list[str] = []
    stack: list[str] = []
    pos = 0
    changed = False
    for match in _TAG_RE.finditer(text):
        canonical = _canonical(match.group("name"))
        if canonical is None:
            continue
        closing = bool(match.group("close"))
        out.append(text[pos : match.start()])
        pos = match.end()
        changed = True
        if closing:
            if canonical not in stack:
                continue
            while stack and stack[-1] != canonical:
                out.append(_close(stack.pop()))
            stack.pop()
            out.append(_close(canonical))
            continue
        attrs = _ATTR_MARKER_RE.sub("", match.group("attrs"), count=1)
        if attrs and not attrs[0].isspace() and not attrs.startswith("/"):
            attrs = " " + attrs
        self_closing = attrs.rstrip().endswith("/")
        if canonical == "invoke":
            attrs = _HEAD_RE.sub("", attrs, count=1)
            while stack and stack[-1] == "parameter":
                out.append(_close("parameter"))
                stack.pop()
            if stack and stack[-1] == "invoke":
                out.append(_close("invoke"))
                stack.pop()
        if self_closing:
            out.append(_open(canonical, attrs))
            continue
        stack.append(canonical)
        out.append(_open(canonical, attrs))
    if not changed:
        return text
    out.append(text[pos:])
    for name in reversed(stack):
        out.append(_close(name))
    return "".join(out)


def clean_calls(calls: list[ToolCall]) -> list[ToolCall]:
    seen: set[tuple[str, str]] = set()
    unique: list[ToolCall] = []
    for call in calls:
        name = call.name.strip()
        if not name:
            continue
        key = (name, call.arguments)
        if key in seen:
            continue
        seen.add(key)
        unique.append(call if call.name == name else ToolCall(call.id, name, call.arguments))
    return unique


def repair_tool_calls(
    text: str,
    tool_schemas: dict | None = None,
    tool_details: dict | None = None,
    fix_mode: str | None = None,
):
    from .callparse import parse_tool_calls

    repaired = repair_tool_text(text)
    result = parse_tool_calls(repaired, tool_schemas, tool_details, fix_mode)
    if result is None:
        return None
    calls, wrapper = result
    return clean_calls(calls), wrapper
