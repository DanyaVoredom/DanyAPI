from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator
from typing import Any

from .common import _ARGS_ALIASES, _FENCE_CLOSE, _FENCE_OPEN_RE, _NAME_ALIASES, ToolCall


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith(_FENCE_CLOSE):
        return stripped
    open_match = _FENCE_OPEN_RE.match(stripped)
    body_start = open_match.end() if open_match is not None else len(stripped)
    close = len(stripped) - len(_FENCE_CLOSE)
    if close < body_start or not stripped.startswith(_FENCE_CLOSE, close):
        return stripped
    if close > body_start and stripped[close - 1] == "\n":
        close -= 1
    return stripped[body_start:close].strip()


_MAX_FIX_DEPTH = 200

_TRAILING_COMMA_RE = re.compile(r",\s*[}\]]")


def _strip_trailing_commas(text: str) -> str:
    if _TRAILING_COMMA_RE.search(text) is None:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    quote = ""
    escaped = False
    while i < n:
        ch = text[i]
        if quote:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = ""
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}],":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _normalize_single_quotes(text: str) -> str:
    if "'" not in text:
        return text
    out: list[str] = []
    in_double = False
    in_single = False
    escaped = False
    for ch in text:
        if in_double:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if escaped:
                if ch == "'":
                    out.append("'")
                elif ch == '"':
                    out.append('\\"')
                elif ch == "\\":
                    out.append("\\\\")
                elif ch in "ntrbfu/":
                    out.append("\\" + ch)
                else:
                    out.append("\\\\" + ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                out.append('"')
                in_single = False
            elif ch == '"':
                out.append('\\"')
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
            continue
        if ch == '"':
            in_double = True
            out.append(ch)
        elif ch == "'":
            in_single = True
            out.append('"')
        else:
            out.append(ch)
    return "".join(out)


_NUMBER_RE = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")
_SEPARATED_NUMBER_RE = re.compile(r"-?\d[\d_]*(\.\d[\d_]*)?([eE][+-]?\d[\d_]*)?")
_NON_FINITE_RE = re.compile(r"[+-]?(nan|inf(inity)?)", re.IGNORECASE)
_BARE_LITERALS = frozenset({"true", "false", "null"})
_TRUE_LITERALS = frozenset({"true", "yes", "on", "1"})
_FALSE_LITERALS = frozenset({"false", "no", "off", "0"})


def _coerce_bool_literal(value: str) -> bool | None:
    low = value.strip().casefold()
    if low in _TRUE_LITERALS:
        return True
    if low in _FALSE_LITERALS:
        return False
    return None


def _canonical_number(token: str) -> str:
    if "_" not in token:
        return token
    return token.replace("_", "")


def _is_bare_literal(token: str) -> bool:
    if token.lower() in _BARE_LITERALS:
        return True
    if _NON_FINITE_RE.fullmatch(token) is not None:
        return True
    if _NUMBER_RE.fullmatch(token) is not None:
        return True
    return _SEPARATED_NUMBER_RE.fullmatch(token) is not None


_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")


def _url_like_after(text: str, i: int) -> bool:
    fragment = text[i : i + 32]
    if not fragment:
        return False
    if fragment.startswith("://"):
        return True
    if _URL_SCHEME_RE.match(fragment):
        return True
    if fragment[0] == ":":
        rest = fragment[1:]
        for k, ch in enumerate(rest):
            if k >= 16:
                break
            if ch in "{}[],\"'\\ \t\r\n":
                if ch in "[],":
                    return False
                break
        else:
            return rest[:1].isdigit() or rest[:1] == "/"
        return False
    return False


def _normalize_bare_json(text: str) -> str | None:
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escaped = False
    prev: str = ""
    changed = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            prev = '"'
            out.append(ch)
            i += 1
            continue
        if ch.isspace():
            out.append(ch)
            i += 1
            continue
        if ch in "{[":
            prev = ch
            out.append(ch)
            i += 1
            continue
        if ch in "}]":
            prev = ch
            out.append(ch)
            i += 1
            continue
        if ch in ":,":
            prev = ch
            out.append(ch)
            i += 1
            continue
        start = i
        while i < n and (text[i].isalnum() or text[i] in "_-+."):
            i += 1
        token = text[start:i]
        if not token:
            prev = ch
            out.append(ch)
            i += 1
            continue
        j = i
        while j < n and text[j].isspace():
            j += 1
        nxt = text[j] if j < n else ""
        if prev in ("{", "[", ",") and nxt == ":":
            if _url_like_after(text, j):
                end = j
                while end < n and not text[end].isspace() and text[end] not in ",}]":
                    end += 1
                out.append(json.dumps(text[start:end], ensure_ascii=False))
                prev = '"'
                i = end
                changed = True
                continue
            out.append('"')
            out.append(token)
            out.append('"')
            prev = '"'
            i = j
            changed = True
            continue
        if prev == ":" and not _is_bare_literal(token):
            end = i
            while end < n and not text[end].isspace() and text[end] not in ",}]":
                end += 1
            if _URL_SCHEME_RE.match(text[start:end]):
                while end < n and text[end] == "," and end + 1 < n and text[end + 1] not in ' \t\r\n"{}[]':
                    end += 1
                    while end < n and not text[end].isspace() and text[end] not in "}]":
                        end += 1
            out.append(json.dumps(text[start:end], ensure_ascii=False))
            prev = '"'
            i = end
            changed = True
            continue
        if prev in ("[", ",") and nxt in (",", "]") and not _is_bare_literal(token):
            out.append('"')
            out.append(token)
            out.append('"')
            prev = '"'
            changed = True
            continue
        if _is_bare_literal(token):
            canonical = _canonical_number(token)
            if canonical != token:
                token = canonical
                changed = True
        prev = token
        out.append(token)
    if not changed:
        return None
    return "".join(out)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite json constant: {name}")


def _reject_overflow(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite json number: {value}")
    return number


def _keep_first_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key not in result:
            result[key] = value
    return result


def _json_loads(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_reject_overflow,
        object_pairs_hook=_keep_first_pairs,
    )


def _duplicate_keys(text: str) -> list[str]:
    for candidate in _json_candidates(text.strip()):
        found: list[str] = []

        def hook(pairs: list[tuple[str, Any]], found: list[str] = found) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    found.append(key)
                else:
                    result[key] = value
            return result

        try:
            json.loads(candidate, object_pairs_hook=hook)
        except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
            continue
        return found
    return []


def _json_candidates(text: str) -> Iterator[str]:
    yield text
    no_trailing = _strip_trailing_commas(text)
    if no_trailing != text:
        yield no_trailing
    normalized = _normalize_single_quotes(no_trailing)
    if normalized != no_trailing:
        yield normalized
    bare = _normalize_bare_json(normalized)
    if bare is None or bare == normalized:
        yield from _unbalanced_candidates(normalized)
        return
    yield bare
    yield from _unbalanced_candidates(bare)
    yield from _unbalanced_candidates(normalized)


def _unbalanced_candidates(text: str) -> Iterator[str]:
    fixed = _fix_unbalanced_json(text)
    if fixed is None or fixed == text:
        return
    yield fixed
    trimmed = _strip_trailing_commas(fixed)
    if trimmed != fixed:
        yield trimmed


def _loads_lenient(text: str) -> Any:
    text = text.strip()
    for candidate in _json_candidates(text):
        try:
            return _json_loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
            continue
    raise ValueError("invalid json")


def _fix_unbalanced_json(text: str) -> str | None:
    stack: list[str] = []
    insert_before: dict[int, int] = {}
    drop: set[int] = set()
    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            if len(stack) >= _MAX_FIX_DEPTH:
                return None
            stack.append(ch)
        elif ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
            else:
                drop.add(i)
        elif ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()
            elif stack:
                count = 0
                while stack and stack[-1] != "[":
                    count += 1
                    stack.pop()
                insert_before[i] = count
                if stack:
                    stack.pop()
                else:
                    drop.add(i)
            else:
                drop.add(i)

    if not insert_before and not drop and not stack and not in_string:
        return None

    result: list[str] = []
    for i, ch in enumerate(text):
        if i in insert_before:
            result.append("}" * insert_before[i])
        if i in drop:
            continue
        result.append(ch)
    if in_string:
        if escaped:
            result.append("\\")
        result.append('"')
    result.append("".join("}" if opening == "{" else "]" for opening in reversed(stack)))
    return "".join(result)


def _balanced_json(text: str, start: int | None = None) -> tuple[int, int] | None:
    if start is None:
        start = text.find("{")
    if start == -1 or text[start] != "{":
        return None
    depth = 0
    quote = ""
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = ""
            continue
        if ch == '"' or ch == "'":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, i
    return None


_MAX_EXTRACT_CANDIDATES = 8


def _extract_json_object(text: str) -> tuple[dict, int, int] | None:
    if not isinstance(text, str):
        return None
    stripped = _strip_fences(text)
    search = 0
    for _ in range(_MAX_EXTRACT_CANDIDATES):
        start = stripped.find("{", search)
        if start == -1:
            return None
        search = start + 1
        bounds = _balanced_json(stripped, start)
        if bounds is None:
            continue
        try:
            obj = _loads_lenient(stripped[bounds[0] : bounds[1] + 1])
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj, bounds[0], bounds[1]
    return None


_CALL_META_KEYS = frozenset({"id", "type", "index", "function", "tool_calls", "calls", "_calls", "function_call"})
_CONSUMED_CALL_KEYS = _CALL_META_KEYS | frozenset(_NAME_ALIASES) | frozenset(_ARGS_ALIASES)


def _leftover_arguments(item: dict) -> dict[str, Any] | None:
    leftover = {key: value for key, value in item.items() if isinstance(key, str) and key not in _CONSUMED_CALL_KEYS}
    return leftover or None


def _call_item_fields(item: dict) -> tuple[Any, Any]:
    fn = item.get("function")
    if isinstance(fn, dict):
        name: Any = fn.get("name")
        arguments: Any = fn.get("arguments")
    else:
        name = None
        arguments = None
    if not isinstance(name, str) or not name:
        name = item.get("name")
        if not isinstance(name, str) or not name:
            for key in _NAME_ALIASES[1:]:
                candidate = item.get(key)
                if isinstance(candidate, str) and candidate:
                    name = candidate
                    break
    if arguments is None:
        arguments = item.get("arguments")
        if arguments is None:
            for key in _ARGS_ALIASES[1:]:
                candidate = item.get(key)
                if candidate is not None:
                    arguments = candidate
                    break
    if arguments is None:
        arguments = _leftover_arguments(item)
    if arguments is None:
        arguments = {}
    return name, arguments


def _extract_one_call(item: Any) -> ToolCall | None:
    if not isinstance(item, dict):
        return None
    name, arguments = _call_item_fields(item)
    if not isinstance(name, str) or not name:
        return None
    return ToolCall.create(name, arguments)


def _is_jsonish_arguments(value: Any) -> bool:
    if isinstance(value, dict):
        return True
    if isinstance(value, str):
        stripped = value.strip()
        return stripped.startswith(("{", "[")) if stripped else True
    return False


def _extract_wrapped_calls(obj: dict) -> list[ToolCall] | None:
    calls: list[ToolCall] = []
    raw = obj.get("tool_calls")
    if raw is None:
        raw = obj.get("calls")
    if raw is None:
        raw = obj.get("_calls")
    if isinstance(raw, list):
        for item in raw:
            call = _extract_one_call(item)
            if call is not None:
                calls.append(call)
    elif isinstance(raw, dict):
        call = _extract_one_call(raw)
        if call is not None:
            calls.append(call)
    if not calls:
        legacy = obj.get("function_call")
        if isinstance(legacy, dict):
            call = _extract_one_call(legacy)
            if call is not None:
                calls.append(call)
    return calls or None


def _extract_calls(obj: dict, is_known: Callable[[str], bool] | None = None) -> list[ToolCall] | None:
    if not isinstance(obj, dict):
        return None
    calls = _extract_wrapped_calls(obj)
    if calls is not None:
        return calls
    name, arguments = _call_item_fields(obj)
    if not isinstance(name, str) or not name or not _is_jsonish_arguments(arguments):
        return None
    if is_known is not None and not is_known(name):
        return None
    return [ToolCall.create(name, arguments)]


_XML_ENTITY_RE = re.compile(r"&(amp|lt|gt|quot|apos);")
_XML_ENTITY_MAP = {"lt": "<", "gt": ">", "quot": '"', "apos": "'", "amp": "&"}


def _unescape_xml(text: str) -> str:
    return _XML_ENTITY_RE.sub(lambda m: _XML_ENTITY_MAP.get(m.group(1), m.group(0)), text)


def _coerce_scalar(value: str, json_type: Any) -> Any:
    if not isinstance(value, str):
        return value
    if json_type in ("integer", "number"):
        try:
            return int(value)
        except ValueError:
            pass
        try:
            number = float(value)
        except ValueError:
            return value
        if not math.isfinite(number):
            return value
        if json_type == "integer":
            return int(number) if number.is_integer() else value
        return number
    if json_type == "boolean":
        coerced = _coerce_bool_literal(value)
        return coerced if coerced is not None else value
    if json_type == "null":
        return None
    return value
