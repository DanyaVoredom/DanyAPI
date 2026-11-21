from __future__ import annotations

import re
import threading
from functools import lru_cache
from typing import Any

from .dsml import _XML_HTML_TAGS

TOOL_STREAM_TAGS = (
    "tool_calls",
    "tool calls",
    "tool_call",
    "function_calls",
    "function_call",
    "functions",
    "function",
    "tools",
    "calls",
    "_calls",
    "toolinvoke",
    "tool_invoke",
    "use_tool",
    "tool_use",
    "invoke",
    "call",
    "action",
    "run",
)

TOOL_STREAM_JSON_KEYS = (
    "tool_calls",
    "calls",
    "_calls",
    "function_call",
    "tool_name",
    "name",
    "tool",
    "action",
    "call",
)

TOOL_STREAM_JSON_SHARED_KEYS = ("tool_calls", "calls", "_calls", "function_call", "tool_name")
TOOL_STREAM_JSON_NAMED_KEYS = ("name", "tool", "action", "call")

_YAML_LITERAL_MARKER = "tool_calls:"

TOOL_STREAM_MARKERS = tuple([f'{{"{key}"' for key in TOOL_STREAM_JSON_KEYS] + [f"<{tag}" for tag in TOOL_STREAM_TAGS] + [_YAML_LITERAL_MARKER, "[{"])

TOOL_STREAM_MARKER_MAX = max(len(marker) for marker in TOOL_STREAM_MARKERS)

_MARKER_PREFIXES = frozenset(marker[:size] for marker in TOOL_STREAM_MARKERS for size in range(1, len(marker) + 1))
_JSON_KEY_PREFIXES = frozenset(key[:size] for key in TOOL_STREAM_JSON_KEYS for size in range(1, len(key) + 1))

_TOOL_STREAM_TAG_RE = re.compile(
    r"<\s*/?\s*(?:" + "|".join(TOOL_STREAM_TAGS) + r")\b[^<>]*>",
    re.IGNORECASE,
)
_TOOL_STREAM_JSON_RE = re.compile(r"\{\s*['\"]?(?:" + "|".join(TOOL_STREAM_JSON_KEYS) + r")['\"]?\s*:")
_TOOL_STREAM_ARRAY_RE = re.compile(r"\[\s*\{")
_TOOL_STREAM_YAML_RE = re.compile(r"tool_calls\s*:")
_TOOL_STREAM_NAME_ATTR_RE = re.compile(
    r"<\s*/?\s*(?!(?:" + "|".join(sorted(_XML_HTML_TAGS)) + r")\b)[A-Za-z_][^<>]*?\bname\s*=",
    re.IGNORECASE,
)
_DSML_STREAM_START = re.compile(
    r"<\s*/?\s*(?:[|]|[^\x00-\x7f]){1,8}\s*DSML\s*(?:[|]|[^\x00-\x7f]){1,8}",
    re.IGNORECASE | re.DOTALL,
)
_BOUNDARY_SCAN_RE = re.compile(r"[{\[<>\n]")
_TAG_NAME_RUN_RE = re.compile(r"[A-Za-z0-9_.-]{1,256}")
_TAG_HOLD_PREFIXES = frozenset(tag[:size] for tag in TOOL_STREAM_TAGS for size in range(1, len(tag) + 1))
_NAMED_JSON_MARKERS = tuple(f'{{"{key}"' for key in TOOL_STREAM_JSON_NAMED_KEYS)
_MARKER_GROUPS: dict[str, tuple[str, ...]] = {}
_SHARED_MARKER_GROUPS: dict[str, tuple[str, ...]] = {}
for _marker in TOOL_STREAM_MARKERS:
    _MARKER_GROUPS[_marker[0]] = (*_MARKER_GROUPS.get(_marker[0], ()), _marker)
    if _marker not in _NAMED_JSON_MARKERS:
        _SHARED_MARKER_GROUPS[_marker[0]] = (*_SHARED_MARKER_GROUPS.get(_marker[0], ()), _marker)
_PREFIX_BY_LEN: dict[int, tuple[str, ...]] = {}
for _size in range(1, TOOL_STREAM_MARKER_MAX + 1):
    _found = tuple(sorted(prefix for prefix in _MARKER_PREFIXES if len(prefix) == _size))
    if _found:
        _PREFIX_BY_LEN[_size] = _found


_MARKER_GROUPS_ITEMS = tuple(_MARKER_GROUPS.items())
_SHARED_MARKER_GROUPS_ITEMS = tuple(_SHARED_MARKER_GROUPS.items())


def _marker_groups(names: tuple[str, ...]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return _SHARED_MARKER_GROUPS_ITEMS if names else _MARKER_GROUPS_ITEMS


@lru_cache(maxsize=64)
def _json_marker_pattern(names: tuple[str, ...]) -> re.Pattern[str]:
    if not names:
        return _TOOL_STREAM_JSON_RE
    shared = "|".join(TOOL_STREAM_JSON_SHARED_KEYS)
    named = "|".join(TOOL_STREAM_JSON_NAMED_KEYS)
    escaped = "|".join(re.escape(name) for name in names)
    return re.compile(
        rf"\{{\s*['\"]?(?:(?:{shared})['\"]?\s*:|(?:{named})['\"]?\s*:\s*['\"]?(?:{escaped})(?![A-Za-z0-9_.-]))",
        re.IGNORECASE,
    )


@lru_cache(maxsize=64)
def _stream_patterns(names: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    patterns = [
        _TOOL_STREAM_TAG_RE,
        _json_marker_pattern(names),
        _TOOL_STREAM_ARRAY_RE,
        _TOOL_STREAM_NAME_ATTR_RE,
    ]
    if names:
        escaped = "|".join(re.escape(name) for name in names)
        patterns.append(re.compile(rf"<\s*/?\s*(?:{escaped})(?=[\s/>])", re.IGNORECASE))
    return tuple(patterns)


def _line_head(text: str, pos: int) -> int:
    while pos > 0 and text[pos - 1] in " \t":
        pos -= 1
    return pos if pos == 0 or text[pos - 1] == "\n" else -1


_BOUNDARY_LOOKAHEAD = 64


def _boundary_earlier(text: str, start: int, limit: int, names: tuple[str, ...]) -> bool:
    end = min(len(text), limit + _BOUNDARY_LOOKAHEAD)
    for pattern in _stream_patterns(names):
        match = pattern.search(text, start, end)
        if match is not None and match.start() < limit:
            return True
    match = _DSML_STREAM_START.search(text, start, end)
    if match is not None and match.start() < limit:
        return True
    if _call_marker_before(text, start, limit, names):
        return True
    for _char, markers in _marker_groups(names):
        for marker in markers:
            found = text.find(marker, start, end)
            if found != -1 and found < limit:
                return True
    pos = start
    while True:
        match = _TOOL_STREAM_YAML_RE.search(text, pos, end)
        if match is None or match.start() >= limit:
            return False
        if _line_head(text, match.start()) != -1:
            return True
        pos = match.end()


def _yaml_marker(text: str, start: int) -> int:
    pos = start
    while True:
        match = _TOOL_STREAM_YAML_RE.search(text, pos)
        if match is None:
            return -1
        head = _line_head(text, match.start())
        if head != -1:
            return head
        pos = match.end()


@lru_cache(maxsize=64)
def _call_marker_re(names: tuple[str, ...]) -> re.Pattern[str]:
    escaped = "|".join(re.escape(name) for name in names)
    return re.compile(rf"^[ \t]*(?:{escaped})[ \t]*\(", re.MULTILINE | re.IGNORECASE)


def _call_marker(text: str, start: int, names: tuple[str, ...]) -> int:
    if not names:
        return -1
    match = _call_marker_re(names).search(text, start)
    return match.start() if match is not None else -1


def _call_marker_before(text: str, start: int, limit: int, names: tuple[str, ...]) -> bool:
    if not names:
        return False
    match = _call_marker_re(names).search(text, start, min(len(text), limit + _BOUNDARY_LOOKAHEAD))
    return match is not None and match.start() < limit


def _stream_names(tool_schemas: dict[str, dict[str, Any]] | None) -> tuple[str, ...]:
    if not tool_schemas or not isinstance(tool_schemas, dict):
        return ()
    return _stream_names_keys(tuple(tool_schemas))


@lru_cache(maxsize=64)
def _stream_names_keys(keys: tuple[Any, ...]) -> tuple[str, ...]:
    return tuple(sorted(name.lower() for name in keys if isinstance(name, str) and name))


def _literal_hold(text: str, start: int) -> int:
    length = len(text)
    max_size = min(TOOL_STREAM_MARKER_MAX - 1, length - start)
    if max_size <= 0:
        return -1
    tail = text[length - max_size :]
    for size in range(len(tail), 0, -1):
        if tail.endswith(_PREFIX_BY_LEN[size]):
            return length - size
    trimmed = tail.rstrip(" \t")
    if len(trimmed) != len(tail):
        base = length - max_size
        for size in range(len(trimmed), 0, -1):
            if trimmed.endswith(_PREFIX_BY_LEN[size]):
                return base + len(trimmed) - size
    return -1


def _json_hold(text: str, start: int) -> int:
    brace = text.rfind("{", start)
    if brace == -1 or text.find("}", brace) != -1:
        return -1
    body = text[brace + 1 : brace + 24].lstrip()
    if not body:
        return brace
    if body[0] in "'\"":
        body = body[1:]
    key = body.lower()
    key = key.split(":", 1)[0].rstrip().rstrip("'\"")
    if not key:
        return brace
    if key in _JSON_KEY_PREFIXES:
        return brace
    return -1


_TAG_HOLD_MAX = 512


def _tag_hold(text: str, start: int, names: tuple[str, ...]) -> int:
    lt = text.rfind("<", start)
    if lt == -1:
        return -1
    if len(text) - lt > _TAG_HOLD_MAX:
        return -1
    tail = text[lt:]
    if ">" in tail:
        return -1
    body = tail[1:].lstrip()
    if body.startswith("/"):
        body = body[1:].lstrip()
    if not body:
        return lt
    first = body[0]
    if first == "|" or first > "\x7f":
        return lt
    name_match = _TAG_NAME_RUN_RE.match(body)
    name = name_match.group(0).lower() if name_match is not None else ""
    if not name:
        return -1
    if name in _TAG_HOLD_PREFIXES or any(candidate.startswith(name) for candidate in names):
        return lt
    if name in _XML_HTML_TAGS:
        return -1
    lowered = body.lower()
    for suffix in ("name", "nam", "na", "n"):
        if lowered.endswith(suffix):
            before = lowered[: len(lowered) - len(suffix)]
            if not before or before[-1] in " \t_-\"'=<>":
                return lt
    if "name" in lowered:
        return lt
    return -1


def _array_hold(text: str, start: int) -> int:
    bracket = text.rfind("[", start)
    if bracket == -1 or text.find("]", bracket) != -1:
        return -1
    end = len(text)
    if end > bracket + 1 and text[end - 1] not in " \t\r\n":
        return -1
    while end > bracket + 1 and text[end - 1] in " \t\r\n":
        end -= 1
    if end == bracket + 1:
        return bracket
    return -1


def _call_line_hold(text: str, start: int, names: tuple[str, ...]) -> int:
    if not names:
        return -1
    cut = text.rfind("\n", start)
    if cut == -1:
        if start == 0:
            head = 0
        elif text[start - 1] == "\n":
            head = start
        else:
            return -1
    else:
        head = cut + 1
    limit = max(len(name) for name in names) + 8
    if len(text) - head > limit:
        return -1
    line = text[head:].strip(" \t").casefold()
    if not line:
        return -1
    if any(name.startswith(line) for name in names):
        return head
    return -1


_boundary_cache: dict[tuple[str, ...], tuple[str, int, bool]] = {}
_boundary_cache_lock = threading.Lock()
_BOUNDARY_CACHE_MAX = 256
_BOUNDARY_CACHE_PREFIX = 256


def _boundary_hold(text: str, start: int, names: tuple[str, ...]) -> int:
    hold = -1
    for candidate in (
        _literal_hold(text, start),
        _json_hold(text, start),
        _tag_hold(text, start, names),
        _array_hold(text, start),
        _call_line_hold(text, start, names),
    ):
        if candidate != -1 and (hold == -1 or candidate < hold):
            hold = candidate
    return hold


def _boundary_may_start(text: str, start: int, names: tuple[str, ...]) -> bool:
    tail = text[start:]
    if "{" in tail or "[" in tail or "<" in tail or "\n" in tail:
        return True
    head = text[start : start + 24].lstrip(" \t")
    if not head:
        return bool(text[start : start + 1])
    first = head[0].lower()
    if first == "t" or any(name.startswith(first) for name in names):
        return True
    if start > 0 and text[start - 1] != "\n":
        head_start = text.rfind("\n", 0, start) + 1
        if text[head_start:start].strip(" \t"):
            return False
    return False


def tool_call_boundary(
    text: str,
    start: int = 0,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[int, bool]:
    names = _stream_names(tool_schemas)
    if start < 0:
        start = 0
    elif start > len(text):
        start = len(text)
    with _boundary_cache_lock:
        cached = _boundary_cache.get(names)
    if cached is not None:
        old_text, old_best, old_complete = cached
        prefix_ok = len(text) >= len(old_text) and text.startswith(old_text)
        if old_complete and 0 <= old_best < len(old_text) and start <= old_best and prefix_ok:
            if not _boundary_earlier(text, start, old_best, names):
                hold = _boundary_hold(text, start, names)
                if hold != -1 and hold < old_best:
                    return max(hold, start), False
                return old_best, True
    if not _boundary_may_start(text, start, names):
        hold = _boundary_hold(text, start, names)
        return (max(hold, start), False) if hold != -1 else (-1, False)
    best = -1
    complete = False
    for pattern in _stream_patterns(names):
        match = pattern.search(text, start)
        if match is not None and (best == -1 or match.start() < best):
            best = match.start()
            complete = True
    if best == start:
        return best, True
    head = _yaml_marker(text, start)
    if head != -1 and (best == -1 or head < best):
        best = head
        complete = True
    if names:
        head = _call_marker(text, start, names)
        if head != -1 and (best == -1 or head < best):
            best = head
            complete = True
    match = _DSML_STREAM_START.search(text, start)
    if match is not None and (best == -1 or match.start() < best):
        best = match.start()
        complete = True
    for char, group in _marker_groups(names):
        at = text.find(char, start)
        if at == -1 or (best != -1 and at > best):
            continue
        for marker in group:
            pos = text.find(marker, start)
            if marker == _YAML_LITERAL_MARKER:
                while pos != -1 and _line_head(text, pos) == -1:
                    pos = text.find(marker, pos + 1)
            if pos != -1 and (best == -1 or pos < best):
                best = pos
                complete = True
                if best == start:
                    break
        if best == start:
            break
    hold = _boundary_hold(text, start, names)
    if hold != -1 and (best == -1 or hold < best):
        return max(hold, start), False
    if best != -1 and best < start:
        best = start
    if best != -1 and best < _BOUNDARY_CACHE_PREFIX:
        with _boundary_cache_lock:
            while len(_boundary_cache) >= _BOUNDARY_CACHE_MAX:
                _boundary_cache.pop(next(iter(_boundary_cache)), None)
            _boundary_cache[names] = (text[:_BOUNDARY_CACHE_PREFIX], best, complete)
    return best, complete


def tool_visible(
    content_buf: str,
    shown: int,
    hidden: bool,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, int, bool]:
    if hidden:
        return "", shown, True
    boundary, complete = tool_call_boundary(content_buf, shown, tool_schemas)
    if boundary < 0:
        return content_buf[shown:], len(content_buf), False
    return content_buf[shown:boundary], boundary, complete
