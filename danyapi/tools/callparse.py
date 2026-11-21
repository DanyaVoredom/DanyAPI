from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Iterator
from functools import lru_cache, partial
from typing import Any

from . import trace
from .common import (
    _ARGS_ALIASES,
    _JSON_TYPE_ATTRS,
    _TAG_ATTR_MAX,
    _TOOL_TAG_NAMES,
    _XML_ATTR_RE,
    _XML_CHILD_NAME_RE,
    _XML_NAME_ATTR_RE,
    _XML_NAME_ATTR_STRIP_RE,
    _XML_NESTED_RE,
    _XML_PARAM_RE,
    _XML_PARAM_TAG_RE,
    _XML_STRAY_TOOL_CLOSE_RE,
    _XML_TOOL_SELFCLOSE_RE,
    _XML_WRAPPER_CLOSE_RE,
    ToolCall,
    _dedupe_calls,
    _iter_tool_call_blocks,
    _unwrap_self_named,
    dumps_arguments,
)
from .dsml import (
    _DSML_LAX_NAME_ATTR,
    _DSML_LAX_OPENANY,
    _DSML_LAX_SKIP_TAGS,
    _DSML_LAX_TAG,
    _DSML_LAX_TOOLNAME_TAIL,
    _DSML_NAKED,
    _DSML_XML_NORMALIZE,
    _XML_CLOSE_TAG,
    _XML_GENERIC_TOOL_TAGS,
    _XML_HTML_TAGS,
    _XML_OPEN_TAG,
    _XML_SELFCLOSE,
    _XML_SKIP_ELEMENTS,
    _XML_WRAPPER_OPEN,
    _blanked,
    _drop_spans,
    _dsml_present,
    _find_dsml_lax_block,
    _IntervalSet,
    _iter_dsml_invocations,
    _iter_dsml_lax_parameters,
    _iter_dsml_parameters,
    _iter_dsml_tool_call_blocks,
    _scan_xml_pairs,
    _strip_dsml,
    strip_dsml,
)
from .jsonfix import (
    _coerce_scalar,
    _duplicate_keys,
    _extract_calls,
    _extract_json_object,
    _extract_one_call,
    _extract_wrapped_calls,
    _fix_unbalanced_json,
    _loads_lenient,
    _strip_fences,
    _unescape_xml,
)
from .names import _normalize_call_name, _schema_for_name, fix_tool_calls

logger = logging.getLogger(__name__)

_MISSING = object()


def _xml_set_param(params: dict[str, Any], key: str, value: Any) -> None:
    if key in params:
        existing = params[key]
        if isinstance(existing, list):
            existing.append(value)
        else:
            params[key] = [existing, value]
    else:
        params[key] = value


_MAX_XML_DEPTH = 200


def _structured_value(nested: dict[str, Any]) -> bool:
    if len(nested) != 1:
        return True
    return isinstance(next(iter(nested.values())), (dict, list))


def _collapse_single_list(nested: dict[str, Any], json_type: Any) -> Any:
    if json_type not in (None, "array") or len(nested) != 1:
        return nested
    value = next(iter(nested.values()))
    if isinstance(value, list):
        return value
    if json_type == "array":
        return [value]
    return nested


def _xml_value(raw: str, json_type: Any, depth: int = 0) -> Any:
    stripped = raw.strip()
    if stripped.startswith(("{", "[")):
        try:
            return _loads_lenient(stripped)
        except ValueError:
            pass
    if json_type == "string":
        return _unescape_xml(stripped)
    if depth < _MAX_XML_DEPTH and _XML_NESTED_RE.search(stripped):
        nested = _xml_invoke_arguments(stripped, None, False, depth + 1)
        if nested is None:
            nested = _xml_invoke_arguments(stripped, None, False, depth + 1, filter_html=False)
            if nested is not None and not (_structured_value(nested) or json_type in ("object", "array")):
                nested = None
        if nested is not None:
            return _collapse_single_list(nested, json_type)
    return _coerce_scalar(_unescape_xml(stripped), json_type)


def _xml_invoke_arguments(
    body: str,
    param_types: dict[str, Any] | None = None,
    allow_content: bool = True,
    depth: int = 0,
    filter_html: bool = True,
) -> dict[str, Any] | None:
    if depth >= _MAX_XML_DEPTH:
        return None
    stripped = body.strip()
    if stripped.startswith("{"):
        try:
            return _loads_lenient(stripped)
        except ValueError:
            pass
    params: dict[str, Any] = {}
    for match in _XML_PARAM_RE.finditer(body):
        key = match.group(2).strip()
        json_type = (param_types or {}).get(key) or _param_type_hint(_param_open_tag(match))
        _xml_set_param(params, key, _xml_value(match.group(3), json_type, depth + 1))
    if params:
        return params
    for _, _, raw_key, _, inner in _scan_xml_pairs(body):
        key = raw_key.strip()
        lowered = key.lower()
        if lowered in _XML_SKIP_ELEMENTS:
            continue
        if filter_html and lowered in _XML_HTML_TAGS and lowered not in _ARGS_ALIASES:
            continue
        _xml_set_param(params, key, _xml_value(inner, (param_types or {}).get(key), depth + 1))
    if params:
        if len(params) == 1:
            for key in _ARGS_ALIASES:
                if key in params and isinstance(params[key], dict) and (param_types is None or key not in param_types):
                    return params[key]
        return params
    if not allow_content:
        return None
    inner = _unescape_xml(stripped)
    if not inner:
        return None
    if param_types is not None and _XML_NESTED_RE.search(stripped) is None:
        keys = [key for key in param_types if key != "_aliases"]
        if not keys:
            return None
        if len(keys) == 1 and param_types[keys[0]] == "string":
            return {keys[0]: inner}
    return {"content": inner}


def _xml_tag_attrs(body: str, param_types: dict[str, Any] | None = None) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for match in _XML_ATTR_RE.finditer(body):
        key = match.group(1)
        raw = match.group(2)
        value = raw[1:-1] if raw[:1] in ('"', "'") else raw
        if key.casefold() in _JSON_TYPE_ATTRS and value.casefold() in (
            "true",
            "false",
            "null",
        ):
            continue
        attrs[key] = _coerce_scalar(_unescape_xml(value), (param_types or {}).get(key))
    return attrs


def _iter_xml_call_wrappers(text: str) -> Iterator[tuple[int, int, int, str]]:
    pos = 0
    length = len(text)
    no_close_after: int | None = None
    while pos < length:
        match = _XML_WRAPPER_OPEN.search(text, pos)
        if match is None:
            return
        content_start = match.end()
        if no_close_after is None or content_start < no_close_after:
            close = _XML_WRAPPER_CLOSE_RE.search(text, content_start)
            no_close_after = content_start if close is None else None
        else:
            close = None
        if close is None:
            close = _XML_WRAPPER_OPEN.search(text, content_start)
        end = length if close is None else close.start()
        yield match.start(), content_start, end, text[content_start:end]
        pos = max(match.end(), end)


@lru_cache(maxsize=512)
def _schema_xml_patterns(tool_name: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    escaped = re.escape(tool_name)
    return (
        re.compile(rf"<{escaped}(?=[\s/>])([^>]*?)>(.*?)</{escaped}>", re.DOTALL | re.IGNORECASE),
        re.compile(rf"<{escaped}(?=[\s/>])([^>]*?)/>", re.DOTALL | re.IGNORECASE),
    )


@lru_cache(maxsize=64)
def _schema_name_re(names: tuple[str, ...]) -> re.Pattern[str]:
    escaped = "|".join(re.escape(name) for name in names)
    return re.compile(rf"<\s*/?\s*(?:{escaped})\b", re.IGNORECASE)


def _schema_name_present(text: str, names: tuple[str, ...]) -> bool:
    return _schema_name_re(names).search(text) is not None


@lru_cache(maxsize=512)
def _schema_xml_open_re(tool_name: str) -> re.Pattern[str]:
    return re.compile(rf"<{re.escape(tool_name)}(?=[\s/>])([^>]*?)(/?)>", re.IGNORECASE)


@lru_cache(maxsize=512)
def _schema_xml_close_re(tool_name: str) -> re.Pattern[str]:
    return re.compile(rf"</{re.escape(tool_name)}>", re.IGNORECASE)


def _iter_schema_xml_pairs(tool_name: str, text: str) -> Iterator[tuple[int, int, str, str]]:
    open_re = _schema_xml_open_re(tool_name)
    close_re = _schema_xml_close_re(tool_name)
    pos = 0
    while True:
        open_match = open_re.search(text, pos)
        if open_match is None:
            return
        attrs = open_match.group(1)
        if open_match.group(2) == "/":
            yield open_match.start(), open_match.end(), attrs, ""
            pos = open_match.end()
            continue
        close = close_re.search(text, open_match.end())
        if close is None:
            return
        yield open_match.start(), close.end(), attrs, text[open_match.end() : close.start()]
        pos = close.end()


def _drop_parameter_elements(text: str) -> str:
    if "</" not in text:
        return text
    spans: list[tuple[int, int]] = []
    stack: list[int] = []
    for match in _XML_PARAM_TAG_RE.finditer(text):
        if match.group(0).startswith("</"):
            if stack:
                spans.append((stack.pop(), match.end()))
        else:
            stack.append(match.start())
    if not spans:
        return text
    spans.sort()
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if end <= cursor:
            continue
        piece_start = max(start, cursor)
        parts.append(text[cursor:piece_start])
        parts.append(" ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _parse_xml_tool_calls(text: str, tool_schemas: dict[str, dict[str, Any]] | None = None) -> tuple[list[ToolCall] | None, str]:
    calls: list[ToolCall] = []
    mask = bytearray(len(text))
    consumed = _IntervalSet()

    def blank(start: int, end: int) -> None:
        mask[start:end] = b"\x01" * (end - start)

    for start, end, _tag, attrs_text, element_body in _scan_xml_pairs(text, _TOOL_TAG_NAMES, tail_space=True):
        body = element_body
        name_match = _XML_NAME_ATTR_RE.search(attrs_text)
        tool_name = name_match.group(2) if name_match else None
        inferred_name = False
        if not tool_name:
            child_name = _XML_CHILD_NAME_RE.search(body)
            if child_name is None:
                tool_name = _infer_nameless_tool_name(body, tool_schemas)
                if tool_name is None:
                    continue
                inferred_name = True
            else:
                tool_name = _unescape_xml(child_name.group(1).strip())
                body = body[: child_name.start()] + " " + body[child_name.end() :]
        if not tool_name:
            continue
        param_types = _schema_for_name(tool_schemas, tool_name)
        arguments = _xml_tag_attrs(_XML_NAME_ATTR_STRIP_RE.sub("", attrs_text), param_types)
        arguments.update(_xml_invoke_arguments(body, param_types) or {})
        _unwrap_self_named(arguments, tool_name, param_types)
        if param_types is not None and "name" not in param_types:
            arguments.pop("name", None)
        if inferred_name:
            _drop_self_name(arguments, tool_name)
        calls.append(ToolCall.create(tool_name, arguments))
        blank(start, end)
        consumed.add(start, end)
    for match in list(_XML_TOOL_SELFCLOSE_RE.finditer(text)):
        start, end = match.span()
        if consumed.contains(start, end):
            continue
        attrs_text = match.group(1)
        name_match = _XML_NAME_ATTR_RE.search(attrs_text)
        if name_match is None:
            continue
        tool_name = name_match.group(2)
        param_types = _schema_for_name(tool_schemas, tool_name)
        arguments = _xml_tag_attrs(_XML_NAME_ATTR_STRIP_RE.sub("", attrs_text), param_types)
        calls.append(ToolCall.create(tool_name, arguments))
        blank(start, end)
        consumed.add(start, end)
    for start, end, block_body in _iter_tool_call_blocks(text):
        parsed = _extract_json_object(block_body)
        if parsed is None:
            continue
        obj, _, _ = parsed
        extracted = _extract_calls(obj)
        if extracted:
            calls.extend(extracted)
            blank(start, end)
            consumed.add(start, end)
    for start, content_start, end, inner in _iter_xml_call_wrappers(text):
        if consumed.contains(start, end):
            continue
        stripped_inner = inner.strip()
        if stripped_inner.startswith("["):
            array_calls = _parse_bare_array_calls(stripped_inner)
            if array_calls:
                calls.extend(array_calls)
                blank(start, end)
                consumed.add(start, end)
                continue
        json_parsed = _extract_json_object(stripped_inner)
        if json_parsed is not None:
            extracted = _extract_calls(json_parsed[0])
            if extracted:
                calls.extend(extracted)
                blank(start, end)
                consumed.add(start, end)
                continue
        pending_name: str | None = None
        block_calls = 0
        for element_start_rel, element_end_rel, element_raw_name, element_attrs, element_body in _scan_xml_pairs(inner):
            raw_name = element_raw_name
            element_name = raw_name.strip().lower()
            if element_name in _XML_SKIP_ELEMENTS:
                continue
            element_start = content_start + element_start_rel
            element_end = content_start + element_end_rel
            if consumed.contains(element_start, element_end):
                continue
            if element_name == "name":
                raw = _unescape_xml(element_body.strip())
                if raw:
                    pending_name = raw
                continue
            if element_name in _ARGS_ALIASES or (pending_name is not None and element_name == pending_name.casefold()):
                container = _xml_invoke_arguments(element_body, None)
                if isinstance(container, dict) and pending_name:
                    calls.append(ToolCall.create(pending_name, container))
                    consumed.add(element_start, element_end)
                    block_calls += 1
                    pending_name = None
                continue
            param_types = _schema_for_name(tool_schemas, raw_name)
            arguments = _xml_tag_attrs(element_attrs, param_types)
            arguments.update(_xml_invoke_arguments(element_body, param_types) or {})
            _unwrap_self_named(arguments, raw_name, param_types)
            if param_types is None and isinstance(arguments.get("name"), str) and arguments["name"].strip():
                raw_name = arguments.pop("name")
                param_types = _schema_for_name(tool_schemas, raw_name)
            elif param_types is None and raw_name.casefold() in _XML_GENERIC_TOOL_TAGS:
                continue
            if not arguments and param_types is None:
                continue
            calls.append(ToolCall.create(raw_name, arguments))
            consumed.add(element_start, element_end)
            block_calls += 1
        for element in _XML_SELFCLOSE.finditer(inner):
            element_name = element.group(1).strip().lower()
            if element_name in _XML_SKIP_ELEMENTS:
                continue
            element_start = content_start + element.start()
            element_end = content_start + element.end()
            if consumed.contains(element_start, element_end):
                continue
            tool_name = element.group(1).strip()
            param_types = _schema_for_name(tool_schemas, tool_name)
            arguments = _xml_tag_attrs(element.group(2), param_types)
            if not arguments and param_types is None:
                continue
            calls.append(ToolCall.create(tool_name, arguments))
            consumed.add(element_start, element_end)
            block_calls += 1
        if not block_calls and not any(_scan_xml_pairs(inner, _TOOL_TAG_NAMES, tail_space=True)):
            bare_params: dict[str, Any] = {}
            for param in _XML_PARAM_RE.finditer(inner):
                key = param.group(2).strip()
                _xml_set_param(bare_params, key, _xml_value(param.group(3), None))
            if bare_params:
                inferred = _infer_tool_name_from_schemas(set(bare_params), tool_schemas)
                if inferred is not None:
                    calls.append(ToolCall.create(inferred, bare_params))
                    consumed.add(start, end)
                    block_calls += 1
        if block_calls:
            blank(start, end)
            consumed.add(start, end)
    schema_items = tool_schemas.items() if isinstance(tool_schemas, dict) else ()
    schema_names = tuple(name for name, _raw in schema_items if isinstance(name, str) and name)
    if schema_names and _schema_name_present(text, schema_names):
        for tool_name, raw_types in schema_items:
            if not isinstance(tool_name, str) or not tool_name:
                continue
            param_types = raw_types if isinstance(raw_types, dict) else None
            for start, end, attrs_text, element_body in _iter_schema_xml_pairs(tool_name, text):
                if consumed.contains(start, end):
                    continue
                merged = _xml_tag_attrs(attrs_text, param_types)
                if param_types and "name" not in param_types:
                    merged.pop("name", None)
                merged.update(_xml_invoke_arguments(element_body, param_types) or {})
                _unwrap_self_named(merged, tool_name, param_types)
                calls.append(ToolCall.create(tool_name, merged))
                consumed.add(start, end)
                blank(start, end)
            selfclose_pattern = _schema_xml_patterns(tool_name)[1]
            for match in selfclose_pattern.finditer(text):
                start, end = match.span()
                if consumed.contains(start, end):
                    continue
                arguments = _xml_tag_attrs(match.group(1), param_types)
                calls.append(ToolCall.create(tool_name, arguments))
                consumed.add(start, end)
                blank(start, end)

    def _bare_eligible(name: str) -> bool:
        return name not in _XML_SKIP_ELEMENTS and name not in _XML_HTML_TAGS

    bare_candidates: list[tuple[int, int, bool, str, str, str]] = []
    for start, end, raw_name, attrs, body in _scan_xml_pairs(text):
        if _bare_eligible(raw_name.strip().lower()) and not consumed.contains(start, end):
            bare_candidates.append((start, end, False, raw_name, attrs, body))
    for m in list(_XML_SELFCLOSE.finditer(text)):
        if _bare_eligible(m.group(1).strip().lower()) and not consumed.contains(m.start(), m.end()):
            bare_candidates.append((m.start(), m.end(), True, m.group(1), m.group(2), ""))
    bare_candidates.sort(key=lambda item: (item[0], -item[1]))
    seen = _IntervalSet()
    for start, end, self_closed, bare_raw_name, attrs, body in bare_candidates:
        raw_name = bare_raw_name
        if seen.contains(start, end) or consumed.contains(start, end) or consumed.has_inside(start, end):
            continue
        seen.add(start, end)
        param_types = _schema_for_name(tool_schemas, raw_name)
        arguments = _xml_tag_attrs(attrs, param_types)
        if not self_closed:
            arguments.update(_xml_invoke_arguments(body, param_types, False) or {})
        _unwrap_self_named(arguments, raw_name, param_types)
        if param_types is None and isinstance(arguments.get("name"), str) and arguments["name"].strip():
            raw_name = arguments.pop("name")
            param_types = _schema_for_name(tool_schemas, raw_name)
        elif param_types and "name" not in param_types:
            arguments.pop("name", None)
        elif param_types is None and raw_name.casefold() in _XML_GENERIC_TOOL_TAGS and not arguments:
            continue
        if not arguments and param_types is None:
            continue
        calls.append(ToolCall.create(raw_name, arguments))
        consumed.add(start, end)
        blank(start, end)
    if not calls:
        calls.extend(_parse_bare_parameter_calls(text, tool_schemas))
    if not calls:
        return None, ""
    remainder = _blanked(text, mask)
    remainder = _XML_OPEN_TAG.sub(" ", remainder)
    remainder = _XML_CLOSE_TAG.sub(" ", remainder)
    remainder = _drop_parameter_elements(remainder)
    remainder = _XML_PARAM_TAG_RE.sub(" ", remainder)
    wrapper = " ".join(remainder.split())
    return calls, wrapper


def _parse_bare_array_calls(text: str) -> list[ToolCall] | None:
    stripped = _strip_fences(text).strip()
    if not stripped.startswith("["):
        return None
    try:
        items = _loads_lenient(stripped)
    except ValueError:
        return None
    if not isinstance(items, list):
        return None
    calls: list[ToolCall] = []
    for item in items:
        call = _extract_one_call(item)
        if call is not None:
            calls.append(call)
    return calls or None


_MAX_PARSE_TEXT = 1024 * 1024
_TRUNCATE_TAGS = (
    "</function_calls>",
    "</function_call>",
    "</function>",
    "</tool calls>",
    "</tool_calls>",
    "</tool_call>",
    "</toolinvoke>",
    "</tool_invoke>",
    "</tool_use>",
    "</tool>",
    "</invoke>",
    "</use_tool>",
    "</calls>",
    "</call>",
    "</parameter>",
)
_TRUNCATE_TAG_RE = re.compile("|".join(re.escape(tag) for tag in sorted(set(_TRUNCATE_TAGS), key=len, reverse=True)), re.IGNORECASE)
_MAX_JSON_SCAN = _MAX_PARSE_TEXT
_MAX_JSON_CANDIDATES = 100_000
_JSON_KEY_START = frozenset("_-.'" + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


_MAX_JSON_WALK = 16 * 1024
_PIPE_TOOL_MARKER_RE = re.compile(r"<\|\s*/?\s*(?:tool_calls?|function_calls?)\s*\|>", re.IGNORECASE)


def _clean_wrapper(text: str) -> str:
    return " ".join(_PIPE_TOOL_MARKER_RE.sub(" ", text).split())


def _note_duplicate_keys(report: dict[str, Any] | None, text: str, start: int, end: int) -> None:
    if report is None:
        return
    warnings = report.setdefault("warnings", [])
    for key in _duplicate_keys(text[start : end + 1]):
        warning = f"duplicate json key: {key}"
        if warning not in warnings:
            warnings.append(warning)


def _balanced_object_end(text: str, start: int, limit: int) -> tuple[int, bool]:
    depth = 0
    in_string = False
    escaped = False
    end = start
    while end < limit:
        ch = text[end]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return end, True
        end += 1
    return end, False


def _iter_json_objects(text: str) -> Iterator[tuple[dict, int, int]]:
    i = 0
    length = len(text)
    scanned = 0
    attempts = 0
    deep_budget = _MAX_JSON_SCAN * 4
    while scanned < _MAX_JSON_SCAN and attempts < _MAX_JSON_CANDIDATES:
        start = text.find("{", i)
        if start == -1:
            return
        probe = start + 1
        while probe < length and text[probe] in " \t\r\n":
            probe += 1
        if probe < length and text[probe] != '"' and text[probe] != "}" and text[probe] not in _JSON_KEY_START:
            scanned += probe - start + 1
            attempts += 1
            i = start + 1
            continue
        end, closed = _balanced_object_end(text, start, min(length, start + _MAX_JSON_WALK))
        if not closed and deep_budget > 0 and length > start + _MAX_JSON_WALK:
            deep_limit = min(length, start + _MAX_JSON_SCAN, start + _MAX_JSON_WALK + deep_budget)
            deep_budget -= deep_limit - (start + _MAX_JSON_WALK)
            end, closed = _balanced_object_end(text, start, deep_limit)
            if not closed:
                end = start + _MAX_JSON_WALK
        scanned += end - start + 1
        attempts += 1
        if not closed:
            i = start + 1
            continue
        candidate = text[start : end + 1]
        try:
            obj = _loads_lenient(candidate)
            yield obj, start, end
        except ValueError:
            pass
        i = end + 1


_YAML_KEY_VALUE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(.*)$")
_YAML_TOOL_CALLS_RE = re.compile(r"^tool_calls\s*:?\s*(.*)$", re.IGNORECASE)


def _yaml_key_value(line: str) -> tuple[str | None, str]:
    match = _YAML_KEY_VALUE_RE.match(line)
    if match is None:
        return None, ""
    return match.group(1), match.group(2).strip()


def _yaml_name(raw: str) -> str | None:
    name = raw.strip()
    if not name:
        return None
    if len(name) > 1 and name[0] in ("'", '"') and name[-1] == name[0]:
        name = name[1:-1]
    return name


def _yaml_value(raw: str) -> Any:
    value = raw.strip()
    if not value:
        return None
    if value.startswith(("{", "[")):
        try:
            return _loads_lenient(value)
        except (ValueError, TypeError, AttributeError):
            return value
    if value[0] in ("'", '"'):
        if len(value) < 2 or value[-1] != value[0]:
            return value
        if value[0] == '"':
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return value[1:-1]
        return value[1:-1]
    low = value.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        pass
    try:
        number = float(value)
    except (ValueError, TypeError):
        pass
    else:
        if math.isfinite(number):
            return number
    return value


def _parse_yaml_calls(text: str) -> list[ToolCall] | None:
    body = [line.strip() for line in text.splitlines() if line.strip()]
    if not body:
        return None
    root = body[0]
    root_match = _YAML_TOOL_CALLS_RE.match(root)
    if root_match is None:
        return None
    inline = root_match.group(1).strip()
    rest = body[1:]
    if inline:
        if inline.startswith("["):
            array_calls = _parse_bare_array_calls(inline)
            if array_calls:
                return array_calls
        return None
    calls: list[ToolCall] = []
    current_name: str | None = None
    current_args: dict[str, Any] = {}
    args_mode = False
    for line in rest:
        if line.startswith("- "):
            if current_name:
                calls.append(ToolCall.create(current_name, current_args))
            current_name = None
            current_args = {}
            args_mode = False
            item_text = line[2:].strip()
            if ":" in item_text:
                key, value = _yaml_key_value(item_text)
                if key == "name":
                    current_name = _yaml_name(value)
                continue
            else:
                current_name = _yaml_name(item_text)
            continue
        if current_name is None:
            key, value = _yaml_key_value(line)
            if key == "name":
                current_name = _yaml_name(value)
            continue
        key, value = _yaml_key_value(line)
        if key is None:
            continue
        if key in _ARGS_ALIASES:
            args_mode = True
            if value:
                parsed = _yaml_value(value)
                if isinstance(parsed, dict):
                    current_args.update(parsed)
            continue
        if args_mode:
            current_args[key] = _yaml_value(value)
        elif key != "name":
            current_args[key] = _yaml_value(value)
    if current_name:
        calls.append(ToolCall.create(current_name, current_args))
    return calls or None


_CALL_SYNTAX_LIMIT = 64 * 1024
_CALL_SYNTAX_MAX = 128
_CALL_SYNTAX_BUDGET = 2 * 1024 * 1024
_CALL_SYNTAX_KWARG_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*=\s*(.*)$", re.DOTALL)


@lru_cache(maxsize=64)
def _call_syntax_pattern(names: tuple[str, ...]) -> re.Pattern[str]:
    escaped = "|".join(re.escape(name) for name in names)
    return re.compile(rf"^[ \t]*({escaped})[ \t]*\(", re.MULTILINE | re.IGNORECASE)


def _call_syntax_names(tool_schemas: dict[str, dict[str, Any]] | None) -> tuple[str, ...]:
    if not tool_schemas or not isinstance(tool_schemas, dict):
        return ()
    return tuple(sorted(name for name in tool_schemas if isinstance(name, str) and name))


def _call_syntax_close(text: str, start: int) -> int:
    limit = min(len(text), start + _CALL_SYNTAX_LIMIT)
    depth = 1
    index = start
    quote = ""
    escaped = False
    while index < limit:
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _call_syntax_parts(inner: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    quote = ""
    escaped = False
    for index, char in enumerate(inner):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(inner[start:index])
            start = index + 1
    parts.append(inner[start:])
    return parts


def _call_syntax_value(raw: str, json_type: Any) -> Any:
    text = raw.strip()
    if not text:
        return None
    try:
        value = _loads_lenient(text)
    except ValueError:
        return _coerce_scalar(_unescape_xml(text), json_type)
    if isinstance(value, str) and json_type not in (None, "string"):
        return _coerce_scalar(value, json_type)
    return value


def _call_syntax_arguments(inner: str, param_types: dict[str, Any] | None) -> tuple[dict[str, Any], bool] | None:
    stripped = inner.strip()
    if stripped.startswith("{"):
        try:
            parsed = _loads_lenient(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return dict(parsed), True
    parts = _call_syntax_parts(inner)
    if len(parts) == 1 and not parts[0].strip():
        return {}, True
    args: dict[str, Any] = {}
    positional: list[Any] = []
    for part in parts:
        if not part.strip():
            continue
        match = _CALL_SYNTAX_KWARG_RE.match(part)
        if match is None:
            positional.append(_call_syntax_value(part, None))
            continue
        key = match.group(1)
        args[key] = _call_syntax_value(match.group(2), (param_types or {}).get(key))
    if positional:
        keys = [key for key in (param_types or {}) if key != "_aliases"]
        if len(keys) != 1 or len(positional) != 1:
            return None
        args.setdefault(keys[0], positional[0])
        return args, False
    if not args:
        return None
    return args, True


def _parse_call_syntax(text: str, tool_schemas: dict[str, dict[str, Any]] | None = None) -> tuple[list[ToolCall], str] | None:
    names = _call_syntax_names(tool_schemas)
    if not names:
        return None
    calls: list[ToolCall] = []
    spans: list[tuple[int, int]] = []
    budget = _CALL_SYNTAX_BUDGET
    for match in _call_syntax_pattern(names).finditer(text):
        if len(calls) >= _CALL_SYNTAX_MAX or budget <= 0:
            break
        close = _call_syntax_close(text, match.end())
        if close == -1:
            budget -= min(_CALL_SYNTAX_LIMIT, len(text) - match.end())
            continue
        budget -= close + 1 - match.end()
        name = match.group(1)
        param_types = _schema_for_name(tool_schemas, name)
        if param_types is None:
            continue
        parsed = _call_syntax_arguments(text[match.end() : close], param_types)
        if parsed is None:
            continue
        arguments, strong = parsed
        if not strong:
            rest = text[close + 1 :]
            line_end = rest.find("\n")
            if (rest if line_end == -1 else rest[:line_end]).strip():
                continue
        _unwrap_self_named(arguments, name, param_types)
        calls.append(ToolCall.create(name, arguments))
        spans.append((match.start(1), close + 1))
    if not calls:
        return None
    wrapper = " ".join(_drop_spans(text, spans).split())
    return calls, wrapper


def _parse_dsml_tool_calls(text: str, tool_schemas: dict[str, dict[str, Any]] | None = None) -> tuple[list[ToolCall], str] | None:
    if not _dsml_present(text):
        return None
    blocks = list(_iter_dsml_tool_call_blocks(text))
    if not blocks:
        return None
    calls: list[ToolCall] = []
    for block in blocks:
        for inv in _iter_dsml_invocations(block.body):
            tool_name = inv.head.group(2).strip()
            body = inv.body
            params: dict[str, Any] = {}
            param_types = _schema_for_name(tool_schemas, tool_name)
            for param in _iter_dsml_parameters(body):
                key = param.head.group(2).strip()
                raw = _DSML_XML_NORMALIZE.sub(r"<\1\2>", param.body)
                json_type = (param_types or {}).get(key) or _param_type_hint(param.head.group(0))
                _xml_set_param(params, key, _xml_value(raw, json_type))
            if not params:
                normalized = _DSML_XML_NORMALIZE.sub(r"<\1\2>", body)
                parsed = _xml_invoke_arguments(normalized, param_types)
                if parsed:
                    params = parsed
            _unwrap_self_named(params, tool_name, param_types)
            calls.append(ToolCall.create(tool_name, params))
    if not calls:
        return None
    outside: list[str] = []
    cursor = 0
    for block in blocks:
        outside.append(text[cursor : block.start])
        cursor = block.end
    outside.append(text[cursor:])
    wrapper = _strip_dsml(" ".join(outside).strip()).strip()
    return calls, wrapper


def _lax_tool_name(attrs: str) -> str | None:
    match = _DSML_LAX_NAME_ATTR.search(attrs)
    if match is not None:
        return match.group(2).strip()
    return None


def _lax_param_tool_name(params: list[tuple[int, int, str, str]], start: int, end: int, tool_schemas: dict[str, dict[str, Any]] | None) -> str | None:
    names = [name for param_start, _param_end, name, _value in params if start < param_start < end]
    if not names:
        return None
    if tool_schemas:
        for name in names:
            if _schema_for_name(tool_schemas, name) is not None:
                return name
        inferred = _infer_tool_name_from_schemas(set(names), tool_schemas)
        if inferred is not None:
            return inferred
    for param_start, _param_end, name, value in params:
        if param_start <= start or param_start >= end:
            continue
        if _XML_NESTED_RE.search(_DSML_XML_NORMALIZE.sub(r"<\1\2>", value)):
            return name
    return None


def _infer_tool_name_from_schemas(param_keys: set[str], tool_schemas: dict[str, dict[str, Any]] | None) -> str | None:
    if not param_keys or not isinstance(tool_schemas, dict) or not tool_schemas:
        return None
    candidates: list[tuple[int, str]] = []
    for name, spec in tool_schemas.items():
        if not isinstance(spec, dict):
            continue
        properties = set(spec) - {"_aliases"}
        if not properties:
            continue
        candidates.append((len(properties & param_keys), str(name)))
    if not candidates:
        return None
    best = max(candidates, key=lambda item: (item[0], -len(item[1])))
    if best[0] <= 0:
        return None
    tied = [item for item in candidates if item[0] == best[0]]
    if len(tied) != 1:
        return None
    return best[1]


_XML_PARAM_OPEN_RE = re.compile(
    rf"<\s*parameter\b[^>]{{0,{_TAG_ATTR_MAX}}}?\bname\s*=\s*([\"'])([^\"']+)\1[^>]{{0,{_TAG_ATTR_MAX}}}?>",
    re.IGNORECASE,
)


def _param_open_tag(match: re.Match[str]) -> str:
    return match.group(0)[: match.start(3) - match.start(0)]


def _param_type_hint(open_tag: str) -> str | None:
    for match in _XML_ATTR_RE.finditer(open_tag):
        key = match.group(1)
        value = match.group(2)
        raw = value[1:-1] if value[:1] in ('"', "'") else value
        if key.casefold() == "type" and raw.casefold() in _JSON_TYPE_ATTRS:
            return raw.casefold()
        if key.casefold() in _JSON_TYPE_ATTRS and raw.casefold() == "true":
            return key.casefold()
    return None


def _drop_self_name(arguments: dict[str, Any], tool_name: str) -> None:
    target = tool_name.casefold()
    for key in list(arguments):
        if isinstance(key, str) and key.casefold() == target and not isinstance(arguments[key], dict):
            del arguments[key]
            break


def _infer_nameless_tool_name(body: str, tool_schemas: dict[str, dict[str, Any]] | None) -> str | None:
    keys = [match.group(2).strip() for match in _XML_PARAM_OPEN_RE.finditer(body)]
    if not keys:
        return None
    if tool_schemas:
        for key in keys:
            if _schema_for_name(tool_schemas, key) is not None:
                return key
        inferred = _infer_tool_name_from_schemas(set(keys), tool_schemas)
        if inferred is not None:
            return inferred
    first = _XML_PARAM_OPEN_RE.search(body)
    if first is not None and re.match(r"\s*<\s*parameter\b", body[first.end() :], re.IGNORECASE):
        return first.group(2).strip()
    return None


_XML_PARAM_CLOSE_RE = re.compile(r"</\s*parameter\s*>", re.IGNORECASE)


def _strip_parameter_elements(text: str) -> str:
    end = 0
    for match in _XML_PARAM_CLOSE_RE.finditer(text):
        end = match.end()
    if not end:
        return text
    return _drop_parameter_elements(text[:end]) + text[end:]


def _parameter_tags_only(text: str) -> bool:
    remainder = _strip_parameter_elements(text)
    remainder = _XML_PARAM_TAG_RE.sub(" ", remainder)
    remainder = _XML_STRAY_TOOL_CLOSE_RE.sub(" ", remainder)
    remainder = _XML_WRAPPER_OPEN.sub(" ", remainder)
    remainder = _XML_WRAPPER_CLOSE_RE.sub(" ", remainder)
    remainder = _XML_OPEN_TAG.sub(" ", remainder)
    remainder = _XML_CLOSE_TAG.sub(" ", remainder)
    return not remainder.strip()


def _parse_bare_parameter_calls(text: str, tool_schemas: dict[str, dict[str, Any]] | None) -> list[ToolCall]:
    if not _parameter_tags_only(text):
        return []
    raw_pairs: list[tuple[str, str, str]] = []
    for match in _XML_PARAM_RE.finditer(text):
        key = match.group(2).strip()
        if key:
            raw_pairs.append((key, match.group(3), _param_open_tag(match)))
    if not raw_pairs:
        return []
    tool_name: str | None = None
    for key, raw, _open_tag in raw_pairs:
        if _schema_for_name(tool_schemas, key) is not None and _XML_NESTED_RE.search(raw.strip()) is not None:
            tool_name = key
            break
    if tool_name is None:
        tool_name = _infer_tool_name_from_schemas({key for key, _raw, _open_tag in raw_pairs}, tool_schemas)
        if tool_name is None:
            tool_name = _infer_nameless_tool_name(text, tool_schemas)
            if tool_name is None:
                return []
    param_types = _schema_for_name(tool_schemas, tool_name)
    params: dict[str, Any] = {}
    seen: set[str] = set()
    for key, raw, open_tag in raw_pairs:
        if key in seen:
            continue
        seen.add(key)
        if key == tool_name:
            nested = _xml_invoke_arguments(raw, param_types)
            if isinstance(nested, dict):
                for nested_key, nested_value in nested.items():
                    params.setdefault(nested_key, nested_value)
            continue
        json_type = (param_types or {}).get(key) or _param_type_hint(open_tag)
        params[key] = _xml_value(raw, json_type)
    _unwrap_self_named(params, tool_name, param_types)
    if not params:
        return []
    return [ToolCall.create(tool_name, params)]


def _clean_argument_value(value: Any) -> Any:
    if isinstance(value, str):
        return strip_dsml(value) if _dsml_present(value) else value
    if isinstance(value, dict):
        return {key: _clean_argument_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_argument_value(item) for item in value]
    return value


def _repair_arguments(arguments: str) -> str:
    if not isinstance(arguments, str) or not arguments.strip():
        return arguments
    try:
        json.loads(arguments)
    except (ValueError, RecursionError):
        pass
    else:
        return arguments
    try:
        value = _loads_lenient(arguments)
    except (ValueError, RecursionError):
        return arguments
    if not isinstance(value, (dict, list)):
        return arguments
    return dumps_arguments(value)


def clean_tool_arguments(arguments: str) -> str:
    if not isinstance(arguments, str) or not arguments.strip():
        return arguments
    strict = True
    try:
        value = json.loads(arguments)
    except (ValueError, RecursionError):
        if _fix_unbalanced_json(arguments) is not None:
            return strip_dsml(arguments) if _dsml_present(arguments) else arguments
        value = _lenient_arguments(arguments)
        if value is _MISSING:
            return arguments
        strict = False
    try:
        cleaned = _clean_argument_value(value)
    except RecursionError:
        return arguments
    if strict and cleaned == value:
        return arguments
    return dumps_arguments(cleaned)


def _lenient_arguments(arguments: str) -> Any:
    for candidate in (arguments, strip_dsml(arguments)):
        try:
            return _loads_lenient(candidate)
        except ValueError:
            continue
    return _MISSING


def _clean_call(call: ToolCall) -> ToolCall:
    arguments = call.arguments
    if not isinstance(arguments, str) or not arguments.strip():
        return call
    try:
        json.loads(arguments)
    except (ValueError, RecursionError):
        cleaned = clean_tool_arguments(_repair_arguments(arguments))
    else:
        if not _dsml_present(arguments):
            return call
        cleaned = clean_tool_arguments(arguments)
    if cleaned == arguments:
        return call
    return ToolCall(call.id, call.name, cleaned)


def _malformed_invoke_attrs(attrs: str) -> bool:
    stripped = attrs.lstrip()
    return stripped.startswith(('"', "'", "="))


def _parse_dsml_lax_tool_calls(text: str, tool_schemas: dict[str, dict[str, Any]] | None = None) -> tuple[list[ToolCall], str] | None:
    if _DSML_LAX_TAG.search(text) is None:
        return None
    block_match = _find_dsml_lax_block(text)
    block = block_match.body if block_match is not None else text
    opens = list(_DSML_LAX_OPENANY.finditer(block))
    invokes = [o for o in opens if o.group("tagname").strip().lower() not in _DSML_LAX_SKIP_TAGS and not _malformed_invoke_attrs(o.group("attrs"))]
    params = list(_iter_dsml_lax_parameters(block))
    calls: list[ToolCall] = []
    for index, invoke in enumerate(invokes):
        next_start = invokes[index + 1].start() if index + 1 < len(invokes) else len(block)
        tool_name = _lax_tool_name(invoke.group("attrs"))
        if not tool_name:
            tail = block[invoke.end() : next_start]
            tag_start = tail.find("<")
            tail_name = _DSML_LAX_TOOLNAME_TAIL.search(tail if tag_start == -1 else tail[:tag_start])
            if tail_name is not None:
                tool_name = tail_name.group(2).strip()
        if not tool_name:
            tool_name = _lax_param_tool_name(params, invoke.start(), next_start, tool_schemas)
        if not tool_name:
            continue
        param_types = _schema_for_name(tool_schemas, tool_name)
        params_by_call: dict[str, Any] = {}
        for param_start, _param_end, param_name, param_value in params:
            if param_start <= invoke.start():
                continue
            if index + 1 < len(invokes) and param_start >= next_start:
                continue
            normalized = _DSML_XML_NORMALIZE.sub(r"<\1\2>", param_value)
            open_end = block.find(">", param_start)
            open_tag = block[param_start : open_end + 1] if -1 < open_end < next_start else ""
            json_type = (param_types or {}).get(param_name) or _param_type_hint(open_tag)
            _xml_set_param(params_by_call, param_name, _xml_value(normalized, json_type))
        _unwrap_self_named(params_by_call, tool_name, param_types)
        calls.append(ToolCall.create(tool_name, params_by_call))
    if not calls and block_match is not None and params:
        inferred = _infer_tool_name_from_schemas({item[2] for item in params}, tool_schemas)
        if inferred is not None:
            param_types = _schema_for_name(tool_schemas, inferred)
            inferred_params: dict[str, Any] = {}
            for _param_start, _param_end, param_name, param_value in params:
                normalized = _DSML_XML_NORMALIZE.sub(r"<\1\2>", param_value)
                inferred_params[param_name] = _xml_value(normalized, (param_types or {}).get(param_name))
            _unwrap_self_named(inferred_params, inferred, param_types)
            calls.append(ToolCall.create(inferred, inferred_params))
    if not calls:
        return None
    spans: list[tuple[int, int]] = [(o.start(), o.end()) for o in _DSML_LAX_OPENANY.finditer(text)]
    body_offset = block_match.head.end() if block_match is not None else 0
    spans.extend((start + body_offset, end + body_offset) for start, end, _name, _value in params)
    spans.sort()
    wrapper_parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if end < cursor:
            continue
        if start > cursor:
            wrapper_parts.append(text[cursor:start])
        cursor = end
    wrapper_parts.append(text[cursor:])
    joined = " ".join(wrapper_parts)
    joined = _XML_STRAY_TOOL_CLOSE_RE.sub(" ", joined)
    joined = _XML_OPEN_TAG.sub(" ", joined)
    joined = _XML_CLOSE_TAG.sub(" ", joined)
    wrapper = " ".join(_DSML_NAKED.sub(" ", _DSML_LAX_TAG.sub(" ", joined)).split())
    return calls, wrapper


def _clip_at_call_boundary(text: str, limit: int = _MAX_PARSE_TEXT) -> str | None:
    window = text[:limit]
    best = -1
    for match in _TRUNCATE_TAG_RE.finditer(window):
        best = max(best, match.end())
    for _obj, _start, end in _iter_json_objects(window):
        best = max(best, end + 1)
    if best == -1:
        return None
    return window[:best]


def _known_name_resolver(tool_schemas: dict[str, dict[str, Any]], name: str) -> bool:
    return _schema_for_name(tool_schemas, _normalize_call_name(name, tool_schemas)) is not None


def _parse_tool_calls_impl(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None,
    report: dict[str, Any] | None,
    stripped: str | None = None,
) -> tuple[list[ToolCall], str] | None:
    if not text or not text.strip():
        return None
    if len(text) > _MAX_PARSE_TEXT:
        if report is not None:
            report["truncated"] = True
        clipped = _clip_at_call_boundary(text)
        if clipped is None:
            return None
        text = clipped
        stripped = None
    dsml_parsed = _parse_dsml_tool_calls(text, tool_schemas)
    if dsml_parsed is not None:
        if report is not None:
            report["strategies"].append("dsml")
        return dsml_parsed
    dsml_lax_parsed = _parse_dsml_lax_tool_calls(text, tool_schemas)
    if dsml_lax_parsed is not None:
        if report is not None:
            report["strategies"].append("dsml_lax")
        return dsml_lax_parsed
    if stripped is None:
        stripped = _strip_fences(_strip_dsml(text))
    extracted = _extract_json_object(stripped)
    if extracted is not None:
        obj, start, end = extracted
        wrapped_calls = _extract_wrapped_calls(obj)
        if wrapped_calls is not None:
            merged_calls = list(wrapped_calls)
            removed = bytearray(len(stripped))
            removed[start : end + 1] = b"\x01" * (end - start + 1)
            for other, other_start, other_end in _iter_json_objects(stripped):
                if other_start <= end and start <= other_end:
                    continue
                found = _extract_wrapped_calls(other)
                if found:
                    merged_calls.extend(found)
                    removed[other_start : other_end + 1] = b"\x01" * (other_end - other_start + 1)
            surrounding = _blanked(stripped, removed)
            surrounding = _XML_OPEN_TAG.sub(" ", surrounding)
            surrounding = _XML_CLOSE_TAG.sub(" ", surrounding)
            surrounding = " ".join(surrounding.split())
            wrapper_parts = []
            if surrounding:
                wrapper_parts.append(surrounding)
            inner = obj.get("content")
            if isinstance(inner, str) and inner.strip():
                wrapper_parts.append(inner.strip())
            if report is not None:
                report["strategies"].append("json_wrapped")
            _note_duplicate_keys(report, stripped, start, end)
            return merged_calls, _clean_wrapper(" ".join(wrapper_parts))
    array_calls = _parse_bare_array_calls(stripped)
    if array_calls:
        if report is not None:
            report["strategies"].append("json_array")
        return array_calls, ""
    xml_calls, wrapper = _parse_xml_tool_calls(stripped, tool_schemas)
    if xml_calls:
        if report is not None:
            report["strategies"].append("xml")
        return xml_calls, wrapper
    yaml_calls = _parse_yaml_calls(stripped)
    if yaml_calls:
        if report is not None:
            report["strategies"].append("yaml")
        return yaml_calls, ""
    call_syntax = _parse_call_syntax(stripped, tool_schemas)
    if call_syntax is not None:
        if report is not None:
            report["strategies"].append("call_syntax")
        return call_syntax
    calls: list[ToolCall] = []
    removed = bytearray(len(stripped))
    is_known = partial(_known_name_resolver, tool_schemas) if isinstance(tool_schemas, dict) and tool_schemas else None

    candidates = list(_iter_json_objects(stripped))
    balanced_span: tuple[int, int] | None = None
    if extracted is not None:
        candidates.append(extracted)
        candidates.sort(key=lambda item: item[1])
        balanced_span = (extracted[1], extracted[2])
    seen: set[tuple[int, int]] = set()
    for obj, start, end in candidates:
        span = (start, end)
        if span in seen:
            continue
        if balanced_span is not None and span != balanced_span and start <= balanced_span[1] and balanced_span[0] <= end:
            continue
        seen.add(span)
        found = _extract_calls(obj, is_known)
        if found:
            calls.extend(found)
            removed[start : end + 1] = b"\x01" * (end - start + 1)
            _note_duplicate_keys(report, stripped, start, end)
    if calls:
        wrapper = _blanked(stripped, removed)
        if report is not None:
            report["strategies"].append("json_in_prose")
        return calls, _clean_wrapper(wrapper)
    return None


def parse_tool_calls(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    tool_details: dict[str, dict[str, Any]] | None = None,
    fix_mode: str | None = None,
    provider: str = "toolparse",
) -> tuple[list[ToolCall], str] | None:
    try:
        result = _parse_tool_calls_impl(text, tool_schemas, None)
    except Exception:
        logger.debug("tool call parsing failed", exc_info=True)
        trace.capture_parse(provider, text, None, tool_schemas, error="exception")
        return None
    if result is None:
        trace.capture_parse(provider, text, None, tool_schemas, error="unrecognized")
        return None
    calls, wrapper = result
    normalized: list[ToolCall] = []
    for call in calls:
        try:
            name = _normalize_call_name(call.name, tool_schemas)
        except Exception:
            logger.debug("tool call name normalization failed", exc_info=True)
            name = call.name
        try:
            normalized.append(_clean_call(ToolCall(call.id, name, call.arguments)))
        except Exception:
            logger.debug("tool call argument cleanup failed", exc_info=True)
            normalized.append(call)
    normalized = _dedupe_calls(normalized)[0]
    before = [(call.id, call.name) for call in normalized]
    try:
        if fix_mode:
            normalized = fix_tool_calls(normalized, tool_schemas, tool_details, fix_mode)
        elif isinstance(tool_schemas, dict) and tool_schemas:
            normalized = fix_tool_calls(normalized, tool_schemas, tool_details, "auto")
    except Exception:
        logger.debug("tool call fixing failed", exc_info=True)
        trace.capture_parse(provider, text, (normalized, wrapper), tool_schemas, error="normalize")
        return normalized, wrapper
    trace.capture_fix(provider, before, [(call.id, call.name) for call in normalized])
    normalized = _dedupe_calls(normalized)[0]
    trace.capture_parse(provider, text, (normalized, wrapper), tool_schemas)
    return normalized, wrapper


def parse_tool_calls_debug(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    tool_details: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    stripped = _strip_fences(_strip_dsml(text))
    report: dict[str, Any] = {
        "text": text[:_MAX_PARSE_TEXT],
        "stripped": stripped[:_MAX_PARSE_TEXT],
        "parsed": False,
        "strategies": [],
        "calls": [],
        "renamed": [],
        "wrapper": "",
        "unrecognized": stripped[:_MAX_PARSE_TEXT],
        "fixes": [],
        "warnings": [],
        "truncated": len(text) > _MAX_PARSE_TEXT,
    }
    try:
        result = _parse_tool_calls_impl(text, tool_schemas, report, stripped)
    except RecursionError:
        logger.debug("tool call debug parsing hit recursion limit", exc_info=True)
        report["parsed"] = False
        return report
    if result is not None:
        calls, wrapper = result
        normalized = [(call, _normalize_call_name(call.name, tool_schemas)) for call in calls]
        renamed = [{"from": call.name, "to": name} for call, name in normalized if call.name != name]
        applied = [ToolCall(call.id, name, call.arguments) for call, name in normalized]
        applied = [_clean_call(call) for call in applied]
        applied, dropped = _dedupe_calls(applied)
        for call in dropped:
            report["fixes"].append({"call_id": call.id, "kind": "drop_duplicate_call", "name": call.name})
        if tool_details is not None:
            applied = fix_tool_calls(applied, tool_schemas, tool_details, "report", report)
        elif isinstance(tool_schemas, dict) and tool_schemas:
            applied = fix_tool_calls(applied, tool_schemas, tool_details, "report", report)
        report["parsed"] = True
        report["renamed"] = renamed
        report["calls"] = [{"id": call.id, "name": call.name, "arguments": call.arguments} for call in applied]
        report["wrapper"] = wrapper
        report["unrecognized"] = wrapper
    return report


def format_tool_message(tool_calls: list[ToolCall], text: str, reasoning: str | None = None) -> dict:
    message: dict = {"role": "assistant", "content": text}
    message["tool_calls"] = [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": clean_tool_arguments(call.arguments)},
        }
        for call in tool_calls
    ]
    if reasoning:
        message["reasoning_content"] = strip_dsml(reasoning)
    return message


def tool_call_deltas(tool_calls: list[ToolCall], text: str | None = None) -> list[dict]:
    deltas: list[dict] = []
    if text:
        deltas.append({"role": "assistant", "content": text})
    for index, call in enumerate(tool_calls):
        deltas.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": index,
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": ""},
                    }
                ],
            }
        )
        arguments = clean_tool_arguments(call.arguments)
        if arguments:
            step = max(1, (len(arguments) + 5) // 6)
            for offset in range(0, len(arguments), step):
                deltas.append(
                    {
                        "tool_calls": [
                            {
                                "index": index,
                                "function": {"arguments": arguments[offset : offset + step]},
                            }
                        ]
                    }
                )
    return deltas
