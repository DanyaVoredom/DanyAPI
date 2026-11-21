from __future__ import annotations

import hashlib
import json
import re
import threading
from typing import Any

from . import trace
from .common import _json_safe, _tool_function, dumps_arguments
from .dsml import _strip_dsml
from .names import _resolved_prop_type, _value_signature

MAX_SCHEMA_FIELD = 2000
MAX_SCHEMA_NAME = 200
_SCHEMA_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

TOOL_CALL_INSTRUCTION = (
    "{functions}\n\n"
    "To call a function, reply with ONLY:\n"
    "<tool_calls>\n"
    '<invoke name="FN">\n'
    '<parameter name="ARG">value</parameter>\n'
    "</invoke>\n"
    "</tool_calls>\n"
    "Use the exact function names and argument keys from the list above.\n"
    'The numbers (1, 2, ...) only help you scan the list; always write the real function name in <invoke name="...">.\n'
    'The function name goes only into the <invoke name="..."> attribute; never write a function name inside a <parameter> tag.\n'
    "Never invent a function name or an argument key that is not in the list.\n"
    "Use only argument values that are real and present in the conversation; never guess or fabricate a value.\n"
    "If no listed function fits or a required value is unknown, reply with normal text instead of calling a function.\n"
    "Put independent calls in separate sibling <invoke> elements.\n"
    "Before sending, check the call: every function name and argument key appears in the list above, "
    "every required argument is present, and the same call with the same arguments was not sent before.\n"
    'Never split or nest tags inside the name attribute: <invoke name="FN"> is the only accepted shape, '
    'broken forms such as name="parameter name=..." are forbidden.\n'
    "You only write the call text and the environment runs it: never claim a call ran, never invent tool output, "
    "and never repeat a result that was already reported.\n"
    "Argument values must be JSON-compatible: numbers without quotes, true or false without quotes, objects and arrays as JSON.\n"
    "If you already tried to call a function but received no tool result, do not repeat the same broken output. "
    "Look at the format above and re-emit the tool call exactly in that format.\n"
    "If your previous reply was empty or cut off, re-emit the full tool call in the format above.\n"
    "A malformed call, a wrong argument name or value, or a call that fails is your own mistake and your fault alone; "
    "never blame the tool, the format, the user or the system. Read the error, correct the call and re-emit it.\n"
    "No text before or after the <tool_calls> block.\n"
    "{examples}"
    "{choice}"
)

TOOL_TAIL_REMINDER = (
    "Continue the conversation and provide the final answer based on the tool results.\n"
    "If another function call is needed, reply with only the <tool_calls> XML block in the defined format.\n"
    "The format is exactly:\n"
    "<tool_calls>\n"
    '<invoke name="FN">\n'
    '<parameter name="ARG">value</parameter>\n'
    "</invoke>\n"
    "</tool_calls>\n"
    "If a previous attempt to call a function produced no result, look at the format and re-emit the call in it. Do not invent a different format.\n"
    "Read every tool result fully, including its error output. If a call failed, correct the wrong name, key, value or format "
    "and send the fixed call once; never resend the identical failed call and never repeat a result that was already reported.\n"
    "A malformed call, a wrong argument name or value, or a call that fails is your own mistake and your fault alone; "
    "never blame the tool, the format, the user or the system. Correct the call and re-emit it.\n"
    "If not, reply with your final answer."
)

NO_TOOL_TAIL_REMINDER = (
    "No functions are available for this turn. Continue the conversation and provide the final answer based on the tool results. "
    "Do not write a tool call block."
)

CHOICE_INSTRUCTIONS = {
    "required": "You MUST call one or more functions from the list above. Call no function that is not in the list.",
    "function": "You MUST call a function from the list above. Call no function that is not in the list.",
}

JSON_MODE_INSTRUCTION = (
    "You must reply with ONLY a valid JSON object.{constraints}\nDo not wrap the JSON in markdown fences. Do not add any text before or after the JSON object."
)


def _choice_name(tool_choice: Any) -> str | None:
    if isinstance(tool_choice, str):
        return "required" if tool_choice == "any" else tool_choice
    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        if choice_type in ("none", "required"):
            return choice_type
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
        if isinstance(choice_type, str) and choice_type not in ("auto", "function"):
            return choice_type
    return None


def _argument_summary(fn: dict) -> str | None:
    params = fn.get("parameters")
    if not isinstance(params, dict):
        return None
    properties = params.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    required = params.get("required")
    required_names = {item for item in required if isinstance(item, str)} if isinstance(required, list) else set()
    parts: list[str] = []
    for key, prop in properties.items():
        if not isinstance(key, str) or not key:
            continue
        prop_type = prop if isinstance(prop, str) else _resolved_prop_type(prop)
        if isinstance(prop_type, str) and prop_type:
            parts.append(_schema_field(f"{key} ({prop_type}{', required' if key in required_names else ', optional'})", escape_markup=True))
        elif key in required_names:
            parts.append(_schema_field(f"{key} (required)", escape_markup=True))
        else:
            parts.append(_schema_field(key, escape_markup=True))
    return ", ".join(parts) if parts else None


def _schema_field(value: Any, limit: int = MAX_SCHEMA_FIELD, escape_markup: bool = False) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = str(value)
        except RecursionError:
            text = type(value).__name__
    text = _SCHEMA_CONTROL_RE.sub(" ", text)
    text = " ".join(text.split())
    if escape_markup:
        text = _escape_markup(text)
    if len(text) > limit:
        text = text[:limit] + " ...[truncated]"
    return text


def _schema_json(value: Any) -> str | None:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError, RecursionError):
        return None


def _without_param_descriptions(params: Any) -> Any:
    if not isinstance(params, dict):
        return params
    properties = params.get("properties")
    if not isinstance(properties, dict):
        return params
    compact = dict(params)
    compact["properties"] = {
        name: {key: value for key, value in spec.items() if key != "description"} if isinstance(spec, dict) else spec for name, spec in properties.items()
    }
    return compact


def _fit_params_json(params: Any) -> str | None:
    rendered = _schema_json(params)
    if rendered is None:
        return None
    if len(_escape_markup(rendered)) <= MAX_SCHEMA_FIELD:
        return rendered
    compact = _without_param_descriptions(params)
    rendered = _schema_json(compact)
    if rendered is not None and len(_escape_markup(rendered)) <= MAX_SCHEMA_FIELD:
        return rendered
    if not isinstance(compact, dict):
        return None
    properties = compact.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    raw_required = compact.get("required")
    required = {name for name in raw_required if isinstance(name, str)} if isinstance(raw_required, list) else set()
    keep = dict(properties)
    for name in reversed([key for key in properties if key not in required]):
        keep.pop(name, None)
        candidate = dict(compact)
        candidate["properties"] = dict(keep)
        rendered = _schema_json(candidate)
        if rendered is not None and len(_escape_markup(rendered)) <= MAX_SCHEMA_FIELD:
            return rendered
    typed = {name: _resolved_prop_type(spec) for name, spec in keep.items()}
    summary: dict[str, Any] = {"type": compact.get("type", "object"), "properties": typed}
    if required:
        summary["required"] = [name for name in keep if name in required]
    for key in ("additionalProperties", "description", "title"):
        if key in compact:
            summary[key] = compact[key]
    rendered = _schema_json(summary)
    if rendered is not None and len(_escape_markup(rendered)) <= MAX_SCHEMA_FIELD:
        return rendered
    return None


def _params_field(params: Any) -> str:
    parsed = params
    if isinstance(params, str):
        try:
            parsed = json.loads(params)
        except (TypeError, ValueError, RecursionError):
            return _schema_field(params, escape_markup=True)
    rendered = _fit_params_json(parsed)
    if rendered is not None:
        return _schema_field(rendered, escape_markup=True)
    if isinstance(parsed, dict):
        return ""
    fallback = _schema_json(parsed)
    if fallback is None:
        return _schema_field(params, escape_markup=True)
    return _schema_field(fallback, escape_markup=True)


def _wrap_block(tag: str, text: str, attrs: str = "") -> str:
    return f"<{tag}{attrs}>{text}</{tag}>"


def append_user_content(prompt: str, extra: str) -> str:
    if not extra:
        return prompt
    close = "</user>"
    tail = prompt.rstrip()
    if tail.endswith(close):
        return f"{tail[: -len(close)]}\n{extra}{close}"
    return f"{prompt}\n\n{extra}" if prompt else extra


def _attr_text(value: Any) -> str:
    return _schema_field(value, MAX_SCHEMA_NAME, escape_markup=True).replace('"', "&quot;")


EXAMPLE_LIMIT = 3
EXAMPLE_PARAM_LIMIT = 4
EXAMPLE_VALUES = {
    "string": "value",
    "integer": "1",
    "number": "1.5",
    "boolean": "true",
    "null": "null",
    "object": '{"key": "value"}',
    "array": '["value"]',
}


def _example_value(spec: Any) -> str | None:
    if isinstance(spec, str):
        return EXAMPLE_VALUES.get(spec)
    if not isinstance(spec, dict):
        return None
    enum = spec.get("enum")
    if isinstance(enum, list) and enum:
        first = enum[0]
        if isinstance(first, bool):
            return "true" if first else "false"
        if isinstance(first, str):
            return _schema_field(first, escape_markup=True)
        if isinstance(first, (int, float)):
            return dumps_arguments(first)
        return None
    typ = spec.get("type")
    if isinstance(typ, list):
        typ = next((item for item in ("string", "integer", "number", "boolean", "array", "object") if item in typ), None)
    return EXAMPLE_VALUES.get(typ) if isinstance(typ, str) else None


def _json_example_param(spec: Any) -> bool:
    if not isinstance(spec, dict):
        return False
    typ = spec.get("type")
    if isinstance(typ, list):
        return any(candidate in ("array", "object") for candidate in typ)
    return typ in ("array", "object")


def _example_parameters(fn: dict) -> list[tuple[str, str]]:
    params = fn.get("parameters")
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except (TypeError, ValueError, RecursionError):
            return []
    if not isinstance(params, dict):
        return []
    properties = params.get("properties")
    if not isinstance(properties, dict):
        return []
    required = params.get("required")
    required_names = [item for item in required if isinstance(item, str)] if isinstance(required, list) else []
    ordered = [name for name in required_names if name in properties]
    if not ordered:
        ordered = [name for name, spec in properties.items() if _json_example_param(spec)]
    result: list[tuple[str, str]] = []
    for name in ordered:
        if len(result) >= EXAMPLE_PARAM_LIMIT:
            break
        if not isinstance(name, str) or not name:
            continue
        value = _example_value(properties.get(name))
        if value is None:
            continue
        result.append((name, value))
    return result


def _example_blocks(functions: list[dict]) -> str:
    blocks: list[str] = []
    for fn in functions:
        if len(blocks) >= EXAMPLE_LIMIT:
            break
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        lines = ["<tool_calls>", f'<invoke name="{_attr_text(name)}">']
        for param, value in _example_parameters(fn):
            lines.append(f'<parameter name="{_attr_text(param)}">{value}</parameter>')
        lines.append("</invoke>")
        lines.append("</tool_calls>")
        blocks.append("\n".join(lines))
    if not blocks:
        return ""
    return "Examples of correct calls (replace the placeholders with real values):\n" + "\n".join(blocks) + "\n"


_render_cache: dict[tuple[Any, ...], str] = {}
_render_cache_lock = threading.Lock()
_RENDER_CACHE_MAX = 64


def _tool_functions(tools: list[Any] | None) -> list[dict]:
    functions: list[dict] = []
    seen: set[str] = set()
    for tool in tools or ():
        fn = _tool_function(tool)
        if fn is None or not isinstance(fn.get("name"), str):
            continue
        name = fn["name"].strip()
        if not name or name in seen:
            continue
        seen.add(name)
        if name != fn["name"]:
            fn = {**fn, "name": name}
        functions.append(fn)
    return functions


def render_tool_schema(tools: list[Any] | None, tool_choice: Any = None) -> str | None:
    if not tools:
        return None
    functions = _tool_functions(tools)
    if not functions:
        return None
    choice = _choice_name(tool_choice)
    if choice == "none":
        return None
    cache_key = (tuple(_value_signature(fn) for fn in functions), choice)
    with _render_cache_lock:
        cached = _render_cache.get(cache_key)
    if cached is not None:
        return cached
    lines = []
    for i, fn in enumerate(functions, start=1):
        lines.append(f"{i}. name: {_schema_field(fn['name'], MAX_SCHEMA_NAME, escape_markup=True)}")
        if fn.get("description"):
            lines.append(f"   description: {_schema_field(fn['description'], escape_markup=True)}")
        params = fn.get("parameters")
        if params is not None:
            params_field = _params_field(params)
            if params_field:
                lines.append(f"   parameters: {params_field}")
            argument_summary = _argument_summary(fn)
            if argument_summary:
                lines.append(f"   arguments: {_schema_field(argument_summary)}")
    if choice in CHOICE_INSTRUCTIONS:
        choice_line = CHOICE_INSTRUCTIONS[choice]
    elif isinstance(choice, str) and choice not in ("auto", "none", "required"):
        folded = choice.strip().casefold()
        target = next((fn["name"] for fn in functions if fn["name"].casefold() == folded), None)
        if target is not None:
            choice_line = f"You MUST call exactly the function {_schema_field(target, MAX_SCHEMA_NAME, escape_markup=True)} and no other functions."
        else:
            choice_line = "If you do not need to call any function, reply normally with your answer and do not invent a tool call."
    else:
        choice_line = "If you do not need to call any function, reply normally with your answer and do not invent a tool call."
    body = TOOL_CALL_INSTRUCTION.format(
        functions="\n".join(lines),
        choice=choice_line,
        examples=_example_blocks(functions),
    )
    rendered = f"<tools>\n{body}\n</tools>"
    with _render_cache_lock:
        while len(_render_cache) >= _RENDER_CACHE_MAX:
            _render_cache.pop(next(iter(_render_cache)), None)
        _render_cache[cache_key] = rendered
    return rendered


def _content_text(content: Any, *, with_images: bool = False, separator: str = "") -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "image_url" and with_images:
                    image_url = item.get("image_url")
                    if isinstance(image_url, str):
                        parts.append(image_url)
                    elif isinstance(image_url, dict) and isinstance(image_url.get("url"), str):
                        parts.append(image_url["url"])
        result = separator.join(parts)
        return result if separator else result.strip()
    return ""


def _msg_field(msg: Any, key: str, default: Any = None) -> Any:
    if isinstance(msg, dict):
        return msg.get(key, default)
    return getattr(msg, key, default)


def _tool_calls(msg: Any) -> list:
    calls = _msg_field(msg, "tool_calls", None)
    return list(calls) if isinstance(calls, (list, tuple)) else []


def _escape_markup(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_BLOCK_TAG_START_RE = re.compile(
    r"<(?=/?(?:tool\s*calls?|tool_calls?|function\s*calls?|function_calls?|invoke|parameter|tool_result|tools|json_mode|user|system|assistant)\b)",
    re.IGNORECASE,
)


def _neutralize_block_tags(text: str) -> str:
    return _BLOCK_TAG_START_RE.sub("&" + "lt;", text)


MAX_FINGERPRINT_CHARS = 256
MAX_FINGERPRINT_FULL = 65536


def _fingerprint_part(value: str) -> str:
    size = len(value)
    if size <= MAX_FINGERPRINT_CHARS:
        return value
    head = value[:MAX_FINGERPRINT_CHARS]
    tail = value[-MAX_FINGERPRINT_CHARS:]
    if size <= MAX_FINGERPRINT_FULL:
        body = hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()
    else:
        digest = hashlib.sha256()
        for offset in range(0, size, MAX_FINGERPRINT_FULL):
            digest.update(value[offset : offset + MAX_FINGERPRINT_FULL].encode("utf-8", "replace"))
        body = digest.hexdigest()
    return f"{size}:{body}:{head}:{tail}"


def _fingerprint_parts(content: Any) -> list[str]:
    parts: list[str] = []
    if isinstance(content, str):
        candidates = [content]
    elif isinstance(content, list):
        candidates = []
        for item in content:
            if isinstance(item, str):
                candidates.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    candidates.append(item["text"])
                elif item.get("type") == "image_url":
                    image = item.get("image_url")
                    if isinstance(image, str):
                        candidates.append(image)
                    elif isinstance(image, dict) and isinstance(image.get("url"), str):
                        candidates.append(image["url"])
    else:
        return parts
    return [_fingerprint_part(value) for value in candidates]


def context_sequence(messages: list[Any], user: str | None = None) -> tuple[str, ...]:
    sequence: list[str] = []
    scope = user or ""
    for msg in messages:
        role = _msg_field(msg, "role", "user")
        if role not in ("system", "user"):
            continue
        parts = _fingerprint_parts(_msg_field(msg, "content", ""))
        if not parts or not "".join(parts).strip():
            continue
        digest = hashlib.sha256()
        digest.update(f"{role}\0{scope}\0".encode())
        for part in parts:
            digest.update(b"\0")
            digest.update(part.encode("utf-8", "replace"))
        sequence.append(digest.hexdigest())
    return tuple(sequence)


def _render_tool_call_mention(call: Any) -> str:
    if not isinstance(call, dict):
        return ""
    fn = call.get("function")
    if isinstance(fn, dict):
        name = fn.get("name") or ""
        args = fn.get("arguments") or ""
    else:
        name = call.get("name") or ""
        args = call.get("arguments") or ""
    if isinstance(args, (dict, list)):
        args = dumps_arguments(args)
    name = _schema_field(name, MAX_SCHEMA_NAME, escape_markup=True)
    args = _schema_field(args, MAX_SCHEMA_FIELD, escape_markup=True)
    return f"[assistant called {name}({args})]"


def render_message(msg: Any) -> str:
    role = _msg_field(msg, "role", "user")
    text = _strip_dsml(_content_text(_msg_field(msg, "content", "")))
    if role in ("user", "system", "developer"):
        return _wrap_block("system" if role == "developer" else role, _neutralize_block_tags(text)) if text else ""
    if role == "assistant":
        parts = []
        if text:
            parts.append(_neutralize_block_tags(text))
        for call in _tool_calls(msg):
            mention = _render_tool_call_mention(call)
            if mention:
                parts.append(mention)
        content = _msg_field(msg, "content", None)
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_call":
                    mention = _render_tool_call_mention(item)
                    if mention:
                        parts.append(mention)
        if not parts:
            return ""
        return _wrap_block("assistant", "; ".join(parts))
    if role == "tool":
        tool_call_id = _msg_field(msg, "tool_call_id", None)
        attrs = f' id="{_attr_text(tool_call_id)}"' if tool_call_id else ""
        return _wrap_block("tool_result", _escape_markup(text), attrs)
    if role == "function":
        name = _msg_field(msg, "name", None)
        attrs = f' name="{_attr_text(name)}"' if name else ""
        return _wrap_block("tool_result", _escape_markup(text), attrs)
    return text


def _render_history(messages: list[Any]) -> str:
    parts = []
    for msg in messages:
        block = render_message(msg)
        if block:
            parts.append(block)
    return "\n\n".join(parts)


def tool_tail_reminder(tools: list[Any] | None, tool_choice: Any = None) -> str:
    if _choice_name(tool_choice) == "none":
        return NO_TOOL_TAIL_REMINDER
    functions = _tool_functions(tools)
    if not functions:
        return TOOL_TAIL_REMINDER
    examples = _example_blocks(functions)
    if not examples:
        return TOOL_TAIL_REMINDER
    return f"{TOOL_TAIL_REMINDER}\n{examples.rstrip()}\n"


def _render_tool_tail(
    messages: list[Any],
    remind: bool = True,
    tools: list[Any] | None = None,
    tool_choice: Any = None,
) -> str:
    parts = []
    for msg in messages:
        role = _msg_field(msg, "role", None)
        if role in ("tool", "function"):
            block = render_message(msg)
            if block:
                parts.append(block)
    if remind:
        parts.append(tool_tail_reminder(tools, tool_choice))
    return "\n\n".join(parts)


def extract_last_user(messages: list[Any]) -> str:
    if not messages:
        raise ValueError("messages is required")
    for msg in reversed(messages):
        if _msg_field(msg, "role", None) != "user":
            continue
        content = _msg_field(msg, "content", None)
        if content is None:
            continue
        if isinstance(content, str):
            return _strip_dsml(content)
        if isinstance(content, list):
            parts = []
            has_image = False
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if isinstance(item.get("text"), str):
                        parts.append(item["text"])
                    elif item.get("type") == "image_url":
                        has_image = True
            text = _strip_dsml("".join(parts)).strip()
            if text:
                return text
            if has_image:
                return ""
            continue
        continue
    raise ValueError("no user message found")


def is_tool_round(messages: list[Any]) -> bool:
    for msg in messages:
        role = _msg_field(msg, "role", None)
        if role in ("tool", "function"):
            return True
        if role == "assistant" and _tool_calls(msg):
            return True
        content = _msg_field(msg, "content", None)
        if role == "assistant" and isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_call":
                    return True
    return False


def _has_history(messages: list[Any]) -> bool:
    user_count = 0
    for msg in messages:
        role = _msg_field(msg, "role", None)
        if role == "user":
            user_count += 1
            continue
        text = _content_text(_msg_field(msg, "content", ""))
        if role == "assistant" and (text or _tool_calls(msg)):
            return True
        if role in ("tool", "function") and text:
            return True
    return user_count > 1


def _tail_after_last_user(messages: list[Any]) -> list[Any]:
    index = -1
    for i, msg in enumerate(messages):
        if _msg_field(msg, "role", None) == "user":
            index = i
    if index < 0:
        return list(messages)
    return list(messages[index + 1 :])


def extract_system(messages: list[Any]) -> str:
    parts = []
    for msg in messages:
        if _msg_field(msg, "role", None) in ("system", "developer"):
            text = _strip_dsml(_content_text(_msg_field(msg, "content", ""))).strip()
            if text:
                parts.append(text)
    return "\n".join(parts)


def render_json_mode(response_format: Any) -> str | None:
    if response_format is None:
        return None
    constraints = ""
    schema: Any = None
    if isinstance(response_format, str):
        if response_format != "json_object":
            return None
    elif isinstance(response_format, dict):
        rtype = response_format.get("type")
        if rtype == "json_schema":
            raw = response_format.get("json_schema")
            schema = raw.get("schema") if isinstance(raw, dict) else None
        elif rtype != "json_object":
            return None
    else:
        return None
    if schema is not None:
        try:
            rendered = json.dumps(_json_safe(schema), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            rendered = _schema_field(schema)
        constraints = f"\nThe JSON object must match this JSON Schema:\n{_escape_markup(rendered)}"
    return JSON_MODE_INSTRUCTION.format(constraints=constraints)


def build_prompt(
    messages: list[Any],
    tools: list[Any] | None = None,
    tool_choice: Any = None,
    has_session: bool = False,
    response_format: Any = None,
    provider: str = "client",
) -> tuple[str, bool]:
    trace.capture_tool_results(messages, provider)
    prompt, tool_mode = _render_prompt(messages, tools, tool_choice, has_session, response_format)
    trace.capture_prompt(provider, messages, tools, tool_choice, prompt, tool_mode)
    return prompt, tool_mode


def _render_prompt(
    messages: list[Any],
    tools: list[Any] | None = None,
    tool_choice: Any = None,
    has_session: bool = False,
    response_format: Any = None,
) -> tuple[str, bool]:
    schema = render_tool_schema(tools, tool_choice)
    tools_present = schema is not None
    tools_allowed = _choice_name(tool_choice) != "none"
    raw_json = render_json_mode(response_format)
    json_block = _wrap_block("json_mode", raw_json) if raw_json else None

    if has_session:
        tail = _tail_after_last_user(messages)
        if is_tool_round(tail):
            return _render_tool_tail(tail, remind=tools_allowed, tools=tools, tool_choice=tool_choice), tools_allowed
        base = extract_last_user(messages)
        blocks = []
        if json_block:
            blocks.append(json_block)
        choice = _choice_name(tool_choice)
        if schema and choice is not None and choice not in ("auto", "none"):
            blocks.append(schema)
        blocks.append(_wrap_block("user", base))
        return "\n\n".join(blocks), tools_present

    tool_round_active = is_tool_round(messages)
    if tool_round_active or _has_history(messages):
        history = _render_history(messages)
        blocks = []
        if json_block:
            blocks.append(json_block)
        if schema:
            blocks.append(schema)
        if history:
            blocks.append(history)
        prompt = "\n\n".join(blocks)
        if not prompt.strip():
            prompt = schema or _wrap_block("user", extract_last_user(messages))
        return prompt, (tools_present or tool_round_active) and tools_allowed

    base = extract_last_user(messages)
    blocks = []
    system = extract_system(messages)
    if system:
        blocks.append(_wrap_block("system", system))
    if schema:
        blocks.append(schema)
    if json_block:
        blocks.append(json_block)
    blocks.append(_wrap_block("user", base))
    return "\n\n".join(blocks), tools_present
