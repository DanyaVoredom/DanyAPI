from __future__ import annotations

import json

from danyapi.tools import clean_tool_arguments, fix_tool_calls, parse_tool_calls, parse_tool_calls_debug, tool_visible
from danyapi.tools.common import ToolCall
from danyapi.tools.names import _normalize_call_name, tool_schema_map

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}


def _schemas():
    return tool_schema_map([WEATHER_TOOL])


def test_flat_json_arguments_are_kept():
    calls, wrapper = parse_tool_calls('{"name": "get_weather", "city": "Moscow", "days": 2}', _schemas())
    assert calls is not None
    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].arguments) == {"city": "Moscow", "days": 2}
    assert wrapper.strip() == ""


def test_flat_json_arguments_survive_legacy_name_keys():
    calls, _wrapper = parse_tool_calls('{"tool": "get_weather", "city": "Moscow"}', _schemas())
    assert calls is not None
    assert json.loads(calls[0].arguments) == {"city": "Moscow"}


def test_prose_json_object_is_not_a_tool_call():
    text = 'The payload is {"name": "Alice", "age": 3}. Done.'
    assert parse_tool_calls(text, _schemas()) is None
    assert tool_visible(text, 0, False, _schemas()) == (text, len(text), False)


def test_wrapped_call_with_an_unknown_name_is_still_reported():
    text = '{"tool_calls": [{"name": "nope", "arguments": {"a": 1}}]}'
    calls, _wrapper = parse_tool_calls(text, _schemas())
    assert calls is not None
    assert calls[0].name == "nope"


def test_full_fix_keeps_arguments_when_no_schema_is_known():
    call = ToolCall("c1", "get_weather", '{"city": "Moscow"}')
    assert fix_tool_calls([call], None, None, "full")[0].arguments == '{"city": "Moscow"}'
    assert fix_tool_calls([call], {}, {}, "full")[0].arguments == '{"city": "Moscow"}'


def test_full_fix_still_drops_unknown_arguments_with_a_schema():
    call = ToolCall("c1", "get_weather", '{"city": "Moscow", "zzz": 1}')
    assert fix_tool_calls([call], _schemas(), None, "full")[0].arguments == '{"city": "Moscow"}'


def test_invalid_arguments_are_repaired_when_possible():
    calls, _wrapper = parse_tool_calls('{"name": "get_weather", "arguments": "{city: Moscow}"}', _schemas())
    assert calls is not None
    assert json.loads(calls[0].arguments) == {"city": "Moscow"}


def test_clean_arguments_never_leaves_broken_json():
    assert clean_tool_arguments('{"a": <|DSML|x|>}') == '{"a": <|DSML|x|>}'
    assert json.loads(clean_tool_arguments('{"a": "<|DSML|x|>"}')) == {"a": " "}
    assert clean_tool_arguments("plain text") == "plain text"


def test_streaming_hides_a_line_start_call_before_the_paren_arrives():
    schemas = _schemas()
    piece, shown, complete = tool_visible("text\n", 0, False, schemas)
    assert (piece, shown, complete) == ("text\n", 5, False)
    piece, shown, complete = tool_visible("text\nget_wea", 5, False, schemas)
    assert (piece, shown, complete) == ("", 5, False)
    piece, shown, complete = tool_visible("text\nget_weather", 5, False, schemas)
    assert (piece, shown, complete) == ("", 5, False)
    piece, shown, complete = tool_visible('text\nget_weather("Moscow")', 5, False, schemas)
    assert (piece, shown, complete) == ("", 5, True)


def test_streaming_releases_a_line_that_only_looked_like_a_tool_name():
    schemas = _schemas()
    piece, shown, complete = tool_visible("text\nget_wea", 0, False, schemas)
    assert (piece, shown, complete) == ("text\n", 5, False)
    body = "text\nget_weather is fine"
    piece, shown, complete = tool_visible(body, 5, False, schemas)
    assert (piece, shown, complete) == ("get_weather is fine", len(body), False)


def test_name_normalization_survives_non_string_schema_keys():
    schemas = {1: {"a": "string"}, "ok": {"b": "string", "_aliases": ["zzz"]}}
    assert _normalize_call_name("OK", schemas) == "ok"
    assert _normalize_call_name("o-k", schemas) == "ok"
    assert _normalize_call_name("zzz", schemas) == "ok"
    assert _normalize_call_name("missing", schemas) == "missing"


def test_pipe_tool_marker_is_not_left_in_the_wrapper():
    text = 'pre <|tool_call|>{"name": "get_weather", "arguments": {"city": "Moscow"}}<|/tool_call|>'
    calls, wrapper = parse_tool_calls(text)
    assert calls is not None
    assert calls[0].name == "get_weather"
    assert wrapper == "pre"


def test_embedded_json_object_larger_than_the_walk_limit_is_parsed():
    payload = "a" * 20000
    text = '{"name": "get_weather", "arguments": {"city": "first"}} {"name": "get_weather", "arguments": {"city": "' + payload + '"}}'
    calls, _wrapper = parse_tool_calls(text)
    assert calls is not None
    assert [json.loads(call.arguments)["city"] for call in calls] == ["first", payload]


def test_debug_report_flags_duplicate_json_keys():
    text = '{"name": "get_weather", "name": "get_weather", "arguments": {"city": "Moscow"}}'
    report = parse_tool_calls_debug(text)
    assert report["parsed"] is True
    assert "duplicate json key: name" in report["warnings"]


def test_debug_report_finds_duplicate_keys_in_lenient_json():
    text = "{'name': 'get_weather', 'name': 'get_weather', 'arguments': {'city': 'Moscow'}}"
    report = parse_tool_calls_debug(text)
    assert report["parsed"] is True
    assert "duplicate json key: name" in report["warnings"]
