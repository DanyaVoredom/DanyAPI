from __future__ import annotations

import json

from danyapi.tools import parse_tool_calls, tool_schema_detail, tool_schema_map

WEATHER = {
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


def _args(text: str, tools: list[dict]) -> dict:
    parsed = parse_tool_calls(text, tool_schema_map(tools), tool_schema_detail(tools))
    assert parsed is not None
    return json.loads(parsed[0][0].arguments)


def test_unknown_arguments_are_dropped_by_default():
    assert _args('{"name": "get_weather", "arguments": {"city": "Moscow", "bogus": 1}}', [WEATHER]) == {"city": "Moscow"}


def test_unknown_arguments_are_kept_without_a_schema():
    parsed = parse_tool_calls('{"name": "get_weather", "arguments": {"city": "Moscow", "bogus": 1}}')
    assert parsed is not None
    assert json.loads(parsed[0][0].arguments) == {"city": "Moscow", "bogus": 1}


def test_unknown_arguments_are_kept_for_an_empty_plain_schema():
    parsed = parse_tool_calls('{"name": "bash", "arguments": {"cmd": "ls"}}', {"bash": {}})
    assert parsed is not None
    assert json.loads(parsed[0][0].arguments) == {"cmd": "ls"}


def test_unknown_arguments_are_kept_when_additional_properties_are_allowed():
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "additionalProperties": True,
            },
        },
    }
    assert _args('{"name": "get_weather", "arguments": {"city": "Moscow", "bogus": 1}}', [tool]) == {"city": "Moscow", "bogus": 1}


def test_unknown_arguments_are_kept_when_the_root_schema_is_a_reference():
    tool = {"type": "function", "function": {"name": "f", "parameters": {"$ref": "#/definitions/F"}}}
    assert _args('{"name": "f", "arguments": {"anything": 1}}', [tool]) == {"anything": 1}


def test_unknown_arguments_are_kept_when_a_property_spec_is_malformed():
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": "string"}}}}
    assert _args('{"name": "f", "arguments": {"x": 1}}', [tool]) == {"x": 1}


def test_untyped_properties_are_kept():
    tool = {
        "type": "function",
        "function": {"name": "f", "parameters": {"type": "object", "properties": {"mode": {"enum": ["a", "b"]}}}},
    }
    assert tool_schema_map([tool]) == {"f": {"mode": None}}
    assert _args('{"name": "f", "arguments": {"mode": "a"}}', [tool]) == {"mode": "a"}


def test_parameterless_tools_drop_invented_arguments():
    tool = {"type": "function", "function": {"name": "ping"}}
    assert _args('{"name": "ping", "arguments": {"x": 1}}', [tool]) == {}


def test_arguments_are_coerced_and_enums_are_repaired():
    tool = {
        "type": "function",
        "function": {
            "name": "do",
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["fast", "slow"]},
                    "flag": {"type": "boolean"},
                },
            },
        },
    }
    assert _args('{"name": "do", "arguments": {"count": "3", "mode": "FAST", "flag": "true"}}', [tool]) == {
        "count": 3,
        "mode": "fast",
        "flag": True,
    }


def test_nested_argument_wrappers_are_unwrapped():
    assert _args('{"name": "get_weather", "arguments": {"arguments": {"city": "Moscow"}}}', [WEATHER]) == {"city": "Moscow"}


def test_json_string_argument_wrappers_are_unwrapped():
    text = '{"name": "get_weather", "arguments": {"arguments": "{\\"city\\": \\"Paris\\"}"}}'
    assert _args(text, [WEATHER]) == {"city": "Paris"}


def test_null_and_empty_optional_values_are_dropped():
    tool = {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": ["string", "null"]},
                    "count": {"type": "integer"},
                    "other": {"type": "string"},
                },
            },
        },
    }
    assert _args('{"name": "f", "arguments": {"note": null, "count": "", "other": ""}}', [tool]) == {"note": None, "other": ""}


def test_json_strings_are_parsed_for_object_and_array_properties():
    tool = {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {"opts": {"type": "object"}, "items": {"type": "array"}}},
        },
    }
    assert _args('{"name": "f", "arguments": {"opts": "{\\"a\\": 1}", "items": "[1, 2]"}}', [tool]) == {
        "opts": {"a": 1},
        "items": [1, 2],
    }


def test_prefixed_tool_names_are_resolved():
    assert _args('{"name": "functions.get_weather", "arguments": {"city": "Moscow"}}', [WEATHER]) == {"city": "Moscow"}
    assert _args('{"name": "mcp__server__get_weather", "arguments": {"city": "Moscow"}}', [WEATHER]) == {"city": "Moscow"}


def test_alias_schemas_stay_closed_after_name_resolution():
    tool = {
        "type": "function",
        "function": {
            "name": "bash",
            "aliases": ["exec_command"],
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }
    assert _args('{"name": "exec_command", "arguments": {"command": "ls", "junk": 1}}', [tool]) == {"command": "ls"}


def test_out_of_range_numbers_are_clamped():
    tool = {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 10}},
            },
        },
    }
    assert _args('{"name": "f", "arguments": {"limit": 500}}', [tool]) == {"limit": 10}
    assert _args('{"name": "f", "arguments": {"limit": -5}}', [tool]) == {"limit": 1}


def test_nested_argument_keys_resolve_to_known_properties():
    assert _args('{"name": "get_weather", "arguments": {"params.city": "Moscow"}}', [WEATHER]) == {"city": "Moscow"}
