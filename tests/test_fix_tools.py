from __future__ import annotations

import json
import time

import danyapi.tools.boundary as bnd
import danyapi.tools.dsml as dsm
import danyapi.tools.repair as rp
from danyapi.tools import DsmlFilter, fix_tool_calls, parse_tool_calls, strip_dsml, tool_schema_detail, tool_schema_map, tool_visible
from danyapi.tools.common import ToolCall


def _schemas(*names: str) -> dict[str, dict]:
    return {name: {} for name in names}


def test_single_quoted_call_with_a_brace_in_a_string_parses_once():
    parsed = parse_tool_calls("{'name': 'bash', 'cmd': 'echo }', 'timeout': 5}", _schemas("bash"))
    assert parsed is not None
    calls, _wrapper = parsed
    assert [(call.name, json.loads(call.arguments)) for call in calls] == [("bash", {"cmd": "echo }", "timeout": 5})]


def test_single_quoted_call_with_nested_arguments_parses_once():
    parsed = parse_tool_calls("{'name': 'bash', 'cmd': 'echo }', 'arguments': {'timeout': 5}}", _schemas("bash"))
    assert parsed is not None
    calls, _wrapper = parsed
    assert len(calls) == 1
    assert calls[0].name == "bash"
    assert json.loads(calls[0].arguments) == {"timeout": 5}


def test_single_quoted_calls_keep_their_scan_order():
    text = "{'name': 'a', 'cmd': 'x }'}\n{'name': 'b', 'cmd': 'y }'}"
    parsed = parse_tool_calls(text, _schemas("a", "b"))
    assert parsed is not None
    calls, _wrapper = parsed
    assert [call.name for call in calls] == ["a", "b"]
    assert [json.loads(call.arguments) for call in calls] == [{"cmd": "x }"}, {"cmd": "y }"}]


def test_double_quoted_call_with_a_brace_in_a_string_still_parses_once():
    parsed = parse_tool_calls('{"name": "bash", "cmd": "echo }", "timeout": 5}', _schemas("bash"))
    assert parsed is not None
    calls, _wrapper = parsed
    assert len(calls) == 1


def test_lax_unquoted_candidates_stop_at_the_last_terminator_start():
    assert list(dsm._lax_unquoted_candidates(0, 100, [50, 60], 40)) == []
    assert list(dsm._lax_unquoted_candidates(0, 100, [50, 60], 55)) == [(50, 50)]
    assert list(dsm._lax_unquoted_candidates(0, 100, [50, 60], None)) == [(60, 60), (50, 50)]


def test_lax_parameters_reject_a_distant_terminator_without_walking_every_angle():
    text = "<|DSML|x></parameter>" + "parameter name=" * 600 + ">" * 600
    assert list(dsm._iter_dsml_lax_parameters(text)) == []


def test_dsml_filter_chunked_pending_tag_matches_strip():
    text = "<|DSML|invoke" + "x" * 4096
    for chunk in (1, 8, 97):
        flt = DsmlFilter()
        out = "".join(flt.feed(text[index : index + chunk]) for index in range(0, len(text), chunk))
        out += flt.flush()
        assert out == strip_dsml(text)


def test_dsml_filter_releases_a_pending_tag_when_markup_arrives():
    full = "<|DSML|invoke" + "x" * 4096 + "<div>tail"
    flt = DsmlFilter()
    out = "".join(flt.feed(full[index : index + 37]) for index in range(0, len(full), 37))
    out += flt.flush()
    assert out == strip_dsml(full)


def test_tool_visible_holds_a_closing_tool_boundary_streamed_char_by_char():
    body = '</invoke> {"name": "bash", "arguments": {"cmd": "ls"}}\n'
    bnd._boundary_cache.clear()
    shown = 0
    hidden = False
    pieces = []
    for index in range(len(body)):
        piece, shown, hidden = tool_visible(body[: index + 1], shown, hidden, {"bash": {"cmd": "string"}})
        pieces.append(piece)
        if hidden:
            break
    assert hidden is True
    assert "</invoke" not in "".join(pieces)


def test_tool_visible_holds_partial_closing_tags_that_overlap_html_names():
    for prefix in ("</i", "</in", "</inv", "</invoke"):
        bnd._boundary_cache.clear()
        assert tool_visible(prefix, 0, False, {"bash": {}}) == ("", 0, False)
    bnd._boundary_cache.clear()
    assert tool_visible("</invoke>", 0, False, {"bash": {}}) == ("", 0, True)


def test_dsml_filter_holds_an_unterminated_tag_with_a_late_closer():
    text = '<|DSML|invoke name="x"' + "a" * 70000 + ">"
    flt = DsmlFilter()
    out = "".join(flt.feed(text[index : index + 32770]) for index in range(0, len(text), 32770))
    out += flt.flush()
    assert strip_dsml(text) == " "
    assert out == " "


def test_dsml_filter_holds_an_unterminated_tag_under_a_small_cap(monkeypatch):
    monkeypatch.setattr(dsm, "MAX_BUFFER_CHARS", 16)
    text = '<|DSML|invoke name="x"' + "a" * 200 + ">"
    flt = DsmlFilter()
    out = "".join(flt.feed(text[index : index + 64]) for index in range(0, len(text), 64))
    out += flt.flush()
    assert out == " "


def test_dsml_filter_keeps_releasing_marker_junk_under_a_small_cap(monkeypatch):
    monkeypatch.setattr(dsm, "MAX_BUFFER_CHARS", 16)
    flt = DsmlFilter()
    emitted = "".join(flt.feed("<|") for _ in range(64))
    assert emitted
    assert len(flt._buf) <= 16


def test_repair_keeps_non_ascii_attribute_names():
    assert rp.repair_tool_text('<|DSML|invoke \u0438\u043c\u044f="x">') == '<invoke \u0438\u043c\u044f="x"></invoke>'
    assert rp.repair_tool_text('<|DSML|invoke \u4e2d\u6587="1">') == '<invoke \u4e2d\u6587="1"></invoke>'


def test_repair_still_strips_dsml_pipe_decoration_from_attributes():
    assert rp.repair_tool_text('<|DSML|invoke\uff5cname="x">') == '<invoke name="x"></invoke>'
    assert rp.repair_tool_text('<|DSML|invoke |||name="x">') == '<invoke name="x"></invoke>'


def _default_tool(prop: dict) -> list[dict]:
    parameters = {"type": "object", "properties": {"mode": prop}, "required": ["mode"]}
    return [{"type": "function", "function": {"name": "g", "parameters": parameters}}]


def test_fix_tool_calls_applies_an_enum_default_without_warning():
    tools = _default_tool({"type": "string", "enum": ["a", "b"], "default": "c"})
    report = {"fixes": [], "warnings": []}
    fixed = fix_tool_calls([ToolCall.create("g", {})], tool_schema_map(tools), tool_schema_detail(tools), "full", report)
    assert json.loads(fixed[0].arguments) == {"mode": "c"}
    assert report["warnings"] == []
    assert any(item["kind"] == "default" for item in report["fixes"])


def test_fix_tool_calls_keeps_a_null_default_for_a_string_property():
    tools = _default_tool({"type": "string", "default": None})
    report = {"fixes": [], "warnings": []}
    fixed = fix_tool_calls([ToolCall.create("g", {})], tool_schema_map(tools), tool_schema_detail(tools), "full", report)
    assert json.loads(fixed[0].arguments) == {"mode": None}
    assert report["warnings"] == []


def test_fix_tool_calls_still_warns_about_a_caller_enum_mismatch():
    tools = _default_tool({"type": "string", "enum": ["a", "b"], "default": "a"})
    report = {"fixes": [], "warnings": []}
    fix_tool_calls([ToolCall.create("g", {"mode": "zzz"})], tool_schema_map(tools), tool_schema_detail(tools), "report", report)
    assert any(item["kind"] == "enum_mismatch" for item in report["warnings"])


def test_fix_tool_calls_still_fixes_default_value_types():
    tools = _default_tool({"type": "integer", "default": "5"})
    report = {"fixes": [], "warnings": []}
    fixed = fix_tool_calls([ToolCall.create("g", {})], tool_schema_map(tools), tool_schema_detail(tools), "full", report)
    assert json.loads(fixed[0].arguments) == {"mode": 5}


def test_parse_tool_calls_dedupes_after_argument_coercion():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "g",
                "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}},
            },
        }
    ]
    text = '{"tool_calls": [{"name": "g", "arguments": {"n": "1"}}, {"name": "g", "arguments": {"n": 1}}]}'
    parsed = parse_tool_calls(text, tool_schema_map(tools), tool_schema_detail(tools))
    assert parsed is not None
    calls, _wrapper = parsed
    assert [(call.name, call.arguments) for call in calls] == [("g", '{"n": 1}')]


def test_tool_call_name_is_trimmed():
    parsed = parse_tool_calls('{"tool_calls": [{"name": "  g  ", "arguments": {"n": 1}}]}')
    assert parsed is not None
    assert parsed[0][0].name == "g"


def test_dsml_filter_bounds_a_never_closed_marker():
    filt = DsmlFilter()
    filt.feed("<\u00a6DSML\u00a6thinking")
    for _ in range(2000):
        filt.feed("a" * 100)
    assert len(filt._buf) <= dsm._DSML_HOLD_MAX
    assert isinstance(filt.flush(), str)


def test_scan_xml_pairs_handles_many_distinct_unclosed_tags():
    text = "".join(f"<a{index}>\u0416" for index in range(4000))
    assert list(dsm._scan_xml_pairs(text)) == []


def test_tail_reminder_without_tools_does_not_ask_for_a_call():
    from danyapi.tools.prompt import NO_TOOL_TAIL_REMINDER, tool_tail_reminder

    assert tool_tail_reminder([{"function": {"name": "f"}}], "none") == NO_TOOL_TAIL_REMINDER
    assert "<tool_calls>" not in NO_TOOL_TAIL_REMINDER


def test_parameter_schema_drops_property_descriptions_before_truncating():
    from danyapi.tools.prompt import MAX_SCHEMA_FIELD, render_tool_schema

    properties = {f"p{index}": {"type": "string", "description": "d" * 100} for index in range(40)}
    tool = {"function": {"name": "f", "parameters": {"type": "object", "properties": properties}}}
    rendered = render_tool_schema([tool])
    line = next(line for line in rendered.splitlines() if "parameters:" in line)
    assert "...[truncated]" not in line
    assert len(line) - len("   parameters: ") <= MAX_SCHEMA_FIELD


def test_tool_schema_map_rejects_mutation():
    schemas = tool_schema_map([{"function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}])
    try:
        schemas["f"] = {}
    except TypeError:
        pass
    else:
        raise AssertionError("tool schema map must be read-only")
    assert schemas["f"] == {"a": "string"}


def test_unclosed_parameters_with_a_schema_stay_fast():
    text = '<parameter name="a">' * 20000
    started = time.process_time()
    parsed = parse_tool_calls(text, {"f": {"a": "string"}})
    assert time.process_time() - started < 2.0
    assert parsed is not None


def test_parameter_elements_are_removed_from_the_wrapper():
    from danyapi.tools.callparse import _drop_parameter_elements

    text = '<parameter name="a">1</parameter>hello<parameter name="b">2</parameter>'
    assert _drop_parameter_elements(text) == " hello "
