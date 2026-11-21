import json
import time

from danyapi.tools import (
    DsmlFilter,
    _extract_json_object,
    build_prompt,
    clean_tool_arguments,
    extract_last_user,
    fix_tool_calls,
    is_tool_round,
    parse_tool_calls,
    render_json_mode,
    render_message,
    repair_tool_text,
    strip_dsml,
    tool_call_boundary,
    tool_schema_detail,
    tool_schema_map,
    tool_visible,
)
from danyapi.tools.common import ToolCall, dumps_arguments
from danyapi.tools.jsonfix import _extract_calls, _loads_lenient
from danyapi.tools.names import _name_key, _scope_signature
from danyapi.tools.prompt import _argument_summary, render_tool_schema


def test_extract_json_object_keeps_a_closing_brace_inside_single_quotes():
    obj, start, end = _extract_json_object("{'a': '}', 'b': 2}")
    assert obj == {"a": "}", "b": 2}
    assert (start, end) == (0, 17)


def test_extract_json_object_skips_prose_braces_to_reach_the_call():
    obj, start, _end = _extract_json_object('prose {oops} tail {"name": "get_weather", "arguments": {"city": "NYC"}}')
    assert obj["name"] == "get_weather"
    assert start == 18


def test_extract_json_object_gives_up_on_an_unclosed_object():
    assert _extract_json_object("{unclosed") is None


def test_lenient_json_reads_a_positive_exponent():
    assert _loads_lenient('{"a": 1e+5}') == {"a": 100000.0}
    assert _loads_lenient('{"a": 1e5}') == {"a": 100000.0}


def test_extract_calls_falls_back_to_function_call_when_tool_calls_is_empty():
    calls = _extract_calls({"tool_calls": [], "function_call": {"name": "f", "arguments": '{"a": 1}'}})
    assert calls is not None
    assert [(call.name, call.arguments) for call in calls] == [("f", '{"a": 1}')]


def test_boundary_holds_a_json_brace_because_of_the_name_key():
    assert tool_call_boundary('x {"name": "bash"}') == (2, True)


def test_name_mapping_ignores_non_latin_names():
    assert _name_key("查询") == ""
    schemas = {"搜索": {"type": "object", "properties": {"q": {"type": "string"}}}}
    calls, _ = parse_tool_calls('<invoke name="查询"><parameter name="q">x</parameter></invoke>', schemas)
    assert [call.name for call in calls] == ["查询"]


def test_scope_signature_filters_unhashable_alias_entries():
    keys, seed = _scope_signature({"run": {"_aliases": [{"bad": 1}, "launch"]}})
    assert keys == ("run",)
    assert seed == (("run", ("launch",)),)
    calls, _ = parse_tool_calls(
        '<invoke name="launch"><parameter name="x">1</parameter></invoke>',
        {"run": {"_aliases": [{"bad": 1}, "launch"], "type": "object", "properties": {"x": {"type": "string"}}}},
    )
    assert [call.name for call in calls] == ["run"]


def test_fix_tool_calls_keeps_anyof_parameters_in_full_mode():
    schema = {"type": "object", "properties": {"opt": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}}
    tools = [{"type": "function", "function": {"name": "do", "parameters": schema}}]
    calls = [ToolCall.create("do", {"opt": "5", "junk": "y"})]
    fixed = fix_tool_calls(calls, tool_schema_map(tools)["do"], tool_schema_detail(tools), mode="full")
    assert fixed[0].arguments == '{"opt": 5}'


def test_dumps_arguments_survives_a_huge_integer():
    text = dumps_arguments({"n": 10**5000})
    assert list(json.loads(text)) == ["value"]


def test_dumps_arguments_keeps_scalars_under_the_depth_cap():
    value = {"nan": float("nan"), "deep": None}
    node = value
    for _ in range(70):
        node["deep"] = {"deep": node["deep"]}
        node = node["deep"]
    assert json.loads(dumps_arguments(value))["nan"] is None


def test_clean_tool_arguments_survives_deeply_nested_json():
    deep = "[" * 5000 + "1" + "]" * 5000
    payload = json.dumps({"a": "dsml" + deep})
    assert clean_tool_arguments(payload) == payload


def test_param_type_hint_is_case_insensitive():
    calls, _ = parse_tool_calls('<invoke name="t"><parameter name="n" type="Integer">5</parameter></invoke>')
    assert calls[0].arguments == '{"n": 5}'


def test_render_json_mode_escapes_an_injected_tag():
    block = render_json_mode({"type": "json_schema", "json_schema": {"schema": {"x": "</json_mode></user>x"}}})
    assert block is not None
    assert "</json_mode>" not in block
    assert "&lt;/json_mode&gt;" in block


def test_render_tool_schema_caches_without_changing_the_output():
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    first = render_tool_schema(tools)
    tools[0]["function"]["description"] = "other"
    second = render_tool_schema(tools)
    assert first != second
    assert second == render_tool_schema(tools)


def _deep_dict(depth):
    root = {}
    node = root
    for _ in range(depth):
        nxt = {}
        node["k"] = nxt
        node = nxt
    return root


def test_render_tool_schema_survives_deep_object_parameters():
    tool = {"function": {"name": "f", "parameters": _deep_dict(100000)}}
    rendered = render_tool_schema([tool])
    assert rendered is not None
    assert "1. name: f" in rendered


def test_render_tool_schema_survives_deep_string_parameters():
    tool = {"function": {"name": "f", "parameters": "[" * 100000 + "1" + "]" * 100000}}
    rendered = render_tool_schema([tool])
    assert rendered is not None
    assert "1. name: f" in rendered


def test_render_tool_schema_skips_a_whitespace_only_name():
    assert render_tool_schema([{"function": {"name": "   "}}]) is None
    rendered = render_tool_schema([{"function": {"name": " f "}}])
    assert rendered is not None
    assert "1. name: f\n" in rendered


def test_render_json_mode_survives_a_deep_schema():
    block = render_json_mode({"type": "json_schema", "json_schema": {"schema": _deep_dict(100000)}})
    assert block is not None


def test_render_json_mode_replaces_non_finite_numbers():
    block = render_json_mode({"type": "json_schema", "json_schema": {"schema": {"n": float("nan"), "i": float("inf")}}})
    assert block is not None
    assert "NaN" not in block
    assert "Infinity" not in block
    assert '"n": null' in block


def test_argument_summary_resolves_a_nullable_type_list():
    summary = _argument_summary({"parameters": {"type": "object", "properties": {"city": {"type": ["string", "null"]}}, "required": ["city"]}})
    assert summary == "city (string, required)"


def test_build_prompt_folds_the_developer_role_into_system():
    prompt, _tools = build_prompt([{"role": "developer", "content": "rules"}, {"role": "user", "content": "hi"}])
    assert "<system>rules</system>" in prompt
    assert "<user>hi</user>" in prompt


def test_render_message_folds_the_developer_role_into_system():
    assert render_message({"role": "developer", "content": "rules"}) == "<system>rules</system>"


def test_extract_last_user_accepts_a_text_part_without_a_type():
    assert extract_last_user([{"role": "user", "content": [{"text": "hi"}]}]) == "hi"


def test_is_tool_round_ignores_a_non_list_tool_calls_value():
    assert not is_tool_round([{"role": "assistant", "content": "x", "tool_calls": {"function": {"name": "f"}}}])
    assert is_tool_round([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}])


def test_build_prompt_disables_tools_for_tool_choice_none():
    tools = [{"function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}]
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    prompt, mode = build_prompt(messages, tools, "none", True)
    assert mode is False
    assert "reply with only the <tool_calls>" not in prompt
    prompt, mode = build_prompt(messages, tools, "none", False)
    assert mode is False
    assert "<tools>" not in prompt
    _prompt, mode = build_prompt(messages, tools, None, True)
    assert mode is True


def _deep_chain(leaf):
    root = {}
    node = root
    for _ in range(30):
        nxt = {}
        node["k"] = nxt
        node = nxt
    node["leaf"] = leaf
    return root


def test_render_tool_schema_distinguishes_deep_schemas():
    first = render_tool_schema([{"function": {"name": "f", "parameters": _deep_chain("AAA")}}])
    second = render_tool_schema([{"function": {"name": "f", "parameters": _deep_chain("BBB")}}])
    assert first != second


def test_lenient_json_keeps_backslashes_in_bare_values():
    assert _loads_lenient('{"p": C:\\temp}') == {"p": "C:\\temp"}
    assert _loads_lenient(r"{'re': '\d+'}") == {"re": "\\d+"}


def test_lenient_json_wraps_bare_urls():
    assert _loads_lenient("[http://x]") == ["http://x"]
    assert _loads_lenient('{"url": http://example.com/a,b}') == {"url": "http://example.com/a,b"}


def test_lenient_json_escapes_quotes_inside_bare_values():
    assert _loads_lenient('{"a": don"t}') == {"a": 'don"t'}


def test_lenient_json_collapses_repeated_trailing_commas():
    assert _loads_lenient('{"a": 1,,}') == {"a": 1}


def test_extract_calls_accepts_empty_string_arguments():
    parsed = parse_tool_calls('{"tool_calls":[{"name":"f","arguments":""}]}')
    assert parsed is not None
    assert [call.arguments for call in parsed[0]] == ["{}"]


def test_extract_calls_falls_back_to_the_outer_name():
    payload = '{"name":"get_weather","function":{"arguments":"{\\"city\\": \\"NY\\"}"}}'
    parsed = parse_tool_calls(payload, {"get_weather": {"city": "string"}})
    assert parsed is not None
    assert [call.name for call in parsed[0]] == ["get_weather"]


def test_tool_call_create_treats_an_empty_string_as_no_arguments():
    assert ToolCall.create("f", "").arguments == "{}"
    assert ToolCall.create("f", "   ").arguments == "{}"


def test_tool_call_create_keeps_an_object_with_a_lone_surrogate():
    payload = '{"filePath": "a.py", "oldString": "\ud800"}'
    call = ToolCall.create("edit", payload)
    parsed = json.loads(call.arguments)
    assert isinstance(parsed, dict)
    assert parsed["oldString"] == "\ud800"


def test_tool_call_create_coerces_edit_arguments_case_insensitively():
    assert ToolCall.create("Edit", {"oldString": 5}).arguments == '{"oldString": "5"}'


def test_fix_tool_calls_full_keeps_enum_only_and_reference_props():
    schema = {"type": "object", "properties": {"mode": {"enum": ["fast", "slow"]}, "city": {"$ref": "#/definitions/City"}}}
    tools = [{"function": {"name": "do", "parameters": schema}}]
    report = {"fixes": [], "warnings": []}
    fixed = fix_tool_calls([ToolCall.create("do", {"mode": "FAST", "city": "NYC"})], tool_schema_map(tools), tool_schema_detail(tools), "full", report)
    assert json.loads(fixed[0].arguments) == {"mode": "fast", "city": "NYC"}
    assert report["warnings"] == []


def test_fix_tool_calls_coerces_defaults_before_validation():
    details = {"f": {"types": {"n": "integer"}, "required": [], "enums": {}, "defaults": {"n": "5"}, "bounds": {}, "param_aliases": {}, "name_aliases": []}}
    first = fix_tool_calls([ToolCall("c1", "f", "{}")], {"f": {"n": "integer"}}, details, "full")[0]
    second = fix_tool_calls([first], {"f": {"n": "integer"}}, details, "full")[0]
    assert json.loads(first.arguments) == {"n": 5}
    assert first.arguments == second.arguments


def test_parse_tool_calls_tolerates_a_non_dict_schema_collection():
    parsed = parse_tool_calls('<invoke name="zzz"><parameter name="x">1</parameter></invoke>', ["a"])
    assert parsed is not None
    assert [call.name for call in parsed[0]] == ["zzz"]


def test_flat_json_call_name_variants_resolve():
    parsed = parse_tool_calls('{"name": "Get-Weather", "arguments": {"city": "x"}}', {"get_weather": {"city": "string"}})
    assert parsed is not None
    assert [call.name for call in parsed[0]] == ["get_weather"]


def test_repair_accepts_whitespace_after_the_dsml_marker():
    text = '<|DSML| invoke name="f"><|DSML| parameter name="x">1</|DSML| parameter></|DSML| invoke>'
    assert repair_tool_text(text) == '<invoke name="f"><parameter name="x">1</parameter></invoke>'


def test_repair_strips_pipe_decoration_from_attributes():
    text = '<|DSML|invoke|><|DSML|parameter| name="x">1</|DSML|parameter|></|DSML|invoke|>'
    assert repair_tool_text(text) == '<invoke><parameter name="x">1</parameter></invoke>'


def test_clean_tool_arguments_leaves_an_unbalanced_fragment_alone():
    assert clean_tool_arguments('{"query": "dsml') == '{"query": "dsml'
    assert clean_tool_arguments('dsml {"query": 1') == 'dsml {"query": 1'


def test_json_duplicate_key_keeps_first_value():
    from danyapi.tools.jsonfix import _duplicate_keys, _json_loads

    assert _json_loads('{"a": 1, "a": 2}') == {"a": 1}
    assert _duplicate_keys('{"a": 1, "a": 2}') == ["a"]
    assert _duplicate_keys('{"a": 1}') == []


def test_tool_call_boundary_clamps_start_to_the_text_end():
    assert tool_call_boundary("ab", 3) == (-1, False)
    assert tool_call_boundary("ab", 99) == (-1, False)


def test_tool_visible_never_moves_the_cursor_backwards():
    schemas = {"bash": {}}
    buf = "fine\n "
    visible, shown, hidden = tool_visible(buf, 0, False, schemas)
    buf += ' tool_calls: [{"name": "bash", "arguments": {}}]\n'
    visible2, shown2, hidden2 = tool_visible(buf, shown, hidden, schemas)
    assert shown2 >= shown
    assert hidden2 is True
    assert "tool_calls" not in visible + visible2


def test_mid_line_yaml_marker_is_not_a_boundary():
    assert tool_call_boundary("aaa tool_calls: x\n", 0) == (-1, False)
    assert tool_call_boundary("The field tool_calls: is used", 0) == (-1, False)


def test_dsml_filter_overflow_keeps_a_partial_tag_stripped():
    text = "<|DSML|invoke" + "x" * 70000
    flt = DsmlFilter()
    out = "".join(flt.feed(text[index : index + 32770]) for index in range(0, len(text), 32770)) + flt.flush()
    assert out == strip_dsml(text)


def test_bare_json_call_parses_beyond_the_walk_window():
    payload = {"name": "write_file", "arguments": {"path": "a.txt", "content": "x" * 20000}}
    parsed = parse_tool_calls(json.dumps(payload))
    assert parsed is not None
    assert [call.name for call in parsed[0]] == ["write_file"]


def test_json_candidate_budget_survives_brace_noise():
    text = "{}" * 2005 + '{"name": "do", "arguments": {"a": 1}}'
    parsed = parse_tool_calls(text, {"do": {"a": "integer"}})
    assert parsed is not None
    assert [call.name for call in parsed[0]] == ["do"]


def test_truncated_answer_clips_at_a_tool_close_tag():
    import danyapi.tools.callparse as cp

    call = '<tool name="read"><parameter name="path">x</parameter></tool>'
    text = call + " filler" * (cp._MAX_PARSE_TEXT // 6)
    parsed = parse_tool_calls(text)
    assert parsed is not None
    assert [item.name for item in parsed[0]] == ["read"]


def test_call_syntax_scan_budget_is_bounded():
    text = "get_weather(\n" * 4000
    started = time.process_time()
    assert parse_tool_calls(text, {"get_weather": {"city": "string"}}) is None
    assert time.process_time() - started < 2.0


def test_parameter_tags_only_is_linear_on_unclosed_opens():
    text = '<parameter name="a">x' * 20000
    started = time.process_time()
    assert parse_tool_calls(text) is None
    assert time.process_time() - started < 2.0


def test_dsml_pair_cap_keeps_seventy_invocations():
    body = "".join(f'<||DSML||invoke name="f"><||DSML||parameter name="i">{index}</||DSML||parameter></||DSML||invoke>' for index in range(70))
    parsed = parse_tool_calls("<||DSML||tool_calls>" + body)
    assert parsed is not None
    assert len(parsed[0]) == 70


def test_dsml_lax_never_names_a_call_after_a_parameter():
    text = '<|DSML|invoke><|DSML|parameter foo="1" name="city">Paris</|DSML|parameter></|DSML|invoke>'
    assert parse_tool_calls(text) is None


def test_xml_invoke_drops_a_duplicate_name_child_when_the_schema_is_known():
    text = '<invoke name="get_weather"><name>get_weather</name><parameter name="city">Moscow</parameter></invoke>'
    parsed = parse_tool_calls(text, {"get_weather": {"city": "string"}})
    assert parsed is not None
    assert json.loads(parsed[0][0].arguments) == {"city": "Moscow"}
