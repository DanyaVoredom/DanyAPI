import json
from typing import Any

import danyapi.tools.boundary as bnd
import danyapi.tools.callparse as cp
import danyapi.tools.dsml as dsm
import danyapi.tools.jsonfix as jf
import danyapi.tools.names as nms
import danyapi.tools.prompt as prm
import danyapi.tools.repair as rp
from danyapi.tools import ToolCall

_INVALID_STR: Any = 7


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


def test_rep_canonical_returns_none_for_unrelated_tags():
    assert rp._canonical("div") is None
    assert rp._canonical("invoke") == "invoke"
    assert rp._canonical("parameter") == "parameter"


def test_rep_text_without_tool_words_is_returned_unchanged():
    assert rp.repair_tool_text("") == ""
    assert rp.repair_tool_text("plain text") == "plain text"


def test_rep_toolish_text_without_canonical_tags_is_returned_unchanged():
    assert rp.repair_tool_text("please invoke the tool") == "please invoke the tool"


def test_rep_unknown_dsml_tag_is_left_alone():
    assert rp.repair_tool_text("<|DSML|div>x</|DSML|div>") == "<|DSML|div>x</|DSML|div>"


def test_rep_misnested_close_emits_implicit_closes():
    text = "<|DSML|invoke><|DSML|parameter>x</|DSML|invoke>"
    assert rp.repair_tool_text(text) == "<invoke><parameter>x</parameter></invoke>"


def test_rep_attrs_without_leading_space_gain_one():
    assert rp.repair_tool_text('<|DSML|parameter"x">y') == '<parameter "x">y</parameter>'


def test_rep_unclosed_invoke_is_closed_at_the_end():
    assert rp.repair_tool_text('<|DSML|invoke name="x">y') == '<invoke name="x">y</invoke>'


def test_rep_clean_calls_strips_names_and_drops_duplicates():
    calls = [ToolCall("a", " f ", "{}"), ToolCall("b", "f", "{}"), ToolCall("c", "  ", "{}"), ToolCall("d", "f", "{}")]
    result = rp.clean_calls(calls)
    assert [(call.id, call.name, call.arguments) for call in result] == [("a", "f", "{}")]


def test_rep_repair_tool_calls_parses_and_cleans():
    calls, wrapper = rp.repair_tool_calls('<invoke name="f"><x>1</x></invoke>')
    assert calls is not None
    assert [(call.name, json.loads(call.arguments)) for call in calls] == [("f", {"x": "1"})]
    assert wrapper == ""


def test_rep_repair_tool_calls_returns_none_for_non_tool_text():
    assert rp.repair_tool_calls("plain") is None


def test_bnd_negative_start_is_clamped():
    assert bnd.tool_call_boundary("plain text", -5, None) == bnd.tool_call_boundary("plain text", 0, None)


def test_jf_url_like_after_plain_fragment_is_not_a_url():
    assert jf._url_like_after("abc", 0) is False


class _RecursiveRepr:
    def __repr__(self):
        raise RecursionError("deep")


def test_nms_tool_signature_without_function_dict():
    assert nms._tool_signature({"x": 1}) == "dict"


def test_nms_value_signature_of_non_finite_float_uses_repr():
    assert nms._value_signature(float("nan")) == repr(float("nan"))


def test_nms_deep_signature_of_scalars_and_recursive_repr():
    assert nms._value_signature(object(), nms._SIG_DEPTH_MAX)[0] == "object"
    assert nms._value_signature(_RecursiveRepr(), nms._SIG_DEPTH_MAX) == "_RecursiveRepr"


def test_nms_tool_schema_map_returns_entry_stored_under_the_lock(monkeypatch):
    tools = [_tool("t")]
    key = nms._tools_signature(tools)
    nms._tool_schema_map_cache.clear()

    class Lock:
        def __enter__(self):
            nms._tool_schema_map_cache[key] = {"cached": {}}
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(nms, "_tool_schema_map_cache_lock", Lock())
    assert nms.tool_schema_map(tools) == {"cached": {}}


def test_dsm_flush_overflow_rewinds_to_an_unclosed_tag(monkeypatch):
    monkeypatch.setattr(dsm, "MAX_BUFFER_CHARS", 16)
    flt = dsm.DsmlFilter()
    flt._buf = "x" * 20 + "<|DSML" + "y" * 14
    assert flt._flush_overflow() == "x" * 20
    assert flt._buf == "<|DSML" + "y" * 14


def test_dsm_flush_overflow_releases_a_plain_buffer(monkeypatch):
    monkeypatch.setattr(dsm, "MAX_BUFFER_CHARS", 16)
    flt = dsm.DsmlFilter()
    flt._buf = "x" * 40
    assert flt._flush_overflow() == "x" * 24
    assert flt._buf == "x" * 16


def test_prm_example_value_variants():
    assert prm._example_value("string") == "value"
    assert prm._example_value("unknown-type") is None
    assert prm._example_value(5) is None
    assert prm._example_value({"enum": [True]}) == "true"
    assert prm._example_value({"enum": [False]}) == "false"
    assert prm._example_value({"enum": [7]}) == "7"
    assert prm._example_value({"enum": [{"a": 1}]}) is None
    assert prm._example_value({"type": ["null", "integer"]}) == "1"


def test_prm_example_parameters_stops_at_the_limit():
    properties = {name: {"type": "string"} for name in "abcde"}
    assert prm._example_parameters({"parameters": {"properties": properties, "required": list("abcde")}}) == [
        ("a", "value"),
        ("b", "value"),
        ("c", "value"),
        ("d", "value"),
    ]


def test_prm_example_parameters_skips_bad_names_and_missing_values():
    assert prm._example_parameters({"parameters": {"properties": {5: {"type": "array"}}}}) == []
    assert prm._example_parameters({"parameters": {"properties": {"a": {}}, "required": ["a"]}}) == []


def test_prm_example_blocks_skips_bad_names_and_reports_empty():
    assert prm._example_blocks([{"name": None}, {"name": ""}]) == ""
    blocks = prm._example_blocks([{"name": "f", "parameters": {"properties": {"a": {"type": "string"}}}}])
    assert '<invoke name="f">' in blocks


def test_prm_json_example_param_list_type():
    assert prm._json_example_param({"type": ["object"]}) is True


def test_prm_render_cache_evicts_the_oldest_entry():
    prm._render_cache.clear()
    for index in range(prm._RENDER_CACHE_MAX):
        prm.render_tool_schema([_tool(f"t{index}")])
    assert len(prm._render_cache) == prm._RENDER_CACHE_MAX
    prm.render_tool_schema([_tool("extra")])
    assert len(prm._render_cache) == prm._RENDER_CACHE_MAX


def test_prm_render_json_mode_falls_back_on_an_unserialisable_schema():
    class Boom:
        def __str__(self):
            return globals()["_INVALID_STR"]

    block = prm.render_json_mode({"type": "json_schema", "json_schema": {"schema": {"x": Boom()}}})
    assert block is not None
    assert "JSON Schema" in block


def test_cp_bare_element_with_a_name_attr_and_a_schema_drops_the_name():
    calls, wrapper = cp._parse_xml_tool_calls('<zz name="q"><k>1</k></zz>', {"mytool": {"_aliases": ["zz"], "k": "string"}})
    assert calls is not None
    assert [(call.name, json.loads(call.arguments)) for call in calls] == [("zz", {"k": "1"})]
    assert wrapper == ""


def test_cp_call_syntax_close_handles_escapes_inside_quotes():
    assert cp._call_syntax_close('f("a\\\\b")', 1) == -1
    assert cp._call_syntax_close("f(1)", 2) == 3


def test_cp_call_syntax_parts_tracks_quotes_and_brackets():
    assert cp._call_syntax_parts('"a\\\\b", c') == ['"a\\\\b"', " c"]
    assert cp._call_syntax_parts("(a), b") == ["(a)", " b"]


def test_cp_call_syntax_value_branches():
    assert cp._call_syntax_value("   ", None) is None
    assert cp._call_syntax_value("{oops", None) == "{oops"
    assert cp._call_syntax_value('"12"', "integer") == 12


def test_cp_call_syntax_arguments_handles_unparsable_braces_and_blanks():
    assert cp._call_syntax_arguments("{oops", None) is None
    assert cp._call_syntax_arguments("a=1, , b=2", None) == ({"a": 1, "b": 2}, True)
    assert cp._call_syntax_arguments(", ,", None) is None


def test_cp_call_syntax_skips_names_without_a_usable_schema():
    assert cp._parse_call_syntax("bash(x)", {"bash": None}) is None


def test_cp_lax_param_tool_name_infers_a_name_from_schemas():
    assert cp._lax_param_tool_name([(1, 5, "city", "x")], 0, 10, {"get_weather": {"city": "string"}}) == "get_weather"


def test_cp_lax_param_tool_name_falls_back_to_nested_values():
    params = [(0, 1, "z", "y"), (2, 5, "a", "<x>1</x>")]
    assert cp._lax_param_tool_name(params, 1, 6, None) == "a"
    assert cp._lax_param_tool_name([(2, 5, "a", "plain")], 1, 6, None) is None


def test_cp_bare_parameter_call_named_like_tool_merges_nested_arguments():
    calls = cp._parse_bare_parameter_calls("<parameter name='f'><city>x</city></parameter>", {"f": {"city": "string"}})
    assert [(call.name, json.loads(call.arguments)) for call in calls] == [("f", {"city": "x"})]


def test_cp_bare_parameter_call_without_arguments_returns_empty():
    assert cp._parse_bare_parameter_calls("<parameter name='f'>text</parameter>", {"f": {}}) == []


def test_cp_clean_tool_arguments_cleans_dsml_inside_lists():
    cleaned = cp.clean_tool_arguments('{"a": [1, "<|DSML|>x"]}')
    assert json.loads(cleaned) == {"a": [1, " x"]}


def test_cp_repair_arguments_blank_input_is_returned():
    assert cp._repair_arguments("") == ""


def test_cp_repair_arguments_non_container_value_is_returned():
    assert cp._repair_arguments("'x'") == "'x'"


def test_cp_clean_tool_arguments_lenient_path_cleans_dsml():
    cleaned = cp.clean_tool_arguments('{"a": "<|DSML|>x",}')
    assert json.loads(cleaned) == {"a": " x"}


def test_cp_clean_tool_arguments_returns_input_on_recursion(monkeypatch):
    def boom(_value: Any) -> Any:
        raise RecursionError("deep")

    monkeypatch.setattr(cp, "_clean_argument_value", boom)
    assert cp.clean_tool_arguments('{"a": "<|DSML|>x"}') == '{"a": "<|DSML|>x"}'


def test_cp_parse_tool_calls_returns_none_when_parsing_raises(monkeypatch):
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(cp, "_parse_tool_calls_impl", boom)
    assert cp.parse_tool_calls('{"name": "f", "arguments": {}}') is None


def test_cp_parse_tool_calls_debug_reports_recursion(monkeypatch):
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RecursionError("deep")

    monkeypatch.setattr(cp, "_parse_tool_calls_impl", boom)
    report = cp.parse_tool_calls_debug('{"name": "f", "arguments": {}}')
    assert report["parsed"] is False
