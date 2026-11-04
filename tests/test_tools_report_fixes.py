from __future__ import annotations

import json

import danyapi.tools.callparse as cp
import danyapi.tools.names as nms
import danyapi.tools.prompt as prm
import danyapi.tools.trace as trace
from danyapi.tools import ToolCall


def _record(stage: str, text: str, calls: list[dict] | None, request_id: str, pid: int = 1) -> dict:
    if stage == "raw":
        data = {"chars": len(text), "raw": text, "schema_map": {"f": {"x": "string"}}}
    else:
        data = {"calls": calls or [], "wrapper": "", "count": len(calls or [])}
    return {"event": "parse", "stage": stage, "provider": "prov", "pid": pid, "request_id": request_id, "data": data}


def test_infer_tool_name_requires_a_parameter_overlap():
    assert cp._infer_tool_name_from_schemas({"x"}, {"only": {"y": "string"}}) is None
    assert cp._infer_tool_name_from_schemas({"x"}, {"only": {"x": "string"}}) == "only"


def test_bare_array_calls_rejects_a_non_list():
    assert cp._parse_bare_array_calls('{"name": "f", "arguments": {}}') is None
    assert cp._parse_bare_array_calls('[{"name": "f", "arguments": {}}]') is not None


def test_parse_keeps_calls_when_argument_cleanup_fails(monkeypatch):
    def boom(_call):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(cp, "_clean_call", boom)
    text = '<invoke name="read"><parameter name="path">a.txt</parameter></invoke>'
    result = cp.parse_tool_calls(text)
    assert result is not None
    assert result[0][0].name == "read"
    assert json.loads(result[0][0].arguments) == {"path": "a.txt"}


def test_debug_defaults_to_report_without_silent_coercion():
    text = '{"name": "f", "arguments": {"a": "12"}}'
    report = cp.parse_tool_calls_debug(text, {"f": {"a": "integer"}})
    assert report["parsed"] is True
    assert json.loads(report["calls"][0]["arguments"]) == {"a": "12"}
    assert any(item["kind"] == "coerce" for item in report["fixes"])


def test_fix_accepts_a_plain_type_map_as_details():
    call = ToolCall("c1", "f", '{"a": "12"}')
    fixed = nms.fix_tool_calls([call], {}, {"f": {"a": "integer"}}, "full")
    assert json.loads(fixed[0].arguments) == {"a": 12}


def test_ambiguous_compact_names_are_not_renamed():
    schemas = {"get_user": {"a": "string"}, "getuser": {"b": "string"}}
    assert nms._normalize_call_name("Get-User", schemas) == "Get-User"


def test_ambiguous_folded_names_are_not_renamed():
    schemas = {"Read": {"a": "string"}, "read": {"b": "string"}}
    assert nms._normalize_call_name("READ", schemas) == "READ"


def test_large_parameters_render_valid_json_or_are_omitted():
    properties = {f"p{index}": {"type": "string", "description": "d" * 500} for index in range(100)}
    rendered = prm._params_field({"type": "object", "properties": properties})
    assert rendered
    assert json.loads(rendered)["properties"]

    required = {"type": "object", "properties": properties, "required": list(properties)}
    rendered = prm._params_field(required)
    assert rendered == "" or isinstance(json.loads(rendered), dict)


def test_image_only_prompt_is_accepted():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}}
    prompt, _tool_mode = prm.build_prompt([{"role": "user", "content": [image]}], None, None, False)
    assert "<user>" in prompt


def test_replay_pairs_records_by_request():
    text = '<invoke name="f"><parameter name="x">1</parameter></invoke>'
    calls = [{"id": "", "name": "f", "arguments": '{"x": "1"}'}]
    records = [
        _record("raw", text, None, "a"),
        _record("raw", text, None, "b"),
        _record("parsed", text, calls, "b"),
        _record("parsed", text, calls, "a"),
    ]
    result = trace.replay(records)
    assert result["matched"] == 2
    assert result["mismatched"] == 0


def test_replay_keeps_separate_workers_apart():
    text = '<invoke name="f"><parameter name="x">1</parameter></invoke>'
    calls = [{"id": "", "name": "f", "arguments": '{"x": "1"}'}]
    records = [
        _record("raw", text, None, "a", pid=1),
        _record("raw", text, None, "a", pid=2),
        _record("parsed", text, calls, "a", pid=2),
        _record("parsed", text, calls, "a", pid=1),
    ]
    result = trace.replay(records)
    assert result["matched"] == 2
    assert result["mismatched"] == 0


def test_clean_unbalanced_json_strips_dsml():
    cleaned = cp.clean_tool_arguments('{"a": "<|DSML|>x"')
    assert "DSML" not in cleaned
