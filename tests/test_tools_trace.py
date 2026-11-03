import json
import os
from pathlib import Path

import pytest

from danyapi.request_context import set_request_id
from danyapi.tools import trace
from danyapi.tools.common import ToolCall

LT = chr(60)


def open_tag(name):
    return LT + name + ">"


def close_tag(name):
    return LT + "/" + name + ">"


def open_attr(name, attr, value):
    return LT + name + " " + attr + '="' + value + '">'


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for key in (trace.TRACE_ENV, trace.TRACE_DIR_ENV, trace.TRACE_FILE_ENV, trace.CAPTURE_ENV):
        monkeypatch.delenv(key, raising=False)
    trace.reset()
    yield
    trace.reset()


def _read_events():
    jsonl, _ = trace.target_paths()
    return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]


def _enable(monkeypatch, tmp_path):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(tmp_path))


def test_capture_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(tmp_path))
    assert trace.capture_enabled() is False
    assert trace.trace_mode() is None
    assert trace.enabled() is False
    trace.capture_parse("p", "text", None)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", ["1", "on", "TRUE", "yes", "stderr"])
def test_capture_flag_on(monkeypatch, value):
    monkeypatch.setenv(trace.CAPTURE_ENV, value)
    assert trace.capture_enabled() is True


@pytest.mark.parametrize("value", ["", "0", "off", "false", "no", "none"])
def test_capture_flag_off(monkeypatch, value):
    monkeypatch.setenv(trace.CAPTURE_ENV, value)
    assert trace.capture_enabled() is False


def test_trace_flag_ignored_when_capture_off(monkeypatch):
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    assert trace.trace_mode() is None


@pytest.mark.parametrize("value", ["1", "on", "true", "yes", "file", "jsonl"])
def test_file_modes(monkeypatch, value):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, value)
    assert trace.trace_mode() == "file"


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_off_modes_when_capture_on(monkeypatch, value):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, value)
    assert trace.trace_mode() is None


@pytest.mark.parametrize("value", ["stderr", "console", "-"])
def test_stderr_modes(monkeypatch, value):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, value)
    assert trace.trace_mode() == "stderr"


def test_unknown_mode_defaults_to_file(monkeypatch):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "maybe")
    assert trace.trace_mode() == "file"


def test_mask_secrets():
    text = "Authorization: Bearer abcdefghijklmnop sk-abcdef123456 token=supersecretvalue"
    masked = trace.mask_secrets(text)
    assert "abcdefghijklmnop" not in masked
    assert "sk-abcdef123456" not in masked
    assert "supersecretvalue" not in masked


def test_mask_data_uri_and_base64():
    payload = "data:image/png;base64,AAAA" + "B" * 300
    masked = trace.mask_secrets(payload)
    assert "data:image/png" not in masked
    assert masked == "[data-uri]"
    assert "base64" in trace.mask_secrets("B" * 300).lower()


def test_truncate_lines():
    text = "\n".join(f"line {index}" for index in range(40))
    preview = trace.truncate_preview(text)
    assert preview.endswith("... [truncated]")
    assert preview.count("\n") == trace.MAX_LINES


def test_truncate_bytes():
    preview = trace.truncate_preview("\n".join("y" * 400 for _ in range(20)))
    assert preview.endswith("... [truncated]")
    assert len(preview.encode("utf-8")) <= trace.MAX_BYTES + 32


def test_truncate_dict():
    assert json.loads(trace.truncate_preview({"a": 1})) == {"a": 1}


def test_truncate_none():
    assert trace.truncate_preview(None) == ""


def test_registry_roundtrip():
    trace.register_call("call_1", "read", {"path": "x"})
    entry = trace.lookup_call("call_1")
    assert entry is not None
    assert entry["name"] == "read"
    assert trace.lookup_call("") is None
    assert trace.lookup_call("missing") is None


def test_registry_bounded():
    for index in range(trace.REGISTRY_MAX + 5):
        trace.register_call(f"c{index}", "n", {})
    assert trace.lookup_call("c0") is None
    assert trace.lookup_call(f"c{trace.REGISTRY_MAX + 4}") is not None


def test_capture_parse_writes_files(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    calls = [ToolCall.create("read", {"path": "a.txt"})]
    trace.capture_parse("prov", "raw text", (calls, "tail"))
    events = _read_events()
    assert [event["stage"] for event in events] == ["raw", "parsed", "formatted", "dispatch"]
    assert events[1]["data"]["calls"][0]["name"] == "read"
    assert events[1]["data"]["wrapper"] == "tail"
    assert trace.target_paths()[1].exists()


def test_capture_parse_unparsed(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_parse("prov", "plain text", None, error="unrecognized")
    events = _read_events()
    assert [event["stage"] for event in events] == ["raw", "parsed", "unparsed"]
    assert events[2]["data"]["error"] == "unrecognized"


def test_capture_fix(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_fix("prov", [("1", "reed"), ("2", "shell")], [("1", "read")])
    events = _read_events()
    assert events[0]["event"] == "fix"
    assert events[0]["data"]["renamed"] == [{"id": "1", "from": "reed", "to": "read"}]
    assert events[0]["data"]["dropped"] == ["2"]


def test_capture_fix_noop(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_fix("prov", [("1", "read")], [("1", "read")])
    assert not trace.target_paths()[0].exists()


def test_capture_trim(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_trim("prov", "calls", 2, 5)
    trace.capture_trim("prov", "calls", 5, 5)
    events = _read_events()
    assert len(events) == 1
    assert events[0]["data"] == {"kept": 2, "total": 5, "dropped": 3}


def test_capture_prompt(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_prompt("prov", [{"role": "user"}], [{"type": "function"}], "auto", "hello", True)
    events = _read_events()
    assert events[0]["event"] == "prompt"
    assert events[0]["data"]["messages"] == 1
    assert events[0]["data"]["tools"] == 1
    assert events[0]["data"]["tool_mode"] is True


def test_capture_tool_results(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.register_call("call_1", "read", {})
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
        {"role": "function", "name": "shell", "content": "ok"},
    ]
    trace.capture_tool_results(messages)
    events = _read_events()
    assert [event["stage"] for event in events] == ["result", "result"]
    assert events[0]["data"]["name"] == "read"
    assert events[1]["data"]["name"] == "shell"


def test_capture_tool_results_deduped(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    messages = [{"role": "tool", "tool_call_id": "c1", "content": "same"}]
    trace.capture_tool_results(messages)
    trace.capture_tool_results(messages)
    assert len(_read_events()) == 1


def test_capture_tool_results_no_messages(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_tool_results(None)
    assert not trace.target_paths()[0].exists()


def test_stderr_mode(monkeypatch, capsys):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "stderr")
    trace.capture_parse("prov", "text", None)
    assert '"stage": "raw"' in capsys.readouterr().err


def test_explicit_file(monkeypatch, tmp_path):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_FILE_ENV, str(tmp_path / "custom.log"))
    jsonl, text = trace.target_paths()
    assert jsonl.name == "custom.jsonl"
    assert text.name == "custom.log"


def test_rotation(monkeypatch, tmp_path):
    target = tmp_path / "big.jsonl"
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_FILE_ENV, str(target.with_suffix(".log")))
    target.write_bytes(b"x" * (trace.MAX_FILE_BYTES + 1))
    trace.capture_parse("prov", "text", None)
    assert target.with_name("big.jsonl.1").exists()


def test_append_failure_is_ignored(monkeypatch, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(blocker / "nested"))
    trace.capture_parse("prov", "text", None)


def test_parse_tool_calls_emits_trace(monkeypatch, tmp_path):
    from danyapi.tools import parse_tool_calls

    _enable(monkeypatch, tmp_path)
    payload = "".join(
        [
            open_tag("tool_calls"),
            open_attr("invoke", "name", "read"),
            open_attr("parameter", "name", "path"),
            "a",
            close_tag("parameter"),
            close_tag("invoke"),
            close_tag("tool_calls"),
        ]
    )
    assert parse_tool_calls(payload, provider="deepseek") is not None
    events = _read_events()
    assert events[0]["provider"] == "deepseek"
    assert events[1]["data"]["count"] == 1


def test_parse_tool_calls_unparsed_traced(monkeypatch, tmp_path):
    from danyapi.tools import parse_tool_calls

    _enable(monkeypatch, tmp_path)
    assert parse_tool_calls("just prose", provider="qwen") is None
    events = _read_events()
    assert [event["stage"] for event in events] == ["raw", "parsed", "unparsed"]


def test_build_prompt_emits_events(monkeypatch, tmp_path):
    from danyapi.tools import build_prompt

    _enable(monkeypatch, tmp_path)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "call_1", "content": "body"},
    ]
    build_prompt(messages, provider="deepseek")
    events = _read_events()
    assert events[0]["event"] == "output"
    assert events[0]["data"]["text"] == "body"
    assert events[1]["event"] == "prompt"
    assert events[1]["provider"] == "deepseek"


def test_session_field(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.bind_session("sess-1")
    try:
        trace.capture_parse("prov", "text", None)
    finally:
        trace.bind_session("")
    assert _read_events()[0]["session"] == "sess-1"


def test_read_trace_filters(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_parse("a", "one", None)
    trace.capture_parse("b", "two", None)
    jsonl, _ = trace.target_paths()
    assert len(trace.read_trace(jsonl)) == 6
    assert len(trace.read_trace(jsonl, event="parse", stage="raw", provider="b")) == 1
    assert trace.read_trace(jsonl, tail=2) == trace.read_trace(jsonl)[-2:]
    assert trace.read_trace(tmp_path / "missing.jsonl") == []


def test_format_record():
    assert trace.format_record({"event": "prompt", "stage": "rendered", "data": {"messages": 2, "tools": 1, "tool_mode": True, "chars": 5}}).endswith(
        "messages=2 tools=1 mode=True chars=5"
    )
    assert trace.format_record({"event": "output", "stage": "result", "data": {"name": "read", "text": "body"}}).endswith("read: 'body'")


def test_cli_main(monkeypatch, tmp_path, capsys):
    _enable(monkeypatch, tmp_path)
    trace.capture_parse("prov", "text", None)
    jsonl, _ = trace.target_paths()
    assert trace.main([str(jsonl), "--event", "parse", "--stage", "raw"]) == 0
    assert "parse/raw" in capsys.readouterr().out


def test_stats_summary(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    calls = [ToolCall.create("read", {"path": "a"})]
    trace.capture_parse("prov", "raw", (calls, "tail"))
    trace.capture_parse("prov", "junk", None, error="unrecognized")
    trace.capture_parse("prov", "<tool_calls>", None, error="unrecognized")
    trace.capture_fix("prov", [("1", "reed")], [("1", "read")])
    trace.capture_trim("prov", "calls", 1, 3)
    trace.capture_prompt("prov", [{"role": "user"}], [], None, "hi", True)
    summary = trace.stats(trace.read_trace(trace.target_paths()[0], 0))
    assert summary["raw"] == 3
    assert summary["parsed"] == 3
    assert summary["unparsed"] == 2
    assert summary["unparsed_text"] == 1
    assert summary["unparsed_suspicious"] == 1
    assert summary["calls"] == 1
    assert summary["fix"] == 1
    assert summary["renamed"] == 1
    assert summary["trim"] == 1
    assert summary["trimmed"] == 2
    assert summary["prompts"] == 1
    assert summary["providers"]["prov"]["raw"] == 3
    text = trace.format_stats(summary)
    assert "unparsed 2" in text
    assert "unparsed text 1 suspicious 1" in text
    assert "prov: raw=3" in text


def test_replay_matches_and_mismatches(monkeypatch, tmp_path):
    from danyapi.tools import parse_tool_calls

    _enable(monkeypatch, tmp_path)
    payload = "".join(
        [
            open_tag("tool_calls"),
            open_attr("invoke", "name", "read"),
            open_attr("parameter", "name", "path"),
            "a",
            close_tag("parameter"),
            close_tag("invoke"),
            close_tag("tool_calls"),
        ]
    )
    assert parse_tool_calls(payload, provider="prov") is not None
    records = trace.read_trace(trace.target_paths()[0], 0)
    result = trace.replay(records)
    assert result["matched"] == 1
    assert result["mismatched"] == 0
    assert result["errors"] == 0

    records[1]["data"]["calls"] = [{"id": "", "name": "other", "arguments": ""}]
    bad = trace.replay(records)
    assert bad["mismatched"] == 1
    assert bad["samples"][0]["expected"] == ["other"]


def test_cli_stats_and_replay(monkeypatch, tmp_path, capsys):
    from danyapi.tools import parse_tool_calls

    _enable(monkeypatch, tmp_path)
    payload = "".join([open_tag("tool_calls"), open_attr("invoke", "name", "read"), close_tag("invoke"), close_tag("tool_calls")])
    assert parse_tool_calls(payload, provider="prov") is not None
    jsonl, _ = trace.target_paths()
    assert trace.main(["stats", str(jsonl)]) == 0
    assert "parsed 1" in capsys.readouterr().out
    assert trace.main(["replay", str(jsonl)]) == 0
    assert "matched 1" in capsys.readouterr().out


FIXTURE = Path(__file__).parent / "fixtures" / "trace" / "sample.jsonl"


def test_fixture_stats_replay_and_dump(tmp_path):
    records = trace.read_trace(FIXTURE, 0)
    summary = trace.stats(records)
    assert summary["raw"] == 1
    assert summary["parsed"] == 1
    assert summary["calls"] == 1
    assert summary["outputs"] == 1
    assert summary["providers"]["fixture"]["raw"] == 1
    result = trace.replay(records)
    assert result["matched"] == 1
    assert result["mismatched"] == 0
    out = tmp_path / "fixtures"
    assert trace.dump_fixtures(records, out) == 1
    dumped = list(out.iterdir())
    assert len(dumped) == 1
    assert "read" in dumped[0].read_text(encoding="utf-8")


def test_cli_fixtures(tmp_path, capsys):
    assert trace.main(["fixtures", str(FIXTURE), "--out", str(tmp_path / "out")]) == 0
    assert "wrote 1 fixtures" in capsys.readouterr().out


def test_dedupe_uses_full_content(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    head = "\n".join(f"line {index}" for index in range(12))
    first = head + "\ntail one"
    second = head + "\ntail two"
    messages = [
        {"role": "tool", "tool_call_id": "a", "content": first},
        {"role": "tool", "tool_call_id": "a", "content": second},
    ]
    trace.capture_tool_results(messages)
    assert len(_read_events()) == 2


def test_event_size_limit_keeps_context(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.bind_session("sess-big")
    set_request_id("rid-big")
    try:
        trace._emit("probe", "big", "prov", {"blob": "z" * (trace.MAX_EVENT_BYTES + 100)})
    finally:
        set_request_id("")
        trace.bind_session("")
    event = _read_events()[-1]
    assert event["data"]["error"] == "event too large"
    assert event["session"] == "sess-big"
    assert event["request_id"] == "rid-big"
    assert event["data"]["bytes"] > trace.MAX_EVENT_BYTES


@pytest.mark.skipif(os.name == "nt", reason="posix permissions")
def test_trace_permissions(monkeypatch, tmp_path):
    base = tmp_path / "nested" / "trace"
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(base))
    trace.capture_parse("prov", "text", None)
    jsonl, text = trace.target_paths()
    assert jsonl.parent.stat().st_mode & 0o777 == 0o700
    assert jsonl.stat().st_mode & 0o777 == 0o600
    assert text.stat().st_mode & 0o777 == 0o600


def test_replay_strict_compares_arguments():
    records = trace.read_trace(FIXTURE, 0)
    assert trace.replay(records, strict=True)["mismatched"] == 0
    records[1]["data"]["calls"] = [{"id": "", "name": "read", "arguments": '{"path": "b.txt"}'}]
    assert trace.replay(records, strict=True)["mismatched"] == 1


def test_replay_skips_truncated_and_dropped_raw():
    records = trace.read_trace(FIXTURE, 0)
    records[0]["data"]["chars"] = 100000
    result = trace.replay(records)
    assert result["skipped"] == 1
    assert result["mismatched"] == 0

    broken = trace.read_trace(FIXTURE, 0)
    broken[0]["data"] = {"error": "event too large", "bytes": 70000}
    skipped = trace.replay(broken)
    assert skipped["skipped"] == 1
    assert skipped["errors"] == 0


def test_capture_parse_stores_schema_map(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    schemas = {"read": {"path": "string"}}
    trace.capture_parse("prov", "text", None, schemas)
    assert _read_events()[0]["data"]["schema_map"] == schemas


def test_replay_uses_recorded_schema_map(monkeypatch, tmp_path):
    from danyapi.tools import parse_tool_calls

    _enable(monkeypatch, tmp_path)
    p = "\uff5c\uff5c"
    text = f'<{p}DSML{p} calls>\n<parameter name="command">ls</parameter>\n</invoke>\n</{p}DSML{p} calls>'
    schemas = {"run_shell": {"command": "string"}}
    assert parse_tool_calls(text, schemas, provider="prov") is not None
    result = trace.replay(trace.read_trace(trace.target_paths()[0], 0))
    assert result["matched"] == 1
    assert result["mismatched"] == 0
