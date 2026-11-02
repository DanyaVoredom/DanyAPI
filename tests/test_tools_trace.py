import json

import pytest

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
    for key in (trace.TRACE_ENV, trace.TRACE_DIR_ENV, trace.TRACE_FILE_ENV):
        monkeypatch.delenv(key, raising=False)
    trace.reset()
    yield
    trace.reset()


def _read_events():
    jsonl, _ = trace.target_paths()
    return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]


def _enable(monkeypatch, tmp_path):
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(tmp_path))


def test_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(tmp_path))
    assert trace.trace_mode() is None
    assert trace.enabled() is False
    trace.capture_parse("p", "text", None)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", ["0", "off", "false", "no", "none", "disabled"])
def test_off_modes(monkeypatch, value):
    monkeypatch.setenv(trace.TRACE_ENV, value)
    assert trace.trace_mode() is None


@pytest.mark.parametrize("value", ["1", "on", "true", "yes", "file", "jsonl"])
def test_file_modes(monkeypatch, value):
    monkeypatch.setenv(trace.TRACE_ENV, value)
    assert trace.trace_mode() == "file"


@pytest.mark.parametrize("value", ["stderr", "console", "-"])
def test_stderr_modes(monkeypatch, value):
    monkeypatch.setenv(trace.TRACE_ENV, value)
    assert trace.trace_mode() == "stderr"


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
    assert trace.target_paths()[1].exists()


def test_capture_parse_unparsed(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_parse("prov", "plain text", None)
    assert [event["stage"] for event in _read_events()] == ["raw", "parsed", "unparsed"]


def test_capture_tool_message(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_tool_message("prov", {"tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{}"}}]})
    trace.capture_tool_message("prov", {"tool_calls": []})
    events = _read_events()
    assert len(events) == 1
    assert events[0]["data"]["count"] == 1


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


def test_capture_tool_results_no_messages(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    trace.capture_tool_results(None)
    assert not trace.target_paths()[0].exists()


def test_stderr_mode(monkeypatch, capsys):
    monkeypatch.setenv(trace.TRACE_ENV, "stderr")
    trace.capture_parse("prov", "text", None)
    assert '"stage": "raw"' in capsys.readouterr().err


def test_explicit_file(monkeypatch, tmp_path):
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_FILE_ENV, str(tmp_path / "custom.log"))
    jsonl, text = trace.target_paths()
    assert jsonl.name == "custom.jsonl"
    assert text.name == "custom.log"


def test_rotation(monkeypatch, tmp_path):
    target = tmp_path / "big.jsonl"
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_FILE_ENV, str(target.with_suffix(".log")))
    target.write_bytes(b"x" * (trace.MAX_FILE_BYTES + 1))
    trace.capture_parse("prov", "text", None)
    assert target.with_name("big.jsonl.1").exists()


def test_append_failure_is_ignored(monkeypatch, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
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
    assert parse_tool_calls(payload) is not None
    events = _read_events()
    assert events[0]["provider"] == "toolparse"
    assert events[1]["data"]["count"] == 1


def test_build_prompt_emits_tool_results(monkeypatch, tmp_path):
    from danyapi.tools import build_prompt

    _enable(monkeypatch, tmp_path)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "call_1", "content": "body"},
    ]
    build_prompt(messages)
    events = _read_events()
    assert events[0]["event"] == "output"
    assert events[0]["data"]["text"] == "body"
