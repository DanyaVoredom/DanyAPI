from hypothesis import given, settings
from hypothesis import strategies as st

from danyapi.tools import parse_tool_calls, parse_tool_calls_debug

NOISE = st.text(alphabet='abc<>/="\\{}[]:, \n\t0123456789', max_size=300)
FRAGMENTS = st.sampled_from(
    [
        "<tool_calls>",
        "</tool_calls>",
        '<invoke name="read">',
        "</invoke>",
        '<parameter name="path">',
        "</parameter>",
        '{"name": "read", "arguments": {"path": "a"}}',
        "name: read",
        "arguments: {}",
        "```json",
        "```",
        "<|tool_calls|>",
        "<function_call>",
        "</function_call>",
    ]
)


@given(NOISE)
@settings(max_examples=60, deadline=None)
def test_parse_noise_never_raises(text):
    result = parse_tool_calls(text)
    if result is None:
        return
    calls, wrapper = result
    assert isinstance(wrapper, str)
    for call in calls:
        assert isinstance(call.name, str)
        assert isinstance(call.arguments, str)


@given(st.lists(FRAGMENTS, max_size=14).map("".join))
@settings(max_examples=80, deadline=None)
def test_parse_fragments_never_raises(text):
    result = parse_tool_calls(text)
    if result is not None:
        calls, _ = result
        assert isinstance(calls, list)


@given(NOISE)
@settings(max_examples=40, deadline=None)
def test_debug_report_is_stable(text):
    report = parse_tool_calls_debug(text)
    assert isinstance(report, dict)
    assert "parsed" in report
    assert isinstance(report["strategies"], list)
    assert isinstance(report["calls"], list)
