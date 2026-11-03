import os
from pathlib import Path

from danyapi.tools import build_prompt

FIXTURES = Path(__file__).parent / "fixtures" / "prompts"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
]

TOOL_ROUND = [
    {"role": "user", "content": "weather in Moscow"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Moscow"}'}}],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "22C"},
]


def _snapshot(name: str, text: str) -> None:
    path = FIXTURES / name
    if os.environ.get("UPDATE_PROMPT_SNAPSHOTS") == "1":
        FIXTURES.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert path.exists(), f"missing snapshot {path}"
    assert text == path.read_text(encoding="utf-8"), f"snapshot {name} changed"


def test_prompt_basic_snapshot():
    prompt, tool_mode = build_prompt([{"role": "user", "content": "hi"}], TOOLS, "auto")
    assert tool_mode is True
    _snapshot("basic.txt", prompt)


def test_prompt_tool_round_snapshot():
    prompt, tool_mode = build_prompt(TOOL_ROUND, TOOLS, "auto")
    assert tool_mode is True
    _snapshot("tool_round.txt", prompt)


def test_prompt_json_mode_snapshot():
    prompt, _ = build_prompt([{"role": "user", "content": "hi"}], None, None, response_format={"type": "json_object"})
    _snapshot("json_mode.txt", prompt)


def test_prompt_session_snapshot():
    prompt, tool_mode = build_prompt([{"role": "user", "content": "hi"}], TOOLS, "auto", has_session=True)
    assert tool_mode is True
    _snapshot("session.txt", prompt)
