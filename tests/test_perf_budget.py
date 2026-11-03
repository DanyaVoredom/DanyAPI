import time

from danyapi.tools import build_prompt, parse_tool_calls

SCHEMAS = {
    "read": {"path": "string", "limit": "integer"},
    "write": {"path": "string", "content": "string"},
}


def _call(name: str, index: int) -> str:
    return f'<invoke name="{name}"><parameter name="path">file-{index}.txt</parameter><parameter name="limit">10</parameter></invoke>'


def test_parse_large_batch_stays_within_budget():
    payload = "<tool_calls>" + "".join(_call("read", index) for index in range(200)) + "</tool_calls>"
    started = time.process_time()
    result = parse_tool_calls(payload, SCHEMAS)
    elapsed = time.process_time() - started
    assert result is not None
    assert len(result[0]) == 200
    assert elapsed < 5.0


def test_build_prompt_large_history_stays_within_budget():
    messages = [{"role": "user", "content": "start"}]
    for index in range(100):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{index}", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"c{index}", "content": "x" * 200})
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }
    ]
    started = time.process_time()
    prompt, tool_mode = build_prompt(messages, tools, "auto")
    elapsed = time.process_time() - started
    assert prompt
    assert tool_mode is True
    assert elapsed < 3.0
