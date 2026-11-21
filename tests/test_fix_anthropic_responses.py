import json

from danyapi.api import anthropic as ant
from danyapi.api import responses as resp


def _sse(*payloads: str) -> str:
    return "".join(f"data: {item}\n\n" for item in payloads)


async def _agen(items):
    for item in items:
        yield item


async def _collect(stream) -> list[str]:
    return [line async for line in stream]


def _frames(text: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        event = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = line[len("data: ") :]
        if data:
            frames.append((event, json.loads(data)))
    return frames


def _named(frames: list[tuple[str, dict]], name: str) -> list[dict]:
    return [payload for event, payload in frames if event == name]


def _tool_starts(frames: list[tuple[str, dict]]) -> list[dict]:
    return [payload for event, payload in frames if event == "content_block_start" and payload["content_block"]["type"] == "tool_use"]


def _tool_deltas(frames: list[tuple[str, dict]]) -> list[dict]:
    return [payload for event, payload in frames if event == "content_block_delta" and payload["delta"]["type"] == "input_json_delta"]


def _tool_events(frames: list[tuple[str, dict]]) -> list[tuple[str, int]]:
    events: list[tuple[str, int]] = []
    for event, payload in frames:
        if event == "content_block_start" and payload["content_block"]["type"] == "tool_use":
            events.append(("start", payload["index"]))
        elif event == "content_block_delta" and payload["delta"]["type"] == "input_json_delta":
            events.append(("delta", payload["index"]))
        elif event == "content_block_stop":
            events.append(("stop", payload["index"]))
    return events


async def test_anthropic_streams_a_tool_name_that_arrives_after_its_arguments():
    text = _sse(
        json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"arguments": '{"city":'}}]}}]}),
        json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"name": "get_weather", "arguments": '"Paris"}'}}]}}]}),
        json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
    )
    info = ant.RequestInfo(model="m", max_tokens=10)
    frames = _frames("".join(await _collect(ant.translate_stream(_agen([text]), info, "msg_1"))))
    assert _tool_starts(frames) == [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {}}}
    ]
    assert [payload["delta"]["partial_json"] for payload in _tool_deltas(frames)] == ['{"city":', '"Paris"}']
    assert _tool_events(frames) == [("start", 0), ("delta", 0), ("delta", 0), ("stop", 0)]
    assert _named(frames, "message_delta")[0]["delta"] == {"stop_reason": "tool_use", "stop_sequence": None}


async def test_anthropic_stream_announces_a_nameless_tool_call_before_closing_it():
    text = _sse(json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"arguments": "{}"}}]}}]}))
    info = ant.RequestInfo(model="m", max_tokens=10)
    frames = _frames("".join(await _collect(ant.translate_stream(_agen([text]), info, "msg_1"))))
    assert _tool_starts(frames) == [{"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "", "input": {}}}]
    assert [payload["delta"]["partial_json"] for payload in _tool_deltas(frames)] == ["{}"]
    assert _tool_events(frames) == [("start", 0), ("delta", 0), ("stop", 0)]


def test_responses_normalize_input_keeps_custom_tool_call_and_computer_call_payloads():
    custom = resp.normalize_input([{"type": "custom_tool_call", "call_id": "c1", "name": "code_exec", "input": "print(1)"}])
    assert custom == [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "code_exec", "arguments": "print(1)"}}]}
    ]
    action = {"type": "click", "x": 10, "y": 20}
    computer = resp.normalize_input([{"type": "computer_call", "call_id": "c2", "name": "computer", "action": action}])
    call = computer[0]["tool_calls"][0]
    assert call["id"] == "c2"
    assert call["function"]["name"] == "computer"
    assert json.loads(call["function"]["arguments"]) == action
    legacy = resp.normalize_input([{"type": "function_call", "call_id": "c3", "name": "f", "arguments": {"a": 1}}])
    assert legacy[0]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'


async def test_responses_stream_response_incomplete_matches_the_non_stream_status():
    chunk = json.dumps({"choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "response_incomplete"}]})
    info = resp.RequestInfo(model="m")
    lines = await _collect(resp.translate_stream(_agen([f"data: {chunk}\n\n"]), info, "resp_1", 1))
    frames = _frames("".join(lines))
    final = _named(frames, "response.incomplete")[0]["response"]
    assert final["status"] == "incomplete"
    assert final["incomplete_details"] == {"reason": "max_output_tokens"}
    assert "response.completed" not in "".join(lines)
    chat = {"choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "response_incomplete"}]}
    assert resp.response_from_chat(chat, info, "resp_2", 1)["status"] == "incomplete"


async def test_anthropic_stream_stop_sequence_wins_over_truncation_like_the_non_stream_path():
    payload = json.dumps({"choices": [{"index": 0, "delta": {"content": "partial END tail"}, "finish_reason": "length"}]})
    info = ant.RequestInfo(model="m", max_tokens=5, stop_sequences=["END"])
    frames = _frames("".join(await _collect(ant.translate_stream(_agen([_sse(payload)]), info, "msg_1"))))
    assert _named(frames, "message_delta")[0]["delta"] == {"stop_reason": "stop_sequence", "stop_sequence": "END"}
    chat = {"choices": [{"message": {"content": "partial END tail"}, "finish_reason": "length"}]}
    message = ant.build_message(ant.RequestInfo(model="m", max_tokens=5, stop_sequences=["END"]), "msg_2", chat)
    assert (message["stop_reason"], message["stop_sequence"]) == ("stop_sequence", "END")


async def test_anthropic_stream_truncation_without_a_match_keeps_a_null_stop_sequence():
    payload = json.dumps({"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": "length"}]})
    info = ant.RequestInfo(model="m", max_tokens=5, stop_sequences=["END"])
    frames = _frames("".join(await _collect(ant.translate_stream(_agen([_sse(payload)]), info, "msg_1"))))
    assert _named(frames, "message_delta")[0]["delta"] == {"stop_reason": "max_tokens", "stop_sequence": None}


def test_responses_usage_prefers_nested_token_details():
    chat = {
        "choices": [{"message": {"role": "assistant", "content": "Hi", "reasoning_content": "think"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 4},
        },
    }
    usage = resp.response_from_chat(chat, resp.RequestInfo(model="m"), "resp_1", 1)["usage"]
    assert usage["input_tokens_details"] == {"cached_tokens": 3}
    assert usage["output_tokens_details"] == {"reasoning_tokens": 4}
    fallback = {"prompt_tokens": 5, "completion_tokens": 7, "cached_tokens": 2, "reasoning_tokens": 6}
    plain = {"choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}], "usage": fallback}
    usage = resp.response_from_chat(plain, resp.RequestInfo(model="m"), "resp_2", 1)["usage"]
    assert usage["input_tokens_details"] == {"cached_tokens": 2}
    assert usage["output_tokens_details"] == {"reasoning_tokens": 6}


def test_anthropic_disable_parallel_tool_use_maps_to_parallel_tool_calls():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    payload = ant.build_chat_request({**base, "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}, "m")
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is False
    named = ant.build_chat_request({**base, "tool_choice": {"type": "tool", "name": "f", "disable_parallel_tool_use": True}}, "m")
    assert named["tool_choice"] == {"type": "function", "function": {"name": "f"}}
    assert named["parallel_tool_calls"] is False
    assert "parallel_tool_calls" not in ant.build_chat_request({**base, "tool_choice": {"type": "auto"}}, "m")
    assert "parallel_tool_calls" not in ant.build_chat_request({**base, "tool_choice": "auto"}, "m")
    assert "parallel_tool_calls" not in ant.build_chat_request({**base, "tool_choice": {"type": "auto", "disable_parallel_tool_use": False}}, "m")
