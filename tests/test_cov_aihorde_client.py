import json
import logging
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from danyapi.aihorde import accounts as aihorde_accounts
from danyapi.aihorde import client as aihorde_client
from danyapi.aihorde.accounts import AIHordeAccount
from danyapi.aihorde.client import (
    ANON_KEY,
    POLL_ATTEMPTS,
    SUBMIT_ENDPOINT,
    AIHordeClient,
    AIHordeError,
    _clean_text,
    _format_prompt,
    resolve_model_targets,
)

StatusStep = tuple[int, dict] | tuple[int, str] | Callable[[httpx.Request], httpx.Response]


def _transport_client(
    handler: Callable[[httpx.Request], httpx.Response],
    seen: list[httpx.Request] | None = None,
) -> AIHordeClient:
    client = AIHordeClient()

    def router(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    client.http = httpx.AsyncClient(transport=httpx.MockTransport(router))
    return client


def _router(
    submit_response: httpx.Response,
    status_plan: list[StatusStep],
) -> tuple[Callable[[httpx.Request], httpx.Response], list[httpx.Request]]:
    seen: list[httpx.Request] = []
    calls = {"status": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/api/v2/generate/text/async":
            return submit_response
        index = min(calls["status"], len(status_plan) - 1)
        calls["status"] += 1
        step = status_plan[index]
        if isinstance(step, tuple):
            status, body = step
            if isinstance(body, dict):
                return httpx.Response(status, json=body)
            return httpx.Response(status, text=body)
        return step(request)

    return handler, seen


def _patch_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(aihorde_client.asyncio, "sleep", no_sleep)


def test_resolve_model_targets_hits_catalog_and_custom():
    assert resolve_model_targets("Cydonia-24B") == [
        "aphrodite/TheDrummer/Cydonia-24B-v4.3",
        "koboldcpp/Cydonia-24B-v4.3",
        "Cydonia-24B-v4.3",
    ]
    assert resolve_model_targets("behemoth") == ["aphrodite/TheDrummer/Behemoth-X-123B-v2.1"]
    assert resolve_model_targets("my-custom-model") == ["my-custom-model"]
    assert resolve_model_targets("CYdonias") == ["CYdonias"]


def test_aihorde_error_carries_code_and_message():
    error = AIHordeError(429, "too many")
    assert error.code == 429
    assert error.message == "too many"
    assert str(error) == "AI Horde error 429: too many"


def test_format_prompt_renders_roles_reasoning_and_skips_empty():
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image", "url": "u"}, "junk", 7]},
        {"role": "assistant", "content": "answer", "reasoning_content": [{"text": "why"}, "raw"]},
        {"role": "assistant", "content": "", "thinking": "hidden"},
        {"role": "user", "content": ""},
        {"role": "tool", "content": "ignored"},
        {"content": "defaults to user"},
    ]
    parts = [
        "### System:\nsys\n",
        "### User:\nhi\n",
        "### Assistant reasoning:\nwhy\n",
        "### Assistant:\nanswer\n",
        "### Assistant reasoning:\nhidden\n",
        "### Assistant:\n\n",
        "### User:\ndefaults to user\n",
        "### Assistant:\n",
    ]
    assert _format_prompt(messages) == "\n".join(parts)


def test_clean_text_strips_assistant_prefixes_and_stops():
    assert _clean_text("  ### Assistant: hello ### User: nope") == "hello"
    assert _clean_text("Assistant: hi\nHuman: bye") == "hi"
    assert _clean_text("answer\nAssistant: follow up") == "answer"
    assert _clean_text("plain text") == "plain text"


async def test_client_defaults_and_aclose():
    default = AIHordeClient()
    try:
        assert default.api_key == ANON_KEY
        assert default.timeout == 90.0
        assert isinstance(default.http, httpx.AsyncClient)
    finally:
        await default.aclose()
    custom = AIHordeClient(api_key="k", timeout=5)
    try:
        assert custom.api_key == "k"
        assert custom.timeout == 5.0
    finally:
        await custom.aclose()
    anon = AIHordeClient(api_key="")
    try:
        assert anon.api_key == ANON_KEY
    finally:
        await anon.aclose()


async def test_fetch_models_returns_copies_of_the_catalog():
    client = AIHordeClient()
    try:
        models = await client.fetch_models()
        assert {entry["owned_by"] for entry in models} == {"aihorde"}
        assert all(entry["model_type"] == "chat" for entry in models)
        models[0]["id"] = "mutated"
        fresh = await client.fetch_models()
        assert fresh[0]["id"] == "cydonia-24b"
    finally:
        await client.aclose()


async def test_check_auth_handles_status_and_transport_failure():
    ok = _transport_client(lambda request: httpx.Response(200, json={}))
    bad = _transport_client(lambda request: httpx.Response(500, text="down"))

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    broken = _transport_client(boom)
    try:
        assert await ok.check_auth() is True
        assert await bad.check_auth() is False
        assert await broken.check_auth() is False
    finally:
        await ok.aclose()
        await bad.aclose()
        await broken.aclose()


async def test_generate_success_builds_payload_and_returns_text(monkeypatch):
    handler, seen = _router(httpx.Response(202, json={"id": "t1"}), [(200, {"done": True, "generations": [{"text": "hello world"}]})])
    _patch_sleep(monkeypatch)
    client = _transport_client(handler)
    stops: list[Any] = ["CUSTOM", 5]
    try:
        text = await client.generate("say hi", "cydonia", max_tokens=600, max_context_length=9000, temperature=0.2, stop_sequences=stops)
        assert text == "hello world"
    finally:
        await client.aclose()
    submit, status = seen[0], seen[1]
    assert str(submit.url) == SUBMIT_ENDPOINT
    assert submit.headers["apikey"] == ANON_KEY
    payload = json.loads(submit.content)
    assert payload["prompt"] == "say hi"
    assert payload["models"] == resolve_model_targets("cydonia")
    assert payload["params"]["max_length"] == 500
    assert payload["params"]["max_context_length"] == 4096
    assert payload["params"]["temperature"] == 0.2
    assert "CUSTOM" in payload["params"]["stop_sequence"]
    assert "### User:" in payload["params"]["stop_sequence"]
    assert 5 not in payload["params"]["stop_sequence"]
    assert status.url.path == "/api/v2/generate/text/status/t1"
    assert status.headers["apikey"] == ANON_KEY


async def test_generate_maps_submit_error_status():
    handler, _ = _router(httpx.Response(422, text="bad prompt"), [])
    client = _transport_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 422
    assert excinfo.value.message == "bad prompt"


async def test_generate_requires_task_id():
    handler, _ = _router(httpx.Response(200, json={"message": "queued"}), [])
    client = _transport_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 502
    assert "no task id returned" in excinfo.value.message


async def test_generate_poll_survives_http_and_decode_failures(monkeypatch):
    handler, seen = _router(
        httpx.Response(202, json={"id": "t2"}),
        [
            (503, "down"),
            (200, "{not json"),
            (200, {"done": True, "generations": [{"text": "late"}]}),
        ],
    )
    _patch_sleep(monkeypatch)
    client = _transport_client(handler)
    try:
        assert await client.generate("p", "stheno-8b") == "late"
    finally:
        await client.aclose()
    assert len(seen) == 4


async def test_generate_poll_retries_transport_errors(monkeypatch):
    calls = {"n": 0}

    def status_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"done": True, "generations": [{"text": "after retry"}]})

    handler, seen = _router(httpx.Response(202, json={"id": "t3"}), [status_handler])
    _patch_sleep(monkeypatch)
    client = _transport_client(handler)
    try:
        assert await client.generate("p", "rocinante") == "after retry"
    finally:
        await client.aclose()
    assert len(seen) == 3


async def test_generate_status_auth_error_raises(monkeypatch):
    handler, _ = _router(httpx.Response(202, json={"id": "t4"}), [(401, "unauthorized")])
    _patch_sleep(monkeypatch)
    client = _transport_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 401
    assert excinfo.value.message == "unauthorized"


async def test_generate_raises_when_task_faulted(monkeypatch):
    handler, _ = _router(httpx.Response(202, json={"id": "t5"}), [(200, {"faulted": True})])
    _patch_sleep(monkeypatch)
    client = _transport_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 502
    assert excinfo.value.message == "task faulted on worker node"


async def test_generate_times_out_on_empty_generations(monkeypatch):
    handler, _ = _router(httpx.Response(202, json={"id": "t6"}), [(200, {"done": True, "generations": []})])
    _patch_sleep(monkeypatch)
    client = _transport_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 504
    assert excinfo.value.message == "task t6 timed out or returned no content"


async def test_generate_reports_last_error_after_all_poll_attempts(monkeypatch):
    handler, seen = _router(httpx.Response(202, json={"id": "t7"}), [(500, "e")])
    _patch_sleep(monkeypatch)
    client = _transport_client(handler)
    try:
        with pytest.raises(AIHordeError) as excinfo:
            await client.generate("p", "cydonia")
    finally:
        await client.aclose()
    assert excinfo.value.code == 504
    assert excinfo.value.message == "status HTTP 500: e"
    assert len(seen) - 1 == POLL_ATTEMPTS


def test_aihorde_account_init_and_label():
    client = MagicMock(spec=AIHordeClient)
    account = AIHordeAccount(3, client)
    assert account.index == 3
    assert account.client is client
    assert account.stable_id is None
    assert account.broken is False
    assert account.broken_at is None
    assert not account.sem.locked()
    assert account.label == "aihorde-acct#3"


def test_aihorde_account_mark_broken_is_idempotent(caplog, monkeypatch):
    client = MagicMock(spec=AIHordeClient)
    account = AIHordeAccount(7, client, stable_id="sid")
    assert account.stable_id == "sid"
    with caplog.at_level(logging.WARNING, logger="danyapi.aihorde"):
        account.mark_broken()
    assert account.broken is True
    assert isinstance(account.broken_at, float)
    first = account.broken_at
    monkeypatch.setattr(aihorde_accounts.time, "monotonic", lambda: first + 100)
    account.mark_broken()
    assert account.broken_at == first
    assert sum("marked broken" in record.getMessage() for record in caplog.records) == 1
