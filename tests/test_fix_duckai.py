import asyncio
import base64
import logging
import subprocess
import time

import httpx
import pytest

from danyapi.duckai import attest
from danyapi.duckai.client import BASE_URL, DEFAULT_MODEL, DuckAIClient

STREAM_HEADERS = {"content-type": "text/event-stream"}

SCRIPT = base64.b64encode(b"(function(){return 1})()").decode()

ANSWER_BODY = b'data: {"action":"success","role":"assistant","message":"answer"}\n\ndata: [DONE]\n\n'


class _Pipe:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.written: list[str] = []
        self.closed = False

    def read(self, size: int = -1) -> str:
        chunk, self.text = self.text, ""
        return chunk

    def write(self, data: str) -> None:
        self.written.append(data)

    def close(self) -> None:
        self.closed = True


class _Proc:
    def __init__(
        self,
        wait_script: list[BaseException] | None = None,
        poll_result: int | None = 0,
        with_stdin: bool = True,
        kill_error: OSError | None = None,
    ) -> None:
        self.stdin = _Pipe() if with_stdin else None
        self.stdout = _Pipe()
        self.stderr = _Pipe()
        self.wait_script = list(wait_script or [])
        self.poll_result = poll_result
        self.kill_error = kill_error
        self.killed = False
        self.wait_timeouts: list[float | None] = []

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeouts.append(timeout)
        if self.wait_script:
            raise self.wait_script.pop(0)
        return 0

    def poll(self) -> int | None:
        return self.poll_result

    def kill(self) -> None:
        self.killed = True
        if self.kill_error is not None:
            raise self.kill_error


def _popen_raising(monkeypatch, exc: OSError) -> None:
    def _boom(*args: object, **kwargs: object) -> None:
        raise exc

    monkeypatch.setattr(attest.subprocess, "Popen", _boom)


def _popen(monkeypatch, proc: _Proc) -> None:
    monkeypatch.setattr(attest.subprocess, "Popen", lambda *args, **kwargs: proc)


def _client(router) -> DuckAIClient:
    client = DuckAIClient()
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(router), base_url=BASE_URL)
    return client


def _chat_router() -> object:
    def router(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(200, text="")
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "0"})
        return httpx.Response(200, content=ANSWER_BODY, headers={**STREAM_HEADERS, attest.JSA_HEADER: SCRIPT})

    return router


def test_run_solver_wraps_a_spawn_failure(monkeypatch) -> None:
    _popen_raising(monkeypatch, FileNotFoundError(2, "The system cannot find the file specified"))
    with pytest.raises(attest.AttestationError) as excinfo:
        attest._run_solver("C:/node.exe", "{}")
    assert str(excinfo.value).startswith("attestation solver is not runnable: ")
    assert isinstance(excinfo.value.__cause__, FileNotFoundError)


def test_evaluate_sync_reports_an_unrunnable_solver(monkeypatch) -> None:
    monkeypatch.setattr(attest, "_node_executable", lambda: "C:/node.exe")
    _popen_raising(monkeypatch, OSError("access denied"))
    with pytest.raises(attest.AttestationError) as excinfo:
        attest.evaluate_sync("script", "ua")
    assert str(excinfo.value) == "attestation solver is not runnable: access denied"
    assert isinstance(excinfo.value.__cause__, OSError)


def test_run_solver_bounds_the_wait_after_a_kill(monkeypatch) -> None:
    proc = _Proc(
        wait_script=[subprocess.TimeoutExpired("node", attest.SOLVER_TIMEOUT_SEC), subprocess.TimeoutExpired("node", 1.0)],
        poll_result=None,
    )
    _popen(monkeypatch, proc)
    started = time.monotonic()
    with pytest.raises(attest.AttestationError) as excinfo:
        attest._run_solver("C:/node.exe", "{}")
    elapsed = time.monotonic() - started
    assert str(excinfo.value) == f"attestation solver timed out after {attest.SOLVER_TIMEOUT_SEC:g}s"
    assert proc.killed is True
    assert proc.wait_timeouts[1] == pytest.approx(attest.SOLVER_KILL_WAIT_SEC)
    assert elapsed < attest.SOLVER_KILL_WAIT_SEC


def test_run_solver_tolerates_a_kill_that_fails(monkeypatch) -> None:
    proc = _Proc(wait_script=[subprocess.TimeoutExpired("node", attest.SOLVER_TIMEOUT_SEC)], poll_result=None, kill_error=OSError("access denied"))
    _popen(monkeypatch, proc)
    with pytest.raises(attest.AttestationError) as excinfo:
        attest._run_solver("C:/node.exe", "{}")
    assert str(excinfo.value) == f"attestation solver timed out after {attest.SOLVER_TIMEOUT_SEC:g}s"
    assert proc.killed is True
    assert proc.wait_timeouts[1] == pytest.approx(attest.SOLVER_KILL_WAIT_SEC)


async def test_warm_refresh_failure_is_only_logged(monkeypatch, caplog) -> None:
    async def _boom(script: str, user_agent: str, origin: str = BASE_URL) -> str:
        raise RuntimeError("solver thread crashed")

    monkeypatch.setattr(attest, "header_for", _boom)
    client = _client(_chat_router())
    try:
        client._start_attestation_warm("script-1")
        with caplog.at_level(logging.WARNING, logger="danyapi.duckai"):
            await client._join_attestation_warm()
        assert client._jsa_warm is None
        assert client._jsa == attest.INITIAL_JSA
        assert "duckai attestation refresh errored: solver thread crashed" in caplog.text
    finally:
        await client.aclose()


async def test_chat_delivers_an_answer_when_the_warm_refresh_fails(monkeypatch) -> None:
    async def _boom(script: str, user_agent: str, origin: str = BASE_URL) -> str:
        raise RuntimeError("solver thread crashed")

    monkeypatch.setattr(attest, "header_for", _boom)
    client = _client(_chat_router())
    client._jsa = "old-jsa"
    try:
        events = [event async for event in client.chat([{"role": "user", "content": []}], model=DEFAULT_MODEL)]
        assert "".join(event.delta for event in events) == "answer"
        assert client._jsa == "old-jsa"
        assert client._jsa_warm is None
    finally:
        await client.aclose()


async def test_join_attestation_warm_survives_a_concurrent_cancellation(monkeypatch) -> None:
    started = asyncio.Event()

    async def _hanging(script: str, user_agent: str, origin: str = BASE_URL) -> str:
        started.set()
        await asyncio.Event().wait()
        return "never"

    monkeypatch.setattr(attest, "header_for", _hanging)
    client = _client(_chat_router())
    try:
        client._start_attestation_warm("script-1")
        warm = client._jsa_warm
        await asyncio.wait_for(started.wait(), 2)
        joined = asyncio.create_task(client._join_attestation_warm())
        await asyncio.sleep(0.05)
        client.invalidate_attestation()
        await asyncio.wait_for(joined, 2)
        assert warm is not None
        assert warm.cancelled() is True
        assert client._jsa_warm is None
    finally:
        await client.aclose()


async def test_join_attestation_warm_keeps_its_own_cancellation(monkeypatch) -> None:
    started = asyncio.Event()

    async def _hanging(script: str, user_agent: str, origin: str = BASE_URL) -> str:
        started.set()
        await asyncio.Event().wait()
        return "never"

    monkeypatch.setattr(attest, "header_for", _hanging)
    client = _client(_chat_router())
    try:
        client._start_attestation_warm("script-1")
        await asyncio.wait_for(started.wait(), 2)
        joined = asyncio.create_task(client._join_attestation_warm())
        await asyncio.sleep(0.05)
        joined.cancel()
        with pytest.raises(asyncio.CancelledError):
            await joined
    finally:
        await client.aclose()
