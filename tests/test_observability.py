import json
import logging

from fastapi.testclient import TestClient

from danyapi import diagnostics, metrics, version
from danyapi.api.openai import app
from danyapi.config import settings
from danyapi.request_context import get_request_id, set_request_id
from danyapi.tools import trace


def _admin_headers() -> dict[str, str]:
    return {"x-api-key": settings.admin_token}


def test_metrics_endpoint_records_requests():
    metrics.reset()
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    body = client.get("/metrics").text
    client.close()
    assert 'danyapi_http_requests_total{method="GET",route="/health",status="200"}' in body
    assert "danyapi_uptime_seconds" in body
    assert "danyapi_tool_capture" in body


def test_admin_state_requires_token():
    client = TestClient(app)
    assert client.get("/admin/state").status_code == 403
    assert client.get("/admin/state", headers={"x-api-key": "wrong"}).status_code == 403
    response = client.get("/admin/state", headers=_admin_headers())
    client.close()
    assert response.status_code == 200
    data = response.json()
    assert data["version"]
    assert data["uptime_seconds"] >= 0
    assert "providers" in data
    assert "capture" in data
    assert isinstance(data["errors"], list)


def test_admin_state_includes_account_details(monkeypatch):
    from unittest.mock import MagicMock

    pool = MagicMock()
    pool.stats.return_value = {"accounts": 1, "healthy": 1, "broken": 0}
    pool.snapshots.return_value = [{"index": 0, "broken": False, "requests": 3, "errors": 0}]
    monkeypatch.setattr(app.state, "byok", False, raising=False)
    monkeypatch.setattr(app.state, "pool", pool, raising=False)
    client = TestClient(app)
    data = client.get("/admin/state", headers=_admin_headers()).json()
    client.close()
    assert data["providers"]["deepseek"]["accounts_detail"] == [{"index": 0, "broken": False, "requests": 3, "errors": 0}]


def test_admin_health_reports_version_and_capture():
    client = TestClient(app)
    public = client.get("/health").json()
    detail = client.get("/health", headers=_admin_headers()).json()
    client.close()
    assert public == {"status": "ok"}
    assert detail["status"] == "ok"
    assert detail["version"]
    assert detail["uptime_seconds"] >= 0
    assert "mode" in detail["capture"]


def test_error_ring_collects_records():
    diagnostics.clear()
    logger = logging.getLogger("tests.error.ring")
    previous_propagate = logger.propagate
    logger.propagate = False
    diagnostics.install(logger)
    diagnostics.install(logger)
    handlers = [handler for handler in logger.handlers if handler.name == "danyapi-error-ring"]
    assert len(handlers) == 1
    set_request_id("rid-1")
    try:
        logger.error("boom %s", 1)
        logger.info("ignored")
    finally:
        set_request_id("")
    records = diagnostics.recent()
    assert len(records) == 1
    assert records[0]["message"] == "boom 1"
    assert records[0]["level"] == "ERROR"
    assert records[0]["request_id"] == "rid-1"
    assert diagnostics.recent(0) == []
    logger.removeHandler(handlers[0])
    logger.propagate = previous_propagate
    diagnostics.clear()


def test_request_context_roundtrip():
    set_request_id("abc")
    try:
        assert get_request_id() == "abc"
    finally:
        set_request_id("")
    assert get_request_id() == ""


def test_trace_records_request_id(monkeypatch, tmp_path):
    monkeypatch.setenv(trace.CAPTURE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_ENV, "1")
    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(tmp_path))
    set_request_id("trace-rid")
    try:
        trace.capture_parse("prov", "text", None)
    finally:
        set_request_id("")
    jsonl, _ = trace.target_paths()
    events = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    assert events[0]["request_id"] == "trace-rid"


def test_version_env_override(monkeypatch):
    monkeypatch.setenv("DANYAPI_COMMIT", "deadbeef")
    version.commit.cache_clear()
    try:
        assert version.commit() == "deadbeef"
    finally:
        version.commit.cache_clear()


def test_metrics_reset():
    metrics.observe("GET", "/x", 200, 0.1)
    metrics.reset()
    assert 'route="/x"' not in metrics.render()
