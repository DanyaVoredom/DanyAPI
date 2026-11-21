import base64
import hashlib
import http.server
import re
import socketserver
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import danyapi.api.images as images_mod
import danyapi.api.models as models_mod
import danyapi.api.openai as openai_mod
from danyapi.api.core import DASHBOARD_CSP
from danyapi.api.state import BYOK_PROVIDERS, app, provider_needs_api_key
from danyapi.config import settings
from danyapi.store import JsonStore

_ROOT = Path(__file__).resolve().parent.parent


def test_aihorde_catalog_ids_win_over_the_aistudio_gemma_prefix(monkeypatch):
    monkeypatch.setattr(settings, "disabled_providers", frozenset({"aistudio"}))
    monkeypatch.setitem(models_mod._MODEL_CACHE, "key", None)
    for model in ("gemma-heretic", "gemma-4-heretic", "gemma-3-abliterated"):
        assert models_mod._resolve_provider(model) == "aihorde"


def test_gemma_names_without_an_aihorde_match_still_route_to_aistudio(monkeypatch):
    monkeypatch.setattr(settings, "disabled_providers", frozenset())
    monkeypatch.setitem(models_mod._MODEL_CACHE, "key", None)
    assert models_mod._resolve_provider("gemma-3-27b-it") == "aistudio"
    assert models_mod._resolve_provider("gemini-flash-latest") == "aistudio"


def _conversation(count: int) -> list[dict]:
    return [{"role": "user", "content": f"message {index}"} for index in range(count)]


async def test_desc_input_items_returns_newest_first_and_after_walks_older(monkeypatch):
    store = JsonStore("test-fix-input-items", None)
    monkeypatch.setattr(app.state, "responses_store", store, raising=False)
    store.set("resp_fix", {"public": {"id": "resp_fix", "status": "completed"}, "conversation": _conversation(5)})
    page = await openai_mod.get_response_input_items("resp_fix", limit=2, order="desc")
    assert [item["content"][0]["text"] for item in page["data"]] == ["message 4", "message 3"]
    assert page["has_more"] is True
    assert page["first_id"] == page["data"][0]["id"]
    assert page["last_id"] == page["data"][-1]["id"]
    second = await openai_mod.get_response_input_items("resp_fix", after=page["last_id"], limit=2, order="desc")
    assert [item["content"][0]["text"] for item in second["data"]] == ["message 2", "message 1"]
    assert second["has_more"] is True
    third = await openai_mod.get_response_input_items("resp_fix", after=second["last_id"], limit=2, order="desc")
    assert [item["content"][0]["text"] for item in third["data"]] == ["message 0"]
    assert third["has_more"] is False
    ascending = await openai_mod.get_response_input_items("resp_fix", limit=5, order="asc")
    assert [item["content"][0]["text"] for item in ascending["data"]] == [f"message {index}" for index in range(5)]


async def test_upstream_failure_marks_the_stored_response_failed(monkeypatch):
    store = JsonStore("test-fix-stuck-response", None)
    monkeypatch.setattr(app.state, "responses_store", store, raising=False)

    async def provider_call(chat_req):
        raise RuntimeError("provider exploded")

    async def dispatcher(model, request):
        return provider_call

    monkeypatch.setattr(openai_mod, "_chat_dispatcher", dispatcher)
    request = openai_mod.ResponsesRequest(model="deepseek-v4.1-flash", input="hi", store=True)
    with pytest.raises(RuntimeError):
        await openai_mod.create_response(request, None)
    records = store.items()
    assert len(records) == 1
    response_id, record = records[0]
    public = record["public"]
    assert public["status"] == "failed"
    assert public["error"] == {"code": None, "message": "upstream request failed"}
    fetched = await openai_mod.get_response(response_id)
    assert fetched["status"] == "failed"
    assert openai_mod._INFLIGHT_RESPONSES == {}


def _resolve_to(address: str):
    def resolve(host, *args, **kwargs):
        return [(2, 1, 6, "", (address, 0))]

    return resolve


def test_public_addresses_keeps_only_globally_routable_answers(monkeypatch):
    monkeypatch.setattr(images_mod.socket, "getaddrinfo", _resolve_to("127.0.0.1"))
    assert images_mod._public_addresses("internal.example") == []
    monkeypatch.setattr(images_mod.socket, "getaddrinfo", _resolve_to("93.184.216.34"))
    assert images_mod._public_addresses("cdn.example") == ["93.184.216.34"]


async def test_image_client_refuses_private_peers_before_sending(monkeypatch):
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(images_mod, "_host_is_public", lambda host: True)
    monkeypatch.setattr(app.state, "http_client", None, raising=False)
    client = await images_mod._image_http_client()
    try:
        with pytest.raises(httpx.ConnectError):
            await images_mod._download_image(client, f"http://127.0.0.1:{port}/internal/admin")
    finally:
        await client.aclose()
        server.shutdown()
        server.server_close()
    assert hits == []


class _FullStatsPool:
    def stats(self):
        return {
            "label": "deepseek",
            "accounts": 3,
            "healthy": 2,
            "broken": 1,
            "session_affinities": 7,
            "context_entries": 5,
            "context_hits": 11,
            "context_misses": 4,
            "context_cache_size": 512,
            "ttl_seconds": 3600,
        }


def test_providers_endpoint_ships_only_the_dashboard_fields(monkeypatch):
    monkeypatch.setattr(settings, "disabled_providers", frozenset())
    monkeypatch.setattr(app.state, "byok", False, raising=False)
    monkeypatch.setattr(app.state, "pool", _FullStatsPool(), raising=False)
    monkeypatch.setattr(app.state, "deepseek_models", [], raising=False)
    client = TestClient(app)
    try:
        body = client.get("/v1/providers").json()
    finally:
        client.close()
    assert body["deepseek"] is True
    assert body["deepseek_stats"] == {"accounts": 3, "healthy": 2, "broken": 1, "models": 0}
    for leaked in ("label", "session_affinities", "context_entries", "context_hits", "context_misses", "context_cache_size", "ttl_seconds"):
        assert leaked not in body["deepseek_stats"]
    assert "aihorde" in body
    assert "aihorde_stats" in body
    assert body["byok_api_key_required"]["alice"] is False
    assert body["byok_api_key_required"]["aihorde"] is provider_needs_api_key("aihorde")
    assert body["byok_api_key_required"]["deepseek"] is True
    assert "usage" not in body


def test_dashboard_lists_every_provider_and_keeps_the_csp_hash_in_sync():
    html = (_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    providers = re.search(r"var PROVIDERS = \[([^\]]+)\]", html)
    assert providers is not None
    names = re.findall(r'"([^"]+)"', providers.group(1))
    assert names == list(BYOK_PROVIDERS)
    assert "data.byok_api_key_required" in html
    assert '"Key"' in html
    script = re.findall(r"<script>(.*?)</script\s*>", html, re.DOTALL | re.IGNORECASE)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode()
    assert f"'sha256-{digest}'" in html
    assert f"'sha256-{digest}'" in DASHBOARD_CSP
