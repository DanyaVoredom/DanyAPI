from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from danyapi import zai


def test_default_fingerprint_is_injectable() -> None:
    fp = zai._default_fingerprint("https://chat.z.ai")
    assert fp["version"] == "0.0.1"
    assert fp["platform"] == "web"
    client = zai.ZaiClient(fingerprint={"user_agent": "TestUA/1.0", "language": "ru-RU"}, token="t")
    assert client.fingerprint["user_agent"] == "TestUA/1.0"
    assert client.fingerprint["language"] == "ru-RU"
    assert "token" in client.fingerprint


def test_signature_generation_is_deterministic_shape() -> None:
    sig = zai.ZaiClient(token="t").generate_signature("hello", "rid", timestamp="1700000000000", user_id="u1")
    assert sig.timestamp == "1700000000000"
    assert len(sig.signature) == 64


def test_generate_signature_uses_bucketed_key() -> None:
    client = zai.ZaiClient(token="t")
    sig = client.generate_signature("prompt", "req", timestamp="300000", user_id="u")
    assert sig.timestamp == "300000"
    assert isinstance(sig.signature, str) and len(sig.signature) == 64


def test_user_id_from_jwt() -> None:
    payload = base64.urlsafe_b64encode(json.dumps({"sub": "user-123"}).encode()).rstrip(b"=").decode()
    token = f"header.{payload}.sig"
    assert zai._user_id({}, token) == "user-123"


@pytest.mark.asyncio
async def test_fetch_auth_guest_token() -> None:
    token_value = "guest.jwt.token"
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"token": token_value, "user": {"id": "guest-1", "email": "g@example.com"}},
        )
    )
    client = zai.ZaiClient(transport=transport)
    payload = await client.fetch_auth()
    assert payload["token"] == token_value
    assert client.token == token_value
    assert client.user_id == "guest-1"
    await client.aclose()


@pytest.mark.asyncio
async def test_fetch_auth_returns_jwt_string() -> None:
    token_value = "eyJ.a.b"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=token_value))
    client = zai.ZaiClient(transport=transport)
    payload = await client.fetch_auth()
    assert payload == {"token": token_value}
    assert client.token == token_value
    await client.aclose()


@pytest.mark.asyncio
async def test_fetch_models_requires_token_and_returns_data() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/auths/":
            return httpx.Response(200, json={"token": "tok123", "user": {"id": "u9"}})
        if request.url.path == "/api/models":
            assert request.headers.get("authorization") == "Bearer tok123"
            return httpx.Response(200, json={"data": [{"id": "glm-4"}]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = zai.ZaiClient(transport=transport)
    models = await client.fetch_models()
    assert models == [{"id": "glm-4"}]
    assert client.user_id == "u9"
    assert ("/api/v1/auths/",) in [(c[1],) for c in calls] or any(c[1] == "/api/v1/auths/" for c in calls)
    await client.aclose()


@pytest.mark.asyncio
async def test_fetch_config_reads_config() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auths/":
            return httpx.Response(200, json={"token": "tok", "user": {"id": "u1"}})
        if request.url.path == "/api/config":
            return httpx.Response(200, json={"data": {"completion_version": 2, "enable_captcha": True}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = zai.ZaiClient(transport=transport)
    config = await client.fetch_config()
    assert config["completion_version"] == 2
    assert config["enable_captcha"] is True
    assert client.config == config
    await client.aclose()


@pytest.mark.asyncio
async def test_chat_requires_captcha_when_enabled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auths/":
            return httpx.Response(200, json={"token": "tok", "user": {"id": "u1"}})
        if request.url.path == "/api/config":
            return httpx.Response(200, json={"data": {"enable_captcha": True}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = zai.ZaiClient(transport=transport)
    with pytest.raises(zai.ZaiCaptchaRequiredError) as exc:
        await client.chat({"messages": [{"role": "user", "content": "hi"}]}, signature_prompt="hi")
    assert "captcha" in str(exc.value).lower()
    await client.aclose()


@pytest.mark.asyncio
async def test_chat_sends_expected_headers_and_query() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auths/":
            return httpx.Response(200, json={"token": "tok-abc", "user": {"id": "uid-7"}})
        if request.url.path == "/api/config":
            return httpx.Response(200, json={"data": {"enable_captcha": False}})
        if request.url.path == "/api/v2/chat/completions":
            seen["auth"] = request.headers.get("authorization")
            seen["fe"] = request.headers.get("x-fe-version")
            seen["sig"] = request.headers.get("x-signature")
            seen["accept"] = request.headers.get("accept")
            seen["params"] = dict(request.url.params)
            try:
                seen["json"] = json.loads(request.content)
            except Exception:
                seen["json"] = None
            return httpx.Response(200, text="data: [DONE]\n\n")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = zai.ZaiClient(transport=transport, fingerprint={"version": "0.0.1"})
    resp = await client.chat({"messages": []}, signature_prompt="hello prompt", stream=True)
    assert resp.status_code == 200
    assert seen["auth"] == "Bearer tok-abc"
    assert seen["fe"] == "prod-fe-1.2.21"
    assert seen["accept"] == "text/event-stream"
    assert isinstance(seen["sig"], str) and len(seen["sig"]) == 64
    params = seen["params"]
    assert params.get("token") == "tok-abc"
    assert params.get("user_id") == "uid-7"
    assert "requestId" in params
    assert "timestamp" in params
    assert "signature_timestamp" in params
    body = seen["json"]
    assert body["signature_prompt"] == "hello prompt"
    assert "captcha_verify_param" not in body
    await resp.aclose()
    await client.aclose()


@pytest.mark.asyncio
async def test_chat_includes_captcha_verify_param_when_provided() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auths/":
            return httpx.Response(200, json={"token": "tok", "user": {"id": "u1"}})
        if request.url.path == "/api/config":
            return httpx.Response(200, json={"data": {"enable_captcha": True}})
        if request.url.path == "/api/v2/chat/completions":
            seen["json"] = json.loads(request.content)
            return httpx.Response(200, text="ok")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = zai.ZaiClient(transport=transport)
    resp = await client.chat(
        {"messages": []},
        signature_prompt="p",
        captcha_verify_param="cap-token-123",
    )
    assert resp.status_code == 200
    assert seen["json"]["captcha_verify_param"] == "cap-token-123"
    await resp.aclose()
    await client.aclose()


@pytest.mark.asyncio
async def test_chat_network_error_is_wrapped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    transport = httpx.MockTransport(handler)
    client = zai.ZaiClient(transport=transport, token="tok")
    client.config = {"enable_captcha": False}
    with pytest.raises(zai.ZaiError) as exc:
        await client.chat({"messages": []}, signature_prompt="p")
    assert "network error" in str(exc.value).lower()
    await client.aclose()
