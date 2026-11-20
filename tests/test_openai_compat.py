import base64
import hashlib
import hmac
import json

import httpx
import pytest

from danyapi.openai_compat import (
    CHAT_COMPLETIONS_PATH,
    GLM_JWT_LIFETIME_MS,
    MODEL_LIST_PATH,
    PROVIDER_SPECS,
    OpenAICompatClient,
    OpenAICompatError,
    OpenAICompatibleAccount,
    OpenAICompatibleClient,
    accounts_from_env,
    glm_jwt,
    provider_keys_from_env,
    upstream_model,
)


def _client(provider, handler, api_key="test-key"):
    if provider == "glm" and api_key == "test-key":
        api_key = "id.secret"
    return OpenAICompatClient(provider, api_key, transport=httpx.MockTransport(handler))


def _decode_segment(value):
    return json.loads(base64.urlsafe_b64decode(value + "=" * (-len(value) % 4)))


def test_provider_specs_use_required_urls_and_env_names():
    expected = {
        "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEYS"),
        "agentrouter": ("https://agentrouter.org/v1", "AGENTROUTER_API_KEYS"),
        "yukino": ("https://api.yukino.my/v1", "YUKINO_API_KEYS"),
        "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEYS"),
        "glm": ("https://open.bigmodel.cn/api/paas/v4/", "GLM_API_KEYS"),
        "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEYS"),
        "abliteration": ("https://api.abliteration.ai/v1", "ABLITERATION_API_KEYS"),
        "requesty": ("https://router.requesty.ai/v1", "REQUESTY_API_KEYS"),
        "mistral_api": ("https://api.mistral.ai/v1", "MISTRAL_API_KEYS"),
        "orcarouter": ("https://api.orcarouter.ai/v1", "ORCAROUTER_API_KEYS"),
        "aimlapi": ("https://api.aimlapi.com/v1", "AIMLAPI_API_KEYS"),
        "kodikrouter": ("https://api.kodikrouter.ru/v1", "KODIKROUTER_FREE_API_KEYS"),
        "pollinations": ("https://gen.pollinations.ai/v1", "POLLINATIONS_API_KEYS"),
        "deepseek_api": ("https://api.deepseek.com", "DEEPSEEK_API_KEYS"),
    }
    assert {name: (spec.base_url, spec.env_var) for name, spec in PROVIDER_SPECS.items()} == expected
    assert PROVIDER_SPECS["glm"].models_verified is False


def test_provider_keys_and_accounts_read_only_the_configured_environment_variable():
    env = {"OPENROUTER_API_KEYS": r"key-one,key\,two", "KODIKROUTER_API_KEYS": "ignored"}
    assert provider_keys_from_env("openrouter", env) == ["key-one", "key,two"]
    assert accounts_from_env("openrouter", environ=env)[0].client.can_auth
    assert provider_keys_from_env("kodikrouter", env) == []


def test_glm_jwt_has_millisecond_claims_and_valid_hs256_signature():
    token = glm_jwt("identifier.secret-value", now_ms=1_700_000_000_123)
    header_part, payload_part, signature_part = token.split(".")
    header = _decode_segment(header_part)
    payload = _decode_segment(payload_part)
    expected = hmac.new(
        b"secret-value",
        f"{header_part}.{payload_part}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    assert header == {"alg": "HS256", "sign_type": "SIGN"}
    assert payload == {
        "api_key": "identifier",
        "timestamp": 1_700_000_000_123,
        "exp": 1_700_000_000_123 + GLM_JWT_LIFETIME_MS,
    }
    assert base64.urlsafe_b64decode(signature_part + "=" * (-len(signature_part) % 4)) == expected


async def test_auth_check_uses_bearer_and_reports_auth_failure_without_echoing_key():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(401, json={"message": "test-key rejected"})

    client = _client("gemini", handler)
    try:
        assert await client.check_auth() is False
        assert requests[0].url.path == "/v1beta/openai" + MODEL_LIST_PATH
        assert requests[0].headers["authorization"] == "Bearer test-key"
        with pytest.raises(OpenAICompatError) as exc_info:
            await client.fetch_models()
        assert "test-key" not in str(exc_info.value)
        assert "test-key" not in exc_info.value.message
    finally:
        await client.aclose()


@pytest.mark.parametrize("status", [404, 405])
async def test_unsupported_model_catalog_is_indeterminate_and_empty(status):
    client = _client("glm", lambda request: httpx.Response(status))
    try:
        assert await client.check_auth() is None
        assert await client.fetch_models() == []
    finally:
        await client.aclose()


async def test_catalog_normalizes_namespaced_ids_and_returns_empty_for_unrecognized_shape():
    payloads = [
        {"data": [{"id": "vendor/model-a", "name": "Model A"}, {"id": "openrouter/model-b"}]},
        {"object": "list", "items": [{"id": "hidden"}]},
    ]
    calls = 0

    def handler(request):
        nonlocal calls
        response = httpx.Response(200, json=payloads[calls])
        calls += 1
        return response

    client = _client("openrouter", handler)
    try:
        models = await client.fetch_models()
        assert [model["id"] for model in models] == ["openrouter/vendor/model-a", "openrouter/model-b"]
        assert models[0]["name"] == "Model A"
        assert models[0]["model_type"] == "chat"
        assert await client.fetch_models() == []
        assert upstream_model("openrouter", models[0]["id"]) == "vendor/model-a"
    finally:
        await client.aclose()


async def test_kodikrouter_catalog_fails_closed_without_proof_of_free_pricing():
    payload = {
        "data": [
            {"id": "paid-unknown"},
            {"id": "paid-price", "pricing": {"prompt": "0.01", "completion": "0"}},
            {"id": "free-price", "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "free-tag", "tags": ["chat", "free-tier"]},
            {"id": "not-explicit", "metadata": {"tier": "standard"}},
        ]
    }
    client = _client("kodikrouter", lambda request: httpx.Response(200, json=payload))
    try:
        models = await client.fetch_models()
        assert [model["id"] for model in models] == ["kodikrouter/free-price", "kodikrouter/free-tag"]
    finally:
        await client.aclose()


async def test_aimlapi_filters_explicit_non_chat_model_types():
    payload = {
        "data": [
            {"id": "chat-model", "type": "chat"},
            {"id": "embedding-model", "type": "embedding"},
            {"id": "image-model", "model_type": "image-generation"},
            {"id": "unknown-type", "type": "foundation"},
            {"id": "no-type"},
        ]
    }
    client = _client("aimlapi", lambda request: httpx.Response(200, json=payload))
    try:
        assert [model["id"] for model in await client.fetch_models()] == [
            "aimlapi/chat-model",
            "aimlapi/unknown-type",
            "aimlapi/no-type",
        ]
    finally:
        await client.aclose()


async def test_pollinations_filters_catalog_entries_without_chat_completions_endpoint():
    payload = {
        "data": [
            {"id": "chat", "supported_endpoints": ["/v1/chat/completions"]},
            {"id": "image", "supported_endpoints": ["/v1/images/generations"]},
            {"id": "unknown-endpoints"},
        ]
    }
    client = _client("pollinations", lambda request: httpx.Response(200, json=payload))
    try:
        assert [model["id"] for model in await client.fetch_models()] == ["pollinations/chat", "pollinations/unknown-endpoints"]
    finally:
        await client.aclose()


async def test_chat_sets_model_auth_json_and_streaming_request_setup():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": []})

    client = _client("groq", handler, api_key="groq-secret")
    try:
        response = await client.chat({"messages": [{"role": "user", "content": "hi"}]}, "groq/llama-3.3")
        assert response.status_code == 200
        assert requests[0].url.path == "/openai/v1" + CHAT_COMPLETIONS_PATH
        assert requests[0].headers["authorization"] == "Bearer groq-secret"
        assert json.loads(requests[0].content) == {
            "messages": [{"role": "user", "content": "hi"}],
            "model": "llama-3.3",
            "stream": False,
        }
        await response.aclose()
        response = await client.chat({"messages": [], "stream": True}, "groq/llama-3.3")
        assert requests[1].headers["accept"] == "text/event-stream"
        assert json.loads(requests[1].content)["stream"] is True
        await response.aclose()
    finally:
        await client.aclose()


async def test_registry_compatible_client_and_account_contract():
    client = OpenAICompatibleClient("openrouter", "key", 5.0)
    account = OpenAICompatibleAccount(2, client, stable_id="stable")
    try:
        assert client.provider == "openrouter"
        assert isinstance(client.http, httpx.AsyncClient)
        assert client.upstream_model("openrouter/vendor/model") == "vendor/model"
        assert client.upstream_model("vendor/openrouter/model") == "vendor/openrouter/model"
        assert client.request_headers() == {"Authorization": "Bearer key"}
        assert account.index == 2
        assert account.stable_id == "stable"
        assert account.sem._value == 1
        assert account.available is True
        assert account.label == "openrouter-acct#2"
        assert account.mark_throttle(0.0) == 0.0
        account.mark_broken()
        assert account.broken is True
        assert account.broken_at is not None
        assert account.available is False
    finally:
        await client.aclose()


async def test_glm_mints_a_fresh_jwt_for_every_request(monkeypatch):
    timestamps = iter([1_700_000_000_000, 1_700_000_000_001])
    monkeypatch.setattr("danyapi.openai_compat.time.time_ns", lambda: next(timestamps) * 1_000_000)
    requests = []
    client = _client("glm", lambda request: requests.append(request) or httpx.Response(200, json={"data": []}), "id.secret")
    try:
        assert await client.check_auth() is True
        assert await client.check_auth() is True
        tokens = [request.headers["authorization"].removeprefix("Bearer ") for request in requests]
        assert tokens[0] != tokens[1]
        assert _decode_segment(tokens[0].split(".")[1])["timestamp"] == 1_700_000_000_000
        assert _decode_segment(tokens[1].split(".")[1])["timestamp"] == 1_700_000_000_001
    finally:
        await client.aclose()


async def test_request_errors_and_upstream_messages_never_disclose_credentials():
    secret = "do-not-disclose"
    client = _client("deepseek_api", lambda request: httpx.Response(500, json={"error": secret}), secret)
    try:
        with pytest.raises(OpenAICompatError) as exc_info:
            await client.chat({"messages": []}, "deepseek_api/model")
        assert secret not in str(exc_info.value)
    finally:
        await client.aclose()


async def test_stream_transport_failure_is_sanitized():
    def handler(request):
        raise httpx.ConnectError("failure included do-not-disclose", request=request)

    client = _client("openrouter", handler, "do-not-disclose")
    try:
        with pytest.raises(OpenAICompatError) as exc_info:
            await client.chat({"messages": [], "stream": True}, "openrouter/model")
        assert "do-not-disclose" not in str(exc_info.value)
    finally:
        await client.aclose()
