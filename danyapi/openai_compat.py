from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

MODEL_LIST_PATH = "/models"
CHAT_COMPLETIONS_PATH = "/chat/completions"
RESPONSES_PATH = "/responses"
GLM_JWT_LIFETIME_MS = 3 * 60 * 1000
_AUTH_ERROR_STATUSES = frozenset({401, 403})
_UNSUPPORTED_CATALOG_STATUSES = frozenset({404, 405})
_PRICE_PAIRS = (
    ("prompt", "completion"),
    ("input", "output"),
    ("input_cost_per_token", "output_cost_per_token"),
    ("input_price", "output_price"),
    ("prompt_cost", "completion_cost"),
)
_PRICE_WORDS = frozenset({"audio", "cache", "completion", "image", "input", "output", "prompt", "request", "web_search"})
_NON_CHAT_TYPE_WORDS = frozenset(
    {"audio", "embedding", "image", "moderation", "rerank", "speech", "transcription", "video", "vision"}
)
_ENDPOINT_METADATA_FIELDS = ("supported_endpoints", "supportedEndpoints", "endpoints", "endpoint")


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    name: str
    base_url: str
    env_name: str
    models_verified: bool = True
    auth_mode: str = "bearer"
    models_auth_header: str | None = None
    use_responses_api: bool = False

    @property
    def env_var(self) -> str:
        return self.env_name


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "openrouter": ProviderSpec("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEYS"),
    "agentrouter": ProviderSpec("agentrouter", "https://agentrouter.org/v1", "AGENTROUTER_API_KEYS", use_responses_api=True),
    "yukino": ProviderSpec("yukino", "https://api.yukino.my/v1", "YUKINO_API_KEYS"),
    "gemini": ProviderSpec("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEYS"),
    "glm": ProviderSpec("glm", "https://open.bigmodel.cn/api/paas/v4/", "GLM_API_KEYS", models_verified=False, auth_mode="glm_jwt"),
    "groq": ProviderSpec("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEYS"),
    "abliteration": ProviderSpec("abliteration", "https://api.abliteration.ai/v1", "ABLITERATION_API_KEYS"),
    "requesty": ProviderSpec(
        "requesty",
        "https://router.requesty.ai/v1",
        "REQUESTY_API_KEYS",
        models_auth_header="X-Api-Key",
    ),
    "mistral_api": ProviderSpec("mistral_api", "https://api.mistral.ai/v1", "MISTRAL_API_KEYS"),
    "orcarouter": ProviderSpec("orcarouter", "https://api.orcarouter.ai/v1", "ORCAROUTER_API_KEYS"),
    "aimlapi": ProviderSpec("aimlapi", "https://api.aimlapi.com/v1", "AIMLAPI_API_KEYS"),
    "kodikrouter": ProviderSpec("kodikrouter", "https://api.kodikrouter.ru/v1", "KODIKROUTER_FREE_API_KEYS"),
    "pollinations": ProviderSpec("pollinations", "https://gen.pollinations.ai/v1", "POLLINATIONS_API_KEYS"),
    "deepseek_api": ProviderSpec("deepseek_api", "https://api.deepseek.com", "DEEPSEEK_API_KEYS"),
}
OPENAI_COMPATIBLE_PROVIDERS: dict[str, ProviderSpec] = dict(PROVIDER_SPECS)


class OpenAICompatError(Exception):
    def __init__(self, provider: str, code: int, message: str, *, is_auth: bool = False) -> None:
        super().__init__(f"{provider} OpenAI-compatible API error {code}: {message}")
        self.provider = provider
        self.code = code
        self.message = message
        self.is_auth = is_auth


def provider_spec(provider: str | ProviderSpec) -> ProviderSpec:
    if isinstance(provider, ProviderSpec):
        return provider
    try:
        return PROVIDER_SPECS[provider.strip().lower()]
    except (AttributeError, KeyError):
        raise ValueError("unknown OpenAI-compatible provider") from None


def _b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def glm_jwt(credential: str, *, now_ms: int | None = None) -> str:
    key_id, separator, secret = credential.partition(".")
    if not separator or not key_id or not secret:
        raise ValueError("invalid GLM credential format")
    timestamp = time.time_ns() // 1_000_000 if now_ms is None else int(now_ms)
    header = {"alg": "HS256", "sign_type": "SIGN"}
    payload = {"api_key": key_id, "exp": timestamp + GLM_JWT_LIFETIME_MS, "timestamp": timestamp}
    encoded_header = _b64url(json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii"))
    encoded_payload = _b64url(json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii"))
    signing_input = f"{encoded_header}.{encoded_payload}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{encoded_header}.{encoded_payload}.{_b64url(signature)}"


def _credential_keys(raw: str) -> list[str]:
    values: list[str] = []
    current: list[str] = []
    escaped = False
    for char in raw:
        if escaped:
            current.append(char if char == "," else "\\" + char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == ",":
            value = "".join(current).strip()
            if value:
                values.append(value)
            current = []
        else:
            current.append(char)
    if escaped:
        current.append("\\")
    value = "".join(current).strip()
    if value:
        values.append(value)
    return values


def provider_keys_from_env(provider: str | ProviderSpec, environ: Mapping[str, str] | None = None) -> list[str]:
    spec = provider_spec(provider)
    source = os.environ if environ is None else environ
    return _credential_keys(source.get(spec.env_var, ""))


def _price_is_zero(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        return Decimal(str(value).strip()) == 0
    except (InvalidOperation, ValueError):
        return False


def _free_marker(value: Any) -> bool:
    if value is True:
        return True
    return isinstance(value, str) and value.strip().lower() in {"free", "free-tier", "free_tier", "true"}


def _tag_is_free(value: Any) -> bool:
    if isinstance(value, str):
        return bool(re.search(r"(^|[\s_-])free([\s_-]|$)", value.strip().lower()))
    if isinstance(value, dict):
        return any(_tag_is_free(value.get(key)) for key in ("name", "slug", "id", "tag"))
    if isinstance(value, (list, tuple, set)):
        return any(_tag_is_free(item) for item in value)
    return False


def _is_proven_free(entry: dict[str, Any]) -> bool:
    for container in (entry, entry.get("metadata"), entry.get("pricing")):
        if not isinstance(container, dict):
            continue
        if any(_free_marker(container.get(key)) for key in ("free", "is_free", "tier", "plan")):
            return True
        if _tag_is_free(container.get("tags")):
            return True
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict):
        return False
    if not any(left in pricing and right in pricing and _price_is_zero(pricing[left]) and _price_is_zero(pricing[right]) for left, right in _PRICE_PAIRS):
        return False
    for key, value in pricing.items():
        normalized = str(key).lower()
        if any(word in normalized for word in _PRICE_WORDS) and not _price_is_zero(value):
            return False
    return True


def _entry_type_values(entry: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("type", "model_type", "modelType"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            values.append(value.strip().lower().replace("_", "-"))
        elif isinstance(value, (list, tuple, set)):
            values.extend(str(item).strip().lower().replace("_", "-") for item in value if isinstance(item, str) and item.strip())
    return values


def _is_chat_type(entry: dict[str, Any]) -> bool:
    values = _entry_type_values(entry)
    return not any(any(word in value for word in _NON_CHAT_TYPE_WORDS) for value in values)


def _endpoint_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip().lower().replace("\\", "/")]
    if isinstance(value, (list, tuple, set)):
        return [item.strip().lower().replace("\\", "/") for item in value if isinstance(item, str) and item.strip()]
    if isinstance(value, dict):
        return [str(item).strip().lower().replace("\\", "/") for item in value.values() if isinstance(item, str) and item.strip()]
    return []


def _supports_chat_completions(entry: dict[str, Any]) -> bool:
    for field in _ENDPOINT_METADATA_FIELDS:
        if field not in entry:
            continue
        endpoints = _endpoint_values(entry[field])
        return any(
            endpoint.rstrip("/").endswith(("chat/completions", "chat.completions", "chat-completions", "chat_completions"))
            for endpoint in endpoints
        )
    return True


def _model_allowed(provider: str, entry: dict[str, Any]) -> bool:
    if provider == "kodikrouter" and not _is_proven_free(entry):
        return False
    if provider == "aimlapi" and not _is_chat_type(entry):
        return False
    if provider == "pollinations" and not _supports_chat_completions(entry):
        return False
    return True


def _normalize_model(provider: str, entry: dict[str, Any]) -> dict[str, Any] | None:
    raw_id = entry.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    model_id = raw_id.strip()
    prefix = f"{provider}/"
    normalized = dict(entry)
    normalized["id"] = model_id if model_id.startswith(prefix) else prefix + model_id
    if not isinstance(normalized.get("name"), str) or not normalized["name"].strip():
        normalized["name"] = model_id
    normalized.setdefault("owned_by", provider)
    normalized.setdefault("model_type", "chat")
    return normalized


class OpenAICompatClient:
    def __init__(
        self,
        provider: str | ProviderSpec,
        api_key: str,
        timeout: float = 60.0,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.spec = provider_spec(provider)
        self._credential = api_key.strip()
        self._timeout = float(timeout)
        self._owns_http = http is None
        self.http = http or httpx.AsyncClient(
            base_url=self.spec.base_url.rstrip("/") + "/",
            headers={"Accept": "application/json"},
            timeout=httpx.Timeout(self._timeout, read=max(self._timeout * 5, 300.0)),
            follow_redirects=True,
            limits=httpx.Limits(max_keepalive_connections=20, keepalive_expiry=30.0),
            transport=transport,
        )

    @property
    def provider(self) -> str:
        return self.spec.name

    @property
    def can_auth(self) -> bool:
        return bool(self._credential)

    @property
    def api_key(self) -> str:
        return self._credential

    async def aclose(self) -> None:
        if self._owns_http:
            await self.http.aclose()

    def request_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._credential:
            if self.spec.auth_mode == "glm_jwt":
                token = glm_jwt(self._credential)
            else:
                token = self._credential
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def models_request_headers(self) -> dict[str, str]:
        header = self.spec.models_auth_header
        if header is not None:
            return {header: self._credential} if self._credential else {}
        return self.request_headers()

    def upstream_model(self, model_id: str) -> str:
        return upstream_model(self.provider, model_id)

    def _headers(self, extra: Mapping[str, str] | None = None, *, model_catalog: bool = False) -> dict[str, str]:
        auth_headers = self.models_request_headers() if model_catalog else self.request_headers()
        headers = {"Accept": "application/json", **auth_headers}
        if extra:
            headers.update(extra)
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
        stream: bool = False,
        model_catalog: bool = False,
    ) -> httpx.Response:
        request = self.http.build_request(method, path, json=json_body, headers=self._headers(headers, model_catalog=model_catalog))
        try:
            return await self.http.send(request, stream=stream)
        except (httpx.HTTPError, OSError):
            raise OpenAICompatError(self.provider, 0, "request failed") from None

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            return
        message = "authentication failed" if status in _AUTH_ERROR_STATUSES else f"upstream returned HTTP {status}"
        raise OpenAICompatError(self.provider, status, message, is_auth=status in _AUTH_ERROR_STATUSES)

    async def _json_payload(self, response: httpx.Response) -> Any:
        try:
            return response.json()
        except (ValueError, UnicodeDecodeError):
            raise OpenAICompatError(self.provider, response.status_code, "upstream returned invalid JSON") from None

    async def fetch_models(self) -> list[dict[str, Any]]:
        response = await self._request("GET", MODEL_LIST_PATH, model_catalog=True)
        try:
            if response.status_code in _UNSUPPORTED_CATALOG_STATUSES:
                return []
            self._raise_for_status(response)
            payload = await self._json_payload(response)
            raw_data: Any
            if isinstance(payload, list):
                raw_data = payload
            elif isinstance(payload, dict):
                raw_data = payload.get("data", payload.get("models"))
            else:
                return []
            if not isinstance(raw_data, list):
                return []
            models: list[dict[str, Any]] = []
            seen: set[str] = set()
            for entry in raw_data:
                if not isinstance(entry, dict) or not _model_allowed(self.provider, entry):
                    continue
                normalized = _normalize_model(self.provider, entry)
                if normalized is None or normalized["id"] in seen:
                    continue
                seen.add(normalized["id"])
                models.append(normalized)
            return models
        finally:
            await response.aclose()

    async def check_auth(self) -> bool | None:
        if not self.can_auth:
            return False
        try:
            response = await self._request("GET", MODEL_LIST_PATH, model_catalog=True)
        except (OpenAICompatError, ValueError):
            return None
        try:
            if response.status_code in _UNSUPPORTED_CATALOG_STATUSES:
                return None
            if response.status_code in _AUTH_ERROR_STATUSES:
                return False
            if response.status_code >= 400:
                return None
            return True
        finally:
            await response.aclose()

    async def chat(self, body: Mapping[str, Any], model: str, *, stream: bool | None = None) -> httpx.Response:
        payload = dict(body)
        payload["model"] = upstream_model(self.provider, model)
        if stream is not None:
            payload["stream"] = stream
        else:
            payload.setdefault("stream", False)
        streaming = bool(payload.get("stream"))
        headers = {"Accept": "text/event-stream"} if streaming else None
        path = RESPONSES_PATH if self.spec.use_responses_api else CHAT_COMPLETIONS_PATH
        response = await self._request(
            "POST",
            path,
            json_body=payload,
            headers=headers,
            stream=streaming,
        )
        try:
            self._raise_for_status(response)
        except OpenAICompatError:
            try:
                await response.aread()
            except httpx.HTTPError:
                pass
            finally:
                await response.aclose()
            raise
        return response


def upstream_model(provider: str | ProviderSpec, model: str) -> str:
    name = provider_spec(provider).name
    prefix = f"{name}/"
    text = model.strip()
    return text.removeprefix(prefix)


class OpenAICompatibleAccount:
    __slots__ = ("broken", "broken_at", "client", "index", "sem", "stable_id", "throttle_until")

    def __init__(self, index: int, client: OpenAICompatClient, stable_id: str | None = None) -> None:
        self.index = index
        self.client = client
        self.sem = asyncio.Semaphore(1)
        self.stable_id = stable_id
        self.broken = False
        self.broken_at: float | None = None
        self.throttle_until = 0.0

    @property
    def available(self) -> bool:
        return not self.broken and self.throttle_until <= time.monotonic()

    @property
    def label(self) -> str:
        return f"{self.client.provider}-acct#{self.index}"

    def mark_broken(self) -> None:
        if not self.broken:
            self.broken = True
            self.broken_at = time.monotonic()

    def mark_throttle(self, delay: float | None = None) -> float:
        cooldown = 10.0 if delay is None else max(0.0, delay)
        self.throttle_until = max(self.throttle_until, time.monotonic() + cooldown)
        return cooldown

    async def aclose(self) -> None:
        await self.client.aclose()


OpenAICompatibleClient = OpenAICompatClient
OpenAICompatAccount = OpenAICompatibleAccount


def accounts_from_env(
    provider: str | ProviderSpec,
    *,
    environ: Mapping[str, str] | None = None,
    timeout: float = 60.0,
) -> list[OpenAICompatAccount]:
    spec = provider_spec(provider)
    return [
        OpenAICompatibleAccount(index, OpenAICompatClient(spec, key, timeout=timeout), hashlib.sha256(key.encode("utf-8")).hexdigest()[:12])
        for index, key in enumerate(provider_keys_from_env(spec, environ))
    ]
