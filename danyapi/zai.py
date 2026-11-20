from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

BASE_URL = "https://chat.z.ai"
FE_VERSION = "prod-fe-1.2.21"
SIGNING_KEY = "key-@@@@)))()((9))-xxxx&&&%%%%%"
SIGNATURE_FIELDS = "requestId,timestamp,user_id"
DEFAULT_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class ZaiError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ZaiCaptchaRequiredError(ZaiError):
    pass


@dataclass(frozen=True)
class ZaiSignature:
    signature: str
    timestamp: str


def _default_fingerprint(base_url: str, now: datetime | None = None) -> dict[str, str]:
    current = now or datetime.now().astimezone()
    origin = urlsplit(base_url)
    host = origin.netloc
    offset = current.utcoffset()
    offset_minutes = -int(offset.total_seconds() // 60) if offset is not None else 0
    utc_now = current.astimezone(timezone.utc)
    return {
        "version": "0.0.1",
        "platform": "web",
        "token": "",
        "user_agent": DEFAULT_BROWSER_USER_AGENT,
        "language": "en-US",
        "languages": "en-US,en",
        "timezone": str(current.tzinfo),
        "cookie_enabled": "true",
        "screen_width": "1920",
        "screen_height": "1080",
        "screen_resolution": "1920x1080",
        "viewport_height": "900",
        "viewport_width": "1440",
        "viewport_size": "1440x900",
        "color_depth": "24",
        "pixel_ratio": "1",
        "current_url": f"{origin.scheme}://{host}/",
        "pathname": "/",
        "search": "",
        "hash": "",
        "host": host,
        "hostname": origin.hostname or "",
        "protocol": f"{origin.scheme}:",
        "referrer": "",
        "title": "Z.ai",
        "timezone_offset": str(offset_minutes),
        "local_time": current.strftime("%a %b %d %Y %H:%M:%S GMT%z (%Z)"),
        "utc_time": utc_now.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "is_mobile": "false",
        "is_touch": "false",
        "max_touch_points": "0",
        "browser_name": "Chrome",
        "os_name": "Linux",
    }


def _jwt_claims(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    try:
        encoded = parts[1]
        decoded = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        claims = json.loads(decoded)
    except (ValueError, json.JSONDecodeError):
        return {}
    return claims if isinstance(claims, dict) else {}


def _find_value(payload: Any, keys: tuple[str, ...]) -> str | None:
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for value in payload.values():
            found = _find_value(value, keys)
            if found:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _find_value(value, keys)
            if found:
                return found
    return None


def _user_id(payload: Any, token: str | None = None) -> str:
    if isinstance(payload, dict):
        user = payload.get("user")
        if isinstance(user, dict):
            found = _find_value(user, ("user_id", "userId", "id", "sub"))
            if found:
                return found
    found = _find_value(payload, ("user_id", "userId", "id", "sub"))
    if found:
        return found
    if token:
        return _find_value(_jwt_claims(token), ("user_id", "userId", "id", "sub")) or ""
    return ""


class ZaiClient:
    def __init__(
        self,
        token: str | None = None,
        base_url: str = BASE_URL,
        fingerprint: Mapping[str, str] | None = None,
        user_id: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token.strip() if token and token.strip() else None
        self._user_id = user_id.strip() if user_id and user_id.strip() else _user_id(None, self._token)
        self._fingerprint = _default_fingerprint(self.base_url)
        if fingerprint is not None:
            self._fingerprint.update({key: str(value) for key, value in fingerprint.items()})
        self.config: dict[str, Any] | None = None
        self.http = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Accept": "application/json",
                "Accept-Language": "en-US,en;q=0.9",
                "Content-Type": "application/json",
                "User-Agent": self._fingerprint["user_agent"],
            },
            timeout=httpx.Timeout(float(timeout)),
            follow_redirects=True,
            transport=transport,
        )
        self._auth_lock = asyncio.Lock()

    @property
    def token(self) -> str | None:
        return self._token

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def fingerprint(self) -> dict[str, str]:
        return dict(self._fingerprint)

    async def __aenter__(self) -> ZaiClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self.http.aclose()

    def _headers(self, authenticated: bool = False, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if authenticated and self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def _payload(response: httpx.Response, operation: str) -> Any:
        if not response.is_success:
            raise ZaiError(f"{operation} failed with HTTP {response.status_code}", response.status_code)
        try:
            return response.json()
        except (ValueError, json.JSONDecodeError):
            raise ZaiError(f"{operation} returned invalid JSON", response.status_code) from None

    async def _request_json(
        self,
        method: str,
        path: str,
        operation: str,
        authenticated: bool = False,
    ) -> Any:
        try:
            response = await self.http.request(method, path, headers=self._headers(authenticated))
        except httpx.HTTPError as exc:
            raise ZaiError(f"{operation} failed due to a network error ({type(exc).__name__})") from None
        return self._payload(response, operation)

    def _capture_auth(self, payload: Any, response: httpx.Response) -> None:
        token = _find_value(payload, ("token", "access_token", "accessToken", "jwt"))
        if token is None:
            for cookie_name in ("token", "access_token"):
                try:
                    token = response.cookies.get(cookie_name)
                except (KeyError, httpx.CookieConflict):
                    token = None
                if token:
                    break
        if token:
            self._token = token
        resolved_user_id = _user_id(payload, self._token)
        if resolved_user_id:
            self._user_id = resolved_user_id
        elif self._token:
            self._user_id = _user_id(None, self._token)

    async def fetch_auth(self) -> dict[str, Any]:
        try:
            response = await self.http.get("/api/v1/auths/", headers=self._headers(authenticated=False))
        except httpx.HTTPError as exc:
            raise ZaiError(f"auth request failed due to a network error ({type(exc).__name__})") from None
        payload = self._payload(response, "auth request")
        if isinstance(payload, str) and payload.count(".") == 2:
            payload = {"token": payload}
        if not isinstance(payload, dict):
            raise ZaiError("auth request returned an unexpected response shape", response.status_code)
        self._capture_auth(payload, response)
        return payload

    async def ensure_token(self) -> str:
        if self._token:
            return self._token
        async with self._auth_lock:
            if not self._token:
                await self.fetch_auth()
        if not self._token:
            raise ZaiError("auth response did not contain a bearer token")
        return self._token

    async def check_auth(self) -> bool:
        try:
            await self.fetch_auth()
        except ZaiError:
            return False
        return True

    async def fetch_models(self) -> list[dict[str, Any]]:
        await self.ensure_token()
        payload = await self._request_json("GET", "/api/models", "model request", authenticated=True)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise ZaiError("model request returned an unexpected response shape")
        return data

    async def fetch_config(self) -> dict[str, Any]:
        await self.ensure_token()
        payload = await self._request_json("GET", "/api/config", "config request", authenticated=True)
        data = payload.get("data") if isinstance(payload, dict) else None
        config = data if isinstance(data, dict) else payload
        if not isinstance(config, dict):
            raise ZaiError("config request returned an unexpected response shape")
        self.config = config
        return config

    def generate_signature(
        self,
        prompt: str,
        request_id: str,
        timestamp: int | str | None = None,
        user_id: str | None = None,
    ) -> ZaiSignature:
        stamp = str(int(time.time() * 1000) if timestamp is None else timestamp)
        try:
            timestamp_ms = int(stamp)
        except ValueError:
            raise ValueError("signature timestamp must be a millisecond integer") from None
        bucket = str(timestamp_ms // 300_000)
        bucket_key = hmac.new(SIGNING_KEY.encode(), bucket.encode(), hashlib.sha256).hexdigest().encode()
        prompt_base64 = base64.b64encode(prompt.encode("utf-8")).decode("ascii")
        payload = f"{SIGNATURE_FIELDS}|{prompt_base64}|{stamp}"
        signature = hmac.new(bucket_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return ZaiSignature(signature=signature, timestamp=stamp)

    async def chat(
        self,
        body: Mapping[str, Any],
        signature_prompt: str,
        captcha_verify_param: str | None = None,
        stream: bool = False,
    ) -> httpx.Response:
        token = await self.ensure_token()
        config = self.config if self.config is not None else await self.fetch_config()
        captcha_enabled = config.get("enable_captcha") is True
        if captcha_enabled and not captcha_verify_param:
            raise ZaiCaptchaRequiredError("captcha verification is required; provide captcha_verify_param before calling chat")

        request_id = str(uuid.uuid4())
        stamp = str(int(time.time() * 1000))
        signature = self.generate_signature(signature_prompt, request_id, stamp, user_id=self._user_id)
        query: dict[str, str] = dict(self._fingerprint)
        query["requestId"] = request_id
        query["timestamp"] = stamp
        query["user_id"] = self._user_id
        query["token"] = token
        query["signature_timestamp"] = signature.timestamp
        request_body = dict(body)
        request_body["signature_prompt"] = signature_prompt
        if captcha_verify_param:
            request_body["captcha_verify_param"] = captcha_verify_param
        headers = self._headers(
            authenticated=True,
            extra={
                "Accept": "text/event-stream",
                "X-FE-Version": FE_VERSION,
                "X-Signature": signature.signature,
            },
        )
        try:
            request = self.http.build_request(
                "POST",
                "/api/v2/chat/completions",
                params=query,
                json=request_body,
                headers=headers,
            )
            response = await self.http.send(request, stream=stream)
        except httpx.HTTPError as exc:
            raise ZaiError(f"chat request failed due to a network error ({type(exc).__name__})") from None
        if not response.is_success:
            status_code = response.status_code
            await response.aclose()
            raise ZaiError(f"chat request failed with HTTP {status_code}", status_code)
        return response
