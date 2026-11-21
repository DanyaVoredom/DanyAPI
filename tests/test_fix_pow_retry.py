import asyncio
import base64
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from danyapi.api import deepseek as deepseek_mod
from danyapi.api.attachments import Attachment, _upload_attachments
from danyapi.deepseek.client import DeepSeekError
from danyapi.pow import PowManager


def _challenge(expire_at=None):
    return {
        "challenge": "00" * 32,
        "salt": "salt",
        "algorithm": "alg",
        "signature": "sig",
        "target_path": "/api/v0/chat/completion",
        "expire_at": expire_at if expire_at is not None else int(time.time() * 1000) + 300_000,
        "difficulty": 5,
    }


def _decode_header(header):
    return json.loads(base64.b64decode(header["X-DS-PoW-Response"]))


def test_an_expired_cached_header_is_rebuilt():
    async def run():
        pm = PowManager()
        pm._header = {"X-DS-PoW-Response": "stale"}
        pm._header_expires_at = time.time() + 5
        fetch = AsyncMock(return_value=_challenge())

        with patch("danyapi.pow.solve_challenge", new=AsyncMock(return_value=42)):
            header = await pm.make_header(fetch)
        assert _decode_header(header)["answer"] == 42
        assert fetch.await_count == 1
        pm.close()

    asyncio.run(run())


def test_a_cached_header_inside_the_safety_window_is_rebuilt():
    async def run():
        pm = PowManager()
        pm._header = {"X-DS-PoW-Response": "stale"}
        pm._header_expires_at = time.time() + 29
        fetch = AsyncMock(return_value=_challenge())

        with patch("danyapi.pow.solve_challenge", new=AsyncMock(return_value=42)):
            header = await pm.make_header(fetch)
        assert _decode_header(header)["answer"] == 42
        assert fetch.await_count == 1
        pm.close()

    asyncio.run(run())


def test_force_fresh_skips_a_usable_cached_header():
    async def run():
        pm = PowManager()
        pm._header = {"X-DS-PoW-Response": "cached"}
        pm._header_expires_at = time.time() + 300
        fetch = AsyncMock(return_value=_challenge())

        with patch("danyapi.pow.solve_challenge", new=AsyncMock(return_value=42)):
            header = await pm.make_header(fetch, force_fresh=True)
        assert _decode_header(header)["answer"] == 42
        assert fetch.await_count == 1
        assert pm._header is None
        pm.close()

    asyncio.run(run())


def test_an_already_expired_challenge_is_rejected_before_solving():
    async def run():
        pm = PowManager()
        fetch = AsyncMock(return_value=_challenge(int(time.time() * 1000) - 1_000))
        solver = AsyncMock(return_value=42)

        with patch("danyapi.pow.solve_challenge", new=solver):
            with pytest.raises(RuntimeError, match="expired"):
                await pm.make_header(fetch)
        solver.assert_not_awaited()
        pm.close()

    asyncio.run(run())


def test_second_based_expiry_is_understood():
    async def run():
        pm = PowManager()
        fetch = AsyncMock(return_value=_challenge(int(time.time()) + 300))

        with patch("danyapi.pow.solve_challenge", new=AsyncMock(return_value=42)):
            header = await pm.make_header(fetch)
        assert _decode_header(header)["answer"] == 42
        pm.close()

    asyncio.run(run())


class _JsonResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self.headers = {"content-type": "application/json"}
        self._body = json.dumps(payload).encode()

    async def aread(self):
        return self._body

    async def aclose(self):
        return None


def test_a_completion_rejected_for_pow_is_marked_for_a_fresh_retry():
    async def run():
        resp = _JsonResponse({"code": 0, "data": {"biz_code": 40301, "biz_msg": "INVALID_POW_RESPONSE"}})
        client = SimpleNamespace(completion=AsyncMock(return_value=resp))
        with pytest.raises(deepseek_mod._InvalidPowResponse):
            await deepseek_mod._send_completion(
                client,
                {},
                "session",
                None,
                "prompt",
                "default",
                False,
                False,
                None,
            )

    asyncio.run(run())


def test_a_completion_retries_with_a_fresh_header_after_a_pow_rejection():
    async def run():
        ok = object()
        send = AsyncMock(side_effect=[deepseek_mod._InvalidPowResponse("bad"), ok])
        fresh = {"X-DS-PoW-Response": "fresh"}
        account = SimpleNamespace(mark_broken=lambda: None)

        with (
            patch.object(deepseek_mod, "_send_completion", new=send),
            patch.object(deepseek_mod, "_fresh_pow_headers", new=AsyncMock(return_value=fresh)),
        ):
            result = await deepseek_mod._send_with_auth(account, "client", {"X-DS-PoW-Response": "old"}, "s", None, "p", "default", False, False)
        assert result is ok
        assert send.await_count == 2
        assert send.await_args_list[0].args[1] == {"X-DS-PoW-Response": "old"}
        assert send.await_args_list[1].args[1] == fresh

    asyncio.run(run())


def test_upload_retries_with_a_fresh_header_after_a_pow_rejection():
    async def run():
        first = {"X-DS-PoW-Response": "old"}
        second = {"X-DS-PoW-Response": "fresh"}
        upload = AsyncMock(side_effect=[DeepSeekError(40301, "INVALID_POW_RESPONSE"), {"id": "file-1"}])
        account = SimpleNamespace(
            client=SimpleNamespace(upload_file=upload),
            pow_upload=SimpleNamespace(make_header=AsyncMock(side_effect=[first, second])),
            index=0,
            mark_broken=lambda: None,
        )
        attachment = Attachment(data=b"x", name="a.txt", content_type="text/plain", is_image=False)

        with patch("danyapi.api.attachments._handle_account_error") as handle:
            result = await _upload_attachments(account, [attachment], "default", False)
        assert result == ["file-1"]
        assert upload.await_count == 2
        assert account.pow_upload.make_header.await_args_list[1].kwargs["force_fresh"] is True
        handle.assert_not_called()

    asyncio.run(run())
