from __future__ import annotations

import logging

from fastapi import HTTPException

from ..accounts import DeepSeekAccount
from ..deepseek.client import DeepSeekError

log = logging.getLogger("danyapi.api")


DEEPSEEK_AUTH_ERROR_CODES = {40001, 40002, 40003, 40012, 40029}
INVALID_POW_CODE = 40301
INVALID_POW_MARKER = "INVALID_POW_RESPONSE"


def _is_invalid_pow_error(exc: DeepSeekError) -> bool:
    if exc.biz_code == INVALID_POW_CODE:
        return True
    return INVALID_POW_MARKER in str(exc.biz_msg or "").upper()


def _is_invalid_pow_text(value: str) -> bool:
    return INVALID_POW_MARKER in value.upper()


async def _fresh_pow_upload_headers(account, force_fresh: bool = False) -> dict:
    try:
        return await account.pow_upload.make_header(
            lambda: account.client.create_pow_challenge("/api/v0/file/upload_file"),
            force_fresh=force_fresh,
        )
    except DeepSeekError as exc:
        _handle_account_error(account, exc)
        raise HTTPException(_deepseek_status(exc), _deepseek_error_detail(exc)) from exc


def _drop_session(pool, account, session_key) -> None:
    pool.forget(session_key)
    pool.forget_context(session_key)
    account.sessions.forget(session_key)


def _deepseek_status(exc: DeepSeekError) -> int:
    return 401 if exc.biz_code in DEEPSEEK_AUTH_ERROR_CODES else 502


def _deepseek_error_detail(exc: DeepSeekError) -> str:
    if exc.biz_code in DEEPSEEK_AUTH_ERROR_CODES:
        return f"DeepSeek auth error: {exc}"
    return f"DeepSeek error: {exc}"


def _handle_account_error(account: DeepSeekAccount, exc: Exception) -> None:
    code = getattr(exc, "biz_code", None)
    client = getattr(account, "client", None)
    record = getattr(client, "record_error", None)
    if callable(record):
        record(code)
    if code in DEEPSEEK_AUTH_ERROR_CODES:
        account.mark_broken()
        log.error("account #%d auth error %s: %s", account.index, code, exc)
    else:
        log.warning("account #%d error: %s", account.index, exc)


async def _fresh_pow_headers(account, force_fresh: bool = False) -> dict:
    try:
        return await account.pow.make_header(account.client.create_pow_challenge, force_fresh=force_fresh)
    except DeepSeekError as exc:
        _handle_account_error(account, exc)
        raise HTTPException(_deepseek_status(exc), _deepseek_error_detail(exc)) from exc
