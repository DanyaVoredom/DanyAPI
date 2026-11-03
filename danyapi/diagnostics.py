from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

from .request_context import get_request_id

MAX_ERRORS = 100
MESSAGE_LIMIT = 500
_HANDLER_NAME = "danyapi-error-ring"
_error_ring: deque[dict[str, Any]] = deque(maxlen=MAX_ERRORS)


class ErrorRingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.name = _HANDLER_NAME

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            message = f"{record.msg!r} {record.args!r}"
        _error_ring.append(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
                "level": record.levelname,
                "logger": record.name,
                "message": message[:MESSAGE_LIMIT],
                "request_id": get_request_id(),
            }
        )


def install(logger: logging.Logger | None = None) -> None:
    root = logger or logging.getLogger()
    if any(getattr(handler, "name", None) == _HANDLER_NAME for handler in root.handlers):
        return
    root.addHandler(ErrorRingHandler())


def recent(limit: int = 20) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    return list(_error_ring)[-limit:]


def clear() -> None:
    _error_ring.clear()
