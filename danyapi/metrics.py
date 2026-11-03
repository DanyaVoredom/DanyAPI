from __future__ import annotations

import threading
import time
from collections import defaultdict

_lock = threading.Lock()
_requests: dict[tuple[str, str, int], int] = defaultdict(int)
_sums: dict[tuple[str, str], float] = defaultdict(float)
_counts: dict[tuple[str, str], int] = defaultdict(int)

STARTED = time.time()

HELP = {
    "danyapi_http_requests_total": "HTTP requests by method, route and status",
    "danyapi_http_request_duration_seconds": "HTTP request duration by method and route",
    "danyapi_uptime_seconds": "Process uptime in seconds",
}


def observe(method: str, route: str, status: int, seconds: float) -> None:
    key = (method, route)
    with _lock:
        _requests[(method, route, status)] += 1
        _sums[key] += seconds
        _counts[key] += 1


def reset() -> None:
    with _lock:
        _requests.clear()
        _sums.clear()
        _counts.clear()


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render(extra: list[str] | None = None) -> str:
    lines: list[str] = []
    lines.append(f"# HELP danyapi_http_requests_total {HELP['danyapi_http_requests_total']}")
    lines.append("# TYPE danyapi_http_requests_total counter")
    with _lock:
        requests_snapshot = sorted(_requests.items())
        sums_snapshot = sorted(_sums.items())
        counts_snapshot = dict(_counts)
    for (method, route, status), count in requests_snapshot:
        lines.append(f'danyapi_http_requests_total{{method="{_escape(method)}",route="{_escape(route)}",status="{status}"}} {count}')
    lines.append(f"# HELP danyapi_http_request_duration_seconds {HELP['danyapi_http_request_duration_seconds']}")
    lines.append("# TYPE danyapi_http_request_duration_seconds summary")
    for (method, route), total in sums_snapshot:
        labels = f'method="{_escape(method)}",route="{_escape(route)}"'
        lines.append(f"danyapi_http_request_duration_seconds_sum{{{labels}}} {total:.6f}")
        lines.append(f"danyapi_http_request_duration_seconds_count{{{labels}}} {counts_snapshot.get((method, route), 0)}")
    lines.append(f"# HELP danyapi_uptime_seconds {HELP['danyapi_uptime_seconds']}")
    lines.append("# TYPE danyapi_uptime_seconds gauge")
    lines.append(f"danyapi_uptime_seconds {time.time() - STARTED:.3f}")
    if extra:
        lines.extend(extra)
    return "\n".join(lines) + "\n"
