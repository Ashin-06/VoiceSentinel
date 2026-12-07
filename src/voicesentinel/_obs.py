"""Structured JSON access logs, X-Request-ID, and a Prometheus text /metrics endpoint (stdlib only)."""

import json
import logging
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence

from fastapi import FastAPI, Request, Response
from fastapi.params import Depends
from fastapi.responses import PlainTextResponse

log = logging.getLogger("voicesentinel.access")
if not logging.getLogger().handlers and not log.handlers:  # no app logging config: still emit access lines
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
_SAFE_RID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def install_observability(app: FastAPI, dependencies: Sequence[Depends]) -> None:
    """Log one JSON line per request and serve auth-protected counters at GET /metrics."""
    lock = threading.Lock()
    counts: defaultdict[tuple[str, str, int], int] = defaultdict(int)
    seconds: defaultdict[tuple[str, str], float] = defaultdict(float)

    @app.middleware("http")
    async def _observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        rid = request.headers.get("x-request-id", "")
        rid = rid if _SAFE_RID.fullmatch(rid) else uuid.uuid4().hex
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            dur = time.perf_counter() - start
            # Route template, not raw path, keeps label cardinality bounded.
            path = getattr(request.scope.get("route"), "path", "unmatched")
            with lock:
                counts[(request.method, path, status)] += 1
                seconds[(request.method, path)] += dur
            log.info(json.dumps({"request_id": rid, "method": request.method, "path": path,
                                 "status": status, "duration_ms": round(dur * 1000, 2)}))

    def metrics() -> PlainTextResponse:
        with lock:
            c, s = dict(counts), dict(seconds)
        lines = ["# TYPE voicesentinel_http_requests_total counter"]
        lines += [f'voicesentinel_http_requests_total{{method="{m}",path="{p}",status="{st}"}} {n}'
                  for (m, p, st), n in sorted(c.items())]
        lines.append("# TYPE voicesentinel_http_request_duration_seconds_total counter")
        lines += [f'voicesentinel_http_request_duration_seconds_total{{method="{m}",path="{p}"}} {v:.6f}'
                  for (m, p), v in sorted(s.items())]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    app.add_api_route("/metrics", metrics, methods=["GET"], dependencies=list(dependencies),
                      response_class=PlainTextResponse)

