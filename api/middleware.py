"""Cross-cutting request handling: request ids, IP allowlist, body caps.

Deliberately implemented as raw ASGI-level middleware so the body cap applies
before FastAPI buffers anything into memory (spec 3.3).
"""
from __future__ import annotations

import ipaddress
import json
import logging

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.ids import request_id as new_request_id

log = logging.getLogger("wis.api")

_SAFE_REQUEST_ID = 200


def _error_response(exc: WisError, request_id: str) -> JSONResponse:
    headers = {"X-Request-Id": request_id, **exc.headers}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(exc.body(request_id), status_code=exc.status, headers=headers)


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Echo the client's X-Request-Id when present, otherwise mint one."""

    async def dispatch(self, request, call_next):
        incoming = (request.headers.get("x-request-id") or "").strip()
        rid = incoming[:_SAFE_REQUEST_ID] if incoming else new_request_id()
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        return response


class IPAllowlistMiddleware(BaseHTTPMiddleware):
    """Optional CIDR allowlist (spec 3.2). Empty config allows everything."""

    def __init__(self, app):
        super().__init__(app)
        self.networks = cfg.allowed_networks()

    async def dispatch(self, request, call_next):
        if self.networks and request.url.path != "/healthz":
            client = request.client.host if request.client else None
            # Behind the tunnel/proxy the real client is in X-Forwarded-For.
            forwarded = request.headers.get("x-forwarded-for")
            if forwarded:
                client = forwarded.split(",")[0].strip()
            allowed = False
            if client:
                try:
                    addr = ipaddress.ip_address(client)
                    allowed = any(addr in net for net in self.networks)
                except ValueError:
                    allowed = False
            if not allowed:
                rid = getattr(request.state, "request_id", new_request_id())
                return _error_response(
                    WisError("forbidden_network", "source address is not permitted"), rid
                )
        return await call_next(request)


class BodyLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized bodies on the declared length, before buffering."""

    async def dispatch(self, request, call_next):
        limit = cfg.MAX_BODY_MB * 1024 * 1024
        declared = request.headers.get("content-length")
        if declared:
            try:
                if int(declared) > limit:
                    rid = getattr(request.state, "request_id", new_request_id())
                    return _error_response(
                        WisError(
                            "payload_too_large",
                            f"request body exceeds the {cfg.MAX_BODY_MB} MB limit",
                        ),
                        rid,
                    )
            except ValueError:
                pass
        return await call_next(request)


class AccessLogMiddleware(BaseHTTPMiddleware):
    """Structured access log. Never records the Authorization header."""

    async def dispatch(self, request, call_next):
        import time

        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        log.info(
            json.dumps(
                {
                    "event": "request",
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round(elapsed_ms, 1),
                    "request_id": getattr(request.state, "request_id", None),
                    "key": getattr(request.state, "key_label", None),
                }
            )
        )
        return response
