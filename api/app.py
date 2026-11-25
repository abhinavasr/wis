"""WIS v1 API process.

Serves HTTP only. All GPU work happens in the separate worker container, so no
request here can block behind generation.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import callbacks, retention
from api.middleware import (
    AccessLogMiddleware,
    BodyLimitMiddleware,
    IPAllowlistMiddleware,
    RequestIdMiddleware,
)
from api.routes import docs, gpu, health, images, llm, packs as packs_routes, uploads, videos
from wis_common import db
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.ids import request_id as new_request_id

logging.basicConfig(
    level=getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("wis.api")

app = FastAPI(
    title="Wallpaper Image Service",
    version=cfg.VERSION,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# Order matters: the outermost middleware is added last.
app.add_middleware(AccessLogMiddleware)
app.add_middleware(BodyLimitMiddleware)
app.add_middleware(IPAllowlistMiddleware)
app.add_middleware(RequestIdMiddleware)

# CORS stays off unless an origin is explicitly configured (spec 3.2).
if cfg.CORS_ORIGINS.strip():
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in cfg.CORS_ORIGINS.split(",") if o.strip()],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "HEAD"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-Id"],
    )

app.include_router(health.router)
app.include_router(images.router)
app.include_router(packs_routes.router)
app.include_router(uploads.router)
app.include_router(llm.router)
app.include_router(gpu.router)
app.include_router(videos.router)
app.include_router(docs.router)


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", None) or new_request_id()


def _render(exc: WisError, rid: str) -> JSONResponse:
    headers = {"X-Request-Id": rid, **exc.headers}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(exc.body(rid), status_code=exc.status, headers=headers)


@app.exception_handler(WisError)
async def wis_error_handler(request: Request, exc: WisError):
    rid = _rid(request)
    if exc.status >= 500:
        log.error("request_id=%s code=%s %s", rid, exc.code, exc.message)
    return _render(exc, rid)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    first = (exc.errors() or [{}])[0]
    location = ".".join(str(p) for p in first.get("loc", ()) if p not in ("body", "query"))
    return _render(
        WisError("invalid_request", first.get("msg", "invalid request"), field=location or None),
        _rid(request),
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    mapping = {
        401: ("unauthorized", "missing or invalid API key"),
        403: ("forbidden_network", "source address is not permitted"),
        404: ("not_found", "resource not found"),
        405: ("not_found", "resource not found"),
        413: ("payload_too_large", "request body is too large"),
        415: ("unsupported_media_type", "unsupported Content-Type"),
    }
    code, message = mapping.get(exc.status_code, ("internal_error", "request failed"))
    return _render(WisError(code, message), _rid(request))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    rid = _rid(request)
    # The detail stays in the log; the client gets a stable code and no internals.
    log.exception("unhandled error request_id=%s", rid)
    return _render(WisError("internal_error", "an internal error occurred"), rid)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    os.makedirs(cfg.ARTIFACT_DIR, exist_ok=True)
    os.makedirs(cfg.UPLOAD_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(cfg.DB_PATH) or ".", exist_ok=True)
    db.init()
    if not os.path.exists(cfg.API_KEYS_FILE):
        log.error("no API key file at %s: every request will be rejected", cfg.API_KEYS_FILE)
    tasks = [
        asyncio.create_task(retention.run_forever()),
        # Packs finish when their last layer does: the supervisor assembles the
        # package, and the delivery loop then posts the notification.
        asyncio.create_task(packs_routes.supervise_forever()),
        asyncio.create_task(callbacks.run_forever()),
    ]
    log.info("WIS API %s ready on %s:%s", cfg.VERSION, cfg.BIND, cfg.PORT)
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()


app.router.lifespan_context = _lifespan
