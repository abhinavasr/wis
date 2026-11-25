"""Pack endpoints (spec 10).

One request describing every layer; one package back. The prompts inside it are
authored by the client and are used verbatim -- this service executes a
specification, it does not write one.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, JSONResponse

from api import callbacks, packs
from api.deps import require_key, request_id_of
from api.routes.health import build_health
from api.validate_packs import validate_pack
from wis_common import db, registry
from wis_common.auth import rate_limit_for
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.timeutil import now_epoch

log = logging.getLogger("wis.routes.packs")

router = APIRouter()

SUPERVISE_INTERVAL_SECONDS = 2.0


@router.post("/v1/packs")
async def create_pack(request: Request, key: dict = Depends(require_key)):
    rid = request_id_of(request)

    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype != "application/json":
        raise WisError("unsupported_media_type", "Content-Type must be application/json")
    raw = await request.body()
    if len(raw) > cfg.MAX_BODY_MB * 1024 * 1024:
        raise WisError("payload_too_large", f"request body exceeds the {cfg.MAX_BODY_MB} MB limit")
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        raise WisError("invalid_request", "request body is not valid JSON")
    if not isinstance(body, dict):
        raise WisError("invalid_request", "request body must be a JSON object")

    model_id = body.get("model") or cfg.DEFAULT_MODEL
    if not isinstance(model_id, str) or not registry.known(model_id):
        raise WisError("model_not_found", f"unknown model '{model_id}'", field="model")

    spec = validate_pack(body)
    spec["callback_url"] = callbacks.validate_callback_url(spec.get("callback_url"))

    if not registry.MODELS[model_id]["transparency"]["supported"]:
        for index, layer in enumerate(spec["layers"]):
            if layer["background"] == "transparent":
                raise WisError(
                    "transparent_unsupported",
                    f"model '{model_id}' cannot produce transparent output",
                    field=f"layers[{index}].background",
                )

    # Idempotency: the header wins, then `pack_id`. A repeat returns the
    # original pack rather than generating it a second time.
    idem_key = (request.headers.get("idempotency-key") or "").strip() or spec.get("pack_id")
    if idem_key:
        idem_key = idem_key[:128]
        existing = packs.find_idempotent(key["key_id"], idem_key)
        if existing is not None:
            return JSONResponse(
                packs.serialize(existing),
                status_code=200,
                headers={"X-Request-Id": rid, "Idempotency-Replayed": "true"},
            )

    health, status = build_health()
    if status == 503:
        raise WisError("unavailable", health.get("detail") or "service is not ready", retry_after=20)

    count = len(spec["layers"])
    counts = db.queue_counts()
    if counts["queued"] + count > cfg.QUEUE_CAPACITY:
        raise WisError("queue_full", "the job queue cannot take this pack right now", retry_after=15)

    # A pack takes one rate-limit token per layer, all or nothing: it is either
    # admitted whole or refused whole, never half-created.
    allowed, remaining, reset = db.take_rate_token(key["key_id"], rate_limit_for(key, cfg.RATE_LIMIT_PER_HOUR), count)
    rl_headers = {
        "X-RateLimit-Limit": str(rate_limit_for(key, cfg.RATE_LIMIT_PER_HOUR)),
        "X-RateLimit-Remaining": str(int(remaining)),
        "X-RateLimit-Reset": str(int(reset)),
    }
    if not allowed:
        raise WisError(
            "rate_limited",
            f"this pack needs {count} of the key's hourly job allowance",
            retry_after=max(1, int(reset - now_epoch())),
            headers=rl_headers,
        )

    try:
        pack_job_id = packs.create(spec, key, model_id, idem_key)
    except Exception as exc:  # unique-index race on the idempotency key
        if "packs_idem_idx" in str(exc) and idem_key:
            existing = packs.find_idempotent(key["key_id"], idem_key)
            if existing is not None:
                return JSONResponse(
                    packs.serialize(existing),
                    status_code=200,
                    headers={"X-Request-Id": rid, "Idempotency-Replayed": "true"},
                )
        raise

    row = db.connect().execute("SELECT * FROM packs WHERE id=?", (pack_job_id,)).fetchone()
    return JSONResponse(packs.serialize(row), status_code=202, headers=rl_headers)


@router.get("/v1/packs/{pack_job_id}")
async def get_pack(pack_job_id: str, request: Request, key: dict = Depends(require_key)):
    """The poll fallback. Required, not optional: a lost webhook must never
    strand a pack, so this always reports the same status the callback carries."""
    row = packs.get_row(pack_job_id, key)
    if row["status"] in ("queued", "running"):
        # Finalize inline so a poll never lags the work by a supervisor tick.
        try:
            if packs.finalize(row):
                row = packs.get_row(pack_job_id, key)
        except Exception:
            log.exception("pack %s: inline finalize failed", pack_job_id)
    return packs.serialize(row)


@router.delete("/v1/packs/{pack_job_id}")
async def cancel_pack(pack_job_id: str, request: Request, key: dict = Depends(require_key)):
    row = packs.get_row(pack_job_id, key)
    packs.cancel(row)
    for _ in range(20):
        await asyncio.sleep(0.25)
        row = packs.get_row(pack_job_id, key)
        if all(v["status"] not in ("queued", "running") for v in packs.layer_views(pack_job_id)):
            break
    return packs.serialize(row)


@router.api_route("/v1/packs/{pack_job_id}/package", methods=["GET", "HEAD"])
async def download_package(pack_job_id: str, request: Request, key: dict = Depends(require_key)):
    row = packs.get_row(pack_job_id, key)
    if row["status"] in ("queued", "running"):
        raise WisError(
            "not_found",
            "the pack has not finished; poll GET /v1/packs/{id} until it is terminal",
        )
    if not row["package_path"]:
        raise WisError("not_found", "this pack produced no package")

    root = os.path.realpath(cfg.ARTIFACT_DIR)
    real = os.path.realpath(row["package_path"])
    if not real.startswith(root + os.sep) or not os.path.exists(real):
        raise WisError("not_found", "this pack's package is no longer available")

    etag = f'"{row["package_sha256"]}"'
    headers = {
        "ETag": etag,
        "Cache-Control": "private, max-age=3600",
        "Accept-Ranges": "bytes",
        "X-Pack-Status": row["status"],
    }
    if request.headers.get("if-none-match") == etag:
        from fastapi.responses import Response

        return Response(status_code=304, headers=headers)

    name = (row["pack_id"] or row["id"]).replace('"', "") + ".zip"
    return FileResponse(
        real,
        media_type="application/zip",
        filename=name,
        headers=headers,
    )


async def supervise_forever() -> None:
    """Finalize finished packs: build the package, then let the callback fire."""
    while True:
        try:
            await asyncio.to_thread(packs.supervise_once)
        except Exception:
            log.exception("pack supervisor failed")
        await asyncio.sleep(SUPERVISE_INTERVAL_SECONDS)
