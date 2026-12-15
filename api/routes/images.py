"""Image job endpoints (spec 5.3 - 5.6)."""
from __future__ import annotations

import asyncio
import json
import os
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from api import jobs
from api.deps import require_key, request_id_of
from api.validate import validate_create
from api.routes.health import build_health
from api import retention
from wis_common import db, registry
from wis_common.auth import rate_limit_for
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.ids import is_safe_id
from wis_common.timeutil import now_epoch

router = APIRouter()

# This service is reachable only through a Cloudflare tunnel, and the edge --
# not the origin -- cuts a single HTTP request at roughly 100 s with a 524. A
# 120 s synchronous wait therefore never falls back to 202 the way the contract
# promises; it dies at the edge and the caller gets a Cloudflare error page
# instead of a job. Staying under the cap keeps `?wait=true` an optimization
# rather than a trap.
MAX_WAIT_SECONDS = 90


async def _read_body(request: Request) -> dict:
    """Parse JSON or multipart into (body, reference blobs)."""
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    limit = cfg.MAX_BODY_MB * 1024 * 1024

    if ctype == "application/json":
        raw = await request.body()
        if len(raw) > limit:
            raise WisError("payload_too_large", f"request body exceeds the {cfg.MAX_BODY_MB} MB limit")
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            raise WisError("invalid_request", "request body is not valid JSON")
        return {"body": body, "blobs": []}

    if ctype == "multipart/form-data":
        form = await request.form()
        raw = form.get("request")
        if hasattr(raw, "read"):
            raw = (await raw.read()).decode("utf-8", "replace")
        try:
            body = json.loads(raw or "{}")
        except ValueError:
            raise WisError("invalid_request", "the 'request' part is not valid JSON", field="request")
        blobs = []
        for name, value in form.multi_items():
            if name != "reference" or not hasattr(value, "read"):
                continue
            data = await value.read()
            if len(data) > cfg.MAX_REFERENCE_MB * 1024 * 1024:
                raise WisError(
                    "payload_too_large",
                    f"reference image exceeds the {cfg.MAX_REFERENCE_MB} MB limit",
                    field="reference",
                )
            blobs.append({"data": data, "mime": value.content_type})
        return {"body": body, "blobs": blobs}

    raise WisError("unsupported_media_type", "Content-Type must be application/json or multipart/form-data")


@router.post("/v1/images")
async def create_image(request: Request, key: dict = Depends(require_key)):
    rid = request_id_of(request)
    parsed = await _read_body(request)
    body = parsed["body"]
    if not isinstance(body, dict):
        raise WisError("invalid_request", "request body must be a JSON object")

    # Model selection happens before heavy validation so an unknown model fails fast.
    model_id = body.get("model") or cfg.DEFAULT_MODEL
    if not isinstance(model_id, str) or not registry.known(model_id):
        raise WisError("model_not_found", f"unknown model '{model_id}'", field="model")

    normalized = validate_create(body, parsed["blobs"])

    # Health is answered from the database in ~2 ms, so reading it here rather
    # than only at the 503 check below costs nothing and gives model states.
    health, health_status = build_health()
    model_states = {m["id"]: m.get("state", "ready") for m in health.get("models") or []}

    # The client owns model choice; the service overrides only when the request
    # cannot be served as asked, and says so on the job. See registry.substitute
    # for why `warming` is excluded.
    served_by, substitution = registry.substitute(
        model_id,
        needs_references=bool(normalized["reference_images"]),
        states=model_states,
        default_model=cfg.DEFAULT_MODEL,
    )
    if served_by is None:
        raise WisError(
            "invalid_request",
            f"{substitution}, and no available model can serve this request",
            field="model",
        )
    if substitution:
        # Both spellings: `requested_model` for a caller that wants to branch on
        # it, the note for a human reading the job. `model` is always the model
        # that actually ran.
        normalized["requested_model"] = model_id
        model_id = served_by
        normalized.setdefault("service_notes", []).append(substitution)

    limit = registry.reference_limit(model_id)
    if limit is not None and len(normalized["reference_images"]) > limit:
        raise WisError(
            "invalid_request",
            f"model '{model_id}' accepts at most {limit} reference image(s); "
            f"{len(normalized['reference_images'])} were supplied and the extra ones "
            "would be ignored",
            field="reference_images",
        )

    if normalized["background"] == "transparent" and not registry.MODELS[model_id]["transparency"]["supported"]:
        raise WisError(
            "transparent_unsupported",
            f"model '{model_id}' cannot produce transparent output",
            field="background",
        )

    # Idempotency (spec 4.1): header wins over the body field.
    idem_key = (request.headers.get("idempotency-key") or "").strip() or normalized.get("client_request_id")
    if idem_key:
        idem_key = idem_key[:128]
        existing = jobs.find_idempotent(key["key_id"], idem_key)
        if existing is not None:
            return JSONResponse(
                jobs.serialize(existing, include_queue=True),
                status_code=200,
                headers={"X-Request-Id": rid, "Idempotency-Replayed": "true"},
            )

    # Refuse work the service genuinely cannot do right now.
    status = health_status
    if status == 503:
        raise WisError("unavailable", health.get("detail") or "service is not ready", retry_after=20)

    # Rate limit and per-key concurrency (spec 3.4).
    allowed, remaining, reset = db.take_rate_token(key["key_id"], rate_limit_for(key, cfg.RATE_LIMIT_PER_HOUR))
    rl_headers = {
        "X-RateLimit-Limit": str(rate_limit_for(key, cfg.RATE_LIMIT_PER_HOUR)),
        "X-RateLimit-Remaining": str(int(remaining)),
        "X-RateLimit-Reset": str(int(reset)),
    }
    if not allowed:
        raise WisError(
            "rate_limited",
            "job creation rate limit exceeded for this key",
            retry_after=max(1, int(reset - now_epoch())),
            headers=rl_headers,
        )

    try:
        job_id = jobs.create(normalized, key, model_id, idem_key)
    except Exception as exc:  # unique-index race on the idempotency key
        if "jobs_idem_idx" in str(exc) and idem_key:
            existing = jobs.find_idempotent(key["key_id"], idem_key)
            if existing is not None:
                return JSONResponse(
                    jobs.serialize(existing, include_queue=True),
                    status_code=200,
                    headers={"X-Request-Id": rid, "Idempotency-Replayed": "true"},
                )
        raise

    # Optional synchronous mode: an optimization only, never an error path.
    wait = (request.query_params.get("wait") or "").lower() in ("1", "true", "yes")
    if wait:
        deadline = time.monotonic() + MAX_WAIT_SECONDS
        while time.monotonic() < deadline:
            await asyncio.sleep(1.0)
            row = db.connect().execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is not None and row["status"] in jobs.TERMINAL:
                return JSONResponse(jobs.serialize(row), status_code=200, headers=rl_headers)

    row = db.connect().execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    body_out = jobs.serialize(row, include_queue=True)
    body_out.pop("artifacts", None)
    return JSONResponse(body_out, status_code=202, headers=rl_headers)


@router.get("/v1/images/{job_id}")
async def get_image(job_id: str, request: Request, key: dict = Depends(require_key)):
    row = jobs.get_row(job_id, key)
    return jobs.serialize(row, include_queue=True)


@router.delete("/v1/images/{job_id}")
async def cancel_image(job_id: str, request: Request, key: dict = Depends(require_key),
                       purge: bool = False):
    """Cancel a job. With ?purge=true, also delete it, its artifacts and its
    references as soon as it is terminal: a caller that has its files (the
    Batiyao AI Engine, which purges on delivery) need not leave them here for
    the 24 h retention."""
    row = jobs.get_row(job_id, key)
    jobs.cancel(row)
    # Give the worker a moment to observe the flag so the reported state is honest.
    if row["status"] == "running":
        for _ in range(20):
            await asyncio.sleep(0.25)
            row = db.connect().execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row["status"] in jobs.TERMINAL:
                break
    else:
        row = db.connect().execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if purge and row["status"] in jobs.TERMINAL:
        retention.purge_job(db.connect(), job_id)
        return {"id": job_id, "status": row["status"], "purged": True}
    return jobs.serialize(row)


def _parse_range(header: str, size: int):
    """Minimal single-range parser. Returns (start, end) or None."""
    if not header or not header.startswith("bytes="):
        return None
    spec = header[6:].split(",")[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    try:
        if not start_s:
            length = int(end_s)
            if length <= 0:
                return None
            start = max(0, size - length)
            end = size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
    except ValueError:
        return None
    if start > end or start >= size:
        return "unsatisfiable"
    return start, min(end, size - 1)


@router.api_route("/v1/images/{job_id}/artifacts/{artifact_id}", methods=["GET", "HEAD"])
async def download_artifact(job_id: str, artifact_id: str, request: Request, key: dict = Depends(require_key)):
    row = jobs.get_row(job_id, key)
    if not is_safe_id(artifact_id):
        raise WisError("not_found", "artifact not found")
    art = db.connect().execute(
        "SELECT * FROM artifacts WHERE id=? AND job_id=?", (artifact_id, row["id"])
    ).fetchone()
    if art is None:
        raise WisError("not_found", "artifact not found")

    path = art["path"]
    # Defence in depth: the stored path must still live under the artifact root.
    root = os.path.realpath(cfg.ARTIFACT_DIR)
    real = os.path.realpath(path)
    if not real.startswith(root + os.sep) or not os.path.exists(real):
        raise WisError("not_found", "artifact not found")

    size = os.path.getsize(real)
    etag = f'"{art["sha256"]}"'
    headers = {
        "Content-Type": art["content_type"],
        "Content-Disposition": f'attachment; filename="{artifact_id}.png"',
        "ETag": etag,
        "Cache-Control": "private, max-age=3600",
        "Accept-Ranges": "bytes",
    }

    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)

    rng = _parse_range(request.headers.get("range", ""), size)
    if rng == "unsatisfiable":
        return Response(
            status_code=416,
            headers={**headers, "Content-Range": f"bytes */{size}"},
        )

    if request.method == "HEAD":
        return Response(status_code=200, headers={**headers, "Content-Length": str(size)})

    if rng:
        start, end = rng
        length = end - start + 1
        with open(real, "rb") as fh:
            fh.seek(start)
            chunk = fh.read(length)
        return Response(
            chunk,
            status_code=206,
            headers={
                **headers,
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Content-Length": str(length),
            },
        )

    with open(real, "rb") as fh:
        data = fh.read()
    return Response(data, status_code=200, headers={**headers, "Content-Length": str(size)})
