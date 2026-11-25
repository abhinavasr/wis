"""Readiness probes (spec 5.1).

/v1/health answers purely from the database: queue counts and the worker's last
heartbeat. It never calls into the GPU or the worker, so it cannot queue behind
generation work and stays well inside the 500 ms p99 budget.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from api.deps import require_key
from wis_common import db, registry
from wis_common.config import cfg
from wis_common.timeutil import iso_now

router = APIRouter()

# Below this fraction of free VRAM the service reports `degraded`.
LOW_VRAM_FRACTION = 0.12


@router.get("/healthz", include_in_schema=False)
async def liveness():
    """Unauthenticated liveness only. Leaks nothing: no version, no model names."""
    return {"ok": True}


def _model_state(info: dict, stale: bool) -> str:
    """`ready`, `warming` or `unavailable` for one model.

    Workers from before the worker reported `state` sent only the boolean, so
    derive it when it is absent. A stale heartbeat means no model is usable
    whatever the worker last said.
    """
    if stale:
        return "unavailable"
    return info.get("state") or ("ready" if info.get("ready") else "unavailable")


def build_health() -> tuple[dict, int]:
    heartbeat = db.read_heartbeat()
    queue = db.queue_counts()

    state = (heartbeat or {}).get("state") or {}
    stale = heartbeat is None or heartbeat["age"] > cfg.HEARTBEAT_STALE_SECONDS

    worker_models = state.get("models") or {}
    models = []
    for mid in registry.MODELS:
        if mid not in worker_models and mid != cfg.DEFAULT_MODEL:
            continue
        info = worker_models.get(mid, {})
        # `state` distinguishes "starting up" from "not installed"; a client
        # deciding whether to wait or to fall back to another model needs those
        # apart. Workers from before this field reported only the boolean, so
        # fall back to deriving it. A stale heartbeat makes every model
        # unusable regardless of what the worker last said.
        model_state = _model_state(info, stale)
        entry = {
                "id": mid,
                # `ready` means a job can be served: the weights are on disk and
                # the worker is alive. Models are loaded on demand and released
                # when idle, so `loaded` reports what is resident right now --
                # an additive field, since a cold model is not an outage.
                "ready": model_state == "ready",
                "state": model_state,
                "loaded": bool(info.get("loaded")),
                "capabilities": registry.MODELS[mid]["capabilities"],
            }
        # Per-model request limits, for the models that declare them (added with
        # wan2.2-s2v, whose max seconds a caller must know before it submits).
        if registry.MODELS[mid].get("limits"):
            entry["media"] = registry.MODELS[mid].get("media", "image")
            entry["limits"] = registry.MODELS[mid]["limits"]
        models.append(entry)

    gpu = state.get("gpu") or {"available": False}

    body = {
        "status": "ok",
        "version": cfg.VERSION,
        "uptime_seconds": int(state.get("uptime_seconds") or 0),
        "models": models,
        "default_model": cfg.DEFAULT_MODEL,
        "queue": queue,
        "gpu": gpu,
        "limits": {
            "max_width": cfg.MAX_WIDTH,
            "max_height": cfg.MAX_HEIGHT,
            "max_pixels": cfg.MAX_PIXELS,
            "max_reference_images": cfg.MAX_REFERENCE_IMAGES,
            "max_job_seconds": cfg.MAX_JOB_SECONDS,
        },
        "checked_at": iso_now(),
        # Cheap top-level gate: true while any model is expected to become
        # ready on its own. `status` stays "ok" when the default model can
        # serve, because the service genuinely can -- this says only that the
        # model list is still filling in.
        "warming": any(m["state"] == "warming" for m in models),
    }

    default_ready = any(m["id"] == cfg.DEFAULT_MODEL and m["ready"] for m in models)

    # --- unavailable: cannot serve jobs at all ---
    if stale:
        body["status"] = "unavailable"
        body["detail"] = "generation worker is not reporting; jobs cannot be started"
        return body, 503
    if not gpu.get("available"):
        body["status"] = "unavailable"
        body["detail"] = "no usable GPU is visible to the worker"
        return body, 503
    if not default_ready:
        body["status"] = "unavailable"
        body["detail"] = (
            f"default model '{cfg.DEFAULT_MODEL}' is downloading and is not yet usable"
            if state.get("loading")
            else f"weights for the default model '{cfg.DEFAULT_MODEL}' are not present on this host"
        )
        return body, 503

    # A model that is merely idle-unloaded is still ready: the first job pays a
    # warm-up of roughly 20-40s. That is reported, not treated as an outage.
    if not any(m["id"] == cfg.DEFAULT_MODEL and m["loaded"] for m in models):
        body["warm_start"] = True

    # --- degraded: will accept jobs, but impaired ---
    details = []
    if queue["queued"] >= max(1, int(cfg.QUEUE_CAPACITY * 0.8)):
        details.append("queue is nearly full")
    # A secondary model that was never installed is not an impairment, so it
    # does not make the service `degraded` -- that would leave the consumer
    # showing a permanent warning for a model it never asks for.
    total = gpu.get("vram_total_mb") or 0
    free = gpu.get("vram_free_mb") or 0
    if total and free / total < LOW_VRAM_FRACTION:
        details.append("GPU memory is low")
    if details:
        body["status"] = "degraded"
        body["detail"] = "; ".join(details)

    return body, 200


@router.get("/v1/health")
async def health(request: Request, key: dict = Depends(require_key)):
    body, status = build_health()
    return JSONResponse(body, status_code=status)


@router.get("/v1/models")
async def models(request: Request, key: dict = Depends(require_key)):
    heartbeat = db.read_heartbeat()
    state = (heartbeat or {}).get("state") or {}
    stale = heartbeat is None or heartbeat["age"] > cfg.HEARTBEAT_STALE_SECONDS
    worker_models = state.get("models") or {}
    return {
        "models": [
            registry.describe(
                mid,
                ready=_model_state(worker_models.get(mid, {}), stale) == "ready",
                state=_model_state(worker_models.get(mid, {}), stale),
            )
            for mid in registry.MODELS
        ]
    }
