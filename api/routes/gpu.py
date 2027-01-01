"""GPU leases: a turn on the card for work that runs OUTSIDE this service.

Added 2026-11-21 for Story Studio's speech and music engines. They share the
card with WIS but are not WIS jobs, so they used to wait until WIS was
completely idle with enough VRAM free. Under a steady stream of picture jobs
that never happens: the worker keeps its image model resident between jobs and
the queue is never empty, so 79 speech clips waited 40 minutes without starting.

A lease is the same mechanism LLM calls already use (`kind: llm`): a job in the
ONE queue, ordered against images and videos, and when it reaches `running` the
worker's heartbeat drops its own models and releases ComfyUI. The caller then
has the card, does its work, and DELETEs the lease. `lease_until` bounds a lease
whose holder crashed; the worker heartbeat ends it after that.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from api import jobs
from api.deps import require_key
from api.routes.llm import _acquire_slot
from wis_common import db
from wis_common.errors import WisError
from wis_common.timeutil import now_epoch

router = APIRouter()

MAX_HOLD_SECONDS = 4 * 3600
DEFAULT_HOLD_SECONDS = 900
# A granted lease holds only this long until its caller confirms it with /renew.
# A caller that went away while waiting (a restart) never confirms, so its lease
# frees the card within GRACE instead of idling it for the whole hold: on
# 2026-11-21 such an orphan held the card for 8 minutes, and request
# .is_disconnected() had not noticed the caller was gone.
GRACE_SECONDS = 45


@router.post("/v1/gpu/lease")
async def take_lease(request: Request, key: dict = Depends(require_key)):
    """Wait for a turn on the card (up to ~15 min), then hold it until released."""
    try:
        body = await request.json()
    except Exception:                                          # noqa: BLE001
        body = {}
    body = body if isinstance(body, dict) else {}
    try:
        hold = int(body.get("hold_seconds") or DEFAULT_HOLD_SECONDS)
    except (TypeError, ValueError):
        raise WisError("invalid_request", "hold_seconds must be a number", field="hold_seconds")
    hold = max(30, min(MAX_HOLD_SECONDS, hold))
    label = str(body.get("label") or "external")[:60]
    # reserve (2027-01-01, for Batiyao's person swap): hold the card across several steps.
    # While it runs only this key's jobs and GPU turns get the card, and it queues ahead of
    # normal work (it never stops a job already running). Only keys marked can_reserve.
    reserve = body.get("reserve") is True
    if reserve and not key.get("can_reserve"):
        raise WisError("invalid_request", "this key cannot reserve the GPU", field="reserve")
    job_id = jobs.create(
        {"kind": "llm", "task": f"gpu_lease:{label}", "prompt": f"gpu lease ({label})",
         "width": 0, "height": 0, "n": 1, "priority": "normal", "priority_rank": 1,
         "reference_images": [], "references_withheld": 0, "gpu_lease": True,
         "reserve": reserve},
        key, "gpu-lease", None)
    if reserve:
        db.connect().execute("UPDATE jobs SET priority=0 WHERE id=?", (job_id,))
    if not await _acquire_slot(job_id, request):
        db.connect().execute(
            "UPDATE jobs SET status='failed', progress=100, finished_at=?, message=? "
            "WHERE id=?", (now_epoch(), "no GPU turn yet; the caller will ask again", job_id))
        raise WisError("busy", "the GPU queue did not reach this lease in time; ask again",
                       retry_after=5)
    if await request.is_disconnected():
        # The caller gave up (or restarted) while waiting. Holding the card for
        # nobody would idle the GPU for the whole hold time.
        db.connect().execute(
            "UPDATE jobs SET status='succeeded', progress=100, finished_at=?, "
            "message='GPU lease returned: the caller had gone' WHERE id=?",
            (now_epoch(), job_id))
        raise WisError("busy", "the caller disconnected before its GPU turn", retry_after=1)
    db.connect().execute("UPDATE jobs SET lease_until=?, message=? WHERE id=?",
                         (now_epoch() + min(hold, GRACE_SECONDS), f"GPU lent to {label}",
                          job_id))
    return {"lease_id": job_id, "hold_seconds": hold, "confirm_within_seconds": GRACE_SECONDS}


@router.post("/v1/gpu/lease/{lease_id}/renew")
async def renew_lease(lease_id: str, request: Request, key: dict = Depends(require_key)):
    """Confirm a fresh lease, or extend a held one: it now ends hold_seconds from now."""
    try:
        body = await request.json()
    except Exception:                                          # noqa: BLE001
        body = {}
    body = body if isinstance(body, dict) else {}
    try:
        hold = int(body.get("hold_seconds") or DEFAULT_HOLD_SECONDS)
    except (TypeError, ValueError):
        raise WisError("invalid_request", "hold_seconds must be a number", field="hold_seconds")
    hold = max(30, min(MAX_HOLD_SECONDS, hold))
    conn = db.connect()
    row = conn.execute("SELECT key_id, status, request_json FROM jobs WHERE id=?",
                       (lease_id,)).fetchone()
    if row is None or row["key_id"] != key["key_id"] or \
            not (db.jloads(row["request_json"], {}) or {}).get("gpu_lease"):
        raise WisError("not_found", "no such lease")
    if row["status"] != "running":
        raise WisError("not_found", "this lease has ended; take a new one")
    conn.execute("UPDATE jobs SET lease_until=? WHERE id=?", (now_epoch() + hold, lease_id))
    return {"lease_id": lease_id, "hold_seconds": hold}


@router.delete("/v1/gpu/lease/{lease_id}")
async def end_lease(lease_id: str, key: dict = Depends(require_key)):
    conn = db.connect()
    row = conn.execute("SELECT key_id, status, request_json FROM jobs WHERE id=?",
                       (lease_id,)).fetchone()
    if row is None or row["key_id"] != key["key_id"] or \
            not (db.jloads(row["request_json"], {}) or {}).get("gpu_lease"):
        raise WisError("not_found", "no such lease")
    if row["status"] == "running":
        conn.execute("UPDATE jobs SET status='succeeded', progress=100, finished_at=?, "
                     "message='GPU lease returned' WHERE id=?", (now_epoch(), lease_id))
    return {"lease_id": lease_id, "released": True}
