"""Worker process: claims jobs, runs them on the GPU, writes results.

Runs in its own container. It never serves HTTP, and the API never calls into
it, so a long generation cannot delay a health check.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import signal
import sys
import threading
import time

import numpy as np
from PIL import Image

from wis_common import alpha as alpha_metrics
from wis_common import db
from wis_common.config import cfg
from wis_common.ids import artifact_id as new_artifact_id
from wis_common.timeutil import now_epoch
from worker import gpu
from worker.models import manager
from worker.pipeline import AlphaUnmet, Cancelled, DegenerateOutput, JobTimeout, run_job

logging.basicConfig(
    level=getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stdout,
)
# httpx logs every request at INFO. The worker now makes them on a timer -- the
# ComfyUI readiness probe behind the status publisher -- so at INFO the real log
# disappears under a steady drip of identical 200s. Warnings still come through,
# which is the part that would matter.
logging.getLogger("httpx").setLevel(logging.WARNING)

log = logging.getLogger("wis.worker")

POLL_INTERVAL = 1.0
HEARTBEAT_INTERVAL = 5.0
STARTED_AT = time.time()

_stop = threading.Event()


def _handle_signal(signum, _frame):
    log.info("received signal %s; finishing the current job then exiting", signum)
    _stop.set()


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


# --------------------------------------------------------------------------
# Heartbeat
# --------------------------------------------------------------------------
def heartbeat_loop() -> None:
    while not _stop.is_set():
        try:
            # One tenant on the card at a time, sequenced by the ONE queue.
            # An LLM call is a queued job like an image or a video, so it only
            # reaches `running` when the queue says it is its turn -- at which
            # point the card is genuinely idle and the only thing left to do is
            # drop what this process is still holding.
            #
            # This replaces a separate lease table. That table existed because
            # LLM work went around the queue, and it then needed a preemption
            # guard (do not evict under a running job), a busy error and this
            # same eviction. Being next in line makes all three unnecessary: an
            # image job in flight simply keeps the slot until it finishes.
            # A GPU lease whose holder never returned it (crashed, restarted) ends at
            # lease_until, so a lost DELETE cannot hold the queue forever.
            db.connect().execute(
                "UPDATE jobs SET status='succeeded', progress=100, finished_at=?, "
                "message='GPU lease expired' WHERE status='running' "
                "AND json_extract(request_json, '$.gpu_lease') = 1 "
                "AND lease_until IS NOT NULL AND lease_until < ?",
                (time.time(), time.time()))
            # A lease still queued long after the API stopped waiting for it (its
            # wait is ~15 min) lost its caller to an API restart; drop it so it
            # cannot hold the worker back via the lease-ahead rule.
            db.connect().execute(
                "UPDATE jobs SET status='failed', progress=100, finished_at=?, "
                "message='GPU lease abandoned while queued' WHERE status='queued' "
                "AND json_extract(request_json, '$.gpu_lease') = 1 AND created_at < ?",
                (time.time(), time.time() - 960))
            if "llm" in db.running_job_kinds():
                if manager.anything_resident():
                    manager.unload_all("an LLM job holds the queue slot")
                # ComfyUI is a separate tenant that unload_all does not touch;
                # it held 22.3 GiB while the worker reported nothing loaded.
                gpu.release_comfy("an LLM job holds the queue slot")
        except Exception:
            log.exception("gpu lease check failed")
        try:
            db.write_heartbeat(
                {
                    "uptime_seconds": int(time.time() - STARTED_AT),
                    "models": manager.state(),
                    "gpu": manager.gpu_state(),
                    "loading": manager.loading,
                },
                STARTED_AT,
            )
        except Exception:
            log.exception("heartbeat failed")
        _stop.wait(HEARTBEAT_INTERVAL)


# --------------------------------------------------------------------------
# Job claiming
# --------------------------------------------------------------------------
# Group by model (2026-11-26): Story Studio queues two candidates per shot, one FLUX.2 klein
# and one Qwen-Image, so the queue alternated models and the card swapped weights between
# almost every picture (11 shots took ~10 min for ~4-5 min of drawing). Among queued jobs of
# the head job's priority, one for the model the last job used goes first -- unless the head
# has waited GROUP_MAX_WAIT_S, so nothing is passed over for long.
GROUP_MAX_WAIT_S = float(os.environ.get("WIS_GROUP_MAX_WAIT_S", "240"))
_last_model: dict = {"id": None}


def claim_job():
    """Atomically take the highest-priority queued job this worker may run."""
    conn = db.connect()
    conn.execute("BEGIN IMMEDIATE")
    try:
        # A running reservation (2027-01-01): the card is held for one key across several
        # steps, so only that key's queued jobs are taken, and the reservation itself does
        # not count as the running job.
        res = conn.execute(
            "SELECT key_id FROM jobs WHERE status='running' "
            "  AND json_extract(request_json, '$.reserve') = 1 LIMIT 1").fetchone()
        running = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE status='running' "
            "  AND COALESCE(json_extract(request_json, '$.reserve'), 0) <> 1"
        ).fetchone()["n"]
        if running >= cfg.MAX_CONCURRENT_JOBS:
            conn.execute("COMMIT")
            return None
        if res is not None:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status='queued' AND key_id=? "
                "  AND COALESCE(json_extract(request_json, '$.kind'), '') <> 'llm' "
                "ORDER BY priority ASC, created_at ASC LIMIT 1", (res["key_id"],)).fetchone()
            if row is None:
                conn.execute("COMMIT")
                return None
            now = now_epoch()
            conn.execute(
                "UPDATE jobs SET status='running', started_at=?, progress=1, "
                "lease_until=? WHERE id=?",
                (now, now + _job_budget(db.jloads(row["request_json"], {})), row["id"]),
            )
            conn.execute("COMMIT")
            _last_model["id"] = row["model"]
            return conn.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()

        # `llm` jobs are claimed by the API, which owns the Ollama call; the
        # row exists so the work is ordered and visible in the same queue. The
        # worker must not take one -- it would hand it to run_job, which is
        # image-shaped and died on `KeyError: 'background'` the first time this
        # was missing.
        row = conn.execute(
            "SELECT * FROM jobs WHERE status='queued' "
            "  AND COALESCE(json_extract(request_json, '$.kind'), '') <> 'llm' "
            "ORDER BY priority ASC, created_at ASC LIMIT 1"
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        # A GPU lease queued ahead of this job gets its turn first. Without this the
        # worker re-claims within a second of finishing and a lease only wins the gap
        # by racing the API's poll (added with /v1/gpu/lease, 2026-11-21).
        lease_ahead = conn.execute(
            "SELECT 1 FROM jobs WHERE status='queued' "
            "  AND json_extract(request_json, '$.gpu_lease') = 1 "
            "  AND (priority < ? OR (priority = ? AND created_at < ?)) LIMIT 1",
            (row["priority"], row["priority"], row["created_at"]),
        ).fetchone()
        if lease_ahead:
            conn.execute("COMMIT")
            return None

        warm = _last_model["id"]
        if warm and row["model"] != warm and \
                now_epoch() - float(row["created_at"] or 0) < GROUP_MAX_WAIT_S:
            same = conn.execute(
                "SELECT * FROM jobs WHERE status='queued' AND model=? AND priority=? "
                "  AND COALESCE(json_extract(request_json, '$.kind'), '') <> 'llm' "
                "ORDER BY created_at ASC LIMIT 1",
                (warm, row["priority"]),
            ).fetchone()
            if same is not None:
                log.info("grouping by model: %s (%s, already loaded) before %s (%s)",
                         same["id"], warm, row["id"], row["model"])
                row = same

        # Per-key concurrency (spec 3.4): leave the job queued if this key is busy.
        busy = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE key_id=? AND status='running'",
            (row["key_id"],),
        ).fetchone()["n"]
        if busy >= cfg.MAX_CONCURRENT_PER_KEY:
            conn.execute("COMMIT")
            return None

        now = now_epoch()
        conn.execute(
            "UPDATE jobs SET status='running', started_at=?, progress=1, "
            "lease_until=? WHERE id=?",
            (now, now + _job_budget(db.jloads(row["request_json"], {})), row["id"]),
        )
        conn.execute("COMMIT")
        _last_model["id"] = row["model"]
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return conn.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()


def is_cancelled(job_id: str) -> bool:
    row = db.connect().execute("SELECT cancel_requested FROM jobs WHERE id=?", (job_id,)).fetchone()
    return row is not None and bool(row["cancel_requested"])


class Yielded(Exception):
    """Raised to stand down for higher-priority work. The job is requeued."""


# How often a running job checks whether it should stand down, and how many
# times one job may do so before it finishes regardless. The cap stops a steady
# trickle of higher-priority work from starving a batch job forever.
YIELD_CHECK_SECONDS = 5.0
MAX_YIELDS = 3


def higher_priority_waiting(rank: int) -> bool:
    """Is something strictly more urgent than this job sitting in the queue?

    Concurrency here is 1, so a running job owns the card outright. At ~180 s a
    layer, a background experiment can head-of-line block a product's daily
    publish for long enough that its client gives up -- which is exactly what
    happened on 2026-09-03. Priority ordering alone only decides what starts
    *next*, never what is already running, so a long job that outranks nothing
    still blocks everything behind it. Standing down is what makes the class
    boundary mean something once work is already on the GPU.

    Strict inequality matters: two jobs of the same class never displace each
    other, so ordinary traffic keeps its plain FIFO behaviour.
    """
    # A queued GPU lease never makes a running job stand down (a reservation queues at
    # rank 0 but waits for the running job, 2027-01-01).
    row = db.connect().execute(
        "SELECT 1 FROM jobs WHERE status='queued' AND priority < ? "
        "  AND COALESCE(json_extract(request_json, '$.gpu_lease'), 0) <> 1 LIMIT 1", (rank,)
    ).fetchone()
    return row is not None


def requeue_yielded(job_id: str) -> None:
    """Put a stood-down job back on the queue without losing it.

    Deliberately not routed through `finish`: the job is not terminal, and its
    reference images must survive for the re-run.
    """
    db.connect().execute(
        "UPDATE jobs SET status='queued', started_at=NULL, progress=0, "
        "yield_count=yield_count+1, "
        "message='stood down for higher-priority work; requeued' WHERE id=?",
        (job_id,),
    )


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def save_artifact(job_id: str, index: int, rgba: np.ndarray, alpha_report: dict) -> dict:
    directory = os.path.join(cfg.ARTIFACT_DIR, "jobs", job_id)
    os.makedirs(directory, exist_ok=True)
    art_id = new_artifact_id()
    path = os.path.join(directory, f"{art_id}.png")

    has_alpha = bool(alpha_report.get("strategy") != "none")
    image = Image.fromarray(rgba, "RGBA")
    if not has_alpha:
        # An opaque request returns an 8-bit RGB PNG with no alpha channel at all.
        image = image.convert("RGB")
    image.save(path, format="PNG", optimize=True)

    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    size = os.path.getsize(path)

    db.connect().execute(
        "INSERT INTO artifacts(id, job_id, idx, path, content_type, width, height, bytes, "
        " has_alpha, sha256, alpha_json, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            art_id, job_id, index, path, "image/png",
            int(rgba.shape[1]), int(rgba.shape[0]), size,
            1 if has_alpha else 0, digest, db.jdumps(alpha_report), now_epoch(),
        ),
    )
    return {"id": art_id, "bytes": size}


def save_video_artifact(job_id: str, result: dict) -> dict:
    """Store the clip exactly where an image artifact would go, so the download
    endpoint, the retention sweep and the pack packager need no special case."""
    directory = os.path.join(cfg.ARTIFACT_DIR, "jobs", job_id)
    os.makedirs(directory, exist_ok=True)
    art_id = new_artifact_id()
    suffix = os.path.splitext(result.get("filename") or "")[1] or ".mp4"
    path = os.path.join(directory, f"{art_id}{suffix}")
    with open(path, "wb") as fh:
        fh.write(result["video"])
    digest = hashlib.sha256(result["video"]).hexdigest()
    size = os.path.getsize(path)
    db.connect().execute(
        "INSERT INTO artifacts(id, job_id, idx, path, content_type, width, height, bytes, "
        " has_alpha, sha256, alpha_json, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (art_id, job_id, 0, path, result["content_type"],
         int(result["width"]), int(result["height"]), size, 0, digest,
         db.jdumps({"strategy": "none"}), now_epoch()),
    )
    return {"id": art_id, "bytes": size}


def run_video(job_id: str, request: dict, progress) -> None:
    from worker.video import run_video_job

    result = run_video_job(request, progress)
    save_video_artifact(job_id, result)

    notes = []
    if result.get("references_applied"):
        # Said on the job, because the reference fields on a video row are
        # constant zeros (see spec 8b) and cannot answer this. A caller whose
        # references were silently dropped would otherwise learn it only by
        # looking at the clip.
        notes.append(f"{result['references_applied']} reference image(s) applied")
    if result.get("driving_audio_seconds"):
        # wan2.2-s2v: the clip is driven by (and carries) the audio, so say how
        # much of it was used rather than the generic reference count.
        notes.append(f"lip-synced to {result['driving_audio_seconds']:g} s of the driving "
                     f"audio ({result['length']} frames at {result['fps']:g} fps); the MP4's "
                     "soundtrack is that audio")
    elif result.get("audio_references_applied"):
        notes.append(f"{result['audio_references_applied']} reference audio clip(s) applied")
    if result["length"] != result["requested_length"]:
        # The node snaps up to its own frame grid. A wallpaper loop has to land
        # on a real frame count, so the produced length is reported rather than
        # the requested one echoed back.
        notes.append(
            f"length snapped to {result['length']} frames from the requested "
            f"{result['requested_length']} (the model's frame grid)")
    if request.get("negative_prompt"):
        notes.append("this model emits positive conditioning only; the negative prompt "
                     "was not applied")
    finish(job_id, "succeeded",
           message="; ".join(notes) or "video generated",
           attempts=1, seed=result["seed"], steps=result["steps"],
           guidance=result["guidance"],
           telemetry={"video": {k: result[k] for k in
                                ("length", "requested_length", "fps", "width", "height",
                                 "references_applied", "audio_references_applied",
                                 "has_audio")}})
    log.info(json.dumps({"event": "video_done", "job": job_id,
                         "frames": result["length"], "fps": result["fps"],
                         "bytes": len(result["video"])}))


def cleanup_references(job_id: str) -> None:
    """Uploaded reference images go as soon as the job is terminal (spec 3.5)."""
    shutil.rmtree(os.path.join(cfg.ARTIFACT_DIR, "refs", job_id), ignore_errors=True)


def finish(job_id: str, status: str, *, message=None, error=None, attempts=0,
           seed=None, steps=None, guidance=None, telemetry=None) -> None:
    db.connect().execute(
        "UPDATE jobs SET status=?, progress=100, finished_at=?, message=?, error_json=?, "
        " attempts=?, seed=COALESCE(?, seed), steps=COALESCE(?, steps), "
        " guidance=COALESCE(?, guidance), attempts_json=COALESCE(?, attempts_json) WHERE id=?",
        (status, now_epoch(), message, db.jdumps(error), attempts, seed, steps, guidance,
         db.jdumps(telemetry), job_id),
    )
    cleanup_references(job_id)


def build_message(result: dict, satisfied: bool) -> str:
    """The job message, in the order a reader wants it.

    "3 attempt(s); attempt 1 rejected: content constraint (contained a person);
     alpha constraints satisfied"
    """
    parts = [f"{result['attempts']} attempt(s)"]
    parts += [note for note in (result.get("message") or "").split("; ") if note]
    parts.append("alpha constraints " + ("satisfied" if satisfied else "not fully satisfied"))

    content = result.get("content") or {}
    if content.get("requested"):
        if not content.get("checked"):
            parts.append(f"content check unavailable: {content.get('reason') or 'unknown'}")
        elif content.get("person"):
            parts.append("content constraint unmet: a subject is present in the returned layer")
        else:
            parts.append("content constraints satisfied")
    return "; ".join(parts)


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def _job_budget(request: dict) -> float:
    if request.get("kind") == "video":
        try:
            from worker import video as _video
            return _video.time_budget(request)
        except Exception:
            log.warning("could not size the video time budget", exc_info=True)
    return float(cfg.MAX_JOB_SECONDS)


def execute(row) -> None:
    job_id = row["id"]
    request = db.jloads(row["request_json"], {})
    # A long talking clip gets the budget its length needs (worker.video.time_budget);
    # everything else keeps the flat cap.
    deadline = time.time() + _job_budget(request)
    conn = db.connect()
    last_write = [0.0]

    rank = int(row["priority"] or 1)
    yields = int(row["yield_count"] or 0)
    last_yield_check = [time.time()]

    def progress(percent: int, message: str | None = None) -> None:
        if _stop.is_set():
            raise Cancelled()
        if is_cancelled(job_id):
            raise Cancelled()
        if time.time() > deadline:
            raise JobTimeout()
        now = time.time()
        # Stand down for anything strictly more urgent. Checked on a timer
        # rather than every diffusion step: it is a database round trip, and
        # the callback fires many times a second.
        if yields < MAX_YIELDS and now - last_yield_check[0] > YIELD_CHECK_SECONDS:
            last_yield_check[0] = now
            if higher_priority_waiting(rank):
                raise Yielded()
        # Throttle: the callback fires every diffusion step.
        if message is not None or now - last_write[0] > 0.75:
            last_write[0] = now
            conn.execute(
                "UPDATE jobs SET progress=?, message=COALESCE(?, message) WHERE id=?",
                (max(1, min(99, int(percent))), message, job_id),
            )

    started = time.time()
    log.info(
        json.dumps({
            "event": "job_start", "job": job_id, "key": row["key_label"],
            "model": row["model"], "size": f"{request.get('width')}x{request.get('height')}",
            "background": request.get("background"), "role": request.get("layer_role"),
            "pack": row["pack_job_id"],
        })
    )

    # A video job shares the queue, the row, the cancellation and the retention
    # of an image job, and nothing else: `run_job` is image-shaped all the way
    # down and threading a flag through matting, the alpha envelope and the
    # upscale is how the per-role bugs of this week were built.
    if request.get("kind") == "video":
        try:
            run_video(job_id, request, progress)
        except Cancelled:
            finish(job_id, "cancelled", message="cancelled")
        except Yielded:
            # Standing down for higher-priority work is not a failure. The image
            # path has always requeued here; the video branch caught it under a
            # bare `except Exception` and marked the job failed -- so a batch
            # video correctly yielding to a production job looked like a broken
            # video model. Interrupt the graph first: ComfyUI is still executing
            # it, and the job that displaced us needs the card now, not when a
            # 20-step sample happens to finish.
            try:
                from worker import comfy as _comfy
                _comfy.ComfyClient().interrupt()
            except Exception:
                log.warning("could not interrupt ComfyUI while yielding", exc_info=True)
            requeue_yielded(job_id)
            log.info("video job %s stood down for higher-priority work", job_id)
        except JobTimeout:
            # ComfyClient.wait already stopped this job's own prompt on the way out
            # (targeted, so Khaing's direct ComfyUI runs are never hit). Report it as a
            # timeout, not a blank internal error.
            budget = int(_job_budget(request))
            finish(job_id, "failed", error={
                "code": "timeout", "retryable": True,
                "message": f"video job exceeded its {budget}s time budget"})
            log.warning("video job %s timed out after %ss", job_id, budget)
        except Exception as exc:
            log.exception("video job %s failed", job_id)
            if looks_like_vram_exhaustion(exc):
                finish(job_id, "failed", error=vram_error_payload(request, exc))
            else:
                finish(job_id, "failed", error={
                    "code": "internal_error", "message": str(exc)[:300], "retryable": True})
        return

    out_of_memory = False
    interrupted = False
    try:
        results = []
        count = int(request.get("n") or 1)
        for index in range(count):
            per_request = dict(request)
            if count > 1 and per_request.get("seed") is not None:
                per_request["seed"] = int(per_request["seed"]) + index
            results.append(run_job(per_request, progress))

        for index, result in enumerate(results):
            save_artifact(job_id, index, result["rgba"], result["alpha"])

        first = results[0]
        satisfied = all(r["alpha"].get("constraints_satisfied") for r in results)
        telemetry = {
            "attempts": first["attempts"],
            "accepted_attempt": first.get("accepted_attempt"),
            "constraints": alpha_metrics.resolve_constraints(
                request.get("layer_role"), request.get("alpha_constraints")
            ) if request.get("background") == "transparent" else None,
            "content_constraints": request.get("content_constraints") or None,
            "content": first.get("content"),
            "content_satisfied": first.get("content_satisfied"),
            "attempt_log": first.get("attempt_log") or [],
        }
        finish(
            job_id, "succeeded",
            message=build_message(first, satisfied),
            attempts=first["attempts"], seed=first["seed"],
            steps=first["steps"], guidance=first["guidance"],
            telemetry=telemetry,
        )
        log.info(
            json.dumps({
                "event": "job_done", "job": job_id, "seconds": round(time.time() - started, 1),
                "attempts": first["attempts"], "satisfied": satisfied,
                "content_satisfied": first.get("content_satisfied"),
                "alpha_mean": first["alpha"].get("mean"),
            })
        )

    except Yielded:
        requeue_yielded(job_id)
        log.info(
            json.dumps({"event": "job_yielded", "job": job_id, "rank": rank,
                        "seconds": round(time.time() - started, 1),
                        "yields": yields + 1})
        )
    except Cancelled:
        # Same hazard the out-of-memory path documents below: `Cancelled` is
        # raised from the step callback deep inside the denoise loop, so while
        # this handler runs the live traceback still pins every intermediate
        # activation the interrupted generation had allocated. Reclaiming here
        # would sweep nothing. Flagged and swept after the handler exits.
        interrupted = True
        finish(job_id, "cancelled", message="cancelled")
        log.info("job %s cancelled after %.1fs", job_id, time.time() - started)
    except JobTimeout:
        finish(
            job_id, "failed",
            error={
                "code": "timeout",
                "message": f"job exceeded the {cfg.MAX_JOB_SECONDS}s wall-clock cap",
                "retryable": True,
            },
        )
        log.warning("job %s timed out", job_id)
    except DegenerateOutput as exc:
        # Retryable: the model produced a flat plate rather than a picture. On
        # Ideogram 4 this is deterministic above ~1:1.5 aspect and retrying will
        # not help, but it is a per-model property rather than a permanent
        # service state, so the caller is allowed to try elsewhere.
        finish(
            job_id, "failed",
            error={
                "code": "generation_failed",
                "message": f"{exc.reason} after {exc.attempts} attempt(s)",
                "retryable": True,
                "details": {"attempts": exc.attempts},
            },
        )
        log.warning("job %s produced no picture: %s", job_id, exc.reason)
    except AlphaUnmet as exc:
        finish(
            job_id, "failed",
            error={
                "code": "alpha_constraints_unmet",
                "message": (
                    f"{request.get('layer_role') or 'transparent'} alpha mean "
                    f"{exc.metrics['mean']:.2f} after {exc.attempts} attempts; "
                    "output is effectively opaque"
                ),
                "retryable": False,
                "details": {"attempts": exc.attempts, "best_alpha_mean": exc.metrics["mean"]},
            },
            attempts=exc.attempts,
        )
        log.warning("job %s: alpha constraints unmet", job_id)
    except torch_oom_errors():  # noqa: B902
        # Recorded here, reclaimed below. While this handler runs, the live
        # traceback still pins the run_job/image_pipeline frames and every
        # pipeline reachable from them, so unloading here would drop one
        # reference to objects the traceback keeps alive -- gc.collect() and
        # empty_cache() would then sweep nothing. Python drops the traceback
        # when the handler exits; the reclaim has to happen after that.
        out_of_memory = True
        log.exception("job %s ran out of VRAM", job_id)
        finish(
            job_id, "failed",
            error={"code": "busy", "message": "the GPU ran out of memory; retry shortly",
                   "retryable": True},
        )
    except Exception as exc:
        # The detail goes to the log; the client gets a stable code (spec 3.5).
        log.exception("job %s failed", job_id)
        if looks_like_vram_exhaustion(exc):
            # Same blind spot as the video branch: the image models run on this
            # ComfyUI too, so an out-of-VRAM there has always arrived here as a
            # generic failure. Enumerated rather than fixed only where it was
            # reported.
            out_of_memory = True
            finish(job_id, "failed", error=vram_error_payload(request, exc))
        else:
            finish(
                job_id, "failed",
                error={"code": "internal_error", "message": "image generation failed",
                       "retryable": True},
            )

    if out_of_memory:
        # Outside the except block: the traceback is gone, so the references
        # unload_all drops are the last ones and the sweep actually reclaims.
        manager.unload_all("out of memory")
    elif interrupted:
        # A cancelled generation must unload, not just sweep. Measured: a light
        # gc + empty_cache after cancelling a 1344x2992 dev job recovered only
        # 2.5 -> 5.6 GiB, and the very next dev job still died of CUDA OOM
        # trying to allocate 80 MiB. The scratch a half-finished denoise leaves
        # behind cannot be reliably separated from the resident model, and with
        # dev peaking at 21.7 of 24.5 GiB there is no slack to absorb the
        # difference. A reload costs ~3 s for klein and ~32 s for dev; failing
        # the next caller's job costs them a layer with no fallback.
        manager.unload_all("cancelled")



# --------------------------------------------------------------------------
# VRAM exhaustion that does not arrive as a Python exception
# --------------------------------------------------------------------------
# A ComfyUI-backed job runs the sampler in ANOTHER process, so exhausting the
# card there comes back as a `ComfyError` carrying the backend's text -- never as
# `torch.cuda.OutOfMemoryError`, which is what the OOM handler below catches.
# So a request that was simply too large for the card was reported as
# `internal_error` with the raw string, indistinguishable from a broken model,
# and a caller could not tell "ask for less" from "something is wrong".
#
# Measured 2026-09-06: 768x1344 at 124 frames on `minimax-h3-i2v` returned
# "ComfyUI run failed: SamplerCustomAdvanced: VRAM grow failed: 385355776 bytes"
# with `vram_free_mb: 390` -- a 20.9 GB model on a 24 GB card, the sampler
# wanting 385 MB more than existed. Nothing about that is broken; it is a size
# the card cannot do.
_VRAM_MARKERS = (
    "vram grow failed",
    "out of memory",
    "cuda oom",
    "allocation on device",
)


def looks_like_vram_exhaustion(exc: Exception) -> bool:
    """True for a backend error that means 'too big for this card', not 'broken'."""
    text = str(exc).lower()
    return any(marker in text for marker in _VRAM_MARKERS)


def vram_error_payload(request: dict, exc: Exception) -> dict:
    """`busy`, retryable, and carrying the remedy rather than only the symptom."""
    from wis_common.registry import MODELS

    spec = MODELS.get(request.get("model") or "") or {}
    buckets = spec.get("native_buckets") or []
    size = f"{request.get('width')}x{request.get('height')}"
    if buckets and size not in buckets:
        # Too big for the card: the size is the problem, and the remedy is a smaller one.
        message = (f"the GPU ran out of memory at {size}; this model generates at "
                   f"{', '.join(buckets)} on this card -- ask for one of those and scale the "
                   "result yourself")
    else:
        # A supported size ran out anyway: the card was not free (2026-11-24: an image model
        # left loaded, and this message told the caller to pick the size they had picked).
        message = (f"the GPU ran out of memory at {size} (a supported size): the card was not "
                   "free enough, most likely another model was still loaded. Retrying is safe; "
                   "if it keeps happening, free the GPU first")
    return {"code": "busy", "message": message, "retryable": True}

def torch_oom_errors():
    import torch

    return (torch.cuda.OutOfMemoryError,)


# --------------------------------------------------------------------------
# Recovery and the main loop
# --------------------------------------------------------------------------
def requeue_orphans() -> None:
    """A job left 'running' by a crash or a restart is put back on the queue."""
    conn = db.connect()
    # A running GPU lease is held by a process outside this worker, which is still
    # using the card; requeueing it would orphan it. It ends at lease_until instead.
    rows = conn.execute(
        "SELECT id FROM jobs WHERE status='running' "
        "AND COALESCE(json_extract(request_json, '$.gpu_lease'), 0) <> 1").fetchall()
    for row in rows:
        conn.execute(
            "UPDATE jobs SET status='queued', started_at=NULL, progress=0, "
            "message='requeued after a worker restart' WHERE id=?",
            (row["id"],),
        )
    if rows:
        log.info("requeued %s job(s) interrupted by a restart", len(rows))


def main() -> None:
    os.makedirs(os.path.dirname(cfg.DB_PATH) or ".", exist_ok=True)
    os.makedirs(cfg.ARTIFACT_DIR, exist_ok=True)
    db.init()
    requeue_orphans()
    if cfg.COMFY_URL:
        # Most jobs run on ComfyUI, which starts alongside this worker after a
        # reboot. Taking jobs before it answers failed them all (2026-11-22).
        from worker import comfy
        log.info("waiting for ComfyUI at %s before taking jobs", cfg.COMFY_URL)
        ok = comfy.ComfyClient().wait_available(300)
        log.info("ComfyUI %s", "is up" if ok else "still not answering after 300 s; taking jobs anyway")

    threading.Thread(target=heartbeat_loop, daemon=True).start()
    log.info(
        "WIS worker ready (models load on demand; idle unload after %ss)",
        os.environ.get("WIS_IDLE_UNLOAD_SECONDS", "300"),
    )

    while not _stop.is_set():
        try:
            row = claim_job()
        except Exception:
            log.exception("failed to claim a job")
            _stop.wait(POLL_INTERVAL)
            continue

        if row is None:
            manager.maybe_unload()
            _stop.wait(POLL_INTERVAL)
            continue

        manager.touch()
        execute(row)
        manager.touch()

    log.info("worker stopped")


if __name__ == "__main__":
    main()
