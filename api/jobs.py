"""Job lifecycle: creation, serialization, cancellation (spec 5.3-5.6)."""
from __future__ import annotations

import base64
import json
import os

from wis_common import db
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.ids import job_id as new_job_id, is_safe_id
from wis_common.timeutil import iso, now_epoch

TERMINAL = ("succeeded", "failed", "cancelled")


def _persist_references(job_id: str, references: list[dict], key: dict) -> list[dict]:
    """Write inline reference bytes to disk; resolve upload_ids to paths.

    Reference bytes never stay in the database, and they are deleted as soon as
    the job reaches a terminal state (spec 3.5).
    """
    out = []
    ref_dir = os.path.join(cfg.ARTIFACT_DIR, "refs", job_id)
    conn = db.connect()
    for index, ref in enumerate(references):
        if ref.get("upload_id"):
            row = conn.execute(
                "SELECT * FROM uploads WHERE id=? AND key_id=?",
                (ref["upload_id"], key["key_id"]),
            ).fetchone()
            if row is None or row["expires_at"] < now_epoch():
                raise WisError("not_found", "reference upload not found", field="reference_images")
            out.append(
                {
                    "path": row["path"],
                    "mime": row["mime"],
                    "weight": ref["weight"],
                    "role": ref.get("role"),
                    # `kind` decides policy downstream, so it must survive the
                    # trip to disk with the picture it describes.
                    "kind": ref.get("kind"),
                    "id": ref.get("id"),
                    "upload_id": ref["upload_id"],
                }
            )
            continue
        os.makedirs(ref_dir, exist_ok=True)
        path = os.path.join(ref_dir, f"ref{index}.bin")
        with open(path, "wb") as fh:
            fh.write(ref["data"])
        out.append(
            {
                "path": path,
                "mime": ref["mime"],
                "weight": ref["weight"],
                "role": ref.get("role"),
                "kind": ref.get("kind"),
                "id": ref.get("id"),
                "width": ref.get("width"),
                "height": ref.get("height"),
            }
        )
    return out


def find_idempotent(key_id: str, idem_key: str):
    row = db.connect().execute(
        "SELECT * FROM jobs WHERE key_id=? AND idempotency_key=? AND created_at > ?",
        (key_id, idem_key, now_epoch() - cfg.IDEMPOTENCY_TTL_HOURS * 3600),
    ).fetchone()
    return row


def create(request: dict, key: dict, model_id: str, idem_key: str | None,
           pack_job_id: str | None = None) -> str:
    counts = db.queue_counts()
    if counts["queued"] >= cfg.QUEUE_CAPACITY:
        raise WisError("queue_full", "the job queue is at capacity", retry_after=15)

    jid = new_job_id()
    references = _persist_references(jid, request.get("reference_images", []), key)

    stored = dict(request)
    stored["reference_images"] = references
    stored["model"] = model_id

    # The key's scheduling class is a floor the request cannot climb above: a
    # `batch` key that asks for `high` still sorts last. Caller-declared
    # priority may only ever make a job *less* urgent, never more -- otherwise
    # keeping ad-hoc work off a card a product depends on relies on whoever
    # submits it remembering to de-prioritise themselves, which is precisely
    # what failed on 2026-09-03.
    rank = max(int(request["priority_rank"]), int(key.get("min_priority_rank") or 1))
    stored["priority_rank"] = rank
    stored["scheduling"] = key.get("scheduling", "normal")

    now = now_epoch()
    db.connect().execute(
        "INSERT INTO jobs (id, key_id, key_label, status, progress, priority, created_at, "
        " expires_at, model, seed, steps, guidance, client_request_id, idempotency_key, "
        " metadata_json, request_json, pack_job_id) "
        "VALUES (?,?,?,'queued',0,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            jid,
            key["key_id"],
            key["label"],
            rank,
            now,
            now + cfg.RETENTION_HOURS * 3600,
            model_id,
            request.get("seed"),
            request.get("steps"),
            request.get("guidance"),
            request.get("client_request_id"),
            idem_key,
            db.jdumps(request.get("metadata")),
            db.jdumps(stored),
            pack_job_id,
        ),
    )
    return jid


def get_row(job_id: str, key: dict):
    """Fetch a job, enforcing ownership.

    A job owned by another key is reported as 404, never 403, so job ids cannot
    be probed for existence (spec 3.5).
    """
    if not is_safe_id(job_id):
        raise WisError("not_found", "job not found")
    row = db.connect().execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise WisError("not_found", "job not found")
    if row["key_id"] != key["key_id"] and not key.get("admin"):
        raise WisError("not_found", "job not found")
    if row["expires_at"] < now_epoch():
        raise WisError("not_found", "job not found")
    return row


def serialize(row, include_queue: bool = False) -> dict:
    request = db.jloads(row["request_json"], {})
    body: dict = {
        "id": row["id"],
        "status": row["status"],
        "progress": int(row["progress"] or 0),
        "created_at": iso(row["created_at"]),
        "model": row["model"],
    }
    if row["message"]:
        body["message"] = row["message"]
    if row["started_at"]:
        body["started_at"] = iso(row["started_at"])
    if row["finished_at"]:
        body["finished_at"] = iso(row["finished_at"])
    if row["seed"] is not None:
        body["seed"] = int(row["seed"])
    if row["steps"] is not None:
        body["steps"] = row["steps"]
    if row["guidance"] is not None:
        body["guidance"] = row["guidance"]
    body["attempts"] = int(row["attempts"] or 0)
    if row["client_request_id"]:
        body["client_request_id"] = row["client_request_id"]
    metadata = db.jloads(row["metadata_json"])
    if metadata is not None:
        body["metadata"] = metadata

    # What the service decided on the caller's behalf -- today, a model
    # substitution. Surfaced from the moment the job is created rather than only
    # in the finished job's `message`, so a caller learns their requested model
    # was not the one that ran before waiting minutes to find out.
    notes = request.get("service_notes")
    if notes:
        body["service_notes"] = list(notes)
    # Present only when the service did not use the model that was asked for, so
    # its absence means "your choice stood" without the caller comparing strings.
    if request.get("requested_model"):
        body["requested_model"] = request["requested_model"]

    # Reference conditioning, as counts rather than prose. ALWAYS present, unlike
    # `requested_model` above: 0 is the answer to "how many were withheld", and
    # "absent means fine" only works for a field whose presence is itself the
    # signal. Without these the only way to answer "was my reference applied?"
    # was to match text against `message`, which carries every decision at once
    # -- and "reference_images[].weight was not applied", a fact about an inert
    # FIELD, reads exactly like a withheld reference. That cost the consumer
    # four false reports in one day.
    references = request.get("reference_images") or []
    body["references_applied"] = (
        int(request["references_applied"]) if request.get("references_applied") is not None
        else len(references)
    )
    body["references_withheld"] = int(request.get("references_withheld") or 0)
    body["references_withheld_reason"] = request.get("references_withheld_reason")
    if request.get("references_selected"):
        body["references_selected"] = list(request["references_selected"])
    # What the job was conditioned on, as metadata: never the b64 back. A caller
    # needs to know WHICH reference was used, not to re-download what it sent.
    if references:
        body["reference_images"] = [
            {key: ref.get(key) for key in ("id", "kind", "role", "weight", "mime",
                                           "width", "height")
             if ref.get(key) is not None}
            for ref in references
        ]

    error = db.jloads(row["error_json"])
    if error:
        body["error"] = error

    # Additive: per-attempt telemetry, so a client can see what each rejected
    # attempt measured and why, without the artifacts ever crossing the network.
    telemetry = db.jloads(row["attempts_json"])
    if telemetry:
        for field in ("accepted_attempt", "attempt_log", "content", "content_satisfied",
                      "content_constraints", "constraints"):
            if telemetry.get(field) is not None:
                body[field] = telemetry[field]
    if row["pack_job_id"]:
        body["pack_job_id"] = row["pack_job_id"]

    if include_queue and row["status"] == "queued":
        body["queue_position"] = db.queue_position(row["id"])
        body["estimated_seconds"] = estimate_seconds(request)

    body["artifacts"] = [serialize_artifact(a, row["id"]) for a in list_artifacts(row["id"])]
    return body


def estimate_seconds(request: dict) -> int:
    """Rough ETA so the admin UI can show progress that means something."""
    pixels = request.get("width", 1024) * request.get("height", 1024)
    base = 20 + 22 * (pixels / 1_000_000)
    if request.get("background") == "transparent":
        base += 12
    return int(base)


def list_artifacts(job_id: str) -> list:
    return list(
        db.connect().execute(
            "SELECT * FROM artifacts WHERE job_id=? ORDER BY idx ASC", (job_id,)
        ).fetchall()
    )


def serialize_artifact(row, job_id: str) -> dict:
    return {
        "id": row["id"],
        "url": f"/v1/images/{job_id}/artifacts/{row['id']}",
        "content_type": row["content_type"],
        "width": row["width"],
        "height": row["height"],
        "bytes": row["bytes"],
        "has_alpha": bool(row["has_alpha"]),
        "sha256": row["sha256"],
        "alpha": db.jloads(row["alpha_json"], {}),
    }


def cancel(row) -> None:
    """Mark a job cancelled. The worker observes the flag and frees the GPU."""
    if row["status"] in TERMINAL:
        return
    now = now_epoch()
    if row["status"] == "queued":
        db.connect().execute(
            "UPDATE jobs SET status='cancelled', cancel_requested=1, progress=100, "
            "finished_at=?, message='cancelled before start' WHERE id=? AND status='queued'",
            (now, row["id"]),
        )
    else:
        db.connect().execute(
            "UPDATE jobs SET cancel_requested=1 WHERE id=?", (row["id"],)
        )
