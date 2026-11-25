"""Whole-pack generation (spec 10).

A pack is one specification describing every layer of a wallpaper. The service
generates them all, applies every check on the box where the pixels already are,
retries internally when a layer fails, and then hands back **one** package.

The reason this exists is transport, not convenience. Measured in production on
the consumer's side: one pack absorbed five tunnel drops in a single run, and
another burned five of six download attempts on a single layer -- while small
API calls sailed through, which points at a proxy read timeout rather than an
outage. On top of that, every rejected candidate used to cost a full
multi-megabyte transfer of an image that was then thrown away. Under this
endpoint only the specification, a small notification and the finished package
cross the network.

Implementation note: a pack does **not** get its own execution path. Each layer
becomes an ordinary image job, so it inherits the alpha envelope, the internal
retry, cancellation, the wall-clock cap, artifact storage and retention exactly
as a standalone `POST /v1/images` would. That is also what makes per-layer
independence real: layers are generated independently and composited by overlay
at the same canvas size, so one failed layer can be regenerated on its own and a
`partial` status is worth reporting rather than failing the whole pack.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import uuid
import zipfile

from api import jobs
from api.routes.health import build_health
from wis_common import db, registry
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.ids import is_safe_id, pack_job_id as new_pack_job_id
from wis_common.timeutil import iso, now_epoch

log = logging.getLogger("wis.packs")

TERMINAL = ("succeeded", "partial", "failed", "cancelled")
PACKAGE_NAME = "package.zip"

# A layer is `succeeded` only when it produced an image *and* every constraint
# it was given held. `degraded` still carries an image -- the consumer decides
# whether a near-miss is publishable, and keeps its own independent pass over
# what actually ships. `failed` produced nothing.
LAYER_SUCCEEDED = "succeeded"
LAYER_DEGRADED = "degraded"
LAYER_FAILED = "failed"


# --------------------------------------------------------------------------
# Creation
# --------------------------------------------------------------------------
def _spec_for_storage(spec: dict) -> dict:
    """The pack row keeps the specification, never the reference bytes.

    Inline reference images arrive as decoded `bytes`, which are not JSON
    serializable and have no business in a database row regardless. Each layer
    job persists its own copy to disk through `jobs.create`; the pack row keeps
    only enough to explain itself in `report.json`.
    """
    stored = dict(spec)
    stored["layers"] = [
        {
            **{k: v for k, v in layer.items() if k != "reference_images"},
            "reference_count": len(layer.get("reference_images") or []),
            # The bytes go, the description stays: report.json has to be able to
            # say WHICH reference conditioned a layer, and an id and a kind are
            # a few bytes against the several hundred KB that are being dropped.
            "reference_meta": [
                {k: ref.get(k) for k in ("id", "kind", "role", "weight")
                 if ref.get(k) is not None}
                for ref in (layer.get("reference_images") or [])
            ],
        }
        for layer in spec.get("layers", [])
    ]
    return stored


def create(spec: dict, key: dict, model_id: str | None, idem_key: str | None) -> str:
    # Checked for every layer BEFORE the pack row or any job is written: a pack
    # that fails halfway leaves layers queued against a pack that will never
    # complete. A model that cannot condition on a reference would silently
    # generate the hero from text alone -- see registry.accepts_references.
    # Model states, read once for the whole pack: a layer naming a model that
    # cannot serve it is substituted rather than rejected, on the same rule as
    # /v1/images (registry.substitute). `warming` is not a substitution trigger.
    health, _ = build_health()
    model_states = {m["id"]: m.get("state", "ready") for m in health.get("models") or []}

    for index, layer in enumerate(spec["layers"]):
        layer_model = layer.get("model") or model_id or cfg.DEFAULT_MODEL
        needs_refs = bool(layer.get("reference_images"))
        if needs_refs:
            limit = registry.reference_limit(layer_model)
            if limit is not None and len(layer["reference_images"]) > limit:
                # Not a substitution: the caller supplied more images than any
                # graph slot can take, and silently dropping some changes the
                # picture without saying which reference was ignored.
                raise WisError(
                    "invalid_request",
                    f"layers[{index}] ({layer.get('role')}) supplies "
                    f"{len(layer['reference_images'])} reference images but model "
                    f"'{layer_model}' accepts at most {limit}; the extra ones would be ignored",
                    field=f"layers[{index}].use_references",
                )
        served_by, substitution = registry.substitute(
            layer_model, needs_references=needs_refs,
            states=model_states, default_model=cfg.DEFAULT_MODEL,
        )
        if served_by is None:
            raise WisError(
                "invalid_request",
                f"layers[{index}] ({layer.get('role')}): {substitution}, and no "
                "available model can serve this layer",
                field=f"layers[{index}].model",
            )
        if substitution:
            layer["requested_model"] = layer_model
            layer["model"] = served_by
            layer.setdefault("service_notes", []).append(substitution)
            layer_model = served_by

    pack_job_id = new_pack_job_id()
    now = now_epoch()
    conn = db.connect()

    conn.execute(
        "INSERT INTO packs (id, key_id, key_label, pack_id, status, created_at, expires_at, "
        " canvas_w, canvas_h, callback_url, request_json, idempotency_key, metadata_json, "
        " callback_state, callback_next_at) "
        "VALUES (?,?,?,?,'queued',?,?,?,?,?,?,?,?,?,?)",
        (
            pack_job_id,
            key["key_id"],
            key["label"],
            spec.get("pack_id"),
            now,
            now + cfg.PACK_RETENTION_HOURS * 3600,
            spec["canvas"]["width"],
            spec["canvas"]["height"],
            spec.get("callback_url"),
            db.jdumps(_spec_for_storage(spec)),
            idem_key,
            db.jdumps(spec.get("metadata")),
            "pending" if (spec.get("callback_url") and cfg.CALLBACK_ENABLED) else "none",
            now,
        ),
    )

    for index, layer in enumerate(spec["layers"]):
        layer_model = layer.get("model") or model_id or cfg.DEFAULT_MODEL
        job_id = jobs.create(layer, key, layer_model, None, pack_job_id=pack_job_id)
        conn.execute(
            "INSERT INTO pack_layers (pack_job_id, idx, role, job_id) VALUES (?,?,?,?)",
            (pack_job_id, index, layer["role"], job_id),
        )
    return pack_job_id


def find_idempotent(key_id: str, idem_key: str):
    return db.connect().execute(
        "SELECT * FROM packs WHERE key_id=? AND idempotency_key=? AND created_at > ?",
        (key_id, idem_key, now_epoch() - cfg.IDEMPOTENCY_TTL_HOURS * 3600),
    ).fetchone()


def get_row(pack_job_id: str, key: dict):
    """Fetch a pack, enforcing ownership. Another key's pack is 404, never 403."""
    if not is_safe_id(pack_job_id):
        raise WisError("not_found", "pack not found")
    row = db.connect().execute("SELECT * FROM packs WHERE id=?", (pack_job_id,)).fetchone()
    if row is None:
        raise WisError("not_found", "pack not found")
    if row["key_id"] != key["key_id"] and not key.get("admin"):
        raise WisError("not_found", "pack not found")
    if row["expires_at"] < now_epoch():
        raise WisError("not_found", "pack not found")
    return row


def layer_rows(pack_job_id: str) -> list:
    return list(db.connect().execute(
        "SELECT pl.idx, pl.role, pl.job_id, j.* FROM pack_layers pl "
        "LEFT JOIN jobs j ON j.id = pl.job_id "
        "WHERE pl.pack_job_id=? ORDER BY pl.idx ASC",
        (pack_job_id,),
    ).fetchall())


# --------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------
def _layer_status(row) -> tuple[str, list[str]]:
    """Classify one layer, and say why if it is not a clean success."""
    if row["status"] is None:
        return LAYER_FAILED, ["the layer job is no longer available"]
    if row["status"] in ("queued", "running"):
        return row["status"], []
    if row["status"] != "succeeded":
        error = db.jloads(row["error_json"]) or {}
        return LAYER_FAILED, [error.get("message") or row["status"]]

    reasons: list[str] = []
    artifacts = jobs.list_artifacts(row["id"])
    if not artifacts:
        return LAYER_FAILED, ["the layer produced no artifact"]

    alpha = db.jloads(artifacts[0]["alpha_json"], {}) or {}
    if alpha.get("strategy") != "none" and alpha.get("constraints_satisfied") is False:
        reasons.append("alpha constraints were not fully satisfied")

    telemetry = db.jloads(row["attempts_json"]) or {}
    content = telemetry.get("content") or {}
    if content.get("requested"):
        if not content.get("checked"):
            reasons.append(f"content check did not run ({content.get('reason') or 'unknown'})")
        elif content.get("person"):
            reasons.append("content constraint unmet: a subject is present")

    return (LAYER_DEGRADED if reasons else LAYER_SUCCEEDED), reasons


def _pack_status(layers: list[dict]) -> str:
    if any(l["status"] in ("queued", "running") for l in layers):
        return "running" if any(l["status"] != "queued" for l in layers) else "queued"
    if all(l["status"] == LAYER_SUCCEEDED for l in layers):
        return "succeeded"
    if any(l["status"] in (LAYER_SUCCEEDED, LAYER_DEGRADED) for l in layers):
        return "partial"
    return "failed"


def layer_views(pack_job_id: str) -> list[dict]:
    """One dict per layer: status, reasons, artifact and the attempt telemetry."""
    views = []
    for row in layer_rows(pack_job_id):
        status, reasons = _layer_status(row)
        view: dict = {
            "role": row["role"],
            "status": status,
            "job_id": row["job_id"],
        }
        if reasons:
            view["reasons"] = reasons
        if row["status"] is not None:
            view["job_status"] = row["status"]
            view["progress"] = int(row["progress"] or 0)
            if row["message"]:
                view["message"] = row["message"]
            if row["model"]:
                view["model"] = row["model"]
            layer_request = db.jloads(row["request_json"], {}) or {}
            if layer_request.get("requested_model"):
                view["requested_model"] = layer_request["requested_model"]
            if layer_request.get("service_notes"):
                view["service_notes"] = list(layer_request["service_notes"])
            # From the 202 onward, not only in the finished report -- the same
            # rule `requested_model` and `service_notes` already follow, and for
            # the same reason: a caller should learn what the service did with
            # their references before waiting minutes for pictures.
            view["references_applied"] = int(layer_request.get("references_applied") or 0)
            view["references_withheld"] = int(layer_request.get("references_withheld") or 0)
            view["references_withheld_reason"] = layer_request.get("references_withheld_reason")
            if layer_request.get("references_selected"):
                view["references_selected"] = list(layer_request["references_selected"])
            for field in ("seed", "steps", "guidance"):
                if row[field] is not None:
                    view[field] = row[field]
            view["attempts"] = int(row["attempts"] or 0)
            error = db.jloads(row["error_json"])
            if error:
                view["error"] = error
            telemetry = db.jloads(row["attempts_json"]) or {}
            view["_telemetry"] = telemetry
            artifacts = jobs.list_artifacts(row["id"])
            view["_artifact"] = artifacts[0] if artifacts else None
        views.append(view)
    return views


def _public(view: dict) -> dict:
    return {k: v for k, v in view.items() if not k.startswith("_")}


def serialize(row) -> dict:
    """The full pack body, returned by the poll endpoint (spec 10.3)."""
    views = layer_views(row["id"])
    body: dict = {
        "pack_job_id": row["id"],
        "pack_id": row["pack_id"],
        "status": row["status"],
        "created_at": iso(row["created_at"]),
        "canvas": {"width": row["canvas_w"], "height": row["canvas_h"]},
        "expires_at": iso(row["expires_at"]),
        "layers": [_public(v) for v in views],
    }
    # Pack-level `service_notes` -- today, unrecognised keys on the pack body.
    # Layer-level notes ride on each layer entry; this is the same field one
    # level up, so a note is never recorded somewhere nobody reads.
    spec_notes = (db.jloads(row["request_json"], {}) or {}).get("service_notes")
    if spec_notes:
        body["service_notes"] = list(spec_notes)
    if row["message"]:
        body["message"] = row["message"]
    if row["started_at"]:
        body["started_at"] = iso(row["started_at"])
    if row["finished_at"]:
        body["finished_at"] = iso(row["finished_at"])
    metadata = db.jloads(row["metadata_json"])
    if metadata is not None:
        body["metadata"] = metadata
    if row["package_path"]:
        body["package_url"] = f"/v1/packs/{row['id']}/package"
        body["package_bytes"] = row["package_bytes"]
        body["package_sha256"] = row["package_sha256"]
    if row["callback_url"]:
        body["callback"] = {
            "url": row["callback_url"],
            "state": row["callback_state"],
            "attempts": int(row["callback_attempts"] or 0),
        }
        if row["callback_status"] is not None:
            body["callback"]["last_status"] = int(row["callback_status"])
        if row["callback_error"]:
            body["callback"]["last_error"] = row["callback_error"]
        if row["callback_delivered_at"]:
            body["callback"]["delivered_at"] = iso(row["callback_delivered_at"])
    progress = [v.get("progress", 0) for v in views]
    body["progress"] = int(sum(progress) / len(progress)) if progress else 0
    return body


def notification(row) -> dict:
    """The callback payload: a job id, not artifacts. Stays well under 64 KB."""
    views = layer_views(row["id"])
    payload = {
        "event": f"pack.{'failed' if row['status'] == 'failed' else 'completed'}",
        "pack_job_id": row["id"],
        "pack_id": row["pack_id"],
        "status": row["status"],
        "expires_at": iso(row["expires_at"]),
        "layers": [
            {k: v for k, v in (
                ("role", view["role"]),
                ("status", view["status"]),
                ("reasons", view.get("reasons")),
            ) if v is not None}
            for view in views
        ],
    }
    if row["package_path"]:
        payload["package_url"] = f"/v1/packs/{row['id']}/package"
        payload["package_bytes"] = row["package_bytes"]
        payload["package_sha256"] = row["package_sha256"]
    return payload


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------
def _package_dir(pack_job_id: str) -> str:
    return os.path.join(cfg.ARTIFACT_DIR, "packs", pack_job_id)


def build_report(row, views: list[dict], order: list[str], preview: bool,
                 status: str | None = None) -> dict:
    """`report.json` -- not optional (spec 10.5).

    Every diagnosis worth anything in this project has come from per-attempt
    telemetry: which attempt was accepted, what each rejected one measured, and
    why. A package that was only images would have hidden both of the subject
    bleeds that shipped on 2026-09-03, because every numeric gate passed them.
    """
    layers = []
    for view in views:
        telemetry = view.get("_telemetry") or {}
        artifact = view.get("_artifact")
        entry: dict = {
            "role": view["role"],
            "status": view["status"],
            "job_id": view["job_id"],
        }
        if view.get("reasons"):
            entry["reasons"] = view["reasons"]
        # `requested_model` and `service_notes` appear only when the service did
        # not use the model the layer asked for, so their absence means the
        # caller's choice stood -- no string comparison needed to find out.
        for field in ("job_status", "model", "requested_model", "service_notes",
                      "seed", "steps", "guidance", "message", "attempts",
                      "references_applied", "references_withheld",
                      "references_withheld_reason", "references_selected"):
            if view.get(field) is not None:
                entry[field] = view[field]
        if view.get("error"):
            entry["error"] = view["error"]
        # Always present, including null: the doc says absence of a reason means
        # nothing was withheld, and the loop above drops None keys.
        entry["references_withheld_reason"] = view.get("references_withheld_reason")
        for field in ("accepted_attempt", "constraints", "content_constraints",
                      "content", "content_satisfied", "attempt_log"):
            if telemetry.get(field) is not None:
                entry[field] = telemetry[field]
        # Which layers were conditioned on the pack's reference images. A
        # reference is subject-bearing, so knowing an overlay was conditioned
        # on one explains a subject appearing where none was asked for.
        spec_layer = next((l for l in (db.jloads(row["request_json"], {}) or {}).get("layers", [])
                           if l.get("role") == view["role"]), None)
        if spec_layer is not None:
            entry["used_references"] = bool(spec_layer.get("use_references"))
            # The same counts the job body carries, on the layer entry, always
            # present. `used_references` above is a bool and answers "was this
            # layer conditioned"; these answer "on how many, and how many were
            # taken away", which is the question that was being read out of prose.
            refs = spec_layer.get("reference_meta") or []
            if refs:
                entry["reference_images"] = refs
        entry["content_constraint_fired"] = any(
            (a.get("content") or {}).get("person") for a in telemetry.get("attempt_log") or []
        )
        if artifact is not None:
            alpha = db.jloads(artifact["alpha_json"], {}) or {}
            entry["file"] = f"{view['role']}.png"
            entry["width"] = artifact["width"]
            entry["height"] = artifact["height"]
            entry["bytes"] = artifact["bytes"]
            entry["sha256"] = artifact["sha256"]
            entry["has_alpha"] = bool(artifact["has_alpha"])
            entry["alpha"] = alpha
            entry["constraints_satisfied"] = alpha.get("constraints_satisfied")
        layers.append(entry)

    return {
        "pack_job_id": row["id"],
        "pack_id": row["pack_id"],
        # The row is still non-terminal while the package is being assembled --
        # the caller passes the status the pack is about to publish.
        "status": status or row["status"],
        "canvas": {"width": row["canvas_w"], "height": row["canvas_h"]},
        "created_at": iso(row["created_at"]),
        "finished_at": iso(row["finished_at"] or now_epoch()),
        "expires_at": iso(row["expires_at"]),
        "composite": {"preview": preview, "order": order},
        "service": {"version": cfg.VERSION, "content_model": cfg.CONTENT_MODEL},
        "layers": layers,
    }


def _compose_preview(files: dict[str, str], order: list[str], width: int, height: int) -> bytes | None:
    """Composite the delivered layers, in the given order, into one preview PNG."""
    from PIL import Image

    present = [role for role in order if role in files]
    if not present:
        return None
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    for role in present:
        try:
            with Image.open(files[role]) as layer:
                layer = layer.convert("RGBA")
                if layer.size != (width, height):
                    layer = layer.resize((width, height), Image.LANCZOS)
                canvas = Image.alpha_composite(canvas, layer)
        except Exception:
            log.exception("preview: could not composite the %s layer", role)
    buffer = io.BytesIO()
    canvas.convert("RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def build_package(row, views: list[dict], status: str | None = None) -> dict:
    """Write the one-fetch package: the layers, the preview and report.json."""
    spec = db.jloads(row["request_json"], {}) or {}
    composite = spec.get("composite") or {}
    order = composite.get("order") or [v["role"] for v in views]
    want_preview = bool(composite.get("preview", True))

    files: dict[str, str] = {}
    for view in views:
        artifact = view.get("_artifact")
        if artifact is None:
            continue
        real = os.path.realpath(artifact["path"])
        root = os.path.realpath(cfg.ARTIFACT_DIR)
        if real.startswith(root + os.sep) and os.path.exists(real):
            files[view["role"]] = real

    report = build_report(row, views, order, want_preview and bool(files), status=status)

    directory = _package_dir(row["id"])
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, PACKAGE_NAME)
    # A per-writer temp name. `finalize` already admits one builder per pack, but
    # a fixed ".tmp" would mean two writers anywhere in the system interleaving
    # into the same file and producing a corrupt archive; the cost of not
    # relying on that is one uuid.
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"

    preview_bytes = _compose_preview(files, order, row["canvas_w"], row["canvas_h"]) if want_preview else None
    if preview_bytes is not None:
        report["preview"] = {"file": "preview.png", "bytes": len(preview_bytes),
                             "sha256": hashlib.sha256(preview_bytes).hexdigest()}

    # PNGs are already deflated; storing them keeps assembly cheap and the
    # package streamable. report.json is small enough that it does not matter.
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as archive:
            for role, source in files.items():
                archive.write(source, arcname=f"{role}.png")
            if preview_bytes is not None:
                archive.writestr("preview.png", preview_bytes)
            archive.writestr("report.json", json.dumps(report, indent=2, sort_keys=False))
        os.replace(tmp, path)
    except BaseException:
        # Never leave a half-written archive behind for the sweeper to find.
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise

    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    return {
        "path": path,
        "bytes": os.path.getsize(path),
        "sha256": digest,
        "report": report,
    }


def _summary(views: list[dict]) -> str:
    parts = []
    for view in views:
        text = f"{view['role']}: {view['status']}"
        if view.get("reasons"):
            text += f" ({'; '.join(view['reasons'])})"
        parts.append(text)
    return "; ".join(parts)


def finalize(row) -> bool:
    """Move a pack whose layers are all terminal to its final state.

    Returns True when the pack was finalized by this call.
    """
    views = layer_views(row["id"])
    public = [_public(v) for v in views]
    if not views:
        return False
    if any(v["status"] in ("queued", "running") for v in public):
        # Still working: keep the coarse status honest and stop there.
        if row["status"] == "queued" and any(v["status"] != "queued" for v in public):
            db.connect().execute(
                "UPDATE packs SET status='running', started_at=COALESCE(started_at,?) WHERE id=?",
                (now_epoch(), row["id"]),
            )
        return False

    status = _pack_status(public)
    now = now_epoch()
    # Claim the pack before building anything, but do NOT publish the terminal
    # status yet. Two separate hazards:
    #
    # 1. The supervisor ticks every two seconds and every poll of a non-terminal
    #    pack finalizes inline, so without a claim two callers both see "all
    #    layers terminal" and both composite a full-canvas preview of four
    #    multi-megabyte PNGs -- wasted at best, interleaved into one archive at
    #    worst. The conditional UPDATE is the lock; SQLite serializes it.
    #
    # 2. Publishing `succeeded` before the package exists opens a window where a
    #    consumer is told the pack is finished and finds no package_url. The
    #    callback loop fires on terminal status, so that window is not
    #    theoretical -- a notification could be delivered carrying no artifact
    #    to fetch. Claiming on `finished_at` instead leaves the status
    #    non-terminal until the package is actually on disk.
    claimed = db.connect().execute(
        "UPDATE packs SET finished_at=? WHERE id=? AND finished_at IS NULL "
        "AND status IN ('queued','running')",
        (now, row["id"]),
    ).rowcount
    if not claimed:
        return False
    row = db.connect().execute("SELECT * FROM packs WHERE id=?", (row["id"],)).fetchone()

    package = None
    try:
        package = build_package(row, views, status=status)
    except Exception:
        log.exception("pack %s: building the package failed", row["id"])

    # One write publishes the terminal status together with the package, so a
    # consumer never sees a finished pack without the artifact it points at.
    summary = _summary(public)
    if package is not None:
        db.connect().execute(
            "UPDATE packs SET status=?, message=?, package_path=?, package_bytes=?, "
            "package_sha256=?, report_json=? WHERE id=?",
            (status, summary, package["path"], package["bytes"],
             package["sha256"], db.jdumps(package["report"]), row["id"]),
        )
    else:
        # Assembly failed. The pack must still reach a terminal state or it
        # would sit "running" forever with its layers already finished.
        db.connect().execute(
            "UPDATE packs SET status=?, message=? WHERE id=?",
            (status, summary + "; package assembly failed", row["id"]),
        )
    log.info(
        json.dumps({"event": "pack_done", "pack": row["id"], "pack_id": row["pack_id"],
                    "status": status, "bytes": (package or {}).get("bytes")})
    )
    return True


def cancel(row) -> None:
    """Cancel a pack: every layer that has not finished, plus the pack itself."""
    conn = db.connect()
    for layer in layer_rows(row["id"]):
        if layer["status"] is not None and layer["status"] not in jobs.TERMINAL:
            jobs.cancel(layer)
    if row["status"] not in TERMINAL:
        conn.execute(
            "UPDATE packs SET status='cancelled', finished_at=?, message='cancelled', "
            "callback_state=CASE WHEN callback_state='pending' THEN 'none' ELSE callback_state END "
            "WHERE id=?",
            (now_epoch(), row["id"]),
        )


def sweep_expired() -> int:
    """Retention: a pack and its package go when the pack expires (spec 10.6)."""
    conn = db.connect()
    now = now_epoch()
    removed = 0
    for row in conn.execute("SELECT id FROM packs WHERE expires_at < ?", (now,)).fetchall():
        shutil.rmtree(_package_dir(row["id"]), ignore_errors=True)
        conn.execute("DELETE FROM pack_layers WHERE pack_job_id=?", (row["id"],))
        conn.execute("DELETE FROM packs WHERE id=?", (row["id"],))
        removed += 1
    return removed


def supervise_once() -> int:
    """Finalize every pack whose layers have all reached a terminal state."""
    rows = db.connect().execute(
        "SELECT * FROM packs WHERE status IN ('queued','running')"
    ).fetchall()
    finalized = 0
    for row in rows:
        try:
            if finalize(row):
                finalized += 1
        except Exception:
            log.exception("pack %s: supervision failed", row["id"])
    return finalized
