"""Validation for POST /v1/images (spec 5.3).

Every numeric field is range-checked and rejected out of range, never silently
reinterpreted. The normalized dict this returns is what the worker consumes.
"""
from __future__ import annotations

import base64
import binascii
import json

from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.alpha import CONSTRAINT_KEYS
from wis_common.ids import is_safe_id
from wis_common.layers import (OPAQUE_CONTENT_KEYS, REFERENCE_KINDS,
                               references_overruled, references_wanted)
from wis_common import imageio

BACKGROUNDS = {"opaque", "transparent"}
LAYER_ROLES = {"background", "effects", "foreground", "front"}
PRIORITIES = {"low": 0, "normal": 1, "high": 2}
FORMATS = {"png"}

# Content constraints (spec 4.3). The server measures and retries, exactly as it
# does for the alpha envelope.
#
# `forbid_subjects` (plural) is the overlay rule: no subject of any kind, on a
# transparent layer that should hold only loose material.
# `forbid_subject` (singular) names one hero and forbids *that* -- it is for the
# opaque background plate, which is required to contain scenery and may
# legitimately contain incidental people.
# `forbid_prominent_subjects` forbids ANY prominent character on that plate. It
# exists because the named question is precise by design and answers false on a
# plate that drew a *different* character in the hero's slot -- which is still a
# wallpaper with two characters in it. Send both to close that gap; each costs
# its own vision pass, and the first hit stops the rest.
# All three are different questions, not strengths of one, and the worker asks
# them differently.
CONTENT_CONSTRAINT_KEYS = {"forbid_subjects", "forbid_prominent_subjects"}
CONTENT_SUBJECT_KEY = "forbid_subject"
MAX_FORBIDDEN_SUBJECT = 200


def validate_content_constraints(raw, field: str = "content_constraints") -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise WisError("invalid_request", f"{field} must be an object", field=field)
    out: dict = {}
    for key, value in raw.items():
        if key == CONTENT_SUBJECT_KEY:
            # A description of the hero, interpolated verbatim into the question
            # the vision model is asked. It must be the subject alone -- a
            # sentence about the layer gets asked about instead of the subject.
            if not isinstance(value, str) or not value.strip():
                raise WisError("invalid_request",
                               f"{field}.{key} must be a non-empty string naming the subject",
                               field=f"{field}.{key}")
            if len(value) > MAX_FORBIDDEN_SUBJECT:
                raise WisError("invalid_request",
                               f"{field}.{key} must be at most {MAX_FORBIDDEN_SUBJECT} characters",
                               field=f"{field}.{key}")
            out[key] = value.strip()
            continue
        if key not in CONTENT_CONSTRAINT_KEYS:
            raise WisError("invalid_request", f"unknown {field} field '{key}'", field=field)
        if not isinstance(value, bool):
            raise WisError("invalid_request", f"{field}.{key} must be a boolean", field=field)
        out[key] = value
    return out


def _require_type(value, types, field: str, what: str):
    if not isinstance(value, types) or isinstance(value, bool) and bool not in (types if isinstance(types, tuple) else (types,)):
        raise WisError("invalid_request", f"{field} must be {what}", field=field)
    return value


def _int_in(value, field: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WisError("invalid_request", f"{field} must be an integer", field=field)
    if isinstance(value, float) and not value.is_integer():
        raise WisError("invalid_request", f"{field} must be an integer", field=field)
    ivalue = int(value)
    if ivalue < low or ivalue > high:
        raise WisError("invalid_request", f"{field} must be between {low} and {high}", field=field)
    return ivalue


def _num_in(value, field: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WisError("invalid_request", f"{field} must be a number", field=field)
    if value < low or value > high:
        raise WisError("invalid_request", f"{field} must be between {low} and {high}", field=field)
    return float(value)


# Every field this endpoint reads. A key outside this set is accepted and then
# does nothing, which is the single failure shape that has cost this integration
# five separate debugging sessions: negative_prompt on a model that drops it,
# reference_images[].weight, a withheld reference, a per-layer `model` that was
# validated and discarded, and -- found by audit 2026-09-05 -- any typo at all,
# `use_reference` for `use_references` being the obvious one.
#
# Reported rather than rejected. Refusing unknown keys is the stricter contract
# and it would have caught all five, but it breaks every caller sending a field
# this service has not heard of yet, and a silently-wrong picture is the thing
# worth preventing -- not a spare key. Naming it in `service_notes` costs the
# caller nothing and makes the class visible the first time it happens.
KNOWN_FIELDS = {
    "model", "prompt", "negative_prompt", "width", "height", "background",
    "layer_role", "format", "n", "seed", "steps", "guidance", "true_cfg",
    "reference_images", "alpha_constraints", "content_constraints",
    "max_attempts", "client_request_id", "priority", "metadata", "use_references",
}


def unknown_fields(body: dict, known: set) -> list[str]:
    """Keys the caller sent that nothing will ever read."""
    return sorted(k for k in body if k not in known)


def validate_create(body: dict, reference_blobs: list[dict] | None = None) -> dict:
    if not isinstance(body, dict):
        raise WisError("invalid_request", "request body must be a JSON object")

    # --- prompt ---
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise WisError("invalid_request", "prompt is required and must be a non-empty string", field="prompt")
    if len(prompt) > cfg.MAX_PROMPT_CHARS:
        raise WisError(
            "invalid_request",
            f"prompt must be at most {cfg.MAX_PROMPT_CHARS} characters",
            field="prompt",
        )

    negative = body.get("negative_prompt")
    if negative is not None:
        if not isinstance(negative, str):
            raise WisError("invalid_request", "negative_prompt must be a string", field="negative_prompt")
        if len(negative) > cfg.MAX_PROMPT_CHARS:
            raise WisError(
                "invalid_request",
                f"negative_prompt must be at most {cfg.MAX_PROMPT_CHARS} characters",
                field="negative_prompt",
            )

    # --- geometry ---
    if "width" not in body or "height" not in body:
        raise WisError("invalid_request", "width and height are required", field="width")
    width = _int_in(body["width"], "width", cfg.MIN_DIM, cfg.MAX_WIDTH)
    height = _int_in(body["height"], "height", cfg.MIN_DIM, cfg.MAX_HEIGHT)
    if width * height > cfg.MAX_PIXELS:
        raise WisError(
            "invalid_request",
            f"width * height must be at most {cfg.MAX_PIXELS} pixels",
            field="width",
        )

    # --- enums ---
    background = body.get("background", "opaque")
    if background not in BACKGROUNDS:
        raise WisError("invalid_request", "background must be 'opaque' or 'transparent'", field="background")

    # Unknown layer_role values are ignored rather than rejected (spec 5.3).
    layer_role = body.get("layer_role")
    if layer_role not in LAYER_ROLES:
        layer_role = None

    # The per-layer override for reference conditioning, spelled the same way as
    # on a pack layer. Absent, the role decides -- see _apply_reference_policy.
    use_references = body.get("use_references")
    if use_references is not None and not isinstance(use_references, bool):
        # Naming where the other form lives, because a caller who has just read
        # about `use_references: ["plate"]` in the pack section and tries it here
        # otherwise learns only that they are wrong, not where to go.
        extra = (" on this path; the list-of-ids form is /v1/packs only, where references "
                 "live on the pack and a layer says which ones it sees. Here the references "
                 "are attached to this request, so send exactly the ones this layer wants"
                 if isinstance(use_references, list) else "")
        raise WisError("invalid_request", f"use_references must be a boolean{extra}",
                       field="use_references")

    fmt = body.get("format", "png")
    if fmt not in FORMATS:
        raise WisError("unsupported_format", "only 'png' is supported in v1", field="format")

    priority = body.get("priority", "normal")
    if priority not in PRIORITIES:
        raise WisError("invalid_request", "priority must be low, normal or high", field="priority")

    n = _int_in(body.get("n", 1), "n", 1, 4)
    max_attempts = _int_in(body.get("max_attempts", 2), "max_attempts", 1, 5)

    seed = body.get("seed")
    if seed is not None:
        seed = _int_in(seed, "seed", 0, 2 ** 53 - 1)

    steps = body.get("steps")
    if steps is not None:
        steps = _num_in(steps, "steps", 1, 100)

    guidance = body.get("guidance")
    if guidance is not None:
        guidance = _num_in(guidance, "guidance", 0, 30)

    # FLUX is guidance-distilled and has no classifier-free guidance of its own;
    # `true_cfg` turns on a real negative pass, which is what makes a negative
    # prompt mean anything -- at the cost of a second forward pass per step, so
    # roughly double the wall clock. A value <= 1.0 disables it. Exposed per
    # request so the speed/adherence trade can be made per layer rather than
    # service-wide.
    true_cfg = body.get("true_cfg")
    if true_cfg is not None:
        true_cfg = _num_in(true_cfg, "true_cfg", 0, 10)

    # --- alpha constraints ---
    raw_constraints = body.get("alpha_constraints")
    constraints: dict = {}
    if raw_constraints is not None:
        if not isinstance(raw_constraints, dict):
            raise WisError("invalid_request", "alpha_constraints must be an object", field="alpha_constraints")
        for key, value in raw_constraints.items():
            if key not in CONSTRAINT_KEYS:
                raise WisError(
                    "invalid_request",
                    f"unknown alpha_constraints field '{key}'",
                    field="alpha_constraints",
                )
            constraints[key] = _num_in(value, f"alpha_constraints.{key}", 0.0, 1.0)

    # --- correlation / metadata ---
    client_request_id = body.get("client_request_id")
    if client_request_id is not None:
        if not isinstance(client_request_id, str) or len(client_request_id) > 128:
            raise WisError(
                "invalid_request",
                "client_request_id must be a string of at most 128 characters",
                field="client_request_id",
            )

    metadata = body.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise WisError("invalid_request", "metadata must be an object", field="metadata")
        if len(json.dumps(metadata)) > cfg.MAX_METADATA_BYTES:
            raise WisError(
                "invalid_request",
                f"metadata must serialize to at most {cfg.MAX_METADATA_BYTES} bytes",
                field="metadata",
            )

    content_constraints = validate_content_constraints(body.get("content_constraints"))
    # `forbid_subject` is the one content constraint that belongs on an OPAQUE
    # layer: the background plate is a scene, and the thing being forbidden is
    # one named hero appearing in it a second time. The blanket "no subject"
    # rule below still makes no sense on a plate, so only that key is exempt.
    opaque_ok = set(OPAQUE_CONTENT_KEYS)
    if background != "transparent" and set(content_constraints) - opaque_ok:
        raise WisError(
            "invalid_request",
            "content_constraints are only meaningful on a transparent layer, "
            "apart from forbid_subject and forbid_prominent_subjects",
            field="content_constraints",
        )

    references = _validate_references(body.get("reference_images"), reference_blobs)
    references, references_withheld, withheld_reason = _apply_reference_policy(
        references, layer_role, use_references
    )

    normalized = {
        "prompt": prompt,
        "negative_prompt": negative,
        "width": width,
        "height": height,
        "background": background,
        "layer_role": layer_role,
        "format": fmt,
        "n": n,
        "seed": seed,
        "steps": steps,
        "guidance": guidance,
        "true_cfg": true_cfg,
        "alpha_constraints": constraints,
        "content_constraints": content_constraints,
        "max_attempts": max_attempts,
        "client_request_id": client_request_id,
        "priority": priority,
        "priority_rank": 2 - PRIORITIES[priority],  # 0 sorts first
        "metadata": metadata,
        "reference_images": references,
        # Both counts, always present, never inferred from prose. A caller
        # asking "was my reference applied?" got no field to read and fell back
        # to regexing the free-text `message` -- which carries every decision at
        # once, so "reference_images[].weight was not applied" (a fact about an
        # inert FIELD) read as a withheld reference. Four false reports in a day.
        "references_withheld": references_withheld,
        "references_applied": len(references),
        # WHY they were withheld, decided here where both facts are in hand.
        # Without it the worker re-derives the reason from the role alone and
        # tells a caller who correctly declared `kind: scenery` to declare
        # `kind: scenery` -- advice they already took, for a withholding that was
        # only the role's default.
        "references_withheld_reason": withheld_reason,
    }
    # Only when there is something to say, so the field's presence is the signal.
    stray = unknown_fields(body, KNOWN_FIELDS)
    if stray:
        normalized.setdefault("service_notes", []).append(
            f"unrecognised field(s) ignored: {', '.join(stray)}; nothing reads them, "
            "so anything they were meant to configure did not happen")
    return normalized


def _apply_reference_policy(references: list[dict], layer_role, use_references):
    """Withhold reference conditioning from a role that must not draw the subject.

    A pack layer chooses this explicitly; on this path there is no pack, and the
    consumer attaches the same subject-bearing reference to every layer it
    submits -- including `background`, whose prompt forbids the subject. Since
    the reference is native conditioning at full weight and the prohibition is
    only text, the reference wins and the hero is drawn into the plate the
    foreground layer then draws them onto. Withhold it here, and report the
    withholding on the job so nobody has to infer it from the picture.

    Only for references that carry a SUBJECT. A selection declared entirely
    `scenery`/`palette` cannot commit that defect and is conditioned on any
    role -- see `wis_common.layers`.

    Returns the references to use, how many were withheld, and why.
    """
    if not references or references_wanted(layer_role, use_references, references):
        return references, 0, None
    reason = ("overruled" if references_overruled(layer_role, use_references, references)
              else "not_default_for_role")
    return [], len(references), reason


def _validate_references(raw, reference_blobs: list[dict] | None) -> list[dict]:
    """Normalize inline base64 refs and multipart-uploaded refs into one list."""
    entries = []
    if raw is not None:
        if not isinstance(raw, list):
            raise WisError("invalid_request", "reference_images must be an array", field="reference_images")
        entries = raw

    blobs = list(reference_blobs or [])
    total = len(entries) + len(blobs)
    if total > cfg.MAX_REFERENCE_IMAGES:
        raise WisError(
            "invalid_request",
            f"at most {cfg.MAX_REFERENCE_IMAGES} reference images are allowed",
            field="reference_images",
        )

    out: list[dict] = []
    for index, entry in enumerate(entries):
        field = f"reference_images[{index}]"
        if not isinstance(entry, dict):
            raise WisError("invalid_request", f"{field} must be an object", field=field)

        # No image_url is accepted, ever (spec 3.3): it would be an SSRF hole.
        for banned in ("image_url", "url", "src"):
            if banned in entry:
                raise WisError(
                    "invalid_request",
                    "reference images must be supplied as base64 or an upload_id; "
                    "remote URLs are not fetched",
                    field=field,
                )

        weight = entry.get("weight", 0.7)
        weight = _num_in(weight, f"{field}.weight", 0.0, 1.0)
        role = entry.get("role")
        if role is not None and (not isinstance(role, str) or len(role) > 64):
            raise WisError("invalid_request", f"{field}.role must be a short string", field=field)

        # `kind` says what the picture CONTAINS; `role` is free text saying what
        # it is for. Two different questions, so `role` is not overloaded into a
        # key: an existing `role` value would silently start meaning something.
        #
        # An unknown kind is a 400 rather than a shrug, and this is the one place
        # in the reference path where that is right: the value decides whether a
        # subject-free layer may be conditioned at all, so a typo that fell back
        # to the default would quietly re-refuse the conditioning the caller
        # asked for -- accepted, ignored, and wrong in the picture.
        kind = entry.get("kind")
        if kind is not None and kind not in REFERENCE_KINDS:
            raise WisError(
                "invalid_request",
                f"{field}.kind must be one of {', '.join(REFERENCE_KINDS)}; "
                "an entry with no kind is treated as 'subject'",
                field=f"{field}.kind",
            )
        ref_id = entry.get("id")
        if ref_id is not None and (not isinstance(ref_id, str) or not ref_id.strip()
                                   or len(ref_id) > 64):
            raise WisError("invalid_request",
                           f"{field}.id must be a short non-empty string", field=f"{field}.id")

        upload_id = entry.get("upload_id")
        b64 = entry.get("b64")
        if upload_id:
            if not isinstance(upload_id, str) or not is_safe_id(upload_id):
                raise WisError("invalid_request", f"{field}.upload_id is not a valid id", field=field)
            out.append({"upload_id": upload_id, "weight": weight, "role": role,
                        "kind": kind, "id": ref_id})
            continue

        if not isinstance(b64, str) or not b64:
            raise WisError(
                "invalid_request",
                f"{field} must supply either b64 or upload_id",
                field=field,
            )
        if b64.startswith("data:"):
            raise WisError(
                "invalid_request",
                f"{field}.b64 must be raw base64 without a data: prefix",
                field=field,
            )
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            raise WisError("invalid_reference_image", f"{field}.b64 is not valid base64", field=field)

        info = imageio.validate_reference(data, entry.get("mime"), field=field)
        out.append({"data": data, "weight": weight, "role": role, "kind": kind,
                    "id": ref_id, **info})

    for index, blob in enumerate(blobs):
        info = imageio.validate_reference(blob["data"], blob.get("mime"), field=f"reference[{index}]")
        out.append({"data": blob["data"], "weight": blob.get("weight", 0.7),
                    "role": blob.get("role"), "kind": blob.get("kind"),
                    "id": blob.get("id"), **info})

    return out


# Public aliases for the pack validator, which reuses these range checks.
int_in = _int_in
num_in = _num_in
