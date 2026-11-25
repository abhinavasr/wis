"""Validation for POST /v1/packs (spec 10.1).

A pack is a specification, not a program: every layer is validated into exactly
the shape `POST /v1/images` produces, so a pack layer and a standalone image job
run through identical code on the worker. Nothing here rewrites a prompt --
prompt authoring and product policy stay with the client, and the server
executes what it is given, verbatim.
"""
from __future__ import annotations

import json

from api.validate import (
    _validate_references,
    int_in,
    validate_content_constraints,
    validate_create,
)
from wis_common.config import cfg
from wis_common.errors import WisError
from api.validate import unknown_fields
from wis_common.layers import USE_REFERENCES_BY_DEFAULT, references_overruled

# Every key the PACK BODY may carry, checked the same way as a layer's.
#
# Added 2026-09-05, an hour after the layer check above -- and the gap between
# them is the point. The comment on `api.validate.KNOWN_FIELDS` claims unknown
# keys are reported, and the enforcement covered image bodies and pack *layers*
# but not pack *bodies*, so `reference_image` or `callbackUrl` at the top level
# was accepted in silence. That is the same defect the check exists to catch,
# in the change that introduced the check. Found by mechanically diffing the
# roles/paths the comment covers against the ones the code covers, rather than
# by reading it again and finding it convincing.
KNOWN_PACK_FIELDS = {
    "pack_id", "canvas", "callback_url", "layers", "model", "priority",
    "metadata", "reference_images", "composite",
}

# Every key a pack layer may carry. The banned ones above are rejected outright
# with a message naming the right home for them; these are simply everything the
# layer validator reads, so anything else is a key nothing will ever look at.
KNOWN_LAYER_FIELDS = {
    "role", "prompt", "negative_prompt", "background", "format", "output_format",
    "max_attempts", "attempts_max", "alpha_constraints", "content_constraints",
    "seed", "steps", "guidance", "metadata", "model", "use_references",
    # Rejected explicitly above with a better message than "unrecognised".
    "n", "client_request_id", "priority", "width", "height", "reference_images",
}

LAYER_ROLES = ("background", "effects", "foreground", "front")
DEFAULT_COMPOSITE_ORDER = list(LAYER_ROLES)

# Roles that default to a transparent plate when the layer does not say.
TRANSPARENT_BY_DEFAULT = {"effects", "foreground", "front"}

# `background` is the scene plate and is opaque; the overlays hold loose
# material and must contain no subject, so they ask for the content check
# unless the client explicitly turns it off.
SUBJECT_FREE_BY_DEFAULT = {"effects", "front"}

# Which roles are conditioned on the pack's reference images by default is
# defined in wis_common.layers: /v1/images needs the same answer, and the two
# paths disagreeing on it is what put a second copy of the hero into published
# background plates on 2026-09-04.


def _str_field(value, field: str, limit: int) -> str:
    if not isinstance(value, str):
        raise WisError("invalid_request", f"{field} must be a string", field=field)
    if len(value) > limit:
        raise WisError("invalid_request", f"{field} must be at most {limit} characters", field=field)
    return value


def validate_pack(body: dict) -> dict:
    if not isinstance(body, dict):
        raise WisError("invalid_request", "request body must be a JSON object")

    pack_id = body.get("pack_id")
    if pack_id is not None:
        pack_id = _str_field(pack_id, "pack_id", 128)

    canvas = body.get("canvas")
    if not isinstance(canvas, dict):
        raise WisError("invalid_request", "canvas is required and must be an object", field="canvas")
    width = int_in(canvas.get("width"), "canvas.width", cfg.MIN_DIM, cfg.MAX_WIDTH)
    height = int_in(canvas.get("height"), "canvas.height", cfg.MIN_DIM, cfg.MAX_HEIGHT)
    if width * height > cfg.MAX_PIXELS:
        raise WisError(
            "invalid_request",
            f"canvas.width * canvas.height must be at most {cfg.MAX_PIXELS} pixels",
            field="canvas.width",
        )

    callback_url = body.get("callback_url")
    if callback_url is not None:
        callback_url = _str_field(callback_url, "callback_url", 2048)

    raw_layers = body.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise WisError("invalid_request", "layers must be a non-empty array", field="layers")
    if len(raw_layers) > cfg.MAX_PACK_LAYERS:
        raise WisError(
            "invalid_request",
            f"a pack may contain at most {cfg.MAX_PACK_LAYERS} layers",
            field="layers",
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

    priority = body.get("priority", "normal")
    model = body.get("model")

    # Reference images live at the PACK level and are uploaded once, not once
    # per layer: at a few hundred KB a photo, repeating it across four layers
    # would multiply the request for no reason. Layers opt in (see
    # USE_REFERENCES_BY_DEFAULT).
    references = _validate_references(body.get("reference_images"), None)

    # Ids are what a layer selects by, so two references sharing one make every
    # selection naming it ambiguous. Caught here rather than resolved by a rule
    # nobody would be able to predict.
    ids = [r.get("id") for r in references if r.get("id")]
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        raise WisError(
            "invalid_request",
            f"reference_images[].id must be unique within a pack; repeated: "
            f"{', '.join(duplicated)}",
            field="reference_images",
        )

    layers: list[dict] = []
    seen_roles: set[str] = set()
    for index, raw in enumerate(raw_layers):
        field = f"layers[{index}]"
        if not isinstance(raw, dict):
            raise WisError("invalid_request", f"{field} must be an object", field=field)

        role = raw.get("role")
        if role not in LAYER_ROLES:
            raise WisError(
                "invalid_request",
                f"{field}.role must be one of {', '.join(LAYER_ROLES)}",
                field=f"{field}.role",
            )
        if role in seen_roles:
            raise WisError("invalid_request", f"duplicate layer role '{role}'", field=f"{field}.role")
        seen_roles.add(role)

        layers.append(_layer_request(raw, role, field, width, height, priority, model,
                                     references))

    composite = _validate_composite(body.get("composite"), seen_roles)

    spec = {
        "pack_id": pack_id,
        "canvas": {"width": width, "height": height},
        "callback_url": callback_url,
        "composite": composite,
        "metadata": metadata,
        "reference_images": len(references),
        "layers": layers,
    }
    stray = unknown_fields(body, KNOWN_PACK_FIELDS)
    if stray:
        spec.setdefault("service_notes", []).append(
            f"unrecognised field(s) ignored on the pack: {', '.join(stray)}; nothing reads "
            "them, so anything they were meant to configure did not happen")
    return spec


def _layer_request(raw: dict, role: str, field: str, width, height,
                   pack_priority, pack_model, pack_references) -> dict:
    """Build the exact body `POST /v1/images` would have received for this layer."""
    if "reference_images" in raw:
        raise WisError(
            "invalid_request",
            "reference_images belong at the pack level, not on a layer; set "
            f"{field}.use_references to choose which layers are conditioned on them",
            field=f"{field}.reference_images",
        )
    for banned in ("n", "client_request_id", "priority", "width", "height"):
        if banned in raw:
            raise WisError(
                "invalid_request",
                f"{field}.{banned} is not accepted on a pack layer",
                field=f"{field}.{banned}",
            )
    # A layer key nothing reads. `use_reference` for `use_references` is the one
    # that matters -- it silently produces an unconditioned layer, which is the
    # same wrong picture as the bugs this reporting exists for. Reported, not
    # rejected: see api.validate.KNOWN_FIELDS for why.
    stray_layer = unknown_fields(raw, KNOWN_LAYER_FIELDS)

    # `use_references` is a boolean OR a list of reference ids. All-or-nothing
    # stopped being enough the moment references acquired kinds: a pack carrying
    # a hero portrait AND a subject-free location plate needs its background
    # layer to see the plate and NOT the portrait, which no boolean can say.
    use_refs = raw.get("use_references")
    selected_ids: list[str] | None = None
    if use_refs is None:
        use_refs = USE_REFERENCES_BY_DEFAULT.get(role, False)
    elif isinstance(use_refs, bool):
        pass
    elif isinstance(use_refs, list):
        if not use_refs:
            raise WisError(
                "invalid_request",
                f"{field}.use_references is an empty list; use false to mean "
                "'no conditioning' and say so explicitly",
                field=f"{field}.use_references",
            )
        for item in use_refs:
            if not isinstance(item, str) or not item.strip():
                raise WisError(
                    "invalid_request",
                    f"{field}.use_references must be a boolean or a list of "
                    "reference_images[].id strings",
                    field=f"{field}.use_references",
                )
        selected_ids = list(dict.fromkeys(use_refs))
        use_refs = True
    else:
        raise WisError(
            "invalid_request",
            f"{field}.use_references must be a boolean or a list of "
            "reference_images[].id strings",
            field=f"{field}.use_references",
        )

    if use_refs and not pack_references:
        # Explicitly asking to be conditioned on images the pack does not carry
        # is a caller mistake, and silently ignoring it is the failure shape
        # that cost a day of believing in a protection that was not there.
        raise WisError(
            "invalid_request",
            f"{field}.use_references is true but the pack carries no reference_images",
            field=f"{field}.use_references",
        )

    # An id naming nothing is the same mistake wearing a different hat: it
    # conditions the layer on nothing, silently. Raised here, while the pack body
    # is being validated and before any job row exists, so an unknown id refuses
    # the whole pack at submit with no GPU spent -- rather than at layer 4 of 5,
    # which is the worst of both. Distinct from the RUNTIME policy overrule,
    # which is deliberately not a rejection because there the card is already
    # spent and a weaker layer beats no pack.
    if selected_ids is not None:
        available = {r.get("id") for r in pack_references if r.get("id")}
        missing = [i for i in selected_ids if i not in available]
        if missing:
            known = ", ".join(sorted(available)) or "none of the pack's references carry an id"
            raise WisError(
                "invalid_request",
                f"{field}.use_references names reference id(s) the pack does not "
                f"carry: {', '.join(missing)}; available: {known}",
                field=f"{field}.use_references",
            )

    background = raw.get("background")
    if background is None:
        background = "transparent" if role in TRANSPARENT_BY_DEFAULT else "opaque"

    # `output_format` is the pack spelling of `format`; both are accepted.
    fmt = raw.get("output_format", raw.get("format", "png"))

    content_constraints = raw.get("content_constraints")
    if content_constraints is None and role in SUBJECT_FREE_BY_DEFAULT and background == "transparent":
        # The defect this whole check exists for: an overlay layer that shipped
        # with the hero character in it and passed every numeric gate.
        content_constraints = {"forbid_subjects": True}
    content_constraints = validate_content_constraints(content_constraints, f"{field}.content_constraints")
    # `forbid_subject` and `forbid_prominent_subjects` are the constraints that
    # belong on the OPAQUE plate:
    # it names the pack's hero and forbids that hero appearing in the background
    # as well as the foreground. Everything else here is the overlay rule and
    # still makes no sense on a scene. The server never supplies the name -- only
    # the client knows who the pack is about.
    if background != "transparent" and set(content_constraints) - {"forbid_subject", "forbid_prominent_subjects"}:
        raise WisError(
            "invalid_request",
            "content_constraints are only meaningful on a transparent layer, "
            "apart from forbid_subject",
            field=f"{field}.content_constraints",
        )

    body = {
        "prompt": raw.get("prompt"),
        "negative_prompt": raw.get("negative_prompt"),
        "width": width,
        "height": height,
        "background": background,
        "layer_role": role,
        "format": fmt,
        "max_attempts": raw.get("attempts_max", raw.get("max_attempts", 2)),
        "alpha_constraints": raw.get("alpha_constraints"),
        "seed": raw.get("seed"),
        "steps": raw.get("steps"),
        "guidance": raw.get("guidance"),
        "priority": pack_priority,
        "metadata": raw.get("metadata"),
    }
    if raw.get("model") or pack_model:
        body["model"] = raw.get("model") or pack_model
    body = {k: v for k, v in body.items() if v is not None}

    try:
        normalized = validate_create(body)
    except WisError as exc:
        # Re-point the error at the layer that carries the offending field, so
        # "prompt is required" names which of the four layers is missing it.
        exc.field = f"{field}.{exc.field}" if exc.field else field
        raise

    normalized["content_constraints"] = content_constraints
    normalized["role"] = role
    # `validate_create` does not carry `model` through -- on the /v1/images path
    # the route owns model selection and never reads it back off the normalized
    # body. On this path nothing else was carrying it, so a per-layer `model`
    # was accepted, validated, and then silently discarded: every layer ran on
    # the pack-level model or the default, while the spec promised a layer could
    # override it. Found 2026-09-05, the day the consumer started sending one.
    if body.get("model"):
        normalized["model"] = body["model"]
    if stray_layer:
        normalized.setdefault("service_notes", []).append(
            f"unrecognised field(s) ignored on this layer: {', '.join(stray_layer)}; "
            "nothing reads them, so anything they were meant to configure did not happen"
        )
    # A role on REFERENCES_OVERRULED_ROLES gets no conditioning however the layer
    # asked -- see wis_common.layers. Recorded as `references_withheld` rather
    # than dropped quietly, so the layer report says it happened.
    # The selection this layer asked for, before policy: all of them, or the
    # ones it named. Policy is then applied to what it would actually see --
    # a layer selecting only the scenery plate is judged on the plate, not on
    # the hero portrait sitting unselected in the same pack.
    selection = list(pack_references)
    if selected_ids is not None:
        selection = [r for r in pack_references if r.get("id") in set(selected_ids)]

    overruled = references_overruled(role, use_refs, selection)
    normalized["use_references"] = bool(use_refs and selection and not overruled)
    # Each layer gets its own copy on disk, exactly as a standalone job would.
    normalized["reference_images"] = list(selection) if normalized["use_references"] else []
    normalized["references_withheld"] = (
        len(selection) if (overruled and selection) else 0
    )
    normalized["references_applied"] = len(normalized["reference_images"])
    normalized["references_withheld_reason"] = (
        "overruled" if overruled else
        ("not_default_for_role" if normalized["references_withheld"] else None)
    )
    if selected_ids is not None:
        normalized["references_selected"] = selected_ids
    return normalized


def _validate_composite(raw, roles: set[str]) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise WisError("invalid_request", "composite must be an object", field="composite")

    preview = raw.get("preview", True)
    if not isinstance(preview, bool):
        raise WisError("invalid_request", "composite.preview must be a boolean", field="composite.preview")

    order = raw.get("order")
    if order is None:
        order = [r for r in DEFAULT_COMPOSITE_ORDER if r in roles]
    else:
        if not isinstance(order, list) or not all(isinstance(o, str) for o in order):
            raise WisError("invalid_request", "composite.order must be an array of role names",
                           field="composite.order")
        unknown = [o for o in order if o not in roles]
        if unknown:
            raise WisError(
                "invalid_request",
                f"composite.order names roles this pack does not contain: {', '.join(unknown)}",
                field="composite.order",
            )
        if len(set(order)) != len(order):
            raise WisError("invalid_request", "composite.order repeats a role", field="composite.order")

    return {"preview": preview, "order": order}
