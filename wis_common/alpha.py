"""Alpha-channel metrics and role envelopes.

This is a literal implementation of WIS spec section 7.2. The consumer runs the
same gates on its side, so the definitions here are deliberately mechanical:
if a layer passes here it must pass there.

Shared by the worker (which validates and retries) and by the acceptance tests.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Role envelopes (spec 7.2 defaults table). A value of None means "no bound".
# --------------------------------------------------------------------------
ROLE_ENVELOPES: dict[str, dict[str, float]] = {
    "foreground": {
        "alpha_mean_min": 0.015,
        "alpha_mean_max": 0.55,
        "alpha_mean_max_full_canvas": 0.32,
        "visible_coverage_max": 0.78,
        "strong_coverage_max": 0.68,
        "opaque_coverage_max": 0.50,
        "border_alpha_mean_max": 0.035,
        "dark_frame_coverage_max": 0.06,
        "fake_transparency_coverage_max": 0.22,
    },
    "effects": {
        "alpha_mean_min": 0.0015,
        "alpha_mean_max": 0.16,
        "alpha_mean_max_full_canvas": 0.045,
        "visible_coverage_max": 0.48,
        "strong_coverage_max": 0.24,
        "opaque_coverage_max": 0.06,
        "border_alpha_mean_max": 0.022,
        "dark_frame_coverage_max": 0.025,
        "fake_transparency_coverage_max": 0.10,
    },
    "front": {
        "alpha_mean_min": 0.0004,
        "alpha_mean_max": 0.06,
        "alpha_mean_max_full_canvas": 0.022,
        "visible_coverage_max": 0.30,
        "strong_coverage_max": 0.14,
        "opaque_coverage_max": 0.035,
        "border_alpha_mean_max": 0.018,
        "dark_frame_coverage_max": 0.025,
        "fake_transparency_coverage_max": 0.08,
    },
}

# A transparent layer with no role hint gets the loosest sane envelope.
DEFAULT_TRANSPARENT_ROLE = "foreground"

# Roles whose layers hold loose material and must contain no subject at all.
# `foreground` is never one of them -- that layer *is* the character.
SUBJECT_FREE_ROLES = ("effects", "front")

# Constraint keys the client may override via `alpha_constraints`.
CONSTRAINT_KEYS = (
    "alpha_mean_min",
    "alpha_mean_max",
    "alpha_mean_max_full_canvas",
    "visible_coverage_max",
    "strong_coverage_max",
    "opaque_coverage_max",
    "border_alpha_mean_max",
    "dark_frame_coverage_max",
    "fake_transparency_coverage_max",
    "bbox_area_min",
    "bbox_area_max",
    "bbox_height_min_frac",
    "bbox_height_max_frac",
    "bbox_width_min_frac",
)

# Which metric each constraint is checked against, and the direction.
_CHECKS = [
    # (constraint key, metric key, "min" | "max")
    ("alpha_mean_min", "mean", "min"),
    ("alpha_mean_max", "mean", "max"),
    ("visible_coverage_max", "visible_coverage", "max"),
    ("strong_coverage_max", "strong_coverage", "max"),
    ("opaque_coverage_max", "opaque_coverage", "max"),
    ("border_alpha_mean_max", "border_alpha_mean", "max"),
    # `dark_frame_coverage_max` is NOT here: it is checked positionally by
    # `dark_frame_convicts`, not as a plain maximum on the aggregate.
    ("fake_transparency_coverage_max", "fake_transparency_coverage", "max"),
    ("bbox_area_min", "bbox_area_frac", "min"),
    ("bbox_area_max", "bbox_area_frac", "max"),
    ("bbox_height_min_frac", "bbox_height_frac", "min"),
    ("bbox_height_max_frac", "bbox_height_frac", "max"),
    ("bbox_width_min_frac", "bbox_width_frac", "min"),
]


def resolve_constraints(layer_role: str | None, overrides: dict | None) -> dict:
    """Role defaults, with any explicit client field taking precedence (spec 7.2)."""
    role = layer_role if layer_role in ROLE_ENVELOPES else DEFAULT_TRANSPARENT_ROLE
    resolved = dict(ROLE_ENVELOPES[role])
    for key, value in (overrides or {}).items():
        if key in CONSTRAINT_KEYS and value is not None:
            resolved[key] = float(value)
    return resolved


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_metrics(rgba: np.ndarray) -> dict:
    """Compute every spec-7.2 metric over a full H x W x 4 uint8 image."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("compute_metrics expects an H x W x 4 RGBA array")

    h, w = rgba.shape[:2]
    total = float(h * w)
    a = rgba[:, :, 3].astype(np.float32)
    r = rgba[:, :, 0].astype(np.int16)
    g = rgba[:, :, 1].astype(np.int16)
    b = rgba[:, :, 2].astype(np.int16)

    mean = float(a.mean() / 255.0)
    visible = a > 8
    visible_coverage = float(visible.sum() / total)
    strong_coverage = float((a > 64).sum() / total)
    opaque_coverage = float((a > 200).sum() / total)

    # Border ring: width max(16, round(min(W,H) * 0.025)).
    ring = max(16, int(round(min(w, h) * 0.025)))
    ring = min(ring, max(1, min(w, h) // 2))
    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[:ring, :] = True
    ring_mask[-ring:, :] = True
    ring_mask[:, :ring] = True
    ring_mask[:, -ring:] = True
    border_alpha_mean = float(a[ring_mask].mean() / 255.0) if ring_mask.any() else 0.0

    # Bounding box of the visible region.
    if visible.any():
        rows = np.flatnonzero(visible.any(axis=1))
        cols = np.flatnonzero(visible.any(axis=0))
        y1, y2 = int(rows[0]), int(rows[-1])
        x1, x2 = int(cols[0]), int(cols[-1])
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
    else:
        x1 = y1 = x2 = y2 = 0
        bw = bh = 0

    full_canvas_bbox = bool(bw >= 0.92 * w and bh >= 0.92 * h)

    # fake_transparency_coverage: among semi-transparent pixels, how many look
    # like a painted checkerboard or a grey/white matte plate.
    semi = (a > 16) & (a < 245)
    semi_count = int(semi.sum())
    neutral_light = (np.abs(r - g) < 24) & (np.abs(g - b) < 24) & (r > 118)
    checker_cyan = (g > 130) & (b > 130) & (r < 190) & (np.abs(g - b) < 55)
    fake_mask = semi & (neutral_light | checker_cyan)
    fake_count = int(fake_mask.sum())
    # Spec grammar scopes the denominator to the semi-transparent band.
    fake_transparency_coverage = float(fake_count / semi_count) if semi_count else 0.0
    # Reported alongside as a diagnostic: the same numerator over the whole canvas.
    fake_transparency_pixel_frac = float(fake_count / total)

    # dark_frame_coverage: an opaque near-black border hugging the bbox edge.
    #
    # Also measured PER EDGE, because the aggregate cannot tell a surviving
    # backdrop from a subject standing on something. See `dark_frame_convicts`
    # for what the four numbers are for and the measurement that forced them.
    band = max(12, int(round(min(w, h) * 0.018)))
    dark_frame_coverage = 0.0
    dark_frame_edges = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    if bw > 0 and bh > 0:
        inner = np.zeros((h, w), dtype=bool)
        inner[y1:y2 + 1, x1:x2 + 1] = True
        core = np.zeros((h, w), dtype=bool)
        cy1, cy2 = y1 + band, y2 - band
        cx1, cx2 = x1 + band, x2 - band
        if cy2 > cy1 and cx2 > cx1:
            core[cy1:cy2 + 1, cx1:cx2 + 1] = True
        frame = inner & ~core
        frame_count = int(frame.sum())
        if frame_count:
            dark = (a > 180) & (r < 38) & (g < 38) & (b < 38)
            dark_frame_coverage = float((frame & dark).sum() / frame_count)
            # Top and bottom are the full-width bands. The flanks are measured
            # over the UPPER HALF of the bbox only -- the part of a side a
            # backdrop must occupy and a subject's base cannot reach.
            #
            # Not a detail, and the first version of this fix got it wrong. Run
            # the flanks over the full bbox height and they read the plinth a
            # second time: on the consumer's subject cut-out
            # (img_qkadzf663nu53lwhetoallrk7h) that gave left 0.0704 / right
            # 0.0701 against a 0.06 bound with top at exactly 0.0000, convicting
            # it by the both-sides rule -- the plinth false positive rebuilt
            # inside its own fix. Profiling the flanks in ten slabs showed why:
            # the top eight are entirely EMPTY (visible fraction 0.000) and all
            # the darkness is in the bottom two, where a seated statue's base
            # widens to the bbox edge. Over the upper half both read 0.0000.
            #
            # The trade this makes explicit: a backdrop confined to the lower
            # half is indistinguishable from a plinth by geometry, and is let
            # through. That is the same trade the bottom edge already makes.
            flank_y2 = min(cy2, y1 + max(bh // 2, 1))
            spans = {
                "top": (slice(y1, min(cy1, y2 + 1)), slice(x1, x2 + 1)),
                "bottom": (slice(max(cy2 + 1, y1), y2 + 1), slice(x1, x2 + 1)),
                "left": (slice(cy1, flank_y2 + 1), slice(x1, min(cx1, x2 + 1))),
                "right": (slice(cy1, flank_y2 + 1), slice(max(cx2 + 1, x1), x2 + 1)),
            }
            for name, (sy, sx) in spans.items():
                side = np.zeros((h, w), dtype=bool)
                side[sy, sx] = True
                side &= frame
                side_count = int(side.sum())
                if side_count:
                    dark_frame_edges[name] = round(
                        float((side & dark).sum() / side_count), 6)

    return {
        "mean": round(mean, 6),
        "visible_coverage": round(visible_coverage, 6),
        "strong_coverage": round(strong_coverage, 6),
        "opaque_coverage": round(opaque_coverage, 6),
        "border_alpha_mean": round(border_alpha_mean, 6),
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": bw, "h": bh},
        "bbox_area_frac": round(float(bw * bh) / total, 6),
        "bbox_width_frac": round(bw / float(w), 6),
        "bbox_height_frac": round(bh / float(h), 6),
        "full_canvas_bbox": full_canvas_bbox,
        "fake_transparency_coverage": round(fake_transparency_coverage, 6),
        "fake_transparency_pixel_frac": round(fake_transparency_pixel_frac, 6),
        "dark_frame_coverage": round(dark_frame_coverage, 6),
        "dark_frame_edges": dark_frame_edges,
    }


def effective_bounds(constraints: dict, metrics: dict) -> dict:
    """Apply the full-canvas tightening of alpha_mean_max (spec 7.2)."""
    bounds = dict(constraints)
    if metrics.get("full_canvas_bbox"):
        tight = constraints.get("alpha_mean_max_full_canvas")
        if tight is not None:
            current = bounds.get("alpha_mean_max")
            bounds["alpha_mean_max"] = tight if current is None else min(current, tight)
    return bounds


# `fake_transparency_coverage` is a false-positive machine on legitimately
# grey-white content -- rain, mist, fog, snow, ash score 0.15-0.21 against a
# 0.08-0.10 ceiling and are rejected while being exactly right. It is never
# allowed to reject a layer on its own; one of these must corroborate it.
FAKE_TRANSPARENCY_METRIC = "fake_transparency_coverage"
FAKE_CORROBORATION_MEAN = 0.30

# A full-canvas bbox corroborates a grey-white reading only when the layer is
# dense enough to actually be a plate. Sparse weather spans the canvas by its
# nature -- rain, mist, ash and snow are *supposed* to reach every edge -- so on
# a layer with almost no alpha in it, "the bbox is the whole canvas" says
# nothing about whether a backdrop was painted.
#
# Measured on a real client effects layer this rule previously rejected:
# fake_transparency 0.5059 with mean 0.0064, border 0.0029, opaque 0.0026,
# dark_frame 0.0 -- 0.6% alpha, i.e. scattered rain, with every direct plate
# signal at zero. It burned a full ~180 s generation attempt. The retry was the
# same content at 0.4270 and passed only because its bbox happened to fall short
# of the canvas edge, which is a coin flip rather than a judgement.
FAKE_CANVAS_MIN_MEAN = 0.05


# --------------------------------------------------------------------------
# What `dark_frame_coverage` is allowed to convict on
# --------------------------------------------------------------------------
# The metric exists to catch an opaque backdrop that survived matting: a layer
# that is supposed to be a cut-out subject on transparency, returned with a
# near-black plate still behind it. The aggregate ratio over the whole ring
# around the bbox cannot do that job, and measurement says it never once did.
#
# Six artifacts, 2026-09-06, aggregate recomputed to the stored value exactly:
#
#   job                             agg     top     bottom  left    right
#   img_qkadzf663nu53lwhetoallrk7h  0.1292  0.0000  0.4230  0.0685  0.0681  rejected
#   img_xdmlrpzjbkixqksde7yf3kqkzj  0.1042  0.0000  0.3509  0.0342  0.0487  rejected
#   img_lbyr5qxp3mqcb3hfrym2suupjf  0.0956  0.0000  0.2919  0.0531  0.0490  rejected
#   img_ab32wow5a5g5azdu26lpm7rpar  0.0920  0.0000  0.2938  0.0469  0.0403  rejected
#   img_76xmbvd5ib2g5pzp3bal5vbeka  0.0533  0.0000  0.1560  0.0348  0.0280  passed
#   img_kratuxhzlvcwv6g6cndkklsw7u  0.0112  0.0002  0.0513  0.0000  0.0000  passed
#
# **Top edge 0.0000 on every row, pass and fail alike.** A backdrop that
# survived matting is behind the subject everywhere except the floor, so it
# darkens the top first and both sides with it. Darkness confined to the bottom
# is the subject standing on something -- a plinth, a contact shadow, ground it
# is lit against. img_kratux is the control that settles it: a layer that PASSES
# the aggregate carries the same signature as the ones that fail, only smaller.
# Both sides of the threshold were being sorted by plinth size.
#
# So the aggregate rejected correctly matted subjects, and the client retried,
# and it rejected them again -- a full generation on the card per turn. The
# worst row is not even a pack layer: it is the subject cut-out every subject
# layer of the pack is then conditioned on, so the false positive was degrading
# the reference that carries identity into everything downstream.
#
# The rule, as the consumer shipped it on their own copy of this gate, where it
# has since convicted a genuine backdrop at top 0.259:
#
#   - the TOP edge alone convicts        -- only a backdrop darkens it
#   - BOTH SIDES together convict        -- a backdrop reaches down both sides
#   - the BOTTOM never convicts, alone or at any magnitude
#
# There is deliberately no aggregate backstop. A layer dark on every edge
# already has a dark top, so a backstop would be code that cannot change an
# outcome, and dead code that looks like a safety net is worse than none.
# `dark_frame_coverage` stays on the record as a reported number.
DARK_FRAME_EDGE_KEYS = ("top", "bottom", "left", "right")


def dark_frame_edges(metrics: dict) -> dict:
    """The four edge readings, tolerating a metrics dict from before they existed."""
    edges = metrics.get("dark_frame_edges") or {}
    return {key: float(edges.get(key) or 0.0) for key in DARK_FRAME_EDGE_KEYS}


def dark_frame_convicts(metrics: dict, bound) -> tuple[bool, float, str]:
    """(convicts, the value to report, which edge did it).

    Falls back to the aggregate only for a metrics dict that predates the edge
    readings -- a stored artifact measured by an older worker, never a fresh one.
    """
    if bound is None:
        return False, 0.0, ""
    if not metrics.get("dark_frame_edges"):
        value = float(metrics.get("dark_frame_coverage") or 0.0)
        return value > bound, value, "aggregate"
    edges = dark_frame_edges(metrics)
    if edges["top"] > bound:
        return True, edges["top"], "top"
    if edges["left"] > bound and edges["right"] > bound:
        return True, max(edges["left"], edges["right"]), "both sides"
    return False, edges["top"], ""


def fake_transparency_corroborated(metrics: dict, bounds: dict) -> bool:
    """Plate evidence that a grey-white reading really is a painted backdrop."""
    if metrics.get("full_canvas_bbox") and (metrics.get("mean") or 0.0) >= FAKE_CANVAS_MIN_MEAN:
        return True
    if (metrics.get("mean") or 0.0) > FAKE_CORROBORATION_MEAN:
        return True
    for ckey, mkey in (("border_alpha_mean_max", "border_alpha_mean"),
                       ("opaque_coverage_max", "opaque_coverage")):
        bound = bounds.get(ckey)
        value = metrics.get(mkey)
        if bound is not None and value is not None and value > bound:
            return True
    # dark_frame corroborates through the same positional rule that lets it
    # convict directly. Not asked for by the consumer, and the same cause: the
    # aggregate was ALSO the evidence that promoted a grey-white reading into a
    # rejection, so leaving this line alone would have fixed the front door and
    # left the plinth convicting through the side one -- on rain and mist layers,
    # which is exactly where `fake_transparency` is already a false-positive
    # machine. Enumerating every use of a cause when fixing one of them is the
    # audit this codebase keeps paying for.
    convicts, _value, _edge = dark_frame_convicts(metrics, bounds.get("dark_frame_coverage_max"))
    return convicts


def evaluate(metrics: dict, constraints: dict) -> tuple[bool, list[dict], float, list[dict]]:
    """Return (satisfied, violations, deviation_score, advisories).

    `deviation_score` is a sum of normalized distances outside each bound, used
    to pick the best attempt when no attempt fully satisfies the envelope.

    An `advisory` is a bound that was exceeded but is not allowed to reject the
    layer by itself. It is reported so the telemetry stays honest, and it is
    excluded from the deviation score so it cannot steer a retry either.
    """
    bounds = effective_bounds(constraints, metrics)
    violations: list[dict] = []
    advisories: list[dict] = []
    score = 0.0

    for ckey, mkey, direction in _CHECKS:
        bound = bounds.get(ckey)
        if bound is None:
            continue
        value = metrics.get(mkey)
        if value is None:
            continue
        if direction == "min" and value < bound:
            deviation = (bound - value) / max(bound, 1e-6)
        elif direction == "max" and value > bound:
            deviation = (value - bound) / max(bound, 1e-6)
        else:
            continue
        entry = {"metric": mkey, "value": value, "bound": bound, "direction": direction}
        violations.append(entry)
        score += deviation

    # dark_frame, positionally. Reported under its own metric name with the edge
    # that convicted, so a reader is never left to guess which of the four the
    # number came from -- the whole defect this replaces was one number standing
    # for four.
    df_bound = bounds.get("dark_frame_coverage_max")
    convicts, df_value, df_edge = dark_frame_convicts(metrics, df_bound)
    if convicts:
        violations.append({
            "metric": "dark_frame_coverage",
            "value": df_value,
            "bound": df_bound,
            "direction": "max",
            "edge": df_edge,
            "edges": dark_frame_edges(metrics),
        })
        score += (df_value - df_bound) / max(df_bound, 1e-6)
    elif df_bound is not None and (metrics.get("dark_frame_coverage") or 0.0) > df_bound:
        # The aggregate is over its ceiling and no edge that means anything is.
        # Reported so the telemetry stays honest and nobody rediscovers the
        # plinth by hand, but it rejects nothing and does not steer a retry.
        advisories.append({
            "metric": "dark_frame_coverage",
            "value": metrics.get("dark_frame_coverage"),
            "bound": df_bound,
            "direction": "max",
            "advisory": True,
            "edges": dark_frame_edges(metrics),
            "note": (
                "the aggregate ring is over its ceiling but the darkness is on the "
                "bottom edge only -- a subject standing on a plinth, ground or its own "
                "contact shadow, not a backdrop that survived matting, which would "
                "darken the top edge first"
            ),
        })

    if len(violations) == 1 and violations[0]["metric"] == FAKE_TRANSPARENCY_METRIC:
        if not fake_transparency_corroborated(metrics, bounds):
            entry = violations.pop()
            entry["advisory"] = True
            entry["note"] = (
                "over its ceiling but not corroborated by any plate evidence; "
                "legitimate grey-white content (rain, mist, fog, snow, ash) reads "
                "the same, so this alone does not reject the layer"
            )
            advisories.append(entry)
            score = 0.0

    return (not violations), violations, round(score, 6), advisories


def is_hopeless(metrics: dict) -> bool:
    """The 'every attempt was unusable' case from spec 7.2.

    An effectively opaque full-canvas plate, or a completely empty image.
    """
    if metrics["mean"] > 0.9 and metrics["full_canvas_bbox"]:
        return True
    if metrics["visible_coverage"] < 1e-6:
        return True
    return False


def opaque_ok(metrics: dict) -> bool:
    """Spec 6: an opaque request must come back with alpha mean >= 0.98."""
    return metrics["mean"] >= 0.98
