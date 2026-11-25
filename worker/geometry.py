"""Sizing contract (spec 6).

The consumer asks for exact pixel dimensions far outside any diffusion training
bucket (1344x2992 is 1:2.226). We generate at the aspect-matched bucket nearest
1 MP and then scale up to the exact size. No centre-crop, no letterbox bars.
"""
from __future__ import annotations

import math

# Diffusion transformers want dimensions on a 16px grid.
GRID = 16


def bucket_for(width: int, height: int, target_pixels: int) -> tuple[int, int]:
    """Aspect-matched generation bucket, snapped to the 16px grid.

    Snapping each axis independently distorts the aspect ratio by up to ~1%, so
    instead we search the grid near the target area and pick the candidate whose
    aspect is closest to the request. That keeps the final upscale isotropic.
    """
    if width * height <= target_pixels:
        return max(GRID, _snap(width)), max(GRID, _snap(height))

    aspect = width / height
    ideal_w = math.sqrt(target_pixels * aspect)

    best: tuple[float, int, int] | None = None
    for steps in range(-6, 7):
        bw = _snap(ideal_w) + steps * GRID
        if bw < GRID:
            continue
        bh = _snap(bw / aspect)
        if bh < GRID:
            continue
        area = bw * bh
        if not (0.80 * target_pixels <= area <= 1.20 * target_pixels):
            continue
        aspect_error = abs((bw / bh) - aspect) / aspect
        area_error = abs(area - target_pixels) / target_pixels
        # Aspect fidelity dominates; area is a mild tiebreak.
        score = aspect_error * 100 + area_error
        if best is None or score < best[0]:
            best = (score, bw, bh)

    if best is None:
        return max(GRID, _snap(ideal_w)), max(GRID, _snap(ideal_w / aspect))
    return best[1], best[2]


def _snap(value: float) -> int:
    return int(round(value / GRID)) * GRID


def safe_margin(width: int, height: int) -> int:
    """Margin that must stay empty on a transparent layer.

    The Android renderer shifts layers by up to ~52 px with parallax, so an
    element flush against the edge visibly tears (spec 6).
    """
    return max(56, int(round(min(width, height) * 0.05)))


def safe_box(width: int, height: int) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) region a transparent layer's content must stay inside."""
    margin = safe_margin(width, height)
    top = max(margin, int(height * 0.055))     # phone clock
    bottom = max(margin, int(height * 0.075))  # navigation bar
    return margin, top, width - margin, height - bottom


# Where a cutout subject should sit, per role, as a fraction of canvas height.
# Chosen to land inside the consumer's subject envelope (spec 7.2):
#   bbox area 0.10-0.72, bbox.h 0.28-0.88 H, bbox.w > 0.18 W.
SUBJECT_TARGET_HEIGHT_FRAC = 0.62
SUBJECT_HEIGHT_BOUNDS = (0.32, 0.84)
SUBJECT_AREA_BOUNDS = (0.11, 0.70)
# The consumer's subject envelope also requires bbox.w > 0.18*W. A tall, narrow
# figure scaled purely by height can miss that, so scaling accounts for both.
SUBJECT_MIN_WIDTH_FRAC = 0.22


def fit_subject(
    content_w: int,
    content_h: int,
    canvas_w: int,
    canvas_h: int,
    target_height_frac: float = SUBJECT_TARGET_HEIGHT_FRAC,
    anchor_y: float = 0.90,
) -> dict:
    """Place a cutout on the full canvas so its bbox satisfies the envelope.

    Returns the scaled size and the top-left paste position. The subject is
    anchored near the bottom (a standing figure stands above the phone UI) and
    is shrunk if it would otherwise cross the safe margin.
    """
    x1, y1, x2, y2 = safe_box(canvas_w, canvas_h)
    avail_w = x2 - x1
    avail_h = y2 - y1

    scale = (canvas_h * target_height_frac) / content_h

    # A narrow subject scaled only by height can fall under the envelope's
    # minimum width, so raise the scale until the width qualifies too.
    min_width = canvas_w * SUBJECT_MIN_WIDTH_FRAC
    if content_w * scale < min_width:
        scale = min_width / content_w

    # Never exceed the safe box in either axis.
    scale = min(scale, avail_w / content_w, avail_h / content_h)

    new_w = max(1, int(round(content_w * scale)))
    new_h = max(1, int(round(content_h * scale)))

    # Honour the area ceiling: shrink further if the bbox would be too large.
    area_frac = (new_w * new_h) / float(canvas_w * canvas_h)
    max_area = SUBJECT_AREA_BOUNDS[1]
    if area_frac > max_area:
        shrink = math.sqrt(max_area / area_frac)
        new_w = max(1, int(round(new_w * shrink)))
        new_h = max(1, int(round(new_h * shrink)))

    # Horizontally centred; vertically anchored so the feet sit at anchor_y.
    left = x1 + (avail_w - new_w) // 2
    baseline = int(canvas_h * anchor_y)
    top = baseline - new_h
    top = max(y1, min(top, y2 - new_h))
    left = max(x1, min(left, x2 - new_w))

    return {"width": new_w, "height": new_h, "left": left, "top": top, "scale": scale}
