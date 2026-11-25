"""Producing genuine RGBA (spec 7.1).

Two honest routes, chosen by layer role, and no chroma keying anywhere:

  * Subject layers (`foreground`, and any transparent layer without a role) go
    through a real matting model. Alpha comes from the segmentation network, not
    from a colour test, and edges get proper colour decontamination.

  * Emissive layers (`effects`, `front`) are rain, glow, embers and bokeh --
    things no segmentation model can outline. They are generated as light on a
    black void and converted from additive to straight alpha. That is a
    physically correct premultiplied-to-straight conversion of emissive light,
    not a key: no colour range is thresholded and nothing is "removed".

Both routes end with transparent regions at exactly alpha 0, RGB carried out
into those regions so bilinear sampling cannot pull a halo, and a soft edge
falloff so nothing important touches the canvas edge.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# Alpha below this is treated as fully empty, above it as fully solid.
EMPTY_EPS = 2 / 255.0
SOLID_EPS = 253 / 255.0


# --------------------------------------------------------------------------
# Subject route
# --------------------------------------------------------------------------
def matte_to_rgba(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Combine an RGB plate and a soft matte into decontaminated RGBA.

    `rgb`   uint8 H x W x 3, the opaque generation.
    `alpha` float32 H x W in 0..1, straight from the matting model.
    """
    alpha = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    foreground = decontaminate(rgb, alpha)
    out = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    out[:, :, :3] = foreground
    out[:, :, 3] = np.round(alpha * 255).astype(np.uint8)
    return out


def decontaminate(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Remove backdrop colour bleed from partially transparent edge pixels.

    For an observed pixel C = a*F + (1-a)*B, we estimate the local backdrop B
    from nearby fully-transparent pixels and solve for the true foreground F.
    This is standard alpha-matting decontamination -- it is what removes the
    white/grey fringe the consumer rejects. It is not a chroma key: B is
    measured per-pixel from the image, never assumed to be a fixed colour.
    """
    rgbf = rgb.astype(np.float32)
    background = _estimate_background(rgbf, alpha)

    a = alpha[:, :, None]
    edge = (alpha > EMPTY_EPS) & (alpha < SOLID_EPS)
    if not edge.any():
        return rgb

    with np.errstate(divide="ignore", invalid="ignore"):
        solved = (rgbf - (1.0 - a) * background) / np.maximum(a, 1e-3)

    out = rgbf.copy()
    mask = edge[:, :, None]
    out = np.where(mask, np.clip(solved, 0.0, 255.0), out)
    return out.astype(np.uint8)


def _estimate_background(rgbf: np.ndarray, alpha: np.ndarray, radius: int = 24) -> np.ndarray:
    """Blur the image weighted towards transparent pixels to estimate the plate."""
    # Only near-fully-transparent pixels are allowed to describe the backdrop.
    # A plain (1 - alpha) weight lets the subject bleed into its own background
    # estimate, which under-corrects the very edge pixels we care about.
    weight = np.clip(1.0 - alpha / 0.15, 0.0, 1.0).astype(np.float32)
    if weight.max() < 1e-3:
        # Nothing transparent to learn from; fall back to the image median.
        median = np.median(rgbf.reshape(-1, 3), axis=0)
        return np.broadcast_to(median.astype(np.float32), rgbf.shape).copy()

    weighted = rgbf * weight[:, :, None]
    blurred_num = _box_blur(weighted, radius)
    blurred_den = _box_blur(weight[:, :, None], radius)
    estimate = blurred_num / np.maximum(blurred_den, 1e-4)

    # Where no transparent pixel was in range, use the global backdrop colour.
    confident = blurred_den[:, :, 0] > 0.02
    if not confident.all():
        sample = rgbf[alpha < 0.05]
        fallback = sample.mean(axis=0) if len(sample) else np.median(rgbf.reshape(-1, 3), axis=0)
        estimate[~confident] = fallback
    return estimate


def _box_blur(array: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur via cumulative sums; fast and dependency-free."""
    if radius < 1:
        return array
    padded = np.pad(array, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    cumulative = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    cumulative = np.pad(cumulative, ((1, 0), (1, 0), (0, 0)), mode="constant")
    size = 2 * radius + 1
    h, w = array.shape[:2]
    total = (
        cumulative[size:size + h, size:size + w]
        - cumulative[0:h, size:size + w]
        - cumulative[size:size + h, 0:w]
        + cumulative[0:h, 0:w]
    )
    return total / float(size * size)


# --------------------------------------------------------------------------
# Emissive route
# --------------------------------------------------------------------------
def emissive_to_rgba(rgb: np.ndarray, gain: float = 1.0, floor: float = 0.02,
                     knee: float = 0.85) -> np.ndarray:
    """Convert light-on-black into straight alpha.

    Emissive elements are already premultiplied by their own intensity against a
    black void, so their coverage is their luminance. We recover straight alpha
    and unpremultiply the colour, then subtract a small floor so the void is
    exactly 0 rather than near-zero (spec 7.1.2).
    """
    rgbf = rgb.astype(np.float32) / 255.0
    # Perceptual luminance, but let a saturated single channel carry its own weight.
    luma = 0.2126 * rgbf[:, :, 0] + 0.7152 * rgbf[:, :, 1] + 0.0722 * rgbf[:, :, 2]
    peak = rgbf.max(axis=2)
    coverage = np.maximum(luma, peak * 0.85)

    alpha = np.clip((coverage - floor) / max(1e-4, 1.0 - floor), 0.0, 1.0) * gain
    # Soft knee so bright cores go fully solid without hard-clipping mid tones.
    alpha = np.clip(alpha / knee, 0.0, 1.0)
    alpha = np.where(alpha < EMPTY_EPS, 0.0, alpha)

    with np.errstate(divide="ignore", invalid="ignore"):
        colour = rgbf / np.maximum(alpha[:, :, None], 1e-3)
    colour = np.clip(colour, 0.0, 1.0)
    colour = np.where(alpha[:, :, None] > 0, colour, 0.0)

    out = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    out[:, :, :3] = np.round(colour * 255).astype(np.uint8)
    out[:, :, 3] = np.round(alpha * 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# Shared finishing
# --------------------------------------------------------------------------
def bleed_colour(rgba: np.ndarray, iterations: int = 6) -> np.ndarray:
    """Extend RGB outward into fully transparent pixels.

    A renderer sampling this texture bilinearly blends neighbouring texels; if
    the transparent side is black, the subject picks up a dark halo. Carrying
    the edge colour outward removes that without changing a single alpha value.
    """
    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.float32)
    known = out[:, :, 3] > 0

    for _ in range(iterations):
        if known.all():
            break
        weight = known.astype(np.float32)[:, :, None]
        summed = _box_blur(rgb * weight, 1)
        counts = _box_blur(weight, 1)
        filled = summed / np.maximum(counts, 1e-4)
        newly = (counts[:, :, 0] > 1e-3) & (~known)
        rgb[newly] = filled[newly]
        known = known | newly

    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return out


def edge_falloff(rgba: np.ndarray, margin: int, feather: int | None = None) -> np.ndarray:
    """Fade alpha to 0 within `margin` px of the canvas edge.

    Guarantees `border_alpha_mean` is ~0 and that parallax movement cannot tear
    an element off the edge (spec 6).
    """
    if margin <= 0:
        return rgba
    h, w = rgba.shape[:2]
    feather = feather if feather is not None else margin
    ramp_y = np.ones(h, dtype=np.float32)
    ramp_x = np.ones(w, dtype=np.float32)
    edge = np.linspace(0.0, 1.0, max(1, feather), dtype=np.float32)
    edge = edge * edge * (3 - 2 * edge)  # smoothstep
    ramp_y[:feather] = edge
    ramp_y[-feather:] = edge[::-1]
    ramp_x[:feather] = edge
    ramp_x[-feather:] = edge[::-1]

    mask = np.minimum(ramp_y[:, None], ramp_x[None, :])
    out = rgba.copy()
    out[:, :, 3] = np.round(out[:, :, 3].astype(np.float32) * mask).astype(np.uint8)
    return out


def clean_alpha(rgba: np.ndarray, min_alpha: int = 3) -> np.ndarray:
    """Snap near-zero alpha to exactly 0 (spec 7.1.2)."""
    out = rgba.copy()
    a = out[:, :, 3]
    a[a < min_alpha] = 0
    out[:, :, 3] = a
    return out


def crop_to_content(rgba: np.ndarray, pad: int = 2) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Tight-crop to visible pixels so the subject can be recomposed."""
    visible = rgba[:, :, 3] > 8
    if not visible.any():
        return rgba, (0, 0, rgba.shape[1], rgba.shape[0])
    rows = np.flatnonzero(visible.any(axis=1))
    cols = np.flatnonzero(visible.any(axis=0))
    y1 = max(0, int(rows[0]) - pad)
    y2 = min(rgba.shape[0], int(rows[-1]) + 1 + pad)
    x1 = max(0, int(cols[0]) - pad)
    x2 = min(rgba.shape[1], int(cols[-1]) + 1 + pad)
    return rgba[y1:y2, x1:x2], (x1, y1, x2, y2)


def compose_on_canvas(cutout: np.ndarray, canvas_w: int, canvas_h: int, placement: dict) -> np.ndarray:
    """Scale a cutout and paste it onto a transparent full-size canvas."""
    image = Image.fromarray(cutout, "RGBA").resize(
        (placement["width"], placement["height"]), Image.LANCZOS
    )
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    canvas.paste(image, (placement["left"], placement["top"]))
    return np.array(canvas)


def force_opaque(rgb_or_rgba: np.ndarray) -> np.ndarray:
    """An opaque request must return alpha exactly 255 everywhere (spec 6)."""
    if rgb_or_rgba.shape[2] == 4:
        out = rgb_or_rgba.copy()
        out[:, :, 3] = 255
        return out
    out = np.zeros((*rgb_or_rgba.shape[:2], 4), dtype=np.uint8)
    out[:, :, :3] = rgb_or_rgba
    out[:, :, 3] = 255
    return out
