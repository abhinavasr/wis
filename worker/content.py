"""Content constraints: the check the alpha envelope cannot do (spec 4.3).

The alpha gates measure *how much* is drawn. They can never measure *what* it
is, and a small figure is cheap in alpha -- the least detectable thing by
measurement and the most obvious thing to a human looking at the wallpaper. Two
layers that shipped with the whole hero character in them passed every numeric
gate (alpha mean 0.0774 against a 0.16 ceiling, and 0.0384 against 0.06).

A statistical detector does not work here: "dense cluster of storm energy" and
"dense cluster shaped like a person" are the same number, and tiled alpha
concentration on known-good and known-bad layers overlaps completely. It is
however an excellent *localiser*, which is what it is used for below.

Three things decide whether this works, and none of them is the model:

1. **Framing.** Asked about the full 1344x2992 plate, where the figure occupies
   ~15% of the frame, every model tested answers "nothing here". Asked about the
   densest 512x512 crop, the same models identify it immediately.
2. **A visible ground.** The layer is mostly transparent; the crop is flattened
   onto a flat mid-dark colour so there is something to look at.
3. **A neutral question.** Naming the allowed contents ("specks, embers,
   droplets, petals") makes the model recite the list back as its description of
   every image, including the one with a face in it. The question names nothing.

There are two constraints here and they are deliberately not unified:

- `forbid_subjects` (plural) is the overlay rule above: no subject of any kind,
  asked neutrally, localised by alpha density.
- `forbid_subject` (singular) names one hero and forbids *that*, on an opaque
  background plate. Every rule above inverts for it, because the layer is a
  different kind of thing. A plate is *required* to contain scenery, buildings
  and incidental people, so the neutral question is worse than useless -- it
  returns false on a plate containing a hero horse, and true on a correct street
  scene with pedestrians. And an opaque plate has no alpha to localise, so the
  densest-tile search returns noise. The consumer measured both on four real
  plates: the named question scored 4/4 where the neutral one scored 1/4.

The check runs between generation attempts, on the CPU, with `keep_alive: 0`.
Nothing stays resident: a VLM competing with FLUX.2 for the 24 GB card would
recreate the exact problem that moved all text generation off this box.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import re
import time

import numpy as np

from wis_common.config import cfg

log = logging.getLogger("wis.content")

# Asked exactly as written. It names nothing that could be recited back.
QUESTION = (
    'Is there a person, face, or character in this image? '
    'Return ONLY JSON: {"person": true or false}'
)

# The named-subject question. The hero description is interpolated verbatim, and
# the answer key is `present` rather than `person` so a model cannot satisfy it
# by answering the overlay question instead.
#
# Every clause here was measured on four real plates (2026-09-04):
#
# - "or any figure closely matching that description" is what makes it work on
#   the strings that actually arrive. The consumer sends an attribute list
#   ("girl with headphones, silver hair, dark jacket, hands in pockets"), and a
#   plate that drew a *different* girl in the same role is still the defect --
#   two characters in the wallpaper. Asked for a literal match, the model said
#   false on exactly that plate because the hair was the wrong colour. With this
#   clause it says true. Attribute mismatch must loosen the question, not void it.
# - "Judge the figure, not the setting" replaces an earlier, stronger sentence
#   ("answer false if this is only a scene or a place...") that suppressed the
#   true answer on the same plate. The weaker guard still returns false on a
#   plate with no hero in it, which is the only thing the guard is for.
# - "prominent" keeps a legitimately populated street from firing: a plate is
#   allowed to contain distant pedestrians, and only a hero-sized figure is the
#   defect. The consumer's fallback string can carry a trailing setting clause
#   ("...standing in rain on a neon street"); the same clause keeps that from
#   being read as a question about the street.
NAMED_QUESTION = (
    'Is {subject} -- or any figure closely matching that description -- present as a '
    'prominent main subject in this image? Judge the figure, not the setting. '
    'Return ONLY JSON: {{"present": true or false}}'
)

# The companion question, for `forbid_prominent_subjects`. It closes the hole the
# named question leaves by design: a plate that drew a *different* character in
# the hero's slot is still a wallpaper with two characters in it, and the named
# question answers false on it -- correctly and uselessly. Measured on the plate
# the named gate let through, plus a clean scenery control: 4/4.
#
# Note what is NOT in it. Every attempt to add "answer false if this is a scene,
# a place, or a crowd of distant figures" suppressed the true answer on plates
# that plainly contain a hero -- twice, with two different phrasings. "Prominent
# main subject" carries that meaning on its own; spelling it out breaks it.
PROMINENT_QUESTION = (
    'Is a person or character depicted as a prominent main subject in this image? '
    'Return ONLY JSON: {"present": true or false}'
)


def named_question(subject: str) -> str:
    return NAMED_QUESTION.format(subject=subject.strip())


_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")


def wanted(constraints: dict | None) -> bool:
    """Whether any content check is asked for."""
    return bool(constraints) and bool(
        constraints.get("forbid_subjects")
        or constraints.get("forbid_prominent_subjects")
        or subject_named(constraints)
    )


def subject_named(constraints: dict | None) -> str:
    """The hero description for the named check, or "" when it is not asked."""
    if not constraints:
        return ""
    value = constraints.get("forbid_subject")
    return value.strip() if isinstance(value, str) else ""


def _ground_rgb() -> tuple[int, int, int]:
    match = _HEX_RE.match(cfg.CONTENT_CROP_GROUND or "")
    value = match.group(1) if match else "3a3a44"
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def densest_tile(alpha: np.ndarray, cols: int, rows: int) -> dict:
    """Reduce the alpha plane to a coarse grid and return its densest cell.

    An area-average block reduction, which is what `ffmpeg
    alphaextract,scale=<cols>:<rows>:flags=area` computes -- done in numpy so
    the check costs no subprocess and no temporary file.
    """
    h, w = alpha.shape[:2]
    cols = max(1, min(cols, w))
    rows = max(1, min(rows, h))

    # Column and row edges, so a canvas whose size is not a multiple of the grid
    # still tiles it exactly rather than dropping a strip.
    x_edges = np.linspace(0, w, cols + 1).round().astype(int)
    y_edges = np.linspace(0, h, rows + 1).round().astype(int)

    grid = np.zeros((rows, cols), dtype=np.float32)
    plane = alpha.astype(np.float32)
    for r in range(rows):
        y0, y1 = y_edges[r], max(y_edges[r] + 1, y_edges[r + 1])
        band = plane[y0:y1]
        for c in range(cols):
            x0, x1 = x_edges[c], max(x_edges[c] + 1, x_edges[c + 1])
            grid[r, c] = band[:, x0:x1].mean()

    r, c = np.unravel_index(int(np.argmax(grid)), grid.shape)
    return {
        "row": int(r),
        "col": int(c),
        "rows": rows,
        "cols": cols,
        "density": round(float(grid[r, c]) / 255.0, 6),
        "cx": int((x_edges[c] + x_edges[c + 1]) // 2),
        "cy": int((y_edges[r] + y_edges[r + 1]) // 2),
    }


def build_crop(rgba: np.ndarray, tile: dict, size: int) -> np.ndarray:
    """A `size` x `size` crop centred on the tile, flattened onto flat ground."""
    h, w = rgba.shape[:2]
    # Clamp to the shorter side: a 512 px crop of a 336 px wide canvas would
    # otherwise come back 512x336, and the model is being asked about a square.
    size = max(16, min(size, h, w))
    half = size // 2

    x0 = int(np.clip(tile["cx"] - half, 0, max(0, w - size)))
    y0 = int(np.clip(tile["cy"] - half, 0, max(0, h - size)))
    patch = rgba[y0:y0 + size, x0:x0 + size]

    a = patch[:, :, 3].astype(np.float32) / 255.0
    ground = np.array(_ground_rgb(), dtype=np.float32)
    flat = patch[:, :, :3].astype(np.float32) * a[:, :, None] + ground * (1.0 - a[:, :, None])
    return np.clip(flat, 0, 255).astype(np.uint8)


def centre_band(rgb: np.ndarray, width_frac: float, height_frac: float,
                max_px: int) -> tuple[np.ndarray, dict]:
    """Crop the tall centre band of an opaque plate and downscale it to send.

    No alpha is consulted: on an opaque plate there is none to consult. The band
    is where a duplicated hero lands, and cropping to it is what makes the model
    answer about the figure instead of describing the street around it.
    """
    from PIL import Image

    h, w = rgb.shape[:2]
    bw = max(16, min(w, int(round(w * width_frac))))
    bh = max(16, min(h, int(round(h * height_frac))))
    x0 = (w - bw) // 2
    y0 = (h - bh) // 2
    band = rgb[y0:y0 + bh, x0:x0 + bw]

    geometry = {"x": int(x0), "y": int(y0), "w": int(bw), "h": int(bh)}
    longest = max(bh, bw)
    if max_px and longest > max_px:
        scale = max_px / float(longest)
        size = (max(16, int(round(bw * scale))), max(16, int(round(bh * scale))))
        band = np.array(Image.fromarray(band, "RGB").resize(size, Image.LANCZOS))
        geometry["sent_w"], geometry["sent_h"] = int(size[0]), int(size[1])
    else:
        geometry["sent_w"], geometry["sent_h"] = int(bw), int(bh)
    return band, geometry


def _encode_png(rgb: np.ndarray) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buffer, format="PNG", optimize=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _ask(model: str, image_b64: str, question: str = QUESTION,
         key: str = "person") -> tuple[bool | None, str | None]:
    """Ask a yes/no question about one image. Returns (answer, error)."""
    import httpx

    options: dict = {"temperature": 0.0, "num_predict": 64}
    if cfg.CONTENT_CHECK_ON_CPU:
        # The image pipeline owns the card. num_gpu=0 keeps this on the CPU, so
        # the check cannot take VRAM away from the model that is mid-pack.
        options["num_gpu"] = 0

    payload = {
        "model": model,
        "prompt": question,
        "images": [image_b64],
        "stream": False,
        "format": "json",
        "think": False,
        "keep_alive": 0,
        "options": options,
    }
    try:
        resp = httpx.post(
            f"{cfg.OLLAMA_URL.rstrip('/')}/api/generate",
            json=payload,
            timeout=cfg.CONTENT_CHECK_TIMEOUT,
        )
    except Exception as exc:  # unreachable runtime
        return None, f"vision runtime unreachable ({type(exc).__name__})"
    if resp.status_code == 404:
        return None, f"model '{model}' is not installed on the vision runtime"
    if resp.status_code >= 400:
        return None, f"vision runtime returned {resp.status_code}"

    body = resp.json()
    raw = (body.get("response") or "").strip() or (body.get("thinking") or "").strip()
    parsed = _parse(raw, key)
    if parsed is None:
        return None, "vision model did not return the requested JSON"
    return parsed, None


def _parse(raw: str, key: str = "person") -> bool | None:
    if not raw:
        return None
    text = raw.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict) and key in value:
            answer = value[key]
            if isinstance(answer, bool):
                return answer
            if isinstance(answer, str):
                return answer.strip().lower() in ("true", "yes", "1")
    return None


def check(rgba: np.ndarray, constraints: dict | None) -> dict:
    """Run whichever content check was asked for, on one attempt.

    The result is always a dict. `checked` is False when the check could not
    run at all -- an unreachable runtime, a model that is not installed, or an
    empty layer. It never rejects in that case: a checker that cannot see is not
    evidence of a defect, and the consumer keeps its own independent pass over
    what actually ships.
    """
    subject = subject_named(constraints)
    prominent = bool((constraints or {}).get("forbid_prominent_subjects"))
    plate_check = bool(subject or prominent)
    result: dict = {"requested": wanted(constraints), "checked": False, "person": None}
    if not result["requested"]:
        return result
    asked = ([("forbid_subject", named_question(subject), subject)] if subject else []) + \
            ([("forbid_prominent_subjects", PROMINENT_QUESTION, None)] if prominent else [])
    result["constraint"] = ("+".join(name for name, _, _ in asked) if plate_check
                           else "forbid_subjects")
    if subject:
        result["subject"] = subject

    alpha = rgba[:, :, 3]
    # An empty layer settles the overlay question without a model. It does not
    # settle the plate questions: that plate is opaque, so "nothing drawn" never
    # happens and an all-zero alpha would mean the caller sent something else.
    if not plate_check and not bool((alpha > 8).any()):
        result["checked"] = True
        result["person"] = False
        result["reason"] = "layer is empty"
        return result

    if not cfg.CONTENT_CHECK_ENABLED:
        result["reason"] = "content checking is disabled on this service"
        return result
    if not cfg.OLLAMA_URL or not cfg.CONTENT_MODEL:
        result["reason"] = "no vision runtime is configured on this service"
        return result

    started = time.monotonic()
    if plate_check:
        crop, band = centre_band(
            rgba[:, :, :3], cfg.CONTENT_BAND_WIDTH_FRAC,
            cfg.CONTENT_BAND_HEIGHT_FRAC, cfg.CONTENT_BAND_MAX_PX,
        )
        result["band"] = band
        image_b64 = _encode_png(crop)
        # Each question costs its own ~11 s pass. They are asked in order and the
        # first `true` stops the rest: one hit is already a rejection, and the
        # attempt is about to be regenerated either way.
        found, error, verdicts = False, None, {}
        for name, question, _ in asked:
            answer, error = _ask(cfg.CONTENT_MODEL, image_b64, question, "present")
            if error is not None:
                break
            verdicts[name] = bool(answer)
            if answer:
                found = True
                result["fired"] = name
                break
        result["verdicts"] = verdicts
    else:
        tile = densest_tile(alpha, cfg.CONTENT_GRID_COLS, cfg.CONTENT_GRID_ROWS)
        crop = build_crop(rgba, tile, cfg.CONTENT_CROP_PX)
        result["tile"] = tile
        result["crop_px"] = int(cfg.CONTENT_CROP_PX)
        found, error = _ask(cfg.CONTENT_MODEL, _encode_png(crop))
    elapsed = round(time.monotonic() - started, 2)

    result.update({"model": cfg.CONTENT_MODEL, "seconds": elapsed})
    if error is not None:
        result["reason"] = error
        log.warning("content check unavailable: %s", error)
        return result

    result["checked"] = True
    # `person` stays the reported field for both constraints: it is what the
    # consumer already branches on, and content_satisfied is derived from it.
    result["person"] = bool(found)
    if found:
        if result.get("fired") == "forbid_subject":
            result["reason"] = f"contained the forbidden subject ({subject})"
        elif result.get("fired") == "forbid_prominent_subjects":
            result["reason"] = "contained a prominent character"
        else:
            result["reason"] = "contained a person"
    if plate_check:
        log.info("plate content check %s subject=%r band=%sx%s verdicts=%s in %.1fs",
                 result["constraint"], subject, result["band"]["sent_w"],
                 result["band"]["sent_h"], result.get("verdicts"), elapsed)
    else:
        log.info(
            "content check tile=(%s,%s) density=%.4f person=%s in %.1fs",
            result["tile"]["row"], result["tile"]["col"], result["tile"]["density"],
            found, elapsed,
        )
    return result


def violated(result: dict) -> bool:
    """True only when the check ran and actually found a subject."""
    return bool(result.get("checked")) and bool(result.get("person"))
