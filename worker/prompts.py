"""Prompt handling (spec 7.3).

The caller's prompt is passed through verbatim. This module only adds its own
conditioning around it, and -- when the prompt genuinely exceeds the text
encoder's window -- compresses it rather than dropping the tail, because the
layer role and the "no background" instruction usually live at the end.
"""
from __future__ import annotations

import json
import logging
import re

import httpx

from wis_common.config import cfg
from worker import gpu

log = logging.getLogger("wis.prompts")

# The plate a subject is generated against before matting. Deliberately a
# desaturated slate blue-grey: it mattes cleanly, and it sits outside both
# fake-transparency detector bands (not neutral-light r>118, not near-black
# r,g,b<38), so any residual edge contamination cannot trip the consumer's gate.
MATTING_PLATE_HINT = (
    "the subject is fully isolated against a plain, empty, evenly lit slate blue-grey "
    "backdrop with no scenery, no props, no floor line and no cast shadow; "
    "clean crisp separation between the subject and the backdrop on every edge"
)

EMISSIVE_PLATE_HINT = (
    "rendered as bright emissive elements on a pure pitch-black empty void, "
    "nothing but the elements themselves, no scenery, no surfaces, no horizon, "
    "no ambient fill light and no grey haze"
)

SAFE_MARGIN_HINT = (
    "full-frame vertical phone wallpaper composition; keep the entire subject well inside "
    "the frame with generous empty margin on all four sides; nothing may touch or cross "
    "the image edge"
)

# Added on top of any client negative_prompt for transparent jobs (spec 7.3).
TRANSPARENT_NEGATIVE = (
    "checkerboard, checkered pattern, transparency checkerboard, white background, "
    "grey background, gray backdrop, studio backdrop, gradient background, vignette, "
    "border, frame, watermark, text, logo, signature, drop shadow on ground, "
    "cropped at edge, cut off by frame"
)

OPAQUE_NEGATIVE = "watermark, text, logo, signature, border, frame, checkerboard"

# Added for overlay layers only (spec 7.3).
#
# An overlay brief describes atmosphere and names no subject. If the prompt also
# carries a style line -- "high-quality cinematic anime art with crisp ink
# contours, polished cel shading" -- that line is a statement about medium *and
# subject matter*, and on a layer with no subject present it is the strongest
# cue in the prompt. The model resolves the contradiction by inventing a
# character. Compounding it, TRANSPARENT_NEGATIVE bans every way a layer can
# fail to be transparent -- backdrops, borders, watermarks -- and says nothing
# about people. This closes that gap.
#
# It is never applied to `foreground`: that layer *is* the character.
OVERLAY_NEGATIVE = (
    "person, people, human, face, portrait, eyes, hands, body, character, figure, "
    "silhouette of a person, animal, creature, building, architecture, landscape, scenery"
)

ROLE_HINTS = {
    "background": (
        "This is the BACKGROUND PLATE layer: a complete, full-bleed scene with no hero "
        "character and no isolated subject. Fill the entire frame edge to edge."
    ),
    "effects": (
        "This is the mid-depth EFFECTS layer: only atmosphere -- particles, rain, mist, "
        "glow, light streaks, embers. No characters, no solid objects, no scenery."
    ),
    "foreground": (
        "This is the FOREGROUND HERO layer: one clearly separated subject and nothing else."
    ),
    "front": (
        "This is the FRONT ACCENT layer: a sparse scattering of small near-camera accents "
        "-- bokeh orbs, petals, flecks, rim glints. Very few elements, mostly empty."
    ),
}


def is_emissive_role(layer_role: str | None) -> bool:
    """effects/front layers are additive light, not a segmentable subject."""
    return layer_role in ("effects", "front")


def build(prompt: str, negative: str | None, background: str, layer_role: str | None,
          tokenizer=None, max_tokens: int = 512) -> dict:
    """Return {prompt, negative_prompt, note} ready for the pipeline."""
    note = None
    body = prompt

    if tokenizer is not None:
        body, note = _fit(body, tokenizer, max_tokens)

    parts = [body]
    role_hint = ROLE_HINTS.get(layer_role or "")
    if role_hint:
        parts.append(role_hint)

    if background == "transparent":
        parts.append(EMISSIVE_PLATE_HINT if is_emissive_role(layer_role) else MATTING_PLATE_HINT)
        parts.append(SAFE_MARGIN_HINT)

    neg_parts = [negative, TRANSPARENT_NEGATIVE if background == "transparent" else OPAQUE_NEGATIVE]
    if background == "transparent" and is_emissive_role(layer_role):
        neg_parts.append(OVERLAY_NEGATIVE)
    neg_parts = [p for p in neg_parts if p]

    return {
        "prompt": "\n\n".join(p for p in parts if p),
        "negative_prompt": ", ".join(neg_parts),
        "note": note,
    }


def count_tokens(text: str, tokenizer) -> int:
    return len(tokenizer(text, add_special_tokens=True)["input_ids"])


def _fit(text: str, tokenizer, max_tokens: int) -> tuple[str, str | None]:
    """Compress an over-long prompt without losing its tail."""
    # Leave headroom for the conditioning this module appends.
    budget = max(64, int(max_tokens * 0.72))
    if count_tokens(text, tokenizer) <= budget:
        return text, None

    compressed = _compress_with_llm(text, budget)
    if compressed and count_tokens(compressed, tokenizer) <= budget:
        return compressed, (
            "prompt exceeded the text encoder window and was compressed by the service; "
            "all layer-role and transparency instructions were preserved"
        )

    # No LLM available: keep the head and the whole tail rather than truncating.
    return _head_tail(text, tokenizer, budget), (
        "prompt exceeded the text encoder window; the service kept the opening and the "
        "full closing instructions and condensed the middle"
    )


def _head_tail(text: str, tokenizer, budget: int) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) < 3:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        keep_head = int(budget * 0.5)
        keep_tail = budget - keep_head - 8
        return (
            tokenizer.decode(ids[:keep_head], skip_special_tokens=True)
            + " ... "
            + tokenizer.decode(ids[-keep_tail:], skip_special_tokens=True)
        )

    # Grow from both ends until the budget is spent, so the final instructions
    # (which carry the layer role) always survive.
    head: list[str] = []
    tail: list[str] = []
    lo, hi = 0, len(sentences) - 1
    take_tail = True
    while lo <= hi:
        candidate = sentences[hi] if take_tail else sentences[lo]
        trial = " ".join(head + ["..."] + list(reversed(tail + [candidate] if take_tail else tail)))
        probe = " ".join(head + ([candidate] if not take_tail else [])) + " ... " + " ".join(
            reversed(tail + ([candidate] if take_tail else []))
        )
        if count_tokens(probe, tokenizer) > budget:
            break
        if take_tail:
            tail.append(candidate)
            hi -= 1
        else:
            head.append(candidate)
            lo += 1
        take_tail = not take_tail

    return (" ".join(head) + " ... " + " ".join(reversed(tail))).strip()


def _compress_with_llm(text: str, budget: int) -> str | None:
    if not cfg.OLLAMA_URL or not cfg.PROMPT_CONDENSE_MODEL:
        return None
    instruction = (
        "Condense the following image-generation prompt so it fits in roughly "
        f"{int(budget * 0.7)} words. Keep every concrete visual detail, the layer role, "
        "and all instructions about transparency, backgrounds and framing -- especially "
        "anything at the end. Drop only redundancy. Reply with a JSON object "
        '{"prompt": "..."} and nothing else.\n\nPROMPT:\n' + text
    )
    try:
        resp = httpx.post(
            f"{cfg.OLLAMA_URL.rstrip('/')}/api/generate",
            json={
                "model": cfg.PROMPT_CONDENSE_MODEL,
                "prompt": instruction,
                "stream": False,
                "format": "json",
                "think": False,
                # The text model and FLUX.2 share one 24 GB card and the caller has
                # already loaded the pipeline by the time we get here, so the LLM must
                # not linger: qwen3.5:9b holds ~9.5 GiB, which is more than the ~3.7 GiB
                # of headroom left once FLUX.2 is resident. Freeing it is what keeps the
                # text-encoder pass from OOMing a few seconds later.
                "keep_alive": 0,
                "options": {"temperature": 0.2, "num_predict": 1200},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        body = resp.json()
        raw = (body.get("response") or "").strip() or (body.get("thinking") or "").strip()
        payload = json.loads(raw or "{}")
        value = payload.get("prompt")
        return value if isinstance(value, str) and value.strip() else None
    except Exception:
        log.warning("prompt compression via the text model failed; falling back to head+tail")
        return None
    finally:
        # The caller has FLUX.2 resident already, so the ~9.5 GiB this call just
        # pulled onto the card has to go back before the text-encoder pass.
        gpu.ensure_free("the text-encoder pass")
