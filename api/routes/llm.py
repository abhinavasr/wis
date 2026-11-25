"""Optional vision and JSON-completion endpoints (spec 9).

Backed by an Ollama runtime. Both return strict JSON: no markdown fences, no
prose. Invalid JSON is retried internally before the endpoint gives up.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import json
import re
import time

import httpx
from fastapi import APIRouter, Depends, Request

from api import jobs
from api.deps import require_key
from wis_common import db, imageio
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.timeutil import now_epoch

router = APIRouter()

INTERNAL_RETRIES = 3
REQUEST_TIMEOUT = 180.0

# Release the LLM the instant it has answered. It shares one 24 GB card with the
# image worker, and a 9B model holds ~9.5 GiB -- against a FLUX.2 job peaking at
# 21.7 GiB there is no room for both. A 45 s keep_alive was long enough to
# overlap a 180 s generation, and did: a client's foreground layer failed with
# `busy: the GPU ran out of memory` on 2026-09-03, the worker logging
# "0.2 GiB free before the text-encoder pass; evicting qwen3.5:9b".
#
# Zero means the next call pays a reload -- a few seconds on a call that already
# takes seconds, against an OOM that fails an entire pack.
KEEP_ALIVE = 0

REQUIRED_PLAN_FIELDS = ("backgroundPlan", "foregroundPlan", "renderPlan")
REQUIRED_RENDER_FIELDS = ("foregroundScale", "foregroundBox", "foregroundAnchorY")

PLAN_INSTRUCTION = """You are planning a 4-layer parallax phone live wallpaper from a reference image.
Study the ACTUAL image. Every field must describe what you really see, never a generic template.

Return ONE JSON object and nothing else, with exactly these keys:
summary (one sentence), subjectCount (integer), subjects, composition, style, palette,
backgroundPlan, effectsPlan, foregroundPlan, renderPlan, layerPromptAddendum.

`subjects` is an ARRAY OF OBJECTS, each with exactly these four string keys:
  name         short label, e.g. "Silver-haired girl"
  role         "hero" for the main character, otherwise "incidental"
  description  what they look like -- hair, clothing, colours, pose
  where        where they sit in the frame, e.g. "centre-left, middle vertical third"
Fill all four. A bare string or a list of names is not acceptable.

`subjects` means CHARACTERS ONLY: people, animals, creatures, robots. Scenery is never
a subject -- not a mountain, a valley, a building, a skyline, a vehicle or a landmark.
If the image contains no character, return `"subjects": []` and `"subjectCount": 0`.
Do not promote scenery to fill the field, and never invent a placeholder. An empty list
is the correct, expected answer for a landscape: a wallpaper whose reference has no
character must not be given one, and naming scenery here is how an invented character
reaches a published image.

renderPlan is an object whose EVERY value is a plain JSON number.
Never a string, and never a CSS-style word: "cover", "contain", "auto", "fill" and
"none" are all invalid. If unsure, give the typical value shown below.

  foregroundScale   number ~1.0-1.6, size multiplier for the hero layer (typical 1.3)
  effectsScale      number ~0.8-1.2 (typical 1.0)
  foregroundBox     number 0-1, the fraction of the canvas HEIGHT the hero occupies
                    (typical 0.62) -- a fraction, not a fit mode
  effectsBox        number 0-1, same meaning for the effects layer (typical 1.0)
  foregroundParallaxX, foregroundParallaxY   PIXELS of shift at full tilt on a
                    1344x2992 canvas, 0-34, never negative. Not a 0-1 fraction:
                    0.2 here means a fifth of one pixel, i.e. no visible motion.
                    USE THE WHOLE RANGE, matched to the depth you can actually
                    see in the image:
                      0-4    flat: a close-up, a portrait on a plain backdrop,
                             anything with no separable depth planes
                      8-16   moderate: a subject standing in a scene
                      22-30  strong: a deep vista, a long street or valley
                             receding to a distant horizon, dramatic layer
                             separation between near and far
                    The upper half is for genuine depth, not reserved. A wide
                    landscape with a far horizon should earn 25 or more; do not
                    settle at 16 for an image that clearly has more depth than
                    a subject standing in a scene.
                    The bands above are for the X value. Y is always SMALLER --
                    roughly a third of X -- because a phone tilts much further
                    left-to-right than it does top-to-bottom. Never set Y equal
                    to X: 16 pairs with about 6, and 28 with about 9.
  effectsParallaxX, effectsParallaxY         same units and range, and roughly
                    half the foreground value -- effects sit at mid-depth.
  foregroundAnchorX, foregroundAnchorY       numbers 0-1 (typical 0.5 and 0.88)
  foregroundPivotX, foregroundPivotY         numbers 0-1 (typical 0.5 and 1.0)
  effectsAnchorX, effectsAnchorY             numbers 0-1 (typical 0.5 and 0.5)
  effectsPivotX, effectsPivotY               numbers 0-1 (typical 0.5 and 0.5)

backgroundPlan describes the full scene plate with the hero removed, and what it must avoid.
foregroundPlan describes the isolated hero cutout, and what it must avoid.
effectsPlan describes mid-depth atmosphere only.
For any human subject that is not explicitly flying or airborne, set foregroundPivotY to 1.0
and foregroundAnchorY between 0.82 and 0.90 so the person stands above the phone UI."""


def _ollama_url() -> str:
    if not cfg.OLLAMA_URL:
        raise WisError("unavailable", "no language-model runtime is configured on this service")
    return cfg.OLLAMA_URL.rstrip("/")


def _extract_json(text: str) -> dict | None:
    """Parse a model response that should be a bare JSON object."""
    if not text:
        return None
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start:end + 1])
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None


# An LLM call is GPU work, so it goes through the SAME queue as images and
# video: enqueued, waits its turn, owns the card while it runs, released on the
# way out. It is therefore visible in /v1/health's queue counts, ordered against
# pack layers instead of racing them, and swept by the same retention.
#
# This replaced a separate lease table that the API wrote and the worker
# honoured. That existed only because LLM work bypassed the queue, and it needed
# a preemption guard, a `busy` error path and a heartbeat to be safe. Being next
# in line makes all three unnecessary.
SLOT_POLL_SECONDS = 0.4
SLOT_WAIT_SECONDS = 900.0
SLOT_SETTLE_SECONDS = 8.0


async def _acquire_slot(job_id: str, request: Request | None = None) -> bool:
    """Wait for this job's turn on the card. False if it never came.

    With `request`, a caller that hangs up while still queued takes its place in
    the queue with it. Without this, a GPU lease whose caller was stopped while
    waiting (the studio's Stop button) was still granted later, to nobody, and
    held the card until its confirm grace ran out: on 2026-11-24 two such
    orphans in a row kept everyone waiting for about two minutes.
    """
    deadline = time.monotonic() + SLOT_WAIT_SECONDS
    while time.monotonic() < deadline:
        if request is not None and await request.is_disconnected():
            db.connect().execute(
                "UPDATE jobs SET status='cancelled', cancel_requested=1, progress=100, "
                "finished_at=?, message='the caller went away before its GPU turn' "
                "WHERE id=? AND status='queued'", (now_epoch(), job_id))
            raise WisError("busy", "the caller disconnected before its GPU turn",
                           retry_after=1)
        if db.claim_queue_slot(job_id):
            # The worker's heartbeat sees a running `llm` job and drops what it
            # holds. Wait briefly; the call still works if it has not finished,
            # just with less of the card.
            settle = time.monotonic() + SLOT_SETTLE_SECONDS
            while time.monotonic() < settle:
                state = (db.read_heartbeat() or {}).get("state") or {}
                if not any(m.get("loaded") for m in (state.get("models") or {}).values()):
                    break
                await asyncio.sleep(SLOT_POLL_SECONDS)
            return True
        await asyncio.sleep(SLOT_POLL_SECONDS)
    return False


def queued_on_gpu(task: str, model_getter):
    """Run an endpoint holding a slot in the shared GPU queue.

    A decorator rather than a `with` block inside each endpoint: the bodies have
    several exit points and wrapping them in place meant reindenting a retry
    loop, which is exactly the kind of edit that introduces a bug nobody reads
    back. This touches neither body.
    """
    def decorate(func):
        @functools.wraps(func)
        async def wrapper(request: Request, key: dict = Depends(require_key)):
            job_id = jobs.create(
                {"kind": "llm", "task": task, "prompt": task,
                 "width": 0, "height": 0, "n": 1, "priority": "normal",
                 "priority_rank": 1, "reference_images": [], "references_withheld": 0},
                key, model_getter() or "unknown", None)
            if not await _acquire_slot(job_id):
                db.connect().execute(
                    "UPDATE jobs SET status='failed', progress=100, finished_at=?, "
                    "message=? WHERE id=?",
                    (now_epoch(), "timed out waiting for a GPU slot", job_id))
                raise WisError("busy", "the GPU queue did not free up in time; retry shortly",
                               retry_after=60)
            try:
                result = await func(request, key)
            except Exception as exc:
                db.connect().execute(
                    "UPDATE jobs SET status='failed', progress=100, finished_at=?, "
                    "message=? WHERE id=?", (now_epoch(), str(exc)[:200], job_id))
                raise
            db.connect().execute(
                "UPDATE jobs SET status='succeeded', progress=100, finished_at=? WHERE id=?",
                (now_epoch(), job_id))
            return result
        return wrapper
    return decorate


async def _generate(model: str, prompt: str, *, images: list[str] | None = None,
                    max_tokens: int = 800, temperature: float = 0.8) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        # Reasoning models (qwen3.x and friends) put their output in `thinking`
        # and leave `response` empty when thinking is on, which looks exactly
        # like a model that refused to answer. Turning it off keeps the JSON in
        # `response`, and _response_text below covers models that ignore this.
        "think": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    if images:
        payload["images"] = images

    # One tenant on the card at a time. Take the lease, give the worker a moment
    # to drop its image pipelines, then run. Without this a language model gets
    # whatever VRAM the image pipeline left it: a 27B measured 33-75 s per vision
    # call at 32% on GPU, against ~10 s for a model that fits. Waiting a few
    # seconds to avoid a CPU split is the cheaper trade.
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        try:
            resp = await client.post(f"{_ollama_url()}/api/generate", json=payload)
        except httpx.HTTPError:
            # No `busy` branch any more: the slot guarantees the card was idle
            # when this call started, so an HTTP failure here is a genuinely
            # unreachable runtime rather than contention.
            raise WisError("unavailable", "the language-model runtime is unreachable",
                           retry_after=10)
    if resp.status_code == 404:
        raise WisError("model_not_found", f"unknown model '{model}'", field="model")
    if resp.status_code >= 500:
        raise WisError("internal_error", "the language-model runtime failed")
    if resp.status_code >= 400:
        raise WisError("invalid_request", "the language-model runtime rejected the request")
    return resp.json()


def _response_text(result: dict) -> str:
    """The completion, wherever the runtime decided to put it."""
    text = (result.get("response") or "").strip()
    if text:
        return text
    # A reasoning model that ignored think=false still emits usable JSON here.
    return (result.get("thinking") or "").strip()


@router.post("/v1/vision/describe")
@queued_on_gpu("vision_describe", lambda: cfg.VISION_MODEL)
async def vision_describe(request: Request, key: dict = Depends(require_key)):
    body = await request.json()
    if not isinstance(body, dict):
        raise WisError("invalid_request", "request body must be a JSON object")

    image = body.get("image")
    if not isinstance(image, dict) or not isinstance(image.get("b64"), str):
        raise WisError("invalid_request", "image.b64 is required", field="image")
    try:
        data = base64.b64decode(image["b64"], validate=True)
    except Exception:
        raise WisError("invalid_reference_image", "image.b64 is not valid base64", field="image")
    imageio.validate_reference(data, image.get("mime"), field="image")

    model = body.get("model") or cfg.VISION_MODEL
    if not model:
        raise WisError("unavailable", "no vision model is configured on this service")

    user_prompt = body.get("prompt") or ""
    if len(user_prompt) > cfg.MAX_LLM_PROMPT_CHARS:
        raise WisError(
            "invalid_request",
            f"prompt must be at most {cfg.MAX_LLM_PROMPT_CHARS} characters "
            f"(received {len(user_prompt)})",
            field="prompt",
        )

    full_prompt = f"{PLAN_INSTRUCTION}\n\nUSER REQUIREMENTS:\n{user_prompt}\n"
    b64 = base64.b64encode(data).decode("ascii")

    last_problem = "model did not return valid JSON"
    for attempt in range(INTERNAL_RETRIES):
        result = await _generate(model, full_prompt, images=[b64], max_tokens=1400,
                                 temperature=0.6 if attempt == 0 else 0.85)
        parsed = _extract_json(_response_text(result))
        if parsed is None:
            continue
        plan = _normalize_plan(parsed)
        missing = [f for f in REQUIRED_PLAN_FIELDS if not plan.get(f)]
        render = plan.get("renderPlan") or {}
        missing += [f"renderPlan.{f}" for f in REQUIRED_RENDER_FIELDS if render.get(f) is None]
        if missing:
            last_problem = "missing required fields: " + ", ".join(missing)
            continue
        # Echo which model actually answered. /v1/text/json has always done this
        # and this endpoint did not, so a caller could prove what ran for text
        # and only assume it for vision -- and the model here is exactly the
        # thing an operator asks about after a default changes.
        plan["model"] = model
        return plan

    raise WisError("invalid_json_output", f"vision model output was unusable ({last_problem})")


_RENDER_DEFAULTS = {
    "foregroundScale": 1.3, "effectsScale": 1.0,
    "foregroundBox": 0.62, "effectsBox": 1.0,
    "foregroundParallaxX": 16, "foregroundParallaxY": 6,
    "effectsParallaxX": 8, "effectsParallaxY": 4,
    "foregroundAnchorX": 0.5, "foregroundAnchorY": 0.88,
    "foregroundPivotX": 0.5, "foregroundPivotY": 1.0,
    "effectsAnchorX": 0.5, "effectsAnchorY": 0.5,
    "effectsPivotX": 0.5, "effectsPivotY": 0.5,
}


def _normalize_plan(parsed: dict) -> dict:
    """Coerce types and fill in only the non-mandatory render numbers."""
    plan = dict(parsed)
    render = plan.get("renderPlan")
    if not isinstance(render, dict):
        render = {}
    clean: dict = {}
    for field, default in _RENDER_DEFAULTS.items():
        value = render.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = None
        # The three mandatory fields are left absent if the model omitted them,
        # so the caller sees a real failure rather than a silent template value.
        if value is None and field in REQUIRED_RENDER_FIELDS:
            continue
        clean[field] = float(value) if value is not None else default

    # A standing human must sit above the phone UI (spec 9.1).
    if clean.get("foregroundPivotY") != 1.0 and not _looks_airborne(plan):
        clean["foregroundPivotY"] = 1.0
    anchor_y = clean.get("foregroundAnchorY")
    if anchor_y is not None and not _looks_airborne(plan):
        clean["foregroundAnchorY"] = min(0.90, max(0.82, anchor_y))

    plan["renderPlan"] = clean
    plan["subjects"] = _normalize_subjects(plan.get("subjects"))
    count = plan.get("subjectCount")
    try:
        plan["subjectCount"] = int(count)
    except (TypeError, ValueError):
        # Was 1. On a landscape that is a fabricated hero with a number
        # attached, which is the defect this endpoint exists downstream of --
        # derive it from what was actually named instead of assuming there is
        # someone there.
        plan["subjectCount"] = len(plan["subjects"])
    if not plan["subjects"]:
        # An empty list and a non-zero count cannot both be true, and the count
        # is the field consumers branch on.
        plan["subjectCount"] = 0
    return plan


# Keys the model has actually used for each field, in preference order. It has
# returned `subjects` as a bare string, a list of strings, a list of objects and
# a bare object -- all on the same day, from the same endpoint. A consumer
# joining the list got the literal "[object Object]" for the third, which then
# reads as a hero term matching nothing and silently costs the named plate check
# its question. The shape is this endpoint's contract, not the model's whim.
_SUBJECT_NAME_KEYS = ("name", "subject", "id", "title")
_SUBJECT_DESC_KEYS = ("description", "look", "appearance", "details")
_SUBJECT_WHERE_KEYS = ("where", "approximateLocation", "location", "position")
_SUBJECT_ROLE_KEYS = ("role", "kind")


def _first_str(source: dict, keys: tuple) -> str:
    for key in keys:
        value = source.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _normalize_subjects(raw) -> list[dict]:
    """Always a list of {name, role, description, where}, every value a string.

    Keys are always present so a consumer never has to test for them, and an
    entry with no usable name is dropped rather than emitted as an empty husk.
    """
    if raw is None or isinstance(raw, bool):
        return []
    entries = raw if isinstance(raw, list) else [raw]
    out: list[dict] = []
    for entry in entries:
        if isinstance(entry, str):
            name, role, desc, where = entry.strip(), "", "", ""
        elif isinstance(entry, dict):
            name = _first_str(entry, _SUBJECT_NAME_KEYS)
            role = _first_str(entry, _SUBJECT_ROLE_KEYS)
            desc = _first_str(entry, _SUBJECT_DESC_KEYS)
            where = _first_str(entry, _SUBJECT_WHERE_KEYS)
        else:
            continue
        if not name:
            continue
        out.append({"name": name, "role": role, "description": desc, "where": where})
    return out


def _looks_airborne(plan: dict) -> bool:
    blob = " ".join(
        str(plan.get(k, "")) for k in ("summary", "subjects", "composition", "foregroundPlan")
    ).lower()
    return any(word in blob for word in ("flying", "airborne", "levitat", "mid-air", "midair", "soaring", "floating"))


@router.post("/v1/text/json")
@queued_on_gpu("text_json", lambda: cfg.TEXT_MODEL)
async def text_json(request: Request, key: dict = Depends(require_key)):
    body = await request.json()
    if not isinstance(body, dict):
        raise WisError("invalid_request", "request body must be a JSON object")

    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise WisError("invalid_request", "prompt is required", field="prompt")
    if len(prompt) > cfg.MAX_LLM_PROMPT_CHARS:
        # The number matters. "prompt is too long" with no ceiling forces a
        # caller to binary-search the limit against a live endpoint, which is
        # exactly what happened -- and to discover it mid-incident.
        raise WisError(
            "invalid_request",
            f"prompt must be at most {cfg.MAX_LLM_PROMPT_CHARS} characters "
            f"(received {len(prompt)})",
            field="prompt",
        )

    model = body.get("model") or cfg.TEXT_MODEL
    if not model:
        raise WisError("unavailable", "no text model is configured on this service")

    max_tokens = body.get("max_tokens", 800)
    if not isinstance(max_tokens, int) or not 1 <= max_tokens <= 8192:
        raise WisError("invalid_request", "max_tokens must be between 1 and 8192", field="max_tokens")
    temperature = body.get("temperature", 0.8)
    if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise WisError("invalid_request", "temperature must be between 0 and 2", field="temperature")

    for attempt in range(INTERNAL_RETRIES):
        result = await _generate(
            model,
            prompt + "\n\nRespond with one JSON object and nothing else.",
            max_tokens=max_tokens,
            temperature=float(temperature) if attempt == 0 else min(2.0, float(temperature) + 0.2),
        )
        parsed = _extract_json(_response_text(result))
        if parsed is not None:
            return {
                "json": parsed,
                "model": model,
                "tokens": {
                    "prompt": int(result.get("prompt_eval_count") or 0),
                    "completion": int(result.get("eval_count") or 0),
                },
            }

    raise WisError("invalid_json_output", "the model did not return valid JSON")
