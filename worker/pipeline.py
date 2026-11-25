"""One job, start to finish: generate, cut out, validate, retry (spec 7.2).

Validation happens here on the GPU box. A retry costs seconds locally; a retry
across the network costs the consumer a failed pack and a stale wallpaper, so
the loop keeps going until the alpha envelope is satisfied or `max_attempts` is
spent -- and then returns the best attempt rather than nothing.
"""
from __future__ import annotations

import logging
import random
import time

import numpy as np
import torch
from PIL import Image

from wis_common import alpha as alpha_metrics
from wis_common.config import cfg
from wis_common.layers import (REFERENCES_OVERRULED_REASON, REFERENCES_OVERRULED_ROLES,
                               plate_check_wanted)
from wis_common.registry import MODELS
from worker import content, geometry, gpu, prompts, transparency
from worker.models import manager
from worker.upscale import resize_exact

log = logging.getLogger("wis.pipeline")


class Cancelled(Exception):
    """Raised from the step callback when the job is cancelled or times out."""


class JobTimeout(Exception):
    pass


def run_job(request: dict, progress) -> dict:
    """Execute one image job.

    `progress(percent, message=None)` is called as work advances and must raise
    Cancelled or JobTimeout to abort.
    """
    model_id = request["model"]
    width, height = request["width"], request["height"]
    background = request["background"]
    layer_role = request.get("layer_role")
    transparent = background == "transparent"
    emissive = transparent and prompts.is_emissive_role(layer_role)

    constraints = alpha_metrics.resolve_constraints(layer_role, request.get("alpha_constraints"))
    content_constraints = request.get("content_constraints") or {}
    # A transparent overlay can be asked to hold no subject at all; an opaque
    # plate is a scene and is supposed to contain one -- but it can be asked not
    # to contain one *named* hero, which is the check that catches the pack
    # drawing its character into the background as well as the foreground.
    # On an opaque plate, run the check for ANY key valid on a plate -- not just
    # a named hero. `forbid_prominent_subjects` alone is the heroless case, and
    # it is the one where an invented character is the only failure mode, so it
    # is the last thing that should be skipped. See layers.OPAQUE_CONTENT_KEYS.
    check_content = content.wanted(content_constraints) and (
        transparent or plate_check_wanted(content_constraints)
    )
    max_attempts = int(request.get("max_attempts") or 2)
    references = request.get("reference_images") or []

    progress(2, "loading model")
    pipe = manager.image_pipeline(model_id, img2img=bool(references))
    tokenizer = manager.tokenizer(model_id)

    built = prompts.build(
        request["prompt"], request.get("negative_prompt"), background, layer_role,
        tokenizer=tokenizer,
    )

    defaults = MODELS[model_id]["defaults"]
    steps = int(request.get("steps") or defaults["steps"])
    guidance = float(request.get("guidance") if request.get("guidance") is not None else defaults["guidance"])
    # A model may cap the area it can actually draw. SDXL-family checkpoints are
    # bucket-trained around 1 MP and degrade well before the 2 MP this service
    # now targets, so the generation bucket is clamped to whatever the model
    # declares. This cannot rescue an extreme *aspect* -- that stays the
    # caller's problem, and is why a bucket-trained model is documented for the
    # hero cutout, which is drawn at its own size and composed afterwards.
    target_pixels = min(
        cfg.TARGET_BUCKET_PIXELS,
        MODELS[model_id].get("max_bucket_pixels") or cfg.TARGET_BUCKET_PIXELS,
    )
    if references:
        # Reference conditioning appends the reference latents to the
        # transformer's sequence, so peak memory is driven by canvas + refs, not
        # canvas alone. The 2 MP bucket was validated on text-to-image only --
        # opaque, and transparent-with-matting -- and it silently broke this
        # path: on 2026-09-03 every OOM a client hit carried refs=1 while
        # reference-free layers on the same card succeeded. Reference jobs get
        # the smaller budget that ran reliably before the raise.
        # Only models that declare they need it take the reduced budget. The
        # 32B does, because it peaks at 21.7 GiB before references are added; a
        # 9B that loads without CPU offload has room to spare and would lose
        # detail for nothing.
        ref_cap = MODELS[model_id].get("reference_bucket_pixels")
        if ref_cap:
            target_pixels = min(target_pixels, ref_cap)
    bucket_w, bucket_h = geometry.bucket_for(width, height, target_pixels)
    if references:
        log.info("reference-conditioned job: bucket capped to %sx%s (%.2f MP)",
                 bucket_w, bucket_h, bucket_w * bucket_h / 1e6)

    base_seed = request.get("seed")
    if base_seed is None:
        base_seed = random.randrange(0, 2 ** 53 - 1)

    reference_images = _load_reference_images(references, bucket_w, bucket_h) if references else []
    strength = _reference_strength(references)

    best: dict | None = None
    notes: list[str] = []
    # Anything the API decided on the caller's behalf -- today, a model
    # substitution because the one they asked for could not serve the request.
    # Reported first: it changes what drew the picture.
    for note in request.get("service_notes") or []:
        notes.append(str(note))
    withheld = int(request.get("references_withheld") or 0)
    if withheld:
        # The caller attached references to a layer whose role forbids the
        # subject; the API withheld them (wis_common.layers). Say so on the job
        # rather than leaving it to be noticed in the picture.
        # The API decided this and recorded WHY; the worker only reports it.
        # Re-deriving the reason from the role told a caller who had correctly
        # declared `kind: scenery` to declare `kind: scenery`.
        reason = request.get("references_withheld_reason")
        if reason is None:
            reason = ("overruled" if layer_role in REFERENCES_OVERRULED_ROLES
                      else "not_default_for_role")
        if reason == "overruled":
            notes.append(f"{withheld} reference image(s) were not applied: "
                         f"{REFERENCES_OVERRULED_REASON}")
        else:
            notes.append(
                f"{withheld} reference image(s) were not applied: layer_role "
                f"'{layer_role}' is not conditioned on references by default; pass "
                "use_references: true to ask for it"
            )
    rejections: list[str] = []
    attempt_log: list[dict] = []
    if built["note"]:
        notes.append(built["note"])

    # Composition targets the retry loop is allowed to steer.
    target_height_frac = geometry.SUBJECT_TARGET_HEIGHT_FRAC
    emissive_gain = 1.0

    for attempt in range(1, max_attempts + 1):
        seed = int(base_seed) if attempt == 1 else int((base_seed + attempt * 7919) % (2 ** 53 - 1))
        span_start = 5 + (attempt - 1) * (80 / max_attempts)
        span_end = 5 + attempt * (80 / max_attempts)

        progress(int(span_start), f"attempt {attempt} of {max_attempts}")
        dropped: list[str] = []
        rgb = _generate(
            pipe, built, bucket_w, bucket_h, steps, guidance, seed,
            reference_images, strength, progress, span_start, span_end - 8,
            true_cfg=request.get("true_cfg"), dropped_sink=dropped,
        )
        if attempt == 1 and references and "strength" in dropped:
            # `weight` is turned into a `strength` by _reference_strength and
            # then filtered out here, because Flux2Pipeline has no such
            # parameter: the reference is native conditioning at full weight and
            # there is no attenuation knob. A caller tuning `weight` on this
            # model is tuning nothing, and has to be told.
            #
            # The wording matters and the old wording was a real defect. It read
            # "reference_images[].weight was not applied" -- a fact about an
            # inert FIELD, three words after "reference", in a message that also
            # carries the genuine "reference image(s) were not applied". The
            # consumer's matcher could not tell them apart and filed four false
            # reports of withheld references in a day. Nothing here says "not
            # applied" any more: this note is about the knob, and only the note
            # about the images may claim an image was withheld.
            notes.append(
                f"model '{model_id}' ignores reference_images[].weight; it conditions "
                "on every reference image at full weight, and there is no attenuation "
                "knob to set"
            )
        if attempt == 1 and "negative_prompt" in dropped and built["negative_prompt"]:
            # Say so rather than letting the caller assume their negative
            # prompt did something. On this model it does not.
            notes.append(
                f"model '{model_id}' does not support negative prompts; the negative "
                "prompt (client and service conditioning both) was not applied"
            )

        # A generation that comes back near-uniform is not a picture. Ideogram 4
        # returns a flat grey plate reading "Image blocked by safety filter" for
        # any aspect beyond about 1:1.5, and on 2026-09-04 one of those was
        # accepted as a finished background: it is fully opaque, its alpha
        # metrics are perfect, and every numeric gate passed it. The content
        # check would not have caught it either -- there is no subject in it.
        #
        # Opaque layers only. A transparent overlay is legitimately near-uniform
        # in RGB: emissive effects and front layers are drawn on a black plate
        # and carry their content in the alpha, so this test would reject every
        # one of them.
        if not transparent and float(rgb.std()) < cfg_flat_threshold():
            reason = (f"degenerate output (near-uniform image, rgb std "
                      f"{float(rgb.std()):.1f}); the model returned no picture")
            log.warning("attempt %s/%s rejected: %s", attempt, max_attempts, reason)
            attempt_log.append(
                _attempt_entry(attempt, seed, "rejected", {"strategy": "none"}, [], [], None,
                               reason=reason)
            )
            rejections.append(f"attempt {attempt} rejected: {reason}")
            if attempt < max_attempts:
                continue
            raise DegenerateOutput(reason, max_attempts)

        progress(int(span_end - 8), "building alpha")
        if not transparent:
            rgba = resize_exact(
                transparency.force_opaque(rgb), width, height, manager.upscaler()
            )
            rgba = transparency.force_opaque(rgba)
            metrics = alpha_metrics.compute_metrics(rgba)
            metrics["strategy"] = "none"
            if not alpha_metrics.opaque_ok(metrics):
                # An opaque request came back with stray transparency: flatten it.
                rgba[:, :, 3] = 255
                metrics = alpha_metrics.compute_metrics(rgba)
                metrics["strategy"] = "none"
            # An opaque plate has no alpha envelope to satisfy, so this is the
            # only gate it has -- and it is the one that catches the pack
            # drawing its hero into the background as well as the foreground.
            # It costs ~25 s of CPU, so it runs only where the attempt would
            # otherwise be returned, which on this path is every attempt.
            content_result = None
            if check_content:
                progress(int(span_end - 4), "checking layer contents")
                content_result = content.check(rgba, content_constraints)
            content_failed = content_result is not None and content.violated(content_result)

            ranked = CONTENT_PENALTY if content_failed else 0.0
            if best is None or ranked < best["ranked"]:
                best = {
                    "rgba": rgba, "metrics": metrics, "attempt": attempt, "seed": seed,
                    "deviation": 0.0, "ranked": ranked, "violations": [],
                    "advisories": [], "content": content_result,
                }

            if not content_failed:
                attempt_log.append(
                    _attempt_entry(attempt, seed, "accepted", metrics, [], [], content_result)
                )
                return _result(rgba, metrics, attempt, seed, steps, guidance,
                               rejections + notes, True, attempt_log, content_result)

            reason = f"content constraint ({content_result.get('reason') or 'contained the subject'})"
            attempt_log.append(
                _attempt_entry(attempt, seed, "rejected", metrics, [], [], content_result,
                               reason=reason)
            )
            rejections.append(f"attempt {attempt} rejected: {reason}")
            continue

        if emissive:
            rgba = _emissive_layer(rgb, width, height, emissive_gain)
            strategy = "emissive-alpha"
        else:
            rgba = _subject_layer(rgb, width, height, target_height_frac, progress)
            strategy = "matting"

        metrics = alpha_metrics.compute_metrics(rgba)
        metrics["strategy"] = strategy
        satisfied, violations, deviation, advisories = alpha_metrics.evaluate(metrics, constraints)
        log.info(
            "attempt %s/%s role=%s mean=%.4f visible=%.4f border=%.5f satisfied=%s",
            attempt, max_attempts, layer_role, metrics["mean"],
            metrics["visible_coverage"], metrics["border_alpha_mean"], satisfied,
        )

        # The content check costs ~25 s of CPU, so it only runs on an attempt
        # that would otherwise be accepted. A layer already rejected on alpha is
        # being regenerated regardless of what is in it.
        content_result: dict | None = None
        if check_content and satisfied:
            progress(int(span_end - 4), "checking layer contents")
            content_result = content.check(rgba, content_constraints)

        content_failed = content_result is not None and content.violated(content_result)
        # A subject in a layer that must hold none is worse than any near-miss
        # on the envelope, so it can never win the "closest attempt" contest
        # against an attempt that is merely outside a bound.
        ranked = deviation + (CONTENT_PENALTY if content_failed else 0.0)

        if best is None or ranked < best["ranked"]:
            best = {
                "rgba": rgba, "metrics": metrics, "attempt": attempt, "seed": seed,
                "deviation": deviation, "ranked": ranked, "violations": violations,
                "advisories": advisories, "content": content_result,
            }

        if satisfied and not content_failed:
            attempt_log.append(
                _attempt_entry(attempt, seed, "accepted", metrics, [], advisories, content_result)
            )
            return _result(rgba, metrics, attempt, seed, steps, guidance,
                           rejections + notes, True, attempt_log, content_result)

        if content_failed:
            reason = f"content constraint ({content_result.get('reason') or 'contained a person'})"
        else:
            reason = "alpha constraint (" + ", ".join(
                f"{v['metric']}={v['value']:.4f} vs {v['direction']} {v['bound']}"
                for v in violations[:3]
            ) + ")"
        attempt_log.append(
            _attempt_entry(attempt, seed, "rejected", metrics, violations, advisories,
                           content_result, reason=reason)
        )
        rejections.append(f"attempt {attempt} rejected: {reason}")

        if attempt < max_attempts:
            target_height_frac, emissive_gain = _steer(
                violations, target_height_frac, emissive_gain, emissive,
                content_failed=content_failed,
            )

    assert best is not None
    # `is_hopeless` asks "did the matting produce anything transparent at all",
    # and an opaque plate answers no by definition -- alpha mean 1.00. Running it
    # on this path failed a background job with "output is effectively opaque",
    # which is both nonsense and, worse, turned the content check's fail-open
    # into a hard failure: every attempt held the forbidden subject, and instead
    # of returning the closest plate the job died. It is a transparency
    # diagnostic and only a transparent layer may be judged by it.
    if transparent and alpha_metrics.is_hopeless(best["metrics"]):
        raise AlphaUnmet(best["metrics"], max_attempts, best["violations"])

    if best["violations"]:
        # Just the fact that this is the closest attempt. `worker.main.build_message`
        # appends the alpha verdict itself, for satisfied and unsatisfied alike, so
        # saying it here too put "alpha constraints were not fully satisfied; alpha
        # constraints not fully satisfied" in one message -- the same claim twice in
        # two spellings, from two appenders neither of which knew about the other.
        notes.append("returned the closest attempt")

    # The per-attempt check is skipped on an attempt that failed alpha, because
    # such an attempt is regenerated anyway. But when EVERY attempt fails alpha
    # the closest one is returned regardless -- and it was leaving here having
    # never been looked at. Measured 2026-09-05 on a `front` layer that failed
    # alpha four times and shipped with a full armoured warrior in it, requested
    # `forbid_subjects: true`, and reported `content_satisfied: null`: unverified
    # exactly where the layer is most likely to be wrong, because a layer that
    # cannot meet a sparse-material envelope is usually failing it by containing
    # a subject. One VLM call on a job that has already spent every attempt.
    if check_content and best.get("content") is None:
        progress(96, "checking the returned layer")
        try:
            best["content"] = content.check(best["rgba"], content_constraints)
        except Exception:
            log.warning("content check on the returned attempt failed", exc_info=True)
    # Every attempt still held the forbidden subject. Return the plate rather
    # than failing the job -- losing a whole pack to a blunt check that can be
    # wrong about a crowd scene is worse than shipping a layer the consumer can
    # gate on itself -- but say so plainly, and never report it as satisfied.
    content_unmet = content.violated(best["content"] or {})
    if content_unmet:
        notes.append(
            f"returned the closest attempt; the layer still contains the forbidden "
            f"subject after {max_attempts} attempt(s)"
        )
    return _result(
        best["rgba"], best["metrics"], best["attempt"], best["seed"],
        steps, guidance, rejections + notes,
        not best["violations"] and not content_unmet, attempt_log,
        best["content"],
    )


class DegenerateOutput(Exception):
    """Every attempt came back a flat plate rather than an image."""

    def __init__(self, reason: str, attempts: int):
        self.reason = reason
        self.attempts = attempts
        super().__init__(reason)


def cfg_flat_threshold() -> float:
    """Per-channel std below which an opaque result is not a picture.

    A real plate measures 40-55. The blocked-filter placeholder measures 7.8,
    and a legitimately flat but *intentional* background (a solid colour wash)
    would still carry gradient and noise well above this. 12 leaves a wide
    margin on both sides.
    """
    return cfg.FLAT_STD_MIN


class AlphaUnmet(Exception):
    def __init__(self, metrics: dict, attempts: int, violations: list):
        self.metrics = metrics
        self.attempts = attempts
        self.violations = violations
        super().__init__("alpha constraints unmet")


# How far a content violation outranks any envelope near-miss when picking the
# attempt to return. Larger than any plausible deviation score.
CONTENT_PENALTY = 1000.0


def _attempt_entry(attempt, seed, outcome, metrics, violations, advisories,
                   content_result, reason=None) -> dict:
    """One row of the per-attempt telemetry that ends up in report.json.

    Every diagnosis worth anything in this project has come from this: which
    attempt was accepted, what each rejected one measured, and why.
    """
    entry: dict = {
        "attempt": attempt,
        "seed": int(seed),
        "outcome": outcome,
        "alpha": {k: v for k, v in metrics.items() if k != "strategy"},
    }
    if reason:
        entry["reason"] = reason
    if violations:
        entry["violations"] = violations
    if advisories:
        entry["advisories"] = advisories
    if content_result is not None:
        entry["content"] = content_result
    return entry


def _result(rgba, metrics, attempt, seed, steps, guidance, notes, satisfied,
            attempt_log, content_result) -> dict:
    alpha_report = dict(metrics)
    alpha_report["constraints_satisfied"] = satisfied
    content_satisfied = None
    if content_result is not None and content_result.get("requested"):
        # `checked: false` means the checker could not run. That is reported as
        # unknown rather than as a pass: a check that did not happen is not
        # evidence of a clean layer.
        content_satisfied = (not content_result["person"]) if content_result.get("checked") else None
    return {
        "rgba": rgba,
        "alpha": alpha_report,
        "attempts": len(attempt_log) or attempt,
        "accepted_attempt": attempt,
        "seed": seed,
        "steps": steps,
        "guidance": guidance,
        "attempt_log": attempt_log,
        "content": content_result,
        "content_satisfied": content_satisfied,
        "message": "; ".join(notes) if notes else None,
    }


def _steer(violations, target_height_frac, emissive_gain, emissive, content_failed=False):
    """Nudge the next attempt toward the envelope instead of re-rolling blindly.

    The correction is measured against **whichever ceiling actually rejected the
    layer**, which is what `violation["bound"]` carries: `evaluate` resolves the
    full-canvas tightening before comparing, so a layer at 0.0494 against the
    0.045 full-canvas ceiling is 110% of its budget and is asked for *less* --
    not, as an earlier version of this loop did, judged against the flat 0.16
    ceiling, told it was at 31% of budget, and invited to try a fresh
    composition. That mistake ran 0.0494 -> 0.0551 -> 0.0642, denser every time.

    A content failure carries no magnitude at all -- a small figure is cheap in
    alpha -- so it re-rolls on a new seed and leaves the density alone.
    """
    if content_failed and not violations:
        return target_height_frac, emissive_gain

    too_much = {"mean", "visible_coverage", "strong_coverage", "opaque_coverage",
                "bbox_area_frac", "bbox_height_frac", "bbox_width_frac"}
    over = [v for v in violations if v["metric"] in too_much and v["direction"] == "max"]
    under = [v for v in violations if v["metric"] in too_much and v["direction"] == "min"]

    if over:
        # The worst overshoot decides: clearing one bound while still failing
        # another wastes the attempt.
        ratio = max(v["value"] / max(v["bound"], 1e-6) for v in over)
    elif under:
        ratio = min(v["value"] / max(v["bound"], 1e-6) for v in under)
    else:
        return target_height_frac, emissive_gain

    ratio = max(0.05, min(20.0, ratio))
    if emissive:
        # Coverage tracks the gain roughly proportionally, with a little
        # damping so a single wild attempt cannot collapse the layer to nothing.
        emissive_gain = float(min(2.5, max(0.2, emissive_gain * (1.0 / ratio) ** 0.85)))
    else:
        low, high = geometry.SUBJECT_HEIGHT_BOUNDS
        # A subject's coverage goes as the square of its height.
        target_height_frac = float(min(high, max(low, target_height_frac * (1.0 / ratio) ** 0.5)))
    return target_height_frac, emissive_gain


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
def _generate(pipe, built, width, height, steps, guidance, seed,
              references, strength, progress, span_start, span_end, true_cfg=None,
              dropped_sink=None):
    generator = torch.Generator("cpu").manual_seed(int(seed) % (2 ** 63 - 1))

    def step_callback(_pipe, step_index, _timestep, kwargs):
        fraction = (step_index + 1) / max(1, steps)
        progress(int(span_start + (span_end - span_start) * fraction))
        return kwargs

    call: dict = {
        "prompt": built["prompt"],
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "generator": generator,
        "callback_on_step_end": step_callback,
        "width": width,
        "height": height,
    }

    if built["negative_prompt"]:
        call["negative_prompt"] = built["negative_prompt"]
        # FLUX is guidance distilled and has no CFG of its own; true_cfg_scale
        # turns on a real negative pass, which is what makes a negative prompt
        # mean anything. It costs a second forward pass per step.
        call["true_cfg_scale"] = cfg_true_cfg() if true_cfg is None else float(true_cfg)

    if references:
        # FLUX.2 conditions on a list of reference images natively. The FLUX.1
        # and SDXL img2img pipelines take a single init image plus a strength.
        call["image"] = references if len(references) > 1 else references[0]
        call["strength"] = strength

    # Between the load and here the consumer may have run a section-9 text call
    # of its own, which parks ~9.5 GiB on the card for the length of its
    # keep_alive. The text encoder needs ~14.7 GiB of that back.
    #
    # A ComfyUI-backed pipeline is the exception: the card is about to be used
    # *by* ComfyUI, so releasing it here would only force it to reload the model
    # it is being asked to run. It is identified by carrying a backend client.
    gpu.ensure_free("generation", release_comfy=getattr(pipe, "client", None) is None)
    result = pipe(**_supported(pipe, call, dropped_sink))
    image = result.images[0]
    if image.size != (width, height):
        image = image.resize((width, height), Image.LANCZOS)
    return np.array(image.convert("RGB"))


# Arguments whose loss changes the output rather than merely the bookkeeping.
SEMANTIC_ARGS = {"negative_prompt", "true_cfg_scale", "strength", "guidance_scale"}


def _supported(pipe, call: dict, dropped_sink: list | None = None) -> dict:
    """Drop arguments this pipeline does not accept.

    The pipelines differ in what they take -- Flux2Pipeline has no `strength`,
    the FLUX.1 img2img pipeline derives its size from the init image, SDXL has
    no `true_cfg_scale`. Filtering on the actual signature keeps one code path
    working across all of them instead of branching per model.
    """
    import inspect

    try:
        accepted = set(inspect.signature(pipe.__call__).parameters)
    except (TypeError, ValueError):
        return call
    if "kwargs" in accepted:
        return call

    filtered = {k: v for k, v in call.items() if k in accepted}
    # An img2img pipeline sizes its output from the init image, so passing
    # width/height would be ignored anyway; the caller resizes afterwards.
    dropped = set(call) - set(filtered)
    if dropped:
        # Loud, not debug. Dropping `width` is harmless bookkeeping; dropping
        # `negative_prompt` silently changes what the caller asked for and is
        # indistinguishable from the model simply ignoring the instruction.
        # Flux2Pipeline accepts neither `negative_prompt` nor `true_cfg_scale`,
        # so on flux-2-dev every negative prompt was being discarded here
        # without a word -- verified by byte-identical output across
        # true_cfg 2.0 and 1.0 on three seeds.
        loud = dropped & SEMANTIC_ARGS
        if loud:
            log.warning("model ignores %s; the request was not fully honoured",
                        ", ".join(sorted(loud)))
        log.debug("pipeline does not accept: %s", ", ".join(sorted(dropped)))
    if dropped_sink is not None:
        dropped_sink.extend(sorted(dropped))
    return filtered


def cfg_true_cfg() -> float:
    import os

    try:
        return float(os.environ.get("WIS_TRUE_CFG", "2.0"))
    except ValueError:
        return 2.0


def _load_reference_images(references: list[dict], width: int, height: int) -> list:
    """Load references as cover-fitted PIL images, strongest first."""
    from wis_common.imageio import load_rgb

    ordered = sorted(references, key=lambda r: -(r.get("weight") or 0.7))
    images = []
    for ref in ordered:
        try:
            with open(ref["path"], "rb") as fh:
                data = fh.read()
        except OSError:
            log.warning("reference image is missing; skipping it")
            continue
        images.append(_cover_fit(load_rgb(data), width, height))
    return images


def _cover_fit(image, width: int, height: int):
    """Fill the target box without distorting the reference."""
    src_ratio = image.width / image.height
    dst_ratio = width / height
    if src_ratio > dst_ratio:
        new_w, new_h = int(round(height * src_ratio)), height
    else:
        new_w, new_h = width, int(round(width / src_ratio))
    image = image.resize((max(1, new_w), max(1, new_h)), Image.LANCZOS)
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    return image.crop((left, top, left + width, top + height))


def _reference_strength(references: list[dict]) -> float:
    if not references:
        return 1.0
    weight = max(r.get("weight") or 0.7 for r in references)
    # weight 1.0 -> stay very close to the reference; weight 0 -> ignore it.
    return float(min(0.95, max(0.25, 1.0 - 0.7 * weight)))


# --------------------------------------------------------------------------
# Layer construction
# --------------------------------------------------------------------------
def _subject_layer(rgb: np.ndarray, width: int, height: int,
                   target_height_frac: float, progress) -> np.ndarray:
    """Matte the subject, then compose it onto the exact canvas inside the safe box."""
    from worker.matting import matte

    upscaler = manager.upscaler()
    scale = getattr(upscaler, "scale", 1)
    if scale > 1:
        # Matte at the higher resolution: a crisper mask means a cleaner edge.
        try:
            rgb = upscaler(np.ascontiguousarray(rgb))
        except Exception:
            log.exception("pre-matte upscale failed; matting at bucket resolution")

    alpha = matte(rgb)
    rgba = transparency.matte_to_rgba(rgb, alpha)
    rgba = transparency.clean_alpha(rgba)

    cutout, _ = transparency.crop_to_content(rgba, pad=4)
    if cutout.shape[0] < 8 or cutout.shape[1] < 8:
        # Nothing was segmented; hand back an empty canvas and let the envelope
        # check report it honestly rather than inventing content.
        return np.zeros((height, width, 4), dtype=np.uint8)

    placement = geometry.fit_subject(
        cutout.shape[1], cutout.shape[0], width, height,
        target_height_frac=target_height_frac,
    )
    canvas = transparency.compose_on_canvas(cutout, width, height, placement)
    canvas = transparency.bleed_colour(canvas, iterations=8)
    return transparency.clean_alpha(canvas)


def _emissive_layer(rgb: np.ndarray, width: int, height: int, gain: float) -> np.ndarray:
    rgba = transparency.emissive_to_rgba(rgb, gain=gain)
    rgba = resize_exact(rgba, width, height, manager.upscaler())
    rgba = transparency.edge_falloff(rgba, geometry.safe_margin(width, height))
    rgba = transparency.bleed_colour(rgba, iterations=4)
    return transparency.clean_alpha(rgba)
