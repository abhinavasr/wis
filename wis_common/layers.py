"""Per-role layer policy shared by both submission paths.

A layer's role says what it is *for*, and some of the service's decisions follow
from that rather than from anything the caller states explicitly. Keeping those
here means /v1/images and /v1/packs cannot drift apart on them -- they did, and
that drift is what shipped the bug documented below.
"""
from __future__ import annotations

LAYER_ROLES = ("background", "effects", "foreground", "front")

# Content constraints that are meaningful on an OPAQUE layer. A plate has no
# alpha envelope, so this is the only gate it has; the rest of
# `content_constraints` is the overlay rule and makes no sense on a scene.
#
# This set lives here because it was previously stated in three places and
# enforced in one. `api/validate.py` accepted both keys on an opaque request and
# `docs/spec.md` documented both, but `worker/pipeline.py` ran the check only
# when `forbid_subject` was present -- so `forbid_prominent_subjects` alone on a
# plate was accepted, documented, and silently never checked. Reported by the
# wallpaper consumer 2026-09-05 with an A/B on two of its own packs, after it
# stopped inventing a hero term for heroless wallpapers: exactly the case where
# an invented character is the only failure mode, and exactly the case the check
# was being skipped for. Two packs published a fabricated character first.
#
# Both submission paths and the worker now read this one set, so the accepted
# keys and the checked keys cannot drift apart again.
OPAQUE_CONTENT_KEYS = frozenset({"forbid_subject", "forbid_prominent_subjects"})


def plate_check_wanted(constraints) -> bool:
    """Whether an OPAQUE layer has asked for a content check.

    True when any key valid on a plate carries a truthy value. `forbid_subject`
    is a non-empty string; `forbid_prominent_subjects` is a bool.
    """
    if not constraints:
        return False
    for key in OPAQUE_CONTENT_KEYS:
        value = constraints.get(key)
        if isinstance(value, str):
            if value.strip():
                return True
        elif value:
            return True
    return False

# Which roles are conditioned on the request's reference images by default.
#
# A reference image is subject-bearing by definition -- that is what it is for.
# Conditioning a layer that must *not* contain the subject on a picture of the
# subject is an instruction to draw it, and that instruction wins: on FLUX.2 a
# reference is native conditioning at full weight (`Flux2Pipeline` has no
# `strength` parameter at all, so the caller's `weight` is computed and then
# dropped), while "no main character" is only text -- and on klein the negative
# prompt is dropped too. Text loses to full-strength image conditioning.
#
# `background` was on this list as a role that "legitimately carries the
# subject" until 2026-09-04, when it was found to be the cause of packs whose
# background plate contained a whole second copy of the hero that the foreground
# layer then drew again on top. It does not carry the subject: its own prompt
# says "BACKGROUND PLATE ONLY. No main foreground character". `foreground` is
# the one role whose job is to draw the referenced subject.
#
# A caller who genuinely wants a conditioned plate can still ask for one per
# layer with `use_references: true`.
USE_REFERENCES_BY_DEFAULT = {"background": False, "foreground": True,
                             "effects": False, "front": False}


# Roles that may not be reference-conditioned even when the caller asks
# explicitly. `USE_REFERENCES_BY_DEFAULT` above is a default and an override is
# a legitimate thing for a caller to have; this is different, and narrower.
#
# Measured 2026-09-05, twice. The routing rule "background + reference ->
# qwen-image-edit-2511 with use_references: true" was tried on the
# girl-with-headphones canary. qwen-image-edit is an *edit* model: handed a
# subject-bearing near-portrait it preserves the subject, and a near-portrait
# gives it no setting to extend in the first place. Both attempts of
# img_xfw4wn3qrbnjdv3o32jwsyfms3 -- different seeds -- put the hero centre-frame
# in the plate, in the reference's own pose, and `forbid_subject` rejected both;
# the job returned `content_satisfied: false`. An earlier run shipped the same
# defect silently because the vision runtime happened to be down and the content
# check is fail-open.
#
# The prohibition is only text and the reference is conditioning at full weight,
# so text loses -- and it loses on qwen even though qwen honours negative
# prompts, which rules out the dropped-negative mechanism.
#
# The override is *overruled*, not rejected. Rejecting it with a 400 was
# implemented first and reverted the same hour: the live consumer sends
# `use_references: true` on its plates today, so a 400 would fail whole packs
# rather than return a slightly worse one, and losing the daily wallpaper is a
# worse outcome than losing the conditioning on one layer. Silence is not the
# alternative on offer -- withheld references are already reported on the job,
# so the caller is told either way.
#
# `effects` and `front` joined `background` here on 2026-09-05, after the same
# defect was measured on them. They had only the *default* above, which a caller
# could override, and the cause stated at the top of this module does not
# distinguish between them: all three are roles that must not contain the
# subject (`alpha.SUBJECT_FREE_ROLES` is exactly effects+front), so conditioning
# any of them on a picture of the subject is the same instruction to draw it.
# Measured on `effects` (img_z3gkpp4fnylf7ikqlgmp3mdgds): the prompt asked only
# for "soft drifting light particles and a faint glow, sparse atmosphere only"
# and the layer came back a redraw of the reference portrait -- exact pose, eyes
# closed, silver bob, headphones, jacket -- with sparkles added around it. The
# content check caught it (`contained a person`, `content_satisfied: false`), but
# that check is fail-open, and a fail-open check is what let the same defect ship
# on a plate that morning.
#
# The residue is a clean rule rather than a list to maintain: `foreground` is the
# only role that may be reference-conditioned, because it is the only role whose
# job is to draw the referenced subject.
#
# This was found by applying a design principle to its own author. The rule
# "per-role config is safe exactly when the shared cause is factored out of it"
# was offered to the consumer as an account of two of their bugs; the cause here
# was factored *into* a per-role set, and one of the three roles it covers was
# missing from it.
REFERENCES_OVERRULED_ROLES = {"background", "effects", "front"}


# --------------------------------------------------------------------------
# What a reference IS, as distinct from what a layer is for
# --------------------------------------------------------------------------
# Added 2026-09-06. Everything above is written on the premise that "a reference
# image is subject-bearing by definition -- that is what it is for". That was
# true of every reference this service had ever been sent, and it is the premise
# the role guard enforces.
#
# It stopped being true. The consumer renders one master key frame per pack and
# derives a location plate from it by erasing the subject, then has THIS
# SERVICE's vision model verify the plate is subject-free before using it. Feed
# that plate to a background layer and none of the measured defects can occur:
# there is no subject in the conditioning to draw.
#
# `docs/spec.md` has meanwhile been telling callers, in the same section that
# describes the guard, to "send a scenery-only reference rather than the hero
# portrait" if a non-foreground layer needs conditioning -- a remedy the code
# could not honour, because the guard tests the ROLE and never looks at the
# REFERENCE. The consumer sent exactly the reference the doc asked for and was
# refused anyway, on three of five layers.
#
# So the cause narrows to what it always meant: not "a reference conditions a
# layer that must not contain the subject", but "a SUBJECT-BEARING reference
# conditions a layer that must not contain the subject". The guard is unchanged
# for every reference that carries a subject, which is the case all of the
# measurements were taken on.
#
# `subject` is the DEFAULT for an entry that does not declare a kind, and that
# is load-bearing rather than tidy: every reference in flight today is a hero
# portrait, so the undeclared case must keep today's behaviour exactly, and a
# caller gains the new freedom only by making a claim about their own image.
REFERENCE_KINDS = ("subject", "scenery", "palette")
DEFAULT_REFERENCE_KIND = "subject"
SUBJECT_FREE_KINDS = frozenset({"scenery", "palette"})


def reference_kind(reference) -> str:
    """The declared kind of one reference entry, defaulting to `subject`."""
    if not isinstance(reference, dict):
        return DEFAULT_REFERENCE_KIND
    return reference.get("kind") or DEFAULT_REFERENCE_KIND


def subject_free_references(references) -> bool:
    """True when EVERY reference in this selection is free of the subject.

    Empty is not subject-free: it is nothing to condition on, and the callers
    below already handle "no references" before asking.

    `all()` rather than `any()` deliberately. One hero portrait in a selection of
    four is the whole defect -- the model draws what it is shown, and the other
    three being landscapes does not dilute it.
    """
    refs = list(references or [])
    return bool(refs) and all(reference_kind(r) in SUBJECT_FREE_KINDS for r in refs)


def references_overruled(layer_role, use_references=None, references=None) -> bool:
    """True when an explicit request for conditioning is overruled for this role.

    Distinct from `USE_REFERENCES_BY_DEFAULT`: that is a default, and overriding
    a default is a legitimate thing for a caller to do. This says the override
    does not apply to these roles, whatever was asked for -- unless nothing in
    the selection carries a subject, in which case the cause does not apply and
    neither does the rule.
    """
    if not use_references or layer_role not in REFERENCES_OVERRULED_ROLES:
        return False
    return not subject_free_references(references)


REFERENCES_OVERRULED_REASON = (
    "use_references was overruled on this layer: a subject-bearing reference may "
    "condition only the `foreground` role, because it is the only one whose job is to "
    "draw the referenced subject. Image conditioning is applied at full weight and the "
    "prompt's prohibition is only text -- measured, the subject is drawn into the layer "
    "and the foreground then draws it again on top. Declare kind: \"scenery\" (or "
    "\"palette\") on a reference that carries no subject and this layer may be "
    "conditioned on it"
)


def references_wanted(layer_role, use_references=None, references=None) -> bool:
    """Whether this layer should be conditioned on the request's references.

    `use_references` is the caller's explicit choice and always wins. A request
    that carries no role at all is a plain image, not a pack layer, and keeps
    whatever it was given.

    `references` is the selection this layer would be conditioned on, and is
    what decides whether the role guard applies at all -- a selection with no
    subject in it cannot commit the defect the guard exists to prevent.
    """
    if layer_role in REFERENCES_OVERRULED_ROLES and not subject_free_references(references):
        return False
    if use_references is not None:
        return bool(use_references)
    return USE_REFERENCES_BY_DEFAULT.get(layer_role, True)


# --------------------------------------------------------------------------
# Model escalation for the overlay/hero layers -- REMOVED 2026-09-06
# --------------------------------------------------------------------------
# `ESCALATION_ROLES = {"foreground", "front"}` routed those two roles onto
# qwen-image-edit-2511 / qwen-image-2512 on the first submission and onto
# flux-2-dev when the same layer came back a second time, overriding whatever
# model the caller asked for. Added 2026-09-05 because klein was measurably
# failing both layers (front: 4 attempts rejected, visible_coverage 0.507
# against a 0.30 ceiling; foreground: dark_frame_coverage 0.0600 against 0.06).
#
# Removed by Abhinava 2026-09-06. The measurements stood, but the mechanism
# charged the fix to the caller: the high-fidelity model was reachable ONLY by
# resubmitting a layer that had already failed, so a client that knew which
# model it wanted still had to burn a full generation on the wrong one to get
# there. That is the service spending GPU time to discover something the
# request already stated. The consumer now sends `model` per layer, and a
# per-layer model is carried through on both paths (`api/validate_packs.py`),
# so the choice is expressible where it belongs.
#
# This restores the rule the module was written under: the service does not
# route on `layer_role`. `cfg.DEFAULT_MODEL` is the only default, and the only
# model overrides left are the two in `registry.substitute` -- the requested
# model cannot serve the request, or its weights are absent -- both reported as
# `requested_model` + `service_notes`. `REFERENCES_OVERRULED_ROLES` above is
# untouched: it governs conditioning, not model choice.
#
# If a role turns out to need a model the caller is not asking for, the fix is
# to tell the caller, not to route it here. See [[wis-pack-layer-models]].
