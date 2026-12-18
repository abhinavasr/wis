"""Video generation (POST /v1/videos).

A video job reuses the image job's row, queue, cancellation, rate limit,
retention and download endpoint. What it does not reuse is the generation path:
`worker.pipeline` is image-shaped all the way down, so a video is dispatched to
`worker.video` on a `kind` marker instead.

Poll it with `GET /v1/images/{id}` -- same status vocabulary, same error shape,
same artifact URL. There is deliberately no second polling endpoint to learn.
"""
from __future__ import annotations

import base64
import binascii

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from api import jobs
from api.deps import require_key, request_id_of
from api.validate import unknown_fields
from api.routes.health import build_health
from wis_common import db, imageio, registry
from wis_common.auth import rate_limit_for
from wis_common.config import cfg
from wis_common.errors import WisError

router = APIRouter()

KNOWN_VIDEO_FIELDS = {
    "model", "prompt", "negative_prompt", "image", "last_image", "width", "height",
    "length", "seconds", "fps", "seed", "steps", "guidance",
    "client_request_id", "priority", "metadata", "callback_url",
    "reference_images", "reference_audio", "reference_videos", "ref_image_size", "upscale",
    "motion_prompt", "speaker_layout", "speaker_mode", "pins",
}

# Sniffed, not trusted from the filename or the declared mime -- the same rule
# `imageio.validate_reference` applies to pictures, for the same reason: the
# bytes are what ComfyUI's decoder will see.
_AUDIO_MAGIC = (
    (b"RIFF", "wav"), (b"fLaC", "flac"), (b"OggS", "ogg"),
    (b"ID3", "mp3"), (b"\xff\xfb", "mp3"), (b"\xff\xf3", "mp3"), (b"\xff\xf2", "mp3"),
)


def sniff_video(data: bytes, field: str) -> str:
    """mp4 / mov / webm by content, or a 400 naming the field."""
    if len(data) > 12 and data[4:8] == b"ftyp":
        return "mov" if data[8:10] == b"qt" else "mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    raise WisError("invalid_request",
                   "reference videos must be MP4, MOV or WebM (verified by content, not by "
                   "filename)", field=field)


def sniff_audio(data: bytes, field: str) -> str:
    """The container these bytes actually are, or a 400 naming the field."""
    for magic, ext in _AUDIO_MAGIC:
        if data.startswith(magic):
            if ext == "wav" and data[8:12] != b"WAVE":
                continue
            return ext
    if len(data) > 12 and data[4:8] == b"ftyp":
        return "m4a"
    raise WisError(
        "invalid_request",
        "reference audio must be WAV, MP3, FLAC, OGG or M4A (verified by content, "
        "not by filename)", field=field)

# 24 fps and the model's 17k+5 stride. Kept here as well as in worker.video so
# the API can report the produced length at submission rather than only after.
FRAME_GRID = 17
FRAME_BASE = 5


def snap_length(frames: int) -> int:
    frames = max(FRAME_BASE, int(frames))
    if (frames - FRAME_BASE) % FRAME_GRID == 0:
        return frames
    return FRAME_BASE + ((frames - FRAME_BASE) // FRAME_GRID + 1) * FRAME_GRID


def _video_models() -> list[str]:
    return [mid for mid, spec in registry.MODELS.items() if spec.get("media") == "video"]


def _reference_video_model() -> tuple[int, str] | None:
    """The video model on this service that conditions on references, if any.

    Looked up rather than hard-coded so the error messages below name whatever
    is actually installed. An error that points at a model this deployment does
    not have is worse than no pointer at all -- the caller spends a round trip
    discovering the suggestion was wrong.
    """
    for mid in _video_models():
        spec = registry.MODELS[mid]
        if registry.accepts_references(mid):
            return int(spec.get("max_reference_images") or 0), mid
    return None


def _ref_hint(field: str, detail: str) -> str:
    """`detail`, plus where to actually go -- or plus nothing, honestly."""
    hint = _reference_video_model()
    if hint is None:
        return (f"{detail}. No model on this service conditions video on "
                f"{field}")
    count, mid = hint
    return (f"{detail}. For reference-conditioned video with up to {count} images "
            f"and native audio, ask for model '{mid}'")


# --- wan2.2-s2v (speech-to-video) ------------------------------------------------
# One picture + exactly one audio clip. Its own checks live here rather than in
# the MiniMax branches above, because its fields mean different things: `image`
# is the person (required), `reference_audio` is the clip that drives the lips
# (exactly one, not addressed by <Audio N> tags), and the length is the audio's.

def _s2v_precheck(body: dict, model_id: str, spec: dict) -> None:
    """400s for the shape of an s2v request, before any payload is decoded."""
    image = body.get("image")
    if image is None:
        raise WisError(
            "invalid_request",
            f"model '{model_id}' needs image: {{b64, mime}} -- a picture of the person "
            "who speaks or sings. It is speech-to-video: one picture plus one audio clip",
            field="image")
    audio = body.get("reference_audio")
    if audio is None or (isinstance(audio, list) and not audio):
        raise WisError(
            "invalid_request",
            f"model '{model_id}' needs reference_audio: [{{b64, mime}}] -- exactly one "
            "speech or singing clip; it drives the lips and becomes the soundtrack",
            field="reference_audio")
    if not isinstance(audio, list):
        raise WisError("invalid_request", "reference_audio must be an array holding one "
                       "{b64, mime} object", field="reference_audio")
    most = int(spec.get("max_reference_audios") or 1)
    if not 1 <= len(audio) <= most:
        raise WisError(
            "invalid_request",
            f"model '{model_id}' takes {'exactly one' if most == 1 else f'1 to {most}'} "
            f"reference_audio clip(s) ({len(audio)} were sent)", field="reference_audio")
    if body.get("speaker_layout") not in (None, "left_right", "right_left"):
        raise WisError("invalid_request", "speaker_layout must be left_right or right_left",
                       field="speaker_layout")
    # "sequence" (default): track 1 is spoken, then track 2. "together": both tracks run on the
    # same timeline (each speaker's lines at their moments, silence elsewhere), so one shot can
    # hold a back-and-forth with each voice driving its own face (2026-11-27).
    if body.get("speaker_mode") not in (None, "sequence", "together"):
        raise WisError("invalid_request", "speaker_mode must be sequence or together",
                       field="speaker_mode")
    if body.get("reference_images") is not None:
        raise WisError(
            "invalid_request",
            f"model '{model_id}' does not read reference_images; send the person's picture "
            "as image: {b64, mime}", field="reference_images")
    if body.get("last_image") is not None:
        raise WisError("invalid_request", f"model '{model_id}' has no last-frame input",
                       field="last_image")
    upscale = body.get("upscale")
    if upscale not in (None, False, "", "off", "none"):
        raise WisError("invalid_request",
                       f"upscale is not available for model '{model_id}' (the 2x upscaler "
                       "is MiniMax H3's)", field="upscale")
    if body.get("length") is not None:
        raise WisError(
            "invalid_request",
            f"model '{model_id}' takes its length from the audio; send `seconds` (optional, "
            "default = the audio's length) instead of `length`", field="length")
    if body.get("seconds") is not None:
        try:
            secs = float(body["seconds"])
        except (TypeError, ValueError):
            raise WisError("invalid_request", "seconds must be a number", field="seconds")
        if not secs > 0:
            raise WisError("invalid_request", "seconds must be greater than 0",
                           field="seconds")


def audio_duration(data: bytes) -> float | None:
    """Duration in seconds of an audio payload, or None if it cannot be read."""
    try:
        import io

        import mutagen

        info = mutagen.File(io.BytesIO(data))
        length = float(getattr(getattr(info, "info", None), "length", 0) or 0)
        return length if length > 0 else None
    except Exception:
        return None


def _s2v_length(body: dict, spec: dict, audio: list[bytes]) -> tuple[float, int, list[str]]:
    """(seconds, frames, notes) for an s2v job, from `seconds` and the audio."""
    fps = float(spec.get("fixed_fps") or 16.0)
    max_seconds = float(spec.get("max_seconds") or 30.0)
    notes: list[str] = []
    # Several tracks (two speakers) play one after the other: the clip is their sum -- or,
    # spoken together, the longest of them.
    lengths = [audio_duration(a) for a in audio]
    together = body.get("speaker_mode") == "together"
    duration = None if not lengths or None in lengths else (max(lengths) if together else sum(lengths))
    if duration is None:
        raise WisError("invalid_request",
                       "could not read the length of reference_audio[0]; send WAV, MP3, "
                       "FLAC, OGG or M4A", field="reference_audio")
    if body.get("seconds") is not None:
        seconds = float(body["seconds"])
        if seconds > duration + 1e-3:
            notes.append(
                f"seconds={seconds:g} is longer than the audio ({duration:.2f} s); the clip "
                f"is driven by the audio, so it was cut to the audio's length")
            seconds = duration
    else:
        seconds = duration
    if seconds > max_seconds:
        raise WisError(
            "invalid_request",
            f"{seconds:.2f} s is too long for this model: at most {max_seconds:g} s per clip "
            f"on this card. Send `seconds` <= {max_seconds:g} to use the start of the audio, "
            "or split the audio into several clips", field="seconds")
    frames = int(seconds * fps + 1e-6)
    if frames < 8:
        raise WisError("invalid_request",
                       f"{seconds:.2f} s is too short; this model needs at least 0.5 s of audio",
                       field="seconds" if body.get("seconds") is not None else "reference_audio")
    seconds = frames / fps
    if body.get("fps") is not None and float(body["fps"]) != fps:
        notes.append(f"fps is fixed at {fps:g} for this model (its audio features are "
                     f"bucketed at {fps:g} fps); the requested {body['fps']} was not applied")
    return seconds, frames, notes


@router.post("/v1/videos")
async def create_video(request: Request, key: dict = Depends(require_key)):
    rid = request_id_of(request)
    body = await request.json()
    if not isinstance(body, dict):
        raise WisError("invalid_request", "request body must be a JSON object")

    available = _video_models()
    if not available:
        raise WisError("unavailable", "no video model is configured on this service")

    model_id = body.get("model") or available[0]
    if not isinstance(model_id, str) or not registry.known(model_id):
        raise WisError("model_not_found", f"unknown model '{model_id}'", field="model")
    if registry.MODELS[model_id].get("media") != "video":
        raise WisError("invalid_request",
                       f"model '{model_id}' does not generate video; available: "
                       f"{', '.join(available)}", field="model")
    spec = registry.MODELS[model_id]
    defaults = spec.get("defaults") or {}

    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise WisError("invalid_request", "prompt is required and must be a non-empty string",
                       field="prompt")
    if len(prompt) > cfg.MAX_PROMPT_CHARS:
        raise WisError("invalid_request",
                       f"prompt must be at most {cfg.MAX_PROMPT_CHARS} characters "
                       f"(received {len(prompt)})", field="prompt")

    width = int(body.get("width") or spec["native_buckets"][0].split("x")[0])
    height = int(body.get("height") or spec["native_buckets"][0].split("x")[1])
    for name, value in (("width", width), ("height", height)):
        if value % 32 or not 32 <= value <= 4096:
            raise WisError("invalid_request",
                           f"{name} must be a multiple of 32 between 32 and 4096",
                           field=name)

    # wan2.2-s2v (speech-to-video) is driven by its audio: its length comes from
    # the clip (or `seconds`), at a fixed 16 fps, and is resolved further down
    # once the audio has been read. Everything below that is frame-grid logic
    # belongs to the MiniMax models and is skipped for it.
    s2v = bool(spec.get("requires_audio"))
    if s2v:
        _s2v_precheck(body, model_id, spec)
    # wan-animate-2 (motion transfer): a picture of who performs + exactly one
    # driving video. Its frames sit on Wan's 4k+1 grid, not MiniMax's 17k+5.
    animate = bool(spec.get("requires_motion_video"))
    if animate:
        if body.get("image") is None:
            raise WisError("invalid_request",
                           f"model '{model_id}' needs image: {{b64, mime}} -- the character "
                           "who performs the movements", field="image")
        vids = body.get("reference_videos")
        if not isinstance(vids, list) or len(vids) != 1:
            raise WisError("invalid_request",
                           f"model '{model_id}' needs reference_videos: [{{b64, mime}}] -- "
                           "exactly one video whose movements are copied",
                           field="reference_videos")
    # A model on Wan's 4k+1 frame grid (wan2.2-i2v-lightning, 2026-12-17) runs at its fixed fps
    # and needs its start picture; MiniMax's 17k+5 snapping below does not apply to it.
    wan_grid = spec.get("frame_grid") == "4k+1"
    if wan_grid and spec.get("requires_image") and body.get("image") is None:
        raise WisError("invalid_request", f"model '{model_id}' needs image: {{b64, mime}} -- "
                       "the first frame", field="image")
    fps = float(body.get("fps") or defaults.get("fps", 24.0))
    if s2v or wan_grid:
        fps = float(spec.get("fixed_fps") or 16.0)
    # `seconds` is a convenience: the consumer's admin surface is in seconds and
    # the model's is in frames, and converting in one place beats each caller
    # doing it. The frame count is authoritative and is what gets reported.
    if s2v:
        length = 0  # resolved from the audio below
    elif body.get("seconds") is not None and body.get("length") is None:
        length = int(round(float(body["seconds"]) * fps))
    else:
        length = int(body.get("length") or defaults.get("length", 124))
    remake = bool(spec.get("requires_source_video"))
    if remake:
        vids = body.get("reference_videos")
        if not isinstance(vids, list) or len(vids) != 1:
            raise WisError("invalid_request",
                           f"model '{model_id}' needs reference_videos: [{{b64, mime}}] -- "
                           "exactly one source video (24 fps) to remake", field="reference_videos")
        if not body.get("reference_images"):
            raise WisError("invalid_request",
                           f"model '{model_id}' needs 1-4 reference_images: frames of the "
                           "source redrawn with the change (<Picture 1>...)",
                           field="reference_images")
        pins = body.get("pins")
        if pins is not None and (not isinstance(pins, list) or len(pins) != len(
                body["reference_images"]) or not all(isinstance(p, int) and p >= 0 for p in pins)):
            raise WisError("invalid_request", "pins must list one source frame (an integer) "
                           "per reference image, or be left out", field="pins")
    if animate or wan_grid:
        length = max(5, 4 * round((length - 1) / 4) + 1)
    elif not s2v:
        length = snap_length(length)
    if remake and length < int(spec.get("min_length_frames") or 0):
        raise WisError("invalid_request",
                       f"length must be at least {spec['min_length_frames']} frames "
                       f"({spec['min_length_frames'] / fps:.2f} s) for model '{model_id}'",
                       field="length")
    max_frames = spec.get("max_length_frames")
    if max_frames and length > max_frames:
        raise WisError("invalid_request",
                       f"length must be at most {max_frames} frames "
                       f"({max_frames / fps:.1f} s at {fps:g} fps); {length} was requested",
                       field="length")

    # The starting image is `image`, and a caller who guesses `reference_images`
    # is guessing the one field the whole image-to-video feature runs through.
    # Reported-not-rejected is the right rule for a spare key that changes
    # nothing; this one silently turns image-to-video into text-to-video, at a
    # video's worth of card time per attempt. Measured: the consumer sent
    # `reference_images: [{..., role: "first_frame"}]` from 2026-09-05 and every
    # job ran from the prompt alone. Same shape, and same answer, as a pack layer
    # sending `reference_images` -- a 400 that names where the field really is.
    # Which of the two MiniMax H3 checkpoints answers decides what the caller is
    # even allowed to send, so this is resolved before any of it is validated.
    #
    #   minimax-h3-i2v   (fl2va)  -- `image` / `last_image`, silent output
    #   minimax-h3-ref2v (ref2va) -- `reference_images` / `reference_audio`,
    #                                native stereo output
    #
    # Neither model quietly tolerates the other's fields. That is the whole
    # lesson of this endpoint: until 2026-09-06 a consumer sent its starting
    # image as `reference_images` for two days and every job ran from the prompt
    # alone, because an unread field looks exactly like an accepted one.
    takes_references = registry.accepts_references(model_id)
    max_refs = spec.get("max_reference_images") or 0
    max_audio = spec.get("max_reference_audios") or 0

    reference_images_b64: list[str] = []
    raw_refs = body.get("reference_images")
    if raw_refs is not None:
        if not takes_references:
            raise WisError(
                "invalid_request",
                _ref_hint("reference images",
                          f"model '{model_id}' does not read reference_images; a "
                          "starting image is a top-level object: image: {b64, mime}. "
                          "Sending it as a reference entry generates from the prompt "
                          "alone, whatever `role` it carries"),
                field="reference_images")
        if not isinstance(raw_refs, list):
            raise WisError("invalid_request", "reference_images must be an array",
                           field="reference_images")
        if len(raw_refs) > max_refs:
            # Refused, not truncated. The prompt addresses references by
            # position -- <Picture 7> is the seventh one sent -- so dropping the
            # tail silently would leave every tag past the cut pointing at
            # nothing while the request still looked accepted.
            raise WisError(
                "invalid_request",
                f"model '{model_id}' conditions on at most {max_refs} reference images "
                f"({len(raw_refs)} were sent). They are addressed positionally from the "
                "prompt as <Picture 1>..<Picture N>, so the extras are refused rather "
                "than dropped", field="reference_images")
        for i, entry in enumerate(raw_refs):
            if not isinstance(entry, dict) or not isinstance(entry.get("b64"), str):
                raise WisError("invalid_request",
                               f"reference_images[{i}].b64 is required and must be a string",
                               field="reference_images")
            try:
                data = base64.b64decode(entry["b64"], validate=True)
            except (binascii.Error, ValueError):
                raise WisError("invalid_reference_image",
                               f"reference_images[{i}].b64 is not valid base64",
                               field="reference_images")
            imageio.validate_reference(data, entry.get("mime"), field="reference_images")
            reference_images_b64.append(entry["b64"])

    reference_audio_b64: list[dict] = []
    raw_audio_bytes: list[bytes] = []
    raw_audio = body.get("reference_audio")
    if raw_audio is not None:
        if not max_audio:
            raise WisError(
                "invalid_request",
                _ref_hint("reference audio",
                          f"model '{model_id}' has no audio input; it decodes a "
                          "video-only latent and its output is silent"),
                field="reference_audio")
        if not isinstance(raw_audio, list):
            raise WisError("invalid_request", "reference_audio must be an array",
                           field="reference_audio")
        if len(raw_audio) > max_audio:
            raise WisError(
                "invalid_request",
                f"model '{model_id}' conditions on at most {max_audio} reference audio "
                f"clips ({len(raw_audio)} were sent); they are addressed from the prompt "
                "as <Audio 1>..<Audio N>", field="reference_audio")
        limit = cfg.MAX_REFERENCE_MB * 1024 * 1024
        for i, entry in enumerate(raw_audio):
            if not isinstance(entry, dict) or not isinstance(entry.get("b64"), str):
                raise WisError("invalid_request",
                               f"reference_audio[{i}].b64 is required and must be a string",
                               field="reference_audio")
            try:
                data = base64.b64decode(entry["b64"], validate=True)
            except (binascii.Error, ValueError):
                raise WisError("invalid_request",
                               f"reference_audio[{i}].b64 is not valid base64",
                               field="reference_audio")
            if not data:
                raise WisError("invalid_request", f"reference_audio[{i}] is empty",
                               field="reference_audio")
            if len(data) > limit:
                raise WisError("payload_too_large",
                               f"reference audio exceeds the {cfg.MAX_REFERENCE_MB} MB limit",
                               field="reference_audio")
            reference_audio_b64.append(
                {"b64": entry["b64"], "ext": sniff_audio(data, "reference_audio")})
            raw_audio_bytes.append(data)

    # Reference videos (ref2va only): <Video 1>..<Video 3> in the prompt. The node reads
    # them as 24 fps frames, 2-15 s; it trims anything longer to the clip's own length.
    # Added 2026-11-24 -- the slots were always in the node, never wired up here.
    reference_videos_b64: list[dict] = []
    raw_videos = body.get("reference_videos")
    max_videos = spec.get("max_reference_videos") or 0
    if raw_videos is not None:
        if not max_videos:
            raise WisError("invalid_request",
                           f"model '{model_id}' does not read reference_videos; "
                           "minimax-h3-ref2v does", field="reference_videos")
        if not isinstance(raw_videos, list):
            raise WisError("invalid_request", "reference_videos must be an array",
                           field="reference_videos")
        if len(raw_videos) > max_videos:
            raise WisError(
                "invalid_request",
                f"model '{model_id}' conditions on at most {max_videos} reference videos "
                f"({len(raw_videos)} were sent); they are addressed from the prompt as "
                "<Video 1>..<Video N>", field="reference_videos")
        limit = cfg.MAX_REFERENCE_MB * 1024 * 1024
        for i, entry in enumerate(raw_videos):
            if not isinstance(entry, dict) or not isinstance(entry.get("b64"), str):
                raise WisError("invalid_request",
                               f"reference_videos[{i}].b64 is required and must be a string",
                               field="reference_videos")
            try:
                data = base64.b64decode(entry["b64"], validate=True)
            except (binascii.Error, ValueError):
                raise WisError("invalid_request",
                               f"reference_videos[{i}].b64 is not valid base64",
                               field="reference_videos")
            if len(data) > limit:
                raise WisError("payload_too_large",
                               f"reference video exceeds the {cfg.MAX_REFERENCE_MB} MB limit; "
                               "send it at the clip's size, 24 fps, at most 15 s",
                               field="reference_videos")
            reference_videos_b64.append(
                {"b64": entry["b64"], "ext": sniff_video(data, "reference_videos")})

    s2v_seconds = None
    s2v_notes: list[str] = []
    if s2v:
        s2v_seconds, length, s2v_notes = _s2v_length(body, spec, raw_audio_bytes)

    ref_image_size = body.get("ref_image_size")
    if ref_image_size is not None:
        if not takes_references:
            raise WisError("invalid_request",
                           f"ref_image_size does not apply to model '{model_id}'",
                           field="ref_image_size")
        if ref_image_size not in ("match", "max"):
            raise WisError("invalid_request",
                           "ref_image_size must be 'match' (scale references to the "
                           "output's pixel area) or 'max' (2048 px short edge, stronger "
                           "identity, several times slower)", field="ref_image_size")

    # Opt-in, off by default: generated at width x height, delivered at twice that.
    upscale = body.get("upscale")
    if upscale in (False, "", "off", "none"):
        upscale = None
    if upscale is not None and upscale not in ("latent", "refine"):
        raise WisError("invalid_request",
                       "upscale must be 'latent' (2x latent upscale, then decode) or "
                       "'refine' (2x upscale plus a short second sampling pass for detail; "
                       "slower, and may run out of GPU memory at large sizes)",
                       field="upscale")

    def _decode_frame(value, field):
        if not isinstance(value, dict) or not isinstance(value.get("b64"), str):
            raise WisError("invalid_request", f"{field}.b64 is required when {field} is given",
                           field=field)
        try:
            data = base64.b64decode(value["b64"], validate=True)
        except (binascii.Error, ValueError):
            raise WisError("invalid_reference_image", f"{field}.b64 is not valid base64",
                           field=field)
        imageio.validate_reference(data, value.get("mime"), field=field)
        return value["b64"]

    first_frame_b64 = None
    last_frame_b64 = None
    # MiniMax H3 ref2va has no first-frame INPUT, but its conditioning takes anchors:
    # MiniMaxH3AddGuide pins an image at a frame index (0 = first, -1 = last). Added
    # 2026-12-17 so ref2v can animate a picture (Batiyao video.animate). Viggle still has no
    # anchor and keeps the 400 below.
    anchors = (spec.get("comfy") or {}).get("graph") == "minimax_h3_ref2v"
    image = body.get("image")
    if image is not None:
        if takes_references and not anchors:
            # ref2va has no first-frame slot at all. Accepting this and wiring it
            # nowhere is the exact failure this endpoint already carries one 400
            # for, so it gets its own.
            raise WisError(
                "invalid_request",
                f"model '{model_id}' has no first-frame input; it conditions on a "
                "reference SET rather than animating from one frame. Send the picture "
                "in reference_images: [{b64, mime}] and refer to it in the prompt as "
                "<Picture 1>", field="image")
        first_frame_b64 = _decode_frame(image, "image")

    if body.get("last_image") is not None:
        if takes_references and not anchors:
            raise WisError("invalid_request",
                           f"model '{model_id}' has no last-frame input",
                           field="last_image")
        if first_frame_b64 is None and not anchors:
            # The worker reads the closing frame as references[1]; with no
            # opening frame it would land in the first_frame slot instead and
            # the clip would start where it was meant to end.
            raise WisError("invalid_request",
                           "last_image requires image; a closing frame with no opening "
                           "frame would be used as the opening one", field="last_image")
        last_frame_b64 = _decode_frame(body["last_image"], "last_image")

    normalized = {
        "kind": "video",
        "prompt": prompt.strip(),
        "negative_prompt": body.get("negative_prompt"),
        "width": width, "height": height,
        "length": length, "fps": fps,
        "seed": body.get("seed"),
        "steps": body.get("steps"),
        "guidance": body.get("guidance"),
        "first_frame_b64": first_frame_b64,
        "last_frame_b64": last_frame_b64,
        "reference_images_b64": reference_images_b64,
        "reference_audio_b64": reference_audio_b64,
        "reference_videos_b64": reference_videos_b64,
        "motion_prompt": body.get("motion_prompt") if animate else None,
        "speaker_layout": body.get("speaker_layout") or "left_right",
        "speaker_mode": body.get("speaker_mode") or "sequence",
        "pins": body.get("pins") if remake else None,
        "ref_image_size": ref_image_size,
        "upscale": upscale,
        "seconds": s2v_seconds,
        "client_request_id": body.get("client_request_id"),
        "priority": body.get("priority", "normal"),
        "priority_rank": 1,
        "metadata": body.get("metadata"),
        "callback_url": body.get("callback_url"),
        "n": 1,
        "reference_images": [],
        "references_withheld": 0,
    }
    # `supported_sizes.max_pixels` is what the FORMAT allows; the card is a
    # separate and much lower limit, and until 2026-09-06 only the first was
    # stated anywhere. A caller read `w*h <= 2359296`, sent 768x1344 (1.03 MP,
    # comfortably under it), waited several minutes and got
    # "SamplerCustomAdvanced: VRAM grow failed: 385355776 bytes" -- a 20.9 GB
    # model on a 24 GB card, the sampler wanting 385 MB more than existed.
    #
    # Said at SUBMIT, not enforced. The true ceiling is somewhere between the
    # largest native bucket and the size that failed, and nobody has measured
    # where: refusing on a guessed number would reject work this card can
    # actually do, on a box whose free VRAM depends on what else is resident.
    # A note costs nothing, arrives before the minutes are spent, and leaves the
    # decision with the caller -- who may know the card is otherwise idle.
    buckets = spec.get("native_buckets") or []
    bucket_pixels = 0
    for bucket in buckets:
        try:
            bw, bh = (int(part) for part in bucket.lower().split("x"))
        except (ValueError, AttributeError):
            continue
        bucket_pixels = max(bucket_pixels, bw * bh)
    if bucket_pixels and width * height > bucket_pixels:
        normalized.setdefault("service_notes", []).append(
            f"{width}x{height} is {width * height / 1e6:.2f} MP, above this model's largest "
            f"native bucket ({', '.join(buckets)}). The format allows it and it is not "
            "refused, but on this card a video above the bucket usually fails on VRAM part "
            "way through. Generating at a bucket and scaling the result yourself is the "
            "reliable route to a larger clip"
        )

    stray = unknown_fields(body, KNOWN_VIDEO_FIELDS)
    if stray:
        # setdefault().append(), not assignment. Every other note on this route
        # appends; this one replaced the list, so it would have silently deleted
        # any note added before it -- and the size warning above is added before
        # it. A caller sending one stray key would have lost the warning that
        # their request is too large for the card.
        normalized.setdefault("service_notes", []).append(
            f"unrecognised field(s) ignored: {', '.join(stray)}; nothing reads them, "
            "so anything they were meant to configure did not happen")
    # Reported, not enforced. The references ARE applied either way -- they ride
    # through every sampling step regardless of the wording -- but MiniMax's own
    # guidance and ComfyUI's template both say ref2va output is markedly weaker
    # when the prompt does not address the references by tag. A caller who
    # attached nine pictures and described the scene in free prose has almost
    # certainly not decided to skip the tags; they have not heard of them.
    if reference_images_b64 and "<Picture" not in prompt:
        normalized.setdefault("service_notes", []).append(
            f"{len(reference_images_b64)} reference image(s) were applied, but the "
            "prompt does not address any of them. This model resolves references "
            "positionally from tags in the prompt text -- <Picture 1> is the first "
            "entry in reference_images. Naming them (\"<Picture 1> is the hero; put "
            "<Picture 1> on the rooftop from <Picture 2>\") is what the model is "
            "tuned for, and untagged references condition it much more weakly")
    for note in s2v_notes:
        normalized.setdefault("service_notes", []).append(note)
    if reference_videos_b64 and "<Video" not in prompt and not animate:
        normalized.setdefault("service_notes", []).append(
            f"{len(reference_videos_b64)} reference video(s) were applied, but the prompt "
            "does not address any of them as <Video 1>..<Video N>")
    if reference_audio_b64 and "<Audio" not in prompt and not s2v:
        normalized.setdefault("service_notes", []).append(
            f"{len(reference_audio_b64)} reference audio clip(s) were applied, but the "
            "prompt does not address any of them as <Audio 1>..<Audio N>")
    if body.get("negative_prompt") and not spec.get("supports_negative_prompt"):
        normalized.setdefault("service_notes", []).append(
            f"model '{model_id}' emits positive conditioning only; the negative prompt "
            "was not applied")
    elif body.get("negative_prompt") and s2v and float(
            body.get("guidance") if body.get("guidance") is not None
            else defaults.get("guidance", 1.0)) <= 1.0:
        normalized.setdefault("service_notes", []).append(
            "the negative prompt was wired in but has no effect at guidance 1.0 (this "
            "model's 4-step default); ComfyUI skips the negative pass at cfg 1")
    if body.get("callback_url"):
        # Accepted in the schema but NOT yet delivered: the callback machinery is
        # pack-level and has not been extended to video jobs. Saying so is the
        # whole point -- an accepted-and-ignored field is the exact defect class
        # this service spent 2026-09-05 removing, and shipping a fresh one while
        # the ink was drying would be indefensible. Poll the job until this note
        # disappears.
        normalized.setdefault("service_notes", []).append(
            "callback_url is not yet delivered for video jobs; poll "
            "GET /v1/images/{id} instead. This note will disappear when it works.")

    health, status = build_health()
    if status == 503:
        raise WisError("unavailable", health.get("detail") or "service is not ready",
                       retry_after=20)

    allowed, remaining, reset = db.take_rate_token(key["key_id"], rate_limit_for(key, cfg.RATE_LIMIT_PER_HOUR))
    if not allowed:
        raise WisError("rate_limited", "hourly request limit reached", retry_after=int(reset))

    job_id = jobs.create(normalized, key, model_id, None)
    row = jobs.get_row(job_id, key)
    payload = jobs.serialize(row, include_queue=True)
    payload["length"] = length
    payload["fps"] = fps
    if s2v:
        payload["seconds"] = round(s2v_seconds, 4)
    return JSONResponse(payload, status_code=202, headers={"X-Request-Id": rid})


@router.delete("/v1/videos/{job_id}")
async def cancel_video(job_id: str, key: dict = Depends(require_key)):
    """Alias for `DELETE /v1/images/{job_id}`.

    A video job has always been cancellable -- it is an ordinary job row and the
    images route cancels it. But the consumer tried
    `POST /v1/images/{id}/cancel`, `POST /v1/videos/{id}/cancel` and
    `DELETE /v1/videos/{id}`, got 404 from all three, and concluded video jobs
    cannot be stopped. They then watched a minutes-long generation they did not
    want run to completion on the one GPU.

    A capability reachable only by guessing the right verb on the other
    endpoint's path is not much better than an absent one, and it is worst
    exactly here: a video is the most expensive thing this box produces.
    """
    row = jobs.get_row(job_id, key)
    jobs.cancel(row)
    row = jobs.get_row(job_id, key)
    return jobs.serialize(row)


@router.get("/v1/videos/{job_id}")
async def get_video(job_id: str, key: dict = Depends(require_key)):
    """Alias for `GET /v1/images/{job_id}`.

    A video job is an ordinary job row and has always been fetchable from the
    images endpoint, but "POST /v1/videos returns something you fetch from
    /v1/images" is not a thing anyone guesses: the consumer lost three attempts
    to a 404 here before reading the id prefix. Costing a client three failures
    to save one route is the wrong trade.
    """
    row = jobs.get_row(job_id, key)
    return jobs.serialize(row, include_queue=True)
