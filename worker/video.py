"""Video generation, run on the local ComfyUI.

Deliberately NOT routed through `worker.pipeline`. That path is image-shaped
all the way down -- matting, the alpha envelope, the upscale to exact
dimensions, the retry loop that steers composition -- and none of it means
anything for a clip. Sharing it would have meant threading a `is_video` flag
through every one of those stages, which is how the per-role bugs of 2026-09-05
were built. A separate, much smaller path is the honest shape.

What it does share is the parts that are genuinely common: the same ComfyUI
client, the same graph builders, the same GPU discipline, the same job row.
"""
from __future__ import annotations

import base64
import io
import logging

from PIL import Image

from wis_common.config import cfg
from wis_common.registry import MODELS
from worker import comfy, gpu, workflows

log = logging.getLogger("wis.video")

# 24 fps and the model's 17k+5 stride: 5, 22, 39 ... 124 is ~5 s.
FRAME_GRID = 17
FRAME_BASE = 5


def snap_length(frames: int) -> int:
    """The frame count the model will actually produce for a request.

    The node snaps up to its own grid, so a caller asking for 120 gets 124. The
    difference matters downstream: a wallpaper loop has to land on a real frame
    count, not a requested one, so the produced value is what gets reported.
    """
    frames = max(FRAME_BASE, int(frames))
    if (frames - FRAME_BASE) % FRAME_GRID == 0:
        return frames
    steps = (frames - FRAME_BASE) // FRAME_GRID + 1
    return FRAME_BASE + steps * FRAME_GRID


def time_budget(request: dict) -> float:
    """Wall-clock seconds a video job may take. Talking clips (InfiniteTalk, S2V) take
    time linear in their length, so a fixed 900 s cap killed a 41 s two-person shot
    that was progressing normally (2026-11-27). The worker's job deadline and the
    ComfyUI wait both use this one number, so the two can never disagree again."""
    budget = float(cfg.MAX_JOB_SECONDS)
    try:
        graph_name = (MODELS[request["model"]].get("comfy") or {}).get("graph")
        seconds = float(request.get("seconds") or 0)
    except Exception:
        return budget
    if graph_name == "wan_s2v" and seconds:
        # Generous per-chunk budget + load time.
        budget = max(budget, 300 + 240 * workflows.s2v_plan(seconds)[1])
    elif graph_name == "infinitetalk" and seconds:
        fps = float(MODELS[request["model"]].get("fixed_fps") or 25.0)
        length = max(5, int(seconds * fps))
        budget = max(budget, 300 + 180 * workflows.infinitetalk_chunks(length))
    return budget


def run_video_job(request: dict, progress) -> dict:
    """Generate one clip. Returns {"video": bytes, "content_type", "length", "fps"}."""
    model_id = request["model"]
    spec = MODELS[model_id]
    conf = spec.get("comfy") or {}
    defaults = spec.get("defaults") or {}

    width = int(request["width"])
    height = int(request["height"])
    graph_name = conf["graph"]
    s2v = graph_name == "wan_s2v"
    talk = graph_name == "infinitetalk"
    if talk:
        fps = float(spec.get("fixed_fps") or 25.0)
        requested = length = max(5, int(float(request["seconds"]) * fps))
    elif s2v:
        # Wan2.2-S2V: the length is the (trimmed) driving audio's, at a fixed
        # 16 fps. The route has already resolved `seconds` from the audio.
        s2v_frames, s2v_chunks, s2v_seconds = workflows.s2v_plan(float(request["seconds"]))
        requested = length = s2v_frames
        fps = float(workflows.S2V_FPS)
    else:
        requested = int(request.get("length") or defaults.get("length", 124))
        # Wan Animate frames are on Wan's 4k+1 grid (set by the route), not MiniMax's.
        length = (requested if graph_name == "wan_animate2" or spec.get("frame_grid") == "4k+1"
                  else snap_length(requested))
        fps = float(request.get("fps") or defaults.get("fps", 24.0))
    steps = int(request.get("steps") or defaults.get("steps", 20))
    guidance = float(request.get("guidance") if request.get("guidance") is not None
                     else defaults.get("guidance", 5.0))
    seed = int(request.get("seed") or 0)

    client = comfy.ComfyClient()
    if not client.wait_available(120):
        raise RuntimeError("the ComfyUI backend is not reachable")

    # Give ComfyUI the whole card BEFORE it loads 20 GB of weights. The video
    # VAE decode is the memory spike -- it holds every frame at once -- and it
    # runs after sampling, when the transformer is still resident. Anything this
    # process is holding is dead weight for the whole job.
    progress(4, "freeing the card")
    # And this worker's OWN resident image model too: ensure_free() never evicts it, and
    # on 2026-11-24 klein (14 GB, left from the shot's painted frames) left 8.4 GB for a
    # 243-frame Viggle remake, which ran out of memory three times. A klein reload costs
    # ~3 s; a video costs minutes.
    from worker.models import manager
    manager.unload_all("video generation needs the whole card")
    gpu.ensure_free("video generation", release_comfy=False)

    # Two shapes share this function, and the list means a different thing in
    # each. For `minimax_h3_i2v` it is positional -- [0] is the opening frame,
    # [1] the closing one. For `minimax_h3_ref2v` it is the reference set, and
    # index i is what the prompt calls <Picture i+1>. Both are order-sensitive,
    # so nothing here sorts, de-duplicates or skips a slot.
    references: list[str] = []
    anchors: dict[str, str] = {}

    if graph_name in ("minimax_h3_ref2v", "viggle_remake"):
        ref_b64 = request.get("reference_images_b64") or []
        for i, item in enumerate(ref_b64):
            progress(6 + i, f"uploading reference image {i + 1} of {len(ref_b64)}")
            frame = Image.open(io.BytesIO(base64.b64decode(item))).convert("RGB")
            references.append(client.upload_image(frame, f"wis_video_ref{i}.png"))
        # ref2v only: the opening / closing frame as anchors (MiniMaxH3AddGuide), not refs.
        for key, fname in (("first_frame_b64", "wis_video_anchor_first.png"),
                           ("last_frame_b64", "wis_video_anchor_last.png")):
            if graph_name == "minimax_h3_ref2v" and request.get(key):
                progress(9, "uploading the anchored frame")
                frame = Image.open(io.BytesIO(base64.b64decode(request[key]))).convert("RGB")
                anchors[key] = client.upload_image(frame, fname)
    else:
        first_b64 = request.get("first_frame_b64")
        if first_b64:
            progress(8, "uploading the first frame")
            frame = Image.open(io.BytesIO(base64.b64decode(first_b64))).convert("RGB")
            references.append(client.upload_image(frame, "wis_video_first.png"))
        last_b64 = request.get("last_frame_b64")
        if last_b64:
            # The builder reads this as references[1], so an opening frame must
            # already be in the list. A last frame with no first frame is a
            # 400 on the route rather than a silent re-index here.
            progress(9, "uploading the closing frame")
            frame = Image.open(io.BytesIO(base64.b64decode(last_b64))).convert("RGB")
            references.append(client.upload_image(frame, "wis_video_last.png"))

    audio_references: list[str] = []
    for i, item in enumerate(request.get("reference_audio_b64") or []):
        progress(10, f"uploading reference audio {i + 1}")
        raw = base64.b64decode(item.get("b64") if isinstance(item, dict) else item)
        ext = (item.get("ext") if isinstance(item, dict) else None) or "wav"
        audio_references.append(
            client.upload_audio(raw, f"wis_video_ref{i}.{ext}", f"audio/{ext}"))

    video_references: list[str] = []
    for i, item in enumerate(request.get("reference_videos_b64") or []):
        progress(11, f"uploading reference video {i + 1}")
        ext = item.get("ext") or "mp4"
        video_references.append(client.upload_audio(
            base64.b64decode(item["b64"]), f"wis_video_refvid{i}.{ext}",
            "video/webm" if ext == "webm" else "video/mp4"))

    builder = workflows.BUILDERS[graph_name]
    kwargs = dict(negative_prompt=request.get("negative_prompt"), length=length, fps=fps)
    if graph_name == "minimax_h3_ref2v":
        kwargs["audio_references"] = audio_references
        kwargs["video_references"] = video_references
        kwargs["anchor_first"] = anchors.get("first_frame_b64")
        kwargs["anchor_last"] = anchors.get("last_frame_b64")
    if graph_name == "viggle_remake":
        kwargs["video_references"] = video_references
        kwargs["pins"] = request.get("pins")
    if graph_name == "wan_animate2":
        kwargs["video_references"] = video_references
        kwargs["motion_prompt"] = request.get("motion_prompt")
        kwargs["ref_image_size"] = request.get("ref_image_size")
    if s2v:
        kwargs = dict(negative_prompt=request.get("negative_prompt"),
                      audio_references=audio_references, seconds=s2v_seconds)
    if talk:
        kwargs = dict(audio_references=audio_references, length=length, fps=fps,
                      speaker_layout=request.get("speaker_layout") or "left_right",
                      speaker_mode=request.get("speaker_mode") or "sequence")
    graph = builder(
        spec, request["prompt"], width, height, steps, guidance, seed, references,
        **kwargs,
    )
    upscale = None if s2v else request.get("upscale")
    if upscale:
        # Generated at the requested size, delivered at twice it (see apply_upscale).
        graph = workflows.apply_upscale(graph, upscale, width, height, spec)
        # The 2x decode (and a refine pass at 4x the pixels) needs the whole card.
        # ensure_free() never evicts this worker's OWN resident image model, and a
        # 14 GB klein left over from a picture job OOMed the first refine test on
        # 2026-11-21 with ComfyUI holding only 8 GB. Plain clips tolerate it; these
        # don't. Costs the next picture job one reload from page cache.
        from worker.models import manager
        manager.unload_all("2x video upscale needs the whole card")
        gpu.ensure_free("upscaled video generation", release_comfy=False)

    progress(12, f"generating {length} frames at {fps:g} fps")
    prompt_id = client.submit(graph)
    log.info("submitted %s to ComfyUI as %s (%sx%s, %s frames, %s steps, seed %s, "
             "%s refs, %s audio, upscale %s)",
             model_id, prompt_id, width, height, length, steps, seed,
             len(references), len(audio_references), upscale or "off")

    def on_progress(fraction: float) -> None:
        progress(12 + int(fraction * 78))

    timeout = time_budget(request)
    entry = client.wait(prompt_id, timeout=timeout, on_progress=on_progress)

    videos = client.video_outputs(entry)
    if not videos:
        raise RuntimeError("ComfyUI produced no video output")
    progress(92, "downloading the clip")
    data = client.fetch_bytes(videos[0])

    # Hand the card back before returning. The next job -- very likely an image
    # layer of somebody's pack -- should not have to evict 20 GB itself.
    gpu.release_comfy("video generation finished")

    name = videos[0].get("filename", "")
    return {
        "video": data,
        "references_applied": len(references),
        "audio_references_applied": len(audio_references),
        "video_references_applied": len(video_references),
        # ref2va decodes a joint audio+video latent, so its MP4 carries a real
        # soundtrack; the fl2va i2v path decodes video only and is silent. The
        # caller is told which it got rather than having to probe the file.
        # wan_s2v muxes the (trimmed) driving audio itself into the MP4.
        "has_audio": graph_name in ("minimax_h3_ref2v", "wan_s2v"),
        "content_type": "video/mp4" if name.endswith(".mp4") else "application/octet-stream",
        "filename": name,
        "length": length,
        "requested_length": requested,
        "fps": fps,
        "width": width * 2 if upscale else width,
        "height": height * 2 if upscale else height,
        "generated_width": width,
        "generated_height": height,
        "upscale": upscale,
        "driving_audio_seconds": round(s2v_seconds, 4) if s2v else None,
        "seed": seed,
        "steps": steps,
        "guidance": guidance,
    }
