"""Generation on a local ComfyUI, behind the same interface as a diffusers pipeline.

The worker has one place where an image is actually produced -- `pipeline._generate`,
which calls `pipe(**call)` and reads `.images[0]`. Everything on either side of that
(prompt building, reference conditioning, matting, the alpha gates, upscaling, the
retry/steer loop) is engine-agnostic. So the ComfyUI backend is introduced as an
object that *is* callable like a diffusers pipeline rather than as a second code
path: `ComfyPipeline` below is what `manager.image_pipeline()` hands back for a model
whose registry entry says `engine: comfy`, and nothing downstream can tell.

Why run generation out of process at all:

  * ComfyUI streams weights from mmap'd files and manages its own offload, so it
    does not reproduce the diffusers `enable_model_cpu_offload` behaviour that keeps
    every component in host RAM at once (34.9 GiB to load bf16 klein, measured).
  * It reads the ~445 GB model library that already exists on this box, including
    formats diffusers cannot load at all -- the ComfyUI-scaled fp8 checkpoints and,
    via ComfyUI-GGUF, GGUF quantizations.

The deliberate limitation: `__call__` takes exactly the arguments this backend can
honour. `pipeline._supported` filters a call against the signature, so leaving
`negative_prompt`, `true_cfg_scale` and `strength` off means they are dropped and
reported to the caller as unhonoured -- the same advisory FLUX.2 already produces
in-process -- instead of being silently accepted and ignored.
"""
from __future__ import annotations

import io
import json
import logging
import time
import uuid

import httpx
from PIL import Image

from wis_common.config import cfg

log = logging.getLogger("wis.comfy")

# ComfyUI accepts a submission immediately and runs it on its own queue, so every
# wait here is a poll. Short enough to keep step progress moving, long enough not
# to sit on the server during a long sampler run.
_POLL_SECONDS = 0.5
_HTTP_TIMEOUT = 30.0
# Video payloads are megabytes rather than kilobytes; the control-plane
# timeout is far too short to pull one.
_VIDEO_TIMEOUT = 600.0


# What counts as a video coming back from ComfyUI. Matched on the filename
# because the output KEY it arrives under is a property of the ComfyUI build,
# while the extension is a property of the file.
VIDEO_SUFFIXES = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".gif")


class ComfyError(RuntimeError):
    """A failure that belongs to the backend, not to the requested image."""


class ComfyClient:
    """The subset of ComfyUI's HTTP API this service needs."""

    def __init__(self, base_url: str | None = None) -> None:
        self.base = (base_url or cfg.COMFY_URL).rstrip("/")
        if not self.base:
            raise ComfyError("WIS_COMFY_URL is not set; the ComfyUI backend is disabled")
        self.client_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ status
    def available(self) -> bool:
        """True when the backend answers. Never raises: callers use it to report
        readiness, and a health check that throws is worse than one that says no."""
        try:
            r = httpx.get(f"{self.base}/system_stats", timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    def wait_available(self, seconds: float) -> bool:
        """available(), retried for up to `seconds`. ComfyUI starts after this worker
        on a reboot and takes ~10-60 s to answer; a job claimed in that gap used to
        fail outright ("not reachable") -- 15 jobs on 2026-11-22 alone."""
        deadline = time.monotonic() + seconds
        while True:
            if self.available():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(3)

    def object_info(self, node: str | None = None) -> dict:
        """The server's own node schema. Used to validate a graph against the
        ComfyUI actually running rather than against the one we developed on."""
        url = f"{self.base}/object_info" + (f"/{node}" if node else "")
        r = httpx.get(url, timeout=_HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json()

    # ------------------------------------------------------------------ inputs
    def upload_image(self, image: Image.Image, name: str) -> str:
        """Put a reference image where a LoadImage node can see it.

        Returns the name ComfyUI stored it under, which is not necessarily the
        one we asked for -- it de-duplicates and may add a suffix, and using the
        requested name instead is how you silently condition on a previous job's
        reference.
        """
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        buf.seek(0)
        r = httpx.post(
            f"{self.base}/upload/image",
            files={"image": (name, buf, "image/png")},
            data={"type": "input", "overwrite": "true"},
            timeout=_HTTP_TIMEOUT,
        )
        r.raise_for_status()
        body = r.json()
        stored = body.get("name") or name
        subfolder = body.get("subfolder") or ""
        return f"{subfolder}/{stored}" if subfolder else stored

    def upload_audio(self, data: bytes, name: str, content_type: str = "audio/wav") -> str:
        """Put a reference audio clip where a LoadAudio node can see it.

        The same `/upload/image` endpoint: despite the name it is a generic
        write into ComfyUI's input directory and does no image decoding at all
        -- it takes the bytes off the form field and writes them out. LoadAudio
        then lists that directory filtered by content type, so a `.wav` or
        `.mp3` landed there is selectable by filename exactly as an image is.

        Returns the stored name, which -- as with `upload_image` -- is not
        necessarily the requested one: ComfyUI de-duplicates and may add a
        suffix, and reusing the name we asked for is how you silently condition
        on a previous job's audio.
        """
        r = httpx.post(
            f"{self.base}/upload/image",
            files={"image": (name, io.BytesIO(data), content_type)},
            data={"type": "input", "overwrite": "true"},
            timeout=_HTTP_TIMEOUT,
        )
        r.raise_for_status()
        body = r.json()
        stored = body.get("name") or name
        subfolder = body.get("subfolder") or ""
        return f"{subfolder}/{stored}" if subfolder else stored

    # ------------------------------------------------------------------- runing
    def submit(self, graph: dict) -> str:
        r = httpx.post(
            f"{self.base}/prompt",
            json={"prompt": graph, "client_id": self.client_id},
            timeout=_HTTP_TIMEOUT,
        )
        if r.status_code != 200:
            # ComfyUI reports a rejected graph as a structured 400. Surfacing the
            # node and the reason is the difference between a fixable error and
            # "the backend said no".
            detail = r.text
            try:
                body = r.json()
                detail = json.dumps(body.get("error", body))[:600]
                for node_id, err in (body.get("node_errors") or {}).items():
                    detail += f" | node {node_id}: {json.dumps(err)[:300]}"
            except Exception:
                pass
            raise ComfyError(f"ComfyUI rejected the graph: {detail}")
        return r.json()["prompt_id"]

    def wait(self, prompt_id: str, timeout: float, on_progress=None) -> dict:
        """Block until the graph finishes, and return its history entry.

        Progress is interpolated from elapsed time rather than read from
        ComfyUI's websocket: the worker image carries no websocket client, and a
        second transport to keep alive is not worth a smoother bar. The caller's
        callback is driven monotonically and never reaches its end of the span
        until the images are actually in hand.
        """
        try:
            return self._wait(prompt_id, timeout, on_progress)
        except BaseException:
            # Leaving here without the result -- cancelled (the progress callback
            # raises), timed out, or any error -- abandons the graph, but ComfyUI
            # keeps running it and keeps the card. On 2026-11-24 a cancelled video
            # went on filling 22 GB for three more minutes while this worker had
            # already handed the GPU to a lease holder, whose LLM then died of OOM.
            self.interrupt(prompt_id)
            self.wait_idle(60)
            raise

    def wait_idle(self, seconds: float) -> bool:
        """True once ComfyUI has nothing running (an interrupt lands at the next step)."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                q = httpx.get(f"{self.base}/queue", timeout=5.0).json()
                if not q.get("queue_running"):
                    return True
            except Exception:
                return False
            time.sleep(1)
        log.warning("ComfyUI still busy %.0fs after an interrupt", seconds)
        return False

    def _wait(self, prompt_id: str, timeout: float, on_progress=None) -> dict:
        deadline = time.monotonic() + timeout
        started = time.monotonic()
        while time.monotonic() < deadline:
            entry = self.history(prompt_id)
            if entry is not None:
                status = (entry.get("status") or {})
                if status.get("status_str") == "error" or not status.get("completed", True):
                    raise ComfyError(f"ComfyUI run failed: {_error_of(entry)}")
                return entry
            if on_progress is not None:
                # Elapsed-time progress, and labelled as such by the caller.
                # It was previously divided by a quarter of the timeout, so it
                # read 95% within four minutes of a job that had 40 more to run
                # -- and that fiction was read back as "sampling has finished,
                # it must be decoding", which was wrong and acted on. A fraction
                # nobody can mistake for real progress is worth more than a
                # confident one that is invented.
                on_progress(min(0.95, (time.monotonic() - started) / max(1.0, timeout)))
            time.sleep(_POLL_SECONDS)
        # Abandoning the wait is not abandoning the work: ComfyUI keeps running
        # the graph and keeps the card, and with one shared queue everything
        # behind it waits on a job this service has already given up on.
        # (wait() interrupts on the way out.)
        raise ComfyError(f"ComfyUI did not finish within {timeout:.0f}s")

    def history(self, prompt_id: str) -> dict | None:
        r = httpx.get(f"{self.base}/history/{prompt_id}", timeout=_HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json().get(prompt_id)

    def outputs(self, entry: dict) -> list[dict]:
        """Every image the graph produced, in node order."""
        found = []
        for _node_id, out in (entry.get("outputs") or {}).items():
            for image in out.get("images") or []:
                # Previews are written alongside real outputs; taking them would
                # return a thumbnail as the result.
                if image.get("type") in (None, "output", "temp"):
                    found.append(image)
        return found

    def fetch(self, image: dict) -> Image.Image:
        r = httpx.get(
            f"{self.base}/view",
            params={"filename": image["filename"],
                    "subfolder": image.get("subfolder", ""),
                    "type": image.get("type", "output")},
            timeout=_HTTP_TIMEOUT,
        )
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")

    def video_outputs(self, entry: dict) -> list[dict]:
        """Every video file the graph produced, identified by its FILENAME.

        This used to skip the `images` key, on the stated belief that "SaveVideo
        reports under its own key rather than `images`". That belief was wrong
        for this build, and it was wrong in the one direction that loses
        everything: ComfyUI 0.30.0 reports the mp4 under exactly that key --

            "14": {"images": [{"filename": "wis_video_00005_.mp4",
                               "subfolder": "", "type": "output"}],
                   "animated": [true]}

        -- so the single key carrying the video was the single key being
        skipped, and every video job that ran to completion raised "ComfyUI
        produced no video output" over a finished mp4 sitting in ComfyUI's
        output directory. Confirmed 2026-09-06 by fetching one of the discarded
        files: 48 KB, `ftypisom`, a real clip.

        No video job on this service has ever returned a file. It looked like a
        model or sizing problem for two days because the only job that got far
        enough to be interesting died of VRAM in the sampler *before* reaching
        SaveVideo -- so the oversized runs failed loudly in generation and the
        correctly-sized ones failed silently at the lookup, which reads as "the
        bucket is broken" from outside.

        Keying on the filename instead of on which bucket ComfyUI filed it
        under: the extension is a property of the artifact, the output key is a
        property of a ComfyUI version.
        """
        found = []
        for _node_id, out in (entry.get("outputs") or {}).items():
            for _key, items in out.items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("filename") or "").lower()
                    # type "input": a LoadVideo node echoing the reference video it was
                    # given. On 2026-11-24 the first reference-video job returned the
                    # caller's own reference clip (byte-identical) because it was found
                    # first. Only what the graph wrote counts.
                    if name.endswith(VIDEO_SUFFIXES) and item.get("type", "output") != "input":
                        found.append(item)
        return found

    def fetch_bytes(self, item: dict) -> bytes:
        """Raw bytes of an output file, for anything that is not a still image."""
        r = httpx.get(
            f"{self.base}/view",
            params={"filename": item["filename"],
                    "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output")},
            timeout=_VIDEO_TIMEOUT,
        )
        r.raise_for_status()
        return r.content

    def interrupt(self, prompt_id: str | None = None) -> None:
        """Stop whatever ComfyUI is executing right now -- or, given `prompt_id`, only
        that prompt: ComfyUI ignores a targeted interrupt when something else is
        running, and the prompt is also dropped if it is still waiting in ComfyUI's
        queue. Targeted is the safe default: Khaing's InfiniteTalk workflow runs in
        this same ComfyUI directly, and a blind interrupt would kill her render.

        The client-side `wait` timeout only stops US waiting: ComfyUI carries on
        running the graph and keeps the card, so a job this service has already
        given up on can still be holding the GPU minutes later -- and with the
        unified queue, everything behind it waits. Anything that abandons a
        graph must interrupt it too.
        """
        try:
            if prompt_id:
                httpx.post(f"{self.base}/queue", json={"delete": [prompt_id]},
                           timeout=_HTTP_TIMEOUT)
                httpx.post(f"{self.base}/interrupt", json={"prompt_id": prompt_id},
                           timeout=_HTTP_TIMEOUT)
            else:
                httpx.post(f"{self.base}/interrupt", timeout=_HTTP_TIMEOUT)
        except Exception:
            log.warning("could not interrupt ComfyUI", exc_info=True)

    def free(self, unload_models: bool = True) -> None:
        """Ask ComfyUI to give the card back.

        The worker and ComfyUI share one 24 GB device. When a pack alternates
        engines -- klein on ComfyUI, the foreground layer on in-process
        diffusers -- whichever is idle must not still be holding VRAM, or the
        other OOMs. Never raises: this is best-effort housekeeping, and the
        existing out-of-memory handling still owns the failure.
        """
        try:
            httpx.post(f"{self.base}/free",
                       json={"unload_models": unload_models, "free_memory": True},
                       timeout=_HTTP_TIMEOUT).raise_for_status()
        except Exception:
            log.warning("could not ask ComfyUI to free the card", exc_info=True)


def _error_of(entry: dict) -> str:
    status = entry.get("status") or {}
    for kind, payload in status.get("messages") or []:
        if kind == "execution_error":
            node = payload.get("node_type", "?")
            return f"{node}: {payload.get('exception_message', '')}"[:600]
    return json.dumps(status)[:600]


class ComfyResult:
    """Stands in for a diffusers pipeline output."""

    def __init__(self, images: list[Image.Image]) -> None:
        self.images = images


class ComfyPipeline:
    """A ComfyUI-backed model, callable like a diffusers pipeline.

    The signature is the contract: `pipeline._supported` inspects it and drops
    anything absent, so what is *not* accepted here is exactly what the caller
    is told was not honoured. It mirrors Flux2Pipeline -- no negative prompt, no
    true CFG, no img2img strength -- because that is genuinely what these FLUX.2
    graphs do.
    """

    def __init__(self, model_id: str, spec: dict, client: ComfyClient, builder) -> None:
        self.model_id = model_id
        self.spec = spec
        self.client = client
        self._build_graph = builder
        # _strip_offload_hooks and the tokenizer probe both walk these; a
        # ComfyUI-backed model holds nothing in this process.
        self.components: dict = {}

    def set_progress_bar_config(self, **_kwargs) -> None:
        """No-op: the sampler's progress bar lives in the ComfyUI process."""

    def _extra_args(self, _frame: dict) -> dict:
        """Graph arguments beyond the common set. None for FLUX.2."""
        return {}

    def __call__(self, prompt, num_inference_steps, guidance_scale, generator,
                 width, height, image=None, callback_on_step_end=None):
        seed = int(generator.initial_seed()) if generator is not None else 0

        references = []
        if image is not None:
            for index, ref in enumerate(image if isinstance(image, (list, tuple)) else [image]):
                references.append(self.client.upload_image(
                    ref, f"wis-{self.model_id}-{seed}-{index}.png"))

        graph = self._build_graph(
            spec=self.spec, prompt=prompt, width=width, height=height,
            steps=int(num_inference_steps), guidance=float(guidance_scale),
            seed=seed, references=references, **self._extra_args(locals()),
        )

        started = time.time()
        prompt_id = self.client.submit(graph)
        log.info("submitted %s to ComfyUI as %s (%dx%d, %d steps, seed %d, %d refs)",
                 self.model_id, prompt_id, width, height, num_inference_steps,
                 seed, len(references))

        def on_progress(fraction: float) -> None:
            if callback_on_step_end is None:
                return
            # The worker's callback is shaped like a diffusers step hook. Feed it
            # a synthetic step index so the job's progress span still advances.
            step = int(fraction * max(1, num_inference_steps))
            try:
                callback_on_step_end(self, step, 0, {})
            except Exception:
                log.debug("progress callback raised", exc_info=True)

        entry = self.client.wait(prompt_id, cfg.COMFY_TIMEOUT_SECONDS, on_progress)
        images = self.client.outputs(entry)
        if not images:
            raise ComfyError(f"ComfyUI returned no image for {self.model_id}")

        out = self.client.fetch(images[0])
        log.info("ComfyUI finished %s in %.1fs (%dx%d)",
                 self.model_id, time.time() - started, out.width, out.height)
        return ComfyResult([out])


class ComfyFlux1Pipeline(ComfyPipeline):
    """FLUX.1 on ComfyUI: init-image img2img and real negative conditioning.

    A separate class rather than optional arguments on the one above, because the
    signature *is* the honesty contract -- `pipeline._supported` filters the call
    against it, so anything named here is something this graph genuinely applies.
    FLUX.2 accepts none of these and must keep reporting them as unhonoured.
    """

    def __call__(self, prompt, num_inference_steps, guidance_scale, generator,
                 width, height, negative_prompt=None, true_cfg_scale=None,
                 image=None, strength=None, callback_on_step_end=None):
        self._negative_prompt = negative_prompt
        self._true_cfg = true_cfg_scale
        self._strength = strength
        return super().__call__(
            prompt=prompt, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, generator=generator,
            width=width, height=height, image=image,
            callback_on_step_end=callback_on_step_end)

    def _extra_args(self, _frame: dict) -> dict:
        return {"negative_prompt": self._negative_prompt,
                "true_cfg": self._true_cfg,
                "strength": self._strength}


# Which pipeline class fronts which graph. Keyed by the registry's `comfy.graph`.
class ComfyQwenImagePipeline(ComfyPipeline):
    """Qwen-Image on ComfyUI: real CFG with a negative prompt, no references.

    Its signature is deliberately narrower than the FLUX.1 one. Qwen-Image 2512
    is not guidance-distilled, so `negative_prompt` genuinely changes the picture
    and belongs here -- but 2512 is the text-to-image checkpoint with no
    reference mechanism, so `image` and `strength` stay off and keep being
    reported as unhonoured. `true_cfg_scale` is absent too: `guidance_scale` is
    already a real CFG scale on this model rather than a distilled embedding, so
    a second knob for the same thing would be a lie.

    Naming `negative_prompt` here is what stopped the service telling callers
    "model 'qwen-image-2512' does not support negative prompts" -- which the
    shared filter reported purely because the base class does not accept it.
    """

    def __call__(self, prompt, num_inference_steps, guidance_scale, generator,
                 width, height, negative_prompt=None, callback_on_step_end=None):
        self._negative_prompt = negative_prompt
        return super().__call__(
            prompt=prompt, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, generator=generator,
            width=width, height=height,
            callback_on_step_end=callback_on_step_end)

    def _extra_args(self, _frame: dict) -> dict:
        return {"negative_prompt": self._negative_prompt}


class ComfyQwenEditPipeline(ComfyQwenImagePipeline):
    """Qwen-Image-Edit 2511: negative prompt AND reference conditioning.

    `image` is named here because this graph genuinely applies it -- the
    references become conditioning through TextEncodeQwenImageEditPlus. There is
    still no `strength`: sampling starts from an empty latent at the requested
    canvas size rather than from the reference, so there is no denoise fraction
    to expose, and claiming one would be the same inert dial FLUX.2 has with
    `reference_images[].weight`.
    """

    def __call__(self, prompt, num_inference_steps, guidance_scale, generator,
                 width, height, negative_prompt=None, image=None,
                 callback_on_step_end=None):
        self._negative_prompt = negative_prompt
        return ComfyPipeline.__call__(
            self, prompt=prompt, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, generator=generator,
            width=width, height=height, image=image,
            callback_on_step_end=callback_on_step_end)


class ComfyQwen21TurboPipeline(ComfyPipeline):
    """Qwen-Image-2.1 turbo: references yes, negative prompt no (it samples at CFG 1,
    where a negative branch has no effect -- so it stays reported as unhonoured)."""

    def __call__(self, prompt, num_inference_steps, guidance_scale, generator,
                 width, height, image=None, callback_on_step_end=None):
        return super().__call__(
            prompt=prompt, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, generator=generator,
            width=width, height=height, image=image,
            callback_on_step_end=callback_on_step_end)


def _qwen21_class(spec: dict):
    turbo = bool((spec.get("comfy") or {}).get("sigmas"))
    return ComfyQwen21TurboPipeline if turbo else ComfyQwenEditPipeline


PIPELINES = {"flux2": ComfyPipeline, "flux1": ComfyFlux1Pipeline,
             "qwen_image": ComfyQwenImagePipeline, "qwen_edit": ComfyQwenEditPipeline}


def pipeline_class(spec: dict):
    if (spec.get("comfy") or {}).get("graph") == "qwen_image21":
        return _qwen21_class(spec)
    return PIPELINES.get((spec.get("comfy") or {}).get("graph", "flux2"), ComfyPipeline)
