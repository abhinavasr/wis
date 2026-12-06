"""nemotron-image: NVIDIA Nemotron-Labs-Image-30B-A3B as a WIS engine (2026-12-05).

The studio's owner: "replace [FLUX.2] with h3-image; with fallback to Nemotron for busy scenes".
Measured 2026-12-04 (~/nemotron-eval): the best prompt adherence on crowded, multi-subject scenes
of everything on this box, but text-to-image only (no references) and ~30 s a picture.

It is not a diffusion model. llama.cpp (the `nemotron` service: llama-swap, which loads the GGUF
only when asked) writes the picture as a grid of visual tokens -- one row of gw codes per 16 px,
each row opened by a row marker -- and NVIDIA's 642M L24SQ decoder turns the codes into pixels.
That decode runs here, on the CPU (~5.5 s at 1024x1024): it keeps this engine off the card that
ComfyUI and llama.cpp take turns on, and the decoder loads with transformers 4.57 as installed.

Card handoff: before the tokens, the worker's own ensure_free makes ComfyUI let go (this pipeline
carries no ComfyUI client, which is how pipeline.py knows to do that) and we ask for ~21 GiB;
after them, /unload drops the 20 GB model at once rather than at llama-swap's ttl.

Callable like a diffusers pipeline (see comfy.ComfyPipeline). Its signature has no `image`,
`negative_prompt` or `strength`: pipeline._supported drops those and reports them unhonoured.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request

from PIL import Image

log = logging.getLogger("wis.worker.nemotron")

URL = os.environ.get("WIS_NEMOTRON_URL", "http://nemotron:8080").rstrip("/")
MODEL = os.environ.get("WIS_NEMOTRON_MODEL", "nemotron-image")
DECODER_DIR = os.environ.get("WIS_NEMOTRON_DECODER", "/models/nemotron-image-decoder")
VRAM_GIB = 21.0
PATCH = 16
# The model was trained up to ~4,352 generated tokens a picture (its model card's max_tokens):
# 1536x864 (5,238) drifted -- a row came back the wrong length (2026-12-05). Bigger requests are
# drawn at the same shape within this budget and the worker's pipeline resizes the result.
MAX_TOKENS = 4352
# The model's own prompt contract (NVIDIA's model card / the GGUF's generate.py).
SYSTEM = ("Generate an image matching the requested resolution by detailing the color, "
          "quantity, text, shape, size, texture, spatial relationships of the objects and background.")
IMG_START, IMG_END, VIS_ROW, VIS0, VIS1 = 131072, 131073, 131074, 131075, 327635

_decoder = None
_decoder_lock = threading.Lock()


class NemotronError(RuntimeError):
    pass


class _Result:
    def __init__(self, images: list[Image.Image]) -> None:
        self.images = images


def _post(path: str, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(f"{URL}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        raise NemotronError(f"{path}: HTTP {exc.code} {exc.read()[:300]!r}") from exc
    except OSError as exc:
        raise NemotronError(f"{path}: {exc}") from exc


def available() -> bool:
    """The token service answers and the decoder's files are here."""
    if not os.path.exists(os.path.join(DECODER_DIR, "model.safetensors")):
        return False
    try:
        with urllib.request.urlopen(f"{URL}/health", timeout=3) as resp:
            return resp.status == 200
    except OSError:
        return False


def unload() -> None:
    try:
        urllib.request.urlopen(f"{URL}/unload", timeout=30).read()
    except OSError:
        log.warning("could not unload %s from the nemotron service", MODEL)


def _decoder_model():
    global _decoder
    with _decoder_lock:
        if _decoder is None:
            import torch
            from transformers import AutoModel
            _decoder = AutoModel.from_pretrained(DECODER_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).eval()
        return _decoder


def _grid(tokens: list[int], gh: int, gw: int) -> list[list[int]]:
    try:
        s = tokens.index(IMG_START)
        e = tokens.index(IMG_END, s + 1)
    except ValueError:
        raise NemotronError("the model did not finish the picture (no image block in its output)")
    rows, cur = [], None
    for tk in tokens[s + 1:e]:
        if tk == VIS_ROW:
            if cur is not None:
                rows.append(cur)
            cur = []
        elif VIS0 <= tk < VIS1 and cur is not None:
            cur.append(tk - VIS0)
        elif cur is not None:
            raise NemotronError("a non-picture token inside the picture grid")
    if cur is not None:
        rows.append(cur)
    if not rows or abs(len(rows) - gh) > 2 or any(abs(len(r) - gw) > 3 for r in rows):
        raise NemotronError(f"the picture grid came out {len(rows)} rows "
                            f"({min(map(len, rows or [[]]))}-{max(map(len, rows or [[]]))} wide), "
                            f"expected {gh}x{gw}")
    # A row a code or two short or long, or a row missing at the end: repaired from its
    # neighbours rather than failing a 30 s picture over a few pixels.
    rows = [(r + r[-1:] * gw)[:gw] for r in rows][:gh]
    while len(rows) < gh:
        rows.append(list(rows[-1]))
    return rows


class NemotronPipeline:
    def __init__(self, model_id: str, spec: dict) -> None:
        self.model_id = model_id
        self.spec = spec
        self.components: dict = {}

    def set_progress_bar_config(self, **_kwargs) -> None:
        """No-op: the progress is the token stream in another process."""

    def __call__(self, prompt, num_inference_steps, guidance_scale, generator, width, height,
                 callback_on_step_end=None):
        import torch
        from worker import gpu

        seed = int(generator.initial_seed()) if generator is not None else 0
        width, height = int(width) // PATCH * PATCH, int(height) // PATCH * PATCH
        gw, gh = width // PATCH, height // PATCH
        if gh * (gw + 1) > MAX_TOKENS:
            k = (MAX_TOKENS / (gh * (gw + 1))) ** 0.5
            gw, gh = max(8, int(gw * k)), max(8, int(gh * k))
            while gh * (gw + 1) > MAX_TOKENS:
                gw, gh = gw - 1, max(8, gh - 1)
            width, height = gw * PATCH, gh * PATCH
        gpu.ensure_free(f"{self.model_id} ({width}x{height})", required_gib=VRAM_GIB)
        started = time.time()
        try:
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Generate a {width}x{height} image.\n\n{prompt}"}]
            base = f"/upstream/{MODEL}"
            text = _post(f"{base}/apply-template",
                         {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
            ids = _post(f"{base}/tokenize", {"content": text, "add_special": False,
                                             "parse_special": True})["tokens"]
            # NVIDIA's recipe: temperature 0.9, top_p 1, no top_k, no CFG.
            out = _post(f"{base}/completion", dict(
                prompt=ids, n_predict=gh * (gw + 1) + 64, temperature=0.9, top_p=1.0, top_k=0,
                min_p=0.0, typical_p=1.0, repeat_penalty=1.0, seed=seed, return_tokens=True,
                cache_prompt=False), timeout=1800)
        finally:
            unload()
        rows = _grid(out.get("tokens") or [], gh, gw)
        tps = (out.get("timings") or {}).get("predicted_per_second") or 0
        if callback_on_step_end is not None:
            try:
                callback_on_step_end(self, max(1, int(num_inference_steps or 1)), 0, {})
            except Exception:
                log.debug("progress callback raised", exc_info=True)
        t = time.time()
        dec = _decoder_model()
        idx = torch.tensor([c for r in rows for c in r], dtype=torch.long)
        with torch.inference_mode():
            img = dec.pack_decode(indices_list=[idx], grid_sizes=[(gh, gw)])[0]
        px = ((img.float().clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        log.info("%s %dx%d seed %d: tokens %.1fs (%.0f tok/s), decode %.1fs", self.model_id,
                 width, height, seed, t - started, tps, time.time() - t)
        return _Result([Image.fromarray(px)])
