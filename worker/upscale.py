"""Upscaling from the generation bucket to the exact requested size (spec 6).

Real-ESRGAN via spandrel, tiled so VRAM stays bounded, with a Lanczos fallback
so a missing weight file degrades quality rather than failing a pack.

RGB and alpha are handled separately: the ESRGAN network is trained on natural
images, and running it on a matte would invent texture in the alpha channel.
Alpha is resampled with Lanczos, which keeps the soft edge monotonic.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch
from PIL import Image

log = logging.getLogger("wis.upscale")

WEIGHTS_DIR = os.environ.get("WIS_MODEL_DIR", "/models")
UPSCALER_FILE = os.environ.get("WIS_UPSCALER_FILE", "RealESRGAN_x2plus.pth")
TILE = int(os.environ.get("WIS_UPSCALE_TILE", "512"))
TILE_OVERLAP = 32


class LanczosUpscaler:
    """Always-available fallback."""

    scale = 1
    name = "lanczos"

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return rgb


class SpandrelUpscaler:
    def __init__(self, model, scale: int, name: str):
        self.model = model
        self.scale = scale
        self.name = name

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda()
        out = _tiled_forward(self.model, tensor, self.scale)
        out = out.clamp_(0, 1).squeeze(0).permute(1, 2, 0).mul_(255.0).round_()
        return out.to(torch.uint8).cpu().numpy()


def _tile_origins(extent: int, tile: int, step: int) -> list[int]:
    """Tile start offsets covering [0, extent) with the last tile flush to the end."""
    if extent <= tile:
        return [0]
    origins = list(range(0, extent - tile + 1, step))
    if origins[-1] != extent - tile:
        origins.append(extent - tile)
    return origins


def _tiled_forward(model, tensor: torch.Tensor, scale: int) -> torch.Tensor:
    """Run the network tile by tile, averaging overlaps to hide the seams."""
    _, _, h, w = tensor.shape
    if h <= TILE and w <= TILE:
        return model(tensor)

    out = torch.zeros((1, 3, h * scale, w * scale), device=tensor.device, dtype=tensor.dtype)
    weight = torch.zeros_like(out)
    step = TILE - TILE_OVERLAP

    for top in _tile_origins(h, min(TILE, h), step):
        for left in _tile_origins(w, min(TILE, w), step):
            bottom = min(top + TILE, h)
            right = min(left + TILE, w)
            patch = tensor[:, :, top:bottom, left:right]
            result = model(patch)
            oy, ox = top * scale, left * scale
            oh, ow = result.shape[2], result.shape[3]
            out[:, :, oy:oy + oh, ox:ox + ow] += result
            weight[:, :, oy:oy + oh, ox:ox + ow] += 1.0

    # Every output pixel must have been covered by at least one tile.
    if not bool((weight > 0).all()):
        raise RuntimeError("tiled upscale left uncovered pixels")
    return out / weight


def load_upscaler():
    path = os.path.join(WEIGHTS_DIR, UPSCALER_FILE)
    if not os.path.exists(path):
        log.warning("upscaler weights not found at %s; using Lanczos", path)
        return LanczosUpscaler()
    try:
        from spandrel import ModelLoader

        descriptor = ModelLoader().load_from_file(path)
        model = descriptor.model.eval().cuda()
        for param in model.parameters():
            param.requires_grad_(False)
        log.info("loaded upscaler %s (x%s)", UPSCALER_FILE, descriptor.scale)
        return SpandrelUpscaler(model, int(descriptor.scale), UPSCALER_FILE)
    except Exception:
        log.exception("failed to load the upscaler; using Lanczos")
        return LanczosUpscaler()


def resize_exact(rgba: np.ndarray, width: int, height: int, upscaler=None) -> np.ndarray:
    """Return the image at exactly width x height.

    The network runs only when it would actually be enlarging the image; the
    final step to the exact requested geometry is always a high-quality
    resample, so the output dimensions are exact by construction.
    """
    source_h, source_w = rgba.shape[:2]
    if (source_w, source_h) == (width, height):
        return rgba

    has_alpha = rgba.shape[2] == 4
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3] if has_alpha else None

    if upscaler is not None and getattr(upscaler, "scale", 1) > 1 and width > source_w:
        try:
            rgb = upscaler(np.ascontiguousarray(rgb))
        except torch.cuda.OutOfMemoryError:
            log.warning("upscaler ran out of VRAM; falling back to Lanczos")
            torch.cuda.empty_cache()
        except Exception:
            log.exception("upscaler failed; falling back to Lanczos")

    rgb_img = Image.fromarray(rgb, "RGB").resize((width, height), Image.LANCZOS)
    out = np.zeros((height, width, 4), dtype=np.uint8)
    out[:, :, :3] = np.array(rgb_img)

    if has_alpha:
        alpha_img = Image.fromarray(alpha, "L").resize((width, height), Image.LANCZOS)
        out[:, :, 3] = np.array(alpha_img)
    else:
        out[:, :, 3] = 255
    return out
