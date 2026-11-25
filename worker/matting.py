"""Alpha matting with BiRefNet (spec 7.1.7).

The alpha channel is produced by a segmentation network, not by testing pixel
colours. Nothing here keys on a colour, so a subject that happens to share the
backdrop's hue is still cut out correctly.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch
from PIL import Image

from worker import gpu
from worker.models import manager

log = logging.getLogger("wis.matting")


@torch.inference_mode()
def matte(rgb: np.ndarray) -> np.ndarray:
    """Return a soft alpha matte in 0..1 at the input resolution."""
    # BiRefNet at 2048 in fp32 needs several GiB, and it runs immediately after
    # generation -- which, on the ComfyUI backend, is the moment another process
    # is still holding most of the card. Ask for the room first; a job that
    # generated successfully must not then die on the cut-out. The figure is a
    # matting budget, deliberately well below the FLUX-load default, so this
    # does not evict a backend that has plenty of space left.
    gpu.ensure_free("matting", required_gib=8.0)
    model = manager.matting()
    transform = manager.matting_transform()

    image = Image.fromarray(rgb, "RGB")
    tensor = transform(image).unsqueeze(0).to("cuda", dtype=torch.float32)

    outputs = model(tensor)
    logits = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
    if isinstance(logits, (list, tuple)):
        logits = logits[-1]
    mask = logits.sigmoid().float()

    # Back to the source geometry. Bilinear keeps the matte soft; a nearest
    # resample would reintroduce the stair-stepped edge matting exists to avoid.
    mask = torch.nn.functional.interpolate(
        mask, size=(rgb.shape[0], rgb.shape[1]), mode="bilinear", align_corners=False
    )
    alpha = mask.squeeze().clamp(0, 1).cpu().numpy().astype(np.float32)

    return _refine(alpha)


# BiRefNet leaves a low-amplitude haze across the backdrop. Measured on a real
# 1344x2992 hero render, ~2.7% of the canvas sat between alpha 0.02 and 0.40
# with no subject there: a faint veil that shows up as a grey wash when the
# layer is composited, and that drives `fake_transparency_coverage` towards its
# ceiling. The haze is adjacent to the subject rather than detached, so a
# distance test does not separate it -- magnitude does. Cutting at 0.22 removed
# roughly half the fake-transparency reading while changing solid coverage by
# less than 0.1 percentage point, i.e. it costs no real edge detail.
HAZE_FLOOR = float(os.environ.get("WIS_MATTE_FLOOR", "0.22"))
SOLID_CEILING = float(os.environ.get("WIS_MATTE_CEILING", "0.94"))


def _refine(alpha: np.ndarray) -> np.ndarray:
    """Push the backdrop to true 0 and the subject to true 1, keeping the ramp.

    The rescale is linear between the two knees, so an anti-aliased edge stays a
    gradient instead of collapsing to a binary cut-out -- which is the whole
    point of matting rather than thresholding.
    """
    refined = (alpha - HAZE_FLOOR) / (SOLID_CEILING - HAZE_FLOOR)
    return np.clip(refined, 0.0, 1.0)
