"""Reference-image validation (spec 3.3).

Format is decided by magic bytes, never by the declared content type or the
filename. Dimensions are checked from the header before a full decode, so a
decompression bomb is rejected without being rasterized.
"""
from __future__ import annotations

import io

from PIL import Image

from .config import cfg
from .errors import WisError

ALLOWED_MIMES = {"image/png", "image/jpeg", "image/webp"}

_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
]

# Pillow's own guard; we do our own explicit check as well.
Image.MAX_IMAGE_PIXELS = cfg.MAX_REFERENCE_DIM * cfg.MAX_REFERENCE_DIM


def sniff_mime(data: bytes) -> str | None:
    for magic, mime in _MAGIC:
        if data.startswith(magic):
            return mime
    if len(data) >= 12 and data[0:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_reference(data: bytes, declared_mime: str | None = None, field: str = "reference_images") -> dict:
    """Validate raw bytes as an acceptable reference image.

    Returns {mime, width, height, bytes}. Raises WisError on anything unfit.
    """
    limit = cfg.MAX_REFERENCE_MB * 1024 * 1024
    if len(data) > limit:
        raise WisError(
            "payload_too_large",
            f"reference image exceeds the {cfg.MAX_REFERENCE_MB} MB limit",
            field=field,
        )
    if not data:
        raise WisError("invalid_reference_image", "reference image is empty", field=field)

    mime = sniff_mime(data)
    if mime not in ALLOWED_MIMES:
        raise WisError(
            "invalid_reference_image",
            "reference image must be a PNG, JPEG or WebP (verified by content, not by filename)",
            field=field,
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            probe.verify()
    except Exception:
        raise WisError("invalid_reference_image", "reference image could not be decoded", field=field)

    cap = cfg.MAX_REFERENCE_DIM
    if width > cap or height > cap or width < 1 or height < 1:
        raise WisError(
            "invalid_reference_image",
            f"reference image dimensions must be within {cap}x{cap}",
            field=field,
        )

    if declared_mime and declared_mime.split(";")[0].strip().lower() not in ALLOWED_MIMES:
        raise WisError("invalid_reference_image", "unsupported reference image type", field=field)

    return {"mime": mime, "width": width, "height": height, "bytes": len(data)}


def load_rgb(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as img:
        return img.convert("RGB").copy()
