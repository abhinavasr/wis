#!/usr/bin/env python3
"""Pre-download every weight the worker needs.

Models load lazily at request time, but the *download* must not happen inside a
job: a 34 GB fetch would blow the wall-clock cap and the health endpoint would
report `unavailable` until it finished. This script fetches everything up front
so the first request only pays the load, not the download.

Run inside the worker container:
    docker compose exec worker python /app/scripts/pull_models.py
"""
from __future__ import annotations

import os
import sys
import time

MODEL_DIR = os.environ.get("WIS_MODEL_DIR", "/models")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def marker_path(model_id: str) -> str:
    return os.path.join(MODEL_DIR, f".ready-{model_id}")


def pull_diffusion(model_id: str, repo: str) -> None:
    from huggingface_hub import snapshot_download

    print(f"\n=== {repo} ===", flush=True)
    started = time.time()
    path = snapshot_download(
        repo,
        token=os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_TOKEN"),
        # The .pth/.ckpt duplicates and the original bf16 shards are not needed.
        ignore_patterns=["*.pth", "*.ckpt", "*.onnx", "*.msgpack", "*flax*"],
        max_workers=8,
    )
    # snapshot_download only returns once every file is complete, so the
    # marker is the one signal that distinguishes a finished download from an
    # interrupted one. Health readiness keys off it, never off the cache dir.
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(marker_path(model_id), "w", encoding="utf-8") as fh:
        fh.write(f"{repo}\n{path}\n")
    print(f"    -> {path}  ({time.time() - started:.0f}s)", flush=True)


def pull_matting(repo: str) -> None:
    from transformers import AutoModelForImageSegmentation

    print(f"\n=== {repo} ===", flush=True)
    started = time.time()
    AutoModelForImageSegmentation.from_pretrained(repo, trust_remote_code=True)
    print(f"    -> cached ({time.time() - started:.0f}s)", flush=True)


def pull_upscaler() -> None:
    import urllib.request

    name = os.environ.get("WIS_UPSCALER_FILE", "RealESRGAN_x2plus.pth")
    target = os.path.join(MODEL_DIR, name)
    if os.path.exists(target):
        print(f"\n=== {name} === already present ({human(os.path.getsize(target))})", flush=True)
        return
    url = (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/"
        + name
    )
    print(f"\n=== {name} ===\n    {url}", flush=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = target + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, target)
    print(f"    -> {target}  ({human(os.path.getsize(target))})", flush=True)


def main() -> int:
    sys.path.insert(0, "/app")
    # build_quantized sits next to this file, which is not on the path when the
    # script is run by absolute path.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from wis_common.registry import MODELS

    wanted = sys.argv[1:] or [os.environ.get("WIS_DEFAULT_MODEL", "flux-2-dev")]
    for model_id in wanted:
        if model_id not in MODELS:
            print(f"unknown model '{model_id}'", file=sys.stderr)
            return 1
        pull_diffusion(model_id, MODELS[model_id]["repo"])
        # A model that declares a quantized_dir is only half-installed by the
        # download: the worker will run from the bf16 weights until the nf4
        # tree exists, which for klein means a 34.9 GiB load peak instead of
        # 5.5 GiB. Building it here keeps a fresh box from silently taking the
        # expensive path. It is skipped if already built, and a failure is not
        # fatal -- the fallback still serves.
        if MODELS[model_id].get("quantized_dir"):
            try:
                from build_quantized import build

                build(model_id)
            except Exception as exc:
                print(f"    quantized build failed ({exc}); "
                      f"{model_id} will run from the unquantized weights")

    pull_matting(os.environ.get("WIS_MATTING_REPO", "ZhengPeng7/BiRefNet_HR"))
    try:
        pull_upscaler()
    except Exception as exc:
        print(f"    upscaler download failed ({exc}); the service falls back to Lanczos")

    print("\nall weights present", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
