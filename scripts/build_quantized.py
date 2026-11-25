#!/usr/bin/env python3
"""Build the bitsandbytes nf4 tree for any registry entry that declares one.

Some FLUX.2 builds ship bf16. klein is the expensive case: 18.2 GB of
transformer plus 16 GB of text encoder, and because enable_model_cpu_offload
keeps every component CPU-resident, loading it peaked at 34.9 GiB of anonymous
RAM -- measured 2026-09-04, worse than flux-2-dev, whose upstream repo is
already 4-bit. On a 62 GB box that is also holding ~30 GB of page cache for the
same weights, that peak is what drives the machine into swap.

Quantizing the two heavy components to nf4 takes klein to 11.7 GB, which fits
the 24 GB card outright. It then needs no offload at all, so it is both far
cheaper in RAM and far faster:

    load     45s -> 10s
    generate 35s -> 3.3s   (4 steps, 704x1568)
    peak RSS 34.9 GiB -> 5.5 GiB

Quantization itself is cheap and streams component-by-component on the GPU, so
this never holds a bf16 copy in host RAM: the whole build peaked at 7.9 GiB.

Run inside the worker container:
    docker compose exec worker python /app/scripts/build_quantized.py
    docker compose exec worker python /app/scripts/build_quantized.py flux-2-klein-9b

Nothing here touches a running model: it is a separate process, and the worker
keeps serving from whatever it already has resident. The worker picks the new
tree up on its next cold load of that model.
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time

MODEL_DIR = os.environ.get("WIS_MODEL_DIR", "/models")

sys.path.insert(0, "/app")

import torch  # noqa: E402
from wis_common.registry import MODELS  # noqa: E402


def _rss_gib() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def build(model_id: str) -> None:
    spec = MODELS[model_id]
    rel = spec.get("quantized_dir")
    if not rel:
        print(f"{model_id}: no quantized_dir in the registry; nothing to build")
        return

    out = os.path.join(MODEL_DIR, rel)
    repo = spec["repo"]
    token = os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_TOKEN") or None

    if os.path.exists(os.path.join(out, "model_index.json")):
        print(f"{model_id}: already built at {out}")
        return

    from diffusers import BitsAndBytesConfig as DiffusersBnb
    from diffusers import Flux2Transformer2DModel
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM
    from transformers import BitsAndBytesConfig as TransformersBnb

    # nf4 over fp4: same footprint, measurably better fidelity on the
    # normally-distributed weights these models actually have.
    dq = DiffusersBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                      bnb_4bit_compute_dtype=torch.bfloat16)
    tq = TransformersBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)

    os.makedirs(out, exist_ok=True)
    started = time.time()

    print(f"{model_id}: quantizing transformer from {repo}")
    transformer = Flux2Transformer2DModel.from_pretrained(
        repo, subfolder="transformer", quantization_config=dq,
        torch_dtype=torch.bfloat16, token=token)
    transformer.save_pretrained(os.path.join(out, "transformer"))
    # Drop it before the text encoder is loaded. Holding both is exactly the
    # peak this script exists to remove; there is no reason to reproduce it here.
    del transformer
    gc.collect()
    torch.cuda.empty_cache()

    print(f"{model_id}: quantizing text_encoder")
    text_encoder = AutoModelForCausalLM.from_pretrained(
        repo, subfolder="text_encoder", quantization_config=tq,
        torch_dtype=torch.bfloat16, token=token)
    text_encoder.save_pretrained(os.path.join(out, "text_encoder"))
    del text_encoder
    gc.collect()
    torch.cuda.empty_cache()

    # The VAE, scheduler and tokenizer are small and stay as they ship. Copying
    # them in (rather than pointing at the cache) makes the tree self-contained,
    # so from_pretrained on the directory needs no network and no token.
    print(f"{model_id}: copying vae, scheduler, tokenizer and model_index.json")
    src = snapshot_download(
        repo, token=token,
        allow_patterns=["model_index.json", "vae/*", "scheduler/*", "tokenizer/*"])
    for sub in ("vae", "scheduler", "tokenizer"):
        s = os.path.join(src, sub)
        if os.path.isdir(s):
            d = os.path.join(out, sub)
            if os.path.exists(d):
                shutil.rmtree(d)
            shutil.copytree(s, d, symlinks=False)
    shutil.copy(os.path.join(src, "model_index.json"), os.path.join(out, "model_index.json"))

    total = sum(
        os.path.getsize(os.path.join(r, f))
        for r, _, fs in os.walk(out) for f in fs
    )
    print(f"{model_id}: built {out} -- {total / 1e9:.2f} GB in {time.time() - started:.0f}s "
          f"(peak RSS {_rss_gib():.2f} GiB)")


def main() -> int:
    wanted = sys.argv[1:] or [m for m, s in MODELS.items() if s.get("quantized_dir")]
    unknown = [m for m in wanted if m not in MODELS]
    if unknown:
        print(f"unknown model(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    if not wanted:
        print("no registry entry declares a quantized_dir")
        return 0
    for model_id in wanted:
        build(model_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
