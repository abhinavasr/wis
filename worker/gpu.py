"""Keeping the card free for the image pipeline.

The 24 GB card is shared: the host's Ollama serves the consumer's text calls
(spec section 9) and this worker's own prompt compression, while FLUX.2 needs
almost the whole card to itself. Measured, a resident FLUX.2-dev peaks around
19.8 GiB, and qwen3.5:9b holds ~9.5 GiB -- so an Ollama model that is still
resident when a job starts does not slow the job down, it fails it outright,
with a CUDA OOM either in the allocator warm-up at load time or in the text
encoder pass at generate time.

Ollama evicts on a timer (`keep_alive`), which is the wrong instrument here:
whether a job survives becomes a race against a countdown started by an
unrelated request. This module makes the eviction explicit instead -- the
worker asks for the room it needs at the moment it needs it, and Ollama
reloads lazily on its next call.

The ComfyUI backend is the third tenant, and the same reasoning applies to it.
A model generated there leaves ComfyUI holding most of the card, but the job is
not finished: matting and upscaling still run in this process. Asking ComfyUI to
release at that point costs a reload from page cache on its next job and saves
an out-of-memory failure on this one.
"""
from __future__ import annotations

import logging
import time

import httpx
import torch

from wis_common.config import cfg

log = logging.getLogger("wis.gpu")

_UNLOAD_TIMEOUT = 30.0
# Freeing shows up in the driver in well under a second; this only guards
# against a backend that accepted the request and then stalled.
_SETTLE_TIMEOUT = 6.0


def free_gib() -> float:
    """Free VRAM on the card, as the driver sees it (not just this process)."""
    if not torch.cuda.is_available():
        return 0.0
    free, _total = torch.cuda.mem_get_info()
    return free / 2 ** 30


def ensure_free(reason: str, required_gib: float | None = None,
                release_comfy: bool = True) -> None:
    """Evict the other tenants until the card has room, in cost order.

    ComfyUI first: it holds the most, reloads from page cache in seconds, and is
    idle by the time anything here asks. Ollama second. Whoever else may be on
    the card is not ours to touch.

    `release_comfy=False` is for the one case where it is the wrong thing to do:
    the call made immediately before a *ComfyUI* generation. Evicting the engine
    that is about to run buys nothing and costs it a full reload every job.

    Never raises: if a backend is unreachable, or refuses to let go, the work is
    attempted anyway and the existing out-of-memory handler still owns the
    failure. The point is to remove the common, self-inflicted collision, not to
    add a new way for a job to die.
    """
    required = cfg.MIN_FREE_VRAM_GIB if required_gib is None else required_gib
    if free_gib() >= required:
        return

    # The ComfyUI backend is the other big tenant. When it has just generated an
    # image the worker still needs the card for matting and upscaling, and
    # ComfyUI is sitting on ~18 GB it no longer needs -- which is a hard OOM in
    # BiRefNet, not a slowdown. Its models reload from page cache in seconds, so
    # releasing them here is much cheaper than failing the job.
    if release_comfy and cfg.COMFY_URL:
        # Asked unconditionally rather than gated on ComfyUI's reported usage:
        # /system_stats `torch_vram_total` does not track what it is actually
        # holding (it read 20 MB while ComfyUI had most of the card), so gating
        # on it skipped the release that the next step needed. The call is cheap
        # and a no-op when there is nothing loaded.
        before = free_gib()
        try:
            from worker import comfy

            comfy.ComfyClient().free(unload_models=True)
            _settle(required)
            if free_gib() - before > 0.5:
                log.info("ComfyUI released %.1f GiB before %s (%.1f GiB free)",
                         free_gib() - before, reason, free_gib())
        except Exception:
            log.warning("could not reach ComfyUI to free the card", exc_info=True)
        if free_gib() >= required:
            return

    if not cfg.OLLAMA_URL:
        return

    resident = _resident_models()
    if not resident:
        # Something else on the box holds the card. Not ours to evict.
        log.warning("only %.1f GiB free before %s and no text model is resident",
                    free_gib(), reason)
        return

    log.info("%.1f GiB free before %s; evicting %s from the card",
             free_gib(), reason, ", ".join(resident))
    for name in resident:
        _unload(name)

    deadline = time.monotonic() + _UNLOAD_TIMEOUT
    while time.monotonic() < deadline:
        if free_gib() >= required:
            log.info("%.1f GiB free after eviction", free_gib())
            return
        if not _resident_models():
            break
        time.sleep(0.25)

    log.warning("only %.1f GiB free after evicting the text model; continuing anyway",
                free_gib())


def _settle(required: float, timeout: float = _SETTLE_TIMEOUT) -> None:
    """Wait briefly for a release to actually show up in the driver's numbers.

    Freeing is asynchronous on both sides: the request returns before the
    allocator has handed the pages back, so checking immediately reports the old
    figure and the caller evicts something else it did not need to. The window is
    short and gives up quietly -- reaching `required` is a bonus, not a condition,
    and the caller carries on either way.
    """
    deadline = time.monotonic() + timeout
    last = free_gib()
    while time.monotonic() < deadline:
        now = free_gib()
        if now >= required:
            return
        # Stop as soon as the number stops moving: the release has finished and
        # it simply was not enough.
        if now <= last + 0.01 and time.monotonic() > deadline - timeout + 2.0:
            return
        last = max(last, now)
        time.sleep(0.25)


def _resident_models() -> list[str]:
    """Names of the Ollama models currently holding VRAM."""
    try:
        body = httpx.get(f"{cfg.OLLAMA_URL.rstrip('/')}/api/ps", timeout=5.0).json()
    except Exception:
        return []
    return [m["name"] for m in (body.get("models") or [])
            if m.get("size_vram") and m.get("name")]


def _unload(name: str) -> None:
    """Ask Ollama to drop one model now.

    A generate call with no prompt and keep_alive 0 is Ollama's unload request:
    it schedules the eviction and returns without running the model.
    """
    try:
        httpx.post(
            f"{cfg.OLLAMA_URL.rstrip('/')}/api/generate",
            json={"model": name, "keep_alive": 0},
            timeout=30.0,
        ).raise_for_status()
    except Exception:
        log.warning("could not unload the text model %s", name, exc_info=True)


def release_comfy(reason: str) -> float:
    """Ask ComfyUI to drop its models and report the GiB reclaimed.

    Split out of `ensure_free` so the GPU lease can free the *other* image
    tenant without also evicting Ollama -- which, on the lease path, is the
    tenant being made room for.
    """
    if not cfg.COMFY_URL:
        return 0.0
    before = free_gib()
    try:
        from worker import comfy

        comfy.ComfyClient().free(unload_models=True)
        # No specific target -- we want whatever ComfyUI was holding back,
        # so wait for the number to stop moving rather than for a figure.
        _settle(before + 1.0)
    except Exception:
        log.warning("could not reach ComfyUI to free the card", exc_info=True)
        return 0.0
    freed = free_gib() - before
    if freed > 0.5:
        log.info("ComfyUI released %.1f GiB for %s (%.1f GiB free)",
                 freed, reason, free_gib())
    return freed
