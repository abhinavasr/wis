"""GPU model lifecycle.

Nothing is loaded at start-up. The first job that needs a model pays the
warm-up; after `WIS_IDLE_UNLOAD_SECONDS` with no work everything is released
and the VRAM goes back to the box. `weights_present()` lets the API report
readiness honestly without ever touching the GPU.
"""
from __future__ import annotations

import ctypes
import gc
import logging
import os
import threading
import time

import torch

from wis_common.config import cfg
from wis_common.registry import MODELS
from worker import gpu

log = logging.getLogger("wis.models")


def _release_arenas() -> None:
    """Hand glibc's freed arenas back to the OS.

    Releasing a pipeline drops ~25 GB of Python-side allocations, but glibc
    keeps that in its per-thread arenas rather than returning it, so an idle
    worker still reports ~9 GB RSS and the box looks full. malloc_trim gives
    it back; measured, it takes the idle footprint to ~0.5 GB.
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        # Not glibc (musl has no malloc_trim). Nothing to do; not an error.
        pass


def _strip_offload_hooks(pipe) -> None:
    """Drop accelerate's CPU-offload hooks before releasing a pipeline.

    enable_model_cpu_offload installs hooks that hold their own references to
    every module, along with the CPU-side weight copies the offload streams
    from. Dropping our reference to the pipeline does not drop those, so the
    weights survive gc.collect() and their GPU blocks survive empty_cache().
    """
    remover = getattr(pipe, "remove_all_hooks", None)
    if callable(remover):
        try:
            remover()
            return
        except Exception:
            log.warning("remove_all_hooks failed; stripping by hand", exc_info=True)

    try:
        from accelerate.hooks import remove_hook_from_module
    except ImportError:
        return
    for name, component in getattr(pipe, "components", {}).items():
        if isinstance(component, torch.nn.Module):
            try:
                remove_hook_from_module(component, recurse=True)
            except Exception:
                log.warning("could not strip hooks from %s", name, exc_info=True)

IDLE_UNLOAD_SECONDS = float(os.environ.get("WIS_IDLE_UNLOAD_SECONDS", "300"))
MODEL_DIR = os.environ.get("WIS_MODEL_DIR", "/models")
MATTING_REPO = os.environ.get("WIS_MATTING_REPO", "ZhengPeng7/BiRefNet_HR")
MATTING_RESOLUTION = int(os.environ.get("WIS_MATTING_RESOLUTION", "2048"))

DTYPE = torch.bfloat16


class ModelManager:
    """Owns every GPU resident. Single-threaded by construction: the worker
    runs one generation at a time per process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pipes: dict[str, object] = {}
        self._img2img: dict[str, object] = {}
        self._matting = None
        self._matting_transform = None
        self._upscaler = None
        self._tokenizer = None
        self.last_used = time.time()
        self.loading: str | None = None
        self._comfy_ok = False
        self._comfy_checked_at = 0.0

    # ---------------------------------------------------------------- status
    def gpu_state(self) -> dict:
        if not torch.cuda.is_available():
            return {"available": False}
        free, total = torch.cuda.mem_get_info()
        return {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "vram_total_mb": int(total / (1024 * 1024)),
            "vram_free_mb": int(free / (1024 * 1024)),
        }

    def weights_present(self, model_id: str) -> bool:
        """True when a complete set of weights is on disk. Loads nothing.

        Keyed off a marker that scripts/pull_models.py writes only after
        snapshot_download returns. Probing the cache directory instead would
        report a half-finished 5 GB download as ready, and the consumer would
        send jobs that cannot run.
        """
        if model_id not in MODELS:
            return False
        if model_id in self._pipes:
            return True
        if MODELS[model_id].get("engine") == "nemotron":
            # Out of process too: the token service answers and the decoder is on disk.
            from worker import nemotron
            return nemotron.available()
        if MODELS[model_id].get("engine") == "comfy":
            # Its weights live in ComfyUI's library, not ours, and there is no
            # marker to key off. Readiness is whether the backend answers --
            # cached, because this is polled for every health check and a model
            # list should not fan out an HTTP call per entry.
            return self._comfy_reachable()
        return os.path.exists(os.path.join(MODEL_DIR, f".ready-{model_id}"))

    def _comfy_reachable(self) -> bool:
        if not cfg.COMFY_URL:
            return False
        now = time.time()
        # 60s, not a few: this is reached from the status publisher, which runs
        # on a short timer, and a shorter TTL turns readiness reporting into a
        # steady stream of HTTP calls and log lines for no added accuracy.
        if now - self._comfy_checked_at < 60.0:
            return self._comfy_ok
        try:
            from worker import comfy

            self._comfy_ok = comfy.ComfyClient().available()
        except Exception:
            self._comfy_ok = False
        self._comfy_checked_at = now
        return self._comfy_ok

    def resident(self, model_id: str) -> bool:
        # Both caches, not just _pipes. A reference-conditioned job loads into
        # _img2img, so checking only _pipes reported `loaded: false` on
        # /v1/health for a model that was on the card and about to serve -- which
        # reads as a cold start that is not going to happen, and hides real
        # residency from anyone diagnosing VRAM.
        return model_id in self._pipes or model_id in self._img2img

    def anything_resident(self) -> bool:
        """True when this process is holding any GPU memory worth releasing.

        Mirrors the emptiness test the idle sweep uses, so the two cannot
        disagree about whether there is anything to free.
        """
        return bool(self._pipes or self._img2img or self._matting or self._upscaler)

    # ---------------------------------------------------------------- loading
    def image_pipeline(self, model_id: str, img2img: bool = False):
        with self._lock:
            self.last_used = time.time()
            cache = self._img2img if img2img else self._pipes
            if model_id in cache:
                return cache[model_id]

            # One image model resident at a time. The caches are keyed by model
            # id and nothing used to evict a *different* model, so asking for a
            # second one simply added it alongside the first. On a 24 GB card
            # holding a 4-bit 32B transformer that is an immediate OOM -- and it
            # is not hypothetical: loading animagine-xl-3.1 for a bake-off while
            # FLUX.2 was resident produced `busy: the GPU ran out of memory`
            # across four consecutive production jobs on 2026-09-03.
            #
            # The 2 MP bucket makes this sharper: peak is 21.7 GiB of 24.5, so
            # there is under 3 GiB of slack and no room for a second model at
            # all. Swapping costs a reload (~30-40 s) on the rare occasion a
            # caller alternates models; carrying two costs correctness.
            others = [m for m in (*self._pipes, *self._img2img) if m != model_id]
            if others:
                log.info("evicting %s to make room for %s", ", ".join(sorted(set(others))), model_id)
                self.unload_all(f"switching to {model_id}")  # _lock is reentrant

            spec = MODELS[model_id]
            self.loading = model_id
            started = time.time()

            if spec.get("engine") == "nemotron":
                # Out-of-process tokens (the nemotron service) + a CPU decoder loaded on first
                # use: nothing goes on the card here (worker/nemotron.py, 2026-12-05).
                from worker import nemotron
                try:
                    pipe = nemotron.NemotronPipeline(model_id, spec)
                finally:
                    self.loading = None
                cache[model_id] = pipe
                log.info("attached %s in %.1fs", model_id, time.time() - started)
                return pipe

            if spec.get("engine") == "comfy":
                # Out-of-process: no weights are loaded here, so there is no
                # allocator to warm and nothing to place. ComfyUI does its own
                # VRAM management once the card is clear of our tenants.
                try:
                    pipe = self._build_comfy(model_id, spec)
                finally:
                    self.loading = None
                cache[model_id] = pipe
                log.info("attached %s in %.1fs", model_id, time.time() - started)
                return pipe

            repo = self._resolve_repo(spec)
            log.info("loading %s (%s, img2img=%s)", model_id, repo, img2img)
            # diffusers materialises the 4-bit weights straight onto the card and
            # warms the allocator for the whole component, so the load needs the
            # room up front -- a text model still resident here is a hard OOM.
            gpu.ensure_free(f"loading {model_id}")
            try:
                pipe = self._build_pipeline(model_id, repo, img2img)
            finally:
                self.loading = None
            cache[model_id] = pipe
            log.info("loaded %s in %.1fs", model_id, time.time() - started)
            return pipe

    def _build_comfy(self, model_id: str, spec: dict):
        """A ComfyUI-backed model. Nothing is loaded into this process.

        The graph is validated against the running server's own node list before
        the first job rather than after: a ComfyUI started with a custom-node
        pack missing, or an older build without the FLUX.2 nodes, otherwise fails
        one job at a time with a rejected-graph error that reads like a bug here.
        """
        from worker import comfy, workflows

        client = comfy.ComfyClient()
        if not client.wait_available(120):
            raise RuntimeError(
                f"the ComfyUI backend at {client.base} is not reachable; "
                f"{model_id} cannot be served")

        have = set(client.object_info())
        missing = [n for n in workflows.required_nodes(spec) if n not in have]
        if missing:
            raise RuntimeError(
                f"the ComfyUI at {client.base} is missing nodes {', '.join(missing)}; "
                f"{model_id} cannot be served")

        # The worker and ComfyUI share one card. Whatever diffusers was holding
        # is dead weight from here on, and ComfyUI is about to want the room.
        self.unload_all(f"switching to the ComfyUI backend for {model_id}")
        log.info("%s will be generated by ComfyUI at %s", model_id, client.base)
        cls = comfy.pipeline_class(spec)
        return cls(model_id, spec, client, workflows.builder_for(spec))

    def _resolve_repo(self, spec: dict) -> str:
        """Prefer a locally built quantized tree over the upstream repo.

        `quantized_dir` is a path under WIS_MODEL_DIR holding the same model
        re-quantized by scripts/build_quantized.py. It is deliberately optional
        and checked at load time rather than recorded in the ready-marker: a box
        that has not built it (or where it was deleted to reclaim disk) falls
        back to the bf16 weights and still serves, just slower and hungrier.
        """
        rel = spec.get("quantized_dir")
        if not rel:
            return spec["repo"]
        path = os.path.join(MODEL_DIR, rel)
        if os.path.exists(os.path.join(path, "model_index.json")):
            log.info("using the quantized build of %s at %s", spec["id"], path)
            return path
        log.warning("no quantized build for %s at %s; falling back to %s",
                    spec["id"], path, spec["repo"])
        return spec["repo"]

    def _build_pipeline(self, model_id: str, repo: str, img2img: bool):
        token = os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_TOKEN") or None

        if model_id.startswith("flux-2"):
            # One class covers both text-to-image and reference conditioning:
            # references are passed as the `image` argument at call time.
            base = self._pipes.get(model_id) or self._img2img.get(model_id)
            if base is not None:
                return base
            if "klein" in model_id:
                # [klein] needs no component-by-component staging: a plain
                # from_pretrained loads it in one go.
                #
                # Whether it also escapes CPU offload depends on which weights
                # `repo` resolved to. BFL ship klein as bf16 -- 18.2 GB of
                # transformer plus 16 GB of text encoder, which does *not* fit
                # the card and lands on model_offload like the 32B does. The
                # nf4 tree built by scripts/build_quantized.py is 11.7 GB and
                # does fit, and the registry's `placement` hint is what gets it
                # placed straight on the card. _place falls back either way.
                from diffusers import Flux2KleinPipeline

                single = MODELS[model_id].get("transformer_single_file")
                if single:
                    # BFL ship the fp8 builds as one ComfyUI-style safetensors
                    # rather than a diffusers tree, so there is no model_index
                    # to load a pipeline from. Load just the transformer from
                    # the file and take the text encoder, VAE, scheduler and
                    # tokenizer from the bf16 repo, which is the same
                    # architecture -- fp8 halves the part that dominates.
                    from diffusers import Flux2Transformer2DModel
                    from huggingface_hub import hf_hub_download

                    path = hf_hub_download(single["repo"], single["file"], token=token)
                    log.info("loading fp8 transformer from %s", single["file"])
                    transformer = Flux2Transformer2DModel.from_single_file(
                        path, torch_dtype=DTYPE, token=token,
                        config=repo, subfolder="transformer",
                    )
                    pipe = Flux2KleinPipeline.from_pretrained(
                        repo, transformer=transformer, torch_dtype=DTYPE, token=token
                    )
                else:
                    pipe = Flux2KleinPipeline.from_pretrained(
                        repo, torch_dtype=DTYPE, token=token
                    )
            else:
                pipe = self._build_flux2(repo, token)

        elif model_id.startswith("flux"):
            from diffusers import FluxImg2ImgPipeline, FluxPipeline

            cls = FluxImg2ImgPipeline if img2img else FluxPipeline
            base = self._pipes.get(model_id) if img2img else self._img2img.get(model_id)
            if base is not None:
                return cls(**base.components)
            pipe = cls.from_pretrained(repo, torch_dtype=DTYPE, token=token)

        else:
            from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline

            cls = StableDiffusionXLImg2ImgPipeline if img2img else StableDiffusionXLPipeline
            base = self._pipes.get(model_id) if img2img else self._img2img.get(model_id)
            if base is not None:
                return cls(**base.components)
            # Not every SDXL checkpoint publishes an fp16 variant -- several
            # community anime finetunes ship only the full-precision
            # safetensors. Asking for a variant that does not exist is a hard
            # error, so fall back to the default weights rather than refusing a
            # model that is perfectly loadable.
            try:
                pipe = cls.from_pretrained(
                    repo, torch_dtype=DTYPE, token=token, use_safetensors=True, variant="fp16"
                )
            except (OSError, ValueError):
                log.info("%s has no fp16 variant; loading the default weights", repo)
                pipe = cls.from_pretrained(
                    repo, torch_dtype=DTYPE, token=token, use_safetensors=True
                )

        lora = MODELS[model_id].get("lora")
        if lora:
            # Applied after the pipeline is built and before placement, so the
            # adapter is fused into whatever offload strategy _place chooses.
            log.info("loading LoRA %s onto %s", lora["repo"], model_id)
            try:
                pipe.load_lora_weights(
                    lora["repo"],
                    weight_name=lora.get("weight_name"),
                    token=token,
                )
                if lora.get("scale") is not None:
                    pipe.set_adapters(pipe.get_active_adapters(), [float(lora["scale"])])
            except Exception:
                # A model that silently loses its adapter is a model that
                # silently is not the model you asked for.
                log.exception("LoRA %s failed to load for %s", lora["repo"], model_id)
                raise

        pipe.set_progress_bar_config(disable=True)
        self._place(pipe, model_id)
        try:
            pipe.vae.enable_slicing()
            pipe.vae.enable_tiling()
        except AttributeError:
            pass
        return pipe

    def _build_flux2(self, repo: str, token):
        """Stage FLUX.2 onto the card one component at a time.

        The checkpoint is already bitsandbytes 4-bit, and diffusers materialises
        quantized components directly on the GPU. The 17 GB transformer and the
        15 GB text encoder therefore cannot both survive a plain from_pretrained
        on a 24 GB card -- the second one OOMs during the allocator warm-up.

        Loading each heavy component on its own and parking it on CPU before the
        next one keeps peak VRAM at the size of the largest single component.
        The 4-bit tensors survive the round trip intact (quant_state and all),
        after which enable_model_cpu_offload streams them back per denoise step.
        """
        import gc

        from diffusers import Flux2Pipeline, Flux2Transformer2DModel
        from transformers import Mistral3ForConditionalGeneration

        def park(module, name):
            module.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            log.info("staged %s to CPU (%.2f GiB still on GPU)",
                     name, torch.cuda.memory_allocated() / 2 ** 30)
            return module

        transformer = None
        text_encoder = None
        try:
            transformer = park(
                Flux2Transformer2DModel.from_pretrained(
                    repo, subfolder="transformer", torch_dtype=DTYPE, token=token
                ),
                "transformer",
            )
            text_encoder = park(
                Mistral3ForConditionalGeneration.from_pretrained(
                    repo, subfolder="text_encoder", torch_dtype=DTYPE, token=token
                ),
                "text_encoder",
            )
            # The remaining components (VAE, tokenizer, scheduler) are small
            # enough to let from_pretrained handle them.
            return Flux2Pipeline.from_pretrained(
                repo,
                transformer=transformer,
                text_encoder=text_encoder,
                torch_dtype=DTYPE,
                token=token,
            )
        except BaseException:
            # Half a staged FLUX.2 is ~17 GB of transformer and ~15 GB of text
            # encoder on the CPU, plus whatever the allocator grabbed on the way
            # in. Nothing else references them yet, and the raised traceback
            # would keep this frame -- and therefore them -- alive all the way
            # up the stack. Drop the names before re-raising.
            for name, module in (("text_encoder", text_encoder), ("transformer", transformer)):
                if module is not None:
                    log.info("discarding staged %s after a failed load", name)
            del module, transformer, text_encoder
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

    def _place(self, pipe, model_id: str) -> None:
        """Get the pipeline onto the GPU within the VRAM budget.

        FLUX.2-dev is 18 GB of transformer plus 15 GB of text encoder; the two
        cannot be resident together on a 24 GB card. Model CPU offload keeps only
        the component that is currently computing on the GPU, which is what makes
        this model runnable here at all. Sequential offload is the fallback if
        even that will not fit.

        A model small enough to hold the card outright should not pay for that.
        Offload is not free: enable_model_cpu_offload moves a component across
        the PCIe bus on every forward, and it forces every component to stay
        CPU-resident, which is the whole source of the load-time RAM peak. A
        registry entry that declares `placement: cuda` is tried on the card
        first; the order is only a preference, so if it does not fit after all
        the OOM is caught here and the offload strategies still run.
        """
        preferred = MODELS.get(model_id, {}).get("placement")
        order = ("model_offload", "sequential_offload", "cuda")
        if preferred == "cuda":
            order = ("cuda", "model_offload", "sequential_offload")
        for strategy in order:
            try:
                if strategy == "model_offload":
                    pipe.enable_model_cpu_offload()
                elif strategy == "sequential_offload":
                    pipe.enable_sequential_cpu_offload()
                else:
                    pipe.to("cuda")
                log.info("placed %s using %s", model_id, strategy)
                return
            except Exception:
                log.warning("placement strategy %s failed for %s", strategy, model_id, exc_info=True)
        raise RuntimeError(f"could not place {model_id} on the GPU")

    def tokenizer(self, model_id: str):
        """The text-encoder tokenizer, for the prompt-length check."""
        with self._lock:
            if self._tokenizer is None:
                pipe = self._pipes.get(model_id)
                if pipe is None:
                    return None
                candidate = getattr(pipe, "tokenizer_2", None) or getattr(pipe, "tokenizer", None)
                # FLUX.2 wraps its tokenizer in a PixtralProcessor.
                if candidate is not None and not hasattr(candidate, "__call__"):
                    candidate = getattr(candidate, "tokenizer", None)
                if candidate is not None and hasattr(candidate, "tokenizer"):
                    candidate = candidate.tokenizer
                self._tokenizer = candidate
            return self._tokenizer

    def matting(self):
        with self._lock:
            self.last_used = time.time()
            if self._matting is not None:
                return self._matting
            from torchvision import transforms
            from transformers import AutoModelForImageSegmentation

            log.info("loading matting model %s", MATTING_REPO)
            model = AutoModelForImageSegmentation.from_pretrained(
                MATTING_REPO, trust_remote_code=True
            )
            model.to("cuda", dtype=torch.float32)
            model.eval()
            self._matting = model
            self._matting_transform = transforms.Compose(
                [
                    transforms.Resize((MATTING_RESOLUTION, MATTING_RESOLUTION)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            return self._matting

    def matting_transform(self):
        if self._matting_transform is None:
            self.matting()
        return self._matting_transform

    def upscaler(self):
        with self._lock:
            self.last_used = time.time()
            if self._upscaler is not None:
                return self._upscaler
            from worker.upscale import load_upscaler

            self._upscaler = load_upscaler()
            return self._upscaler

    # -------------------------------------------------------------- unloading
    def unload_all(self, reason: str = "idle") -> bool:
        """Release everything and sweep the allocator. Always sweeps.

        This used to return early when the caches were empty, which is exactly
        the state left behind by a load that failed half-way: the partially
        built pipeline was never cached, so the one call that had to reclaim
        its VRAM did nothing at all and the worker stayed wedged. The caches
        being empty tells us nothing about what the allocator is still holding.
        """
        with self._lock:
            resident = bool(self._pipes or self._img2img or self._matting or self._upscaler)
            if resident:
                log.info("unloading all models (%s)", reason)
            # A ComfyUI-backed model holds nothing here but plenty on the card,
            # in another process. Dropping our handle frees neither, so ask the
            # backend to let go before we sweep -- otherwise "unloaded" leaves
            # ~18 GB of VRAM held and the next diffusers load OOMs.
            for pipe in (*self._pipes.values(), *self._img2img.values()):
                client = getattr(pipe, "client", None)
                if client is not None and hasattr(client, "free"):
                    client.free(unload_models=True)
            for pipe in (*self._pipes.values(), *self._img2img.values()):
                _strip_offload_hooks(pipe)
            # The loop variable outlives the loop, and would still be holding
            # the last pipeline when gc.collect() runs a few lines down --
            # which is enough to keep ~25 GB of weights resident.
            pipe = None
            self._pipes.clear()
            self._img2img.clear()
            self._matting = None
            self._matting_transform = None
            self._upscaler = None
            self._tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            _release_arenas()
            return resident

    def maybe_unload(self) -> bool:
        if IDLE_UNLOAD_SECONDS <= 0:
            return False
        with self._lock:
            # Checked here rather than inside unload_all: the idle poll runs
            # every few seconds forever, and must not sweep the allocator on
            # every tick once there is nothing left to release.
            if not (self._pipes or self._img2img or self._matting or self._upscaler):
                return False
            if time.time() - self.last_used < IDLE_UNLOAD_SECONDS:
                return False
            return self.unload_all("idle timeout")

    def touch(self) -> None:
        self.last_used = time.time()

    def model_state(self, model_id: str) -> str:
        """Why a model is or is not usable: `ready`, `warming` or `unavailable`.

        A client that finds the model it needs missing has to choose between
        waiting and falling back to a different one, and those are opposite
        responses to "starting up" and "not installed". A bare boolean forced
        that guess, and on a cold box it guesses wrong: the whole ComfyUI-backed
        half of the registry reads unready for the ~7 minutes the backend takes
        to come up, during which a caller that fell back would silently draw a
        layer with a model its routing rule exists to avoid.
        """
        if self.weights_present(model_id):
            return "ready"
        if MODELS.get(model_id, {}).get("engine") == "comfy" and cfg.COMFY_URL:
            # These weights live in ComfyUI's library rather than ours, so
            # unready here means the backend has not answered yet -- a state it
            # is expected to leave on its own.
            return "warming"
        # A diffusers model with no completion marker: nothing is coming for it
        # until somebody runs scripts/pull_models.py.
        return "unavailable"

    def state(self) -> dict:
        """Reported through the worker heartbeat and surfaced by /v1/health."""
        return {
            mid: {
                # `ready` means "a job can be served": weights are on disk.
                # `loaded` says whether they are resident right now, and
                # `state` says *why* an unready model is unready.
                "ready": self.weights_present(mid),
                "loaded": self.resident(mid),
                "loading": self.loading == mid,
                "state": self.model_state(mid),
            }
            for mid in MODELS
        }


manager = ModelManager()
