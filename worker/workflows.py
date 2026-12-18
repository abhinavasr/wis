"""ComfyUI graphs, built from a registry entry.

A graph is submitted in ComfyUI's "API format": a flat dict of node id ->
{"class_type", "inputs"}, where a link is [source_node_id, output_index]. There is
no UI metadata in it, which is why it can be generated rather than exported.

Everything model-specific lives in the registry's `comfy` block -- which weights to
load, in what dtype, which sampler -- so supporting another ComfyUI model is a
registry entry, not another builder. `FLUX2_NODES` is the set this graph depends on,
checked against the server's own /object_info at load time so a missing node is a
clear startup error instead of a rejected job later.
"""
from __future__ import annotations

# Every node the FLUX.2 graph uses. All are core ComfyUI, which is why the
# container can run with --disable-all-custom-nodes: a custom node pack that
# fails to import cannot then take generation down with it.
FLUX2_NODES = (
    "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "FluxGuidance",
    "EmptyFlux2LatentImage", "Flux2Scheduler", "KSamplerSelect", "RandomNoise",
    "BasicGuider", "SamplerCustomAdvanced", "VAEDecode", "SaveImage",
    "LoadImage", "VAEEncode", "ReferenceLatent",
)


def build_flux2(spec: dict, prompt: str, width: int, height: int, steps: int,
                guidance: float, seed: int, references: list[str],
                negative_prompt: str | None = None, true_cfg: float | None = None,
                strength: float | None = None) -> dict:
    """The FLUX.2 graph, with or without reference conditioning.

    Shape:

        UNETLoader ---------------------------------\\
        CLIPLoader -> CLIPTextEncode -> FluxGuidance -> [ReferenceLatent]* -> BasicGuider
        VAELoader  -> (VAEEncode of each reference) --/                          |
        EmptyFlux2LatentImage --\\                                               |
        Flux2Scheduler ----------> SamplerCustomAdvanced <-----------------------/
                                          |
                                     VAEDecode -> SaveImage

    Two details that are easy to get wrong and expensive to debug:

    * `Flux2Scheduler` is used rather than a plain KSampler schedule because
      FLUX.2's sigmas depend on the token count, i.e. on the image dimensions.
      A fixed schedule quietly produces a worse image at non-square sizes.
    * References are attached as `ReferenceLatent` links chained onto the
      conditioning, which is what makes FLUX.2's multi-reference conditioning
      work. Each is VAE-encoded first; passing pixels would not type-check.
    """
    conf = spec.get("comfy") or {}
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"],
            # fp8_e4m3fn halves a bf16 checkpoint in VRAM at load, natively on
            # this card. "default" keeps whatever precision the file is in.
            "weight_dtype": conf.get("weight_dtype", "default"),
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"],
            "type": conf.get("clip_type", "flux2"),
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {
            "text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "FluxGuidance", "inputs": {
            "conditioning": ["4", 0], "guidance": float(guidance)}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {
            "width": int(width), "height": int(height), "batch_size": 1}},
        "7": {"class_type": "Flux2Scheduler", "inputs": {
            "steps": int(steps), "width": int(width), "height": int(height)}},
        "8": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "euler")}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }

    conditioning = ["5", 0]
    # ReferenceLatent chains: each link appends one reference latent to the
    # conditioning, so the order here is the order the model sees them in.
    next_id = 20
    for name in references:
        load_id, encode_id, ref_id = str(next_id), str(next_id + 1), str(next_id + 2)
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph[encode_id] = {"class_type": "VAEEncode", "inputs": {
            "pixels": [load_id, 0], "vae": ["3", 0]}}
        graph[ref_id] = {"class_type": "ReferenceLatent", "inputs": {
            "conditioning": conditioning, "latent": [encode_id, 0]}}
        conditioning = [ref_id, 0]
        next_id += 3

    graph["10"] = {"class_type": "BasicGuider", "inputs": {
        "model": ["1", 0], "conditioning": conditioning}}
    graph["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["9", 0], "guider": ["10", 0], "sampler": ["8", 0],
        "sigmas": ["7", 0], "latent_image": ["6", 0]}}
    graph["12"] = {"class_type": "VAEDecode", "inputs": {
        "samples": ["11", 0], "vae": ["3", 0]}}
    # SaveImage rather than PreviewImage: a preview is re-encoded small, and the
    # alpha gates downstream would then be measuring a thumbnail. The files land
    # in the stack's own comfy-run/output, which is swept with the job.
    graph["13"] = {"class_type": "SaveImage", "inputs": {
        "images": ["12", 0], "filename_prefix": "wis"}}
    return graph


# Ideogram 4 reuses FLUX.2's VAE and latent (`latent_format = latent_formats.Flux2`
# in ComfyUI's own supported_models), so the latent node is shared. What differs
# is the text encoder -- one Qwen3-VL 8B loaded with `clip_type: ideogram4` -- and
# the sigma schedule, which has its own node.
IDEOGRAM4_NODES = (
    "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode",
    "EmptyFlux2LatentImage", "Ideogram4Scheduler", "KSamplerSelect", "RandomNoise",
    "BasicGuider", "SamplerCustomAdvanced", "VAEDecode", "SaveImage",
)


def ideogram4_caption(prompt: str, elements: list | None = None) -> str:
    """Wrap a free-text prompt in the JSON caption Ideogram 4 was trained on.

    This is not decoration. Fed a plain English sentence, the model returns a
    flat grey plate reading "Image blocked by safety filter" -- verified here on
    an entirely innocuous street prompt, with the graph executing cleanly and
    all 20 steps running. It is the prompt format, not a content judgement: the
    published pipeline is `BuildJsonPromptIdeogram -> ConvertDictionaryToString
    -> CLIPTextEncode`, so what the encoder is meant to see is a JSON document,
    and prose is far enough out of distribution to land in that refusal mode.

    The schema is `BuildJsonPromptIdeogram`'s own output, built here rather than
    with the node so the graph stays one hop shorter and the text is inspectable
    in the job log.

    `elements` is the subject list. Empty is the correct value for a background
    plate -- the format lets a caller ask for a place with nothing in it, which
    is exactly the request our background layers have been unable to express in
    prose. WIS receives free text, not structured fields, so the prompt is put
    in both the description and the background slot; a future contract could
    accept the structured form directly and would map onto this cleanly.
    """
    import json as _json

    caption = {
        "high_level_description": prompt,
        "compositional_deconstruction": {
            "background": prompt,
            "elements": list(elements or []),
        },
    }
    return _json.dumps(caption, ensure_ascii=False)


def build_ideogram4(spec: dict, prompt: str, width: int, height: int, steps: int,
                    guidance: float, seed: int, references: list[str],
                    negative_prompt: str | None = None, true_cfg: float | None = None,
                    strength: float | None = None) -> dict:
    """The Ideogram 4 graph.

    Shape:

        UNETLoader --------------------------------\\
        CLIPLoader -> CLIPTextEncode ---------------> BasicGuider
        EmptyFlux2LatentImage --\\                        |
        Ideogram4Scheduler ------> SamplerCustomAdvanced <-/
                                          |
                            VAELoader -> VAEDecode -> SaveImage

    Three things this does NOT do, each for a reason read out of ComfyUI's source
    rather than assumed:

    * **No `FluxGuidance`.** `model_base.Ideogram4` is constructed with
      `ModelType.FLOW`, not `ModelType.FLUX`, so there is no distilled guidance
      embedding to set. Inserting the node would type-check and then do nothing.
      The registry keeps a `guidance` default only because the rest of the
      service passes one; it is deliberately unused here.
    * **No forced `weight_dtype`.** The published checkpoint is *already*
      fp8-scaled, and ComfyUI reads its scale factors natively. Re-casting it to
      `fp8_e4m3fn` the way the klein graph does would quantize an already
      quantized tensor and throw the scales away.
    * **No references.** Ideogram 4 has no reference-conditioning mechanism in
      this build, so any reference is reported as unhonoured rather than silently
      applied as something it is not -- the same contract the FLUX.1 graph keeps.

    The prompt is wrapped as a JSON caption before it reaches CLIPTextEncode --
    see `ideogram4_caption`, and do not remove it: plain prose makes this model
    emit a "blocked by safety filter" placeholder.

    `mu` and `std` are the schedule's logit-normal parameters; the resolution
    term is folded in by the node itself, so the schedule adapts to the canvas
    the way FLUX.2's does.
    """
    conf = spec.get("comfy") or {}
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"],
            "weight_dtype": conf.get("weight_dtype", "default"),
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"],
            "type": conf.get("clip_type", "ideogram4"),
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {
            "text": ideogram4_caption(prompt), "clip": ["2", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {
            "width": int(width), "height": int(height), "batch_size": 1}},
        "7": {"class_type": "Ideogram4Scheduler", "inputs": {
            "steps": int(steps), "width": int(width), "height": int(height),
            "mu": float(conf.get("mu", 0.0)), "std": float(conf.get("std", 1.75))}},
        "8": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "euler")}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "10": {"class_type": "BasicGuider", "inputs": {
            "model": ["1", 0], "conditioning": ["4", 0]}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["9", 0], "guider": ["10", 0], "sampler": ["8", 0],
            "sigmas": ["7", 0], "latent_image": ["6", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {
            "samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {
            "images": ["12", 0], "filename_prefix": "wis"}},
    }
    return graph


# Qwen-Image 2512 is a third shape again: a 20B transformer with a Qwen2.5-VL
# text encoder, the Wan2.1 16-channel latent (so the SD3 empty-latent node), an
# explicit sampling-shift node, and a real CFG pass with a negative prompt.
QWEN_IMAGE_NODES = (
    "UNETLoader", "CLIPLoader", "VAELoader", "ModelSamplingAuraFlow",
    "CLIPTextEncode", "EmptySD3LatentImage", "KSampler", "VAEDecode", "SaveImage",
)

# The quality negative from ComfyUI's own Qwen-Image template, translated. It is
# the fallback only: a caller's negative_prompt replaces it entirely, because a
# caller who bothers to send one means it.
QWEN_DEFAULT_NEGATIVE = (
    "low resolution, low quality, deformed limbs, deformed fingers, oversaturated, "
    "waxy, featureless faces, over-smoothed, artificial looking, chaotic composition, "
    "blurry text, distorted text"
)


def build_qwen_image(spec: dict, prompt: str, width: int, height: int, steps: int,
                     guidance: float, seed: int, references: list[str],
                     negative_prompt: str | None = None, true_cfg: float | None = None,
                     strength: float | None = None) -> dict:
    """The Qwen-Image 2512 graph.

    Shape:

        UNETLoader -> ModelSamplingAuraFlow --\\
        CLIPLoader -> CLIPTextEncode (positive) -> KSampler -> VAEDecode -> SaveImage
                   -> CLIPTextEncode (negative) --/     |
        EmptySD3LatentImage --------------------------/

    Wiring taken from ComfyUI's own `image_qwen_Image_2512` template rather than
    guessed, which is where the three non-obvious parts come from:

    * **`ModelSamplingAuraFlow` with shift 3.1.** Qwen-Image's own
      `sampling_settings` declare shift 1.15; the template overrides it, and the
      override is what the published sample images were made with.
    * **`EmptySD3LatentImage`, not the FLUX.2 one.** `latent_format` is
      `Wan21` -- 16 channels at /8, the SD3 shape -- not FLUX.2's 128 at /16.
    * **A plain `KSampler` with a real `cfg`.** Unlike the FLUX models this one
      is not guidance-distilled, so the negative prompt is a genuine second
      forward pass and `guidance` is a true CFG scale. This is the only model
      here on which a caller's `negative_prompt` actually does something.

    References are not wired: 2512 is the text-to-image checkpoint, and editing
    is a different model (`qwen_image_edit_2511`). The registry therefore does not
    advertise a reference capability, and submission refuses a reference job
    rather than silently ignoring the image.
    """
    conf = spec.get("comfy") or {}
    negative = negative_prompt or conf.get("negative", QWEN_DEFAULT_NEGATIVE)
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"],
            # Already fp8_e4m3fn on disk; "default" keeps it as published.
            "weight_dtype": conf.get("weight_dtype", "default"),
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "qwen_image")}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {
            "model": ["1", 0], "shift": float(conf.get("shift", 3.1))}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["2", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {
            "width": int(width), "height": int(height), "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {
            "model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
            "latent_image": ["7", 0], "seed": int(seed), "steps": int(steps),
            "cfg": float(guidance), "sampler_name": conf.get("sampler", "euler"),
            "scheduler": conf.get("scheduler", "simple"), "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {
            "images": ["9", 0], "filename_prefix": "wis"}},
    }
    return graph


# Qwen-Image-Edit 2511 is the reference-conditioned sibling of the model above.
# The conditioning node carries the references, so there is no ReferenceLatent
# chain and no init image.
QWEN_EDIT_NODES = (
    "UNETLoader", "CLIPLoader", "VAELoader", "ModelSamplingAuraFlow",
    "TextEncodeQwenImageEditPlus", "FluxKontextImageScale", "LoadImage",
    "EmptySD3LatentImage", "KSampler", "VAEDecode", "SaveImage",
)


def build_qwen_edit(spec: dict, prompt: str, width: int, height: int, steps: int,
                    guidance: float, seed: int, references: list[str],
                    negative_prompt: str | None = None, true_cfg: float | None = None,
                    strength: float | None = None) -> dict:
    """Qwen-Image-Edit 2511: reference-conditioned generation.

    Shape:

        UNETLoader -> ModelSamplingAuraFlow ------------------\\
        LoadImage* -> FluxKontextImageScale -\\               |
        CLIPLoader -> TextEncodeQwenImageEditPlus (positive) -> KSampler -> VAEDecode
                   -> TextEncodeQwenImageEditPlus (negative) -/     |
        EmptySD3LatentImage --------------------------------------/

    **The one deliberate departure from ComfyUI's own template.** That template
    is an *editing* workflow: its `latent_image` comes from `VAEEncode` of the
    input picture, so the output inherits the input's size and composition. That
    is the wrong shape for this service. A wallpaper foreground is a new
    1344x2992 layer that must *look like* the person in a 414x738 portrait, not
    a modified copy of that portrait. So the references reach the model only as
    conditioning -- which is what `TextEncodeQwenImageEditPlus` is for, taking
    the VAE and encoding them itself -- and sampling starts from an empty latent
    at the requested canvas size.

    `FluxKontextImageScale` normalises each reference to a size the reference
    encoder expects; the template applies it and skipping it is not worth the
    experiment.

    Up to three references, which is the node's own limit -- fewer than FLUX.2's
    chained ReferenceLatent links, and the reason the registry caps this model
    rather than silently dropping the fourth.
    """
    conf = spec.get("comfy") or {}
    negative = negative_prompt or conf.get("negative", QWEN_DEFAULT_NEGATIVE)
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"], "weight_dtype": conf.get("weight_dtype", "default")}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "qwen_image")}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {
            "model": ["1", 0], "shift": float(conf.get("shift", 3.1))}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {
            "width": int(width), "height": int(height), "batch_size": 1}},
    }

    # Reference images, scaled the way the template scales them.
    pos_inputs: dict = {"clip": ["2", 0], "prompt": prompt, "vae": ["3", 0]}
    neg_inputs: dict = {"clip": ["2", 0], "prompt": negative, "vae": ["3", 0]}
    next_id = 20
    for index, name in enumerate(references[:3]):
        load_id, scale_id = str(next_id), str(next_id + 1)
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph[scale_id] = {"class_type": "FluxKontextImageScale", "inputs": {
            "image": [load_id, 0]}}
        slot = f"image{index + 1}"
        pos_inputs[slot] = [scale_id, 0]
        neg_inputs[slot] = [scale_id, 0]
        next_id += 2

    graph["5"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos_inputs}
    graph["6"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg_inputs}
    graph["8"] = {"class_type": "KSampler", "inputs": {
        "model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
        "latent_image": ["7", 0], "seed": int(seed), "steps": int(steps),
        "cfg": float(guidance), "sampler_name": conf.get("sampler", "euler"),
        "scheduler": conf.get("scheduler", "simple"), "denoise": 1.0}}
    graph["9"] = {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}}
    graph["10"] = {"class_type": "SaveImage", "inputs": {
        "images": ["9", 0], "filename_prefix": "wis"}}
    return graph


# Qwen-Image-2.1 (added 2026-11-22): one 7B checkpoint that generates AND edits,
# with a Qwen3-VL-8B encoder. Graph copied from the measured bake-off in
# ~/img-bakeoff/run.py (ComfyUI 0.46.2, same as WIS's): base 25 steps at CFG 4
# ~46 s, turbo 8 manual sigmas at CFG 1 ~9 s, at ~1 MP on this card.
QWEN21_NODES = (
    "UNETLoader", "QwenImage21Cache", "CLIPLoader", "VAELoader", "TextEncodeQwenImage21",
    "EmptyLatentImage", "KSamplerSelect", "RandomNoise", "CFGGuider",
    "SamplerCustomAdvanced", "VAEDecode", "SaveImage", "LoadImage",
)
QWEN21_TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
QWEN21_MAX_REFERENCES = 10


def build_qwen_image21(spec: dict, prompt: str, width: int, height: int, steps: int,
                       guidance: float, seed: int, references: list[str],
                       negative_prompt: str | None = None, true_cfg: float | None = None,
                       strength: float | None = None) -> dict:
    """Qwen-Image-2.1: text-to-image, and reference-conditioned when references come.

    References reach the model through TextEncodeQwenImage21 (an Autogrow input:
    keys are DOTTED, `images.image_1` ..., see [[wis-video-models]] for why the
    flat form is wrong), which both shows them to the encoder and splices their
    VAE latents into the sequence. Like qwen_edit, sampling starts from an EMPTY
    latent at the requested canvas, so references condition the picture without
    forcing their size or composition on it.

    `comfy.sigmas` selects the turbo schedule (CFG 1, so the negative prompt has
    no effect there); without it a normal scheduler runs `steps` at `guidance`.
    """
    conf = spec.get("comfy") or {}
    turbo = bool(conf.get("sigmas"))
    enc = {"clip": ["2", 0], "prompt": prompt,
           "negative_prompt": "" if turbo else (negative_prompt or ""),
           "resolution": int(conf.get("reference_resolution", 1024)), "vae": ["3", 0]}
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"], "weight_dtype": conf.get("weight_dtype", "default")}},
        "1c": {"class_type": "QwenImage21Cache", "inputs": {
            "model": ["1", 0], "device": "auto", "dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "qwen_image")}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {
            "width": int(width), "height": int(height), "batch_size": 1}},
        "8": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "euler")}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }
    for i, name in enumerate(references[:QWEN21_MAX_REFERENCES]):
        node = str(100 + i)
        graph[node] = {"class_type": "LoadImage", "inputs": {"image": name}}
        enc[f"images.image_{i + 1}"] = [node, 0]
    graph["4"] = {"class_type": "TextEncodeQwenImage21", "inputs": enc}
    graph["10"] = {"class_type": "CFGGuider", "inputs": {
        "model": ["1c", 0], "positive": ["4", 0], "negative": ["4", 1],
        "cfg": 1.0 if turbo else float(guidance)}}
    if turbo:
        graph["7"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": conf["sigmas"]}}
    else:
        graph["7"] = {"class_type": "BasicScheduler", "inputs": {
            "model": ["1c", 0], "scheduler": conf.get("scheduler", "simple"),
            "steps": int(steps), "denoise": 1.0}}
    graph["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["9", 0], "guider": ["10", 0], "sampler": ["8", 0],
        "sigmas": ["7", 0], "latent_image": ["6", 0]}}
    graph["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}}
    graph["13"] = {"class_type": "SaveImage", "inputs": {
        "images": ["12", 0], "filename_prefix": "wis"}}
    return graph


MINIMAX_H3_IMAGE_NODES = (
    "UNETLoader", "CLIPLoader", "VAELoader", "MiniMaxH3ImageConditioning",
    "ConditioningZeroOut", "KSampler", "VAEDecode", "SaveImage", "LoadImage",
)
MINIMAX_H3_IMAGE_MAX_REFERENCES = 16


def build_minimax_h3_image(spec: dict, prompt: str, width: int, height: int, steps: int,
                           guidance: float, seed: int, references: list[str],
                           negative_prompt: str | None = None, true_cfg: float | None = None,
                           strength: float | None = None) -> dict:
    """MiniMax H3-Image (2026-12-05): the official Comfy-Org recipe, measured on this card.

    MiniMaxH3ImageConditioning returns the conditioning AND the empty latent for the canvas;
    references go in through its Autogrow input (DOTTED keys `images.image_1`..., see
    [[wis-video-models]]) and, with the VAE connected, are also anchored as reference latents.
    image_1 is the picture an edit starts from. Distilled: 6 steps at CFG 1 with a zeroed
    negative, so a negative prompt has no effect (the registry says so).
    """
    conf = spec.get("comfy") or {}
    cond = {"clip": ["2", 0], "prompt": prompt, "width": int(width), "height": int(height)}
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"], "weight_dtype": conf.get("weight_dtype", "default")}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "minimax"), "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
    }
    for i, name in enumerate(references[:MINIMAX_H3_IMAGE_MAX_REFERENCES]):
        node = str(100 + i)
        graph[node] = {"class_type": "LoadImage", "inputs": {"image": name}}
        cond[f"images.image_{i + 1}"] = [node, 0]
    if references:
        cond["vae"] = ["3", 0]
    graph["5"] = {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond}
    graph["6"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}}
    graph["7"] = {"class_type": "KSampler", "inputs": {
        "model": ["1", 0], "seed": int(seed), "steps": int(steps or 6), "cfg": 1.0,
        "sampler_name": conf.get("sampler", "euler"), "scheduler": conf.get("scheduler", "simple"),
        "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["5", 1], "denoise": 1.0}}
    graph["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}}
    graph["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "wis"}}
    return graph


# FLUX.1 needs a different loader pair and a different latent: two text encoders
# (T5-XXL plus CLIP-L) rather than one, and the SD3-shaped 16-channel latent
# rather than FLUX.2's 128-channel one at /16.
FLUX1_NODES = (
    "UNETLoader", "DualCLIPLoader", "VAELoader", "CLIPTextEncode", "FluxGuidance",
    "EmptySD3LatentImage", "BasicScheduler", "KSamplerSelect", "RandomNoise",
    "BasicGuider", "CFGGuider", "SamplerCustomAdvanced", "VAEDecode", "SaveImage",
    "LoadImage", "VAEEncode",
)


def build_flux1(spec: dict, prompt: str, width: int, height: int, steps: int,
                guidance: float, seed: int, references: list[str],
                negative_prompt: str | None = None, true_cfg: float | None = None,
                strength: float | None = None) -> dict:
    """The FLUX.1 graph: text-to-image, img2img, and real negative conditioning.

    Three things differ from FLUX.2 beyond the loaders:

    * A reference is an *init image*, not a conditioning latent. FLUX.1 has no
      multi-reference mechanism, so the first reference is VAE-encoded and used
      as the starting latent with `denoise` set from `strength`. Additional
      references are ignored rather than silently blended, and the caller is told.
    * `guidance` here is the distilled guidance embedding, which is not CFG.
      A negative prompt only means something with a real second pass, so it is
      wired through CFGGuider and only when `true_cfg` asks for one -- matching
      what the in-process path does with `true_cfg_scale`.
    * BasicScheduler derives the sigmas, since FLUX.2's size-aware schedule does
      not apply to this architecture.
    """
    conf = spec.get("comfy") or {}
    denoise = 1.0 if not references else float(strength if strength is not None else 0.75)

    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"],
            "weight_dtype": conf.get("weight_dtype", "default"),
        }},
        "2": {"class_type": "DualCLIPLoader", "inputs": {
            "clip_name1": conf["clip"], "clip_name2": conf["clip2"],
            "type": conf.get("clip_type", "flux"),
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {
            "text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "FluxGuidance", "inputs": {
            "conditioning": ["4", 0], "guidance": float(guidance)}},
        "7": {"class_type": "BasicScheduler", "inputs": {
            "model": ["1", 0], "scheduler": conf.get("scheduler", "simple"),
            "steps": int(steps), "denoise": denoise}},
        "8": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "euler")}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }

    if references:
        graph["20"] = {"class_type": "LoadImage", "inputs": {"image": references[0]}}
        graph["21"] = {"class_type": "VAEEncode", "inputs": {
            "pixels": ["20", 0], "vae": ["3", 0]}}
        latent = ["21", 0]
    else:
        graph["6"] = {"class_type": "EmptySD3LatentImage", "inputs": {
            "width": int(width), "height": int(height), "batch_size": 1}}
        latent = ["6", 0]

    if negative_prompt and true_cfg and float(true_cfg) > 1.0:
        graph["14"] = {"class_type": "CLIPTextEncode", "inputs": {
            "text": negative_prompt, "clip": ["2", 0]}}
        graph["10"] = {"class_type": "CFGGuider", "inputs": {
            "model": ["1", 0], "positive": ["5", 0], "negative": ["14", 0],
            "cfg": float(true_cfg)}}
    else:
        graph["10"] = {"class_type": "BasicGuider", "inputs": {
            "model": ["1", 0], "conditioning": ["5", 0]}}

    graph["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["9", 0], "guider": ["10", 0], "sampler": ["8", 0],
        "sigmas": ["7", 0], "latent_image": latent}}
    graph["12"] = {"class_type": "VAEDecode", "inputs": {
        "samples": ["11", 0], "vae": ["3", 0]}}
    graph["13"] = {"class_type": "SaveImage", "inputs": {
        "images": ["12", 0], "filename_prefix": "wis"}}
    return graph


def build_minimax_h3_i2v(spec: dict, prompt: str, width: int, height: int, steps: int,
                         guidance: float, seed: int, references: list[str],
                         negative_prompt: str | None = None, true_cfg: float | None = None,
                         strength: float | None = None, length: int = 124,
                         fps: float = 24.0) -> dict:
    """MiniMax H3 image-to-video, run locally on ComfyUI.

        UNETLoader --> BasicScheduler ----\\
                   \\-> BasicGuider -------> SamplerCustomAdvanced -> VAEDecode
        CLIPLoader --\\                  /        ^                      -> CreateVideo
        VAELoader ----> MiniMaxH3ImageToVideo    RandomNoise                 -> SaveVideo
        LoadImage ---/     positive --/  latent -/   KSamplerSelect

    Wiring taken from the operator's own working workflow on this machine
    (`user/default/workflows/MiniMax_KhaingTestImageToVideo.json`) rather than
    guessed. The first version of this builder was guessed, and it was ~5x too
    slow -- 128 s per sampling step, which made a 10 s clip a 45-minute job.
    Two mistakes, both here:

    * **A plain `KSampler` with `cfg` and a zero-out negative.** That is TWO
      forward passes per step. The working graph uses `BasicGuider`, which takes
      the model and one conditioning and does a single pass -- this model is not
      run with classifier-free guidance at all. `guidance` is therefore accepted
      and ignored, and reported as such.
    * **`res_multistep`, not `euler`,** with a `BasicScheduler` at `simple`.

    The third factor was not in the graph but in the request: the reference
    workflow runs at **0.4 megapixels** (a 9:16 portrait is about 480x864), and
    the first run asked for 768x1344 -- 1.03 MP, two and a half times the pixels.
    The registry's default bucket now matches the workflow.

    Still missing, and the one thing that cannot be reproduced here: that
    workflow puts `easy cleanGpuUsed` between the sampler and the VAE decode --
    the operator's "free memory before converting the output to video". It is a
    custom node, and this ComfyUI runs `--disable-all-custom-nodes`, so the
    decode has to rely on ComfyUI's own memory management instead.
    """
    conf = spec.get("comfy") or {}
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"],
            "weight_dtype": conf.get("weight_dtype", "default"),
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "minimax")}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt,
            "width": int(width), "height": int(height), "length": int(length),
        }},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "8": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "res_multistep")}},
        "9": {"class_type": "BasicScheduler", "inputs": {
            "model": ["1", 0], "scheduler": conf.get("scheduler", "simple"),
            "steps": int(steps), "denoise": 1.0}},
        "10": {"class_type": "BasicGuider", "inputs": {
            "model": ["1", 0], "conditioning": ["6", 0]}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0],
            "sigmas": ["9", 0], "latent_image": ["6", 1]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "CreateVideo", "inputs": {
            "images": ["12", 0], "fps": float(fps)}},
        "14": {"class_type": "SaveVideo", "inputs": {
            "video": ["13", 0], "filename_prefix": "wis_video",
            "format": conf.get("format", "auto"), "codec": conf.get("codec", "auto"),
        }},
    }
    # Optional turbo (minimax-h3-i2v-768p, 2026-12-17): a distillation LoRA, then H3's own sigma
    # shift. Gated on `lora`, NOT on shift_video: the base i2v entry has always carried unused
    # shift keys, and keying on them would silently change minimax-h3-i2v's graph.
    if conf.get("lora"):
        graph["50"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": conf["lora"],
            "strength_model": float(conf.get("lora_strength", 1.0))}}
        graph["51"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {
            "model": ["50", 0], "shift_video": float(conf.get("shift_video", 12.0)),
            "shift_audio": float(conf.get("shift_audio", 3.0))}}
        graph["9"]["inputs"]["model"] = ["51", 0]
        graph["10"]["inputs"]["model"] = ["51", 0]
    if references:
        graph["5"] = {"class_type": "LoadImage", "inputs": {"image": references[0]}}
        graph["6"]["inputs"]["first_frame"] = ["5", 0]
    # `last_frame` is the node's second optional slot and was never wired, so
    # the only way to aim a clip at a known ending was to not have one. It is
    # what makes a storyboard cut cleanly: shot N's closing frame is shot N+1's
    # opening one, and the two clips join without a jump.
    if len(references) > 1:
        graph["15"] = {"class_type": "LoadImage", "inputs": {"image": references[1]}}
        graph["6"]["inputs"]["last_frame"] = ["15", 0]
    return graph


def build_minimax_h3_ref2v(spec: dict, prompt: str, width: int, height: int, steps: int,
                           guidance: float, seed: int, references: list[str],
                           negative_prompt: str | None = None, true_cfg: float | None = None,
                           strength: float | None = None, length: int = 124,
                           fps: float = 24.0, audio_references: list[str] | None = None,
                           ref_image_size: str | None = None,
                           video_references: list[str] | None = None,
                           anchor_first: str | None = None,
                           anchor_last: str | None = None) -> dict:
    """MiniMax H3 reference-to-video, run locally on ComfyUI.

    Reference videos (added 2026-11-24): LoadVideo -> Video Slice (15 s cap, so a long
    upload never decodes into minutes of frames in RAM) -> GetVideoComponents ->
    `ref_videos.ref_video_i` (dotted, as below). Frames only: the soundtrack slot
    (`ref_video_audios`) is left empty. `<Video k>` addresses them.

        UNETLoader(ref2va) --> BasicScheduler ------\\
                          \\-> BasicGuider -----------> SamplerCustomAdvanced
        CLIPLoader ---\\                          /            |
        VAELoader(video) --> MiniMaxH3ReferenceToVideo          +--> VAEDecode ------> CreateVideo
        VAELoader(audio) -/      ^          positive/latent     +--> VAEDecodeAudio -/      |
        LoadImage x0..9 --------/                                                        SaveVideo
        LoadAudio x0..3 -------/

    Wiring taken from ComfyUI's own bundled `video_minimax_h3_r2v.json` template
    and cross-checked against the operator's two working ref2va workflows on
    this machine (`Minimax_Movie_Story.json`,
    `MiniMax_ImageAndAudioToVideo.json`), which is where the sampler, scheduler,
    step count and 0.4 MP working resolution come from. The i2v builder in this
    same file was guessed once and ran 5x too slow; that is the whole argument
    for copying a graph that is known to execute on this card.

    Two things here are unlike every other builder in this file:

    * **The sampler's LATENT is decoded TWICE.** It is a packed audio+video
      latent: `VAEDecode` with the video VAE pulls the frames out and
      `VAEDecodeAudio` with the audio VAE pulls the soundtrack out, each taking
      its own half. `CreateVideo` then muxes them into one MP4 with synced
      sound. Decode it only through the video VAE and the generated audio is
      silently discarded -- the model still spent the time computing it.
    * **The reference input keys are DOTTED: `ref_images.ref_image_0`.** Not
      `ref_image_0`, and not a nested `{"ref_images": {...}}` object. `ref_images`
      is an `Autogrow` input, and `Autogrow._expand_schema_for_dynamic` builds
      each slot's expected key with `finalize_prefix(["ref_images"],
      "ref_image_0")` -- a literal dot-join -- then matches it against the
      submitted prompt with `if expected_id in live_inputs`.
      `execution.build_nested_inputs` later splits that same dotted string to
      nest the value for `execute()`.

      Measured 2026-09-26, because this builder got it wrong first: the flat
      `ref_image_0` reaches `execute()` un-nested and ComfyUI raises
      `MiniMaxH3ReferenceToVideo.execute() got an unexpected keyword argument
      'ref_image_0'`. That is the lucky failure. The dangerous neighbour is a
      key matching NO declared input, which ComfyUI drops silently -- the clip
      then generates from the prompt alone at a video's worth of card time, the
      exact defect `/v1/videos` already carries a 400 to prevent.

    Reference numbering is positional and is what the prompt's `<Picture i>` /
    `<Audio j>` tags address: `ref_image_0` is `<Picture 1>`. The order is the
    schema's key order, not insertion order, so it is stable regardless of how
    this dict is built.
    """
    conf = spec.get("comfy") or {}
    max_images = int(spec.get("max_reference_images") or 9)
    max_audio = int(spec.get("max_reference_audios") or 3)
    images = list(references or [])[:max_images]
    audios = list(audio_references or [])[:max_audio]

    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"],
            "weight_dtype": conf.get("weight_dtype", "default"),
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "minimax")}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": conf["audio_vae"]}},
        "6": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "audio_vae": ["4", 0],
            "prompt": prompt,
            "width": int(width), "height": int(height), "length": int(length),
            "ref_image_size": ref_image_size or conf.get("ref_image_size", "match"),
        }},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "8": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "res_multistep")}},
        "9": {"class_type": "BasicScheduler", "inputs": {
            "model": ["1", 0], "scheduler": conf.get("scheduler", "simple"),
            "steps": int(steps), "denoise": 1.0}},
        "10": {"class_type": "BasicGuider", "inputs": {
            "model": ["1", 0], "conditioning": ["6", 0]}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0],
            "sigmas": ["9", 0], "latent_image": ["6", 1]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {
            "samples": ["11", 0], "vae": ["4", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {
            "images": ["12", 0], "audio": ["13", 0], "fps": float(fps),
            "bit_depth": int(conf.get("bit_depth", 8))}},
        "20": {"class_type": "SaveVideo", "inputs": {
            "video": ["14", 0], "filename_prefix": "wis_video",
            "format": conf.get("format", "auto"), "codec": conf.get("codec", "auto"),
        }},
    }

    # Optional speed-up (minimax-h3-ref2v-turbo, 2026-12-17): a distillation LoRA after the
    # loader, then MiniMax H3's own sigma shift (video 12 / audio 3), as lightx2v's Turbo
    # Fusion README prescribes. Neither key is set for minimax-h3-ref2v, whose graph is
    # unchanged.
    model_ref = ["1", 0]
    if conf.get("lora"):
        graph["50"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model_ref, "lora_name": conf["lora"],
            "strength_model": float(conf.get("lora_strength", 1.0))}}
        model_ref = ["50", 0]
    if conf.get("shift_video") is not None:
        graph["51"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {
            "model": model_ref, "shift_video": float(conf["shift_video"]),
            "shift_audio": float(conf.get("shift_audio", 3.0))}}
        model_ref = ["51", 0]
    graph["9"]["inputs"]["model"] = model_ref
    graph["10"]["inputs"]["model"] = model_ref

    # Anchored frames (2026-12-17): ref2va has no first-frame input, but MiniMaxH3AddGuide pins
    # an image at a frame index of any H3 video -- 0 = the opening frame, -1 = the closing one.
    # Each is scaled/cropped to the output size first, then chained into the guider's
    # conditioning. Without anchors the graph is exactly as before.
    cond = ["6", 0]
    for n, (name, idx) in enumerate(((anchor_first, 0), (anchor_last, -1))):
        if not name:
            continue
        load, scale, guide = str(400 + n), str(410 + n), str(420 + n)
        graph[load] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph[scale] = {"class_type": "ImageScale", "inputs": {
            "image": [load, 0], "upscale_method": "lanczos", "width": int(width),
            "height": int(height), "crop": "center"}}
        graph[guide] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
            "positive": cond, "latent": ["6", 1], "frame_idx": idx,
            "vae": ["3", 0], "image": [scale, 0]}}
        cond = [guide, 0]
    graph["10"]["inputs"]["conditioning"] = cond

    for i, name in enumerate(images):
        node = str(100 + i)
        graph[node] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph["6"]["inputs"][f"ref_images.ref_image_{i}"] = [node, 0]
    for i, name in enumerate(audios):
        node = str(200 + i)
        graph[node] = {"class_type": "LoadAudio", "inputs": {"audio": name}}
        graph["6"]["inputs"][f"ref_audios.ref_audio_{i}"] = [node, 0]
    max_videos = int(spec.get("max_reference_videos") or 3)
    for i, name in enumerate(list(video_references or [])[:max_videos]):
        load, cut, parts = str(300 + i), str(310 + i), str(320 + i)
        graph[load] = {"class_type": "LoadVideo", "inputs": {"file": name}}
        graph[cut] = {"class_type": "Video Slice", "inputs": {
            "video": [load, 0], "start_time": 0.0, "duration": 15.0,
            "strict_duration": False}}
        graph[parts] = {"class_type": "GetVideoComponents", "inputs": {"video": [cut, 0]}}
        graph["6"]["inputs"][f"ref_videos.ref_video_{i}"] = [parts, 0]
    return graph


# Wan2.2-S2V: 16 fps, and each generated chunk consumes 80 audio frames (5.0 s) --
# WanSoundImageToVideo buckets the audio at latent_t*4 = 80 frames for a 77-frame
# chunk, and WanSoundImageToVideoExtend advances its audio offset by the latent's
# T*4. Decoding k concatenated chunks continuously yields 80k-3 frames in sync
# with the audio (frame f <-> audio frame f).
S2V_FPS = 16
S2V_AUDIO_FRAMES_PER_CHUNK = 80
# The template's "first frame overbaked by the VAE" hack prepends a copy of latent
# 0; the copy decodes to 4 extra leading frames (1 + a 4-frame latent), so 4 are
# dropped to restore frame f <-> audio frame f. The template wires this to its
# "Batch sizes" primitive (= chunk count), which is only coincidentally close.
S2V_LEAD_TRIM = 4


def s2v_plan(seconds: float) -> tuple[int, int, float]:
    """(frames, chunks, exact_seconds) for a clip of about `seconds`.

    Frames are floored to the 16 fps grid so the trimmed audio and the video end
    on the same sample: the soundtrack is cut to frames/16 s, never longer.
    """
    frames = max(1, int(float(seconds) * S2V_FPS + 1e-6))
    chunks = max(1, -(-(frames + 3) // S2V_AUDIO_FRAMES_PER_CHUNK))
    return frames, chunks, frames / S2V_FPS


def build_wan_s2v(spec: dict, prompt: str, width: int, height: int, steps: int,
                  guidance: float, seed: int, references: list[str],
                  negative_prompt: str | None = None, true_cfg: float | None = None,
                  strength: float | None = None, audio_references: list[str] | None = None,
                  seconds: float = 5.0, **_ignored) -> dict:
    """Wan2.2 speech-to-video: one picture + one audio clip -> lip-synced MP4.

        UNETLoader -> LoraLoaderModelOnly(lightx2v) -> ModelSamplingSD3(shift 8) --> KSampler xk
        CLIPLoader(umt5) -> CLIPTextEncode +/-  --\\
        LoadAudio -> TrimAudioDuration --+-> AudioEncoderEncode(wav2vec2) --> WanSoundImageToVideo
                                         |   LoadImage -------------------/      (chunk 1, 77 frames)
                                         |   then (k-1) x WanSoundImageToVideoExtend -> KSampler
                                         |        -> LatentConcat (the template's "Video S2V Extend")
                                         |   LatentCut(first) + LatentConcat -> VAEDecode
                                         |        -> ImageFromBatch(drop 4, keep N)
                                         +----------------------------------------> CreateVideo(16 fps)
                                                                                     -> SaveVideo

    Wiring and settings copied from the operator's WAN2.2_S2V.json (itself
    ComfyUI's video_wan2_2_14B_s2v template, 4-step lightning variant): shift 8,
    uni_pc/simple, steps 4, cfg 1, chunk 77, extend chunks fed the ORIGINAL text
    conditioning and the running concatenated latent, CreateVideo at 16 fps with
    the trimmed audio. The trimmed audio feeds both the encoder and the mux, so
    the soundtrack is exactly what drove the lips.
    """
    conf = spec.get("comfy") or {}
    if not references:
        raise ValueError("wan_s2v needs the person's picture")
    if not audio_references or len(audio_references) != 1:
        raise ValueError("wan_s2v needs exactly one driving audio clip")
    frames, chunks, exact = s2v_plan(seconds)
    chunk_len = int(conf.get("chunk_length", 77))
    cfg_scale = float(guidance)

    model_ref = ["1", 0]
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"], "weight_dtype": conf.get("weight_dtype", "default")}},
    }
    if conf.get("lora"):
        graph["2"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model_ref, "lora_name": conf["lora"],
            "strength_model": float(conf.get("lora_strength", 1.0))}}
        model_ref = ["2", 0]
    graph.update({
        "3": {"class_type": "ModelSamplingSD3", "inputs": {
            "model": model_ref, "shift": float(conf.get("shift", 8.0))}},
        "4": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "wan"),
            "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {
            "text": negative_prompt or conf.get("negative", ""), "clip": ["4", 0]}},
        "8": {"class_type": "AudioEncoderLoader", "inputs": {
            "audio_encoder_name": conf["audio_encoder"]}},
        "9": {"class_type": "LoadAudio", "inputs": {"audio": audio_references[0]}},
        "10": {"class_type": "TrimAudioDuration", "inputs": {
            "audio": ["9", 0], "start_index": 0.0, "duration": round(exact, 4)}},
        "11": {"class_type": "AudioEncoderEncode", "inputs": {
            "audio_encoder": ["8", 0], "audio": ["10", 0]}},
        "12": {"class_type": "LoadImage", "inputs": {"image": references[0]}},
        "13": {"class_type": "WanSoundImageToVideo", "inputs": {
            "positive": ["6", 0], "negative": ["7", 0], "vae": ["5", 0],
            "width": int(width), "height": int(height), "length": chunk_len,
            "batch_size": 1, "audio_encoder_output": ["11", 0], "ref_image": ["12", 0]}},
    })

    def ksampler(node_id: str, cond_node: str, chunk_seed: int) -> None:
        graph[node_id] = {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "seed": int(chunk_seed) % (2 ** 63),
            "steps": int(steps), "cfg": cfg_scale,
            "sampler_name": conf.get("sampler", "uni_pc"),
            "scheduler": conf.get("scheduler", "simple"),
            "positive": [cond_node, 0], "negative": [cond_node, 1],
            "latent_image": [cond_node, 2], "denoise": 1.0}}

    ksampler("14", "13", seed)
    latest = "14"
    for c in range(1, chunks):
        ext, ks, cat = str(100 + 3 * c), str(101 + 3 * c), str(102 + 3 * c)
        graph[ext] = {"class_type": "WanSoundImageToVideoExtend", "inputs": {
            "positive": ["6", 0], "negative": ["7", 0], "vae": ["5", 0],
            "length": chunk_len, "video_latent": [latest, 0],
            "audio_encoder_output": ["11", 0], "ref_image": ["12", 0]}}
        ksampler(ks, ext, seed + c)
        graph[cat] = {"class_type": "LatentConcat", "inputs": {
            "samples1": [latest, 0], "samples2": [ks, 0], "dim": "t"}}
        latest = cat

    graph.update({
        "20": {"class_type": "LatentCut", "inputs": {
            "samples": [latest, 0], "dim": "t", "index": 0, "amount": 1}},
        "21": {"class_type": "LatentConcat", "inputs": {
            "samples1": ["20", 0], "samples2": [latest, 0], "dim": "t"}},
        "22": {"class_type": "VAEDecode", "inputs": {"samples": ["21", 0], "vae": ["5", 0]}},
        # Output frame 0 would be decoded[4], the last frame of the duplicated
        # latent-0 group. Measured 2026-11-24: it is a one-frame POP (different
        # framing, mouth wide open) before the continuous clip starts at
        # decoded[5]. So frame 0 is a copy of decoded[5] and frames 1..N-1 are
        # decoded[5..N+3] -- every frame f >= 1 stays at decoded[f+4], in sync.
        "23": {"class_type": "ImageFromBatch", "inputs": {
            "image": ["22", 0], "batch_index": S2V_LEAD_TRIM + 1, "length": 1}},
        "26": {"class_type": "ImageFromBatch", "inputs": {
            "image": ["22", 0], "batch_index": S2V_LEAD_TRIM + 1,
            "length": max(1, int(frames) - 1)}},
        # Autogrow input: DOTTED keys (see build_minimax_h3_ref2v).
        "27": {"class_type": "BatchImagesNode", "inputs": {
            "images.image0": ["23", 0], "images.image1": ["26", 0]}},
        "24": {"class_type": "CreateVideo", "inputs": {
            "images": ["27", 0], "audio": ["10", 0], "fps": float(S2V_FPS)}},
        "25": {"class_type": "SaveVideo", "inputs": {
            "video": ["24", 0], "filename_prefix": "wis_video",
            "format": conf.get("format", "auto"), "codec": conf.get("codec", "auto")}},
    })
    return graph


# Opt-in 2x video upscale (added 2026-11-21, for side-by-side testing; off by default).
# ComfyUI core's H3 latent upscaler (PR 17412) resizes only the VIDEO half of the
# packed audio+video latent, so a ref2v soundtrack passes through untouched. The
# weights are community-published (LBH-123-AI/Minimax_h3_latent_Upscaler, Apache-2.0,
# the 3D-conv v1 that the core loader is built for), not MiniMax's or Comfy-Org's.
#   "latent": upscale, then decode -- what ComfyUI's node docs describe.
#   "refine": upscale, then a short second sampling pass at the new size, which the
#             upscaler's own example workflows use to put detail back. Their pass
#             starts at sigma 0.90 with a 4-step turbo LoRA; without that LoRA a
#             lower start keeps the low-res clip's motion and composition.
UPSCALE_MODEL = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
UPSCALE_REFINE_SIGMAS = "0.6, 0.45, 0.3, 0.15, 0.0"
UPSCALE_MODES = ("latent", "refine")


def apply_upscale(graph: dict, mode: str, width: int, height: int, spec: dict) -> dict:
    """Insert a 2x latent upscale between the sampler (node 11) and every decode of it."""
    if mode not in UPSCALE_MODES:
        raise ValueError(f"unknown upscale mode {mode!r}")
    conf = spec.get("comfy") or {}
    graph["30"] = {"class_type": "LatentUpscaleModelLoader", "inputs": {
        "model_name": conf.get("upscale_model", UPSCALE_MODEL)}}
    graph["31"] = {"class_type": "MiniMaxH3LatentUpscaleWithModel", "inputs": {
        "model": ["30", 0], "samples": ["11", 0],
        "width": int(width) * 2, "height": int(height) * 2}}
    final = "31"
    if mode == "refine":
        graph["32"] = {"class_type": "ManualSigmas", "inputs": {
            "sigmas": conf.get("upscale_refine_sigmas", UPSCALE_REFINE_SIGMAS)}}
        graph["33"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0],
            "sigmas": ["32", 0], "latent_image": ["31", 0]}}
        final = "33"
    rewired = 0
    for node in graph.values():
        if node["class_type"] in ("VAEDecode", "VAEDecodeAudio") \
                and node["inputs"].get("samples") == ["11", 0]:
            node["inputs"]["samples"] = [final, 0]
            rewired += 1
    if not rewired:
        raise RuntimeError("upscale: no decode reads the sampler's output; graph shape changed")
    return graph


def build_viggle_remake(spec: dict, prompt: str, width: int, height: int, steps: int,
                        guidance: float, seed: int, references: list[str],
                        length: int = 124, fps: float = 24.0,
                        video_references: list[str] | None = None,
                        pins: list[int] | None = None, **_ignored) -> dict:
    """Viggle Remake, from Viggle's own `remake_swap_api.json` / `remake_edit_api.json`
    with the int8 file in place of the bf16 base + LoRA (their COMFYUI.md: "Remove Load
    Diffusion Model and LoraLoaderBypassModelOnly ... connect its MODEL output to Viggle
    Remake Keyframe Until"). The source's frames and soundtrack both feed
    RemakeConditioning; the output keeps that soundtrack."""
    conf = spec.get("comfy") or {}
    source = (video_references or [None])[0]
    if source is None:
        raise ValueError("viggle_remake needs a source video")
    g: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"], "weight_dtype": conf.get("weight_dtype", "default")}},
        "3": {"class_type": "RemakeKeyframeUntil", "inputs": {
            "model": ["1", 0], "keyframe_until": float(conf.get("keyframe_until", 0.9))}},
        "4": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "minimax"),
            "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": conf["audio_vae"]}},
        "7": {"class_type": "LoadVideo", "inputs": {"file": source}},
        "8": {"class_type": "GetVideoComponents", "inputs": {"video": ["7", 0]}},
        "11": {"class_type": "RemakeConditioning", "inputs": {
            "clip": ["4", 0], "vae": ["5", 0], "audio_vae": ["6", 0],
            "source": ["8", 0], "audio": ["8", 1], "prompt": prompt,
            "pins": ", ".join(str(int(p)) for p in (pins or [])),
            "frames": int(length), "short_edge": min(int(width), int(height))}},
        "12": {"class_type": "RemakeNoise", "inputs": {"positive": ["11", 0], "seed": int(seed)}},
        "13": {"class_type": "BasicGuider", "inputs": {
            "model": ["3", 0], "conditioning": ["11", 0]}},
        "14": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "15": {"class_type": "ManualSigmas", "inputs": {"sigmas": conf["sigmas"]}},
        "16": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["12", 0], "guider": ["13", 0], "sampler": ["14", 0],
            "sigmas": ["15", 0], "latent_image": ["11", 1]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["5", 0]}},
        "18": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}},
        "19": {"class_type": "CreateVideo", "inputs": {
            "images": ["17", 0], "audio": ["18", 0], "fps": float(fps)}},
        "20": {"class_type": "SaveVideo", "inputs": {
            "video": ["19", 0], "filename_prefix": "wis_video", "format": "mp4",
            "codec": "h264"}},
    }
    for i, name in enumerate(list(references or [])[:4]):
        g[str(30 + i)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g["11"]["inputs"][f"ref_{i + 1}"] = [str(30 + i), 0]
    return g


def infinitetalk_chunks(length: int, chunk: int = 81, motion: int = 9) -> int:
    """How many chunks cover `length` frames: the first gives `chunk`, each next one
    `chunk - motion` new frames (it re-uses the last `motion` frames as context)."""
    return 1 + max(0, -(-(length - chunk) // (chunk - motion)))


def build_infinitetalk(spec: dict, prompt: str, width: int, height: int, steps: int,
                       guidance: float, seed: int, references: list[str],
                       length: int = 81, fps: float = 25.0,
                       audio_references: list[str] | None = None,
                       speaker_layout: str = "left_right", speaker_mode: str = "sequence",
                       **_ignored) -> dict:
    """InfiniteTalk (Wan2.1 I2V 14B + the InfiniteTalk model patch), from ComfyUI's own
    template `video_wan2_1_infinitetalk.json`, with its two-chunk example unrolled to as
    many chunks as the audio needs:

        chunk 1: WanInfiniteTalkToVideo(start_image) -> sampler -> VAEDecode = frames
        chunk k: WanInfiniteTalkToVideo(start_image, previous_frames=frames so far)
                 -> sampler -> VAEDecode -> drop its first `trim_image` frames -> append

    The node reads the audio window for chunk k from how many frames came before, so the
    whole audio is encoded once and every chunk gets the same encoder output. Two tracks
    play one after the other ("add"), so the soundtrack is track 1 then track 2. Each
    speaker is a mask: the left or right half of the picture.
    """
    conf = spec.get("comfy") or {}
    chunk = int(conf.get("chunk_frames", 81))
    motion = int(conf.get("motion_frames", 9))
    audios = list(audio_references or [])[:2]
    if not audios:
        raise ValueError("infinitetalk needs at least one audio track")
    two = len(audios) == 2
    g: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"], "weight_dtype": conf.get("weight_dtype", "default")}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": conf["lora"],
            "strength_model": float(conf.get("lora_strength", 1.0))}},
        "3": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "wan"), "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "5": {"class_type": "ModelPatchLoader", "inputs": {"name": conf["patch"]}},
        "6": {"class_type": "AudioEncoderLoader", "inputs": {
            "audio_encoder_name": conf["audio_encoder"]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "8": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", 0]}},
        "9": {"class_type": "LoadImage", "inputs": {"image": references[0]}},
        "10": {"class_type": "LoadAudio", "inputs": {"audio": audios[0]}},
        "11": {"class_type": "AudioEncoderEncode", "inputs": {
            "audio_encoder": ["6", 0], "audio": ["10", 0]}},
        "20": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "euler")}},
    }
    mode = {"mode": "single_speaker"}
    soundtrack = ["10", 0]
    if two:
        half = int(width) // 2
        g["12"] = {"class_type": "LoadAudio", "inputs": {"audio": audios[1]}}
        g["13"] = {"class_type": "AudioEncoderEncode", "inputs": {
            "audio_encoder": ["6", 0], "audio": ["12", 0]}}
        if speaker_mode == "together":
            # Both tracks on one timeline: the soundtrack is their sum, and the custom node
            # (custom_nodes/wis_infinitetalk_together.py) conditions each face on its own track.
            g["14"] = {"class_type": "AudioMerge", "inputs": {
                "audio1": ["10", 0], "audio2": ["12", 0], "merge_method": "add"}}
        else:
            g["14"] = {"class_type": "AudioConcat", "inputs": {
                "audio1": ["10", 0], "audio2": ["12", 0], "direction": "after"}}
        g["15"] = {"class_type": "SolidMask", "inputs": {
            "value": 0.0, "width": int(width), "height": int(height)}}
        g["16"] = {"class_type": "SolidMask", "inputs": {
            "value": 1.0, "width": half, "height": int(height)}}
        g["17"] = {"class_type": "MaskComposite", "inputs": {        # left half
            "destination": ["15", 0], "source": ["16", 0], "x": 0, "y": 0, "operation": "add"}}
        g["18"] = {"class_type": "MaskComposite", "inputs": {        # right half
            "destination": ["15", 0], "source": ["16", 0], "x": half, "y": 0,
            "operation": "add"}}
        first, second = (["18", 0], ["17", 0]) if speaker_layout == "right_left" \
            else (["17", 0], ["18", 0])
        mode = {"mode": "two_speakers", "mode.audio_encoder_output_2": ["13", 0],
                "mode.mask_1": first, "mode.mask_2": second}
        soundtrack = ["14", 0]
    acc = None
    for c in range(infinitetalk_chunks(int(length), chunk, motion)):
        b = 100 + c * 10
        it, sch, gd, nz, sm, dec = (str(b + i) for i in range(6))
        g[it] = {"class_type": "WanInfiniteTalkToVideoTogether" if two and speaker_mode == "together"
                 else "WanInfiniteTalkToVideo", "inputs": {
            **mode, "model": ["2", 0], "model_patch": ["5", 0], "positive": ["7", 0],
            "negative": ["8", 0], "vae": ["4", 0], "width": int(width), "height": int(height),
            "length": chunk, "audio_encoder_output_1": ["11", 0], "motion_frame_count": motion,
            "audio_scale": 1.0, "start_image": ["9", 0],
            **({"previous_frames": acc} if acc else {})}}
        g[sch] = {"class_type": "BasicScheduler", "inputs": {
            "model": [it, 0], "scheduler": conf.get("scheduler", "normal"),
            "steps": int(steps), "denoise": 1.0}}
        g[gd] = {"class_type": "CFGGuider", "inputs": {
            "model": [it, 0], "positive": [it, 1], "negative": [it, 2],
            "cfg": float(guidance or 1.0)}}
        g[nz] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) + c}}
        g[sm] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": [nz, 0], "guider": [gd, 0], "sampler": ["20", 0], "sigmas": [sch, 0],
            "latent_image": [it, 3]}}
        g[dec] = {"class_type": "VAEDecode", "inputs": {"samples": [sm, 0], "vae": ["4", 0]}}
        if acc is None:
            acc = [dec, 0]
        else:
            new, join = str(b + 6), str(b + 7)
            g[new] = {"class_type": "ImageFromBatch", "inputs": {
                "image": [dec, 0], "batch_index": [it, 4], "length": 4096}}
            g[join] = {"class_type": "ImageBatch", "inputs": {"image1": acc, "image2": [new, 0]}}
            acc = [join, 0]
    g["90"] = {"class_type": "ImageFromBatch", "inputs": {
        "image": acc, "batch_index": 0, "length": int(length)}}
    g["91"] = {"class_type": "CreateVideo", "inputs": {
        "images": ["90", 0], "audio": soundtrack, "fps": float(fps)}}
    g["92"] = {"class_type": "SaveVideo", "inputs": {
        "video": ["91", 0], "filename_prefix": "wis_video", "format": "auto", "codec": "auto"}}
    return g


def build_wan_animate2(spec: dict, prompt: str, width: int, height: int, steps: int,
                       guidance: float, seed: int, references: list[str],
                       negative_prompt: str | None = None, length: int = 121,
                       fps: float = 24.0, video_references: list[str] | None = None,
                       motion_prompt: str | None = None, **_ignored) -> dict:
    """Wan Animate 2 (distilled) motion transfer, from ComfyUI's own template
    `video_wan_animate2_distilled.json` ("Motion Transfer (Wan Animate 2 Distilled)"),
    flattened out of its subgraph:

        LoadImage(who) -> Resize(w x h, center) --+--> CLIPVisionEncode --+
        LoadVideo(moves) -> GetVideoComponents -> Resize --+-> first frame -> CLIPVisionEncode
                                                           `-> pose_video -> WanAnimate2ToVideo
        UNETLoader -> [ContextWindowsManual] -> WanAnimate2Cache -> ModelSamplingSD3 / BasicScheduler
        SamplerCustom(lcm, cfg 1) -> TrimVideoLatent -> VAEDecode -> CreateVideo -> SaveVideo

    The driving video's raw frames are the pose input. Past one 81-frame window the
    template's context windows (21 latent frames, overlap 8) carry the length.
    """
    conf = spec.get("comfy") or {}
    who = references[0]
    moves = (video_references or [None])[0]
    if moves is None:
        raise ValueError("wan_animate2 needs a driving video")
    windows = length > int(conf.get("window_frames", 81))
    resize = lambda src: {"class_type": "ResizeImageMaskNode", "inputs": {  # noqa: E731
        "input": src, "resize_type": "scale dimensions", "resize_type.width": int(width),
        "resize_type.height": int(height), "resize_type.crop": "center",
        "scale_method": "area"}}
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": conf["unet"], "weight_dtype": conf.get("weight_dtype", "default")}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": conf["clip"], "type": conf.get("clip_type", "wan"), "device": "default"}},
        "3": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": conf["clip_vision"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {
            "clip": ["2", 0], "text": negative_prompt or conf.get("negative", "")}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {
            "clip": ["2", 0],
            "text": motion_prompt or "A reference video of a person making these movements."}},
        "10": {"class_type": "LoadImage", "inputs": {"image": who}},
        "11": {"class_type": "LoadVideo", "inputs": {"file": moves}},
        "12": {"class_type": "GetVideoComponents", "inputs": {"video": ["11", 0]}},
        "13": resize(["12", 0]),
        "14": resize(["10", 0]),
        "15": {"class_type": "ImageFromBatch", "inputs": {
            "image": ["13", 0], "batch_index": 0, "length": 1}},
        "16": {"class_type": "CLIPVisionEncode", "inputs": {
            "clip_vision": ["3", 0], "image": ["14", 0], "crop": "none"}},
        "17": {"class_type": "CLIPVisionEncode", "inputs": {
            "clip_vision": ["3", 0], "image": ["15", 0], "crop": "none"}},
        "20": {"class_type": "WanAnimate2Cache", "inputs": {
            "model": ["19", 0] if windows else ["1", 0],
            "device": conf.get("cache_device", "gpu"), "dtype": conf.get("cache_dtype", "int8")}},
        "21": {"class_type": "ModelSamplingSD3", "inputs": {
            "model": ["20", 0], "shift": float(conf.get("shift", 5.0))}},
        "22": {"class_type": "BasicScheduler", "inputs": {
            "model": ["20", 0], "scheduler": conf.get("scheduler", "simple"),
            "steps": int(steps), "denoise": 1.0}},
        "23": {"class_type": "KSamplerSelect", "inputs": {
            "sampler_name": conf.get("sampler", "lcm")}},
        "24": {"class_type": "WanAnimate2ToVideo", "inputs": {
            "positive": ["5", 0], "negative": ["6", 0], "vae": ["4", 0],
            "reference_image": ["14", 0], "pose_video": ["13", 0],
            "clip_vision_output": ["16", 0], "positive_pose": ["7", 0],
            "clip_vision_output_pose": ["17", 0],
            "width": int(width), "height": int(height), "length": int(length),
            "batch_size": 1, "video_frame_offset": 0, "pose_strength": 1.0,
            "pose_start_percent": 0.0, "pose_end_percent": 1.0,
            "reference_image_strength": 1.0}},
        "25": {"class_type": "SamplerCustom", "inputs": {
            "model": ["21", 0], "add_noise": True, "noise_seed": int(seed),
            "cfg": float(guidance or 1.0), "positive": ["24", 0], "negative": ["24", 1],
            "sampler": ["23", 0], "sigmas": ["22", 0], "latent_image": ["24", 2]}},
        "26": {"class_type": "TrimVideoLatent", "inputs": {
            "samples": ["25", 0], "trim_amount": ["24", 3]}},
        "27": {"class_type": "VAEDecode", "inputs": {"samples": ["26", 0], "vae": ["4", 0]}},
        "28": {"class_type": "CreateVideo", "inputs": {"images": ["27", 0], "fps": float(fps)}},
        "29": {"class_type": "SaveVideo", "inputs": {
            "video": ["28", 0], "filename_prefix": "wis_video",
            "format": conf.get("format", "auto"), "codec": conf.get("codec", "auto")}},
    }
    if windows:
        graph["19"] = {"class_type": "ContextWindowsManual", "inputs": {
            "model": ["1", 0], "context_length": int(conf.get("context_length", 21)),
            "context_overlap": int(conf.get("context_overlap", 8)),
            "context_schedule": "standard_static", "context_stride": 1, "closed_loop": False,
            "fuse_method": "pyramid", "dim": 2, "freenoise": True,
            "cond_retain_index_list": "0", "split_conds_to_windows": False,
            "latent_retain_index_list": "", "causal_window_fix": True}}
    return graph


def build_wan22_i2v(spec: dict, prompt: str, width: int, height: int, steps: int,
                    guidance: float, seed: int, references: list[str],
                    negative_prompt: str | None = None, true_cfg: float | None = None,
                    strength: float | None = None, length: int = 81, fps: float = 16.0,
                    **_ignored) -> dict:
    """Wan2.2 I2V A14B + lightx2v 4-step Lightning LoRAs (added 2026-12-17).

    Flattened from ComfyUI's own `video_wan2_2_14B_i2v` template, its "Enable 4steps LoRA"
    path: two experts in sequence -- the high-noise one (+ its LoRA) samples steps 0..2 and
    hands over its leftover noise, the low-noise one (+ its LoRA) finishes steps 2..4 -- each
    behind ModelSamplingSD3(shift 5), cfg 1, euler/simple. WanImageToVideo conditions on the
    start picture (`references[0]`). Silent, 16 fps, 4k+1 frames. Measured on the owner's
    family test at 1280x720, 81 frames: 169 s, clean faces, steady camera.
    """
    conf = spec.get("comfy") or {}
    split = int(conf.get("split_step", 2))
    shift = float(conf.get("shift", 5.0))
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": conf["unet_high"], "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": conf["unet_low"], "weight_dtype": "default"}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": conf["lora_high"], "strength_model": 1.0}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": conf["lora_low"], "strength_model": 1.0}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": shift}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": shift}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": conf["clip"], "type": "wan", "device": "default"}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": prompt}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": negative_prompt or conf.get("negative", "")}},
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": conf["vae"]}},
        "11": {"class_type": "LoadImage", "inputs": {"image": references[0]}},
        "12": {"class_type": "WanImageToVideo", "inputs": {
            "positive": ["8", 0], "negative": ["9", 0], "vae": ["10", 0], "start_image": ["11", 0],
            "width": int(width), "height": int(height), "length": int(length), "batch_size": 1}},
        "13": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["5", 0], "add_noise": "enable", "noise_seed": int(seed), "steps": int(steps),
            "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["12", 0],
            "negative": ["12", 1], "latent_image": ["12", 2], "start_at_step": 0,
            "end_at_step": split, "return_with_leftover_noise": "enable"}},
        "14": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["6", 0], "add_noise": "disable", "noise_seed": int(seed), "steps": int(steps),
            "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["12", 0],
            "negative": ["12", 1], "latent_image": ["13", 0], "start_at_step": split,
            "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["10", 0]}},
        "16": {"class_type": "CreateVideo", "inputs": {"images": ["15", 0], "fps": float(fps)}},
        "17": {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": "wis_video",
                                                      "format": "auto", "codec": "auto"}},
    }
    return graph


BUILDERS = {"flux2": build_flux2, "flux1": build_flux1,
            "minimax_h3_i2v": build_minimax_h3_i2v,
            "minimax_h3_ref2v": build_minimax_h3_ref2v,
            "wan22_i2v": build_wan22_i2v,
            "wan_s2v": build_wan_s2v,
            "wan_animate2": build_wan_animate2,
            "infinitetalk": build_infinitetalk,
            "viggle_remake": build_viggle_remake,
            "ideogram4": build_ideogram4, "qwen_image": build_qwen_image,
            "qwen_edit": build_qwen_edit, "qwen_image21": build_qwen_image21,
            "minimax_h3_image": build_minimax_h3_image}
REQUIRED_NODES = {"flux2": FLUX2_NODES, "flux1": FLUX1_NODES,
                  "ideogram4": IDEOGRAM4_NODES, "qwen_image": QWEN_IMAGE_NODES,
                  "qwen_edit": QWEN_EDIT_NODES, "qwen_image21": QWEN21_NODES,
                  "minimax_h3_image": MINIMAX_H3_IMAGE_NODES}


def builder_for(spec: dict):
    """The graph builder a registry entry asks for, bound to its own spec."""
    conf = spec.get("comfy") or {}
    name = conf.get("graph", "flux2")
    if name not in BUILDERS:
        raise KeyError(f"no ComfyUI graph named '{name}'")
    fn = BUILDERS[name]

    def build(spec, prompt, width, height, steps, guidance, seed, references,
              negative_prompt=None, true_cfg=None, strength=None):
        return fn(spec, prompt, width, height, steps, guidance, seed, references,
                  negative_prompt=negative_prompt, true_cfg=true_cfg, strength=strength)

    return build


def required_nodes(spec: dict) -> tuple:
    conf = spec.get("comfy") or {}
    return REQUIRED_NODES.get(conf.get("graph", "flux2"), ())
