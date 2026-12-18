"""Static model catalogue (spec 5.2).

Readiness and VRAM come from the worker heartbeat; the shape and capabilities
are declared here so the API can answer /v1/models without touching the GPU.

`transparency.strategy` is reported honestly, as the contract requires: this
service is `hybrid`. A subject cutout goes through a real matting model
(BiRefNet), while emissive layers (effects/front) are generated against a black
plate and converted to straight alpha from luminance -- which is an
additive-to-alpha conversion, not a chroma key: no flat colour is keyed out and
no colour range is thresholded away.
"""
from __future__ import annotations

MODELS: dict[str, dict] = {
    "flux-2-dev": {
        "id": "flux-2-dev",
        "repo": "diffusers/FLUX.2-dev-bnb-4bit",
        "capabilities": ["text_to_image", "image_to_image", "transparent", "multi_reference"],
        # Verified against Flux2Pipeline.__call__: it accepts neither
        # `negative_prompt` nor `true_cfg_scale`. A negative prompt sent to this
        # model is silently discarded -- confirmed by byte-identical output
        # across true_cfg 2.0 and 1.0 on three seeds. Reported honestly so a
        # consumer does not rely on negative conditioning that cannot work.
        "supports_negative_prompt": False,
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
            "detail": (
                "Subject layers are matted with BiRefNet-HR including colour "
                "decontamination; emissive effects/front layers are generated on a "
                "black plate and converted to straight alpha from luminance. "
                "No chroma keying is used anywhere."
            ),
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 16, "max_pixels": 8388608},
        "native_buckets": ["1024x1024", "832x1216", "768x1360", "704x1568"],
        "defaults": {"steps": 28, "guidance": 4.0},
        # Reference latents are appended to the transformer sequence. This build
        # peaks at 21.7 GiB of 24.5 on text-to-image alone, so a reference job
        # needs the smaller budget or it OOMs.
        "reference_bucket_pixels": 1048576,
        "notes": (
            "FLUX.2-dev (32B) with a Mistral3 24B text encoder, run from the official "
            "bitsandbytes 4-bit build with sequential CPU offload so it fits a 24 GB card. "
            "Strongest prompt adherence and the only model here with native multi-reference "
            "conditioning. Generates at the aspect-matched bucket nearest 1 MP, then upscales "
            "to the exact requested size -- no centre-crop, no letterboxing."
        ),
    },
    "flux-2-klein-9b": {
        "id": "flux-2-klein-9b",
        "repo": "black-forest-labs/FLUX.2-klein-9B",
        # BFL ship klein as bf16: 18.2 GB of transformer and 16 GB of text
        # encoder. Both are CPU-resident under enable_model_cpu_offload, so a
        # load peaked at 34.9 GiB of anonymous RAM -- measured 2026-09-04,
        # *worse* than flux-2-dev, whose repo is already 4-bit, and enough to
        # push a 62 GB box into swap while it also holds ~30 GB of page cache
        # for the same weights.
        #
        # scripts/build_quantized.py re-quantizes those two components to
        # bitsandbytes nf4 (5.11 GB + 6.40 GB) and writes them here as an
        # ordinary diffusers tree. At 11.7 GB the whole pipeline fits the 24 GB
        # card outright, so it needs no offload at all -- which is why it is
        # also ~10x faster: measured, load 45s -> 10s and a 4-step 704x1568
        # generate 35s -> 3.3s.
        #
        # The loader falls back to the bf16 `repo` above if this tree is
        # missing, so a box that has not built it still works, just slowly.
        "quantized_dir": "quantized/flux-2-klein-9b-bnb-4bit",
        "placement": "cuda",
        "capabilities": ["text_to_image", "image_to_image", "transparent", "multi_reference"],
        # Same FLUX.2 family as the 32B: no negative prompt, no true CFG.
        "supports_negative_prompt": False,
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 16, "max_pixels": 8388608},
        "native_buckets": ["1024x1024", "832x1216", "768x1360", "704x1568"],
        # Step-distilled: 4 steps, guidance 1.0. Asking for 28 steps here is
        # wasted work, not extra quality.
        "defaults": {"steps": 4, "guidance": 1.0},
        "notes": (
            "FLUX.2 [klein], 9B, step-distilled to 4 steps with an 8B Qwen3 text embedder "
            "instead of the 24B Mistral3 the 32B build uses. Served from a locally built "
            "nf4 quantization (11.7 GB), which holds the 24 GB card outright and so needs "
            "no CPU offload at all -- that, plus the 4-step distillation, is what makes it "
            "fast. Unifies text-to-image and multi-reference editing in one model."
        ),
    },
    # The same model as flux-2-klein-9b, generated on the local ComfyUI instead
    # of in-process diffusers. Kept as its own id rather than a flag on the
    # entry above so the two are directly comparable and a backend outage can
    # never take down the model production actually depends on.
    #
    # What this buys: ComfyUI loads the bf16 checkpoint at fp8_e4m3fn (native on
    # this card), streams weights from mmap'd files and manages its own offload,
    # so it does not reproduce the diffusers behaviour of holding every
    # component in host RAM at once. It also reads ComfyUI's ~445 GB model
    # library, including the scaled-fp8 and GGUF formats diffusers cannot load.
    "flux-2-klein-9b-comfy": {
        "id": "flux-2-klein-9b-comfy",
        "engine": "comfy",
        # Unused by the ComfyUI path -- the weights are named in `comfy` below --
        # but kept so anything walking the registry has a provenance string.
        "repo": "black-forest-labs/FLUX.2-klein-9B",
        "capabilities": ["text_to_image", "image_to_image", "transparent", "multi_reference"],
        "supports_negative_prompt": False,
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 16, "max_pixels": 8388608},
        "native_buckets": ["1024x1024", "832x1216", "768x1360", "704x1568"],
        "defaults": {"steps": 4, "guidance": 1.0},
        "comfy": {
            "graph": "flux2",
            # Paths are relative to ComfyUI's own model folders, not WIS_MODEL_DIR.
            "unet": "flux-2-klein-9b.safetensors",
            # The checkpoint is bf16 (18.2 GB). fp8_e4m3fn halves it in VRAM at
            # load time and is native on Ada; fp4 would not be.
            "weight_dtype": "fp8_e4m3fn",
            "clip": "qwen_3_8b_fp8mixed.safetensors",
            "clip_type": "flux2",
            "vae": "FLUX/flux2-vae.safetensors",
            "sampler": "euler",
        },
        "notes": (
            "FLUX.2 [klein] 9B run on the local ComfyUI. Same weights and same 4-step "
            "distillation as flux-2-klein-9b, loaded at fp8_e4m3fn, with ComfyUI owning "
            "model placement instead of diffusers. Multi-reference conditioning is applied "
            "as chained ReferenceLatent links, and the FLUX.2 sigma schedule is derived "
            "from the requested size rather than fixed."
        ),
    },
    "minimax-h3-i2v": {
        "id": "minimax-h3-i2v",
        "engine": "comfy",
        "repo": "MiniMax/MiniMax-H3",
        # Video, not image. Declared as its own capability so a consumer can
        # discover it from /v1/models by capability rather than by parsing an id.
        "capabilities": ["image_to_video", "text_to_video"],
        "media": "video",
        # The node emits `positive` conditioning only; the negative side is a
        # ConditioningZeroOut of it, so a caller's negative prompt does nothing.
        "supports_negative_prompt": False,
        "transparency": {"supported": False, "strategy": "none"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
        # Portrait first: this service exists to make phone wallpapers, so an
        # omitted width/height must default to a mobile canvas. Landscape
        # sat first here and would have made the default a sideways clip.
        # 0.4 megapixels, matching the operator's working workflow's
        # ResolutionSelector. Portrait first: this service makes phone
        # wallpapers. The first run asked for 768x1344 (1.03 MP) and cost 128 s
        # per sampling step; pixels are the dominant term.
        "native_buckets": ["480x864", "864x480", "640x640"],
        # `length` is FRAMES at 24 fps and snaps up to the model's 17k+5 grid,
        # so 124 (17*7+5) is about 5 s. The produced length is reported back
        # rather than the requested one -- a loop must land on a real frame.
        # `guidance` is accepted and ignored: BasicGuider does not take a cfg.
        "defaults": {"steps": 20, "guidance": 1.0, "length": 124, "fps": 24.0},
        "max_length_frames": 293,
        "comfy": {
            "graph": "minimax_h3_i2v",
            # The first-last-frame checkpoint: it is the one that pairs with
            # MiniMaxH3ImageToVideo's first_frame/last_frame inputs. The ref2va
            # weights are for MiniMaxH3ReferenceToVideo, which needs an audio VAE.
            "unet": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
            "weight_dtype": "default",
            "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "clip_type": "minimax",
            "vae": "minimax_h3_video_vae_fp16.safetensors",
            # res_multistep + BasicGuider: one forward pass per step. The first
            # version used euler under a KSampler with cfg, which is two.
            "sampler": "res_multistep",
            "scheduler": "simple",
            "shift_video": 12.0,
            "shift_audio": 3.0,
            "format": "auto",
            "codec": "auto",
        },
        "notes": (
            "MiniMax H3 image-to-video (20.9 GB fl2va checkpoint) on the local ComfyUI. "
            "Takes the caller's image as the first frame and animates from it, and an "
            "optional `last_image` as the closing frame -- MiniMaxH3ImageToVideo has both "
            "`first_frame` and `last_frame` slots and only the first was wired until "
            "2026-09-26. Silent audio: the fl2va checkpoint emits a video-only latent, "
            "which is what a live wallpaper wants. For references or sound, use "
            "'minimax-h3-ref2v'."
        ),
    },
    "minimax-h3-ref2v": {
        "id": "minimax-h3-ref2v",
        "engine": "comfy",
        "repo": "MiniMax/MiniMax-H3",
        # The OTHER MiniMax H3 checkpoint. Same family as minimax-h3-i2v and a
        # genuinely different capability, so it is its own id rather than a flag
        # on that one: ref2va conditions on up to nine reference images, three
        # reference videos and three audio clips, and decodes a joint
        # audio+video latent -- the clip comes back WITH a stereo soundtrack.
        #
        # This entry exists because the i2v note above used to say the reference
        # node "requires an audio VAE", which read as "and we do not have one".
        # Measured 2026-09-26: `minimax_h3_audio_vae_fp32.safetensors` (605 MB)
        # and `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (19.5 GB) are
        # both on disk, and MiniMaxH3ReferenceToVideo is a CORE node -- it
        # survives `--disable-all-custom-nodes`, which is the thing that usually
        # rules a node out on this box. Nothing was missing; nothing was wired.
        "capabilities": ["reference_to_video", "text_to_video", "multi_reference",
                         "audio_reference", "native_audio"],
        "media": "video",
        # BasicGuider again: one forward pass per step, no CFG, so a negative
        # prompt has nowhere to go. Same as the i2v entry and for the same reason.
        "supports_negative_prompt": False,
        "transparency": {"supported": False, "strategy": "none"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
        # The official template runs 1344x768 (0.98 MP). That is NOT what this
        # card does: the i2v entry measured `VRAM grow failed` at 1.03 MP on a
        # 24 GB card, and ref2va is the same weight class (19.5 GB int8) with
        # reference tokens riding through every step on top. The operator's own
        # two working ref2va workflows on this machine both drive the
        # ResolutionSelector at 0.4 MP, so that is what is native here.
        "native_buckets": ["480x864", "864x480", "640x640"],
        "defaults": {"steps": 20, "guidance": 1.0, "length": 124, "fps": 24.0},
        # The node accepts up to 3600 frames; its own tooltip says the trained
        # range is ~124-362, and MiniMax documents ~15 s. 362 is 5+17*21, the
        # last value on the frame grid inside that range. Past it the model is
        # extrapolating, which is a different thing from being allowed to.
        "max_length_frames": 362,
        # Real ceilings, enforced rather than advertised. The Autogrow templates
        # in MiniMaxH3ReferenceToVideo are `max=9` for ref_image_, `max=3` for
        # ref_video_ and `max=3` for ref_audio_; a tenth image has no slot to go
        # in, so the builder would drop it and the caller would never know.
        "max_reference_images": 9,
        "max_reference_videos": 3,
        "max_reference_audios": 3,
        "comfy": {
            "graph": "minimax_h3_ref2v",
            "unet": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "clip_type": "minimax",
            "vae": "minimax_h3_video_vae_fp16.safetensors",
            "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
            # res_multistep + simple + 20 steps: the operator's two working
            # ref2va workflows on this box, not the template's defaults. The
            # template's own note prefers `beta`/`normal` for reference-heavy
            # prompts; that is untested here, and the i2v builder's history --
            # a guessed graph that ran 5x too slow -- is the argument for
            # shipping the configuration that is known to run on this card.
            "sampler": "res_multistep",
            "scheduler": "simple",
            # 'match' scales each reference down to the generation's pixel area.
            # 'max' keeps a 2048 px short edge for stronger identity and, per
            # the node's own tooltip, can be several times slower because the
            # reference tokens ride through every sampling step.
            "ref_image_size": "match",
            "format": "auto",
            "codec": "auto",
            "bit_depth": 8,
        },
        "notes": (
            "MiniMax H3 reference-to-video (19.5 GB ref2va checkpoint) on the local "
            "ComfyUI. Up to 9 reference images, 3 reference audio clips, and a joint "
            "audio+video latent -- the MP4 comes back with a native stereo soundtrack "
            "rather than silence. References are addressed positionally from the prompt "
            "as <Picture 1>..<Picture 9> and <Audio 1>..<Audio 3>, numbered in the order "
            "they were sent; the model is documented as sensitive to whether the prompt "
            "actually names them, so a reference sent without a tag is weaker than one "
            "the prompt refers to. Loading it evicts the i2v checkpoint and vice versa: "
            "they are 19.5 and 19.5 GB on a 24 GB card, so only one is ever resident."
        ),
    },
    "wan2.2-s2v": {
        "id": "wan2.2-s2v",
        "engine": "comfy",
        "repo": "Wan-AI/Wan2.2-S2V-14B",
        # Speech-to-video: ONE picture of a person + ONE audio clip -> a clip of
        # that person speaking/singing it, lip-synced, with the driving audio
        # muxed in as the soundtrack. Deliberately NOT `multi_reference` or
        # `image_to_image`: `registry.accepts_references` keys off those, and the
        # route would then route `image` down the ref2v branch and refuse it.
        "capabilities": ["speech_to_video", "audio_driven", "image_to_video"],
        "media": "video",
        # A real CFG negative exists in the graph, but the default 4-step
        # lightx2v setting runs at cfg 1.0, where ComfyUI skips the negative
        # pass entirely. The route says so when a negative is sent.
        "supports_negative_prompt": True,
        "transparency": {"supported": False, "strategy": "none"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
        # Same 0.4 MP buckets as the MiniMax entries. 640x640 is the area the
        # official template and the operator's own WAN2.2_S2V workflow run at.
        "native_buckets": ["480x864", "864x480", "640x640"],
        # 4 steps / cfg 1 / uni_pc / simple / shift 8 / chunk 77: the operator's
        # WAN2.2_S2V.json (ComfyUI's 4-step lightning variant of the template).
        "defaults": {"steps": 4, "guidance": 1.0, "fps": 16.0},
        # The model is trained at 16 fps and its audio features are bucketed at
        # 16 fps inside WanSoundImageToVideo; any other output rate breaks sync.
        "fixed_fps": 16.0,
        # Exactly one driving clip, and a picture -- both required.
        "requires_image": True,
        "requires_audio": True,
        "max_reference_audios": 1,
        # Measured on this card, see the spec 8b S2V section.
        "max_seconds": 30.0,
        "limits": {
            "max_seconds": 30.0,
            "fps": 16,
            "reference_audio": "exactly 1 (WAV/MP3/FLAC/OGG/M4A)",
            "image": "required (the person; also the first look)",
            "seconds_default": "the audio's length",
            "native_buckets": ["480x864", "864x480", "640x640"],
        },
        "comfy": {
            "graph": "wan_s2v",
            "unet": "wan2.2_s2v_14B_fp8_scaled.safetensors",
            "weight_dtype": "default",
            "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "clip_type": "wan",
            "vae": "wan_2.1_vae.safetensors",
            "audio_encoder": "wav2vec2_large_english_fp16.safetensors",
            # The template's LoRA is wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise;
            # this box has the Wan2.1 I2V lightx2v cfg-step-distill LoRA, which is
            # the same 4-step/cfg-1 distillation for the same 14B architecture.
            "lora": "Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors",
            "lora_strength": 1.0,
            "shift": 8.0,
            "sampler": "uni_pc",
            "scheduler": "simple",
            # Frames per generated chunk. 77 is the official S2V default ("needs at
            # least 73 frames; higher may OOM"). Each chunk consumes 80 audio frames
            # (5.0 s at 16 fps); later chunks are WanSoundImageToVideoExtend.
            "chunk_length": 77,
            "negative": (
                "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
                "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
                "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
            ),
            "format": "auto",
            "codec": "auto",
        },
        "notes": (
            "Wan2.2-S2V-14B (fp8_scaled) on the local ComfyUI: one picture of a person "
            "(`image`) plus exactly one speech or singing clip (`reference_audio`) make a "
            "lip-synced clip of that person, and the MP4's soundtrack IS the driving audio, "
            "trimmed to the clip's length. 16 fps. Generated in 5 s chunks (77 frames each, "
            "extended with WanSoundImageToVideoExtend), so time grows linearly with length. "
            "`seconds` defaults to the audio's length. 4-step lightx2v distillation, cfg 1."
        ),
    },
    "viggle-remake-swap": {
        "id": "viggle-remake-swap",
        "engine": "comfy",
        "repo": "Viggle/Viggle-Remake",
        # Video-to-video (added 2026-11-24): recast the people in a video -- one or several -- as the characters in the painted frames.
        # The source video (`reference_videos[0]`, 24 fps, at least the clip's
        # length) keeps its motion, camera, timing and SOUNDTRACK; 1-4 painted frames
        # (`reference_images`, <Picture N>) -- frames of the source redrawn with the
        # change -- decide the look; `pins` (one source frame per picture) makes them
        # keyframes. The prompt is MiniMax-H3's six-section prompt, used verbatim.
        "capabilities": ["video_to_video", "multi_reference"],
        "media": "video",
        "supports_negative_prompt": False,
        "transparency": {"supported": False, "strategy": "none"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
        # The node's own canvas: short edge 480 -> 832x480 or 480x832.
        "native_buckets": ["832x480", "480x832"],
        "defaults": {"steps": 6, "guidance": 1.0, "length": 124, "fps": 24.0},
        "min_length_frames": 90,
        "max_length_frames": 345,
        "max_reference_images": 4,
        "max_reference_videos": 1,
        "requires_source_video": True,
        "limits": {"frames": "17n+5, 90-345 (3.75-14.4 s at 24 fps)",
                   "reference_videos": "exactly 1: the source, 24 fps",
                   "reference_images": "1-4 painted frames", "pins": "optional, one per picture"},
        "comfy": {
            # Viggle's own remake_swap_api.json with its int8 file (the LoRA already
            # merged in; COMFYUI.md: "at 832x480 on 16 GB or more, start with int8"),
            # and the nvfp4 text encoder (measured as good as bf16 there).
            "graph": "viggle_remake",
            "unet": "viggle_remake_swap_pruned_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "clip_type": "minimax",
            "vae": "minimax_h3_video_vae_fp16.safetensors",
            "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
            "sigmas": "1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0",
            "keyframe_until": 0.9,
        },
        "notes": "Viggle Remake (swap) on the local ComfyUI. Needs ComfyUI-Viggle-Remake "
                 "(whitelisted custom node).",
    },
    "viggle-remake-edit": {
        "id": "viggle-remake-edit",
        "engine": "comfy",
        "repo": "Viggle/Viggle-Remake",
        # Video-to-video (added 2026-11-24): change a video's look -- outfits, objects, weather, light, setting or style.
        # The source video (`reference_videos[0]`, 24 fps, at least the clip's
        # length) keeps its motion, camera, timing and SOUNDTRACK; 1-4 painted frames
        # (`reference_images`, <Picture N>) -- frames of the source redrawn with the
        # change -- decide the look; `pins` (one source frame per picture) makes them
        # keyframes. The prompt is MiniMax-H3's six-section prompt, used verbatim.
        "capabilities": ["video_to_video", "multi_reference"],
        "media": "video",
        "supports_negative_prompt": False,
        "transparency": {"supported": False, "strategy": "none"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
        # The node's own canvas: short edge 480 -> 832x480 or 480x832.
        "native_buckets": ["832x480", "480x832"],
        "defaults": {"steps": 6, "guidance": 1.0, "length": 124, "fps": 24.0},
        "min_length_frames": 90,
        "max_length_frames": 345,
        "max_reference_images": 4,
        "max_reference_videos": 1,
        "requires_source_video": True,
        "limits": {"frames": "17n+5, 90-345 (3.75-14.4 s at 24 fps)",
                   "reference_videos": "exactly 1: the source, 24 fps",
                   "reference_images": "1-4 painted frames", "pins": "optional, one per picture"},
        "comfy": {
            # Viggle's own remake_edit_api.json with its int8 file (the LoRA already
            # merged in; COMFYUI.md: "at 832x480 on 16 GB or more, start with int8"),
            # and the nvfp4 text encoder (measured as good as bf16 there).
            "graph": "viggle_remake",
            "unet": "viggle_remake_edit_pruned_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "clip_type": "minimax",
            "vae": "minimax_h3_video_vae_fp16.safetensors",
            "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
            "sigmas": "1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0",
            "keyframe_until": 0.9,
        },
        "notes": "Viggle Remake (edit) on the local ComfyUI. Needs ComfyUI-Viggle-Remake "
                 "(whitelisted custom node).",
    },
    "infinitetalk": {
        "id": "infinitetalk",
        "engine": "comfy",
        "repo": "MeiGen-AI/InfiniteTalk",
        # Audio-driven talking/singing (added 2026-11-24): ONE picture + ONE or TWO voice
        # tracks. One track: that person talks or sings for as long as the audio (it
        # streams in chunks, so far past wan2.2-s2v's 30 s). Two tracks: two people in
        # the picture talk -- track 1 first, then track 2 (ComfyUI's "add" mode), each
        # placed by a mask (left/right half of the picture by default).
        "capabilities": ["speech_to_video", "audio_driven", "image_to_video", "two_speakers"],
        "media": "video",
        "supports_negative_prompt": False,
        "transparency": {"supported": False, "strategy": "none"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
        "native_buckets": ["480x864", "864x480", "640x640"],
        "defaults": {"steps": 6, "guidance": 1.0, "fps": 25.0},
        "fixed_fps": 25.0,             # audio features are interpolated 50 -> 25 fps
        "requires_image": True,
        "requires_audio": True,
        "max_reference_audios": 2,
        # 60 s: every decoded frame is held in RAM until the end (~5 MB each at
        # 480x864), and the ComfyUI container has 48 GB.
        "max_seconds": 60.0,
        "limits": {"max_seconds": 60.0, "fps": 25,
                   "reference_audio": "1 (one person) or 2 (two people: track 1, then track 2)",
                   "image": "required (the person, or both people: speaker 1 left, 2 right)",
                   "speaker_layout": "left_right (default) or right_left"},
        "comfy": {
            # ComfyUI's own video_wan2_1_infinitetalk.json: Wan2.1 I2V 14B 480p fp8 +
            # the InfiniteTalk model patch + lightx2v, euler/normal 6 steps cfg 1, 81-frame
            # chunks each continuing from the last 9 frames of the one before.
            "graph": "infinitetalk",
            "unet": "I2V/Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors",
            "weight_dtype": "default",
            "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "clip_type": "wan",
            "vae": "wan_2.1_vae.safetensors",
            "patch": "wan2.1_infiniteTalk_multi_fp16.safetensors",
            "audio_encoder": "wav2vec2-chinese-base_fp16.safetensors",
            "lora": "Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors",
            "lora_strength": 1.0,
            "sampler": "euler", "scheduler": "normal",
            "chunk_frames": 81, "motion_frames": 9,
        },
        "notes": ("InfiniteTalk on the local ComfyUI: `image` + 1 or 2 `reference_audio` "
                  "tracks; the soundtrack is the audio. 25 fps; length from the audio."),
    },
    "wan-animate-2": {
        "id": "wan-animate-2",
        "engine": "comfy",
        "repo": "Comfy-Org/Wan-Animate-2",
        # Motion transfer (added 2026-11-24): ONE picture of who performs (`image`) plus
        # ONE driving video (`reference_videos[0]`) -> that character making the
        # video's movements, frame for frame. The driving video's RAW frames are the
        # pose input (no pose-detection step). Not `multi_reference`: `image` is the
        # character, not a <Picture N> reference.
        "capabilities": ["motion_transfer", "image_to_video"],
        "media": "video",
        "supports_negative_prompt": True,
        "transparency": {"supported": False, "strategy": "none"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
        "native_buckets": ["480x864", "864x480", "640x640"],
        "defaults": {"steps": 10, "guidance": 1.0, "fps": 24.0},
        "requires_image": True,
        "requires_motion_video": True,
        "max_reference_videos": 1,
        "max_length_frames": 361,          # 15 s at 24 fps, on the model's 4k+1 grid
        "limits": {"max_seconds": 15.0, "image": "required (who performs)",
                   "reference_videos": "exactly 1 (the movements to copy; mp4/mov/webm)"},
        "comfy": {
            # ComfyUI's own "Motion Transfer (Wan Animate 2 Distilled)" template
            # (video_wan_animate2_distilled.json): lcm, simple, 10 steps, shift 5,
            # cfg 1, WanAnimate2Cache gpu/int8, context windows 21/8 past 81 frames.
            "graph": "wan_animate2",
            "unet": "wan_animate_2_distill_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "clip_type": "wan",
            "clip_vision": "clip_vision_h.safetensors",
            "vae": "wan_2.1_vae.safetensors",
            "sampler": "lcm", "scheduler": "simple", "shift": 5.0,
            # cpu, not the template's gpu: on this 24 GB card the cache plus the 16.7 GB model
            # OOMed in SamplerCustom at 864x480x121 (2026-11-24). The node's own tooltip:
            # "cpu (RAM) is the safe choice".
            "cache_device": "cpu", "cache_dtype": "int8",
            "window_frames": 81, "context_length": 21, "context_overlap": 8,
            "negative": "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
        },
        "notes": ("Wan Animate 2 (distilled, int8) on the local ComfyUI: `image` is who "
                  "performs; `reference_videos[0]` is the movement to copy, followed frame "
                  "for frame. Silent output. `motion_prompt` optionally describes the "
                  "driving video."),
    },
    "qwen-image-edit-2511": {
        "id": "qwen-image-edit-2511",
        "engine": "comfy",
        "repo": "Qwen/Qwen-Image-Edit-2511",
        # The reason this model is here: it conditions on reference images, which
        # is what the wallpaper foreground layer needs and what qwen-image-2512
        # cannot do.
        "capabilities": ["text_to_image", "image_to_image", "multi_reference", "transparent"],
        "supports_negative_prompt": True,
        # TextEncodeQwenImageEditPlus takes image1/image2/image3 and no more, so
        # this is a real ceiling rather than a policy. The builder truncates and
        # the service reports the drop rather than pretending all of them landed.
        "max_reference_images": 3,
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 16, "max_pixels": 8388608},
        "native_buckets": ["1328x1328", "928x1664", "1104x1472", "1056x1584"],
        # The template's own full-quality settings. The 4-step Lightning LoRA is
        # in the library if this proves too slow to be practical.
        "defaults": {"steps": 40, "guidance": 3.0},
        "comfy": {
            "graph": "qwen_edit",
            "unet": "qwen_image_edit_2511_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "clip_type": "qwen_image",
            "vae": "Qwen_Image-VAE.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
            "shift": 3.1,
        },
        "notes": (
            "Qwen-Image-Edit 2511 (int8_convrot, 20.5 GB) on the local ComfyUI. Unlike "
            "ComfyUI's editing template this samples from an EMPTY latent at the requested "
            "canvas size, so the references condition identity without constraining the "
            "output to the reference's size or composition -- which is what a wallpaper "
            "foreground layer needs."
        ),
    },
    "qwen-image-2512": {
        "id": "qwen-image-2512",
        "engine": "comfy",
        "repo": "Qwen/Qwen-Image-2512",
        # Text-to-image only. Editing is a separate checkpoint
        # (qwen_image_edit_2511), so no reference capability is advertised and
        # submission refuses a reference job outright -- see
        # registry.accepts_references.
        "capabilities": ["text_to_image", "transparent"],
        # The one model here that is NOT guidance-distilled: `guidance` is a real
        # CFG scale and the negative prompt costs a genuine second forward pass
        # and actually changes the picture.
        "supports_negative_prompt": True,
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 16, "max_pixels": 8388608},
        # From the template's own note. The tall wallpaper bucket is outside this
        # list and works anyway -- verified at 704x1568, unlike ideogram-4.
        "native_buckets": ["1328x1328", "928x1664", "1104x1472", "1056x1584"],
        # The template ships 50 steps at cfg 4. That is ~2 min on this card for a
        # 20B transformer that does not fit alongside its encoder; 20 steps
        # measured 50s at the tall bucket and is the service default. A caller
        # wanting the published settings can ask for steps: 50.
        "defaults": {"steps": 20, "guidance": 4.0},
        "comfy": {
            "graph": "qwen_image",
            "unet": "qwen_image_2512_fp8_e4m3fn.safetensors",
            "weight_dtype": "default",
            "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "clip_type": "qwen_image",
            # Local filename differs from the template's `qwen_image_vae`.
            "vae": "Qwen_Image-VAE.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
            # Overrides the model's declared 1.15; 3.1 is what the template uses.
            "shift": 3.1,
        },
        "notes": (
            "Qwen-Image 2512 (20B) on the local ComfyUI. Everything it needs was already "
            "in the shared library. Weights (20.4 GB) plus the Qwen2.5-VL-7B encoder "
            "(9.4 GB) exceed the 24 GB card, so ComfyUI stages them; it is slower than "
            "klein but draws the 1:2.23 wallpaper aspect correctly, and it is the only "
            "model here where a negative prompt is honoured."
        ),
    },
    # Qwen-Image-2.1 (added 2026-11-22 on request): ONE 7B checkpoint that both
    # generates and edits, up to 10 references in a pass. Weights hard-linked from
    # ~/img-bakeoff (Comfy-Org/Qwen-Image-2.1), measured there on this card.
    # LICENSE: the Qwen research licence -- check it before any commercial use.
    "qwen-image-2.1": {
        "id": "qwen-image-2.1",
        "engine": "comfy",
        "repo": "Comfy-Org/Qwen-Image-2.1",
        "capabilities": ["text_to_image", "image_to_image", "multi_reference", "transparent"],
        # Real CFG (4.0): the negative prompt is a genuine second branch.
        "supports_negative_prompt": True,
        "max_reference_images": 10,
        "transparency": {"supported": True, "strategy": "hybrid", "matting_model": "birefnet-hr"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 4194304},
        "native_buckets": ["1344x1344", "928x1664", "1088x1472", "1056x1600", "1664x928"],
        # Bake-off: 25 steps at CFG 4, ~46 s per ~1 MP picture, 52-59 s with references.
        "defaults": {"steps": 25, "guidance": 4.0},
        "comfy": {
            "graph": "qwen_image21",
            "unet": "qwen_image_2.1_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "qwen3vl_8b_int8_convrot.safetensors",
            "clip_type": "qwen_image",
            "vae": "qwen_image_2.1_vae_bf16.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
        },
        "notes": (
            "Qwen-Image-2.1 base (7B, int8_convrot) on the local ComfyUI: text-to-image and "
            "editing from up to 10 references in one checkpoint, negative prompt honoured. "
            "~46 s per picture; use qwen-image-2.1-turbo for ~9 s."
        ),
    },
    "qwen-image-2.1-turbo": {
        "id": "qwen-image-2.1-turbo",
        "engine": "comfy",
        "repo": "Comfy-Org/Qwen-Image-2.1",
        "capabilities": ["text_to_image", "image_to_image", "multi_reference", "transparent"],
        # 8 fixed sigmas at CFG 1: there is no negative branch to steer.
        "supports_negative_prompt": False,
        "max_reference_images": 10,
        "transparency": {"supported": True, "strategy": "hybrid", "matting_model": "birefnet-hr"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 4194304},
        "native_buckets": ["1344x1344", "928x1664", "1088x1472", "1056x1600", "1664x928"],
        "defaults": {"steps": 8, "guidance": 1.0},
        "comfy": {
            "graph": "qwen_image21",
            "unet": "qwen_image_2.1_turbo_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "qwen3vl_8b_int8_convrot.safetensors",
            "clip_type": "qwen_image",
            "vae": "qwen_image_2.1_vae_bf16.safetensors",
            "sampler": "euler",
            "sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0",
        },
        "notes": (
            "Qwen-Image-2.1 turbo (distilled, 8 steps, CFG 1): the same generate-and-edit "
            "model at ~9 s per picture (11-14 s with references). steps and guidance are "
            "fixed by its schedule; no negative prompt."
        ),
    },
    # MiniMax H3-Image (added 2026-12-05 on request: "replace flux.2 with h3-image" in the
    # studio). A 33.1B DiT distilled to 6 steps at CFG 1, tuned for 2048x2048 of area; text-to-
    # image, editing and up to 16 reference pictures (<Picture n>) in one checkpoint. The text
    # encoder is the SAME Qwen3-VL-32B nvfp4 file the H3 video models use. Measured on this card
    # (~/h3image-eval): 13-15 s at 1024^2, 15-16 s at 2048^2, ~18 s with a reference; ComfyUI
    # swaps encoder and DiT, so it takes the whole card while it runs.
    # LICENSE: MiniMax-H3-Image Community Licence -- hosting it for third parties or >$1M
    # revenue needs MiniMax's written authorisation.
    "minimax-h3-image": {
        "id": "minimax-h3-image",
        "engine": "comfy",
        "repo": "Comfy-Org/MiniMax-H3-Image",
        "capabilities": ["text_to_image", "image_to_image", "multi_reference", "transparent"],
        "supports_negative_prompt": False,
        "max_reference_images": 16,
        "transparency": {"supported": True, "strategy": "hybrid", "matting_model": "birefnet-hr"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 16777216},
        "native_buckets": ["2048x2048", "1536x2720", "2720x1536", "1792x2336", "2336x1792"],
        "defaults": {"steps": 6, "guidance": 1.0},
        "comfy": {
            "graph": "minimax_h3_image",
            "unet": "minimax_h3_image_pruned_int8_convrot.safetensors",
            "weight_dtype": "default",
            "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "clip_type": "minimax",
            "vae": "minimax_h3_image_vae_fp16.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
        },
        "notes": (
            "MiniMax H3-Image (33B, int8_convrot, 6 steps) on the local ComfyUI: text-to-image, "
            "editing and up to 16 references (<Picture 1>...) in one checkpoint; strongest "
            "character identity from a reference. ~13-16 s per picture up to 2048x2048."
        ),
    },
    # Nemotron-Labs-Image-30B-A3B (added 2026-12-05: the studio's "fallback to Nemotron for busy
    # scenes"). An autoregressive MoE that writes visual tokens (llama.cpp, the `nemotron`
    # service) decoded to pixels by the worker (worker/nemotron.py). Best adherence on crowded,
    # multi-subject scenes measured here; text only -- no references, no negative prompt.
    # ~30 s at 1024x1024 (IQ4_NL, 147 tok/s). LICENCE: NVIDIA non-commercial research/evaluation.
    "nemotron-image": {
        "id": "nemotron-image",
        "engine": "nemotron",
        "repo": "nvidia/Nemotron-Labs-Image-30B-A3B (GGUF: shefowl, IQ4_NL)",
        "capabilities": ["text_to_image", "transparent"],
        "supports_negative_prompt": False,
        "max_reference_images": 0,
        "transparency": {"supported": True, "strategy": "hybrid", "matting_model": "birefnet-hr"},
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 16, "max_pixels": 1474560},
        "native_buckets": ["1024x1024", "1184x880", "880x1184", "1248x832", "832x1248"],
        "defaults": {"steps": 1, "guidance": 1.0},
        "notes": (
            "NVIDIA Nemotron-Labs-Image (30B MoE, 3B active) via llama.cpp: the strongest prompt "
            "adherence on crowded, multi-subject scenes; text-to-image only, ~30 s per picture."
        ),
    },
    "ideogram-4": {
        "id": "ideogram-4",
        "engine": "comfy",
        "repo": "Comfy-Org/Ideogram-4",
        # No reference conditioning in this build, so no `multi_reference` and no
        # `image_to_image`: a reference sent to this model is reported unhonoured
        # rather than quietly reinterpreted as an init image.
        "capabilities": ["text_to_image", "transparent"],
        # ModelType.FLOW with a BasicGuider: there is no negative branch unless
        # the separate `unconditional` checkpoint is loaded for CFG.
        "supports_negative_prompt": False,
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 16, "max_pixels": 8388608},
        "native_buckets": ["1024x1024", "832x1216", "768x1360", "704x1568"],
        # The scheduler node's own default is 20 steps; this is not a distilled
        # model, so 4 would not work the way it does for klein.
        "defaults": {"steps": 20, "guidance": 1.0},
        "comfy": {
            "graph": "ideogram4",
            "unet": "ideogram4_fp8_scaled.safetensors",
            # Deliberately NOT fp8_e4m3fn: this checkpoint is already fp8-scaled
            # and ComfyUI reads its scales natively. Re-casting would discard them.
            "weight_dtype": "default",
            "clip": "qwen3vl_8b_fp8_scaled.safetensors",
            "clip_type": "ideogram4",
            # Shared with FLUX.2 -- Ideogram 4 uses the same latent format.
            "vae": "FLUX/flux2-vae.safetensors",
            "sampler": "euler",
            "mu": 0.0,
            "std": 1.75,
        },
        # MEASURED ASPECT LIMIT, and the reason this model is not in production.
        # Beyond roughly 1:1.5 the weights stop generating and return a flat grey
        # plate reading "Image blocked by safety filter". Verified 2026-09-04 at
        # equal pixel counts, so it is the aspect and not the area: 1024x1024
        # (1:1.00) and 832x1216 (1:1.46) return real images; 768x1360 (1:1.77)
        # and 704x1568 (1:2.23) return the placeholder. Identical output at
        # mu = 0.0, +1.0 and -1.0, so it is the model, not the schedule. The
        # product canvas is 1344x2992 = 1:2.23, which is squarely inside the
        # blocked range.
        "max_aspect_ratio": 1.5,
        "notes": (
            "Ideogram 4 run locally on the shared ComfyUI (Comfy-Org repack, fp8-scaled: "
            "9.3 GB transformer + 10.6 GB Qwen3-VL 8B text encoder, so it is card-resident "
            "on 24 GB where FLUX.2-dev is not). LICENCE: the weights are published under "
            "the ideogram-non-commercial-model-agreement -- fine for evaluation, and a "
            "licensing decision the operator must make before anything generated with it "
            "is shipped commercially. NOT USABLE for the 1344x2992 wallpaper canvas: it "
            "refuses aspects beyond ~1:1.5 -- see max_aspect_ratio above."
        ),
    },
    "flux-1-dev": {
        "id": "flux-1-dev",
        # Served by the local ComfyUI. Nothing had to be downloaded for it: the
        # fp8 transformer, both text encoders and the VAE were already in that
        # library, which is the point of sharing it -- this model reported
        # `ready: false` for as long as WIS insisted on keeping its own copy.
        #
        # Out-of-process also means the worker never holds these weights, so the
        # in-process RAM peak that limits the diffusers path does not apply.
        "engine": "comfy",
        "comfy": {
            "graph": "flux1",
            # Already fp8 on disk, so no dtype override: "default" keeps it as-is.
            "unet": "flux1-dev-fp8-e4m3fn.safetensors",
            "clip": "t5xxl_fp8_e4m3fn.safetensors",
            "clip2": "clip_l.safetensors",
            "clip_type": "flux",
            # NOT the pre-existing FLUX/ae.safetensors in that library: despite
            # the name, that file is a FLUX.2 VAE in the older BFL key layout
            # (128-channel `bn.running_mean`, conv_in [512, 32, ...]), so
            # decoding a 16-channel FLUX.1 latent through it dies in
            # autoencoder.decode with "tensor a (16) must match tensor b (128)".
            # flux1-ae.safetensors is the genuine FLUX.1 autoencoder,
            # conv_in [512, 16, ...], fetched alongside it.
            "vae": "FLUX/flux1-ae.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
        },
        "supports_negative_prompt": True,
        "repo": "black-forest-labs/FLUX.1-dev",
        "capabilities": ["text_to_image", "image_to_image", "transparent"],
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
            "detail": (
                "Subject layers are matted with BiRefNet-HR including colour "
                "decontamination; emissive effects/front layers are generated on a "
                "black plate and converted to straight alpha from luminance. "
                "No chroma keying is used anywhere."
            ),
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 8, "max_pixels": 8388608},
        "native_buckets": ["1024x1024", "832x1216", "768x1360", "672x1504"],
        "defaults": {"steps": 28, "guidance": 3.5},
        "notes": (
            "Generates at the aspect-matched bucket nearest 1 MP, then upscales to the "
            "exact requested size with Real-ESRGAN. No centre-crop and no letterboxing, "
            "so the returned PNG is exactly width x height."
        ),
    },
    "flux-1-schnell": {
        "id": "flux-1-schnell",
        "supports_negative_prompt": True,
        "repo": "black-forest-labs/FLUX.1-schnell",
        "capabilities": ["text_to_image", "image_to_image", "transparent"],
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 8, "max_pixels": 8388608},
        "native_buckets": ["1024x1024", "832x1216", "768x1360", "672x1504"],
        "defaults": {"steps": 4, "guidance": 0.0},
        "notes": "Timestep-distilled: 4 steps, no true CFG. Much faster, weaker long-prompt adherence.",
    },
    "animagine-xl-3.1": {
        "id": "animagine-xl-3.1",
        "supports_negative_prompt": True,
        "repo": "cagliostrolab/animagine-xl-3.1",
        "capabilities": ["text_to_image", "image_to_image", "transparent"],
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        # SDXL is bucket-trained and its tallest reliable bucket is ~832x1216
        # (1:1.46). A 1:2.226 phone canvas sits far outside that and produces
        # duplicated limbs and broken composition, so this model is meant for
        # the `foreground` role only -- there the pipeline mattes the subject
        # and composes it onto the tall canvas, so the cutout never needs the
        # canvas aspect in the first place.
        "supported_sizes": {"mode": "bucketed", "multiple_of": 8, "max_pixels": 1441792},
        "native_buckets": ["832x1216", "896x1152", "1024x1024", "1216x832"],
        "preferred_bucket": "832x1216",
        # Honoured by the pipeline: the generation bucket is clamped to this, so
        # a caller who asks this model for a large canvas still gets an area it
        # was trained on. It cannot fix an extreme *aspect* -- that stays the
        # caller's problem, and is why this model is documented for the hero
        # cutout, which is generated at its own size and composed afterwards.
        "max_bucket_pixels": 1441792,
        "defaults": {"steps": 28, "guidance": 6.0},
        "notes": (
            "Anime specialist (SDXL finetune, Cagliostro Research Lab). Trained on "
            "danbooru tags including character names, so it recognises specific anime "
            "characters a general model only approximates. Responds best to tag-style "
            "prompts ('1boy, solo, white hair, blindfold, ...') plus quality tags; prose "
            "works but underuses the model. Intended for the isolated hero cutout, never "
            "for a full-bleed background plate at extreme aspect."
        ),
    },
    "sdxl-base-1.0": {
        "id": "sdxl-base-1.0",
        "supports_negative_prompt": True,
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "capabilities": ["text_to_image", "image_to_image", "transparent"],
        "transparency": {
            "supported": True,
            "strategy": "hybrid",
            "matting_model": "birefnet-hr",
        },
        "supported_sizes": {"mode": "arbitrary", "multiple_of": 8, "max_pixels": 8388608},
        "native_buckets": ["1024x1024", "832x1216", "768x1344"],
        "defaults": {"steps": 30, "guidance": 6.5},
        "notes": "Ungated fallback that needs no HuggingFace token. Supports a true negative prompt.",
    },
}


# minimax-h3-ref2v-turbo: the same ref2va checkpoint with lightx2v's "MiniMax-H3 Turbo Fusion"
# LoRA (8-step, 2026-11-24: their ref2va distillation x1.0 + Pika Ref2VA Flex x0.4 + Larry Turbo
# v4 x0.4), euler, sigma shift video 12 / audio 3, per that README. A/B 2026-12-17
# (~/ab-ref2v-turbo-2026-12-17/): 60 s vs 102 s for 5 s at 480x864 with the same look, but it
# missed the prompt's action (an umbrella "opened" by drawing a second, already-open one). So it
# is offered NEXT TO minimax-h3-ref2v, never instead of it: its own id, so callers choose.
# Built from the base entry (same fields, limits and graph) and placed right after it.
def _with_ref2v_turbo(models: dict) -> dict:
    base = models["minimax-h3-ref2v"]
    turbo = {**base, "id": "minimax-h3-ref2v-turbo",
             "defaults": {**base["defaults"], "steps": 8},
             "comfy": {**base["comfy"],
                       "lora": "minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors",
                       "lora_strength": 1.0, "sampler": "euler", "scheduler": "simple",
                       "shift_video": 12.0, "shift_audio": 3.0},
             "notes": ("MiniMax H3 reference-to-video with lightx2v's Turbo Fusion LoRA: 8 steps, "
                       "about 2x faster than minimax-h3-ref2v, same fields and native audio. "
                       "Follows the prompt's action less faithfully.")}
    out = {}
    for mid, spec in models.items():
        out[mid] = spec
        if mid == "minimax-h3-ref2v":
            out["minimax-h3-ref2v-turbo"] = turbo
    return out


MODELS = _with_ref2v_turbo(MODELS)


# minimax-h3-i2v-768p (2026-12-17, owner: "make 768p the default"): the same fl2va checkpoint at
# 768p with lightx2v's fl2v Turbo 8-step 768p v1.2 LoRA, euler, sigma shift 12/3. Face test on a
# wide family shot (~/video-face-tests-2026-12-17/): 480p i2v melted the faces (each ~40 px);
# 1344x768 + this LoRA gave clean faces in the same time (212 s vs ~215 s for 5 s). Realism
# People LoRA made 480p worse and added a cut at 768p, so it is not used.
def _with_i2v_768p(models: dict) -> dict:
    base = models["minimax-h3-i2v"]
    hd = {**base, "id": "minimax-h3-i2v-768p",
          "native_buckets": ["768x1344", "1344x768", "1024x1024"],
          "defaults": {**base["defaults"], "steps": 8},
          "comfy": {**base["comfy"],
                    "lora": "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
                    "lora_strength": 1.0, "sampler": "euler", "scheduler": "simple",
                    "shift_video": 12.0, "shift_audio": 3.0},
          "notes": ("MiniMax H3 image-to-video at 768p (1344x768) with lightx2v's Turbo 768p LoRA, "
                    "8 steps: about the same time as minimax-h3-i2v at 480p, with ~2.5x the pixels "
                    "per face. Silent, like minimax-h3-i2v.")}
    out = {}
    for mid, spec in models.items():
        out[mid] = spec
        if mid == "minimax-h3-i2v":
            out["minimax-h3-i2v-768p"] = hd
    return out


MODELS = _with_i2v_768p(MODELS)


# wan2.2-i2v-lightning (2026-12-17, owner: "add as an extra option"): Wan2.2 I2V A14B fp8,
# both experts, with lightx2v's 4-step Lightning LoRAs. Face test (~/video-face-tests-2026-12-17/
# G-*): clean faces and the steadiest camera at 1280x720, 169 s for 5 s; likeness slightly
# weaker than minimax-h3-i2v-768p; 16 fps; silent. Natively a 5 s model (81 frames).
_WAN_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
            "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
            "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
MODELS["wan2.2-i2v-lightning"] = {
    "id": "wan2.2-i2v-lightning",
    "engine": "comfy",
    "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
    "capabilities": ["image_to_video"],
    "media": "video",
    "supports_negative_prompt": True,
    "transparency": {"supported": False, "strategy": "none"},
    "supported_sizes": {"mode": "arbitrary", "multiple_of": 32, "max_pixels": 2359296},
    "native_buckets": ["1280x704", "704x1280", "960x960"],   # multiples of 32 (WIS rule)
    "defaults": {"steps": 4, "guidance": 1.0, "length": 81, "fps": 16.0},
    "fixed_fps": 16.0,
    "frame_grid": "4k+1",
    "requires_image": True,
    # 161 frames = 10 s at 16 fps. Measured 2026-12-18 on the family test at 1280x704: 520 s,
    # faces clean to the last frame, steady motion (no freeze/loop). Trained on ~5 s clips.
    "max_length_frames": 161,
    "limits": {"max_seconds": 10.0, "fps": 16, "image": "required (the first frame)"},
    "comfy": {
        "graph": "wan22_i2v",
        "unet_high": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "unet_low": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "lora_high": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "lora_low": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "vae": "wan_2.1_vae.safetensors",
        "shift": 5.0, "split_step": 2, "negative": _WAN_NEG,
    },
    "notes": ("Wan2.2 image-to-video (A14B, both experts) with lightx2v 4-step Lightning LoRAs on "
              "the local ComfyUI: `image` = first frame, 16 fps, up to 161 frames (10 s), silent."),
}


def known(model_id: str) -> bool:
    return model_id in MODELS


def describe(model_id: str, ready: bool, state: str | None = None) -> dict:
    spec = MODELS[model_id]
    out = {k: v for k, v in spec.items() if k != "repo"}
    out["ready"] = ready
    # `warming` vs `unavailable` -- see ModelManager.model_state. Optional so a
    # caller that only has the boolean still gets a consistent answer.
    out["state"] = state or ("ready" if ready else "unavailable")
    return out


def substitute(requested: str, *, needs_references: bool, states: dict,
               default_model: str) -> tuple[str | None, str | None]:
    """The model that will actually serve this request, and why it changed.

    Model choice belongs to the client. The service overrides it in exactly two
    cases and never silently -- the caller is told on the job which model ran
    and what was wrong with the one they asked for:

    * the requested model cannot serve *this* request (references attached to a
      model that cannot condition on them would be ignored, and the layer
      generated from the prompt alone -- on a foreground layer that returns a
      stranger);
    * the requested model is `unavailable`: its weights are absent and nothing
      is going to change that without an operator.

    `warming` is deliberately NOT one of them. A ComfyUI-backed model reads
    unready for several minutes after a cold boot, and substituting there is the
    silent downgrade this whole mechanism exists to prevent: the job would
    quietly run on a different model than the caller's routing rule chose. Let
    it queue instead -- the backend comes up on its own.

    Returns (model_id, reason). `reason` is None when the caller's own choice
    stands. `model_id` is None when nothing available can serve the request,
    which is the caller's error to hear rather than ours to paper over.
    """
    wanted_media = MODELS.get(requested, {}).get("media", "image")

    def serves(mid: str) -> bool:
        # Same MEDIA first. Substitution is a fallback within one kind of
        # output, never across kinds: answering a request for a still with a
        # video model (or the reverse) is not a downgrade, it is a different
        # product. This guard was latent until 2026-09-26 -- every video model
        # then lacked `multi_reference`, so `accepts_references` filtered them
        # out of the references branch, and the no-references branch was only
        # reachable if the configured default was itself unavailable. Adding
        # 'minimax-h3-ref2v', which DOES condition on references, removed both
        # accidents at once.
        if MODELS.get(mid, {}).get("media", "image") != wanted_media:
            return False
        if needs_references and not accepts_references(mid):
            return False
        return states.get(mid, "ready") != "unavailable"

    if serves(requested):
        return requested, None

    if needs_references and not accepts_references(requested):
        why = f"model '{requested}' cannot condition on reference images"
    else:
        why = f"model '{requested}' is unavailable (its weights are not installed)"

    # Prefer the configured default, then anything else that will do, so the
    # substitution is predictable rather than dependent on registry order. The
    # default is an image model, so on a video request `serves` rejects it on
    # media and the loop falls through to the video models -- no special case.
    for candidate in [default_model] + list(MODELS):
        if candidate != requested and serves(candidate):
            return candidate, f"{why}; served with '{candidate}' instead"
    return None, why


def accepts_references(model_id: str) -> bool:
    """Whether this model can actually condition on a reference image.

    Advertised in `capabilities` on /v1/models, and enforced at submission: a
    model without it silently ignores a reference, which on the foreground layer
    means the hero is generated from text alone and comes back as a stranger --
    indistinguishable, to the person looking at the wallpaper, from the
    duplicate-character defect this service spent 2026-09-04 fixing. Refusing is
    the only honest answer; the caller can pick a model that supports it.
    """
    caps = MODELS[model_id].get("capabilities") or ()
    return bool({"multi_reference", "image_to_image"} & set(caps))


def reference_limit(model_id: str) -> int | None:
    """Most references this model can actually condition on, or None for no cap.

    FLUX.2 chains ReferenceLatent links and has no fixed ceiling; Qwen-Image-Edit
    goes through TextEncodeQwenImageEditPlus, which has exactly three image
    slots. A fourth reference would be truncated by the graph builder and the
    caller would never know -- the same silent drop that made a subject-bearing
    reference disappear into a background plate.
    """
    return MODELS[model_id].get("max_reference_images")
