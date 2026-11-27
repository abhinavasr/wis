"""InfiniteTalk with two speakers TOGETHER (WIS, 2026-11-27).

ComfyUI's WanInfiniteTalkToVideo plays two speakers' audio one after the other ("add"): the
first track, then the second. Its code also has a "para" mode -- both tracks on the same
timeline, each speaker moving their lips only while their own track has sound -- but it is
hard-wired off. This node runs that node UNCHANGED and then replaces only the audio
conditioning with the "para" version, so a two-person shot can hold a real back-and-forth
(A, B, A...) with each character's own track driving their own face.

Both tracks must be the same length (the studio sends each speaker's lines at their moments,
silence elsewhere, as long as the shot). Nothing else in ComfyUI is changed; workflows that
use WanInfiniteTalkToVideo behave exactly as before.
"""
from __future__ import annotations

import torch
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_wan import WanInfiniteTalkToVideo, linear_interpolation
from comfy.ldm.wan.model_multitalk import project_audio_features


def _embed(out) -> torch.Tensor:
    layers = out["encoded_audio_all_layers"]
    enc = torch.stack(layers, dim=0).squeeze(1)[1:]          # [num_layers, T, 512]
    return linear_interpolation(enc, input_fps=50, output_fps=25).movedim(0, 1)   # [T, L, 512]


class WanInfiniteTalkToVideoTogether(WanInfiniteTalkToVideo):
    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "WanInfiniteTalkToVideoTogether"
        schema.display_name = "WanInfiniteTalkToVideo (two speakers together)"
        return schema

    @classmethod
    def execute(cls, mode, model, model_patch, positive, negative, vae, width, height, length,
                audio_encoder_output_1, motion_frame_count, start_image=None,
                previous_frames=None, audio_scale=None, clip_vision_output=None,
                audio_encoder_output_2=None, mask_1=None, mask_2=None) -> io.NodeOutput:
        out = super().execute(mode, model, model_patch, positive, negative, vae, width, height,
                              length, audio_encoder_output_1, motion_frame_count,
                              start_image=start_image, previous_frames=previous_frames,
                              audio_scale=audio_scale, clip_vision_output=clip_vision_output,
                              audio_encoder_output_2=audio_encoder_output_2,
                              mask_1=mask_1, mask_2=mask_2)
        second = mode.get("audio_encoder_output_2") if isinstance(mode, dict) else None
        second = second if second is not None else audio_encoder_output_2
        if second is None:
            return out                                            # one speaker: as the base node
        embs = [_embed(audio_encoder_output_1), _embed(second)]
        n = max(e.shape[0] for e in embs)
        embs = [torch.cat([e, torch.zeros(n - e.shape[0], *e.shape[1:], dtype=e.dtype)], dim=0)
                if e.shape[0] < n else e for e in embs]
        if previous_frames is not None:
            start = previous_frames.shape[0] - motion_frame_count
        else:
            start = 0
        model_patched = out.args[0]
        model_patched.model_options["transformer_options"]["audio_embeds"] = project_audio_features(
            model_patch.model.audio_proj, embs, start, start + length).to(model_patched.model_dtype())
        return out


class TogetherExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [WanInfiniteTalkToVideoTogether]


async def comfy_entrypoint() -> TogetherExtension:
    return TogetherExtension()
