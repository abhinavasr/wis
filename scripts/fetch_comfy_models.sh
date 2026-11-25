#!/usr/bin/env bash
# Download the ComfyUI weights that WIS's `engine: comfy` models need, into a
# ComfyUI models/ directory, each under the exact folder and name that
# wis_common/registry.py asks for.
#
#   scripts/fetch_comfy_models.sh <comfyui-models-dir> <group>... [--check]
#
# Groups (see docs/SETUP.md for what each one serves):
#   pictures      flux-2-klein-9b-comfy, qwen-image-2.1(-turbo), qwen-image-edit-2511
#                 (FLUX.2-klein-9B is gated: needs HF_TOKEN with its licence accepted)
#   qwen-2512     qwen-image-2512
#   flux1         flux-1-dev
#   minimax       minimax-h3-i2v and minimax-h3-ref2v (image/reference to video)
#   viggle        viggle-remake-swap and viggle-remake-edit (needs `minimax`)
#   s2v           wan2.2-s2v (speech to video)
#   infinitetalk  infinitetalk (long talking / two speakers)
#   animate       wan-animate-2 (motion copy)
#   all           every group above
#
# Files already present are skipped, so it is safe to re-run. --check only
# verifies that every URL answers, without downloading anything.
# Set HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) for the gated repos and faster downloads.
set -euo pipefail

usage() { sed -n 2,22p "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[[ $# -ge 2 ]] || usage
DEST=$1; shift
CHECK=0; WANT=()
for a in "$@"; do [[ $a == --check ]] && CHECK=1 || WANT+=("$a"); done
TOKEN=${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}
HF=https://huggingface.co

# group | target path under models/ | source (repo/resolve/main/path)
MANIFEST='
pictures|diffusion_models/flux-2-klein-9b.safetensors|black-forest-labs/FLUX.2-klein-9B/resolve/main/flux-2-klein-9b.safetensors
pictures|text_encoders/qwen_3_8b_fp8mixed.safetensors|Comfy-Org/flux2-klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors
pictures|vae/FLUX/flux2-vae.safetensors|Comfy-Org/flux2-klein-9B/resolve/main/split_files/vae/flux2-vae.safetensors
pictures|diffusion_models/qwen_image_2.1_int8_convrot.safetensors|Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_int8_convrot.safetensors
pictures|diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors|Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors
pictures|text_encoders/qwen3vl_8b_int8_convrot.safetensors|Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors
pictures|vae/qwen_image_2.1_vae_bf16.safetensors|Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors
pictures|diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors|Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors
pictures|text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors|Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
pictures|vae/Qwen_Image-VAE.safetensors|Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors
qwen-2512|diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors|Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors
qwen-2512|text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors|Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
qwen-2512|vae/Qwen_Image-VAE.safetensors|Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors
flux1|diffusion_models/flux1-dev-fp8-e4m3fn.safetensors|Kijai/flux-fp8/resolve/main/flux1-dev-fp8-e4m3fn.safetensors
flux1|text_encoders/t5xxl_fp8_e4m3fn.safetensors|comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors
flux1|text_encoders/clip_l.safetensors|comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors
flux1|vae/FLUX/flux1-ae.safetensors|Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors
minimax|diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors|Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors
minimax|diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors|Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
minimax|text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
minimax|vae/minimax_h3_video_vae_fp16.safetensors|Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors
minimax|vae/minimax_h3_audio_vae_fp32.safetensors|Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors
viggle|diffusion_models/viggle_remake_swap_pruned_int8_convrot.safetensors|Viggle/Viggle-Remake/resolve/main/int8/viggle_remake_swap_pruned_int8_convrot.safetensors
viggle|diffusion_models/viggle_remake_edit_pruned_int8_convrot.safetensors|Viggle/Viggle-Remake/resolve/main/int8/viggle_remake_edit_pruned_int8_convrot.safetensors
viggle|../custom_nodes/ComfyUI-Viggle-Remake/__init__.py|Viggle/Viggle-Remake/resolve/main/comfyui/ComfyUI-Viggle-Remake/__init__.py
viggle|../custom_nodes/ComfyUI-Viggle-Remake/nodes.py|Viggle/Viggle-Remake/resolve/main/comfyui/ComfyUI-Viggle-Remake/nodes.py
s2v|diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors|Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors
s2v|audio_encoders/wav2vec2_large_english_fp16.safetensors|Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors
s2v|text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors|Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
s2v|vae/wan_2.1_vae.safetensors|Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors
s2v|loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors|Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors
infinitetalk|diffusion_models/I2V/Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors|Kijai/WanVideo_comfy_fp8_scaled/resolve/main/I2V/Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors
infinitetalk|model_patches/wan2.1_infiniteTalk_multi_fp16.safetensors|Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/model_patches/wan2.1_infiniteTalk_multi_fp16.safetensors
infinitetalk|audio_encoders/wav2vec2-chinese-base_fp16.safetensors|Kijai/wav2vec2_safetensors/resolve/main/wav2vec2-chinese-base_fp16.safetensors
infinitetalk|text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors|Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
infinitetalk|vae/wan_2.1_vae.safetensors|Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors
infinitetalk|loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors|Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors
animate|diffusion_models/wan_animate_2_distill_int8_convrot.safetensors|Comfy-Org/Wan-Animate-2/resolve/main/diffusion_models/wan_animate_2_distill_int8_convrot.safetensors
animate|clip_vision/clip_vision_h.safetensors|Comfy-Org/Wan-Animate-2/resolve/main/clip_vision/clip_vision_h.safetensors
animate|text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors|Comfy-Org/Wan-Animate-2/resolve/main/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
animate|vae/wan_2.1_vae.safetensors|Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors
'

want() {  # is group $1 requested?
  local g; for g in "${WANT[@]}"; do [[ $g == all || $g == "$1" ]] && return 0; done; return 1
}
auth=(); [[ -n $TOKEN ]] && auth=(-H "Authorization: Bearer $TOKEN")

declare -A seen; fail=0; n=0
while IFS='|' read -r group target src; do
  [[ -z $group ]] && continue
  want "$group" || continue
  [[ -n ${seen[$target]:-} ]] && continue; seen[$target]=1; n=$((n+1))
  url="$HF/$src"
  if (( CHECK )); then
    code=$(curl -s -o /dev/null -w '%{http_code}' -I "${auth[@]}" "$url")
    [[ $code =~ ^(200|302|307)$ ]] && echo "ok   $code  $target" || { echo "FAIL $code  $target  <- $url"; fail=1; }
    continue
  fi
  out="$DEST/$target"
  if [[ -s $out ]]; then echo "have  $target"; continue; fi
  mkdir -p "$(dirname "$out")"
  echo "get   $target"
  curl -fL --retry 5 --retry-delay 10 -C - "${auth[@]}" -o "$out.part" "$url"
  mv "$out.part" "$out"
done <<< "$MANIFEST"
(( n )) || usage
exit $fail
