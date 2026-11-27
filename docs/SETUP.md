# Setting up WIS from this repository

This page is the complete list of what WIS needs and the order to set it up in. Following it
from top to bottom on a fresh Linux machine with an NVIDIA GPU gives a running service.
The [README](../README.md) explains how the service behaves; [spec.md](spec.md) is the API contract.

**What you end up with:** an HTTP API on `127.0.0.1:8090` that makes images and videos on one
local GPU. There are four containers:

| Container | Job | Built from |
|---|---|---|
| `wis-api` | FastAPI: auth, queue, jobs, packs, GPU leases, retention | `Dockerfile.api` |
| `wis-worker` | Runs jobs: diffusers models in-process, ComfyUI models through `wis-comfy` | `Dockerfile.worker` |
| `wis-comfy` | ComfyUI, run from **your own ComfyUI install** (mounted read-only) | `Dockerfile.comfy` |
| `wis-tunnel` | Optional Cloudflare tunnel, for a public HTTPS hostname | `cloudflare/cloudflared` |

Ollama runs **on the host**, not in this stack, and serves the text, vision and content-check
models.

---

## 1. What the machine needs

### Hardware (what this was built and measured on)

| | Minimum | Tested |
|---|---|---|
| GPU | NVIDIA, **24 GB VRAM**. Every model, including the video models, is sized and offloaded for 24 GB | RTX 4090 24 GB |
| RAM | **64 GB**. The compose file caps the worker at 44 GB and ComfyUI at 48 GB; only one runs at peak at a time. With less RAM, lower `mem_limit`, but loading FLUX.2 needs about 35 GB | 62 GB |
| Disk | About **100 GB** for pictures only; **about 400 GB** for every model (see §4) | 1.8 TB NVMe |

### Host software

| Dependency | Version | Why | Check |
|---|---|---|---|
| Linux, x86_64 | Ubuntu 22.04+ or similar | | `uname -a` |
| NVIDIA driver | one that supports **CUDA 13** (580+); tested 620.70 | ComfyUI's torch is cu130; the worker image is cu124 | `nvidia-smi` |
| Docker Engine | 24+ (tested 29.10) | runs the stack | `docker --version` |
| Docker Compose v2 | tested 5.8 | `docker compose …` | `docker compose version` |
| NVIDIA Container Toolkit | current | gives containers the GPU | `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` |
| Ollama | recent, on the host, port 11434 (tested 0.33.3; qwen3.8 needs a current build) | text, vision, prompt-condense and content-check models | `curl localhost:11434/api/tags` |
| ComfyUI | **v0.46.2 or newer**, with its own Python env | video models and some picture models (§3) | `git -C <comfy> describe --tags` |
| git, curl, Python 3.10+ | any | cloning, model download, key management | |
| Hugging Face account | read token | gated FLUX repos (§4) | |
| Cloudflare account | optional | only for a public hostname (§7) | |

Install the NVIDIA Container Toolkit:
<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>.
Install Ollama: <https://ollama.com/download>. Ollama must listen where the containers can reach
it: set `OLLAMA_HOST=0.0.0.0` in its service, or keep the default and rely on
`host.docker.internal` (the compose file maps it to the host gateway).

---

## 2. Get the code and configure it

```bash
git clone https://github.com/abhinavasr/wis.git
cd wis
cp .env.example .env
mkdir -p data artifacts models comfy-run config
```

Edit `.env`. These are the values you must set; everything else has a working default:

| Variable | Set it to |
|---|---|
| `HUGGING_FACE_HUB_TOKEN` | a read token from an account that has accepted the FLUX.2-klein-9B and FLUX.2-dev licences on Hugging Face |
| `WIS_UID`, `WIS_GID` | the output of `id -u` and `id -g`, so files written to `data/`, `artifacts/` and `models/` stay yours |
| `WIS_COMFY_APP` | the folder that holds ComfyUI's `main.py` (§3) |
| `WIS_COMFY_ROOT` | a folder that contains `WIS_COMFY_APP` **and** everything its Python env links to (§3) |
| `CLOUDFLARE_TUNNEL_TOKEN` | only if you run the tunnel (§7) |

`.env` and `config/api_keys.json` hold secrets. Both are in `.gitignore`; keep it that way.

---

## 3. ComfyUI

Nothing ComfyUI-related is installed into the image. `wis-comfy` mounts an existing ComfyUI
read-only and runs it with **that install's own Python**: `$WIS_COMFY_APP/env/bin/python`. Every
model with `engine: comfy` in `wis_common/registry.py` (all the video models, Qwen-Image, the
ComfyUI build of klein, and flux-1-dev) is generated there over HTTP (`/prompt`, `/upload/image`, `/view`).

What that install must have:

- **ComfyUI v0.46.2 or newer.** MiniMax H3, Wan Animate 2, InfiniteTalk and Qwen-Image 2.1 use
  ComfyUI's **built-in** nodes from that release. WIS starts ComfyUI with
  `--disable-all-custom-nodes`, so no other custom node pack is needed or loaded.
- **`WIS-InfiniteTalk-Together`** (this repository, `comfy_nodes/`): two-person InfiniteTalk with both
  speakers' tracks on one timeline (`speaker_mode: "together"` on `/v1/videos`). Copy the folder into
  ComfyUI's `custom_nodes/` and whitelist it (as above). Without it, `together` jobs fail; the default
  `sequence` mode needs nothing extra.
- **One custom node: `ComfyUI-Viggle-Remake`** (for `viggle-remake-swap` / `-edit` only). It is
  the only one allow-listed (`--whitelist-custom-nodes`). `scripts/fetch_comfy_models.sh … viggle`
  puts it in `custom_nodes/` for you, from <https://huggingface.co/Viggle/Viggle-Remake/tree/main/comfyui>.
- **A Python env at `<app>/env`** with ComfyUI's requirements. Tested: Python 3.10, torch
  2.13.0+cu130.
- **A C compiler for Triton** (the fp8/int8 kernels are JIT-compiled). The compose file points
  `CC` at `$WIS_COMFY_ROOT/bin/miniforge/bin/gcc` and puts that folder on `PATH`.

### Option A: Pinokio's ComfyUI (what the reference machine uses)

Install [Pinokio](https://pinokio.computer), then install ComfyUI from it. That gives exactly
the layout the compose file expects: `~/pinokio/api/comfy.git/app/env` (a venv whose Python
links into `~/pinokio/bin/miniforge`, which also ships gcc). Then set:

```
WIS_COMFY_APP=/home/<you>/pinokio/api/comfy.git/app
WIS_COMFY_ROOT=/home/<you>/pinokio
```

Update ComfyUI to v0.46.2+ (`git -C $WIS_COMFY_APP pull`, then reinstall its requirements into its env).

### Option B: your own ComfyUI on the host

Run ComfyUI yourself (any install method, v0.46.2+) with the same flags WIS uses:

```bash
python main.py --listen 0.0.0.0 --port 8188 --disable-all-custom-nodes \
  --whitelist-custom-nodes ComfyUI-Viggle-Remake WIS-InfiniteTalk-Together --disable-cuda-malloc
```

Then, in `.env`, set `WIS_COMFY_URL=http://host.docker.internal:8188`, and start the stack
**without** the `comfy` service: `docker compose up -d api worker` (add `tunnel` if you use it).
ComfyUI has no authentication: never expose port 8188 publicly.

### Option C: any other install, in the container

Lay it out so that `$WIS_COMFY_APP/env/bin/python` works when only `$WIS_COMFY_ROOT` is mounted
(at the same path), and a gcc exists at `$WIS_COMFY_ROOT/bin/miniforge/bin/gcc`, or edit the
`CC`/`PATH` lines of the `comfy` service in `docker-compose.yml`.

---

## 4. Model weights

Weights are never in git. There are three places:

### 4a. Diffusers models (in `./models`, downloaded by the worker)

```bash
docker compose build
docker compose run --rm --no-deps worker python /app/scripts/pull_models.py flux-2-klein-9b flux-2-dev
```

This also builds the 4-bit klein tree (`models/quantized/`) and fetches BiRefNet_HR (matting,
used for transparent layers) and RealESRGAN x2 (upscaler). Each model gets a `models/.ready-<id>`
marker; `/v1/health` reports a model as ready only when its marker exists.

| Model id | Use | Size |
|---|---|---|
| `flux-2-klein-9b` | **default picture model** (`WIS_DEFAULT_MODEL`), wallpapers and studio pictures | ~61 GB (download + 4-bit build) |
| `flux-2-dev` | wallpaper pack foreground layers (better hands) | ~32 GB |
| BiRefNet_HR, RealESRGAN_x2plus | cut-outs, upscaling (always fetched) | ~0.5 GB |

`flux-1-schnell`, `animagine-xl-3.1` and `sdxl-base-1.0` are in the registry but not routed to.
Skip them.

### 4b. ComfyUI models (in your ComfyUI's `models/` folder)

```bash
export HF_TOKEN=hf_...            # the same read token
scripts/fetch_comfy_models.sh "$WIS_COMFY_APP/models" pictures minimax --check   # URLs answer?
scripts/fetch_comfy_models.sh "$WIS_COMFY_APP/models" pictures minimax           # download
```

The script puts every file in the folder and under the name the registry expects, and skips
files that already exist. Shared files (the Wan VAE, umt5, the MiniMax text encoder) are
downloaded once. Choose groups by what you need:

| Group | Registry models | Used for | Approx. size |
|---|---|---|---|
| `pictures` | `flux-2-klein-9b-comfy`, `qwen-image-2.1`, `qwen-image-2.1-turbo`, `qwen-image-edit-2511` | pictures, lettering, multi-source edits | 82 GB |
| `minimax` | `minimax-h3-i2v`, `minimax-h3-ref2v` | image to video, reference pictures/videos to video (with sound) | 63 GB |
| `viggle` | `viggle-remake-swap`, `viggle-remake-edit` | recast a person, change a video's look. **Needs `minimax`** (shares its encoder and VAEs) | 42 GB |
| `s2v` | `wan2.2-s2v` | speech to video, lip-sync up to 30 s | 25 GB |
| `infinitetalk` | `infinitetalk` | long talking or singing, two speakers | 30 GB |
| `animate` | `wan-animate-2` | copy motion from a reference video | 25 GB |
| `qwen-2512` | `qwen-image-2512` | older Qwen-Image | 30 GB |
| `flux1` | `flux-1-dev` | FLUX.1 comparisons | 17 GB |
| `all` | everything above | | ~330 GB with sharing |

Sizes overlap between groups (for example, `s2v`, `infinitetalk` and `animate` share umt5 and
the Wan VAE). `ideogram-4` is in the registry but its weights are not published in a usable
form; it reports not-ready, which is expected.

### 4c. Ollama models (on the host)

```bash
ollama pull qwen3.8:27b      # WIS_TEXT_MODEL / WIS_VISION_MODEL: /v1/text/json, /v1/vision/describe; Story Studio's planner (17.7 GB)
ollama pull qwen3.5:9b       # WIS_PROMPT_CONDENSE_MODEL: shortens prompts that overrun an encoder (6.6 GB)
ollama pull qwen2.5vl:3b     # WIS_CONTENT_MODEL: "is there a person in this layer?", runs on CPU (3.2 GB)
```

Any of these can be swapped in `.env`. The worker unloads Ollama models from the GPU before it
generates (`WIS_MIN_FREE_VRAM_GIB`), so they share the card safely.

---

## 5. API keys

```bash
python3 scripts/manage_keys.py mint --label my-client             # prints the key ONCE
python3 scripts/manage_keys.py mint --label admin --admin          # may read every client's jobs
python3 scripts/manage_keys.py mint --label studio --scheduling interactive
```

Keys are stored as SHA-256 hashes in `config/api_keys.json`; the API reloads that file when it
changes. Store each plaintext key in a secret manager, never in git.

---

## 6. Start and verify

```bash
docker compose build                       # first time, and after code changes
docker compose up -d api worker comfy      # add `tunnel` once §7 is done
docker compose ps                          # all healthy after ~1 min
curl -s localhost:8090/healthz             # liveness
curl -s localhost:8090/v1/health           # readiness of each model
curl -s localhost:8090/v1/docs.md           # the API reference (same as docs/spec.md)
```

A first picture (replace the key):

```bash
curl -s localhost:8090/v1/images -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"prompt":"a lighthouse at dusk, oil painting","width":1024,"height":1024}'
# -> a job id; then GET /v1/images/<job_id> until status is "succeeded"
```

The first job of a model pays a 40-90 s load; after `WIS_IDLE_UNLOAD_SECONDS` (300 s) idle,
everything is released from the GPU. `scripts/acceptance.sh` is the full end-to-end suite
(see the README's *Acceptance tests*).

All services use `restart: unless-stopped`, so they come back after a reboot or crash.
`docker compose down` removes the containers but keeps `data/`, `artifacts/` and `models/`.

---

## 7. Optional: public HTTPS through Cloudflare

Only `127.0.0.1` ports are published. To reach WIS from outside:

1. Cloudflare Zero Trust → Networks → Tunnels → create a tunnel and copy its token.
2. Add a public hostname pointing at `http://localhost:8090`.
3. Put the token in `.env` as `CLOUDFLARE_TUNNEL_TOKEN` and run `docker compose up -d tunnel`.

Never route port 8188 (ComfyUI) through the tunnel.

---

## 8. Folder layout at run time

| Path | Contents | In git |
|---|---|---|
| `api/`, `worker/`, `wis_common/`, `scripts/`, `docs/` | code and docs | yes |
| `.env` | configuration and secrets | **no** |
| `config/api_keys.json` | key hashes | **no** |
| `data/wis.db` | jobs, packs, leases (SQLite) | no |
| `artifacts/` | generated files and uploads, deleted after `WIS_RETENTION_HOURS` | no |
| `models/` | diffusers weights, quantized builds, caches | no |
| `comfy-run/` | ComfyUI's input/output/temp/user dirs (the app tree stays read-only) | no |

## 9. Common first-run problems

| Symptom | Cause and fix |
|---|---|
| `/v1/health` says `unavailable` | the default model's `.ready-` marker is missing: run §4a |
| A comfy model reports not-ready | a weight file is missing or misnamed: rerun `fetch_comfy_models.sh` with that group and `--check` |
| `wis-comfy` restarts with "No such file or directory" | `env/bin/python` links outside `WIS_COMFY_ROOT`: mount a higher folder (§3) |
| Triton `EACCES` or "no C compiler" | `CC`/`PATH` in the `comfy` service do not point at a gcc (§3) |
| 401 while downloading klein or FLUX.2-dev | the HF token's account has not accepted that repo's licence |
| `/v1/text/json` or `/v1/vision/describe` errors | Ollama is unreachable from containers, or the model is not pulled (§4c) |
| Video job fails with "GPU too full" | another process holds VRAM; WIS unloads its own models before every video |
