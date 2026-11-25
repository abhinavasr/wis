# Wallpaper Image Service (WIS)

> **Setting it up on a new machine?** Start with [docs/SETUP.md](docs/SETUP.md): every dependency
> (GPU, driver, Docker, ComfyUI, Ollama, model weights with download script, keys) in the order to install it.

Self-hosted image generation for the Daily Live Wallpapers pipeline. Implements the WIS v1
HTTP contract: async image jobs, genuine RGBA transparency with server-side alpha
validation and internal retry, and exact output dimensions.

It also accepts a **whole pack** in one request (`POST /v1/packs`): all four layers
generated here, every check and retry done on the box where the pixels already are, a signed
callback carrying a job id, and one package back — the layers, a composited preview and a
`report.json` with per-attempt telemetry. Rejected candidates never cross the network.

Everything runs in Docker and can be stopped and started at any time. It touches nothing
else on this host.

- **Base URL:** `https://imagines.abhinava.xyz` (Cloudflare Tunnel → `127.0.0.1:8090`)
- **Contract:** `docs/spec.md`, also served at `GET /v1/docs.md`
- **Default model:** `flux-2-klein-9b` (FLUX.2 [klein] 9B, 4-step distilled, nf4)

---

## Layout

```
api/          FastAPI process. HTTP only — never touches the GPU.
worker/       Generation process. Owns the GPU — never serves HTTP.
wis_common/   Shared: config, auth, errors, ids, alpha metrics, job store.
scripts/      Key management, model pre-download, quantized builds, acceptance tests.
docs/spec.md  The contract, served at /v1/docs.md.
config/       api_keys.json (SHA-256 hashes only).
data/         SQLite job store.
artifacts/    Generated PNGs, uploads, reference images.
models/       HuggingFace cache, quantized builds, upscaler weights.
comfy-run/    Everything the ComfyUI backend writes: output, temp, user, caches.
```

The API and worker containers share only the SQLite database and the artifact volume. That
separation is what keeps `/v1/health` fast: it answers from the database and the worker's
heartbeat, so it can never queue behind a 2-minute generation.

### The model registry

`wis_common/registry.py` is the single source of truth for what a model can do. Capability is
**enforced, not advertised**: a reference image sent to a model without `multi_reference` /
`image_to_image` is a 400 on both submission paths, rather than being silently dropped.

| id | engine | references | negative prompt | what it is for |
|---|---|---|---|---|
| `flux-2-klein-9b` | diffusers | yes (full weight) | no | **The default.** 4-step distilled 9B, card-resident. Fast and dense; the general-purpose choice for every layer. |
| `flux-2-klein-9b-comfy` | comfy | yes (full weight) | no | Same weights at fp8 through ComfyUI. Kept as its own id so the diffusers entry production depends on is untouched and the two stay comparable. |
| `flux-2-dev` | diffusers | yes (full weight) | no | 32B. Strongest prompt adherence and native multi-reference, but ~32 GB of weights fit no 24 GB card in any format, so it is permanently CPU-offloaded and slow. |
| `qwen-image-2512` | comfy | **no** (text only) | **yes** | Text-to-image scenery. The one model here that is not guidance-distilled, so `guidance` is a real CFG scale and a negative prompt genuinely changes the picture. |
| `qwen-image-edit-2511` | comfy | yes (max **3**) | yes | Reference-conditioned generation. Samples from an *empty* latent at the requested canvas, so references condition identity without constraining output size or composition. |
| `ideogram-4` | comfy | no | no | Installed, registered, **not usable for this product** — see below. |
| `flux-1-dev` | comfy | init image only | yes | Previous generation. Measured slower *and* weaker than klein on scenery; kept for comparison, not routed to. |
| `animagine-xl-3.1` | diffusers | init image only | yes | Anime specialist, not routed to — 77-token text encoder, see below. |

`flux-1-schnell` and `sdxl-base-1.0` are also registered but report `ready: false` on `/v1/health` — their weights are not on disk. Pull them with `scripts/pull_models.py` if you want them.

Two ceilings in that table are real limits rather than policy, and the service reports them
instead of pretending otherwise. `TextEncodeQwenImageEditPlus` has exactly three image slots
against the service's cap of four, so `registry.reference_limit` refuses the fourth rather
than truncating silently. And the FLUX.2 pipelines take no `strength` parameter at all, so a
caller's `reference_images[].weight` is computed and then dropped — the job succeeds with a
message saying so.

**Model choice belongs to the client, per layer.** Service-side routing on `layer_role` was
implemented and deliberately reverted: a rule deciding which model draws a layer, held on the
service and invisible in the request, is the same shape as the two worst bugs this service has
shipped. `WIS_DEFAULT_MODEL` is the only default.

### Generation engines

A model is produced one of two ways, chosen per registry entry:

* **in-process diffusers** (default) — the worker loads the weights itself.
* **ComfyUI** (`engine: comfy`) — the worker builds a graph, submits it to the `comfy`
  service, and reads the result back. `worker/workflows.py` builds the graph;
  `worker/comfy.py` is the client, and presents the backend as something callable like a
  diffusers pipeline so that *everything after generation* — matting, the alpha gates,
  upscaling, the retry loop — is the same code either way.

The `comfy` service installs nothing. It bind-mounts the existing Pinokio ComfyUI
read-only and runs it with its own interpreter, which means the ~445 GB model library is
shared rather than duplicated, and formats diffusers cannot load (ComfyUI-scaled fp8, GGUF)
become available. Its writable directories are redirected into `comfy-run/` so that
installation is never modified.

Both engines share one 24 GB card, so `worker/gpu.py::ensure_free` evicts whichever tenant
is holding it — ComfyUI first, then Ollama — at the moment the room is actually needed.
Without that, a job generated on ComfyUI dies in BiRefNet during its own cut-out.

---

## Running it

```bash
cd wis

docker compose up -d          # start (also starts on boot: restart: unless-stopped)
docker compose stop           # stop, keeping data
docker compose restart api    # restart one service
docker compose logs -f worker # follow generation logs
docker compose down           # remove containers (data/, artifacts/, models/ survive)
docker compose ps
```

Only `127.0.0.1:8090` is published. Nothing listens on a public interface.

### First run

Weights are **not** bundled. The full list, including the ComfyUI and Ollama models, is in
[docs/SETUP.md §4](docs/SETUP.md#4-model-weights). The diffusers models download with:

```bash
docker compose run --rm --no-deps worker python /app/scripts/pull_models.py flux-2-dev
```

Until that finishes, `GET /v1/health` honestly reports `503 unavailable`. Readiness is
keyed off a completion marker (`models/.ready-<model_id>`) written only when the whole
download succeeds, so a half-finished download is never reported as ready.

Other models can be added at any time and cost nothing until requested:

```bash
docker compose run --rm --no-deps worker python /app/scripts/pull_models.py flux-1-dev
```

### Model loading

Nothing is loaded at start-up. The first job pays a warm-up of roughly 40–90 s; after
`WIS_IDLE_UNLOAD_SECONDS` (default 300) with no work, every model is released and the VRAM
returns to the box. Set it to `0` to keep models resident.

---

## API keys

Keys are stored only as SHA-256 hashes. The plaintext is shown once, at creation.

```bash
# Mint
python3 scripts/manage_keys.py mint --label wallpaper-admin

# List (hashes only, never the key)
python3 scripts/manage_keys.py list

# Rotate without downtime: issues a new key, keeps the old one working
# under a retired label until you disable it.
python3 scripts/manage_keys.py rotate --label wallpaper-admin
python3 scripts/manage_keys.py disable --label wallpaper-admin-retired-2026-09-02

# Revoke immediately
python3 scripts/manage_keys.py disable --label wallpaper-admin
```

No restart is needed: the API reloads `config/api_keys.json` when its mtime changes.

An `--admin` key may read any client's jobs. Ordinary keys can only see their own; another
client's job id returns `404`, never `403`.

---

## The tunnel

`cloudflared` runs as the `tunnel` service in this stack, so it starts, stops and restarts
with everything else. It uses host networking, which means the origin the Cloudflare
dashboard points at resolves to the API's published port.

Dashboard configuration (Zero Trust -> Networks -> Tunnels -> Public Hostname):

| Field | Value |
|---|---|
| Public hostname | `imagines.abhinava.xyz` |
| Service type | HTTP |
| URL | `localhost:8090` |

Cloudflare terminates TLS at the edge, so `https://` is served with **no inbound ports
open** on this machine.

```bash
docker compose logs -f tunnel                      # connector health
curl -s http://127.0.0.1:20241/ready               # readyConnections should be 4
curl -s https://imagines.abhinava.xyz/healthz      # -> {"ok":true}
```

The tunnel token lives in `.env` as `CLOUDFLARE_TUNNEL_TOKEN`. To rotate it, replace the
value and run `docker compose up -d tunnel`.

**If HTTPS fails but HTTP works**, the tunnel is fine and the problem is the zone's edge
certificate: check SSL/TLS -> Edge Certificates -> Universal SSL is enabled for the
domain, and that SSL/TLS -> Overview encryption mode is Flexible or Full (the origin here
is plain HTTP on localhost).

## Configuration

All settings live in `.env` (chmod 600, git-ignored). `.env.example` documents every
variable. The ones worth knowing:

| Variable | Default | Purpose |
|---|---|---|
| `WIS_DEFAULT_MODEL` | `flux-2-klein-9b` | Model used when a request omits `model`. |
| `WIS_BUCKET_PIXELS` | `2097152` | Area diffused before the upscale. See **Image quality**. |
| `WIS_FLAT_STD_MIN` | `12.0` | RGB std below which an *opaque* result is rejected as a flat plate. See **Degenerate output**. |
| `WIS_IDLE_UNLOAD_SECONDS` | `300` | Release VRAM after this much idleness. `0` disables. |
| `WIS_MAX_CONCURRENT_JOBS` | `1` | Global GPU concurrency. |
| `WIS_MAX_JOB_SECONDS` | `900` | Per-job wall clock. |
| `WIS_QUEUE_CAPACITY` | `32` | Queue depth before `429 queue_full`. |
| `WIS_RATE_LIMIT_PER_HOUR` | `60` | Job creations per key per hour. |
| `WIS_RETENTION_HOURS` | `24` | Artifact and job retention. |
| `WIS_CONTENT_MODEL` | `qwen2.5vl:3b` | VLM for the `forbid_subjects` check (§4.3). |
| `WIS_CONTENT_CHECK` | `true` | Turn the content check off service-wide. |
| `WIS_CALLBACK_SECRET` | empty | HMAC key for pack callbacks; empty derives it from the API key. |
| `WIS_CALLBACK_ALLOWED_HOSTS` | empty | Narrow callback URLs to named hosts. |
| `WIS_ALLOWED_IPS` | empty | Optional CIDR allowlist. |
| `WIS_LOG_PROMPTS` | `false` | Log full prompts. |
| `HUGGING_FACE_HUB_TOKEN` | — | Required only for gated repos (FLUX.1). |

After editing `.env`: `docker compose up -d` (recreates with the new environment).

---

## Scheduling classes

One GPU, concurrency 1, ~180 s a layer. Anything long that runs at the same priority as
production work blocks it until a client gives up -- which is what happened on 2026-09-03,
when an operator bake-off head-of-line blocked the wallpaper app's daily publish.

Each key carries a class, and it is a **floor the request cannot climb above**:

```bash
python3 scripts/manage_keys.py mint --label my-experiments --scheduling batch
```

| class | meaning |
|---|---|
| `interactive` | sorts first |
| `normal` | default; ordinary product traffic |
| `batch` | always sorts last, and **stands down mid-job** for more urgent work |

A `batch` key asking for `"priority": "high"` still sorts last -- caller-declared priority may
only make a job *less* urgent. A running batch job that finds more urgent work queued is
requeued (not failed, not cancelled: its reference images survive and it re-runs), up to 3
times, after which it finishes regardless so a trickle of urgent work cannot starve it. Jobs
of the same class never displace each other.

Verified end to end: a batch job requesting `high` was assigned rank 2, stood down 57 s in
when production work arrived, and completed successfully after yielding twice.

**Mint operator, backfill and experiment keys as `batch`.** Relying on whoever submits to
volunteer `priority: low` is exactly the convention that failed.

## Image quality

The single biggest lever is `WIS_BUCKET_PIXELS`: the area the model actually diffuses before
Real-ESRGAN scales it to the exact requested size. Measured on a 1344x2992 plate with prompt
and seed held fixed:

| | 1 MP | 2 MP (current default) |
|---|---|---|
| generated at | 704x1568 | **992x2208** |
| upscale | 1.91x | **1.35x** |
| aspect error | 0.049% | **0.017%** |
| laplacian variance | 352 | **556** (+58% real detail) |
| seconds/layer | ~120 | ~181 |

At 1 MP most of a 4 MP wallpaper was upscaler-invented rather than diffused. Peak VRAM is
**21.7 GiB of 24.5 on the subject path**, where BiRefNet-HR loads alongside the transformer.
That is the path to re-test before raising this further -- an opaque plate proves nothing
about it, because matting is where a 24 GB card breaks first.

A model may declare `max_bucket_pixels` and the bucket is clamped to it. That fixes area, not
aspect: an SDXL-family checkpoint asked for 1:2.226 still produces duplicated limbs, which is
why `animagine-xl-3.1` is documented for the isolated `foreground` cutout only.

### Why ideogram-4 is installed but not usable

`ideogram-4` runs (~30s at 20 steps, natively supported by ComfyUI 0.30.0 — no custom node),
and it cannot ship in this product for two independent reasons.

**It refuses tall aspects.** Beyond roughly 1:1.5 it returns a flat grey plate reading
"Image blocked by safety filter". Measured at equal pixel counts, so this is aspect and not
area: 1024x1024 and 832x1216 give real images (RGB std ~50); 768x1360 and 704x1568 give the
placeholder (std 7.8). Identical at mu 0.0 / +1.0 / -1.0, so it is the model rather than the
sigma schedule. The wallpaper canvas is 1:2.23. Prompt format is not the cause — the JSON
caption path (`worker/workflows.py::ideogram4_caption`) was implemented and blocks
identically.

**Its licence is non-commercial**, so it was never shippable without a product decision
regardless of the above.

It is left registered because that placeholder is what taught us the alpha gates could pass a
non-image, which is the check documented next.

### Degenerate output

An opaque attempt whose per-channel RGB std falls below `WIS_FLAT_STD_MIN` (12.0) is
rejected and retried, and a request that exhausts its attempts this way fails as
`generation_failed` (retryable) rather than returning the plate.

This exists because a flat plate passes everything else. `ideogram-4` answers a tall aspect
with a grey placeholder reading "Image blocked by safety filter"; it is fully opaque, its
alpha metrics are perfect, every numeric gate passes it, and the content check finds no
subject to object to -- so it was accepted and returned as a finished background. Real
plates measure 40-55 on this statistic and that placeholder measures 7.8, so the threshold
sits with a wide margin either side.

Opaque layers only. Emissive `effects` and `front` layers are drawn on a black plate and
carry their content in the alpha, so they are legitimately near-uniform in RGB and are
exempt.

### Why the anime specialist is installed but not routed to

`animagine-xl-3.1` is ready on disk, and nothing routes to it. Bake-off on a real client
brief (Satoru Gojo, 993 chars of prose), same seed, both matted:

- **flux-2-dev @ 2 MP** -- correct character, correct hands, crisp cel shading.
- **animagine-xl-3.1 @ 832x1216** -- wrong character entirely: red hair, purple robe, no face.

The cause is structural. That brief is **217 CLIP tokens against SDXL's 77-token window, so
65% is silently discarded** -- every word describing what the character looks like falls past
the cliff, and the model draws from the scenery clause that survives. This is a hard limit of
the entire SDXL family, not one checkpoint, so routing would need a separate ~77-token prompt
budget rather than merely a tag dialect. Revisit only for a specialist with a modern text
encoder.

## Packs

`POST /v1/packs` takes one specification for every layer and returns a `pk_...` job id.
Poll `GET /v1/packs/{id}`, or register a `callback_url` and be told. Then fetch
`GET /v1/packs/{id}/package` once — a zip holding `background.png`, `effects.png`,
`foreground.png`, `front.png`, `preview.png` and `report.json`.

The prompts inside a pack are used verbatim. Prompt authoring stays with the client, where
a revision is a restart rather than a deploy on this box.

### Reference images in a pack

`reference_images` is a **pack-level** field (0-4, `b64` or `upload_id`), sent once rather than
per layer. Layers opt in with `use_references`, defaulting **on for `background` and
`foreground`, off for `effects` and `front`** -- a reference image is subject-bearing, so
conditioning an atmosphere layer on one is an instruction to draw the subject.

Reference-conditioned layers generate at `WIS_REFERENCE_BUCKET_PIXELS` (1 MP) rather than 2 MP,
because the references are appended to the transformer sequence and the 2 MP bucket has no
headroom left for them. Per-layer opt-in means only the conditioned layers pay that.

### The content check

`content_constraints: {"forbid_subjects": true}` — on by default for `effects` and `front`,
never for `foreground` — rejects a layer that contains a person, face or character. The
alpha gates cannot do this: they measure how much is drawn, never what it is, and a small
figure is cheap in alpha. It works by localising the densest 512x512 region of the alpha
plane, flattening it onto a mid-dark ground, and asking a small VLM one neutral question.

It needs the model pulled once on the host's Ollama:

```bash
curl -X POST http://127.0.0.1:11434/api/pull -d '{"model":"qwen2.5vl:3b"}'
ollama list | grep qwen2.5vl
```

It runs on the CPU with `keep_alive: 0`, so it never holds VRAM against the image pipeline.
If the model is missing the check does not reject anything — the layer comes back
`degraded` with `content check did not run (...)`, which is visible in `report.json` and in
the job `message`.

### Callbacks

Signed `X-Imagines-Signature: sha256=<hex>` over `<X-Imagines-Timestamp>.<raw body>`. With
`WIS_CALLBACK_SECRET` unset the HMAC key is the lowercase hex SHA-256 of the API key that
submitted the pack — this service only ever stores key hashes, so it cannot sign with the
key itself, and the consumer computes the same value from the key it holds.

Callback URLs must be `https` and resolve to a public address. Delivery retries with backoff
and gives up after `WIS_CALLBACK_MAX_ATTEMPTS`; the poll endpoint is always authoritative.

---

## Acceptance tests

```bash
BASE=https://imagines.abhinava.xyz KEY=wis_live_... ./scripts/acceptance.sh

SKIP_SLOW=1 ./scripts/acceptance.sh          # API surface only, no generation
TEST_RETENTION=1 ./scripts/acceptance.sh     # include the retention wait
```

Generated PNGs and the alpha report land in `./acceptance-output/`.

---

## Troubleshooting

**`/v1/health` says `unavailable`.** Read `detail`. Either the worker is down
(`docker compose logs worker`) or the weights are not fully downloaded (re-run
`pull_models.py`; it resumes).

**Jobs fail with `busy`.** The GPU ran out of memory. Models are unloaded automatically
and the job is retryable. If it recurs, lower `WIS_BUCKET_PIXELS` or keep
`WIS_MAX_CONCURRENT_JOBS=1`.

**`attempt to write a readonly database`.** The `data/` or `artifacts/` volume is owned by
another uid. Fix with:

```bash
docker run --rm -v "$PWD/data:/data" -v "$PWD/artifacts:/artifacts" \
  alpine chown -R "$(id -u):$(id -g)" /data /artifacts
```

**A layer keeps missing its alpha envelope.** The job still succeeds and returns the
closest attempt with `constraints_satisfied: false`; every metric is in
`artifacts[].alpha`. Raise `max_attempts`, or pass explicit `alpha_constraints` — any
field you set overrides the role default.

**A pack sits at `running` forever.** One of its layer jobs is stuck. `GET /v1/packs/{id}`
names each layer's `job_id`; `GET /v1/images/{job_id}` says what that layer is doing.

**Every overlay layer comes back `degraded` with "content check did not run".** The VLM is
not installed or Ollama is unreachable from the worker. Check
`curl http://127.0.0.1:11434/api/tags` and that `WIS_CONTENT_MODEL` names a model it lists.

**A callback never arrives.** `GET /v1/packs/{id}` carries `callback.state`,
`callback.attempts`, `callback.last_status` and `callback.last_error`. A `400` at submission
with `field: callback_url` means the URL was refused before the pack was created — it must
be https and resolve to a public address.

**The optional `/v1/vision/*` and `/v1/text/*` endpoints return `unavailable`.** They are
served by the host's Ollama, reached through `host.docker.internal`. Check
`curl http://127.0.0.1:11434/api/version` and that `WIS_VISION_MODEL` / `WIS_TEXT_MODEL`
name models `ollama list` reports. Note they share the GPU with generation: a call made
mid-render will be slow or fall back to CPU.

**A §9 endpoint returns `invalid_json_output` from a model that clearly works.** Reasoning
models (the qwen3.x family) put their answer in Ollama's `thinking` field and leave
`response` empty. The service sends `think: false` and falls back to reading `thinking`,
so this should not happen -- but a model whose template ignores both would need swapping
for a non-reasoning one.

**Plans from `/v1/vision/describe` are structurally valid but describe the image loosely.**
The configured VLM is doing its best. `gemma3:4b` is small; pull a larger vision model and
point `WIS_VISION_MODEL` at it for better plans.
