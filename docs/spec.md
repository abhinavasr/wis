# Wallpaper Image Service (WIS) — API v1

Implementation of the WIS v1 contract. This document travels with the service and is
served at `GET /v1/docs.md`. It is updated in the same change as any capability change.

Base URL: `https://imagines.abhinava.xyz`  ·  Prefix: `/v1`  ·  Transport: HTTPS only.

---

## 1. Authentication

Every endpoint except `GET /healthz` requires:

```
Authorization: Bearer wis_live_<random>
```

Keys carry ≥ 32 bytes of CSPRNG entropy, are compared in constant time, and are stored
only as SHA-256 hashes. Missing, invalid, expired and disabled keys all return the same
`401 unauthorized` — the message never distinguishes them.

CORS is disabled. There are no cookies and no browser login flow.

---

## 2. Conventions

- Bodies are `application/json; charset=utf-8`, except artifact downloads (`image/png`)
  and multipart uploads.
- Every response carries `X-Request-Id`; a client-supplied value is echoed.
- Timestamps are ISO-8601 UTC with milliseconds: `2026-09-02T18:40:54.185Z`.
- All errors share one shape:

```json
{
  "error": {
    "code": "invalid_request",
    "message": "height must be between 256 and 4096",
    "field": "height",
    "retryable": false,
    "request_id": "req_01J8Z..."
  }
}
```

`retryable` is authoritative. Retry with backoff only when it is `true`.

### Idempotency

`POST /v1/images` accepts `Idempotency-Key` (header wins over `client_request_id`).
A repeat within 24 h returns the original job with `200` instead of `202`, plus
`Idempotency-Replayed: true`. No second generation runs.

---

## 3. Endpoints

### `GET /healthz` — unauthenticated liveness

Returns exactly `{"ok":true}`. Leaks no version, model or GPU detail.

### `GET /v1/health` — readiness

Answered entirely from the job database and the worker's heartbeat. It never touches the
GPU, so it cannot queue behind generation. Measured p99 on this host: **~2 ms**.

`200` for `ok` and `degraded`, `503` for `unavailable`. The body always uses this schema:

```json
{
  "status": "ok",
  "version": "1.0.0",
  "uptime_seconds": 84213,
  "models": [
    { "id": "flux-2-klein-9b", "ready": true, "state": "ready", "loaded": false,
      "capabilities": ["text_to_image","image_to_image","transparent","multi_reference"] }
  ],
  "default_model": "flux-2-klein-9b",
  "warming": false,
  "queue": { "running": 0, "queued": 0, "capacity": 32 },
  "gpu": { "available": true, "name": "NVIDIA GeForce RTX 4090",
           "vram_total_mb": 24080, "vram_free_mb": 22993 },
  "limits": { "max_width": 4096, "max_height": 4096, "max_pixels": 8388608,
              "max_reference_images": 8, "max_job_seconds": 900 },
  "checked_at": "2026-09-02T18:40:54.185Z"
}
```

| `status` | Meaning | Consumer behaviour |
|---|---|---|
| `ok` | Ready to accept jobs now. | Proceed. |
| `degraded` | Accepting jobs but impaired (queue nearly full, low VRAM). `detail` set. | Proceed with a warning. |
| `unavailable` | Cannot serve jobs (worker down, no GPU, weights absent). `detail` set. HTTP 503. | Block and show the reason. |

**Additive field — `loaded`.** Models are loaded on demand and released after
`WIS_IDLE_UNLOAD_SECONDS` of idleness, so the GPU is free when nothing is rendering.
`ready` means *a job can be served* (complete weights on disk, worker alive);
`loaded` means *resident in VRAM right now*. A cold model is not an outage — it costs a
one-time warm-up of roughly 40–90 s on the first job. When the default model is ready but
cold, the body also carries `"warm_start": true`.

Readiness is keyed off a completion marker written only after a whole download finishes.
A partially downloaded model reports `unavailable`, never `ok`.

**Additive field — `state`.** `ready` is a boolean, and a consumer that finds the model it
wants missing has to choose between waiting for it and falling back to another one. Those are
opposite responses to "starting up" and "not installed", so the boolean alone forced a guess.
Each model also carries `state`:

| `state` | Meaning | Consumer behaviour |
|---|---|---|
| `ready` | Usable now. `ready: true`. | Proceed. |
| `warming` | Not usable yet, but expected to become ready on its own. | **Wait — do not fall back to another model.** |
| `unavailable` | Not usable, and nothing is coming. Weights are absent, or the worker heartbeat is stale. | Block, or fall back deliberately. |

`warming` today means a ComfyUI-backed model whose backend has not answered yet. Those
weights live in ComfyUI's library rather than the service's own, so readiness is "does the
backend respond", and ComfyUI takes **several minutes** to answer after a cold boot — during
which every `engine: comfy` model reads unready while the diffusers models are already
serving. A consumer that treated that as "unavailable" and substituted its fallback model
would silently draw a layer with the wrong model for the first few minutes after every
restart.

Top-level `warming` is `true` while any model is in that state. Note that `status` stays
`ok` when the default model can serve, because the service genuinely can — use `state` and
`warming` for the wait-or-fall-back decision, not `status`.

### `GET /v1/models`

Reports each model's capabilities, sizing behaviour, defaults, and — honestly — its
transparency strategy. See §5. This endpoint is the authority on which models exist and what
each accepts; the table below is a guide to it, current at 2026-12-28.

#### Image models

| `id` | References | `negative_prompt` | Measured time | Notes |
|---|---|---|---|---|
| `flux-2-klein-9b` | yes | ignored | 12 s at 1344×2992 | The service default. `flux-2-klein-9b-comfy` is the same model on ComfyUI. |
| `flux-2-dev` | yes | ignored | 156–195 s per attempt at 1344×2992 | Drawn at ~1 MP when references are attached, ~2 MP otherwise. |
| `minimax-h3-image` | ≤ 16 | ignored | 13–16 s at 1024²–2048²; 48 s for one reference job | Strong identity from a reference. Name references in the prompt as `<Picture 1>`, `<Picture 2>`, … in the order sent. |
| `qwen-image-2.1` | ≤ 10 | **honoured** | ~15 s at 1 MP, warm | Generates and edits. |
| `qwen-image-2.1-turbo` | ≤ 10 | ignored | ~10 s at 1 MP, warm | 8 fixed steps; `steps` and `guidance` have no useful range. |
| `qwen-image-2512` | none | **honoured** | 58 s at 1344×2992 | Text to image only. |
| `qwen-image-edit-2511` | ≤ 3 | **honoured** | ~155 s at 1344×2992 | An edit model: it tends to preserve what the reference shows. |
| `nemotron-image` | none | ignored | ~30–42 s | Text to image only, for crowded scenes. Drawn at ~1.1 MP or less, then resized. |
| `flux-1-dev` | one, as an init image | **honoured** | 84–99 s at 1344×2992 | Further references are not used. |
| `ideogram-4` | none | ignored | ~30 s | **Not for tall canvases:** refuses aspects beyond about 1:1.5. Non-commercial licence. |

Times are single measurements on this host, excluding queueing and, unless stated, matting
and content checks. A cold model adds its load time.

**The service cap applies on top of the model's.** A request carries at most
`limits.max_reference_images` references (`/v1/health`, currently 8), even on a model that
could take more. Exceeding either limit is a `400`, never a truncation.

`flux-1-schnell`, `animagine-xl-3.1` and `sdxl-base-1.0` are registered but `unavailable` on
this host (weights not installed). Video models are in §8b.

### `POST /v1/images` — create a job

`202 Accepted` with the job. Accepts `application/json` or `multipart/form-data`
(a `request` part plus one or more `reference` file parts, matched by order).

| Field | Type | Required | Rules |
|---|---|---|---|
| `model` | string | no | Defaults to `WIS_DEFAULT_MODEL`, currently `flux-2-klein-9b`; read `default_model` from `/v1/health` rather than assuming. Unknown → `400 model_not_found`. |

**Model choice belongs to the caller, and the service overrides it in exactly two cases.**
Both are reported. `model` on the job is always the model that actually ran; two additive
fields appear **only when the service did not use what was asked for**, so their absence means
the caller's choice stood and nothing has to be compared:

| Field | Type | Meaning |
|---|---|---|
| `requested_model` | string | The model the caller asked for, when it was not the one used. |
| `service_notes` | array of strings | What the service decided on the caller's behalf, and why. |

`service_notes` also carries **unrecognised fields**. A key this endpoint does not read is
accepted and then does nothing, and a request whose field was ignored produces a wrong picture
rather than an error — the failure shape that has cost this integration five separate
debugging sessions, `use_reference` for `use_references` being the cheapest way to hit it. The
key is still ignored, but it is named:

```json
"service_notes": ["unrecognised field(s) ignored: use_reference; nothing reads them, so anything they were meant to configure did not happen"]
```

Unknown keys are reported rather than refused, so a caller sending a field this service has not
heard of yet is never broken by it. **All three levels are checked**: the `POST /v1/images`
body, the pack body, and each pack layer — layer notes ride on that layer's entry in the
report, pack-body notes on the pack itself. A typo like `callbackUrl` for `callback_url` is
worth catching precisely because its silent form is a pack that never calls anyone back.

Both are present from the `202` onward rather than only in the finished `message`, so a caller
learns their model was substituted before waiting for the job. On a pack they appear on the
per-layer entry of the report as well as on the layer's job.

| Case | Behaviour |
|---|---|
| The requested model cannot serve *this* request — references attached to a model without `multi_reference`/`image_to_image` | Served with a model that can; note explains why. Silently ignoring the reference generates the layer from the prompt alone, which on a `foreground` layer returns a stranger. |
| The requested model is `unavailable` — weights absent | Served with `default_model`; note explains why. |
| The requested model is `warming` | **Not substituted.** The job queues and waits. |

That last row is deliberate. A ComfyUI-backed model reads unready for several minutes after a
cold boot, and substituting there would quietly run the job on a different model than the
caller's routing rule chose — the exact defect the routing exists to prevent. If nothing
available can serve the request, it is `400 invalid_request` rather than a silent downgrade.
There is no routing on `layer_role`: the service never picks a model because of what a layer
is for.
| `prompt` | string | **yes** | 1–8000 chars, non-empty after trim. |
| `negative_prompt` | string | no | ≤ 8000 chars. |
| `width`, `height` | int | **yes** | 256–4096 each, `w*h ≤ 8388608`. Returned exactly. |
| `background` | enum | no | `opaque` (default) or `transparent`. |
| `layer_role` | enum | no | `background`\|`effects`\|`foreground`\|`front`. Unknown values ignored, not an error. Stating one also applies the role's reference policy (§10.1): on `background`, `effects` and `front` any `reference_images` are withheld and reported as `references_withheld`. **Omitting it keeps the references** — a request with no role is a plain image, not a pack layer, and is conditioned on whatever it was given. That is deliberate, not an accident of the lookup, and may be depended on. |
| `format` | enum | no | `png` only. Otherwise `400 unsupported_format`. |
| `n` | int | no | 1–4, default 1. Each result is a separate artifact. |
| `seed` | int | no | 0–2^53-1. Omitted → chosen randomly and reported. |
| `steps`, `guidance` | number | no | Clamped to the model's safe range; effective values reported. |
| `reference_images` | array | no | 0–8 (`limits.max_reference_images` on `/v1/health`), and no more than the model accepts (`max_reference_images` on `/v1/models`). Each: `b64` (raw base64, no `data:` prefix) **or** `upload_id`, plus `mime`, optional `weight` (0–1, default 0.7), optional `role` (free text describing the picture), optional `id` (short string, how a pack layer selects this one), optional `kind` — `subject` \| `scenery` \| `palette`, **default `subject`**. An unknown `kind` is a `400`: the value decides whether a subject-free layer may be conditioned at all, so a typo falling back to the default would quietly re-refuse the conditioning you asked for. |
| `use_references` | bool | no | Whether the attached `reference_images` condition this request. **Boolean only on this path** — the list-of-ids form is `/v1/packs` only (§10.1), where references live on the pack and a layer must say which ones it sees. Here the references are attached to this request, so you send exactly the ones you want and a boolean says everything an id list would. An array is `400 invalid_request`. |
| `alpha_constraints` | object | no | See §4. Only meaningful when `background` is `transparent`. |
| `content_constraints` | object | no | See §4.3. `forbid_subject` (name one hero) and `forbid_prominent_subjects` are valid on **opaque** layers too — that is the background-plate case. Every other key is transparent-only and is `400 invalid_request` on an opaque request. |
| `max_attempts` | int | no | 1–5, default 2. Internal generations spent satisfying the envelope. |
| `client_request_id` | string | no | ≤ 128 chars. |
| `priority` | enum | no | `low`\|`normal`\|`high`, default `normal`. |
| `metadata` | object | no | ≤ 2 KB serialized. Echoed back untouched, never interpreted. |

### Reference conditioning, as fields rather than prose

Every job body and every pack layer report entry carries `references_applied` and
`references_withheld` **always** — the other three appear when they have something to say:

| Field | Meaning |
|---|---|
| `references_applied` | How many reference images actually conditioned this job. `0` is an answer. |
| `references_withheld` | How many were supplied and not applied. |
| `references_withheld_reason` | `overruled` (the role guard, §10.1) or `not_default_for_role`; `null` when nothing was withheld. |
| `references_selected` | The reference ids this layer asked for. **`/v1/packs` only**, and only when the layer selected by id — on `/v1/images` there is no id list to report and the field is absent, not empty. |
| `reference_images` | What the job was conditioned on — `id`, `kind`, `role`, `weight`, `mime`, dimensions. Metadata only; the image bytes are never echoed back. |

These are counts and not sentences on purpose. Before they existed the only way to answer "was
my reference applied?" was to match text against `message` — which carries every decision at
once — and the note `reference_images[].weight was not applied`, a fact about an inert *field*,
reads exactly like a withheld image. That produced four false reports in a day for one caller.
**Do not parse `message` for decisions.** It is for a human reading a job; every decision it
mentions has a field.

There is deliberately **no `image_url` field**. Reference images arrive as base64 or
multipart only; a client-supplied URL is refused with `400 invalid_request` rather than
fetched. Fetching one would be an SSRF hole into this host's network.

`?wait=true` may return `200` with a finished job if it completes within **90 s**. It never
returns an error for a slow job — it falls back to `202`. Polling is always valid.

**The 90 s cap is set by the transport, not by this service.** The only route in is a
Cloudflare tunnel, and the edge cuts a single HTTP request at roughly 100 s with a `524`.
A longer wait therefore does not fall back to `202` as promised — it dies at the edge and the
caller gets a Cloudflare error page instead of a job. For anything at the real canvas size,
which now takes ~181 s per layer, `?wait=true` cannot succeed at all: submit async and poll,
or use a pack callback (§10.4).

Response headers include `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`.

### `GET /v1/images/{job_id}` — poll

`status` lifecycle: `queued` → `running` → `succeeded` | `failed` | `cancelled`.
`progress` is 0–100 and advances during generation.

```json
{
  "id": "img_...", "status": "succeeded", "progress": 100,
  "message": "2 attempt(s); alpha constraints satisfied",
  "created_at": "...", "started_at": "...", "finished_at": "...",
  "model": "flux-2-dev", "seed": 918273645, "steps": 28, "guidance": 4.0,
  "attempts": 2, "client_request_id": "...", "metadata": { },
  "artifacts": [{
    "id": "art_...",
    "url": "/v1/images/img_.../artifacts/art_...",
    "content_type": "image/png",
    "width": 1344, "height": 2992, "bytes": 4382911,
    "has_alpha": true, "sha256": "9ba5de...",
    "alpha": { "strategy": "matting", "mean": 0.184, "visible_coverage": 0.212,
               "strong_coverage": 0.196, "opaque_coverage": 0.171,
               "border_alpha_mean": 0.004,
               "bbox": {"x1":212,"y1":498,"x2":1121,"y2":2733,"w":909,"h":2235},
               "full_canvas_bbox": false,
               "fake_transparency_coverage": 0.004,
               "dark_frame_coverage": 0.0,
               "constraints_satisfied": true }
  }]
}
```

An unknown job id, one belonging to another key, or one past retention is `404 not_found`.

### `GET /v1/images/{job_id}/artifacts/{artifact_id}` — download

`200 image/png` with `Content-Length`, `Content-Disposition: attachment`, `ETag` (the
sha256) and `Cache-Control: private, max-age=3600`. `HEAD` and `Range` are supported;
`If-None-Match` returns `304`. Requires the same auth as everything else.

### `DELETE /v1/images/{job_id}` — cancel

Cancels a `queued` or `running` job and frees the GPU slot. Returns `200` with the job
body. Cancelling a terminal job is a `200` no-op.

**`?purge=true`** (added 2026-12-15) also deletes the job, its artifacts and its reference
images as soon as it is terminal, instead of keeping them for the 24 h retention, and answers
`{"id", "status", "purged": true}`. A job still running when the cancel's short wait ends is
not purged (`purged` absent; the job body comes back); the retention sweep removes it later.
The Batiyao AI Engine calls this after downloading every artifact, because it promises to
delete a person's content on delivery. For a video job use this same path,
`DELETE /v1/images/{id}?purge=true`; the `/v1/videos/{id}` alias only cancels.

### `POST /v1/packs` — whole-pack generation

See §10. One request describing every layer of a wallpaper, all checking and
retrying done on this box, one package back, and an optional signed callback
carrying a job id.

### `POST /v1/uploads` — reference upload

`multipart/form-data` with a `file` part, or a raw body with an `image/*` Content-Type.
`201` → `{ "upload_id", "bytes", "mime", "width", "height", "expires_at" }`.
Uploads expire after 6 h or when their last job completes.

---

## 4. The transparency contract

When `background` is `transparent` the PNG is 8-bit RGBA with a genuine, varying alpha
channel. Empty regions are exactly `alpha = 0`. No checkerboard is ever painted into the
pixels. There is no backdrop, gradient, vignette or cast shadow. Edges are anti-aliased
and colour-decontaminated, so there is no white or grey halo.

### Server-side self-validation and internal retry

Every attempt is measured before it is reported as success, and a failing attempt is
retried on the GPU rather than across the network.

| Metric | Definition |
|---|---|
| `mean` | mean(alpha)/255 over all pixels |
| `visible_coverage` | fraction with `a > 8` |
| `strong_coverage` | fraction with `a > 64` |
| `opaque_coverage` | fraction with `a > 200` |
| `border_alpha_mean` | mean(alpha)/255 over a border ring of `max(16, round(min(W,H)*0.025))` px |
| `bbox` | bounding box of `a > 8` |
| `full_canvas_bbox` | `bbox.w ≥ 0.92*W` **and** `bbox.h ≥ 0.92*H` |
| `fake_transparency_coverage` | of pixels with `16 < a < 245`, the fraction that are neutral-light (`|r-g|<24`, `|g-b|<24`, `r>118`) or checker-cyan (`g>130`, `b>130`, `r<190`, `|g-b|<55`) |
| `dark_frame_coverage` | of pixels within `max(12, round(min(W,H)*0.018))` of the bbox edge, the fraction that are `a>180` and `r,g,b<38` |
| `dark_frame_edges` | the same reading split into `top`, `bottom`, `left`, `right`. The bands are disjoint: `top`/`bottom` are full-width, `left`/`right` are the flanks over the **upper half** of the bbox. This is what the gate judges — see below |

Role envelopes (defaults; any explicit `alpha_constraints` field overrides the table):

| Metric | `foreground` | `effects` | `front` |
|---|---|---|---|
| `mean` min | 0.015 | 0.0015 | 0.0004 |
| `mean` max | 0.55 | 0.16 | 0.06 |
| `mean` max when `full_canvas_bbox` | 0.32 | 0.045 | 0.022 |
| `visible_coverage` max | 0.78 | 0.48 | 0.30 |
| `strong_coverage` max | 0.68 | 0.24 | 0.14 |
| `opaque_coverage` max | 0.50 | 0.06 | 0.035 |
| `border_alpha_mean` max | 0.035 | 0.022 | 0.018 |
| `dark_frame_coverage` max | 0.06 | 0.025 | 0.025 |
| `fake_transparency_coverage` max | 0.22 | 0.10 | 0.08 |

Additional constraint keys accepted for the stricter subject envelope:
`bbox_area_min`, `bbox_area_max`, `bbox_height_min_frac`, `bbox_height_max_frac`,
`bbox_width_min_frac`.

Every metric is reported in `artifacts[].alpha` whether or not the constraints were met.
If no attempt satisfies the envelope, the closest attempt is returned with
`constraints_satisfied: false` and `status: "succeeded"` — the consumer decides whether a
near-miss is publishable. The job only fails with `422 alpha_constraints_unmet` when every
attempt was unusable (effectively opaque with a full-canvas bbox, or entirely empty).

**`fake_transparency_coverage` never rejects a layer on its own.** Legitimately grey-white
content — rain, mist, fog, snow, ash — scores 0.15–0.21 against ceilings of 0.08–0.10 and is
correct. Exceeding this ceiling only counts as a violation when corroborated by plate
evidence: `border_alpha_mean` or `opaque_coverage` also over their bound, a **positional**
`dark_frame` conviction (below), `mean > 0.30`, or a full-canvas bbox **on a layer dense enough to be a plate**
(`mean ≥ 0.05`). Uncorroborated, it is reported as an **advisory** on the attempt — visible in
the pack report and excluded from both the reject decision and the retry steering, so it
cannot silently push a correct layer around.

**`dark_frame_coverage` convicts by POSITION, not by its aggregate.** The metric exists to
catch an opaque backdrop that survived matting. The aggregate ratio over the whole ring around
the bbox cannot do that, and measurement says it never once did:

| job | aggregate | top | bottom | left | right | old verdict |
|---|---|---|---|---|---|---|
| `img_qkadzf663nu53lwhetoallrk7h` | 0.1292 | 0.0000 | 0.4230 | 0.0000 | 0.0000 | rejected |
| `img_xdmlrpzjbkixqksde7yf3kqkzj` | 0.1042 | 0.0000 | 0.3509 | 0.0000 | 0.0000 | rejected |
| `img_lbyr5qxp3mqcb3hfrym2suupjf` | 0.0956 | 0.0000 | 0.2919 | 0.0000 | 0.0000 | rejected |
| `img_ab32wow5a5g5azdu26lpm7rpar` | 0.0920 | 0.0000 | 0.2938 | 0.0000 | 0.0000 | rejected |
| `img_76xmbvd5ib2g5pzp3bal5vbeka` | 0.0533 | 0.0000 | 0.1560 | 0.0000 | 0.0000 | passed |
| `img_kratuxhzlvcwv6g6cndkklsw7u` | 0.0112 | 0.0002 | 0.0513 | 0.0000 | 0.0000 | passed |

Top edge `0.0000` on every row, **passing and failing alike**. A backdrop that survived matting
sits behind the subject everywhere except the floor, so it darkens the top first and both
flanks with it. Darkness confined to the bottom is the subject standing on something — a
plinth, a contact shadow, lit ground. The last row is the control: a layer that *passes* the
aggregate has the same signature as the ones that fail, only smaller, so both sides of the
threshold were being sorted by plinth size. The rule now:

- the **top** edge alone convicts — only a backdrop darkens it;
- **both flanks** together convict — a backdrop reaches down both sides;
- the **bottom** never convicts, alone or at any magnitude.

The flanks are measured over the **upper half** of the bbox, the part a backdrop must occupy
and a base cannot reach. Measured on the cut-out above: over the full bbox height the flanks
read 0.0704 / 0.0701 against a 0.06 bound — the plinth again, since the top eight of ten slabs
down those flanks are entirely empty and all the darkness is in the bottom two. Over the upper
half, 0.0000.

There is no aggregate backstop: a layer dark on every edge already has a dark top, so a
backstop could not change an outcome, and dead code shaped like a safety net is worse than
none. `dark_frame_coverage` stays on the record, and an aggregate over its ceiling with no
convicting edge is reported as an **advisory** naming the bottom edge as the cause.

The trade this makes explicit: a backdrop confined to the lower half is indistinguishable from
a plinth by geometry and is let through. That is the same trade the bottom edge already makes,
and it is the right way round — the cost of the old rule was rejecting correctly matted
subjects, the caller retrying, and the gate rejecting them again, a full generation on the card
per turn. The worst case measured was not a pack layer at all but a subject cut-out, so the
false positive was degrading the reference that carries identity into every layer downstream.

That density qualifier is not a detail. A full-canvas bbox on its own is *not* plate evidence,
because sparse weather spans the canvas by nature — rain, mist, ash and snow are supposed to
reach every edge. A real client effects layer was rejected on exactly that reading:
`fake_transparency 0.5059` with `mean 0.0064`, `border 0.0029`, `opaque 0.0026` and
`dark_frame 0.0` — 0.6 % alpha, i.e. scattered rain, with every direct plate signal at zero.
It cost a full ~180 s generation attempt, and the retry was the same content at `0.4270` which
passed only because its bbox happened to fall short of the canvas edge. That is a coin flip,
not a judgement.

**Whichever ceiling rejected the layer is the one the retry is measured against.** Each
violation carries the *effective* bound, after the full-canvas tightening. A layer at 0.0494
against the 0.045 full-canvas ceiling is 110% of its budget and the next attempt is asked for
less; judged against the flat 0.16 ceiling it would look like 31% of budget and be invited to
try a fresh composition instead, which is how a retry sequence ends up running
0.0494 → 0.0551 → 0.0642, denser every time.

**Diagnostic extra:** `fake_transparency_pixel_frac` reports the same numerator over the
whole canvas rather than over the semi-transparent band. See the deviations note in §5.

### 4.3 Content constraints — the check the alpha envelope cannot do

```json
"content_constraints": { "forbid_subjects": true }
```

Meaning: **this layer must contain no person, face, character, animal, building or
scenery** — only loose material. It is measured and retried internally exactly the way the
alpha envelope is, and reported in the same place:

```
"3 attempt(s); attempt 1 rejected: content constraint (contained a person); alpha constraints satisfied"
```

#### `forbid_subject` — one named hero, on the opaque plate

```json
"content_constraints": { "forbid_subject": "Krishna, blue-skinned deity with a flute" }
```

Meaning: **this layer must not contain the subject named here.** It is a different question
from `forbid_subjects`, not a weaker one, and the two are deliberately not unified:

| | `forbid_subjects` (plural) | `forbid_subject` (singular) |
|---|---|---|
| Layer | transparent overlay | **opaque** plate (also allowed on a transparent layer) |
| Forbids | any subject at all | the one subject you name |
| Question asked | neutral, names nothing | names your subject verbatim |
| Where it looks | densest tile of the alpha grid | centre band, 70% x 67% of the canvas |

The defect it exists for: a pack whose background plate contains a full second rendering of
the hero that the foreground layer then draws again on top — the character appears twice in
the finished wallpaper, once flat and once parallaxing.

Three things about it are the opposite of the rules above, and each was measured rather
than assumed:

- **The question must name the hero.** The neutral question returns `false` on a plate
  containing a hero *horse* — correctly, since it asks about people — and `true` on a
  street plate that is supposed to have pedestrians in it. Naming the hero scored 4/4 on
  the plates that shipped this defect where the neutral question scored 1/4.
- **The alpha localiser has nothing to localise.** The plate is opaque, so every tile of
  the density grid is equally full and its argmax is noise. The tall centre band is where a
  duplicated hero lands.
- **Attribute mismatch must loosen the question, not void it.** A plate that drew a
  *different* girl in the hero's role is still two characters in the wallpaper. Asked for a
  literal match, the model answered `false` on exactly that plate because the hair colour
  differed; the question therefore asks for the named subject "or any figure closely
  matching that description".

#### `forbid_prominent_subjects` — any character, on the opaque plate

```json
"content_constraints": { "forbid_subject": "girl with headphones, silver hair",
                         "forbid_prominent_subjects": true }
```

Meaning: **this plate must contain no prominent character at all** — distant pedestrians in
a street are fine, a figure standing centre-frame is not.

It exists because `forbid_subject` is precise by design and therefore has a hole: a plate
that drew a *different* character in the hero's slot is still a wallpaper with two
characters in it, and the named question answers `false` on it — correctly, and uselessly.
Measured: on a plate the named gate passed, the named question said "no hero" 5 times out of
5 while this one said "character" 4 times out of 4, and both stayed silent on a clean
scenery control.

Send both to close the gap. Each question costs its own vision pass (~11 s), they are asked
named-first, and the first hit stops the rest — so a rejection costs one pass, and a clean
plate costs two.

Send the subject description alone — `"Krishna, blue-skinned deity with a flute"` — not a
sentence about the layer. Omit the key entirely when there is no hero to name: an absent
key means no check, and an empty string is rejected rather than treated as one.

Fail-open, in both directions. A check that could not run (no vision runtime, model not
installed) never rejects. A plate that still contains the subject after every attempt is
**returned rather than failed** — losing a whole pack to a blunt check that can be wrong
about a crowd scene is worse than shipping a layer the consumer gates itself — with
`content_satisfied: false` and a `message` saying so.

**Why the alpha gates cannot do this.** They measure *how much* is drawn and can never
measure *what* it is. Two layers that shipped with the entire hero character in them passed
every numeric gate — an effects layer at alpha mean 0.0774 against a 0.16 ceiling, and a
front layer at 0.0384 against 0.06. A small figure is *cheap* in alpha: the least detectable
thing by measurement and the most obvious thing to a human looking at the wallpaper. A
statistical detector does not close the gap either — tiled alpha concentration on
known-good and known-defective layers overlaps completely, because "dense cluster of storm
energy" and "dense cluster shaped like a person" are the same number.

**How it is implemented.** Tiled alpha concentration is an excellent *localiser* even though
it is a useless classifier, so it is used as one:

1. The alpha plane is reduced to a coarse grid (16 × 36 by default, an area-average block
   reduction — the same thing `ffmpeg alphaextract,scale=16:36:flags=area` computes).
2. A 512 × 512 crop is taken centred on the densest tile, flattened onto a flat mid-dark
   ground (`#3a3a44`) — the layer is mostly transparent and the model must be able to see it.
   On a canvas narrower than the crop the crop is clamped to the shorter side so it stays
   square.
3. A small vision-language model is asked exactly: *"Is there a person, face, or character in
   this image? Return ONLY JSON: `{"person": true or false}`"*.

Two properties of that question matter more than the model behind it. **Framing decides the
answer**: asked about the full 1344 × 2992 plate, where the figure occupies ~15% of the
frame, models answer "nothing here"; asked about the densest crop, the same models identify
it immediately. And **the question names nothing it is looking for**: a question that lists
what the layer *should* hold gets that list recited back as a description of every image,
including the one with a face in it.

**When it runs, and what it costs.** Only on an attempt that has already satisfied the alpha
envelope — a layer being regenerated anyway is not worth ~25 s of CPU. The model is run
with `num_gpu: 0` and `keep_alive: 0`, so it is never resident and never competes with the
image pipeline for the card. Configure it with `WIS_CONTENT_MODEL` (default
`qwen2.5vl:3b`); `WIS_CONTENT_CHECK=false` disables the check service-wide.

**When the checker cannot run** — no vision runtime, model not installed, invalid output —
the attempt is **not** rejected. A checker that cannot see is not evidence of a defect. The
job still succeeds, `content.checked` is `false` with the reason, and the job `message` says
`content check unavailable: …`. In a pack that layer is reported `degraded` (§10.3), so the
consumer's own independent pass over what ships stays the backstop it is meant to be.

**When every attempt fails the check**, the closest attempt is still returned — the same
policy as an alpha near-miss, so the consumer decides — with `content_satisfied: false` and
a `message` saying a subject is present. In a pack the layer is `degraded` and the pack is
`partial`.

### Opaque output

An `opaque` request returns a fully opaque PNG (alpha mean ≥ 0.98; an 8-bit RGB PNG with
no alpha channel at all).

---

## 5. Sizing and transparency strategy

### Exact dimensions

The returned PNG is exactly `width` × `height`. Requests like 1344×2992 (aspect 1:2.226)
sit far outside any diffusion training bucket, so generation happens at the aspect-matched
bucket nearest `WIS_BUCKET_PIXELS` and is then upscaled with Real-ESRGAN to the exact
requested geometry. There is no centre-crop and no letterboxing.

This applies to every diffusion model whatever its own maximum: at 1344×2992 they draw at
992×2208, so `minimax-h3-image`'s higher native resolution is not used on that canvas. The
exceptions draw smaller: `flux-2-dev` with references (~1 MP) and `nemotron-image`.

**The default is 2 MP, raised from 1 MP on 2026-09-03.** Measured on a 1344×2992 plate with
prompt and seed held fixed:

| | 1 MP bucket | 2 MP bucket |
|---|---|---|
| generated at | 704×1568 | **992×2208** |
| upscale factor | 1.91× | **1.35×** |
| aspect error | 0.049 % | **0.017 %** |
| laplacian variance | 352 | **556** (+58 % real detail) |
| seconds per layer | ~120 | ~181 |

At 1 MP most of a 4 MP wallpaper's pixels were the upscaler's invention rather than the
model's: ink contours read soft and fine detail smears. The cost is ~50 % more wall clock per
layer. Peak VRAM is 21.7 GiB of 24.5 on the **subject** path, where BiRefNet-HR loads
alongside the transformer — headroom is real but not large, so raise `WIS_BUCKET_PIXELS`
further only after re-testing a transparent `foreground` job specifically, never on the
strength of an opaque one.

A model may declare `max_bucket_pixels`, and the generation bucket is clamped to it.
SDXL-family checkpoints are bucket-trained around 1 MP and degrade above it. Clamping fixes
the *area*, never the *aspect*: a bucket-trained model asked for 1:2.226 still produces
duplicated limbs. That is why such a model is documented for the isolated `foreground` cutout,
which is drawn at its own size and composed onto the canvas afterwards, and never for a
full-bleed background plate.

For transparent layers nothing important touches the canvas edge: a subject cutout is
composed inside a safe box that reserves a margin of `max(56, 5% of the short side)` plus
extra clearance at top and bottom for the phone clock and navigation bar. The renderer's
~52 px of parallax travel therefore cannot tear an element off the edge.

### `transparency.strategy` — reported as `hybrid`

Two routes, chosen by layer role. **No chroma keying is used anywhere.**

- **Subject layers** (`foreground`, and any transparent layer with no role) are matted
  with **BiRefNet-HR** at 2048 px. Alpha comes from the segmentation network, never from a
  colour test, so a subject sharing the backdrop's hue is still cut out correctly. Edge
  pixels are colour-decontaminated: for an observed `C = a·F + (1-a)·B`, the local backdrop
  `B` is estimated per-pixel from nearby fully-transparent pixels and the true foreground
  `F` is solved for. Measured recovery error on a synthetic composite is 2–5/255.
  RGB is then bled outward into transparent regions so bilinear sampling cannot pull a halo.

- **Emissive layers** (`effects`, `front`) are rain, glow, embers and bokeh — things no
  segmentation model can outline. They are generated as light on a black void and converted
  from additive to straight alpha: coverage is recovered from luminance and the colour is
  unpremultiplied. This is a premultiplied-to-straight conversion of emissive light, not a
  key: no colour range is thresholded and nothing is "removed".

### Fields that are accepted and then ignored, per model

Not every model honours every field, and a field that is silently dropped is
indistinguishable from a model that simply disobeyed it. Everything in this table is
**accepted, validated, and then discarded** before generation on the models listed; when
that happens the job `message` says so explicitly. Nothing here is an error.

| Field | Ignored on | Why |
|---|---|---|
| `negative_prompt` | `flux-2-dev`, `flux-2-klein-9b`, `flux-2-klein-9b-comfy` | FLUX.2 is guidance-distilled; `Flux2Pipeline` takes no `negative_prompt`. Verified by byte-identical output across `true_cfg` 2.0 and 1.0 on three seeds. |
| `negative_prompt` | `minimax-h3-image`, `qwen-image-2.1-turbo`, `nemotron-image`, `ideogram-4` | These sample without a negative pass. Put exclusions in `prompt` instead. The service's own negative conditioning is dropped with it. |
| `true_cfg` | every model in the two rows above | Only meaningful alongside a negative pass, which those pipelines do not have. |
| `reference_images[].weight` | every ready model that takes references, except `flux-1-dev` | Neither `Flux2Pipeline` nor the ComfyUI reference graphs have a `strength` parameter. A reference is **native conditioning at full weight** and there is no attenuation knob: `weight` is computed into a strength and then dropped. Do not tune it expecting a softer reference — withhold the reference instead (`use_references: false`). |

The general rule: the call is filtered against the pipeline's actual signature, so a field
the pipeline cannot take is dropped rather than crashing the job, and any drop that changes
the *output* rather than the bookkeeping is reported in `message`.

### Prompt handling

The caller's prompt is passed through verbatim; service conditioning is added around it,
never in place of it. If a prompt exceeds the text encoder's window it is compressed by a
local LLM (preserving the tail, where the layer role and "no background" instruction
usually live) and the job `message` says so. It is never silently truncated. Service-side
negative conditioning for transparent jobs (`checkerboard, white background, grey
background, studio backdrop, watermark, text, logo, border, frame`) is added on top of any
client `negative_prompt`.

---

## 6. Error codes

| HTTP | `code` | `retryable` | When |
|---|---|---|---|
| 400 | `invalid_request` | no | Schema/type/range violation. `field` is set. |
| 400 | `model_not_found` | no | Unknown `model`. |
| 400 | `unsupported_format` | no | `format` other than `png`. |
| 400 | `transparent_unsupported` | no | Transparent request on a model that cannot do it. |
| 400 | `invalid_reference_image` | no | Not a decodable PNG/JPEG/WebP, or over the dimension cap. |
| 401 | `unauthorized` | no | Missing/invalid/expired/disabled key. |
| 403 | `forbidden_network` | no | Source IP outside the allowlist. |
| 404 | `not_found` | no | Unknown job/artifact/upload, not owned by this key, or expired. |
| 409 | `job_not_cancellable` | no | Reserved; cancel prefers the 200 no-op. |
| 413 | `payload_too_large` | no | Body or reference image over the cap. |
| 415 | `unsupported_media_type` | no | Content-Type neither JSON nor multipart. |
| 422 | `alpha_constraints_unmet` | no | Every attempt was unusable (job-level `error`). |
| 422 | `invalid_json_output` | no | A §8 model would not emit valid JSON. |
| 429 | `rate_limited` | **yes** | Per-key rate limit. `Retry-After` sent. |
| 429 | `queue_full` | **yes** | Queue at capacity. `Retry-After` sent. |
| 503 | `model_loading` | **yes** | Model warming up. |
| 503 | `busy` | **yes** | No GPU capacity (includes GPU OOM). |
| 503 | `unavailable` | **yes** | Service not ready. |
| 504 | `timeout` | **yes** | Job exceeded the wall-clock cap. |
| 500 | `internal_error` | **yes** | Anything else. Detail is logged, not returned. |

Errors never contain stack traces, filesystem paths, model command lines or internal
hostnames.

---

## 7. Limits and data handling

- Concurrency: 1 running job globally, 1 per key (tuned to a 24 GB card running a 32B model).
- **Scheduling class, carried by the key.** Each API key has a class — `interactive`,
  `normal` (default) or `batch` — and it is a *floor* the request cannot climb above: a
  `batch` key that asks for `"priority": "high"` still sorts last. Caller-declared `priority`
  may only ever make a job less urgent, never more.

  A running job also **stands down** when something strictly more urgent is queued behind it:
  it is requeued (not failed, not cancelled — its references survive and it re-runs from the
  start), and the more urgent job takes the GPU. Up to 3 stand-downs per job, after which it
  runs to completion so a trickle of urgent work cannot starve it. Two jobs of the same class
  never displace each other, so ordinary traffic keeps plain FIFO behaviour.

  This exists because concurrency is 1 and a layer takes ~180 s: priority ordering alone only
  decides what starts *next*, so a long job that outranks nothing still head-of-line blocks
  everything behind it. On 2026-09-03 an operator's experiment did exactly that to a
  product's daily publish until the client timed out. Operator, backfill and experiment keys
  should be minted `--scheduling batch`.
- Queue depth 32; over capacity → `429 queue_full`.
- Rate limit 60 job creations per key per hour (token bucket).
- Per-job wall clock 900 s; on breach the job fails `timeout` and the GPU is freed.
- Request body ≤ 32 MB; each reference image ≤ 16 MB; reference decode cap 8192×8192.
- Artifacts and job records are deleted after 24 h. Uploaded reference images are deleted
  as soon as the job reaches a terminal state.
- Artifacts are downloadable only with a valid key, and only by the key that created the
  job (or an `admin` key). Another client's job id yields `404`, never `403`.
- Logs record job id, key label, model, dimensions, timings and outcome. Prompts are
  logged only when `WIS_LOG_PROMPTS=true` (default false). API keys are never logged and
  never echoed back.

---

## 8. Optional endpoints

Both return strict JSON: no markdown fences, no prose. Invalid JSON is retried internally
before the endpoint gives up with `422 invalid_json_output`.

### `POST /v1/vision/describe`

Request: `{ "image": { "b64": "...", "mime": "image/png" }, "prompt": "...", "model": "..." }`

Returns the `wallpaper_layer_plan_v1` object: `summary`, `subjectCount`, `subjects`,
`composition`, `style`, `palette`, `backgroundPlan`, `effectsPlan`, `foregroundPlan`,
`renderPlan`, `layerPromptAddendum`.

`backgroundPlan`, `foregroundPlan` and a `renderPlan` carrying real numbers for
`foregroundScale`, `foregroundBox` and `foregroundAnchorY` are mandatory: if the model
omits any of them the request is retried, and then fails, rather than being filled in with
a constant template. For a human subject that is not explicitly airborne the service
enforces `foregroundPivotY: 1.0` and clamps `foregroundAnchorY` into 0.82–0.90 so the
figure stands above the phone UI.

**`subjects` is always an array of objects**, each with all four keys present as strings:

```json
"subjects": [{ "name": "Silver-haired girl", "role": "hero",
               "description": "chin-length white hair, teal over-ear headphones",
               "where": "centre-left, middle vertical third" }]
```

The service normalizes it. A model that answers with a bare string, a list of strings or a
bare object is coerced into this shape, and an entry with no usable name is dropped rather
than emitted as an empty husk — so a consumer never has to branch on the shape or test for
key presence. This is a guarantee because it was not one: the same endpoint returned a
string, a list of strings and a list of objects on one day, and a consumer joining the list
got the literal `"[object Object]"`, which then reads as a hero term matching nothing and
silently costs the named plate check its question.

**`subjects` means characters only** — people, animals, creatures, robots. Scenery is never
a subject, and a landscape correctly returns `"subjects": []` with `"subjectCount": 0`.
Promoting scenery to fill the field is how an invented character reaches a published image.
`subjectCount` is forced to `0` whenever `subjects` is empty, and derived from the list
rather than defaulting to 1 when the model omits it.

**`renderPlan` values are plain numbers, never words.** The parallax fields are PIXELS of
shift at full tilt on a 1344x2992 canvas, range 0–34, never negative — not a 0–1 fraction.
The guidance bands the range by the depth actually visible in the reference, and measurement
confirms the model reads it rather than echoing the examples:

| reference | `foregroundParallaxX` | `foregroundParallaxY` | `foregroundBox` |
|---|---|---|---|
| extreme close-up, no depth planes | 2 | 1 | 0.95 |
| subject standing in a scene | 12 | 4 | 0.62 |
| deep street vista to a far horizon | 26 | 9 | 0.45 |

`foregroundParallaxY` is always smaller than X — about a third — because a phone tilts much
further left-to-right than top-to-bottom, and the effects values sit at roughly half the
foreground ones. An earlier revision topped out at 16, which is the consumer's own fallback
value, so the upper half of the range was unreachable and no wallpaper could move more than
the default did.

**`renderPlan` is authoritative for placement; `subjects[].where` is descriptive.**
`foregroundAnchorX` / `foregroundAnchorY` are the numbers to composite with. `where` is prose
about the reference image, for prompt-building and for a human reading the report — it is not
a second placement instruction. Two sources for one decision is how they silently disagree,
so there is exactly one: the anchors.

### `POST /v1/text/json`

Request: `{ "prompt": "...", "model": "...", "max_tokens": 800, "temperature": 0.8 }`
Response: `{ "json": { ... }, "model": "...", "tokens": { "prompt": 812, "completion": 143 } }`

### Prompt length on the LLM endpoints

Both endpoints cap the prompt at **`WIS_MAX_LLM_PROMPT_CHARS`, default 32000 characters**,
and the `400` names the ceiling and the length received rather than saying only "prompt is
too long".

This is a separate limit from `WIS_MAX_PROMPT_CHARS` (8000), which bounds an **image**
prompt. Until 2026-09-05 the image constant bounded these endpoints too, capping a model
with a 32k-token context at roughly 1240 tokens. That is worse than it sounds for any
caller with a retry loop: a base prompt that fits by a hair succeeds on attempt 1, and
every retry that appends a correction overflows — so the repair mechanism is precisely the
thing that cannot run, and the endpoint looks healthy from the server side throughout.

The cap is deliberately well below the context window: a large context costs VRAM on a card
the image pipeline also needs.

**Both endpoints echo `model`** — the model that actually answered, which is not necessarily
the one requested (see §3, model substitution). `/v1/vision/describe` returns it alongside
the plan fields.

---

## 8b. Video generation — `POST /v1/videos`

Undocumented until 2026-09-06, while `/v1/health` advertised the model and its
`image_to_video` capability. A consumer built against an inferred contract for two days and
attached its starting image as `reference_images: [{..., "role": "first_frame"}]`, which this
endpoint does not read — every one of those jobs generated from the prompt alone. That is what
this section exists to prevent, so it leads with the field that was guessed wrong.

**The starting image is a top-level `image` object.** Not a reference entry, and `role` is
never examined:

```json
{
  "prompt": "the statue breathing slowly, dust drifting in the light",
  "image": { "b64": "<raw base64, no data: prefix>", "mime": "image/png" },
  "length": 124,
  "width": 480, "height": 864
}
```

`reference_images` on this endpoint is a **`400 invalid_request`** naming `image` — *for a
model that does not read it*. It is not reported-and-ignored like an unknown key: an unknown
key changes nothing, whereas this one silently turns image-to-video into text-to-video at a
video's worth of GPU per attempt.

Omit `image` and the same endpoint is text-to-video. `prompt` is the only required field.

### The video models

| `id` | Needs | Output | Notes |
|---|---|---|---|
| `minimax-h3-i2v` (default) | `prompt` | silent, 24 fps | 0.4 MP buckets. Details below. |
| `minimax-h3-i2v-768p` | `prompt` | silent, 24 fps | Added 2026-12-17. Same fields as `minimax-h3-i2v`; buckets `768x1344`, `1344x768`, `1024x1024`; 8 steps. 212 s for 5 s at 1344x768. |
| `minimax-h3-ref2v` | `prompt` | native audio, 24 fps | References. Details below. |
| `minimax-h3-ref2v-turbo` | `prompt` | native audio, 24 fps | Added 2026-12-17. Same fields as `minimax-h3-ref2v`; 8 steps, 60 s against 102 s for 5 s at 480x864. Follows the prompted action less faithfully. |
| `wan2.2-i2v-lightning` | `image` | silent, fixed 16 fps | Added 2026-12-17. Up to 161 frames (10 s), on a `4k+1` frame grid. Buckets `1280x704`, `704x1280`, `960x960`. 169 s for 5 s, 520 s for 10 s. |
| `wan2.2-s2v` | `image`, one `reference_audio` | the driving audio, 16 fps | Its own section below. |
| `infinitetalk` | `image`, one or two `reference_audio` | the driving audio, 25 fps | Up to 60 s. Two clips = two speakers; `speaker_layout` is `left_right` (default) or `right_left`, `speaker_mode` is `sequence` (default) or `together`. |
| `wan-animate-2` | `image`, exactly one `reference_videos` | silent | Copies the video's movement onto the person in `image`. Up to 15 s. Optional `motion_prompt` describes the driving video. |
| `viggle-remake-swap`, `viggle-remake-edit` | exactly one `reference_videos` (24 fps), 1–4 `reference_images` | 24 fps | 90–345 frames on a `17n+5` grid. Optional `pins`: one source frame number per picture. |

`/v1/models` and `/v1/health` carry each one's `limits` and native buckets.

### The two MiniMax H3 checkpoints, and which fields each one reads

Added 2026-09-26. MiniMax H3 ships as two checkpoints and this service registers both (the `-768p` and
`-turbo` ids are the same two checkpoints with a speed LoRA).
They are separate ids rather than a flag, because they are a genuinely different capability
and they cannot be resident at the same time — 19.5 GB each on a 24 GB card, so asking for
one evicts the other.

| | `minimax-h3-i2v` (fl2va) | `minimax-h3-ref2v` (ref2va) |
|---|---|---|
| **Default** | yes | no — ask for it by id |
| Conditioning | `image` (first frame), `last_image` (last frame) | `reference_images` (≤ 9), `reference_videos` (≤ 3), `reference_audio` (≤ 3), and since 2026-12-17 `image` / `last_image` as anchored first / last frames |
| Addressed from the prompt | no | **yes** — `<Picture 1>`…`<Picture 9>`, `<Video 1>`…`<Video 3>`, `<Audio 1>`…`<Audio 3>`. The anchored frames are not numbered. |
| Audio in the output | **none.** Video-only latent, silent MP4 | **native stereo** — voice, effects and music, generated jointly |
| `max_length_frames` | 293 | 362 (~15 s; the node's trained range) |
| Native buckets | `480x864`, `864x480`, `640x640` | the same — see the VRAM note below |
| Negative prompt | not applied | not applied |

**A model refuses a field it cannot use rather than ignoring it.** Sending
`reference_images` to `minimax-h3-i2v` is the `400` above, now naming `minimax-h3-ref2v` as
where that field actually lives. `image` on `minimax-h3-ref2v` was a `400` until 2026-12-17
and is now accepted as an anchored first frame; on the `viggle-remake-*` models it is still a
`400`, because they have no first-frame input.

**References are refused when there are too many, never truncated.** The prompt addresses
them positionally, so dropping the tail of a ten-image request would leave `<Picture 10>`
pointing at nothing while the `202` still said the job was accepted.

**A reference the prompt does not name is applied, but weakly, and the `202` says so.**
`<Picture i>` tags are how this model resolves references; MiniMax's own guidance and
ComfyUI's template both say output degrades markedly without them. Untagged references are
*not* refused — they do condition the model — but a `service_note` points out that the prompt
names none of them. Nine attached pictures and no tags is almost always someone who has not
heard of the tags rather than someone who decided against them.

**The reference fields on the job row stay `references_applied: 0`** for both models (see
below). What was actually applied is reported in the finished job's `message` and in
`telemetry.video.references_applied` / `audio_references_applied`.

**`minimax-h3-ref2v` at the official template's resolution will not finish on this card.**
The template runs 1344x768 (0.98 MP). This is the same weight class that produced
`VRAM grow failed` at 1.03 MP, *plus* reference tokens riding through every sampling step, so
the 0.4 MP native buckets are the working sizes for that model — which is also what the operator's own
two ref2va workflows on this box are set to.

| Field | Type | Req | Notes |
|---|---|---|---|
| `prompt` | string | **yes** | The only required field. Non-empty after trim. |
| `image` | object | no | `{ b64, mime }`. Present → image-to-video; absent → text-to-video. Required by `wan2.2-i2v-lightning`, `wan2.2-s2v`, `infinitetalk` and `wan-animate-2`; refused by `viggle-remake-*`. |
| `last_image` | object | no | `{ b64, mime }`. The CLOSING frame; the model fills in the motion between it and `image`. Requires `image`, except on `minimax-h3-ref2v*`. **MiniMax H3 models.** |
| `reference_images` | array | no | Up to **9** × `{ b64, mime }`. **`minimax-h3-ref2v*`**, and 1–4 on `viggle-remake-*`. On ref2v, addressed from the prompt as `<Picture 1>`…, numbered in the order sent. |
| `reference_audio` | array | no | Up to **3** × `{ b64, mime }`, WAV/MP3/FLAC/OGG/M4A sniffed by content. **`minimax-h3-ref2v*`**, addressed as `<Audio 1>`…; the speech-driven models read it as the driving audio. |
| `reference_videos` | array | no | Up to **3** × `{ b64, mime }` on `minimax-h3-ref2v*`, addressed as `<Video 1>`…; exactly one on `wan-animate-2` and `viggle-remake-*`. |
| `ref_image_size` | string | no | `match` (default; scale references to the output's pixel area) or `max` (2048 px short edge — stronger identity, several times slower). **`minimax-h3-ref2v*`** only. |
| `upscale` | string | no | **Experimental, off by default (added 2026-11-21).** `latent`: 2× H3 latent upscale before decoding. `refine`: the same plus a short second sampling pass. The clip is generated at `width`×`height` and delivered at twice it; the artifact's `width`/`height` report the delivered size and a ref2v soundtrack is kept. Measured at 480x864, 124 frames: 105 s plain, 250 s latent, 280 s refine. The job unloads the worker's own resident image model first, because the 2× decode needs the whole card. The MiniMax H3 models. |
| `model` | string | no | Defaults to `minimax-h3-i2v`; read `/v1/health` for what is installed. |
| `length` | int | no | **FRAMES, not seconds.** Default 124. On the MiniMax models, snapped UP to the stride `5 + 17k` (so 5, 22, 39, … 124, … 293). Above `max_length_frames` is a `400` quoting the limit in frames and seconds. |
| `seconds` | number | no | An alternative to `length`, converted at `fps` and then snapped the same way. |
| `fps` | number | no | Default 24.0. |
| `width`, `height` | int | no | Multiples of 32, `w*h ≤ 2359296` — but see the ceiling below. **Ask for one of the model's native buckets**; for the default model `480x864`, `864x480`, `640x640`. |
| `negative_prompt` | string | no | **Accepted and not applied** — the model emits positive conditioning only. Says so in `service_notes`. |
| `callback_url` | string | no | **Accepted and not delivered** for video jobs; the callback machinery is pack-level. Says so in `service_notes`, and that note disappears when it works. Poll instead. |
| `seed`, `steps`, `guidance`, `priority`, `metadata`, `client_request_id` | | no | As on `/v1/images`. |

The `202` carries the job plus `length` and `fps` as they were actually snapped, so a caller
learns the produced length at submission rather than after.

**`max_pixels` is what the FORMAT allows, not what the card can do, and for video the gap is
large.** `2359296` is the format ceiling; in practice this model generates at its native
buckets and a request above the largest of them usually dies part way through with
`VRAM grow failed`. Measured 2026-09-06: `768x1344` — 1.03 MP, comfortably under the format
ceiling — failed after minutes with `SamplerCustomAdvanced: VRAM grow failed: 385355776 bytes`,
with `vram_free_mb: 390`. That was `minimax-h3-i2v`; for that size use
`minimax-h3-i2v-768p`, which lists it as a native bucket. A 20.9 GB model on a 24 GB card, the sampler wanting 385 MB more
than existed.

A request above the largest native bucket is **accepted with a `service_note` saying this**,
not refused. The true ceiling is somewhere between the bucket and the size that failed and
nobody has measured where; refusing on a guessed number would reject work this card can
actually do, and free VRAM here depends on what else is resident. The note arrives on the
`202`, before the minutes are spent, and the decision stays with the caller.

**The reliable route to a larger clip is to generate at a bucket and scale the result
yourself** — the same shape as the image models, which generate at the bucket nearest the
target and upscale.

**Running out of VRAM is `busy`, retryable, and says so.** A ComfyUI-backed job samples in
another process, so exhausting the card there arrives as backend text rather than as a Python
OOM — and was reported as `internal_error` with the raw string, indistinguishable from a broken
model. It is now `code: "busy"`, `retryable: true`, and the message names the size that failed
and the buckets to ask for instead. This applies to the image models on that backend too, not
only to video.

**The reference fields on a video job are always `references_applied: 0`,
`references_withheld: 0`.** The video path carries no reference list at all — those fields are
constant here, not an answer about your `image`. Whether the starting image was accepted is
answered by the absence of a `400` and by the job running as image-to-video.

### Speech-to-video — `wan2.2-s2v`

Added 2026-11-24. Wan2.2-S2V-14B (fp8_scaled) on the local ComfyUI: **one picture of a person
plus one speech or singing clip → a clip of that person saying/singing it, lip-synced.** The
MP4's soundtrack **is** the driving audio (trimmed to the clip's length and muxed in, in sync);
nothing is generated for the sound.

```json
{
  "model": "wan2.2-s2v",
  "prompt": "a young man speaks calmly to someone off camera, natural head movement",
  "image": { "b64": "<person picture>", "mime": "image/png" },
  "reference_audio": [ { "b64": "<speech clip>", "mime": "audio/mpeg" } ],
  "seconds": 7.0,
  "width": 480, "height": 864,
  "client_request_id": "..."
}
```

| Field | Notes |
|---|---|
| `image` | **Required.** The person (and their first look). Scaled and **centre-cropped** to `width`×`height`, so send a picture already framed at the output aspect with the face inside the crop. |
| `reference_audio` | **Required, exactly one** `{ b64, mime }` (WAV/MP3/FLAC/OGG/M4A, sniffed by content). Not addressed by `<Audio N>` tags. |
| `seconds` | Optional; **default = the audio's length**. Shorter uses the start of the audio. Longer than the audio is cut to the audio's length (with a `service_note`). Floored to the 16 fps grid; the `202` returns the exact `seconds` and `length` (frames). |
| `width`, `height` | The 0.4 MP buckets `480x864` (default), `864x480`, `640x640`. Only `480x864` has been measured. |
| `prompt` | Required. Describe the person, the manner (calm, singing, …) and the scene; the words come from the audio. |
| `steps`, `guidance`, `seed`, `negative_prompt` | Optional. Defaults 4 / 1.0 / 0. The negative prompt is wired in but does nothing at guidance 1.0 (ComfyUI skips the negative pass at cfg 1); a note says so. |
| `fps` | Fixed at **16** (the model's audio features are bucketed at 16 fps). Another value is ignored with a note. |

**400s, each naming the field:** no `image`; no `reference_audio` (or an empty array); more than
one clip; `length` (send `seconds`); `reference_images`, `last_image`, `upscale`,
`ref_image_size` (not applicable); audio whose length cannot be read; **more than 30 s** (after
the `seconds` cut); less than 0.5 s.

**Limits (measured on this card, 2026-11-24, 480x864):** max **30 s** per clip. The clip is
generated in 5 s chunks (77 frames each, `WanSoundImageToVideoExtend` for every chunk after the
first), so time is linear: **7 s took 98 s, 30 s took 335 s** (~14 s fixed + ~45 s per started
5 s chunk; a 5.2 s clip costs two chunks). ComfyUI's dynamic loading filled the card to
~23.9 GB of 24.5 GB (other tenants ~3 GB) with no OOM and no tiled-decode fallback; ComfyUI's
host RSS peaked at 4.7 GB. `/v1/health` lists the model with a `limits` object and `/v1/models`
carries `max_seconds`, `limits` and `fixed_fps`.

**How the graph is built** (copied from the operator's `WAN2.2_S2V.json`, i.e. ComfyUI's
`video_wan2_2_14B_s2v` template, 4-step lightning variant): shift 8, `uni_pc`/`simple`, 4
steps, cfg 1, chunk 77, `wav2vec2_large_english_fp16` audio encoder, `umt5_xxl_fp8` text
encoder, `wan_2.1_vae`. Deviations: the LoRA is the Wan2.1 I2V lightx2v cfg-step-distill
(the template's Wan2.2 t2v lightning LoRA is not on this box; ComfyUI reports its `img_emb.*`
keys and `patch_embedding` as not applied, as the template note warns for every lightning LoRA);
and the template's "double the first latent, drop N frames" fix drops 4 frames and replaces
the first one, instead of dropping "Batch sizes" frames — see `worker/workflows.py:build_wan_s2v`
for why that keeps frame *f* on audio frame *f*.

### Polling and cancelling a video job

A video job is an ordinary job row: same table, same status vocabulary, same artifact URL,
same ownership and retention rules. All four of these work:

| | |
|---|---|
| `GET /v1/images/{id}` | The job. |
| `GET /v1/videos/{id}` | Alias for it. |
| `DELETE /v1/images/{id}` | **Cancel.** The worker observes the flag and frees the GPU. |
| `DELETE /v1/videos/{id}` | Alias for cancel. |

There is no `POST /v1/{anything}/{id}/cancel` — not for videos and not for images. Cancellation
is `DELETE` on the job. Spelled out because a consumer tried the three `POST` spellings, got
`404` from each, concluded video jobs could not be stopped, and watched a minutes-long
generation it did not want run to completion. A capability reachable only by guessing the
right verb is barely better than an absent one, and a video is the most expensive thing this
box produces.

## 9. Versioning

The prefix is `/v1`. Additive changes (new optional fields, new endpoints) stay in `/v1`.
Any change to a response shape, a required field, an auth rule or an error code is
breaking and requires `/v2` plus notice.

### Deviations from the base contract, and why

1. **`transparency.strategy` is `hybrid`, not `matting`.** Subject layers use BiRefNet
   matting as specified. Emissive `effects`/`front` layers use additive-to-straight-alpha
   conversion, because a segmentation model cannot outline individual raindrops or bokeh.
   `hybrid` is an allowed value and is reported honestly so the consumer can decide about
   its legacy fallback path.

2. **`fake_transparency_coverage` denominator.** The contract's wording —
   "fraction of pixels with `16 < a < 245` that are neutral-light…" — is parallel to the
   `dark_frame_coverage` wording, which clearly scopes its denominator to the band it
   names. This service therefore scopes the denominator to the semi-transparent band.
   Because the alternative reading (fraction of the whole canvas) is plausible, the same
   numerator over the whole canvas is also reported as `fake_transparency_pixel_frac`.
   **Confirm which the consumer computes**; if it is the whole-canvas form, the gate should
   read `fake_transparency_pixel_frac` and this note will be removed.

3. **`models[].loaded` and `warm_start` added to health.** Required to report lazy loading
   and idle unloading honestly without calling a cold model an outage. Both are additive.

4. **`WIS_MAX_JOB_SECONDS` defaults to 900, not 600.** FLUX.2-dev at 4-bit takes ~90–150 s
   per layer, so a legitimate 3-attempt transparent job would otherwise trip the cap. The
   variable is configurable exactly as specified.

5. **Concurrency defaults to 1 global / 1 per key, not 2 / 1.** A 32B model at 4-bit peaks
   near 20.6 GB of the 24 GB card; two concurrent jobs would OOM.

6. **The callback signing key is derived from the API key, not the API key itself.** This
   service stores keys only as SHA-256 hashes and never holds the plaintext, so it cannot
   HMAC with the key. The HMAC key is the lowercase hex SHA-256 of the API key — a value
   the consumer computes from the key it already holds, so no new secret has to be
   provisioned. `WIS_CALLBACK_SECRET` overrides it with an out-of-band shared secret if you
   would rather not derive it. See §10.4.

7. **`callback_url` is constrained the way `image_url` is refused.** A client-supplied URL
   that this service then calls is the same SSRF surface as one it would fetch, so it must
   be `https`, must not carry credentials, and must resolve to a public address. See §10.4.

---

## 10. Whole-pack generation

One request describing every layer of a wallpaper. The service generates them all, applies
every check on the box where the pixels already are, retries internally when a layer fails,
posts a small signed notification carrying a **job id**, and serves one package.

**Why it exists.** Measured in production against the per-layer flow: one pack absorbed five
tunnel drops in a single run (7 s, 53 s, 57 s and two transfer failures); another burned five
of six download attempts on one layer. Small API calls succeed while ~4 MB artifact
transfers drop mid-stream, which points at a proxy read timeout rather than an outage. On
top of that, a rejected candidate used to cost a full multi-megabyte transfer of an image
that was then thrown away — a front layer can take four attempts. Under this endpoint only
the specification, the notification and the finished package cross the network.

**What stays with the client.** Prompt authoring and product policy. The prompts in a pack
are used **verbatim**: this service executes a specification, it does not write one. Prompt
strategy changes constantly and each revision is a client restart measured in seconds; if
prompt assembly moved here, every such iteration would become a deploy on the GPU box.

### 10.1 `POST /v1/packs`

```json
{
  "pack_id": "daily-20260903T104909Z-gojo",
  "canvas": { "width": 1344, "height": 2992 },
  "callback_url": "https://ai.abhinava.xyz/agent/wallpaper-callbacks/pack",
  "layers": [
    { "role": "background", "prompt": "...", "negative_prompt": "...",
      "background": "opaque", "attempts_max": 2 },
    { "role": "effects", "prompt": "...", "negative_prompt": "...",
      "background": "transparent", "output_format": "png", "attempts_max": 3,
      "alpha_constraints": { "fake_transparency_coverage_max": 0.35 },
      "content_constraints": { "forbid_subjects": true } },
    { "role": "foreground", "prompt": "...", "attempts_max": 3 },
    { "role": "front", "prompt": "...", "attempts_max": 3 }
  ],
  "composite": { "preview": true, "order": ["background","effects","foreground","front"] }
}
```

`202 Accepted` → the pack body of §10.3 with `"status": "queued"`.

| Field | Type | Required | Rules |
|---|---|---|---|
| `pack_id` | string | no | ≤ 128 chars. Echoed everywhere, and used as the idempotency key when no `Idempotency-Key` header is sent. |
| `canvas` | object | **yes** | `width`/`height`, same limits as `POST /v1/images`. Every layer is rendered at exactly this size. |
| `callback_url` | string | no | See §10.4. Omit it and the pack is poll-only. |
| `layers` | array | **yes** | 1–6 entries, one per `role`; a repeated role is `400`. |
| `composite.preview` | bool | no | Default `true`. |
| `composite.order` | array | no | Default `background, effects, foreground, front`, filtered to the roles present. |
| `model` | string | no | Applies to every layer; a layer may override it. |
| `priority` | enum | no | Applies to every layer. |
| `metadata` | object | no | ≤ 2 KB. Echoed, never interpreted. |
| `reference_images` | array | no | 0–8, same entry shape as `POST /v1/images` (`b64` or `upload_id`, `mime`, `weight`, `role`). **Pack level, uploaded once** — not repeated per layer. |

A layer takes the same fields as `POST /v1/images`, with these differences:

- `role` is **required** and is one of `background`, `effects`, `foreground`, `front`.
- `attempts_max` is the pack spelling of `max_attempts`; `output_format` of `format`. Both
  spellings are accepted.
- `background` defaults per role: `opaque` for `background`, `transparent` for the rest.
- `content_constraints` defaults to `{"forbid_subjects": true}` on `effects` and `front` —
  the layers where the defect this check exists for actually shipped. Send
  `{"forbid_subjects": false}` to turn it off. It is **never** defaulted on `foreground`:
  that layer *is* the character.
- `width`, `height`, `n`, `priority` and `client_request_id` are not accepted on a layer. The
  canvas and the pack own them.
- `reference_images` is **not** accepted on a layer either — it is a pack-level field, so a
  photo is sent once rather than four times. A layer opts in with `use_references`.
- `use_references` (bool **or a list of reference ids**) selects which layers are conditioned on
  the pack's reference images. Defaults: **`foreground` on; `background`, `effects` and `front`
  off.** `true` selects every reference the pack carries; `["plate"]` selects the ones whose
  `reference_images[].id` matches. All-or-nothing stopped being enough once references acquired
  kinds: a pack carrying a hero portrait *and* a subject-free location plate needs its
  background layer to see the plate and not the portrait, which no boolean can say.

  An id the pack does not carry, and a duplicated id within one pack, are both `400` — raised
  while the pack body is validated, before any layer job exists, so the pack is refused whole
  at submit with no GPU spent. Conditioning a layer on nothing, silently, is the failure shape
  this contract keeps paying for; and a `400` raised at layer 4 of 5 would be the worst of both.

  That default encodes a defect rather than a preference. A reference image is
  subject-bearing by definition — that is what it is for — so conditioning an *atmosphere*
  layer on a picture containing the hero is an instruction to draw the hero, and it is one of
  the vectors that put a whole character into a published effects layer.

  **A SUBJECT-BEARING reference may condition only the `foreground` role.** On the other three,
  `use_references` naming a selection that contains a `subject` reference is *overruled*, not
  honoured: the request is accepted, the layer is generated without conditioning, and the
  withheld references are reported as `references_withheld` with
  `references_withheld_reason: "overruled"`. It is not a `400` — a rejection would fail a whole
  pack rather than return one weaker layer, and losing the pack is the worse outcome.

  **A selection with no subject in it is conditioned on any role.** Declare
  `kind: "scenery"` or `kind: "palette"` on a reference that carries no subject and the guard
  does not apply to it — there is no subject in the conditioning to draw. `all`, not `any`: one
  hero portrait among four landscapes is the whole defect, because the model draws what it is
  shown and the other three do not dilute it. An entry with **no `kind` is treated as
  `subject`**, so nothing already in flight changes meaning; a caller gains this only by making
  a claim about their own image.

  This is the remedy the paragraph below has recommended since it was written. Until
  2026-09-06 the guard tested the *role* and never looked at the *reference*, so a caller who
  sent exactly the scenery-only reference this section asks for was refused anyway — on three
  of five layers of a real pack, with the plate verified subject-free by this service's own
  vision model first.

  Measured on all of them, 2026-09-05. On `background`, twice with `qwen-image-edit-2511`,
  which is an *edit* model: handed a subject-bearing near-portrait it preserves the subject,
  and a near-portrait gives it no setting to extend. Both attempts put the hero centre-frame
  in the plate in the reference's own pose, `forbid_subject` rejected both, and the job
  returned `content_satisfied: false`. On `effects`, a layer whose prompt asked only for "soft
  drifting light particles and a faint glow, sparse atmosphere only" came back a redraw of the
  reference portrait — exact pose, eyes closed, silver bob, headphones, jacket — with sparkles
  around it.

  The mechanism is the same in every case, and it is what `kind` lets a caller step around
  honestly: image conditioning is applied at full weight and the prompt's prohibition is only
  text, so text loses — and it loses even on a model that honours negative prompts. A reference
  with no subject in it has nothing to lose to. The content check does catch it, but that check is fail-open (§4.3)
  and a fail-open check is what let this defect ship on a plate. If a layer other than the
  foreground needs conditioning, send a **scenery-only** reference rather than the hero
  portrait.

  Sending `reference_images` on a layer, or `use_references: true` on a pack with no images, is
  a `400` — never a silent drop. Accepting a field and ignoring it is the failure shape that
  hid the negative-prompt problem in §5 for a day.

  Because the opt-in is per layer, only the conditioned layers take the reduced
  reference bucket (§5); the rest keep the full 2 MP.

A validation error names the layer it came from: `"field": "layers[2].prompt"`.

**Accounting.** A pack takes one rate-limit token per layer, all or nothing, and needs a
queue slot per layer — it is admitted whole or refused whole, never half-created.

### 10.2 Execution

A pack does not get its own execution path. Each layer becomes an ordinary image job, so it
inherits the alpha envelope, the internal retry, cancellation, the wall-clock cap, artifact
storage and retention exactly as a standalone request would; `GET /v1/images/{job_id}` works
on any of them and carries a `pack_job_id`. Layers are generated independently and
composited by `overlay` at the same canvas size, so nothing downstream depends on an earlier
layer — which is what makes a per-layer retry, and a per-layer `partial` status, worth
supporting at all.

### 10.3 `GET /v1/packs/{pack_job_id}` — the poll fallback

Required, not optional. Push is for latency; poll is for correctness, and a lost webhook must
never strand a pack.

```json
{
  "pack_job_id": "pk_...", "pack_id": "daily-...", "status": "partial", "progress": 100,
  "canvas": { "width": 1344, "height": 2992 },
  "created_at": "...", "started_at": "...", "finished_at": "...", "expires_at": "...",
  "package_url": "/v1/packs/pk_.../package",
  "package_bytes": 14203911, "package_sha256": "9ba5de...",
  "callback": { "url": "https://...", "state": "delivered", "attempts": 2,
                "last_status": 204, "delivered_at": "..." },
  "layers": [
    { "role": "background", "status": "succeeded", "job_id": "img_...", "job_status": "succeeded",
      "progress": 100, "attempts": 1, "seed": 918273645, "steps": 28, "guidance": 4.0,
      "message": "1 attempt(s); alpha constraints satisfied" },
    { "role": "effects", "status": "degraded", "job_id": "img_...",
      "reasons": ["content constraint unmet: a subject is present"] }
  ]
}
```

| Pack `status` | Meaning |
|---|---|
| `queued` / `running` | Still working. |
| `succeeded` | Every layer produced an image and every constraint it was given held. |
| `partial` | At least one layer produced an image, and at least one is `degraded` or `failed`. Fall back per layer. |
| `failed` | No layer produced an image. |
| `cancelled` | `DELETE /v1/packs/{pack_job_id}`, which cancels every unfinished layer. |

| Layer `status` | Meaning |
|---|---|
| `succeeded` | Image present, alpha envelope satisfied, content check passed (or not requested). |
| `degraded` | Image present, but something is off — `reasons` says what: the alpha envelope was not fully satisfied, a subject is present, or the content check could not run. The image is still in the package; the consumer decides. |
| `failed` | No image. `error` carries the job's error. |

### 10.4 The callback

`POST` to `callback_url`, carrying **a job id, not artifacts**:

```json
{
  "event": "pack.completed",
  "pack_job_id": "pk_01j8...",
  "pack_id": "daily-20260903T104909Z-gojo",
  "status": "succeeded",
  "package_url": "/v1/packs/pk_01j8.../package",
  "package_bytes": 14203911,
  "package_sha256": "9ba5de...",
  "expires_at": "2026-09-04T10:57:00Z",
  "layers": [ { "role": "effects", "status": "degraded", "reasons": ["..."] } ]
}
```

`event` is `pack.completed`, or `pack.failed` when no layer produced an image.

| Header | Value |
|---|---|
| `X-Imagines-Signature` | `sha256=<hex>` — HMAC-SHA256 over `<timestamp>.<raw body>` |
| `X-Imagines-Timestamp` | Unix seconds, and part of the signed payload |
| `X-Imagines-Event` | `pack.completed` / `pack.failed` |
| `X-Imagines-Delivery` | The `pack_job_id`; repeats carry the same value |

The headers are **hyphenated**: nginx discards headers with underscores in their names by
default, and `underscores_in_headers` is not valid in a `location` block, so an underscored
header would vanish before the handler saw it.

**The signing key.** `WIS_CALLBACK_SECRET` when set. Otherwise the lowercase hex SHA-256 of
the API key that submitted the pack — this service stores keys only as hashes and never holds
the plaintext, so it derives the HMAC key from the same value both sides can compute. Verify
with `hmac_sha256(sha256_hex(api_key), timestamp + "." + raw_body)` and reject anything whose
timestamp is more than five minutes old.

**Delivery.** Retried on any non-2xx or transport failure, backing off 5, 15, 45, 120, 300,
900 then 1800 s, up to `WIS_CALLBACK_MAX_ATTEMPTS` (8) before the pack's `callback.state`
becomes `failed`. The same `pack_job_id` may therefore be delivered more than once; repeats
are expected to be no-ops. The body stays under 64 KB — if per-layer detail would push it
over, `layers` is dropped and `detail_url` points at the poll endpoint instead. A pack is
never stranded by a failed callback: it is complete and fetchable regardless.

**`callback_url` constraints.** `https` only, no embedded credentials, and it must resolve to
a public address — a client-supplied URL this service then calls is the same SSRF surface as
one it would fetch, and `POST /v1/images` already refuses `image_url` for that reason.
`WIS_CALLBACK_ALLOWED_HOSTS` narrows it to named hosts;
`WIS_CALLBACK_ALLOW_PRIVATE` / `WIS_CALLBACK_ALLOW_HTTP` relax it for local testing.

### 10.5 `GET /v1/packs/{pack_job_id}/package`

One fetch. `200 application/zip`, with `ETag` (the sha256), `If-None-Match`, `HEAD` and
`Range` support, and `X-Pack-Status`.

```
background.png
effects.png
foreground.png
front.png
preview.png          # composited in the given order, exactly canvas-sized
report.json
```

Only roles that produced an image are present. PNGs are stored, not deflated — they are
already compressed, and storing them keeps the archive cheap to build and stream.

**`report.json` is not optional.** A package that was only images would have hidden both of
the subject bleeds that shipped on 2026-09-03, because every numeric gate passed them. Per
layer it carries: `status` and `reasons`, the job id, model, seed, steps and guidance,
`attempts` and `accepted_attempt`, the resolved `constraints` envelope, the
`content_constraints` asked for, `content_constraint_fired`, the artifact's size and sha256,
the accepted attempt's full `alpha` block — and `attempt_log`, one entry per attempt with its
seed, outcome, every alpha metric measured, the `violations` and `advisories` it tripped, the
`content` verdict, and the `reason` a rejected attempt was rejected.

### 10.6 Limits

- A pack holds at most `WIS_MAX_PACK_LAYERS` (6) layers.
- Packs, their packages and their layer jobs are deleted after `WIS_PACK_RETENTION_HOURS`
  (24), the same as any other artifact. `expires_at` in the callback is that moment.
- Requesting the package of a pack that is still `queued` or `running` is `404`; poll first.
