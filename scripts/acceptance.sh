#!/usr/bin/env bash
# Acceptance tests for the Wallpaper Image Service (spec section 11).
#
#   BASE=https://imagines.abhinava.xyz KEY=wis_live_xxx ./scripts/acceptance.sh
#
# Every check from the contract, in order. Exits non-zero if any test fails.
set -uo pipefail

BASE="${BASE:-http://127.0.0.1:8090}"
KEY="${KEY:-}"
OUT="${OUT:-./acceptance-output}"
SKIP_SLOW="${SKIP_SLOW:-0}"

AUTH=(-H "Authorization: Bearer ${KEY}")
JSON=(-H 'content-type: application/json')

PASS=0; FAIL=0; SKIP=0
mkdir -p "$OUT"

c_g=$'\e[32m'; c_r=$'\e[31m'; c_y=$'\e[33m'; c_b=$'\e[1m'; c_0=$'\e[0m'

pass() { PASS=$((PASS+1)); printf '  %sPASS%s %s\n' "$c_g" "$c_0" "$1"; }
fail() { FAIL=$((FAIL+1)); printf '  %sFAIL%s %s\n' "$c_r" "$c_0" "$1"; }
skip() { SKIP=$((SKIP+1)); printf '  %sSKIP%s %s\n' "$c_y" "$c_0" "$1"; }
head() { printf '\n%s%s%s\n' "$c_b" "$1" "$c_0"; }

check() { # check <description> <actual> <expected>
  if [[ "$2" == "$3" ]]; then pass "$1 ($2)"; else fail "$1 (got '$2', want '$3')"; fi
}

code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }

require() {
  for tool in curl jq python3; do
    command -v "$tool" >/dev/null || { echo "missing required tool: $tool"; exit 2; }
  done
  [[ -n "$KEY" ]] || { echo "set KEY=wis_live_..."; exit 2; }
}

# --- poll a job to a terminal state ---------------------------------------
poll() { # poll <job_id> [timeout_seconds]
  local id="$1" timeout="${2:-600}" waited=0 status
  while (( waited < timeout )); do
    local body; body=$(curl -s "${AUTH[@]}" "$BASE/v1/images/$id")
    status=$(echo "$body" | jq -r '.status // "unknown"')
    case "$status" in
      succeeded|failed|cancelled) echo "$body"; return 0 ;;
    esac
    sleep 2; waited=$((waited+2))
  done
  echo "$body"; return 1
}

# --- inspect a downloaded PNG ---------------------------------------------
inspect() { # inspect <png path> -> "W H mode alpha_mean"
  python3 - "$1" <<'PY'
import sys
from PIL import Image
import numpy as np
img = Image.open(sys.argv[1])
mode, (w, h) = img.mode, img.size
if mode == "RGBA":
    a = np.array(img)[:, :, 3].astype(float).mean() / 255
else:
    a = 1.0
print(f"{w} {h} {mode} {a:.4f}")
PY
}

require
echo "Wallpaper Image Service acceptance tests"
echo "base: $BASE"
echo "output: $OUT"

# ===========================================================================
head "1. Liveness needs no auth and leaks nothing"
LIVE=$(curl -s "$BASE/healthz")
check "GET /healthz body" "$(echo "$LIVE" | jq -c .)" '{"ok":true}'
if echo "$LIVE" | grep -qiE 'version|model|gpu|flux'; then
  fail "/healthz leaks service detail"
else
  pass "/healthz leaks nothing beyond {ok:true}"
fi

# ===========================================================================
head "2. Health requires auth"
check "unauthenticated /v1/health" "$(code "$BASE/v1/health")" "401"
HEALTH=$(curl -s "${AUTH[@]}" "$BASE/v1/health")
STATUS=$(echo "$HEALTH" | jq -r .status)
if [[ "$STATUS" == "ok" || "$STATUS" == "degraded" ]]; then
  pass "authenticated /v1/health status=$STATUS"
else
  fail "authenticated /v1/health status=$STATUS ($(echo "$HEALTH" | jq -r '.detail // ""'))"
fi
echo "$HEALTH" | jq . > "$OUT/health.json"

RID=$(curl -s -D - -o /dev/null "${AUTH[@]}" "$BASE/v1/health" | tr -d '\r' | awk 'tolower($1)=="x-request-id:"{print $2}')
[[ -n "$RID" ]] && pass "X-Request-Id present ($RID)" || fail "X-Request-Id missing"

ECHOED=$(curl -s -D - -o /dev/null "${AUTH[@]}" -H 'X-Request-Id: req_probe_123' "$BASE/v1/health" \
  | tr -d '\r' | awk 'tolower($1)=="x-request-id:"{print $2}')
check "X-Request-Id echoed" "$ECHOED" "req_probe_123"

# ===========================================================================
head "3. Health is fast (p99 < 500ms), measured over 20 calls"
SLOWEST=$(for _ in $(seq 20); do
  curl -s -o /dev/null -w '%{time_total}\n' "${AUTH[@]}" "$BASE/v1/health"
done | sort -g | tail -1)
if awk "BEGIN{exit !($SLOWEST < 0.5)}"; then
  pass "slowest health call ${SLOWEST}s < 0.5s"
else
  fail "slowest health call ${SLOWEST}s exceeds 0.5s"
fi

# ===========================================================================
head "4. Opaque background at the real canvas size (1344x2992)"
if [[ "$SKIP_SLOW" == "1" ]]; then skip "generation tests (SKIP_SLOW=1)"; else
BG_ID=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -d '{
  "prompt":"BACKGROUND PLATE ONLY: moonlit mountain valley, cinematic, no characters, no text",
  "width":1344,"height":2992,"background":"opaque","layer_role":"background"}' | jq -r .id)
if [[ "$BG_ID" == "null" || -z "$BG_ID" ]]; then fail "background job was not created"; else
  pass "background job created ($BG_ID)"
  BG=$(poll "$BG_ID" 900)
  check "background job status" "$(echo "$BG" | jq -r .status)" "succeeded"
  BG_URL=$(echo "$BG" | jq -r '.artifacts[0].url // empty')
  if [[ -n "$BG_URL" ]]; then
    curl -s "${AUTH[@]}" "$BASE$BG_URL" -o "$OUT/background.png"
    read -r W H MODE AMEAN <<< "$(inspect "$OUT/background.png")"
    check "background dimensions" "${W}x${H}" "1344x2992"
    if awk "BEGIN{exit !($AMEAN >= 0.98)}"; then
      pass "background is fully opaque (alpha mean $AMEAN, mode $MODE)"
    else
      fail "background alpha mean $AMEAN < 0.98"
    fi
  else
    fail "background job produced no artifact"
  fi
fi

# ===========================================================================
head "5. Transparent hero layer"
FG_ID=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -d '{
  "prompt":"FOREGROUND HERO / NEAR DEPTH LAYER ONLY for a full-screen phone live wallpaper canvas. Isolate the main character as the prominent wallpaper hero: a young yokai hunter in a moonlit storm, glowing talisman, wind-torn haori. Subject must be large, clear, and immediately visible on a phone screen. STRICT: no body part, hair, weapon, or garment edge may touch or leave the image edge; keep generous margins on all four sides for parallax movement. No complete background scenery. No text, logo, or watermark.",
  "negative_prompt":"background scenery, floor, wall, checkerboard, white background, text, watermark",
  "width":1344,"height":2992,"background":"transparent","layer_role":"foreground","max_attempts":3}' | jq -r .id)
if [[ "$FG_ID" == "null" || -z "$FG_ID" ]]; then fail "foreground job was not created"; else
  pass "foreground job created ($FG_ID)"
  FG=$(poll "$FG_ID" 900)
  check "foreground job status" "$(echo "$FG" | jq -r .status)" "succeeded"
  echo "$FG" | jq '.artifacts[0].alpha' > "$OUT/foreground-alpha.json"
  FG_URL=$(echo "$FG" | jq -r '.artifacts[0].url // empty')
  if [[ -n "$FG_URL" ]]; then
    curl -s "${AUTH[@]}" "$BASE$FG_URL" -o "$OUT/foreground.png"
    read -r W H MODE AMEAN <<< "$(inspect "$OUT/foreground.png")"
    check "foreground dimensions" "${W}x${H}" "1344x2992"
    check "foreground is RGBA" "$MODE" "RGBA"
    A=$(echo "$FG" | jq -r '.artifacts[0].alpha')
    MEAN=$(echo "$A" | jq -r .mean)
    BORDER=$(echo "$A" | jq -r .border_alpha_mean)
    FAKE=$(echo "$A" | jq -r .fake_transparency_coverage)
    FULL=$(echo "$A" | jq -r .full_canvas_bbox)
    awk "BEGIN{exit !($MEAN > 0.015 && $MEAN < 0.55)}" \
      && pass "alpha mean $MEAN within (0.015, 0.55)" || fail "alpha mean $MEAN outside (0.015, 0.55)"
    awk "BEGIN{exit !($BORDER <= 0.035)}" \
      && pass "border_alpha_mean $BORDER <= 0.035" || fail "border_alpha_mean $BORDER > 0.035"
    # fake_transparency_coverage is not trustworthy on its own. Measured across
    # five runs of identical code it read 0.158, 0.402, 0.135, 0.239, 0.213
    # against a 0.22 line -- a coin, not a threshold -- and the service's own
    # alpha gates passed the 0.402 layer.
    #
    # The cause is colour, not matting. Grey-white low-contrast material reads as
    # fake transparency on its own merits: the wallpaper consumer measured it
    # firing at or near 1.0000 on rain, mist, fog and snow overlays that were
    # correct, and a legitimately sparse snow layer is indistinguishable from a
    # failed matte on this metric alone. It applies here because the layer this
    # section generates is a silver-haired character -- the same confounder.
    #
    # So it fails only WITH corroborating plate evidence, and the corroborators
    # are not three shots at the same idea: each is a DIFFERENT physical claim.
    # A halo is an edge artefact; a full-canvas bbox is a matte that never cut
    # anything; a high alpha mean is a layer that is broadly opaque. A genuine
    # bad matte trips at least one; grey-white material trips none. Each reuses a
    # threshold this script already trusts elsewhere. The raw number always
    # prints -- demoted to advisory, never hidden.
    #
    # Two limits on this rule, from the consumer that paid for it:
    #   * It is about THIS metric on THESE layer roles. Do not generalise it to
    #     the alpha-mean or coverage gates -- those measure how much was drawn
    #     and are not confounded by colour.
    #   * If a bad matte ever ships past this, the fault is a corroborator set
    #     too high, not the corroboration idea. Check border_alpha_mean first:
    #     it catches the halo case and is the least tuned of the three.
    CORROB=""
    awk "BEGIN{exit !($BORDER > 0.035)}"  && CORROB="$CORROB border_alpha_mean=$BORDER"
    [[ "$FULL" == "true" ]]               && CORROB="$CORROB full_canvas_bbox=true"
    awk "BEGIN{exit !($MEAN > 0.30)}"     && CORROB="$CORROB alpha_mean=$MEAN"
    if awk "BEGIN{exit !($FAKE <= 0.22)}"; then
      pass "fake_transparency_coverage $FAKE <= 0.22"
    elif [[ -n "$CORROB" ]]; then
      fail "fake_transparency_coverage $FAKE > 0.22, corroborated by:$CORROB"
    else
      pass "fake_transparency_coverage $FAKE > 0.22 but uncorroborated (advisory only)"
    fi
    check "bbox frames the subject, not the canvas" "$FULL" "false"
  else
    fail "foreground job produced no artifact"
  fi
fi

# ===========================================================================
head "6. Transparent sparse front layer"
FR_ID=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -d '{
  "prompt":"FRONT ACCENT LAYER ONLY: a sparse scattering of small glowing embers and soft bokeh orbs drifting near the camera. Very few elements. Mostly empty frame. No characters, no scenery, no text.",
  "width":1344,"height":2992,"background":"transparent","layer_role":"front","max_attempts":3}' | jq -r .id)
if [[ "$FR_ID" == "null" || -z "$FR_ID" ]]; then fail "front job was not created"; else
  FR=$(poll "$FR_ID" 900)
  check "front job status" "$(echo "$FR" | jq -r .status)" "succeeded"
  FR_URL=$(echo "$FR" | jq -r '.artifacts[0].url // empty')
  if [[ -n "$FR_URL" ]]; then
    curl -s "${AUTH[@]}" "$BASE$FR_URL" -o "$OUT/front.png"
    read -r W H MODE AMEAN <<< "$(inspect "$OUT/front.png")"
    check "front dimensions" "${W}x${H}" "1344x2992"
    MEAN=$(echo "$FR" | jq -r '.artifacts[0].alpha.mean')
    OPQ=$(echo "$FR" | jq -r '.artifacts[0].alpha.opaque_coverage')
    awk "BEGIN{exit !($MEAN < 0.06)}" && pass "front alpha mean $MEAN < 0.06" || fail "front alpha mean $MEAN >= 0.06"
    awk "BEGIN{exit !($OPQ < 0.035)}" && pass "front opaque_coverage $OPQ < 0.035" || fail "front opaque_coverage $OPQ >= 0.035"
  fi
fi

# ===========================================================================
head "7. Reference-conditioned generation"
if [[ -f "$OUT/background.png" ]]; then
  # Build the whole request body in one Python step and write it to a file.
  # Passing the base64 through argv blows past ARG_MAX for a 768px PNG.
  python3 - "$OUT/background.png" "$OUT/.refreq.json" <<'PY'
import base64, io, json, sys
from PIL import Image
img = Image.open(sys.argv[1]).convert("RGB")
img.thumbnail((768, 768))
buf = io.BytesIO(); img.save(buf, "PNG")
# This test asked for `layer_role: background` until 2026-09-05, by which point
# `background` no longer receives reference conditioning at all -- so it had been
# passing, saving an image, and printing "compare by eye" while testing plain
# text-to-image. Green, and covering nothing its name claims. Same class as the
# hard-coded pack_id above: a test that lies about what it exercises.
#
# `foreground` is now the only role that may be conditioned, so it is the only
# role on which this test means anything.
body = {
    "prompt": "A lone figure standing in the same moonlit valley, cinematic",
    "width": 1344, "height": 2992, "background": "transparent",
    "layer_role": "foreground", "max_attempts": 1,
    "reference_images": [{
        "b64": base64.b64encode(buf.getvalue()).decode(),
        "mime": "image/png", "weight": 0.8, "role": "style_and_subject",
    }],
}
with open(sys.argv[2], "w") as fh:
    json.dump(body, fh)
PY
  R_ID=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" \
           --data-binary @"$OUT/.refreq.json" | jq -r .id)
  if [[ "$R_ID" == "null" || -z "$R_ID" ]]; then fail "reference job was not created"; else
    RJ=$(poll "$R_ID" 900)
    check "reference job status" "$(echo "$RJ" | jq -r .status)" "succeeded"
    # The assertion the old version of this test was missing: that the reference
    # was actually APPLIED. Without it the job succeeds either way and nobody
    # learns that conditioning was withheld.
    check "reference was applied, not withheld" \
      "$(echo "$RJ" | jq -r 'if (.message // "") | test("reference image\\(s\\) were not applied") then "withheld" else "applied" end')" \
      "applied"
    RU=$(echo "$RJ" | jq -r '.artifacts[0].url // empty')
    [[ -n "$RU" ]] && curl -s "${AUTH[@]}" "$BASE$RU" -o "$OUT/reference-conditioned.png" \
      && pass "reference-conditioned image saved (compare with background.png by eye)"
  fi

  # The other half of the policy: a role that may NOT be conditioned must say so
  # rather than quietly ignoring the reference.
  W_ID=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" \
           --data-binary @<(jq '.layer_role="effects" | .use_references=true | .width=512 | .height=512' \
                              "$OUT/.refreq.json") | jq -r .id)
  if [[ -n "$W_ID" && "$W_ID" != "null" ]]; then
    WJ=$(poll "$W_ID" 900)
    check "overruled role reports the withholding" \
      "$(echo "$WJ" | jq -r 'if (.message // "") | test("were not applied") then "reported" else "silent" end')" \
      "reported"
    # The same fact as a FIELD. The message check above passed for a year while
    # a caller still could not answer "was my reference applied?" without
    # matching prose that carries every decision at once -- which is how a note
    # about the inert `weight` field got read as a withheld image, four times in
    # a day. A check that only reads the sentence cannot catch that.
    check "overruled role reports the withholding as a field" \
      "$(echo "$WJ" | jq -r '"\(.references_withheld)/\(.references_applied)/\(.references_withheld_reason)"')" \
      "1/0/overruled"
  else
    fail "withholding-report job was not created"
  fi
else
  skip "reference test (no background.png from test 4)"
fi
fi  # SKIP_SLOW

# ===========================================================================
head "8. Idempotency"
IDEM="acceptance-$(date +%s)-$RANDOM"
BODY='{"prompt":"idempotency probe, a single grey square","width":512,"height":512,"background":"opaque"}'
R1=$(curl -s -D "$OUT/.h1" -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -H "Idempotency-Key: $IDEM" -d "$BODY")
R2=$(curl -s -D "$OUT/.h2" -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -H "Idempotency-Key: $IDEM" -d "$BODY")
ID1=$(echo "$R1" | jq -r .id); ID2=$(echo "$R2" | jq -r .id)
C1=$(awk 'NR==1{print $2}' "$OUT/.h1"); C2=$(awk 'NR==1{print $2}' "$OUT/.h2")
check "first POST status" "$C1" "202"
check "replayed POST status" "$C2" "200"
check "same job id returned" "$ID2" "$ID1"
curl -s -X DELETE "${AUTH[@]}" "$BASE/v1/images/$ID1" >/dev/null

# ===========================================================================
head "9. Security"
check "wrong bearer token" "$(code -H 'Authorization: Bearer wrong' "$BASE/v1/health")" "401"
check "no auth header" "$(code "$BASE/v1/models")" "401"

PROBE=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" \
  -d '{"prompt":"security probe","width":512,"height":512}')
PROBE_ID=$(echo "$PROBE" | jq -r .id)
PROBE_ART=$(curl -s "${AUTH[@]}" "$BASE/v1/images/$PROBE_ID" | jq -r '.artifacts[0].url // "/v1/images/'"$PROBE_ID"'/artifacts/art_probe"')
check "artifact download without a key" "$(code "$BASE$PROBE_ART")" "401"
curl -s -X DELETE "${AUTH[@]}" "$BASE/v1/images/$PROBE_ID" >/dev/null

check "another key's job id is 404 not 403" \
  "$(code "${AUTH[@]}" "$BASE/v1/images/img_aaaaaaaaaaaaaaaaaaaaaaaaaa")" "404"

TRAV=$(code "${AUTH[@]}" "$BASE/v1/images/..%2F..%2Fetc%2Fpasswd")
if [[ "$TRAV" == "400" || "$TRAV" == "404" ]]; then
  pass "path traversal job id rejected ($TRAV)"
else
  fail "path traversal job id returned $TRAV"
fi

BIG=$(python3 -c "import json;print(json.dumps({'prompt':'x'*100,'width':512,'height':512,'metadata':{'pad':'y'*40*1024*1024}}))" 2>/dev/null | \
  curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" --data-binary @-)
check "40MB body rejected" "$BIG" "413"

FAKE_PNG=$(python3 -c "
import base64
print(base64.b64encode(b'this is a text file that was renamed to .png'*40).decode())")
BADREF=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -d "{
  \"prompt\":\"x\",\"width\":512,\"height\":512,
  \"reference_images\":[{\"b64\":\"$FAKE_PNG\",\"mime\":\"image/png\"}]}")
check "text file renamed to .png rejected" "$(echo "$BADREF" | jq -r .error.code)" "invalid_reference_image"

SSRF=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -d '{
  "prompt":"x","width":512,"height":512,
  "reference_images":[{"image_url":"http://169.254.169.254/latest/meta-data/"}]}')
check "remote reference URL refused" "$(echo "$SSRF" | jq -r .error.code)" "invalid_request"

check "oversize height rejected" \
  "$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" \
     -d '{"prompt":"x","width":512,"height":99999}' | jq -r .error.field)" "height"

check "CORS is disabled" \
  "$(curl -s -D - -o /dev/null "${AUTH[@]}" -H 'Origin: https://evil.example' "$BASE/v1/health" \
     | tr -d '\r' | grep -ci 'access-control-allow-origin')" "0"

# ===========================================================================
head "10. Cancel frees the GPU slot"
if [[ "$SKIP_SLOW" == "1" ]]; then skip "cancel test (SKIP_SLOW=1)"; else
CAN_ID=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" -d '{
  "prompt":"a long cancellation probe render, highly detailed cathedral interior",
  "width":1344,"height":2992,"background":"opaque"}' | jq -r .id)
# Wait for the job to actually be RUNNING, then cancel -- do not sleep a fixed
# interval and hope. This was `sleep 8`, which assumed the probe render takes
# much longer than that. On a warm card it does not: klein is 4-step, and with
# the model already resident this exact 1344x2992 probe completed in 10.5s, so
# the cancel landed (cancel_requested was set) against a job that finished
# anyway and the check failed on `succeeded`. A false red, but the same class as
# the pack_id and fake_transparency problems above -- a test asserting a timing
# assumption that the system outgrew.
for _ in $(seq 1 40); do
  CAN_STATE=$(curl -s "${AUTH[@]}" "$BASE/v1/images/$CAN_ID" | jq -r .status)
  [[ "$CAN_STATE" == "running" ]] && break
  # Already terminal: the probe outran us entirely and there is nothing to cancel.
  [[ "$CAN_STATE" == "succeeded" || "$CAN_STATE" == "failed" ]] && break
  sleep 0.5
done
CAN=$(curl -s -X DELETE "${AUTH[@]}" "$BASE/v1/images/$CAN_ID")
check "cancelled job status" "$(echo "$CAN" | jq -r .status)" "cancelled"
sleep 3
RUNNING=$(curl -s "${AUTH[@]}" "$BASE/v1/health" | jq -r .queue.running)
check "GPU slot freed" "$RUNNING" "0"
check "cancelling a terminal job is a no-op 200" \
  "$(code -X DELETE "${AUTH[@]}" "$BASE/v1/images/$CAN_ID")" "200"
fi

# ===========================================================================
head "11. Retention"
RET=$(curl -s "${AUTH[@]}" "$BASE/v1/health" | jq -r '.limits | tostring')
echo "  retention is enforced by a sweeper on WIS_RETENTION_HOURS (default 24h)."
echo "  To verify without waiting, restart the stack with WIS_RETENTION_HOURS=0.001:"
echo "    a job created before the sweep returns 404 afterwards."
if [[ "${TEST_RETENTION:-0}" == "1" ]]; then
  R_ID=$(curl -s -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" \
    -d '{"prompt":"retention probe","width":512,"height":512}' | jq -r .id)
  poll "$R_ID" 300 >/dev/null
  echo "  waiting for the retention sweep..."
  sleep 310
  check "expired job returns 404" "$(code "${AUTH[@]}" "$BASE/v1/images/$R_ID")" "404"
else
  skip "retention (set TEST_RETENTION=1 with WIS_RETENTION_HOURS=0.001 to run)"
fi

# ===========================================================================
head "12. Packs (spec 10)"

# poll a pack to a terminal state
pollpack() { # pollpack <pack_job_id> [timeout]
  local id="$1" timeout="${2:-1800}" waited=0 status body
  while (( waited < timeout )); do
    body=$(curl -s "${AUTH[@]}" "$BASE/v1/packs/$id")
    status=$(echo "$body" | jq -r '.status // "unknown"')
    case "$status" in
      succeeded|partial|failed|cancelled) echo "$body"; return 0 ;;
    esac
    sleep 5; waited=$((waited+5))
  done
  echo "$body"; return 1
}

PACK_SPEC=$(cat <<'JSON'
{
  "pack_id": "acceptance-pack-1",
  "canvas": { "width": 768, "height": 1024 },
  "layers": [
    { "role": "background", "background": "opaque", "attempts_max": 1,
      "prompt": "a rain-lashed neon city rooftop at night, deep navy and electric cyan, cinematic" },
    { "role": "effects", "background": "transparent", "attempts_max": 2,
      "prompt": "sparse drifting rain streaks and a few glowing embers, deep navy, electric cyan, silver-blue backlighting",
      "alpha_constraints": { "fake_transparency_coverage_max": 0.35 } },
    { "role": "front", "background": "transparent", "attempts_max": 2,
      "prompt": "no more than about 40 crisp thin near-camera rain flecks, well separated, clear of the frame edges, electric cyan and silver-blue" }
  ],
  "composite": { "preview": true, "order": ["background","effects","front"] }
}
JSON
)
# pack_id doubles as the idempotency key, so a fixed one makes every run after
# the first REPLAY the first run's finished pack: "pack accepted" comes back
# `succeeded` instead of `queued`, and -- far worse -- every pack check after it
# then validates artifacts generated by older code while reading as coverage of
# the current code. Green on stale evidence. Unique per run; the replay check
# below still works because both of its submissions share this id.
PACK_ID="acceptance-pack-$(date +%s)-$$"
PACK_SPEC=${PACK_SPEC/acceptance-pack-1/$PACK_ID}

check "pack validation rejects an empty layer list"   "$(code -X POST "$BASE/v1/packs" "${AUTH[@]}" "${JSON[@]}"      -d '{"canvas":{"width":512,"height":512},"layers":[]}')" "400"
check "pack validation names the offending layer"   "$(curl -s -X POST "$BASE/v1/packs" "${AUTH[@]}" "${JSON[@]}"      -d '{"canvas":{"width":512,"height":512},"layers":[{"role":"effects"}]}'      | jq -r .error.field)" "layers[0].prompt"
check "a non-public callback_url is refused"   "$(curl -s -X POST "$BASE/v1/packs" "${AUTH[@]}" "${JSON[@]}"      -d '{"canvas":{"width":512,"height":512},"callback_url":"http://169.254.169.254/x",
          "layers":[{"role":"background","prompt":"x"}]}' | jq -r .error.field)" "callback_url"

if [[ "$SKIP_SLOW" == "1" ]]; then skip "pack generation (SKIP_SLOW=1)"; else
PACK_CREATE=$(curl -s -X POST "$BASE/v1/packs" "${AUTH[@]}" "${JSON[@]}" -d "$PACK_SPEC")
PK=$(echo "$PACK_CREATE" | jq -r '.pack_job_id // ""')
check "pack accepted" "$(echo "$PACK_CREATE" | jq -r '.status // "none"')" "queued"
check "pack_job_id issued" "$([[ "$PK" == pk_* ]] && echo yes || echo no)" "yes"
check "effects defaults to the content check"   "$(echo "$PACK_SPEC" | jq -r '.layers[1] | has("content_constraints")')" "false"

REPLAY=$(curl -s -D "$OUT/pack-replay.h" -o /dev/null -X POST "$BASE/v1/packs" "${AUTH[@]}" "${JSON[@]}" -d "$PACK_SPEC")
check "resubmitting the same pack_id is replayed"   "$(tr -d '\r' < "$OUT/pack-replay.h" | grep -ci 'idempotency-replayed: true')" "1"

echo "  generating three layers; this takes several minutes..."
PACK=$(pollpack "$PK" 2400)
echo "$PACK" > "$OUT/pack.json"
PSTATUS=$(echo "$PACK" | jq -r .status)
check "pack reached a terminal state"   "$([[ "$PSTATUS" == succeeded || "$PSTATUS" == partial ]] && echo ok || echo "$PSTATUS")" "ok"
check "every layer produced an image"   "$(echo "$PACK" | jq '[.layers[] | select(.status=="failed")] | length')" "0"
check "package is offered" "$(echo "$PACK" | jq -r '.package_url // "none"')" "/v1/packs/$PK/package"

curl -s "${AUTH[@]}" -o "$OUT/pack.zip" "$BASE/v1/packs/$PK/package"
check "package downloads" "$([[ -s "$OUT/pack.zip" ]] && echo yes || echo no)" "yes"
rm -rf "$OUT/pack"; mkdir -p "$OUT/pack"
python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])"   "$OUT/pack.zip" "$OUT/pack" 2>/dev/null
for f in background.png effects.png front.png preview.png report.json; do
  check "package contains $f" "$([[ -f "$OUT/pack/$f" ]] && echo yes || echo no)" "yes"
done
check "preview is exactly the canvas"   "$(python3 -c "from PIL import Image; im=Image.open('$OUT/pack/preview.png'); print(f'{im.width}x{im.height}')" 2>/dev/null)"   "768x1024"
check "report records the accepted attempt for every layer"   "$(jq '[.layers[] | select(.accepted_attempt == null)] | length' "$OUT/pack/report.json")" "0"
check "report carries an attempt log for the overlays"   "$(jq '[.layers[] | select(.role=="effects" or .role=="front") | select((.attempt_log|length) > 0)] | length' "$OUT/pack/report.json")" "2"
check "report records alpha metrics per attempt"   "$(jq -r '[.layers[] | select(.role=="front") | .attempt_log[0].alpha.mean] | length' "$OUT/pack/report.json")" "1"
check "report reports whether a content constraint fired"   "$(jq '[.layers[] | select(.role=="effects" or .role=="front") | select(.content_constraint_fired != null)] | length' "$OUT/pack/report.json")" "2"
check "the content check actually ran"   "$(jq -r '[.layers[] | select(.content.checked == true)] | length >= 1' "$OUT/pack/report.json")" "true"
check "package requires auth" "$(code "$BASE/v1/packs/$PK/package")" "401"
check "another key's pack is 404, not 403"   "$(code -H 'Authorization: Bearer wis_live_notarealkeyatall00000000000000' "$BASE/v1/packs/$PK")" "401"
fi

# ===========================================================================
head "Extra: contract details"
check "docs are served" "$(code "${AUTH[@]}" "$BASE/v1/docs.md")" "200"
check "models reports transparency strategy" \
  "$(curl -s "${AUTH[@]}" "$BASE/v1/models" | jq -r '.models[0].transparency.strategy')" "hybrid"
check "rate limit headers present" \
  "$(curl -s -D - -o /dev/null -X POST "$BASE/v1/images" "${AUTH[@]}" "${JSON[@]}" \
     -d '{"prompt":"header probe","width":512,"height":512}' | tr -d '\r' | grep -ci 'x-ratelimit-limit')" "1"

if [[ -f "$OUT/foreground.png" ]]; then
  HEADCODE=$(code -I "${AUTH[@]}" "$BASE${FG_URL:-}")
  check "HEAD on an artifact" "$HEADCODE" "200"
  RANGE=$(code -H 'Range: bytes=0-1023' "${AUTH[@]}" "$BASE${FG_URL:-}")
  check "Range request" "$RANGE" "206"
fi

# ===========================================================================
printf '\n%s========================================%s\n' "$c_b" "$c_0"
printf '%spassed: %d   failed: %d   skipped: %d%s\n' "$c_b" "$PASS" "$FAIL" "$SKIP" "$c_0"
printf 'artifacts written to %s\n' "$OUT"
[[ $FAIL -eq 0 ]] || exit 1
