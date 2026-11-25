"""Callback delivery (spec 10.4).

Push is for latency; poll is for correctness. `GET /v1/packs/{pack_job_id}`
always returns the same status, so a lost webhook can never strand a pack --
this module is an optimization over polling, never the only route.

What crosses the network is a job id, not artifacts.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import socket
from urllib.parse import urlsplit

import httpx

from api import packs
from wis_common import db
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.timeutil import now_epoch

log = logging.getLogger("wis.callbacks")

POLL_INTERVAL_SECONDS = 5.0

# Backoff between delivery attempts, in seconds. The last value repeats.
BACKOFF = (5, 15, 45, 120, 300, 900, 1800)

# Hyphenated deliberately. nginx discards headers with underscores in their
# names by default, and `underscores_in_headers` is not valid in a `location`
# block -- so an underscored signature header would simply vanish before the
# consumer's handler ever saw it.
SIGNATURE_HEADER = "X-Imagines-Signature"
TIMESTAMP_HEADER = "X-Imagines-Timestamp"
EVENT_HEADER = "X-Imagines-Event"
DELIVERY_HEADER = "X-Imagines-Delivery"


# --------------------------------------------------------------------------
# URL validation: a client-supplied URL the server then calls is SSRF surface
# --------------------------------------------------------------------------
def validate_callback_url(url: str | None) -> str | None:
    """Refuse a callback URL that would point this service at its own network.

    The same reasoning that keeps `image_url` out of `POST /v1/images`: the
    service must not be talked into making requests inside this host's networks
    on a caller's behalf.
    """
    if url is None:
        return None
    url = url.strip()
    if not url:
        return None

    parts = urlsplit(url)
    if parts.scheme not in ("https", "http"):
        raise WisError("invalid_request", "callback_url must be an https URL", field="callback_url")
    if parts.scheme == "http" and not cfg.CALLBACK_ALLOW_HTTP:
        raise WisError(
            "invalid_request",
            "callback_url must use https; the notification is signed but not encrypted by us",
            field="callback_url",
        )
    if not parts.hostname:
        raise WisError("invalid_request", "callback_url has no host", field="callback_url")
    if parts.username or parts.password:
        raise WisError("invalid_request", "callback_url must not carry credentials", field="callback_url")

    host = parts.hostname.lower()
    allowlist = cfg.callback_host_allowlist()
    if allowlist and not any(host == entry or host.endswith("." + entry) for entry in allowlist):
        raise WisError(
            "invalid_request",
            "callback_url host is not on this service's callback allowlist",
            field="callback_url",
        )

    if not cfg.CALLBACK_ALLOW_PRIVATE:
        for address in _resolve(host):
            if not address.is_global or address.is_loopback or address.is_private:
                raise WisError(
                    "invalid_request",
                    "callback_url must resolve to a public address",
                    field="callback_url",
                )
    return url


def _resolve(host: str) -> list:
    try:
        ipaddress.ip_address(host)
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise WisError("invalid_request", "callback_url host does not resolve", field="callback_url")
    out = []
    for info in infos:
        try:
            out.append(ipaddress.ip_address(info[4][0]))
        except ValueError:
            continue
    return out


# --------------------------------------------------------------------------
# Signing
# --------------------------------------------------------------------------
def signing_key(key_id: str) -> bytes:
    """The HMAC key for a pack's notification.

    `WIS_CALLBACK_SECRET` when one is configured. Otherwise it is derived from
    the API key that submitted the pack: this service stores keys only as
    SHA-256 hashes and never holds the plaintext, so it cannot HMAC with the key
    itself. The consumer computes the same value from the key it already
    holds -- `sha256(api_key)` in lowercase hex -- and no new secret has to be
    provisioned on either side. `key_id` is the first 16 characters of that
    digest, which is what identifies the key here; the full digest is looked up
    from the key file.
    """
    if cfg.CALLBACK_SECRET:
        return cfg.CALLBACK_SECRET.encode("utf-8")
    from wis_common.auth import _load

    for entry in _load():
        if entry["key_sha256"].startswith(key_id):
            return entry["key_sha256"].encode("utf-8")
    return b""


def sign(body: bytes, timestamp: str, key: bytes) -> str:
    """`sha256=<hex>` over `<timestamp>.<raw body>`.

    The timestamp is inside the signed payload so a captured notification
    cannot be replayed later with a fresh header.
    """
    payload = timestamp.encode("ascii") + b"." + body
    return "sha256=" + hmac.new(key, payload, hashlib.sha256).hexdigest()


# --------------------------------------------------------------------------
# Delivery
# --------------------------------------------------------------------------
def _due() -> list:
    return list(db.connect().execute(
        "SELECT * FROM packs WHERE callback_state='pending' AND callback_url IS NOT NULL "
        "AND status IN ('succeeded','partial','failed') "
        "AND (callback_next_at IS NULL OR callback_next_at <= ?) "
        "ORDER BY callback_next_at ASC LIMIT 8",
        (now_epoch(),),
    ).fetchall())


def _reschedule(pack_job_id: str, attempts: int, status: int | None, error: str | None) -> None:
    if attempts >= cfg.CALLBACK_MAX_ATTEMPTS:
        db.connect().execute(
            "UPDATE packs SET callback_state='failed', callback_attempts=?, callback_status=?, "
            "callback_error=? WHERE id=?",
            (attempts, status, error, pack_job_id),
        )
        log.warning("pack %s: callback gave up after %s attempts (%s)", pack_job_id, attempts, error)
        return
    delay = BACKOFF[min(attempts - 1, len(BACKOFF) - 1)]
    db.connect().execute(
        "UPDATE packs SET callback_attempts=?, callback_next_at=?, callback_status=?, "
        "callback_error=? WHERE id=?",
        (attempts, now_epoch() + delay, status, error, pack_job_id),
    )


async def deliver(row, client: httpx.AsyncClient) -> bool:
    payload = packs.notification(row)
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(body) > cfg.CALLBACK_MAX_BYTES:
        # The consumer's nginx location is capped at 64 KB. Shed the per-layer
        # detail rather than posting something that will be refused; the poll
        # endpoint still carries all of it.
        payload.pop("layers", None)
        payload["detail_url"] = f"/v1/packs/{row['id']}"
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    timestamp = str(int(now_epoch()))
    key = signing_key(row["key_id"])
    headers = {
        "Content-Type": "application/json",
        TIMESTAMP_HEADER: timestamp,
        SIGNATURE_HEADER: sign(body, timestamp, key),
        EVENT_HEADER: payload["event"],
        # The same pack_job_id may be delivered more than once; repeats are
        # expected to be no-ops on the consumer's side.
        DELIVERY_HEADER: row["id"],
        "User-Agent": f"wis/{cfg.VERSION}",
    }

    attempts = int(row["callback_attempts"] or 0) + 1
    try:
        resp = await client.post(row["callback_url"], content=body, headers=headers)
    except httpx.HTTPError as exc:
        _reschedule(row["id"], attempts, None, f"{type(exc).__name__}: {exc}")
        return False

    if 200 <= resp.status_code < 300:
        db.connect().execute(
            "UPDATE packs SET callback_state='delivered', callback_attempts=?, "
            "callback_status=?, callback_error=NULL, callback_delivered_at=? WHERE id=?",
            (attempts, resp.status_code, now_epoch(), row["id"]),
        )
        log.info("pack %s: callback delivered (%s) on attempt %s",
                 row["id"], resp.status_code, attempts)
        return True

    _reschedule(row["id"], attempts, resp.status_code, f"HTTP {resp.status_code}")
    return False


async def run_forever() -> None:
    if not cfg.CALLBACK_ENABLED:
        log.info("callback delivery is disabled")
        return
    async with httpx.AsyncClient(timeout=cfg.CALLBACK_TIMEOUT, follow_redirects=False) as client:
        while True:
            try:
                for row in _due():
                    await deliver(row, client)
            except Exception:
                log.exception("callback delivery loop failed")
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
