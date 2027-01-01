"""Bearer-token auth (spec 3.1).

Keys live on disk as SHA-256 hashes only. Comparison is constant time and the
failure message never distinguishes 'no such key' from 'wrong key'.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading

from .config import cfg
from .errors import WisError
from .timeutil import now_epoch, iso

_lock = threading.Lock()
_cache: dict = {"mtime": None, "keys": []}

UNAUTHORIZED = "missing or invalid API key"


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load() -> list[dict]:
    path = cfg.API_KEYS_FILE
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return []
    with _lock:
        if _cache["mtime"] == mtime:
            return _cache["keys"]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError):
            return _cache["keys"]
        keys = raw.get("keys", raw) if isinstance(raw, dict) else raw
        cleaned = []
        for entry in keys or []:
            digest = (entry.get("key_sha256") or "").strip().lower()
            if len(digest) != 64:
                continue
            cleaned.append(
                {
                    "label": entry.get("label") or "unnamed",
                    "key_sha256": digest,
                    "enabled": bool(entry.get("enabled", True)),
                    "admin": bool(entry.get("admin", False)),
                    "scheduling": _scheduling(entry.get("scheduling")),
                    "expires_at": entry.get("expires_at"),
                    "created_at": entry.get("created_at"),
                    # Per-key override of WIS_RATE_LIMIT_PER_HOUR; 0 = no hourly limit.
                    "rate_limit_per_hour": entry.get("rate_limit_per_hour"),
                    # May hold the card across several steps (POST /v1/gpu/lease reserve).
                    "can_reserve": entry.get("can_reserve") is True,
                }
            )
        _cache["mtime"] = mtime
        _cache["keys"] = cleaned
        return cleaned


# Scheduling class, carried by the key rather than by the request.
#
# `priority` on a request is a hint the caller volunteers, which is exactly the
# wrong instrument for keeping ad-hoc work off a card that a product depends on:
# it relies on whoever submits remembering to de-prioritise themselves. On
# 2026-09-03 an operator's bake-off and a verification pack went in at the
# default `normal`, the same rank as the wallpaper app's daily publish, and
# head-of-line blocked a production layer until its client timed out.
#
# A `batch` key can never outrank a `normal` one no matter what it asks for, and
# a batch job yields the GPU when production work queues behind it.
SCHEDULING_CLASSES = ("batch", "normal", "interactive")

# Floor on the job's priority rank (0 sorts first, 2 sorts last).
SCHEDULING_MIN_RANK = {"interactive": 0, "normal": 1, "batch": 2}


def _scheduling(value) -> str:
    text = str(value or "normal").strip().lower()
    return text if text in SCHEDULING_CLASSES else "normal"


def _expired(entry: dict) -> bool:
    raw = entry.get("expires_at")
    if not raw:
        return False
    try:
        from datetime import datetime

        exp = datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return False
    return now_epoch() > exp


def authenticate(header: str | None) -> dict:
    """Return the matching key record, or raise 401. Never leaks which check failed."""
    presented = ""
    if header:
        parts = header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            presented = parts[1].strip()

    digest = sha256_hex(presented) if presented else ""
    matched: dict | None = None
    # Walk every key regardless of an early hit, so timing does not reveal
    # the position of a key in the file.
    for entry in _load():
        if presented and hmac.compare_digest(digest, entry["key_sha256"]):
            matched = entry

    if matched is None or not matched["enabled"] or _expired(matched):
        raise WisError("unauthorized", UNAUTHORIZED)

    return {
        "key_id": matched["key_sha256"][:16],
        "label": matched["label"],
        "admin": matched["admin"],
        "scheduling": matched["scheduling"],
        "min_priority_rank": SCHEDULING_MIN_RANK[matched["scheduling"]],
        "rate_limit_per_hour": matched.get("rate_limit_per_hour"),
        "can_reserve": matched.get("can_reserve", False),
    }


def rate_limit_for(key: dict, default: int) -> int:
    """The key's hourly request limit. A key can set its own; 0 means unlimited.

    Added 2026-11-21: the story-studio key is shared by every studio user, and the
    studio enforces its own per-user limits (with an exemption for the owner), so a
    second, global 60/hour cap here was an artificial wall on the owner's work.
    """
    value = key.get("rate_limit_per_hour")
    if value is None:
        return default
    value = int(value)
    return 10 ** 9 if value <= 0 else value


def describe_keys() -> list[dict]:
    """For the mint/rotate CLI only. Never exposed over HTTP."""
    return [
        {
            "label": k["label"],
            "enabled": k["enabled"],
            "admin": k["admin"],
            "expires_at": k["expires_at"],
            "created_at": k["created_at"],
            "key_id": k["key_sha256"][:16],
        }
        for k in _load()
    ]
