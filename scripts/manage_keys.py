#!/usr/bin/env python3
"""Mint, list, disable and rotate API keys. Standard library only.

The plaintext key is printed exactly once, at creation. Only its SHA-256 hash
is written to disk, so a stolen key file cannot be used to call the API.

  python3 scripts/manage_keys.py mint  --label wallpaper-admin
  python3 scripts/manage_keys.py list
  python3 scripts/manage_keys.py disable --label wallpaper-admin
  python3 scripts/manage_keys.py rotate  --label wallpaper-admin
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import stat
import sys
from datetime import datetime, timezone

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "api_keys.json")


def now_iso() -> str:
    dt = datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def load(path: str) -> dict:
    if not os.path.exists(path):
        return {"keys": []}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    os.replace(tmp, path)


def mint(args) -> int:
    data = load(args.path)
    if any(k["label"] == args.label and k.get("enabled", True) for k in data["keys"]):
        print(f"error: an enabled key labelled '{args.label}' already exists; use rotate", file=sys.stderr)
        return 1

    # 32 bytes of CSPRNG entropy, base64url encoded, prefixed for identification.
    key = "wis_live_" + secrets.token_urlsafe(32)
    data["keys"].append(
        {
            "label": args.label,
            "key_sha256": hashlib.sha256(key.encode()).hexdigest(),
            "enabled": True,
            "admin": bool(args.admin),
        "scheduling": args.scheduling,
            "created_at": now_iso(),
            "expires_at": args.expires or None,
        }
    )
    save(args.path, data)
    print(f"key file: {args.path}")
    print(f"label:    {args.label}")
    print()
    print("Copy this now; it is not stored and cannot be shown again:")
    print()
    print(f"  {key}")
    print()
    print("Restart is not required: the API reloads the key file when it changes.")
    return 0


def list_keys(args) -> int:
    data = load(args.path)
    if not data["keys"]:
        print("no keys defined")
        return 0
    print(f"{'LABEL':<24} {'ENABLED':<8} {'ADMIN':<6} {'CREATED':<26} EXPIRES")
    for k in data["keys"]:
        print(
            f"{k['label']:<24} {str(k.get('enabled', True)):<8} {str(k.get('admin', False)):<6} "
            f"{str(k.get('created_at', '-')):<26} {k.get('expires_at') or '-'}"
        )
    return 0


def disable(args) -> int:
    data = load(args.path)
    found = False
    for k in data["keys"]:
        if k["label"] == args.label:
            k["enabled"] = False
            found = True
    if not found:
        print(f"error: no key labelled '{args.label}'", file=sys.stderr)
        return 1
    save(args.path, data)
    print(f"disabled '{args.label}'. In-flight jobs finish; new requests are rejected with 401.")
    return 0


def rotate(args) -> int:
    """Issue a new key under the same label and retire the old one.

    Both are valid until the old one is disabled, so the consumer can be
    reconfigured without downtime.
    """
    import copy

    data = load(args.path)
    existing = [k for k in data["keys"] if k["label"] == args.label and k.get("enabled", True)]
    if not existing:
        print(f"error: no enabled key labelled '{args.label}'", file=sys.stderr)
        return 1

    # Carry the old key's scheduling class across. Without this the replacement
    # silently took mint's default of `normal`, which on a `batch` key removes
    # the whole reason it exists -- rotating the acceptance key would have handed
    # it production priority and nothing would have said so.
    args.admin = existing[0].get("admin", False)
    args.expires = None
    args.scheduling = getattr(args, "scheduling", None) or existing[0].get("scheduling", "normal")

    # The retire-then-mint order is forced: `mint` refuses a duplicate enabled
    # label. What was missing is the rollback. The old version renamed the
    # working key, saved, and then called mint -- which raised AttributeError
    # every time, because `rotate` never defined --scheduling -- leaving the file
    # with the key retired and no replacement issued. Recoverable only by someone
    # who knew to look for a `-retired-` label.
    snapshot = copy.deepcopy(data)
    retired_label = f"{args.label}-retired-{now_iso()[:10]}"
    for k in existing:
        k["label"] = retired_label
    save(args.path, data)

    try:
        code = mint(args)
    except Exception:
        save(args.path, snapshot)
        print("error: minting failed; rolled back, the existing key is untouched",
              file=sys.stderr)
        raise
    if code != 0:
        save(args.path, snapshot)
        print("error: no replacement minted; rolled back, the existing key is untouched",
              file=sys.stderr)
        return code

    print(f"The previous key still works under the label '{retired_label}'. "
          f"Disable it once the consumer is updated:")
    print(f"  python3 scripts/manage_keys.py disable --label {retired_label}")
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", default=DEFAULT_PATH, help="key file location")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("mint", help="create a new key")
    p.add_argument("--label", required=True)
    p.add_argument("--admin", action="store_true", help="may read any client's jobs")
    p.add_argument("--scheduling", choices=("batch", "normal", "interactive"),
                   default="normal",
                   help="scheduling class. `batch` can never outrank normal traffic and "
                        "stands down mid-job when more urgent work queues; use it for "
                        "operator experiments and backfills.")
    p.add_argument("--expires", help="ISO-8601 expiry, e.g. 2027-01-01T00:00:00Z")
    p.set_defaults(func=mint)

    p = sub.add_parser("list", help="list keys (hashes only)")
    p.set_defaults(func=list_keys)

    p = sub.add_parser("disable", help="revoke a key")
    p.add_argument("--label", required=True)
    p.set_defaults(func=disable)

    p = sub.add_parser("rotate", help="issue a replacement key without downtime")
    p.add_argument("--label", required=True)
    p.add_argument("--scheduling", choices=("batch", "normal", "interactive"),
                   default=None,
                   help="override the scheduling class; by default the replacement "
                        "keeps whatever the rotated key had.")
    p.set_defaults(func=rotate)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
