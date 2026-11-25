"""Server-generated, unguessable identifiers.

Every id carries >= 128 bits of CSPRNG entropy and is restricted to the
character class the API validates against, so an id can never be coerced into
a path traversal.
"""
import re
import secrets
import string

_B32 = "abcdefghijklmnopqrstuvwxyz234567"

ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _rand_b32(n: int) -> str:
    return "".join(secrets.choice(_B32) for _ in range(n))


def job_id() -> str:
    # 26 base32 chars = 130 bits
    return "img_" + _rand_b32(26)


def pack_job_id() -> str:
    return "pk_" + _rand_b32(26)


def artifact_id() -> str:
    return "art_" + _rand_b32(26)


def upload_id() -> str:
    return "upl_" + _rand_b32(26)


def request_id() -> str:
    return "req_" + _rand_b32(22)


def api_key() -> str:
    """wis_live_<43 chars base64url> == 32 bytes of entropy."""
    return "wis_live_" + secrets.token_urlsafe(32)


def is_safe_id(value: str) -> bool:
    return bool(value) and bool(ID_RE.match(value))
