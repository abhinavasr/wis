"""FastAPI dependencies: auth and request identity."""
from __future__ import annotations

from fastapi import Request

from wis_common.auth import authenticate


async def require_key(request: Request) -> dict:
    key = authenticate(request.headers.get("authorization"))
    request.state.key_label = key["label"]
    request.state.key_id = key["key_id"]
    return key


def request_id_of(request: Request) -> str:
    return getattr(request.state, "request_id", "req_unknown")
