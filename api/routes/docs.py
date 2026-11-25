"""Serve the contract alongside the service (spec 12)."""
from __future__ import annotations

import os

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from api.deps import require_key
from wis_common.errors import WisError

router = APIRouter()

SPEC_PATH = os.environ.get("WIS_SPEC_PATH", "/app/docs/spec.md")


@router.get("/v1/docs.md")
async def docs(key: dict = Depends(require_key)):
    try:
        with open(SPEC_PATH, "r", encoding="utf-8") as fh:
            body = fh.read()
    except OSError:
        raise WisError("not_found", "specification document is not available")
    return Response(body, media_type="text/markdown; charset=utf-8")
