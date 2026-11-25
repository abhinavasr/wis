"""Reference upload endpoint (spec 5.7)."""
from __future__ import annotations

import os

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from api.deps import require_key, request_id_of
from wis_common import db, imageio
from wis_common.config import cfg
from wis_common.errors import WisError
from wis_common.ids import upload_id as new_upload_id
from wis_common.timeutil import iso, now_epoch

router = APIRouter()


@router.post("/v1/uploads")
async def create_upload(request: Request, key: dict = Depends(require_key)):
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    limit = cfg.MAX_REFERENCE_MB * 1024 * 1024

    if ctype == "multipart/form-data":
        form = await request.form()
        part = form.get("file")
        if part is None or not hasattr(part, "read"):
            raise WisError("invalid_request", "a 'file' part is required", field="file")
        data = await part.read()
        declared = part.content_type
    elif ctype.startswith("image/"):
        data = await request.body()
        declared = ctype
    else:
        raise WisError(
            "unsupported_media_type",
            "Content-Type must be multipart/form-data or an image/* type",
        )

    if len(data) > limit:
        raise WisError("payload_too_large", f"upload exceeds the {cfg.MAX_REFERENCE_MB} MB limit")

    info = imageio.validate_reference(data, declared, field="file")

    uid = new_upload_id()
    os.makedirs(cfg.UPLOAD_DIR, exist_ok=True)
    path = os.path.join(cfg.UPLOAD_DIR, f"{uid}.bin")
    with open(path, "wb") as fh:
        fh.write(data)

    now = now_epoch()
    expires = now + cfg.UPLOAD_TTL_HOURS * 3600
    db.connect().execute(
        "INSERT INTO uploads(id, key_id, path, mime, bytes, width, height, created_at, expires_at) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (uid, key["key_id"], path, info["mime"], info["bytes"], info["width"], info["height"], now, expires),
    )

    return JSONResponse(
        {
            "upload_id": uid,
            "bytes": info["bytes"],
            "mime": info["mime"],
            "width": info["width"],
            "height": info["height"],
            "expires_at": iso(expires),
        },
        status_code=201,
        headers={"X-Request-Id": request_id_of(request)},
    )
