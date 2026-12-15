"""Retention sweeper (spec 3.5).

Deletes expired jobs, their artifacts and their reference images, plus expired
uploads. Runs inside the API process on a timer; it touches only the filesystem
and the database, never the GPU.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil

from api import packs
from wis_common import db
from wis_common.config import cfg
from wis_common.timeutil import now_epoch

log = logging.getLogger("wis.retention")

SWEEP_INTERVAL_SECONDS = 300


def _unlink(path: str | None) -> None:
    if not path:
        return
    root = os.path.realpath(cfg.ARTIFACT_DIR)
    real = os.path.realpath(path)
    if not real.startswith(root + os.sep):
        return
    try:
        os.remove(real)
    except OSError:
        pass


def purge_job(conn, job_id: str) -> None:
    """Delete one job, its artifacts and its reference images now."""
    for art in conn.execute("SELECT path FROM artifacts WHERE job_id=?", (job_id,)).fetchall():
        _unlink(art["path"])
    conn.execute("DELETE FROM artifacts WHERE job_id=?", (job_id,))
    conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    shutil.rmtree(os.path.join(cfg.ARTIFACT_DIR, "refs", job_id), ignore_errors=True)
    shutil.rmtree(os.path.join(cfg.ARTIFACT_DIR, "jobs", job_id), ignore_errors=True)


def sweep_once() -> dict:
    conn = db.connect()
    now = now_epoch()
    removed_jobs = 0

    for row in conn.execute("SELECT id FROM jobs WHERE expires_at < ?", (now,)).fetchall():
        purge_job(conn, row["id"])
        removed_jobs += 1

    removed_uploads = 0
    for row in conn.execute("SELECT id, path FROM uploads WHERE expires_at < ?", (now,)).fetchall():
        _unlink(row["path"])
        conn.execute("DELETE FROM uploads WHERE id=?", (row["id"],))
        removed_uploads += 1

    removed_packs = packs.sweep_expired()

    return {"jobs": removed_jobs, "uploads": removed_uploads, "packs": removed_packs}


async def run_forever() -> None:
    while True:
        try:
            result = sweep_once()
            if any(result.values()):
                log.info("retention sweep removed %s", result)
        except Exception:
            log.exception("retention sweep failed")
        await asyncio.sleep(SWEEP_INTERVAL_SECONDS)
