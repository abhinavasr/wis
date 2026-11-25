#!/usr/bin/env python3
"""Deterministic retention test (spec 11.11).

Waiting out WIS_RETENTION_HOURS is not practical in a test run, so this expires
a real job by moving its `expires_at` into the past and then runs the same
sweeper the service runs on its timer. It verifies the artifact file is deleted
from disk, the rows are gone, and the job is no longer readable.

Run inside the API container:
    docker compose exec api python /app/scripts/test_retention.py <job_id>
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, "/app")

from api import retention                     # noqa: E402
from wis_common import db                     # noqa: E402
from wis_common.timeutil import now_epoch     # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test_retention.py <job_id>", file=sys.stderr)
        return 2
    job_id = sys.argv[1]
    db.init()
    conn = db.connect()

    row = conn.execute("SELECT id FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        print(f"job {job_id} not found", file=sys.stderr)
        return 1

    artifacts = conn.execute(
        "SELECT id, path FROM artifacts WHERE job_id=?", (job_id,)
    ).fetchall()
    paths = [a["path"] for a in artifacts]
    print(f"job {job_id}: {len(paths)} artifact(s)")
    for p in paths:
        print(f"  before: {p} exists={os.path.exists(p)}")

    conn.execute("UPDATE jobs SET expires_at=? WHERE id=?", (now_epoch() - 1, job_id))
    print("expires_at moved into the past; running the sweeper")

    result = retention.sweep_once()
    print(f"sweep removed: {result}")

    ok = True
    for p in paths:
        gone = not os.path.exists(p)
        print(f"  after : {p} deleted={gone}")
        ok &= gone

    job_gone = conn.execute("SELECT COUNT(*) c FROM jobs WHERE id=?", (job_id,)).fetchone()["c"] == 0
    art_gone = conn.execute("SELECT COUNT(*) c FROM artifacts WHERE job_id=?", (job_id,)).fetchone()["c"] == 0
    print(f"  job row deleted     : {job_gone}")
    print(f"  artifact rows deleted: {art_gone}")

    ok = ok and job_gone and art_gone
    print("\nRETENTION:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
