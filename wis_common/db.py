"""SQLite job store shared by the API container and the worker container.

Both mount the same volume; WAL mode plus a busy timeout is enough for the
one-writer-per-row access pattern here. The API never touches the GPU and the
worker never serves HTTP, so the database is the only coupling between them.
"""
from __future__ import annotations

import json
import sqlite3
import threading

from .config import cfg
from .timeutil import now_epoch

_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id                TEXT PRIMARY KEY,
    key_id            TEXT NOT NULL,
    key_label         TEXT,
    status            TEXT NOT NULL,
    progress          INTEGER NOT NULL DEFAULT 0,
    message           TEXT,
    priority          INTEGER NOT NULL DEFAULT 1,
    created_at        REAL NOT NULL,
    started_at        REAL,
    finished_at       REAL,
    expires_at        REAL NOT NULL,
    model             TEXT,
    seed              INTEGER,
    steps             REAL,
    guidance          REAL,
    attempts          INTEGER NOT NULL DEFAULT 0,
    client_request_id TEXT,
    idempotency_key   TEXT,
    metadata_json     TEXT,
    request_json      TEXT NOT NULL,
    error_json        TEXT,
    cancel_requested  INTEGER NOT NULL DEFAULT 0,
    lease_until       REAL,
    attempts_json     TEXT,
    pack_job_id       TEXT,
    yield_count       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_status_idx  ON jobs(status, priority, created_at);
CREATE INDEX IF NOT EXISTS jobs_key_idx     ON jobs(key_id, status);
CREATE INDEX IF NOT EXISTS jobs_expires_idx ON jobs(expires_at);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_idem_idx
    ON jobs(key_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS artifacts (
    id           TEXT PRIMARY KEY,
    job_id       TEXT NOT NULL,
    idx          INTEGER NOT NULL DEFAULT 0,
    path         TEXT NOT NULL,
    content_type TEXT NOT NULL,
    width        INTEGER,
    height       INTEGER,
    bytes        INTEGER,
    has_alpha    INTEGER,
    sha256       TEXT,
    alpha_json   TEXT,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS artifacts_job_idx ON artifacts(job_id);

CREATE TABLE IF NOT EXISTS uploads (
    id         TEXT PRIMARY KEY,
    key_id     TEXT NOT NULL,
    path       TEXT NOT NULL,
    mime       TEXT,
    bytes      INTEGER,
    width      INTEGER,
    height     INTEGER,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS rate_limit (
    key_id     TEXT PRIMARY KEY,
    tokens     REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS packs (
    id                  TEXT PRIMARY KEY,
    key_id              TEXT NOT NULL,
    key_label           TEXT,
    pack_id             TEXT,
    status              TEXT NOT NULL,
    message             TEXT,
    created_at          REAL NOT NULL,
    started_at          REAL,
    finished_at         REAL,
    expires_at          REAL NOT NULL,
    canvas_w            INTEGER NOT NULL,
    canvas_h            INTEGER NOT NULL,
    callback_url        TEXT,
    request_json        TEXT NOT NULL,
    idempotency_key     TEXT,
    metadata_json       TEXT,
    report_json         TEXT,
    package_path        TEXT,
    package_bytes       INTEGER,
    package_sha256      TEXT,
    callback_state      TEXT NOT NULL DEFAULT 'pending',
    callback_attempts   INTEGER NOT NULL DEFAULT 0,
    callback_next_at    REAL,
    callback_status     INTEGER,
    callback_error      TEXT,
    callback_delivered_at REAL
);
CREATE INDEX IF NOT EXISTS packs_key_idx      ON packs(key_id, status);
CREATE INDEX IF NOT EXISTS packs_status_idx   ON packs(status);
CREATE INDEX IF NOT EXISTS packs_expires_idx  ON packs(expires_at);
CREATE INDEX IF NOT EXISTS packs_callback_idx ON packs(callback_state, callback_next_at);
CREATE UNIQUE INDEX IF NOT EXISTS packs_idem_idx
    ON packs(key_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS pack_layers (
    pack_job_id TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    role        TEXT NOT NULL,
    job_id      TEXT NOT NULL,
    PRIMARY KEY (pack_job_id, idx)
);
CREATE INDEX IF NOT EXISTS pack_layers_job_idx ON pack_layers(job_id);

CREATE TABLE IF NOT EXISTS worker_state (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    heartbeat_at REAL NOT NULL,
    started_at   REAL,
    state_json   TEXT NOT NULL
);

-- One row. The API sets `until` when an LLM call needs the card, and the worker
-- releases its image models and stops loading new ones until that time passes.
--
-- The card holds one tenant at a time. `worker/gpu.py::ensure_free` already
-- evicts ComfyUI and Ollama before image work, but nothing did the reverse: an
-- LLM call arriving while the worker held a diffusers pipeline got whatever VRAM
-- was left, and a 27B then splits across GPU and CPU -- measured 33-75 s per
-- vision call at 32% on GPU, against ~10 s for a model that fits. The API cannot
-- call the worker directly (no control channel, and it owns no GPU), so this row
-- is the channel: the API writes it, the heartbeat loop honours it.
CREATE TABLE IF NOT EXISTS gpu_lease (
    id     INTEGER PRIMARY KEY CHECK (id = 1),
    until  REAL NOT NULL DEFAULT 0,
    holder TEXT
);
INSERT OR IGNORE INTO gpu_lease (id, until, holder) VALUES (1, 0, NULL);
"""


def connect() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(cfg.DB_PATH, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn = conn
    return conn


# Columns added after the first release. `CREATE TABLE IF NOT EXISTS` will not
# alter a table that already exists, so an existing database is migrated here.
MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    # (table, column, declaration)
    ("jobs", "attempts_json", "TEXT"),
    ("jobs", "pack_job_id", "TEXT"),
    ("jobs", "yield_count", "INTEGER NOT NULL DEFAULT 0"),
)


# Indexes over migrated columns. They cannot live in SCHEMA: on a database
# created by an earlier version the column does not exist yet when that script
# runs, and the whole script fails.
POST_MIGRATION_SCHEMA = """
CREATE INDEX IF NOT EXISTS jobs_pack_idx ON jobs(pack_job_id);
"""


def _migrate(conn) -> None:
    for table, column, decl in MIGRATIONS:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not existing:
            continue  # table itself is new; the schema above already has the column
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def init() -> None:
    conn = connect()
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.executescript(POST_MIGRATION_SCHEMA)


def jloads(raw: str | None, default=None):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


def jdumps(value) -> str | None:
    return None if value is None else json.dumps(value, separators=(",", ":"))


# --------------------------------------------------------------------------
# Queue accounting
# --------------------------------------------------------------------------
def queue_counts() -> dict:
    row = connect().execute(
        "SELECT "
        " SUM(status='running') AS running, "
        " SUM(status='queued')  AS queued "
        "FROM jobs"
    ).fetchone()
    return {
        "running": int(row["running"] or 0),
        "queued": int(row["queued"] or 0),
        "capacity": cfg.QUEUE_CAPACITY,
    }


def active_count_for_key(key_id: str) -> int:
    row = connect().execute(
        "SELECT COUNT(*) AS n FROM jobs WHERE key_id=? AND status IN ('queued','running')",
        (key_id,),
    ).fetchone()
    return int(row["n"] or 0)


def queue_position(job_id: str) -> int:
    row = connect().execute("SELECT priority, created_at FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        return 0
    ahead = connect().execute(
        "SELECT COUNT(*) AS n FROM jobs WHERE status='queued' AND "
        "(priority < ? OR (priority = ? AND created_at < ?))",
        (row["priority"], row["priority"], row["created_at"]),
    ).fetchone()
    return int(ahead["n"] or 0) + 1


# --------------------------------------------------------------------------
# Rate limiting (token bucket, refilled continuously)
# --------------------------------------------------------------------------
def take_rate_token(key_id: str, capacity: int, count: int = 1) -> tuple[bool, float, float]:
    """Returns (allowed, remaining, reset_epoch).

    `count` > 1 is all-or-nothing: a pack takes one token per layer, so it is
    either admitted whole or refused whole rather than half-created.
    """
    if capacity <= 0:
        return True, 0.0, now_epoch()
    count = max(1, int(count))
    conn = connect()
    now = now_epoch()
    refill_per_sec = capacity / 3600.0
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT tokens, updated_at FROM rate_limit WHERE key_id=?", (key_id,)).fetchone()
        if row is None:
            tokens = float(capacity)
            updated = now
        else:
            tokens = min(float(capacity), row["tokens"] + (now - row["updated_at"]) * refill_per_sec)
            updated = now
        if tokens >= count:
            tokens -= count
            allowed = True
        else:
            allowed = False
        conn.execute(
            "INSERT INTO rate_limit(key_id, tokens, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(key_id) DO UPDATE SET tokens=excluded.tokens, updated_at=excluded.updated_at",
            (key_id, tokens, updated),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    missing = max(0.0, count - tokens)
    reset = now + (missing / refill_per_sec if refill_per_sec else 0)
    return allowed, float(int(tokens)), reset


# --------------------------------------------------------------------------
# Worker heartbeat
# --------------------------------------------------------------------------
def write_heartbeat(state: dict, started_at: float) -> None:
    connect().execute(
        "INSERT INTO worker_state(id, heartbeat_at, started_at, state_json) VALUES(1,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET heartbeat_at=excluded.heartbeat_at, "
        "started_at=excluded.started_at, state_json=excluded.state_json",
        (now_epoch(), started_at, jdumps(state)),
    )


def read_heartbeat() -> dict | None:
    row = connect().execute("SELECT * FROM worker_state WHERE id=1").fetchone()
    if row is None:
        return None
    return {
        "heartbeat_at": row["heartbeat_at"],
        "started_at": row["started_at"],
        "state": jloads(row["state_json"], {}),
        "age": now_epoch() - row["heartbeat_at"],
    }


# --------------------------------------------------------------------------
# GPU lease -- "one tenant on the card at a time"
# --------------------------------------------------------------------------
def take_gpu_lease(holder: str, seconds: float) -> None:
    """Ask the worker to release the card and keep it free for `seconds`."""
    conn = connect()
    with conn:
        conn.execute("UPDATE gpu_lease SET until = ?, holder = ? WHERE id = 1",
                     (now_epoch() + float(seconds), holder))


def release_gpu_lease(holder: str) -> None:
    """Give the card back early. Only clears a lease this holder still owns."""
    conn = connect()
    with conn:
        conn.execute("UPDATE gpu_lease SET until = 0 WHERE id = 1 AND holder = ?", (holder,))


def gpu_lease_active() -> bool:
    """True while something outside the worker is holding the card."""
    row = connect().execute("SELECT until FROM gpu_lease WHERE id = 1").fetchone()
    return bool(row) and float(row["until"] or 0) > now_epoch()


def any_job_running() -> bool:
    """True while the worker is mid-generation.

    The GPU lease must never preempt a running job: releasing ComfyUI or a
    diffusers pipeline underneath one destroys work already paid for, and on
    2026-09-05 that is exactly what happened -- a lease fired 21 s after a
    ComfyUI job was submitted and pulled its models out mid-generation. An LLM
    call that arrives while an image job holds the card runs degraded instead,
    which is the correct precedence: the image pipeline is the product.
    """
    row = connect().execute(
        "SELECT COUNT(*) AS n FROM jobs WHERE status='running'").fetchone()
    return bool(row) and int(row["n"] or 0) > 0


def claim_queue_slot(job_id: str) -> bool:
    """Take the GPU for a queued job, if it is this job's turn.

    The API uses this for LLM work. An LLM call is GPU work like any other and
    belongs in the same queue as images and video -- ordered, visible on
    /v1/health, cancellable, and subject to the same one-at-a-time rule. Before
    this it went around the queue entirely and had to negotiate for the card
    through a separate lease table, which is why that table needed a preemption
    guard, a busy error and a heartbeat to honour it. A queue needs none of that:
    being next in line IS the negotiation.

    Returns True when the job moved to `running` and now owns the card.
    """
    conn = connect()
    conn.execute("BEGIN IMMEDIATE")
    try:
        # A reservation (a GPU lease taken with reserve, 2027-01-01) holds the card for
        # one key across several steps: that key's own GPU turns still get in, nobody
        # else's. It is neither busy nor ahead for its own key.
        mine = conn.execute(
            "SELECT 1 FROM jobs r JOIN jobs me ON me.id=? WHERE r.status='running' "
            "  AND json_extract(r.request_json, '$.reserve') = 1 AND r.key_id = me.key_id "
            "LIMIT 1", (job_id,)).fetchone() is not None
        busy = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs j JOIN jobs me ON me.id=? "
            "WHERE j.status='running' AND j.id<>me.id "
            "  AND NOT (? AND json_extract(j.request_json, '$.reserve') = 1 "
            "           AND j.key_id = me.key_id)",
            (job_id, 1 if mine else 0),
        ).fetchone()["n"]
        if busy:
            conn.execute("COMMIT")
            return False
        # Strictly ahead in line: anything queued that outranks us, or the same
        # rank queued earlier. Without this an LLM call could jump a pack layer
        # that has been waiting.
        ahead = None if mine else conn.execute(
            "SELECT 1 FROM jobs q JOIN jobs me ON me.id=? "
            "WHERE q.status='queued' AND q.id<>me.id "
            "  AND (q.priority < me.priority "
            "       OR (q.priority = me.priority AND q.created_at < me.created_at)) "
            "LIMIT 1",
            (job_id,),
        ).fetchone()
        if ahead is not None:
            conn.execute("COMMIT")
            return False
        changed = conn.execute(
            "UPDATE jobs SET status='running', started_at=?, progress=1 "
            "WHERE id=? AND status='queued'",
            (now_epoch(), job_id),
        ).rowcount
        conn.execute("COMMIT")
        return bool(changed)
    except Exception:
        conn.execute("ROLLBACK")
        raise


def running_job_kinds() -> list[str]:
    """`kind` of every running job -- '' for an ordinary image job."""
    rows = connect().execute(
        "SELECT request_json FROM jobs WHERE status='running'").fetchall()
    # A reservation is kind llm (the API grants it) but holds no LLM: it must not make
    # the worker unload the models its own key's jobs are about to use.
    out = []
    for r in rows:
        req = jloads(r["request_json"], {}) or {}
        out.append("reserve" if req.get("reserve") else (req.get("kind") or ""))
    return out
