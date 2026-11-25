"""ISO-8601 UTC timestamps with milliseconds, as the contract requires."""
from datetime import datetime, timezone


def now_epoch() -> float:
    return datetime.now(timezone.utc).timestamp()


def iso(ts: float | None = None) -> str | None:
    if ts is None:
        return None
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def iso_now() -> str:
    return iso(now_epoch())
