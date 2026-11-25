"""The single error shape from spec section 4, plus the code table of section 8."""
from __future__ import annotations

# code -> (http status, retryable)
ERROR_TABLE: dict[str, tuple[int, bool]] = {
    "invalid_request": (400, False),
    "model_not_found": (400, False),
    "unsupported_format": (400, False),
    "transparent_unsupported": (400, False),
    "invalid_reference_image": (400, False),
    "unauthorized": (401, False),
    "forbidden_network": (403, False),
    "not_found": (404, False),
    "job_not_cancellable": (409, False),
    "payload_too_large": (413, False),
    "unsupported_media_type": (415, False),
    "alpha_constraints_unmet": (422, False),
    "invalid_json_output": (422, False),
    "rate_limited": (429, True),
    "queue_full": (429, True),
    "model_loading": (503, True),
    "busy": (503, True),
    "unavailable": (503, True),
    "timeout": (504, True),
    "internal_error": (500, True),
}


class WisError(Exception):
    """Raised anywhere in the API; rendered by the global exception handler.

    Nothing here reaches the client except `code`, `message`, `field` and
    `details`; stack traces and paths stay in the server log.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        field: str | None = None,
        details: dict | None = None,
        retry_after: int | None = None,
        headers: dict | None = None,
    ):
        status, retryable = ERROR_TABLE.get(code, (500, True))
        self.code = code
        self.message = message
        self.field = field
        self.details = details
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.headers = headers or {}
        super().__init__(message)

    def body(self, request_id: str) -> dict:
        err: dict = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "request_id": request_id,
        }
        if self.field:
            err["field"] = self.field
        if self.details:
            err["details"] = self.details
        if self.retry_after is not None:
            err["retry_after_seconds"] = self.retry_after
        return {"error": err}
