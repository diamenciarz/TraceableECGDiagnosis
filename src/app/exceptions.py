"""Shared exception handling helpers for FastAPI routes.

Provides a helper that logs unexpected errors before converting them to
HTTPExceptions so CORS headers are still attached.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Request, status

from app.error_logging import write_error_log


def log_and_raise_http(
    exc: BaseException,
    endpoint: str,
    status_code: int,
    detail: str,
    request: Request | None = None,
    extra_context: dict[str, Any] | None = None,
) -> None:
    """Log an exception to disk, then raise an HTTPException.

    Using HTTPException (rather than letting the exception propagate) ensures
    FastAPI's CORS middleware attaches ``Access-Control-Allow-Origin`` even for
    error responses.
    """
    try:
        write_error_log(
            exc=exc,
            endpoint=endpoint,
            request=request,
            extra_context=extra_context,
        )
    except Exception as log_exc:
        # Logging must never mask the original error. Swallow logging failures.
        pass

    raise HTTPException(
        status_code=status_code,
        detail=detail,
    ) from exc
