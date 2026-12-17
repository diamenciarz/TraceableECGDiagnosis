"""Automatic structured error logging for the Graph Viewer backend.

All unexpected errors are written to ``logs/<YYYY-MM-DD>/`` under the backend
root so they can be inspected later, even when the terminal hides output.
"""

from __future__ import annotations

import datetime
import json
import traceback
import uuid
from pathlib import Path
from typing import Any

from fastapi import Request


def _logs_dir() -> Path:
    from symptom_detection.paths import LOGS_DIR

    today = datetime.date.today().isoformat()
    log_dir = LOGS_DIR / today
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _serialize_value(value: Any) -> Any:
    """Best-effort JSON serialization of arbitrary values."""
    try:
        return json.loads(json.dumps(value, default=str))
    except Exception:
        return str(value)


def write_error_log(
    exc: BaseException,
    endpoint: str | None = None,
    request: Request | None = None,
    extra_context: dict[str, Any] | None = None,
) -> Path:
    """Write a structured error log file and return its path."""
    log_dir = _logs_dir()
    log_id = uuid.uuid4().hex[:8]
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    filename = f"error_{timestamp.replace(':', '-')}_{log_id}.json"
    log_path = log_dir / filename

    request_info: dict[str, Any] = {}
    if request is not None:
        try:
            request_info = {
                "method": request.method,
                "url": str(request.url),
                "client": request.client._asdict() if request.client else None,
                "headers": dict(request.headers),
            }
        except Exception as header_exc:
            request_info["headers_error"] = str(header_exc)

    payload: dict[str, Any] = {
        "timestamp": timestamp,
        "log_id": log_id,
        "endpoint": endpoint,
        "request": request_info,
        "exception": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exception(type(exc), exc, exc.__traceback__),
        },
        "context": _serialize_value(extra_context or {}),
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )
    return log_path
