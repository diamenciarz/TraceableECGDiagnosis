"""Shared worker error policy (STA-314).

Both agents classify a worker failure the same way. Retryable provider
codes back off inside ``ResilientChatOpenAI`` (existing BODY_ATTEMPTS /
BODY_BACKOFF_S and the client's ``max_retries``). ``ModelUnreachable``
aborts the run and writes the lead's notice. Every other exception,
including a retryable error that still escapes after those client
retries, becomes that agent's worker error result. The worker itself
never retries. Delay honours a numeric ``Retry-After`` header when the
provider sent one (V7 clients only).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

from ecgpipeline.llm_resilience import (
    BODY_ATTEMPTS,
    BODY_BACKOFF_S,
    RETRYABLE_ERROR_CODES,
    is_retryable_provider_body,
)

MODEL_UNREACHABLE_FILENAME = "model_unreachable.json"
_CLIENT_ATTR = "_worker_error_policy"

OnSlowDown = Callable[[float], None]


class WorkerErrorAction(str, Enum):
    RETRY = "retry"
    ABORT_RUN = "abort_run"
    WORKER_ERROR = "worker_error"


def _http_status(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if 100 <= value <= 599 else None
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if 100 <= parsed <= 599 else None
    return None


def _walk_exceptions(exc: BaseException) -> list[BaseException]:
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    items: list[BaseException] = []
    while stack:
        item = stack.pop()
        marker = id(item)
        if marker in seen:
            continue
        seen.add(marker)
        items.append(item)
        if item.__cause__ is not None:
            stack.append(item.__cause__)
        if item.__context__ is not None:
            stack.append(item.__context__)
    return items


def provider_status_code(exc: BaseException) -> int | None:
    """HTTP status on the exception, its response, or a ``{code: …}`` payload."""
    for item in _walk_exceptions(exc):
        for attr in ("status_code", "status", "code"):
            found = _http_status(getattr(item, attr, None))
            if found is not None:
                return found
        response = getattr(item, "response", None)
        if response is not None:
            found = _http_status(
                getattr(response, "status_code", None) or getattr(response, "status", None)
            )
            if found is not None:
                return found
        if item.args and isinstance(item.args[0], dict):
            payload = item.args[0]
            found = _http_status(payload.get("code", payload.get("status")))
            if found is not None:
                return found
    return None


def retry_after_seconds(exc: BaseException) -> float | None:
    """Numeric ``Retry-After`` (seconds). Unparsable values are ignored."""
    for item in _walk_exceptions(exc):
        direct = getattr(item, "retry_after", None)
        parsed = _parse_retry_after(direct)
        if parsed is not None:
            return parsed
        for headers in (
            getattr(item, "headers", None),
            getattr(getattr(item, "response", None), "headers", None),
        ):
            if headers is None:
                continue
            getter = getattr(headers, "get", None)
            if not callable(getter):
                continue
            raw = getter("Retry-After")
            if raw is None:
                raw = getter("retry-after")
            parsed = _parse_retry_after(raw)
            if parsed is not None:
                return parsed
    return None


def _parse_retry_after(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    text = str(raw).strip()
    if not text:
        return None
    # Numeric Retry-After only (seconds). HTTP-date values fall back to BODY_BACKOFF_S.
    if text.replace(".", "", 1).isdigit():
        return max(0.0, float(text))
    return None


def model_unreachable_path(run_dir: Path) -> Path:
    return Path(run_dir) / MODEL_UNREACHABLE_FILENAME


def notice_from_unreachable(exc: BaseException) -> dict[str, Any]:
    """The same JSON object the lead writes for a provider-down failure."""
    notice_fn = getattr(exc, "notice", None)
    payload = dict(notice_fn()) if callable(notice_fn) else {"message": str(exc)}
    message = str(payload.get("message") or exc)
    return {
        "status": "model_unreachable",
        "detail": message,
        **payload,
        "message": message,
    }


def write_model_unreachable_notice(run_dir: Path, exc: BaseException) -> dict[str, Any]:
    notice = notice_from_unreachable(exc)
    path = model_unreachable_path(run_dir)
    try:
        path.write_text(json.dumps(notice, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass
    return notice


def load_model_unreachable_notice(run_dir: Path | None) -> dict[str, Any] | None:
    if run_dir is None:
        return None
    path = model_unreachable_path(run_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def raise_if_model_unreachable(run_dir: Path | None) -> None:
    notice = load_model_unreachable_notice(run_dir)
    if not notice:
        return
    from ecgpipeline.llm_settings import ModelUnreachable

    raise ModelUnreachable(
        notice.get("message") or notice.get("detail"),
        cause=str(notice.get("cause") or "unknown"),
        status_code=notice.get("status_code"),
        provider_message=str(notice.get("provider_message") or ""),
    )


class WorkerErrorPolicy:
    """Classify a worker exception. Retryable codes back off in the client.

    Bind the policy to a V7 ``ResilientChatOpenAI`` so that client's body
    retries honour ``Retry-After`` and call ``on_slow_down``. The worker
    path only classifies: ``ModelUnreachable`` aborts the run; a retryable
    error that still escapes, and any other exception, stay worker errors.

    ``on_slow_down(delay_s)`` is for the shared worker pool (STA-316): a 429
    (or other retryable code) means the provider asked us to wait. The pool is
    not built here; the callback is the hook it will use to narrow.
    """

    def __init__(
        self,
        *,
        attempts: int = BODY_ATTEMPTS,
        backoff_s: Sequence[float] = BODY_BACKOFF_S,
        sleep: Callable[[float], None] | None = None,
        on_slow_down: OnSlowDown | None = None,
        on_rate_limit: OnSlowDown | None = None,
    ):
        # BODY_ATTEMPTS / BODY_BACKOFF_S: ResilientChatOpenAI body retries
        # (llm_resilience.py). Not new numbers.
        self.attempts = max(1, int(attempts))
        self.backoff_s = tuple(backoff_s) or BODY_BACKOFF_S
        self.sleep = sleep
        self.on_slow_down = on_slow_down
        # A 429 the client is about to retry itself (``delay_s`` = the wait it will sleep).
        self.on_rate_limit = on_rate_limit

    @staticmethod
    def enabled(config: Mapping[str, Any] | None) -> bool:
        return bool(isinstance(config, Mapping) and config.get("worker_error_policy"))

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        **kwargs: Any,
    ) -> WorkerErrorPolicy | None:
        if not cls.enabled(config):
            return None
        return cls(**kwargs)

    @classmethod
    def on_client(cls, llm: Any) -> WorkerErrorPolicy | None:
        policy = getattr(llm, _CLIENT_ATTR, None)
        return policy if isinstance(policy, cls) else None

    def bind(self, llm: Any) -> Any:
        """Attach this policy to a V7 client so retries honour Retry-After."""
        object.__setattr__(llm, _CLIENT_ATTR, self)
        return llm

    def classify(self, exc: BaseException) -> WorkerErrorAction:
        from ecgpipeline.llm_settings import ModelUnreachable

        if isinstance(exc, ModelUnreachable):
            return WorkerErrorAction.ABORT_RUN
        code = provider_status_code(exc)
        if code in RETRYABLE_ERROR_CODES or is_retryable_provider_body(exc):
            return WorkerErrorAction.RETRY
        return WorkerErrorAction.WORKER_ERROR

    def delay_for(self, exc: BaseException, attempt: int) -> float:
        header = retry_after_seconds(exc)
        if header is not None:
            return header
        index = min(max(attempt, 1) - 1, len(self.backoff_s) - 1)
        return float(self.backoff_s[index])

    def abort(self, run_dir: Path | None, exc: BaseException) -> None:
        """Write the lead notice, then re-raise so the run stops."""
        if run_dir is not None:
            write_model_unreachable_notice(run_dir, exc)
        raise exc
