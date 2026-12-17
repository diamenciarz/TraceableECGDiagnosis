"""Retry a chat completion when the provider body cannot be parsed.

The OpenAI SDK client is built with ``max_retries=0``. Transport retries
(timeouts, connection errors, 408, 409, 429, and 5xx) run in this module's
loop, one reservation per attempt, using the openai 3.49 rules. A successful
status whose body is not valid JSON is still retried here as a body retry.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from langchain_openai import ChatOpenAI

from agent_harness.prompt_cache import (
    apply_explicit_breakpoints,
    configure_builder_prompt_cache,
    kb_cache_breakpoint,
    set_kb_cache_breakpoint,
)

logger = logging.getLogger(__name__)

BODY_ATTEMPTS = 5
BODY_BACKOFF_S = (2.0, 4.0, 8.0, 16.0)
RETRYABLE_ERROR_CODES = frozenset({408, 429, 500, 502, 503, 504})
_EXCERPT_CHARS = 400
_UNEXPECTED_PREFIX = "Unexpected response type from OpenAI-compatible endpoint"
_MISSING_CHOICES_PREFIX = "Response missing 'choices'"
_NULL_CHOICES_PREFIX = "Received response with null value for 'choices'"

T = TypeVar("T")

# A worker call that hits the hard deadline is sent once more, not up to the transport limit.
DEADLINE_RETRIES = 1

INITIAL_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 8.0
MAX_RETRY_AFTER_DELAY = 120.0

__all__ = [
    "BODY_ATTEMPTS",
    "DEADLINE_RETRIES",
    "BODY_BACKOFF_S",
    "INITIAL_RETRY_DELAY",
    "MAX_RETRY_AFTER_DELAY",
    "MAX_RETRY_DELAY",
    "ResilientChatOpenAI",
    "call_with_body_retries",
    "call_with_body_retries_async",
    "configure_builder_prompt_cache",
    "is_retryable_provider_body",
    "kb_cache_breakpoint",
    "provider_body_excerpt",
    "set_kb_cache_breakpoint",
    "transport_retry_delay",
]


def _http_code(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _provider_error_code(exc: BaseException) -> int | None:
    if not exc.args or not isinstance(exc.args[0], dict):
        return None
    payload = exc.args[0]
    return _http_code(payload.get("code", payload.get("status")))


def is_retryable_provider_body(exc: BaseException) -> bool:
    """True when another identical chat call might parse.

    Client errors (400, 401, 402, 403, and any other code) are not retried.
    A ValueError is retried only for the malformed-body cases LangChain raises
    after a successful HTTP status, not for an arbitrary message that happens
    to contain a status digit.
    """
    if isinstance(exc, json.JSONDecodeError):
        return True
    if isinstance(exc, UnicodeDecodeError):
        return True
    if isinstance(exc, ValueError):
        if str(exc).startswith(_UNEXPECTED_PREFIX):
            return True
        code = _provider_error_code(exc)
        return code in RETRYABLE_ERROR_CODES
    if isinstance(exc, KeyError):
        missing = exc.args[0] if exc.args else ""
        return str(missing).startswith(_MISSING_CHOICES_PREFIX)
    if isinstance(exc, TypeError) and str(exc).startswith(_NULL_CHOICES_PREFIX):
        return True
    return False


def provider_body_excerpt(exc: BaseException) -> str:
    """Status, content type, and a short body preview. Empty when unknown."""
    try:
        response = getattr(exc, "response", None)
        inner = getattr(response, "http_response", None)
        if inner is not None:
            response = inner
        if response is None:
            return ""
        status = getattr(response, "status_code", None)
        headers = getattr(response, "headers", None)
        content_type = ""
        if headers is not None:
            content_type = str(headers.get("content-type") or "")
        raw = getattr(response, "content", b"")
        if isinstance(raw, str):
            text = raw
        elif isinstance(raw, (bytes, bytearray)):
            text = bytes(raw[: _EXCERPT_CHARS + 80]).decode("utf-8", errors="replace")
        else:
            text = ""
        text = " ".join(text.split())
        if len(text) > _EXCERPT_CHARS:
            text = text[:_EXCERPT_CHARS] + "..."
        return f"status={status} content_type={content_type!r} body={text!r}"
    except Exception:
        return ""


def record_model_retry(
    exc: BaseException,
    *,
    kind: str,
    attempt: int,
    elapsed: float,
    deadline: float | None,
    will_retry: bool,
) -> None:
    """Log one failed model attempt: WARNING always, ``run_log.jsonl`` when a run is active."""
    from ecgpipeline.llm_settings import call_role, effective_deadline
    from ecgpipeline.paid_attempt import is_deadline_error
    from run_records.context import current_agent

    agent = current_agent()
    role = call_role(agent)
    limit = effective_deadline(deadline, role)
    is_deadline = is_deadline_error(exc)
    event = {
        "event": "model_call_deadline" if is_deadline else "model_call_retry",
        "kind": kind,
        "role": role,
        "agent_id": agent.agent_id if agent is not None else None,
        "attempt": int(attempt),
        "error_type": type(exc).__name__,
        "error": str(exc)[:300],
        "elapsed_s": round(float(elapsed), 3),
        "deadline_s": limit,
        "will_retry": bool(will_retry),
    }
    logger.warning(
        "Model call %s (%s, role=%s, agent=%s, attempt %s, %.1fs elapsed, deadline %s s, will_retry=%s): %s",
        event["event"],
        kind,
        role,
        event["agent_id"],
        attempt,
        elapsed,
        limit,
        will_retry,
        type(exc).__name__,
    )
    if will_retry:
        _record_retry_row(exc, kind=kind, attempt=attempt, is_deadline=is_deadline, agent=agent)
    if agent is None or not agent.run_dir:
        return
    try:
        from run_records.log import append_event

        append_event(agent.run_dir, event)
    except Exception:
        logger.debug("Could not write the model retry event to the run log", exc_info=True)


def _retry_reason(exc: BaseException, kind: str, status: int | None, is_deadline: bool) -> str:
    if is_deadline:
        return "timeout"
    if status == 429:
        return "http_429"
    if status is not None and status >= 500:
        return "http_5xx"
    if kind == "body":
        return "invalid_body"
    return "transport"


def _emit_retry_row(fields: dict[str, Any]) -> None:
    """Hand one retry row to the job's cost hook (the single ledger writer)."""
    from ecgpipeline.llm_cost import EVALUATION_COST_HOOK

    hook = EVALUATION_COST_HOOK.get()
    sink = getattr(hook, "retry", None) if hook is not None else None
    if sink is None:
        return
    try:
        sink(fields)
    except Exception:
        logger.debug("Could not write the retry row to the job ledger", exc_info=True)


def _record_retry_row(
    exc: BaseException,
    *,
    kind: str,
    attempt: int,
    is_deadline: bool,
    agent: Any,
) -> None:
    """One ``kind: retry`` row (cost 0) in the job ledger, through the job's cost hook."""
    from agent_harness.errors import provider_status_code, retry_after_seconds

    status = provider_status_code(exc)
    try:
        after = retry_after_seconds(exc)
    except Exception:
        after = None
    _emit_retry_row(
        {
            "attempt": int(attempt),
            "reason": _retry_reason(exc, kind, status, is_deadline),
            "status_code": status,
            "retry_after_s": None if after is None else float(after),
            "agent_id": agent.agent_id if agent is not None else None,
        }
    )


def record_invalid_body_retry(*, attempt: int, agent_id: str | None = None) -> None:
    """One ``retry`` ledger row with ``reason=invalid_body`` for a retry the caller decided on.

    For answers that arrive fine but fail the caller's own validation (a judge's
    ``return_condition`` arguments), where no transport or body error was raised.
    """
    _emit_retry_row(
        {
            "attempt": int(attempt),
            "reason": "invalid_body",
            "status_code": None,
            "retry_after_s": None,
            "agent_id": agent_id,
        }
    )


def _log_attempt(exc: BaseException, attempt: int, attempts: int, delay: float | None) -> None:
    excerpt = provider_body_excerpt(exc)
    detail = f"{type(exc).__name__}: {exc}"
    if excerpt:
        detail = f"{detail}. {excerpt}"
    if delay is None:
        logger.warning(
            "Chat completion returned an unusable body (attempt %s/%s); giving up. %s",
            attempt,
            attempts,
            detail,
        )
        return
    logger.warning(
        "Chat completion returned an unusable body (attempt %s/%s); retrying in %ss. %s",
        attempt,
        attempts,
        delay,
        detail,
    )


def _parse_retry_after(headers: Any, now: Callable[[], float]) -> float | None:
    """openai 3.49 ``_parse_retry_after_header``. Seconds, or None."""
    if headers is None:
        return None
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            delay = float(value)
        except (TypeError, ValueError):
            continue
        text = str(value).strip().lower()
        if delay == math.inf and text not in {"inf", "+inf", "infinity", "+infinity"}:
            return MAX_RETRY_AFTER_DELAY + 1
        return delay / divisor
    retry_header = headers.get("retry-after")
    try:
        retry_date_tuple = email.utils.parsedate_tz(retry_header)
        if retry_date_tuple is None:
            return None
        retry_date = email.utils.mktime_tz(retry_date_tuple)
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    return float(retry_date - now())


def _backoff(retries_taken: int, rand: Callable[[], float]) -> float:
    nb_retries = min(max(int(retries_taken), 0), 1000)
    sleep_seconds = min(INITIAL_RETRY_DELAY * pow(2.0, nb_retries), MAX_RETRY_DELAY)
    timeout = sleep_seconds * (1 - 0.25 * float(rand()))
    return timeout if timeout >= 0 else 0.0


def transport_retry_delay(
    exc: BaseException,
    retries_taken: int,
    max_retries: int,
    *,
    rand: Callable[[], float] = random.random,
    now: Callable[[], float] = time.time,
) -> float | None:
    """Seconds to wait before another send, or None when this error is not retried.

    Matches openai 3.49 ``_should_retry`` / ``_calculate_retry_timeout`` on the
    SDK's own exception classes. The function does not import httpx.
    """
    if int(retries_taken) >= int(max_retries):
        return None
    import openai

    if isinstance(exc, openai.APIConnectionError):
        return _backoff(retries_taken, rand)
    if not isinstance(exc, openai.APIStatusError):
        return None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    retry_after = _parse_retry_after(headers, now)
    if retry_after is not None and math.isfinite(retry_after) and retry_after > MAX_RETRY_AFTER_DELAY:
        return None
    should = None if headers is None else headers.get("x-should-retry")
    status = getattr(exc, "status_code", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    retry = False
    if should == "true":
        retry = True
    elif should == "false":
        retry = False
    elif isinstance(status, int) and (status in {408, 409, 429} or status >= 500):
        retry = True
    if not retry:
        return None
    if retry_after is not None and math.isfinite(retry_after) and 0 < retry_after <= MAX_RETRY_AFTER_DELAY:
        return float(retry_after)
    return _backoff(retries_taken, rand)


def is_wall_clock_error(exc: BaseException) -> bool:
    from ecgpipeline.paid_attempt import is_wall_clock_error as _is

    return _is(exc)


def _worker_deadline_hit(exc: BaseException) -> bool:
    """True for a hard-deadline error raised under the worker deadline (the worker role cap)."""
    from ecgpipeline.llm_settings import worker_deadline_in_force
    from ecgpipeline.paid_attempt import is_deadline_error
    from run_records.context import current_agent

    return is_deadline_error(exc) and worker_deadline_in_force(current_agent())


def _policy_retryable(exc: BaseException, policy: Any) -> bool:
    if is_retryable_provider_body(exc):
        return True
    if policy is None:
        return False
    from agent_harness.errors import WorkerErrorAction

    return policy.classify(exc) is WorkerErrorAction.RETRY


def _policy_delay(exc: BaseException, attempt: int, policy: Any) -> float:
    if policy is not None:
        return float(policy.delay_for(exc, attempt))
    return BODY_BACKOFF_S[min(attempt - 1, len(BODY_BACKOFF_S) - 1)]


def _notify_rate_limit(policy: Any, exc: BaseException, delay: float | None) -> None:
    """Tell the worker pool about a 429 the transport loop is about to wait out and retry.

    Does not retry, wait or classify anything itself.
    """
    hook = getattr(policy, "on_rate_limit", None) if policy is not None else None
    if hook is None or delay is None:
        return
    from agent_harness.errors import provider_status_code

    if provider_status_code(exc) != 429:
        return
    try:
        hook(float(delay))
    except Exception:
        logger.debug("Could not tell the worker pool about a rate limit", exc_info=True)


def call_with_body_retries(
    fn: Callable[[], T],
    *,
    attempts: int = BODY_ATTEMPTS,
    sleep: Callable[[float], None] | None = None,
    policy: Any = None,
    deadline: float | None = None,
) -> T:
    if sleep is not None:
        pause = sleep
    elif policy is not None and getattr(policy, "sleep", None) is not None:
        pause = policy.sleep
    else:
        pause = time.sleep
    for attempt in range(1, attempts + 1):
        started = time.monotonic()
        try:
            return fn()
        except Exception as exc:
            if not _policy_retryable(exc, policy):
                raise
            record_model_retry(
                exc, kind="body", attempt=attempt, elapsed=time.monotonic() - started,
                deadline=deadline, will_retry=attempt < attempts,
            )
            if attempt >= attempts:
                _log_attempt(exc, attempt, attempts, None)
                raise
            delay = _policy_delay(exc, attempt, policy)
            if policy is not None and getattr(policy, "on_slow_down", None) is not None:
                policy.on_slow_down(delay)
            _log_attempt(exc, attempt, attempts, delay)
            pause(delay)
    raise RuntimeError("chat body retry loop exited without a result")


async def call_with_body_retries_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = BODY_ATTEMPTS,
    sleep: Callable[[float], Awaitable[None] | None] | None = None,
    policy: Any = None,
    deadline: float | None = None,
) -> T:
    if sleep is not None:
        pause = sleep
    elif policy is not None and getattr(policy, "sleep", None) is not None:
        pause = policy.sleep
    else:
        pause = asyncio.sleep
    for attempt in range(1, attempts + 1):
        started = time.monotonic()
        try:
            return await fn()
        except Exception as exc:
            if not _policy_retryable(exc, policy):
                raise
            record_model_retry(
                exc, kind="body", attempt=attempt, elapsed=time.monotonic() - started,
                deadline=deadline, will_retry=attempt < attempts,
            )
            if attempt >= attempts:
                _log_attempt(exc, attempt, attempts, None)
                raise
            delay = _policy_delay(exc, attempt, policy)
            if policy is not None and getattr(policy, "on_slow_down", None) is not None:
                policy.on_slow_down(delay)
            _log_attempt(exc, attempt, attempts, delay)
            waited = pause(delay)
            if waited is not None:
                await waited
    raise RuntimeError("chat body retry loop exited without a result")


class ResilientChatOpenAI(ChatOpenAI):
    """ChatOpenAI that retries an unusable provider body before failing the run.

    Transport retries also run here, one seam attempt each. Streamed calls
    pass the seam once and are not retried.
    """

    transport_max_retries: int | None = None
    paid_use_case: str = ""
    call_deadline_s: float | None = None

    def _create_chat_result(self, response, generation_info=None):
        from ecgpipeline.llm_cost import attach_provider_reasoning

        result = super()._create_chat_result(response, generation_info)
        return attach_provider_reasoning(result, response)

    def _output_bound(self) -> int | None:
        from ecgpipeline.llm_settings import MAX_OUTPUT_TOKENS
        from ecgpipeline.paid_attempt import current_price_snapshot, gate_installed, refuse_price

        if not gate_installed():
            return None
        use_case = str(getattr(self, "paid_use_case", "") or "")
        explicit = MAX_OUTPUT_TOKENS.get(use_case) if use_case else None
        if explicit is not None:
            return int(explicit)
        snapshot = current_price_snapshot() or {}
        model = str(getattr(self, "model_name", None) or getattr(self, "model", None) or "")
        row = snapshot.get(model)
        if row == "unavailable" or not isinstance(row, dict):
            refuse_price("price unknown: cannot reserve")
        tokens = row.get("max_completion_tokens") if isinstance(row, dict) else None
        if tokens is None:
            refuse_price("price unknown: cannot reserve")
        return int(tokens)

    def _prepare_payload(self, input_, *, stop=None, **kwargs):
        from agent_harness.prompt_cache import (
            attach_provider_cache_control,
            prompt_cache_isolated,
            route_cache_key_by_run_and_role,
        )
        from ecgpipeline.paid_attempt import (
            StreamingNotSupported,
            begin_attempt,
            gate_installed,
            new_attempt,
            observers,
            prompt_ceiling_bytes,
            refuse_price,
        )

        input_ = apply_explicit_breakpoints(self, input_)
        bound = self._output_bound() if observers() or gate_installed() else None
        if bound is not None:
            kwargs = {**kwargs, "max_tokens": bound}
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if prompt_cache_isolated(self) and isinstance(payload, dict):
            payload = route_cache_key_by_run_and_role(attach_provider_cache_control(payload))
        if not isinstance(payload, dict):
            return payload
        if gate_installed() and payload.get("stream") is True:
            raise StreamingNotSupported()
        if not observers() and not gate_installed():
            return payload
        sent = None
        for key in ("max_completion_tokens", "max_tokens", "max_output_tokens"):
            if key in payload and payload.get(key) is not None:
                sent = int(payload[key])
                break
        if gate_installed() and (sent is None or sent != bound):
            refuse_price("output bound missing: cannot reserve")
        use_case = str(getattr(self, "paid_use_case", "") or "")
        model = str(payload.get("model") or getattr(self, "model_name", None) or getattr(self, "model", "") or "")
        info = new_attempt(
            use_case=use_case,
            model=model,
            payload=dict(payload),
            payload_bytes=prompt_ceiling_bytes(payload),
            max_tokens=sent,
            kind="chat",
        )
        begin_attempt(info)
        return payload

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        return self._prepare_payload(input_, stop=stop, **kwargs)

    def _signal_pool_request_started(self) -> None:
        from agent_harness.worker_pool import WorkerPool

        pool = WorkerPool.on_client(self) or WorkerPool.current()
        if pool is not None:
            pool.first_request_started()

    def _transport_limit(self) -> int:
        raw = getattr(self, "transport_max_retries", None)
        if raw is None:
            return 0
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return 0

    def _record_transport_failure(
        self, exc: BaseException, retries_taken: int, started: float, delay: float | None
    ) -> None:
        from ecgpipeline.paid_attempt import is_deadline_error

        if delay is None and not is_deadline_error(exc):
            return
        record_model_retry(
            exc, kind="transport", attempt=retries_taken + 1, elapsed=time.monotonic() - started,
            deadline=self.call_deadline_s, will_retry=delay is not None,
        )

    def _finish_ok(self, result: Any) -> None:
        from ecgpipeline.llm_cost import usage_from_response
        from ecgpipeline.paid_attempt import finish_result

        finish_result(result, usage_from_response(result))

    def _finish_err(self, exc: BaseException) -> None:
        from ecgpipeline.paid_attempt import finish_error

        finish_error(exc)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from agent_harness.errors import WorkerErrorAction, WorkerErrorPolicy
        from ecgpipeline.llm_settings import ModelUnreachable, is_provider_failure, model_unreachable_from_exc

        parent = super()
        policy = WorkerErrorPolicy.on_client(self)
        transport_limit = self._transport_limit()

        def _call():
            # V7 workers use create_agent + invoke (graph stream_mode="updates"),
            # which lands here. Signal only after the provider has answered so
            # cache-first does not release the rest before the prefix is cached.
            retries_taken = 0
            deadline_hits = 0
            while True:
                started = time.monotonic()
                try:
                    result = parent._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                except Exception as exc:
                    self._finish_err(exc)
                    if is_wall_clock_error(exc):
                        raise  # the worker's own wall clock ended the call: never retried
                    if _worker_deadline_hit(exc):
                        # One retry in total for a deadline hit; the transport limit is not stacked on it.
                        delay = transport_retry_delay(exc, 0, DEADLINE_RETRIES) if deadline_hits < DEADLINE_RETRIES else None
                        deadline_hits += 1
                    else:
                        delay = transport_retry_delay(exc, retries_taken, transport_limit)
                    self._record_transport_failure(exc, retries_taken, started, delay)
                    if delay is None:
                        raise
                    _notify_rate_limit(policy, exc, delay)
                    time.sleep(delay)
                    retries_taken += 1
                    continue
                self._finish_ok(result)
                self._signal_pool_request_started()
                return result

        try:
            return call_with_body_retries(
                _call,
                attempts=policy.attempts if policy is not None else BODY_ATTEMPTS,
                policy=policy,
                deadline=self.call_deadline_s,
            )
        except ModelUnreachable:
            raise
        except Exception as exc:
            if policy is not None and policy.classify(exc) is WorkerErrorAction.RETRY:
                raise
            if _worker_deadline_hit(exc) or is_wall_clock_error(exc):
                # Keep the deadline error: the worker ends undetermined, the run is not aborted.
                raise
            if is_provider_failure(exc):
                raise model_unreachable_from_exc(exc) from exc
            raise

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        from agent_harness.errors import WorkerErrorAction, WorkerErrorPolicy
        from ecgpipeline.llm_settings import ModelUnreachable, is_provider_failure, model_unreachable_from_exc

        parent = super()
        policy = WorkerErrorPolicy.on_client(self)
        transport_limit = self._transport_limit()

        async def _call():
            retries_taken = 0
            deadline_hits = 0
            while True:
                started = time.monotonic()
                try:
                    result = await parent._agenerate(
                        messages, stop=stop, run_manager=run_manager, **kwargs
                    )
                except Exception as exc:
                    self._finish_err(exc)
                    if is_wall_clock_error(exc):
                        raise  # the worker's own wall clock ended the call: never retried
                    if _worker_deadline_hit(exc):
                        delay = transport_retry_delay(exc, 0, DEADLINE_RETRIES) if deadline_hits < DEADLINE_RETRIES else None
                        deadline_hits += 1
                    else:
                        delay = transport_retry_delay(exc, retries_taken, transport_limit)
                    self._record_transport_failure(exc, retries_taken, started, delay)
                    if delay is None:
                        raise
                    _notify_rate_limit(policy, exc, delay)
                    await asyncio.sleep(delay)
                    retries_taken += 1
                    continue
                self._finish_ok(result)
                self._signal_pool_request_started()
                return result

        try:
            return await call_with_body_retries_async(
                _call,
                attempts=policy.attempts if policy is not None else BODY_ATTEMPTS,
                policy=policy,
                deadline=self.call_deadline_s,
            )
        except ModelUnreachable:
            raise
        except Exception as exc:
            if policy is not None and policy.classify(exc) is WorkerErrorAction.RETRY:
                raise
            if _worker_deadline_hit(exc) or is_wall_clock_error(exc):
                # Keep the deadline error: the worker ends undetermined, the run is not aborted.
                raise
            if is_provider_failure(exc):
                raise model_unreachable_from_exc(exc) from exc
            raise

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        # Streamed calls are reserved once and not transport-retried.
        from ecgpipeline.paid_attempt import StreamingNotSupported, gate_installed

        if gate_installed():
            raise StreamingNotSupported()
        try:
            first = True
            for chunk in super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
                if first:
                    self._signal_pool_request_started()
                    first = False
                yield chunk
            self._finish_ok(None)
        except Exception as exc:
            self._finish_err(exc)
            raise

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        from ecgpipeline.paid_attempt import StreamingNotSupported, gate_installed

        if gate_installed():
            raise StreamingNotSupported()
        try:
            first = True
            async for chunk in super()._astream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            ):
                if first:
                    self._signal_pool_request_started()
                    first = False
                yield chunk
            self._finish_ok(None)
        except Exception as exc:
            self._finish_err(exc)
            raise

