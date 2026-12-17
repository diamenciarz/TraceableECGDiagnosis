"""Shared V7 worker pool (STA-316).

One pool per run. Builder ``ask_sections`` and reasoning waves keep their own
dispatch order; they submit jobs here. A thread waiting on pool futures never
holds a slot, so nested ``ask_sections`` calls share one width without
deadlock.
"""

from __future__ import annotations

import contextvars
import os
import random
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

_CLIENT_ATTR = "_worker_pool"
_RUNTIME_KEY = "_worker_pool_runtime"
# Same poll interval as ask_sections' wait(..., timeout=0.25) in
# graph_building/lead_worker.py, so stop_check is noticed while a job waits
# for a slot. Not a quality parameter.
_STOP_POLL_S = 0.25

# Overrides ``worker_pool.max_width`` of every pool built by ``from_config``.
MAX_WIDTH_ENV = "ECGM_POOL_MAX_WIDTH"

# A rate limit (429) pauses new job starts for the provider's Retry-After (or the
# client's backoff), lengthened by up to this fraction at random so the workers do
# not all restart on the same tick, and never longer than the cap. Not a quality parameter.
RATE_LIMIT_JITTER = 0.25
RATE_LIMIT_MAX_PAUSE_S = 30.0
# Rate limits that arrive while the width cut for an earlier one is still in effect are the
# same event: one burst of N parallel 429s halves the width once, not N times.
RATE_LIMIT_MIN_EVENT_S = 1.0

T = TypeVar("T")
StopCheck = Callable[[], bool]
WidthSink = Callable[[dict[str, Any]], None]

_CURRENT: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "agent_harness_worker_pool_current",
    default=None,
)


class WorkerPoolStopped(Exception):
    """Queued job did not start because ``stop_check`` returned True."""


class WorkerPool:
    """Cache-first release, AIMD width, safety ceiling.

    The first job runs alone until ``first_request_started`` (or that job
    finishes or fails). Width starts at ``start_width``, halves on
    ``on_slow_down`` (min 1), and grows by 1 per successful finish, never
    above ``max_width``. Every width change is reported as one
    ``pool_width {from, to, reason}`` event to ``width_sink`` (the run log when
    the pool is built with a run directory) and kept in ``width_events``.
    """

    def __init__(
        self,
        start_width: int,
        max_width: int,
        *,
        stop_check: StopCheck | None = None,
        error_policy: Any | None = None,
        width_sink: WidthSink | None = None,
        clock: Callable[[], float] = time.monotonic,
        rand: Callable[[], float] = random.random,
    ) -> None:
        start = _at_least_one(start_width, "start_width")
        ceiling = _at_least_one(max_width, "max_width")
        if start > ceiling:
            raise ValueError(
                f"worker_pool.start_width ({start}) must be <= max_width ({ceiling})"
            )
        self.start_width = start
        self.max_width = ceiling
        self._width = start
        self._width_sink = width_sink
        self.width_events: list[dict[str, Any]] = []
        self._running = 0
        self._cache_released = False
        self._stop_check = stop_check
        self._lock = threading.Condition()
        self._clock = clock
        self._rand = rand
        self._pause_until = 0.0
        self._event_until = 0.0
        self._executor = ThreadPoolExecutor(
            max_workers=ceiling,
            thread_name_prefix="v7-worker-pool",
        )
        self.error_policy = error_policy
        if error_policy is not None:
            error_policy.on_slow_down = self.on_slow_down
            error_policy.on_rate_limit = self.on_rate_limit

    @staticmethod
    def enabled(config: Mapping[str, Any] | None) -> bool:
        raw = config.get("worker_pool") if isinstance(config, Mapping) else None
        return isinstance(raw, Mapping) and "start_width" in raw and "max_width" in raw

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        *,
        stop_check: StopCheck | None = None,
        error_policy: Any | None = None,
        run_dir: Path | None = None,
    ) -> WorkerPool | None:
        if not cls.enabled(config):
            return None
        assert isinstance(config, Mapping)
        raw = config["worker_pool"]
        pool = cls(
            int(raw["start_width"]),
            _max_width(raw["max_width"]),
            stop_check=stop_check,
            error_policy=error_policy,
            width_sink=None if run_dir is None else _run_log_sink(Path(run_dir)),
        )
        if isinstance(config, dict):
            pool.attach(config)
        return pool

    def attach(self, config: dict[str, Any]) -> None:
        config[_RUNTIME_KEY] = self

    @classmethod
    def attached(cls, config: Mapping[str, Any] | None) -> WorkerPool | None:
        if not isinstance(config, Mapping):
            return None
        pool = config.get(_RUNTIME_KEY)
        return pool if isinstance(pool, cls) else None

    def bind(self, llm: Any) -> Any:
        """Attach this pool to a V7 client so the first request can release the rest."""
        object.__setattr__(llm, _CLIENT_ATTR, self)
        return llm

    @classmethod
    def on_client(cls, llm: Any) -> WorkerPool | None:
        pool = getattr(llm, _CLIENT_ATTR, None)
        return pool if isinstance(pool, cls) else None

    @classmethod
    def current(cls) -> WorkerPool | None:
        return _CURRENT.get()

    @property
    def width(self) -> int:
        with self._lock:
            return self._width

    @property
    def running(self) -> int:
        with self._lock:
            return self._running

    @property
    def cache_released(self) -> bool:
        with self._lock:
            return self._cache_released

    def first_request_started(self) -> None:
        """Call once the provider has answered: generate returned, or first stream chunk."""
        self._open_cache_gate()

    def on_slow_down(self, delay_s: float) -> None:
        """AIMD: a 429 / Retry-After from WorkerErrorPolicy halves width (min 1)."""
        del delay_s
        with self._lock:
            self._emit(self._set_width(max(1, self._width // 2), "slow_down"))
            self._lock.notify_all()

    def on_rate_limit(self, delay_s: float) -> None:
        """A 429 inside a client's own retry loop: cut the width once per event and pause starts.

        ``delay_s`` is the ``Retry-After`` the provider sent, or the client's jittered backoff.
        New jobs wait that long (plus jitter, capped). The width is halved once for a burst of
        simultaneous 429s, then recovers through the usual +1 per finished job. The client's own
        retries are unchanged: this only keeps the pool from starting more requests into a limit.
        """
        wait = min(max(float(delay_s), 0.0), RATE_LIMIT_MAX_PAUSE_S)
        wait *= 1.0 + RATE_LIMIT_JITTER * float(self._rand())
        with self._lock:
            now = self._clock()
            self._pause_until = max(self._pause_until, now + wait)
            if now >= self._event_until:
                self._event_until = now + max(wait, RATE_LIMIT_MIN_EVENT_S)
                self._emit(self._set_width(max(1, self._width // 2), "rate_limit"))
            self._lock.notify_all()

    def interrupt(self) -> None:
        """Wake slot waiters so they re-check ``stop_check``."""
        with self._lock:
            self._lock.notify_all()

    def submit(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        ctx = contextvars.copy_context()

        def wrapped() -> T:
            return ctx.run(lambda: self._run(lambda: fn(*args, **kwargs)))

        return self._executor.submit(wrapped)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=False)

    def __enter__(self) -> WorkerPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown(wait=True)

    def _stopped(self) -> bool:
        return bool(self._stop_check is not None and self._stop_check())

    def _open_cache_gate(self) -> None:
        with self._lock:
            if not self._cache_released:
                self._cache_released = True
                self._lock.notify_all()

    def _can_start(self) -> bool:
        if self._clock() < self._pause_until:
            return False
        limit = 1 if not self._cache_released else self._width
        return self._running < limit

    def _acquire(self) -> None:
        with self._lock:
            while True:
                if self._stopped():
                    raise WorkerPoolStopped(
                        "Queued job skipped because the operator stopped the run."
                    )
                if self._can_start():
                    self._running += 1
                    return
                self._lock.wait(timeout=_STOP_POLL_S)

    def _release_slot(self) -> None:
        with self._lock:
            self._running -= 1
            self._lock.notify_all()

    def _widen(self) -> None:
        with self._lock:
            self._emit(self._set_width(min(self.max_width, self._width + 1), "job_finished"))
            self._lock.notify_all()

    def _set_width(self, to: int, reason: str) -> dict[str, Any] | None:
        """Change the width under ``self._lock``. Returns the event, or None if unchanged."""
        before = self._width
        if to == before:
            return None
        self._width = to
        event = {"event": "pool_width", "from": before, "to": to, "reason": reason}
        self.width_events.append(event)
        return event

    def _emit(self, event: dict[str, Any] | None) -> None:
        """Log under ``self._lock`` so the run log keeps the width timeline in order."""
        if event is None or self._width_sink is None:
            return
        try:
            self._width_sink(dict(event))
        except Exception:
            pass

    def _run(self, job: Callable[[], T]) -> T:
        token = _CURRENT.set(self)
        acquired = False
        success = False
        try:
            if self._stopped():
                self._open_cache_gate()
                raise WorkerPoolStopped(
                    "Queued job skipped because the operator stopped the run."
                )
            self._acquire()
            acquired = True
            if self._stopped():
                raise WorkerPoolStopped(
                    "Queued job skipped because the operator stopped the run."
                )
            result = job()
            success = True
            return result
        finally:
            self._open_cache_gate()
            if acquired:
                if success:
                    self._widen()
                self._release_slot()
            _CURRENT.reset(token)


def notify_first_request_started() -> None:
    """Release the cache-first gate for the pool running this worker, if any."""
    pool = WorkerPool.current()
    if pool is not None:
        pool.first_request_started()


def _max_width(configured: Any) -> int:
    """``ECGM_POOL_MAX_WIDTH`` when set (an int >= 1), else the configured value."""
    raw = os.environ.get(MAX_WIDTH_ENV)
    if raw is None or not raw.strip():
        return int(configured)
    try:
        number = int(raw.strip())
    except ValueError:
        raise ValueError(f"{MAX_WIDTH_ENV} must be an integer >= 1, got {raw!r}") from None
    if number < 1:
        raise ValueError(f"{MAX_WIDTH_ENV} must be an integer >= 1, got {raw!r}")
    return number


def _run_log_sink(run_dir: Path) -> WidthSink:
    def sink(event: dict[str, Any]) -> None:
        from run_records.log import append_event

        append_event(run_dir, event)

    return sink


def _at_least_one(raw: Any, name: str) -> int:
    number = int(raw)
    if number < 1:
        raise ValueError(f"worker_pool.{name} must be >= 1")
    return number
