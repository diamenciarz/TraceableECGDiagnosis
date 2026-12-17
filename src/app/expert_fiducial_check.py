"""Background check: did an expert-fiducial edit really change the delineation output?

The request thread never delineates. It asks this module for the outcome of one
check key. A miss queues the check on a single worker thread and the cell shows
``checking`` until the worker has an answer.

Deterministic outcomes (equal digest, different digest, a refusal, an incomplete
output, an unreadable label) are remembered for the life of the process. Transient
ones (a locked label file, labels edited while the check ran) get a back-off and
are never remembered. A check that runs past its deadline is abandoned, its late
answer is dropped, and it is not remembered either.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Hashable

DEADLINE_SECONDS = 60.0
BACKOFF_SECONDS = 10.0
QUEUE_CAP = 64
MAX_ABANDONED = 2

EQUAL = "equal"
DIFFERENT = "different"
CHECKING = "checking"
UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class CheckOutcome:
    """``state`` is equal, different, checking or unavailable; ``reason`` explains unavailable."""

    state: str
    reason: str = ""
    # A transient outcome is shown but never remembered, and is retried after the back-off.
    transient: bool = False


class _Entry:
    def __init__(self) -> None:
        self.future: Future[CheckOutcome] | None = None
        self.started: float | None = None


class CheckPool:
    """One worker, de-duplicated keys, a capped queue, a per-check deadline."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._outcomes: dict[Hashable, CheckOutcome] = {}
        self._inflight: dict[Hashable, _Entry] = {}
        self._backoff: dict[Hashable, tuple[float, CheckOutcome]] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._abandoned = 0

    def reset(self) -> None:
        with self._lock:
            executor, self._executor = self._executor, None
            self._outcomes.clear()
            self._inflight.clear()
            self._backoff.clear()
            self._abandoned = 0
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def pending(self) -> int:
        with self._lock:
            return len(self._inflight)

    def abandoned(self) -> int:
        with self._lock:
            return self._abandoned

    def note_transient(self, key: Hashable, reason: str) -> CheckOutcome:
        """Show ``reason`` as unavailable for the back-off window without remembering it."""
        outcome = CheckOutcome(UNAVAILABLE, reason, transient=True)
        with self._lock:
            self._backoff[key] = (time.monotonic() + BACKOFF_SECONDS, outcome)
        return outcome

    def backing_off(self, key: Hashable) -> CheckOutcome | None:
        with self._lock:
            held = self._backoff.get(key)
            if held is None:
                return None
            until, outcome = held
            if time.monotonic() < until:
                return outcome
            del self._backoff[key]
            return None

    def _abandon(self, key: Hashable) -> CheckOutcome:
        """Abandon the overdue check of ``key``: its worker is lost and its late answer dropped."""
        with self._lock:
            self._inflight.pop(key, None)
            self._abandoned += 1
            outcome = CheckOutcome(UNAVAILABLE, "check timed out", transient=True)
            # The hung thread keeps its worker. Everything else gets a new one.
            executor, self._executor = self._executor, None
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            for other in [item for item, held in self._inflight.items() if held.started is None]:
                del self._inflight[other]
            return outcome

    def lookup(self, key: Hashable) -> CheckOutcome | None:
        with self._lock:
            return self._outcomes.get(key)

    def request(
        self,
        key: Hashable,
        job: Callable[[], CheckOutcome],
        *,
        wait: bool = False,
    ) -> CheckOutcome:
        """The outcome of ``key``: remembered, in flight (``checking``), or newly queued."""
        with self._lock:
            known = self._outcomes.get(key)
            if known is not None:
                return known
            entry = self._inflight.get(key)
            if entry is not None:
                if self._overdue(entry):
                    return self._abandon(key)
            else:
                held = self.backing_off(key)
                if held is not None:
                    return held
                if self._abandoned >= MAX_ABANDONED:
                    return CheckOutcome(UNAVAILABLE, "check could not run: too many checks timed out", transient=True)
                if len(self._inflight) >= QUEUE_CAP:
                    return CheckOutcome(UNAVAILABLE, "check queue is full", transient=True)
                entry = self._submit(key, job)
        if not wait:
            return CheckOutcome(CHECKING)
        return self._wait(key, entry)

    @staticmethod
    def _overdue(entry: _Entry) -> bool:
        return entry.started is not None and time.monotonic() - entry.started > DEADLINE_SECONDS

    def _submit(self, key: Hashable, job: Callable[[], CheckOutcome]) -> _Entry:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert-fiducial-check")
        entry = _Entry()

        def run() -> CheckOutcome:
            entry.started = time.monotonic()
            try:
                outcome = job()
            except BaseException as exc:  # a crash is shown, never remembered
                outcome = CheckOutcome(UNAVAILABLE, f"check failed: {exc}", transient=True)
            with self._lock:
                # An abandoned check answers into the void.
                if self._inflight.get(key) is entry:
                    del self._inflight[key]
                    if outcome.transient:
                        self._backoff[key] = (time.monotonic() + BACKOFF_SECONDS, outcome)
                    else:
                        self._outcomes[key] = outcome
            return outcome

        # The lock is held until the entry is registered, so ``run`` cannot finish first.
        self._inflight[key] = entry
        entry.future = self._executor.submit(run)
        return entry

    def _wait(self, key: Hashable, entry: _Entry) -> CheckOutcome:
        """The CLI's inline wait. The same deadline applies."""
        deadline = time.monotonic() + DEADLINE_SECONDS + 1.0
        while time.monotonic() < deadline:
            try:
                return entry.future.result(timeout=0.05)  # type: ignore[union-attr]
            except Exception:
                pass
            with self._lock:
                if self._inflight.get(key) is not entry:
                    known = self._outcomes.get(key)
                    if known is not None:
                        return known
                    held = self._backoff.get(key)
                    if held is not None:
                        return held[1]
            if self._overdue(entry):
                return self._abandon(key)
        return self._abandon(key)


POOL = CheckPool()


def transient_error(exc: BaseException | None) -> bool:
    """A locked or unreadable-for-now file, not a verdict about the labels."""
    seen: set[int] = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, PermissionError):
            return True
        if isinstance(current, OSError) and getattr(current, "winerror", None) in {5, 32, 33}:
            return True
        current = current.__cause__ or current.__context__
    return False
