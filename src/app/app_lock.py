"""One app-wide mutation lock.

Update, Continue, run start, deletes, registry edits, session-folder reserve
and the startup sweep all take ``GENERATED_ROOT/.app_mutation.lock``. The file
is created on demand and never unlinked. A thread may re-enter. The timeout
bounds both the in-process guard and the OS lock.

Lock order, enforced while test mode is on: ``_math_lock``, then this lock,
then a session ``_lock`` or ``_record_lock``. Re-entry does not re-check.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from ecgpipeline.store_writer import LockTimeout, blocking_file_lock

USER_LOCK_TIMEOUT_S = 10.0
BACKGROUND_LOCK_TIMEOUT_S = 60.0

_TEST_MODE = False
_HELD = threading.local()
_APP_DEPTH = threading.local()
_TRASH = threading.local()
_SENSITIVE: list[str] = []
_SENSITIVE_GUARD = threading.Lock()
_TRASH_FLUSHER = None


class AppBusy(RuntimeError):
    """The app lock was not free within the caller's timeout."""

    def __init__(self, holder: str = "") -> None:
        self.holder = str(holder or "")
        detail = "busy, retry"
        if self.holder:
            detail = f"busy, retry (held by {self.holder})"
        super().__init__(detail)


class LockOrderError(RuntimeError):
    """Test mode saw the locks taken in the wrong order."""


def set_lock_test_mode(enabled: bool) -> None:
    global _TEST_MODE
    _TEST_MODE = bool(enabled)


def lock_test_mode() -> bool:
    return bool(_TEST_MODE) or os.environ.get("ECG_LOCK_TEST_MODE") == "1"


def app_lock_path() -> Path:
    """Resolved when the lock is taken, not at import."""
    from ecgpipeline.paths import GENERATED_ROOT

    return Path(GENERATED_ROOT) / ".app_mutation.lock"


def _held_stack() -> list[str]:
    stack = getattr(_HELD, "stack", None)
    if stack is None:
        stack = []
        _HELD.stack = stack
    return stack


def holds_kind(*kinds: str) -> bool:
    wanted = set(kinds)
    return any(kind in wanted for kind in _held_stack())


def app_lock_depth() -> int:
    return int(getattr(_APP_DEPTH, "depth", 0) or 0)


def app_lock_held() -> bool:
    return app_lock_depth() > 0


def _set_app_depth(depth: int) -> None:
    _APP_DEPTH.depth = int(depth)


def note_sensitive(kind: str) -> None:
    """Record a model call or an rmtree that ran while the app lock was held."""
    if not app_lock_held():
        return
    with _SENSITIVE_GUARD:
        _SENSITIVE.append(str(kind))
    if lock_test_mode():
        raise LockOrderError(f"{kind} while the app lock is held")


def sensitive_events() -> list[str]:
    with _SENSITIVE_GUARD:
        return list(_SENSITIVE)


def clear_sensitive_events() -> None:
    with _SENSITIVE_GUARD:
        _SENSITIVE.clear()


def set_trash_flusher(fn) -> None:
    """Called with trash paths after the outermost app lock is released."""
    global _TRASH_FLUSHER
    _TRASH_FLUSHER = fn


def defer_trash(path: Path) -> None:
    """Remember a renamed tree so it is removed only after the app lock is free."""
    pending = getattr(_TRASH, "paths", None)
    if pending is None:
        pending = []
        _TRASH.paths = pending
    pending.append(Path(path))


def _flush_deferred_trash() -> None:
    pending = list(getattr(_TRASH, "paths", []) or [])
    _TRASH.paths = []
    flusher = _TRASH_FLUSHER
    if pending and flusher is not None:
        flusher(pending)


class TrackedRLock:
    """Session ``_lock`` or ``_record_lock``. Test mode can see that this thread holds it."""

    def __init__(self, kind: str) -> None:
        self.kind = str(kind)
        self._lock = threading.RLock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        ok = self._lock.acquire(blocking, timeout)
        if ok:
            _held_stack().append(self.kind)
        return bool(ok)

    def release(self) -> None:
        stack = _held_stack()
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] == self.kind:
                stack.pop(index)
                break
        self._lock.release()

    def __enter__(self) -> "TrackedRLock":
        self.acquire()
        return self

    def __exit__(self, *args: object) -> None:
        self.release()

    def locked(self) -> bool:
        return self.kind in _held_stack()


class TrackedLock:
    """``_math_lock``. Taking it while the app lock is held raises in test mode."""

    def __init__(self, kind: str = "math") -> None:
        self.kind = str(kind)
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self.kind == "math" and lock_test_mode() and app_lock_depth() > 0:
            raise LockOrderError("_math_lock taken under the app lock")
        ok = self._lock.acquire(blocking, timeout)
        if ok:
            _held_stack().append(self.kind)
        return bool(ok)

    def release(self) -> None:
        stack = _held_stack()
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] == self.kind:
                stack.pop(index)
                break
        self._lock.release()

    def __enter__(self) -> "TrackedLock":
        self.acquire()
        return self

    def __exit__(self, *args: object) -> None:
        self.release()

    def locked(self) -> bool:
        return self._lock.locked()


def _timeout_for(*, background: bool, timeout: float | None) -> float:
    if timeout is not None:
        return float(timeout)
    return BACKGROUND_LOCK_TIMEOUT_S if background else USER_LOCK_TIMEOUT_S


@contextmanager
def app_mutation_lock(*, background: bool = False, timeout: float | None = None) -> Iterator[None]:
    """Hold the app lock. Re-entrant per thread. Raises ``AppBusy`` on timeout."""
    depth = app_lock_depth()
    if depth > 0:
        _set_app_depth(depth + 1)
        try:
            yield
        finally:
            _set_app_depth(depth)
        return
    if lock_test_mode() and holds_kind("session", "record"):
        raise LockOrderError("app lock taken while holding a session lock")
    seconds = _timeout_for(background=background, timeout=timeout)
    path = app_lock_path()
    try:
        try:
            with blocking_file_lock(path, timeout=seconds, identify=True):
                _set_app_depth(1)
                try:
                    yield
                finally:
                    _set_app_depth(0)
        except LockTimeout as exc:
            raise AppBusy(str(getattr(exc, "holder", "") or "")) from exc
    finally:
        _flush_deferred_trash()


@contextmanager
def user_app_lock() -> Iterator[None]:
    """User-facing hold. A timeout is HTTP 409 ``busy, retry``."""
    from fastapi import HTTPException

    try:
        with app_mutation_lock(background=False):
            yield
    except AppBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@contextmanager
def background_app_lock() -> Iterator[bool]:
    """Background hold. Yields False when the 60 s timeout fires; the caller logs and continues."""
    try:
        with app_mutation_lock(background=True):
            yield True
    except AppBusy:
        yield False
