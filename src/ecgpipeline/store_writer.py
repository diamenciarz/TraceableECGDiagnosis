"""Cross-process exclusive store ownership.

Policy (b): one exclusive OS file lock for the evaluation store. The process
that acquires it owns the whole attempt-and-index transaction. A competing
process is refused immediately (``WriterRefused``). Threads in the owning
process serialize on a process-local lock and then share that ownership for
one transaction at a time.

``fcntl.flock`` / ``msvcrt.locking`` are released when the process exits, so a
crash does not leave a permanent refusal. This is not a database and not a
distributed lock. Process-local ``RLock``s in ``atomic_io`` do not coordinate
two processes; this module does not pretend they do.

Atomic replace publishes one file. The selection index is a separate
compare-and-swap on a generation number, performed only while this lock is held
and only after the attempt artifacts exist.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ecgpipeline.atomic_io import read_text_locked, replace_text

_PROCESS_GUARDS: dict[str, threading.Lock] = {}
_PROCESS_GUARD = threading.Lock()
_LOCK_DEPTH = threading.local()


class WriterRefused(RuntimeError):
    """Another process owns this store. This process must not write."""


class LockTimeout(TimeoutError):
    """The in-process guard or the OS lock was not acquired in time."""

    def __init__(self, holder: str = "") -> None:
        self.holder = str(holder or "")
        super().__init__(self.holder or "lock timeout")


class SelectionConflict(RuntimeError):
    """The selection generation changed before this transaction committed."""


class DurableWriteError(RuntimeError):
    """A durable manifest or index write failed. Nothing was selected."""


def _guard_for(path: Path) -> threading.Lock:
    key = os.path.normcase(str(path))
    with _PROCESS_GUARD:
        lock = _PROCESS_GUARDS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_GUARDS[key] = lock
        return lock


@contextmanager
def _os_exclusive(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        _lock_fd(fd)
        try:
            yield
        finally:
            _unlock_fd(fd)
    finally:
        os.close(fd)


def _lock_fd(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise WriterRefused("evaluation store writer is owned by another process") from exc
        return
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise WriterRefused("evaluation store writer is owned by another process") from exc


def _lock_key(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    return os.path.normcase(str(resolved))


def _depth_map() -> dict[str, int]:
    depths = getattr(_LOCK_DEPTH, "depths", None)
    if depths is None:
        depths = {}
        _LOCK_DEPTH.depths = depths
    return depths


def read_lock_holder(lock_path: Path) -> str:
    """Pid and thread written after byte 0, or empty when the file has none."""
    try:
        data = Path(lock_path).read_bytes()
    except OSError:
        return ""
    if len(data) <= 1:
        return ""
    return data[1:].split(b"\0", 1)[0].decode("ascii", "replace").strip()


def _write_lock_holder(fd: int) -> None:
    text = f"{os.getpid()} {threading.get_ident()}\n".encode("ascii")
    os.lseek(fd, 1, os.SEEK_SET)
    os.write(fd, text)
    try:
        os.ftruncate(fd, 1 + len(text))
    except OSError:
        pass


def _ensure_lock_byte(fd: int) -> bool:
    """Make sure byte 0 exists. A Windows PermissionError means the byte is held."""
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        size = os.fstat(fd).st_size
    except OSError:
        size = 0
    if size >= 1:
        return True
    try:
        os.write(fd, b"\0")
    except PermissionError:
        return False
    os.lseek(fd, 0, os.SEEK_SET)
    return True


def _blocking_lock_fd(fd: int, *, timeout: float | None = None) -> None:
    """Wait until this process and every other process can hold the lock.

    ``timeout`` bounds the wait. On Windows a PermissionError while creating
    the first lock byte counts as held, and the wait continues.
    """
    deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))

    def _expired() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    if os.name == "nt":
        import msvcrt

        while True:
            if not _ensure_lock_byte(fd):
                if _expired():
                    raise LockTimeout()
                time.sleep(0.05)
                continue
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if _expired():
                    raise LockTimeout()
                time.sleep(0.05)
        return
    import fcntl

    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if _expired():
                raise LockTimeout()
            time.sleep(0.05)


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def blocking_file_lock(
    lock_path: Path,
    *,
    timeout: float | None = None,
    identify: bool = False,
) -> Iterator[None]:
    """Block until ``lock_path`` is free for this thread and for other processes.

    ``path_lock`` and ``file_access`` are process-local RLocks. This one also
    takes an OS file lock (``fcntl.flock`` or ``msvcrt.locking``), so a second
    process waits instead of appending the same rows.

    The same thread may re-enter. ``timeout`` bounds both the in-process guard
    and the OS lock; ``None`` waits. ``identify`` writes this holder's pid and
    thread after byte 0.
    """
    path = Path(lock_path)
    key = _lock_key(path)
    depths = _depth_map()
    held = int(depths.get(key) or 0)
    if held > 0:
        depths[key] = held + 1
        try:
            yield
        finally:
            depths[key] = held
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    guard = _guard_for(path)
    guard_timeout = -1 if timeout is None else float(timeout)
    if not guard.acquire(timeout=guard_timeout):
        raise LockTimeout(read_lock_holder(path))
    fd: int | None = None
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            _blocking_lock_fd(fd, timeout=timeout)
        except LockTimeout:
            raise LockTimeout(read_lock_holder(path)) from None
        if identify:
            _write_lock_holder(fd)
        depths[key] = 1
        try:
            yield
        finally:
            depths[key] = 0
            _unlock_fd(fd)
    finally:
        if fd is not None:
            os.close(fd)
        guard.release()


@contextmanager
def exclusive_store(lock_path: Path) -> Iterator[None]:
    """Hold the store for one whole transaction, or refuse."""
    path = Path(lock_path)
    guard = _guard_for(path)
    with guard:
        with _os_exclusive(path):
            yield


def read_json(path: Path) -> dict[str, Any] | None:
    target = Path(path)
    if not target.is_file():
        return None
    try:
        payload = json.loads(read_text_locked(target))
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise DurableWriteError(f"unreadable store file {target.name}") from exc
    if not isinstance(payload, dict):
        raise DurableWriteError(f"store file {target.name} is not an object")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Durable replace. A failure raises; it is not a best-effort cache write."""
    try:
        replace_text(Path(path), json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        raise DurableWriteError(f"durable write failed for {Path(path).name}") from exc


def publish_selection(
    index_path: Path,
    *,
    attempt_id: str,
    expected_generation: int,
    artifact_ready: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare-and-swap the selected attempt. Caller holds ``exclusive_store``."""
    if not artifact_ready:
        raise DurableWriteError("refusing to select an attempt whose artifacts are not on disk")
    ident = str(attempt_id or "").strip()
    if not ident:
        raise DurableWriteError("attempt id is required")
    current = read_json(index_path) or {"generation": 0, "selected_attempt": None}
    generation = int(current.get("generation") or 0)
    if generation != int(expected_generation):
        raise SelectionConflict(
            f"selection generation is {generation}, not {expected_generation}"
        )
    updated = dict(current)
    if extra:
        updated.update(extra)
    updated["selected_attempt"] = ident
    updated["generation"] = generation + 1
    write_json(index_path, updated)
    return updated
