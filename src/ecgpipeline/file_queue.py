"""Queue for files the builder tools read and write.

Each path has its own lock. Calls on different paths run together. A call
whose path is already in use waits, then continues when that use finishes.
The same thread may enter a path it already holds.

Take the graph lock before ``file_access`` when a call needs both. A nested
``file_access`` may only repeat paths the caller already holds: name every
path the call will touch on the outer ``file_access``. A directory path also
queues the files and folders already inside it.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_GUARD = threading.Lock()
_LOCKS: dict[str, threading.RLock] = {}


def _key(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    return os.path.normcase(str(resolved))


def _lock_for(key: str) -> threading.RLock:
    with _GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


def _keys_for(path: Path) -> list[str]:
    keys = [_key(path)]
    try:
        is_dir = path.is_dir()
    except OSError:
        return keys
    if not is_dir:
        return keys
    try:
        for child in path.rglob("*"):
            keys.append(_key(child))
    except OSError:
        return keys
    return keys


@contextmanager
def file_access(*paths: os.PathLike[str] | str) -> Iterator[None]:
    """Wait until every path is free for this thread, then hold them together."""
    seen: set[str] = set()
    keys: list[str] = []
    for raw in paths:
        for key in _keys_for(Path(raw)):
            if key in seen:
                continue
            seen.add(key)
            keys.append(key)
    keys.sort()
    locks = [_lock_for(key) for key in keys]
    for lock in locks:
        lock.acquire()
    try:
        yield
    finally:
        for lock in reversed(locks):
            lock.release()
