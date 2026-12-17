"""Replace a file as a whole so a reader never sees a truncated write."""

from __future__ import annotations

import logging
import os
import pickle
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Hashable, Iterator
from pathlib import Path

from ecgpipeline.file_queue import file_access

# Safety net only: one writer per key is enforced by ``key_lock``. Five quick tries ~50 ms
# apart cover antivirus / indexer handles; a short tail (about 1.5 s more) covers a reader in
# another code path that still has the destination open on Windows.
_REPLACE_WAIT_S = 0.05
_REPLACE_TAIL_S = (0.1, 0.2, 0.3, 0.4, 0.5)
_REPLACE_ATTEMPTS = 5 + len(_REPLACE_TAIL_S)

_LOG = logging.getLogger(__name__)


_KEY_GUARD = threading.Lock()
_KEY_LOCKS: dict[Hashable, threading.RLock] = {}


@contextmanager
def key_lock(key: Hashable) -> Iterator[None]:
    """One holder per key in this process (the backend is one process with many threads).

    Re-entrant for the same thread. Used for single-writer cache files and single-flight compute.
    """
    with _KEY_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[key] = lock
    with lock:
        yield


def _path_key(path: Path) -> tuple[str, str]:
    path = Path(path)
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    return ("file", os.path.normcase(str(resolved)))


@contextmanager
def path_lock(path: Path) -> Iterator[None]:
    """Serialise readers and the writer of one cache file, so a replace never meets an open handle."""
    with key_lock(_path_key(path)):
        yield


def read_bytes_locked(path: Path) -> bytes:
    """Open, read and close ``path`` while holding its lock."""
    with path_lock(path):
        return Path(path).read_bytes()


def read_text_locked(path: Path, *, encoding: str = "utf-8") -> str:
    with path_lock(path):
        return Path(path).read_text(encoding=encoding)


def _replace_wait(attempt: int) -> float:
    if attempt < 5:
        return _REPLACE_WAIT_S
    tail = attempt - 5
    return _REPLACE_TAIL_S[min(tail, len(_REPLACE_TAIL_S) - 1)] if _REPLACE_WAIT_S else 0.0


def replace_file(tmp: Path, dest: Path) -> None:
    """Move ``tmp`` onto ``dest``.

    Retry when Windows denies the replace because a reader has ``dest`` open.
    ``dest`` is never opened for writing. On failure ``tmp`` is left in place.
    """
    last_error: OSError | None = None
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, dest)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt + 1 < _REPLACE_ATTEMPTS:
                time.sleep(_replace_wait(attempt))
    if last_error is not None:
        raise last_error


def append_text(path: Path, text: str, *, encoding: str = "utf-8", create_parent: bool = True) -> None:
    """Append one complete line once this process is done with ``path``."""
    path = Path(path)
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    payload = text if text.endswith("\n") else text + "\n"
    with file_access(path):
        with path.open("a", encoding=encoding) as handle:
            handle.write(payload)


def append_bytes(path: Path, payload: bytes) -> None:
    """Append one binary chunk under the same path lock as ``append_text``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_access(path):
        with path.open("ab") as handle:
            handle.write(payload)


def replace_text(path: Path, text: str, *, encoding: str = "utf-8", create_parent: bool = True) -> None:
    """Write ``text`` to a sibling temp file, then replace ``path``."""
    path = Path(path)
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp(path)
    with file_access(path), path_lock(path):
        try:
            tmp.write_text(text, encoding=encoding)
            replace_file(tmp, path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def unique_tmp(path: Path, suffix: str = "") -> Path:
    """Sibling temp name unique per write, so two writers of one key never share a temp file.

    ``suffix`` is appended after ``.tmp`` for writers that insist on an extension (``np.savez``).
    """
    path = Path(path)
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp{suffix}")


def write_path_atomic(path: Path, write_to: Callable[[Path], None], *, suffix: str = "") -> None:
    """For writers that take a file name (GraphML, ``np.savez``): write a unique temp, then replace under the path lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path_lock(path):
        tmp = unique_tmp(path, suffix)
        try:
            write_to(tmp)
            replace_file(tmp, path)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def write_atomic(path: Path, write: Callable[[Any], None], *, binary: bool = True, encoding: str = "utf-8") -> None:
    """Write through ``write(handle)`` into a unique temp file, then replace ``path`` (with Windows retries)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path_lock(path):
        _write_atomic_unlocked(path, write, binary=binary, encoding=encoding)


def _write_atomic_unlocked(path: Path, write: Callable[[Any], None], *, binary: bool, encoding: str) -> None:
    tmp = unique_tmp(path)
    try:
        if binary:
            with tmp.open("wb") as handle:
                write(handle)
        else:
            with tmp.open("w", encoding=encoding) as handle:
                write(handle)
        replace_file(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_pickle_atomic(path: Path, payload: Any) -> None:
    write_atomic(path, lambda handle: pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL))


def write_text_atomic(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    write_atomic(path, lambda handle: handle.write(text), binary=False, encoding=encoding)


def cache_write(label: str, write: Callable[[], Any]) -> bool:
    """Run a cache write; a cache is an optimisation, so an OS error only logs a warning."""
    try:
        write()
        return True
    except OSError as exc:
        _LOG.warning("cache write skipped (%s): %s", label, exc)
        return False
