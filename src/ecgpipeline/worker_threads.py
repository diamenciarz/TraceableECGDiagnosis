"""Shared worker thread files: ``workers/<id>/thread.json``.

Builder and reasoning both save and load through this module. Resume is:
load the thread, append the lead's question, continue the run, save the
longer thread. One lock per worker id so parallel lead tool calls to the
same worker run one after another.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from langchain_core.load import dumpd, load as load_lc
from langchain_core.messages import BaseMessage, HumanMessage

from ecgpipeline.atomic_io import replace_text

THREAD_FILENAME = "thread.json"
WORKERS_DIRNAME = "workers"

_LOCKS_GUARD = threading.Lock()
_WORKER_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def workers_root(run_dir: Path) -> Path:
    return Path(run_dir) / WORKERS_DIRNAME


# Characters Windows refuses in a file or folder name, plus ``%`` (the escape).
# V7 worker ids are ``{kind}:{item}``; a raw ``:`` folder fails on Windows (STA-242).
_UNSAFE_NAME_CHARS = frozenset('%<>:"/\\|?*')


def worker_dir_name(worker_id: str) -> str:
    """Folder name for ``worker_id``: unsafe characters become ``%XX``. Reversible."""
    text = str(worker_id or "").strip()
    out = [
        f"%{ord(ch):02X}" if ch in _UNSAFE_NAME_CHARS or ord(ch) < 32 else ch
        for ch in text
    ]
    if out and out[-1] in {".", " "}:
        out[-1] = f"%{ord(out[-1]):02X}"
    return "".join(out)


def worker_id_from_dir_name(name: str) -> str:
    """Worker id for a folder written by ``worker_dir_name`` (or a legacy raw id)."""
    from urllib.parse import unquote

    return unquote(str(name or ""))


def worker_path(run_dir: Path, worker_id: str) -> Path:
    """``workers/<folder>`` for one worker. Reads a legacy raw-id folder if only that exists."""
    root = workers_root(run_dir)
    raw = str(worker_id or "").strip()
    safe = root / worker_dir_name(raw)
    if safe.name != raw and not safe.exists():
        legacy = root / raw
        if legacy.is_dir():
            return legacy
    return safe


def thread_path(run_dir: Path, worker_id: str) -> Path:
    return worker_path(run_dir, worker_id) / THREAD_FILENAME


def save_worker_thread(run_dir: Path, worker_id: str, messages: Sequence[Any]) -> Path:
    """Write the conversation. Call this before recording the worker's result."""
    serializable: list[Any] = []
    for message in messages:
        if not isinstance(message, BaseMessage):
            continue
        if str(getattr(message, "type", "") or "").lower() in {"remove", "remover"}:
            continue
        serializable.append(dumpd(message))
    path = thread_path(run_dir, worker_id)
    replace_text(path, json.dumps(serializable, ensure_ascii=False) + "\n")
    return path


def load_worker_thread(run_dir: Path, worker_id: str) -> list[BaseMessage]:
    path = thread_path(run_dir, worker_id)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    messages: list[BaseMessage] = []
    for item in payload:
        loaded = load_lc(item, allowed_objects="messages")
        if isinstance(loaded, BaseMessage):
            messages.append(loaded)
    return messages


def list_resumable_worker_ids(run_dir: Path) -> list[str]:
    """Worker ids that have a non-empty saved thread, in directory order."""
    root = workers_root(run_dir)
    if not root.is_dir():
        return []
    found: list[str] = []
    try:
        entries = sorted(root.iterdir(), key=lambda item: item.name)
    except OSError:
        return []
    for entry in entries:
        if not entry.is_dir():
            continue
        path = entry / THREAD_FILENAME
        if not path.is_file():
            continue
        worker_id = worker_id_from_dir_name(entry.name)
        if load_worker_thread(run_dir, worker_id):
            found.append(worker_id)
    return found


def missing_thread_error(
    worker_id: str,
    run_dir: Path,
    *,
    alternative: str,
) -> str:
    ids = list_resumable_worker_ids(run_dir)
    shown = ", ".join(ids) if ids else "(none)"
    return (
        f"Error: worker_id {worker_id!r}: has no stored thread. "
        f"Allowed: a worker id with a saved thread ({shown}). "
        f"{alternative}."
    )


def unknown_worker_error(
    worker_id: str,
    run_dir: Path,
    *,
    alternative: str,
) -> str:
    ids = list_resumable_worker_ids(run_dir)
    shown = ", ".join(ids) if ids else "(none)"
    label = worker_id if str(worker_id or "").strip() else "(empty)"
    return (
        f"Error: worker_id {label!r}: is not a known worker. "
        f"Allowed: a worker id with a saved thread ({shown}). "
        f"{alternative}."
    )


@contextmanager
def worker_lock(run_dir: Path, worker_id: str) -> Iterator[None]:
    """Serialize follow-ups to one worker. Different workers still run in parallel."""
    key = (str(Path(run_dir)), str(worker_id or "").strip())
    with _LOCKS_GUARD:
        lock = _WORKER_LOCKS.setdefault(key, threading.Lock())
    with lock:
        yield


def append_resume_question(thread: Sequence[Any], question: str) -> list[Any]:
    return list(thread) + [HumanMessage(content=str(question or ""))]


def resume_thread(
    run_dir: Path,
    worker_id: str,
    question: str,
    continue_run: Callable[[list[Any]], Any],
    *,
    alternative: str,
) -> tuple[Any | None, str | None]:
    """Load thread, append the question, continue, and let continue_run save.

    Returns ``(result, None)`` on success or ``(None, error)`` when the thread
    is missing. The caller holds no lock; take ``worker_lock`` around this.
    """
    worker_id = str(worker_id or "").strip()
    thread = load_worker_thread(run_dir, worker_id)
    if not thread:
        return None, missing_thread_error(worker_id, run_dir, alternative=alternative)
    continued = append_resume_question(thread, question)
    return continue_run(continued), None
