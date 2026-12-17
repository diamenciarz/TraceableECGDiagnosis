"""Progress and UI callbacks.

Methods on ``ProgressHooks`` do nothing. ``notify`` ignores missing methods
and exceptions, so a disconnected or broken UI cannot stop a run.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

_HOOK_LOCK = threading.Lock()
_HOOKS: Any = None
_DEPTH = threading.local()


class ProgressHooks:
    """Override the methods a UI needs. The defaults return without doing work."""

    def on_status(self, run_dir: Path, status: str, note: str = "") -> None:
        return None

    def on_progress(self, run_dir: Path, percent: float, note: str = "") -> None:
        return None

    def on_log(self, run_dir: Path, event: dict[str, Any]) -> None:
        return None

    def on_cost(self, run_dir: Path, tokens: int, cost_usd: float | None) -> None:
        return None

    def on_manifest(self, run_dir: Path, manifest: dict[str, Any]) -> None:
        return None


_DEFAULT = ProgressHooks()


def get_progress_hooks() -> ProgressHooks:
    with _HOOK_LOCK:
        hooks = _HOOKS
    return hooks if hooks is not None else _DEFAULT


def set_progress_hooks(hooks: ProgressHooks | None) -> ProgressHooks | None:
    """Install ``hooks``. ``None`` restores the no-op hooks. Returns the previous object."""
    global _HOOKS
    with _HOOK_LOCK:
        previous = _HOOKS
        _HOOKS = hooks
    return previous


def notify(name: str, /, *args: Any, **kwargs: Any) -> None:
    """Call one hook method. A missing method or any exception is ignored."""
    depth = int(getattr(_DEPTH, "n", 0) or 0)
    if depth >= 3:
        return
    _DEPTH.n = depth + 1
    try:
        hooks = get_progress_hooks()
        method = getattr(hooks, name, None)
        if not callable(method):
            return
        try:
            method(*args, **kwargs)
        except Exception:
            return
    finally:
        _DEPTH.n = depth


def notify_status(run_dir: Path, status: str, note: str = "") -> None:
    notify("on_status", Path(run_dir), str(status), str(note or ""))


def notify_progress(run_dir: Path, percent: float, note: str = "") -> None:
    notify("on_progress", Path(run_dir), float(percent), str(note or ""))


def notify_log(run_dir: Path, event: dict[str, Any]) -> None:
    notify("on_log", Path(run_dir), event)


def notify_cost(run_dir: Path, tokens: int, cost_usd: float | None) -> None:
    notify("on_cost", Path(run_dir), int(tokens), cost_usd)


def notify_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    notify("on_manifest", Path(run_dir), manifest)
