"""Git commit and dirty flag for a run manifest. Failures become nulls."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from ecgpipeline.paths import REPO_ROOT


def _git_output(args: list[str], cwd: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def git_snapshot(cwd: Path | None = None) -> dict[str, Any]:
    """Return ``{"commit": str | None, "dirty": bool | None}``.

    ``dirty`` is true when ``git status --porcelain`` prints anything.
    The status text itself is not kept.
    """
    root = Path(cwd) if cwd is not None else REPO_ROOT
    commit = _git_output(["rev-parse", "HEAD"], root)
    if commit is None:
        return {"commit": None, "dirty": None}
    status = _git_output(["status", "--porcelain"], root)
    dirty: bool | None
    if status is None:
        dirty = None
    else:
        dirty = bool(status.strip())
    return {"commit": commit.strip() or None, "dirty": dirty}


def normalize_git(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"commit": None, "dirty": None}
    raw_commit = value.get("commit")
    commit = str(raw_commit).strip() if isinstance(raw_commit, str) else ""
    dirty = value.get("dirty")
    return {
        "commit": commit or None,
        "dirty": dirty if isinstance(dirty, bool) else None,
    }
