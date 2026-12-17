"""Cooperative stop flag for a live graph-builder run."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from graph_building.paths import STOP_FILENAME

StopMode = Literal["checkpoint", "end_of_turn", "immediate"]
COOPERATIVE_STOP_MODES = frozenset({"checkpoint", "end_of_turn"})


class RunStopped(Exception):
    """Raised when the operator requested a stop and the agent should persist and exit."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stop_path(run_path: Path) -> Path:
    return Path(run_path) / STOP_FILENAME


def parse_stop_mode(mode: str | None) -> StopMode:
    """Map a requested or stored stop mode.

    ``end_of_turn`` is the V7 name for the cooperative stop. Stored
    ``checkpoint`` files keep that name so V5/V6 behaviour is unchanged.
    """
    text = str(mode or "").strip().lower()
    if text == "immediate":
        return "immediate"
    if text == "end_of_turn":
        return "end_of_turn"
    return "checkpoint"


def is_cooperative_stop(mode: StopMode | str | None) -> bool:
    """True for end-of-turn / legacy checkpoint stop, not immediate abort."""
    if mode is None:
        return False
    return parse_stop_mode(str(mode)) in COOPERATIVE_STOP_MODES


def request_stop(run_path: Path, reason: str = "user", mode: StopMode = "checkpoint") -> Path:
    path = stop_path(run_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = parse_stop_mode(mode)
    path.write_text(
        json.dumps(
            {"stop": True, "reason": reason, "mode": chosen, "at": _now()},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def load_stop(run_path: Path | None) -> dict[str, Any] | None:
    if run_path is None:
        return None
    path = stop_path(run_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"stop": True, "mode": "checkpoint"}
    return payload if isinstance(payload, dict) else {"stop": True, "mode": "checkpoint"}


def stop_mode(run_path: Path | None) -> StopMode | None:
    payload = load_stop(run_path)
    if not payload or not payload.get("stop", True):
        return None
    return parse_stop_mode(str(payload.get("mode") or "checkpoint"))


def stop_requested(run_path: Path | None) -> bool:
    return stop_mode(run_path) is not None


def raise_if_stopped(run_path: Path | None) -> None:
    """Abort only for an immediate stop. Cooperative stop waits for the turn boundary."""
    if stop_mode(run_path) == "immediate":
        raise RunStopped("Stop immediately; persist what you can and exit.")
    try:
        from symptom_detection.cache_input_versions import job_still_current
    except Exception:
        return
    if not job_still_current():
        raise RunStopped("Stop immediately; inputs changed.")


def raise_if_checkpoint_stop(run_path: Path | None) -> None:
    mode = stop_mode(run_path)
    if not is_cooperative_stop(mode):
        return
    if mode == "end_of_turn":
        raise RunStopped("Stopped at end of turn.")
    raise RunStopped("Stopped at checkpoint.")


def clear_stop(run_path: Path) -> None:
    path = stop_path(run_path)
    if path.is_file():
        path.unlink()
