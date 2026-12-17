"""Persisted effective reasoning config for one run directory.

The first seed captures the block. Later seed, execute, qualifier, signal
correction, click-case, reseed and resume read that snapshot. A conflicting
config is rejected. A resume with no snapshot does not invent package defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ecgpipeline.atomic_io import read_text_locked, replace_text

RUN_CONFIG_NAME = "effective_run_config.json"


class RunConfigError(ValueError):
    """The stored run config is missing or a caller tried to replace it."""


def persist_run_config(run_dir: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(config)
    path = Path(run_dir) / RUN_CONFIG_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_text(path, json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")
    return payload


def read_run_config(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / RUN_CONFIG_NAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(read_text_locked(path))
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise RunConfigError(f"unreadable effective config in {path.parent.name}") from exc
    if not isinstance(payload, dict):
        raise RunConfigError("effective config is not an object")
    return payload


def _same_preclose(stored: Mapping[str, Any], incoming: Mapping[str, Any]) -> bool:
    from reasoning.preclose import resolve_preclose_config

    return resolve_preclose_config(stored) == resolve_preclose_config(incoming)


def load_effective_config(
    run_dir: Path,
    agent_name: str,
    config: Mapping[str, Any] | None = None,
    *,
    initialize: bool = False,
) -> dict[str, Any]:
    """Read the captured snapshot. ``initialize`` may write it once."""
    stored = read_run_config(run_dir)
    if stored is not None:
        if config is not None and not _same_preclose(stored, config):
            raise RunConfigError("captured pre-close config cannot be replaced")
        return stored
    if config is None and not initialize:
        raise RunConfigError("this run has no captured config")
    if config is None:
        from reasoning.turn_loop import load_package_config

        config = load_package_config(agent_name)
    payload = dict(config)
    from reasoning.preclose import resolve_preclose_config

    payload["preclose"] = resolve_preclose_config(payload)
    return persist_run_config(run_dir, payload)
