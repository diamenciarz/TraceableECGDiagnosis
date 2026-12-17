"""Opaque JSON file of user UI preferences under ``data/generated/``.

Layout clamp/snap lives in the frontend. This module only reads and writes
the stored object without interpreting pane ratios.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.file_queue import file_access
from symptom_detection.paths import BACKEND_ROOT
from ecgpipeline.atomic_io import read_text_locked

PREFERENCES_PATH = BACKEND_ROOT / "data" / "generated" / "ui_preferences.json"
# STA-215: saved files still use these keys.
LEGACY_PREF_KEYS = {"diagnose_ontology_ratio": "diagnose_kb_ratio"}


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(read_text_locked(path))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return raw


def migrate_ui_preference_keys(data: dict[str, Any]) -> dict[str, Any]:
    """Copy old preference keys onto the current names when the new key is missing."""
    migrated = dict(data)
    migrated.pop("evaluate_after_build", None)
    for old, new in LEGACY_PREF_KEYS.items():
        if new not in migrated and old in migrated:
            migrated[new] = migrated[old]
    return migrated


def load_ui_preferences(path: Path | None = None) -> dict[str, Any]:
    return migrate_ui_preference_keys(_read_json_object(path or PREFERENCES_PATH))


def save_ui_preferences(updates: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    target = path or PREFERENCES_PATH
    with file_access(target):
        current = _read_json_object(target)
        current.update(updates)
        replace_text(target, json.dumps(current, indent=2) + "\n")
    return migrate_ui_preference_keys(current)
