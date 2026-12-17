"""Immutable lead resolution and note-verdict cache.

Key = candidate-set hash or note hash + prompt version + model.
Stored separately from the extraction cache. Follow-up Q&A lives on these
entries, never on a worker extraction.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ecgpipeline.content_hash import cache_key_hash, prompt_version_token
from mapping import paths as mapping_paths
from symptom_detection.rule_cache import safe_component

KIND_RESOLUTION = "resolution"
NOTE_VERDICT_KIND = "note_verdict"


def resolution_cache_key(
    *,
    candidate_set_hash: str,
    prompt_version: str,
    model: str,
    context_fingerprint: str = "",
    policy: str = "",
) -> str:
    payload: dict[str, Any] = {
        "candidate_set_hash": str(candidate_set_hash or "").strip(),
        "prompt_version": prompt_version_token(prompt_version),
        "model": str(model or "").strip(),
    }
    if context_fingerprint or policy:
        payload["schema"] = "lead-ctx-1"
        payload["context_fingerprint"] = str(context_fingerprint or "")
        payload["policy"] = str(policy or "")
    return cache_key_hash(payload)


def note_verdict_cache_key(
    *,
    note_hash: str,
    prompt_version: str,
    model: str,
    context_fingerprint: str = "",
    policy: str = "",
) -> str:
    payload: dict[str, Any] = {
        "note_hash": str(note_hash or "").strip(),
        "prompt_version": prompt_version_token(prompt_version),
        "model": str(model or "").strip(),
    }
    if context_fingerprint or policy:
        payload["schema"] = "lead-ctx-1"
        payload["context_fingerprint"] = str(context_fingerprint or "")
        payload["policy"] = str(policy or "")
    return cache_key_hash(payload)


class MappingResolutionCache:
    """One immutable JSON file per resolution or note verdict."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else mapping_paths.RESOLUTION_CACHE_DIR

    def path_for(self, key: str) -> Path:
        return self.root / f"{safe_component(key)}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def put(self, key: str, payload: dict[str, Any]) -> bool:
        """Create the entry if missing. Returns True when this call wrote it."""
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(path, flags)
        except FileExistsError:
            return False
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(blob)
        except Exception:
            try:
                path.unlink()
            except OSError:
                pass
            raise
        return True

    def iter_payloads(self) -> list[tuple[Path, dict[str, Any]]]:
        if not self.root.is_dir():
            return []
        rows: list[tuple[Path, dict[str, Any]]] = []
        for path in self.root.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                rows.append((path, payload))
        return rows
