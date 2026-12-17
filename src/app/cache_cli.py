"""``ecgpipeline cache rekey`` and ``cache clear --legacy`` (STA-277)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.cache_keys import is_complete_inputs, missing_input_fields
from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.content_hash import sha256_text
from ecgpipeline.paths import GENERATED_ROOT
from ecgpipeline.content_hash import key_disk_path

SESSION_PATH = GENERATED_ROOT / "cache_rekey_session.json"
DEFAULT_LEGACY_DAYS = 90
PAID_CACHES = ("patient_assignment", "reasoning_results", "context_tabs")
FREE_DIR_CACHES = ("delineation", "rules")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _mtime_age_days(path: Path) -> float:
    try:
        age = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
    except OSError:
        return 0.0
    return age / 86400.0


def _fingerprint(payload: dict[str, Any]) -> str:
    return sha256_text(canonical_json(payload))[:24]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_pickle(path: Path) -> dict[str, Any] | None:
    import pickle

    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _signal_exists(signal_id: str) -> bool:
    recording = str(signal_id or "").strip()
    if not recording:
        return False
    try:
        from app.signal_sources import source_for
        from ecgpipeline.signal_ids import parse_signal_id

        sid = parse_signal_id(recording)
        source_for(sid).content_hash(sid)
        return True
    except Exception:
        return False


def _iter_patient_assignment() -> list[tuple[Path, dict[str, Any]]]:
    from app.patient_assignment_cache import CACHE_DIR, _iter_assignment_files, _read_assignment_payload

    found: list[tuple[Path, dict[str, Any]]] = []
    for path in _iter_assignment_files():
        payload = _read_assignment_payload(path)
        if isinstance(payload, dict):
            found.append((path, payload))
    return found


def _iter_reasoning() -> list[tuple[Path, dict[str, Any]]]:
    from app.reasoning_cache import CACHE_DIR, _read_reasoning_pickle

    found: list[tuple[Path, dict[str, Any]]] = []
    if not CACHE_DIR.is_dir():
        return found
    for path in list(CACHE_DIR.glob("*.pkl")) + list(CACHE_DIR.glob("*/*/*_reasoning.pkl")):
        payload = _read_reasoning_pickle(path)
        if isinstance(payload, dict):
            found.append((path, payload))
    return found


def _iter_context_tabs() -> list[tuple[Path, str, dict[str, Any]]]:
    from app.context_tabs_cache import CACHE_DIR

    found: list[tuple[Path, str, dict[str, Any]]] = []
    if not CACHE_DIR.is_dir():
        return found
    for path in CACHE_DIR.glob("*.json"):
        payload = _read_json(path)
        if not isinstance(payload, dict):
            continue
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            continue
        for token, row in entries.items():
            if isinstance(row, dict):
                found.append((path, str(token), row))
    return found


LEGACY_REASONING_AGENTS = frozenset({"V8", "V9"})


def is_legacy_reasoning_entry(payload: dict[str, Any]) -> bool:
    """True only for a reasoning pickle POSITIVELY identified as a stale V8/V9 report.

    The writer stamps ``agent_version`` (older probes used ``agent_name``). A pickle
    from before ``agent_version`` existed has none and an older ``cache_version``;
    ``_entry_from_payload`` reads that as V8, and so does this check. Needed together:
    the pickle is not newer than this code, the agent is V8 or V9, the entry is not V10-shaped (``mapped_context_only``), and
    its inputs miss an app reasoning key field. A V10, newer, unknown or unreadable
    entry is never legacy: when in doubt, keep (a reasoning report is a paid run).
    """
    from app.reasoning_cache import REASONING_CACHE_VERSION

    inputs = payload.get("inputs", {})
    if inputs is None:
        inputs = {}
    if not isinstance(inputs, dict):
        return False
    if str(inputs.get("mapped_context_only") or "").lower() == "true":
        return False
    try:
        version = int(payload.get("cache_version") or 0)
    except (TypeError, ValueError):
        return False
    if version > REASONING_CACHE_VERSION:
        return False
    agent = str(payload.get("agent_version") or payload.get("agent_name") or "").strip().upper()
    if not agent:
        if version >= REASONING_CACHE_VERSION:
            return False
        agent = "V8"
    if agent not in LEGACY_REASONING_AGENTS:
        return False
    return not is_complete_inputs("reasoning_results", inputs)


def plan_rekey() -> dict[str, Any]:
    """Inspect paid caches. Move only entries that recorded every input."""
    report: dict[str, Any] = {
        "caches": {},
        "would_move": 0,
        "legacy": 0,
        "missing_signal": 0,
        "items": [],
    }
    for name, rows in (
        ("patient_assignment", [(p, None, b) for p, b in _iter_patient_assignment()]),
        ("reasoning_results", [(p, None, b) for p, b in _iter_reasoning()]),
        ("context_tabs", [(p, t, b) for p, t, b in _iter_context_tabs()]),
    ):
        would_move = 0
        legacy = 0
        kept = 0
        missing_signal = 0
        details: list[dict[str, Any]] = []
        for path, token, payload in rows:
            inputs = payload.get("inputs") if isinstance(payload.get("inputs"), dict) else None
            missing = missing_input_fields(name, inputs)
            recording = str(payload.get("signal_id") or "")
            item = {
                "cache": name,
                "path": str(path),
                "token": token,
                "signal_id": recording,
            }
            if missing:
                if name == "reasoning_results" and not is_legacy_reasoning_entry(payload):
                    # V10, newer or unknown: not legacy, never moved, never cleared.
                    kept += 1
                    item["status"] = "kept"
                    details.append(item)
                    continue
                legacy += 1
                item["status"] = "legacy"
                item["missing_inputs"] = missing
                details.append(item)
                continue
            if recording and not _signal_exists(recording):
                missing_signal += 1
                item["status"] = "missing_signal"
                details.append(item)
                continue
            would_move += 1
            item["status"] = "would_move"
            details.append(item)
        report["caches"][name] = {
            "would_move": would_move,
            "legacy": legacy,
            "kept": kept,
            "missing_signal": missing_signal,
        }
        report["would_move"] += would_move
        report["legacy"] += legacy
        report["missing_signal"] += missing_signal
        report["items"].extend(details)
    return report


def _target_for(name: str, payload: dict[str, Any]) -> Path | None:
    inputs = payload.get("inputs") if isinstance(payload.get("inputs"), dict) else None
    if not is_complete_inputs(name, inputs):
        return None
    if name == "patient_assignment":
        from app.cache_keys import patient_values_key_hash
        from app.patient_assignment_cache import CACHE_DIR

        return key_disk_path(CACHE_DIR, patient_values_key_hash(inputs), ".json")
    if name == "reasoning_results":
        from app.cache_keys import reasoning_key_hash
        from app.reasoning_cache import CACHE_DIR

        return key_disk_path(CACHE_DIR, reasoning_key_hash(inputs), ".pkl")
    return None


def apply_rekey(plan: dict[str, Any]) -> dict[str, Any]:
    moved = 0
    for item in plan.get("items") or []:
        if str(item.get("status") or "") != "would_move":
            continue
        path = Path(str(item.get("path") or ""))
        name = str(item.get("cache") or "")
        if name == "context_tabs":
            continue
        payload = _read_json(path) if path.suffix == ".json" else _read_pickle(path)
        if not isinstance(payload, dict):
            continue
        target = _target_for(name, payload)
        if target is None:
            continue
        if path.resolve() == target.resolve():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)
            sidecar = path.with_suffix(".json")
            if name == "reasoning_results" and sidecar.is_file():
                shutil.copy2(sidecar, target.with_suffix(".json"))
        path.unlink(missing_ok=True)
        if name == "reasoning_results":
            path.with_suffix(".json").unlink(missing_ok=True)
        moved += 1
    plan = dict(plan)
    plan["moved"] = moved
    return plan


def save_session(plan: dict[str, Any]) -> None:
    SESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "fingerprint": _fingerprint({"kind": "rekey"}),
        "created_at": _now(),
        "plan": {
            "would_move": plan.get("would_move"),
            "legacy": plan.get("legacy"),
            "missing_signal": plan.get("missing_signal"),
            "caches": plan.get("caches"),
        },
    }
    SESSION_PATH.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def load_session() -> dict[str, Any] | None:
    return _read_json(SESSION_PATH)


def rekey(*, apply: bool) -> dict[str, Any]:
    plan = plan_rekey()
    if not apply:
        save_session(plan)
        return plan
    session = load_session()
    expected = _fingerprint({"kind": "rekey"})
    if not session or str(session.get("fingerprint") or "") != expected:
        raise RuntimeError("ecgpipeline cache rekey --apply refuses unless a dry run with the same inputs ran in this session")
    result = apply_rekey(plan)
    save_session({**plan, "applied": True, "moved": result.get("moved")})
    return result


def _clear_legacy_patient_assignment(days: int) -> list[str]:
    removed: list[str] = []
    for path, payload in _iter_patient_assignment():
        if is_complete_inputs("patient_assignment", payload.get("inputs") if isinstance(payload.get("inputs"), dict) else None):
            continue
        if _mtime_age_days(path) < days:
            continue
        path.unlink(missing_ok=True)
        removed.append(str(path))
    return removed


def _clear_legacy_reasoning(days: int) -> list[str]:
    removed: list[str] = []
    for path, payload in _iter_reasoning():
        if not is_legacy_reasoning_entry(payload):
            continue
        if _mtime_age_days(path) < days:
            continue
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
        removed.append(str(path))
    return removed


def _clear_legacy_context_tabs(days: int) -> list[str]:
    from app.context_tabs_cache import CACHE_DIR, clear_memory
    from ecgpipeline.canonical_json import canonical_json as dumps

    removed: list[str] = []
    if not CACHE_DIR.is_dir():
        return removed
    for path, token, row in _iter_context_tabs():
        if is_complete_inputs("context_tabs", row.get("inputs") if isinstance(row.get("inputs"), dict) else None):
            continue
        if _mtime_age_days(path) < days:
            continue
        payload = _read_json(path)
        if not isinstance(payload, dict):
            continue
        entries = payload.get("entries")
        if not isinstance(entries, dict) or token not in entries:
            continue
        entries.pop(token, None)
        removed.append(f"{path}#{token}")
        if entries:
            path.write_text(dumps(payload), encoding="utf-8")
        else:
            path.unlink(missing_ok=True)
    clear_memory()
    return removed


def _clear_legacy_directories(names: tuple[str, ...]) -> list[str]:
    from symptom_detection.delineation_cache import CACHE_DIR as DELIN_DIR
    from symptom_detection.rule_cache import CACHE_DIR as RULE_DIR

    removed: list[str] = []
    if "delineation" in names and DELIN_DIR.is_dir():
        for child in DELIN_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
                removed.append(str(child))
    if "rules" in names and RULE_DIR.is_dir():
        for child in RULE_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
                removed.append(str(child))
    return removed


def clear_legacy(*, days: int = DEFAULT_LEGACY_DAYS, caches: list[str] | None = None) -> dict[str, Any]:
    chosen = tuple(str(item).strip() for item in (caches or []) if str(item).strip())
    if not chosen:
        chosen = PAID_CACHES
    removed: list[str] = []
    if "patient_assignment" in chosen or not caches:
        removed.extend(_clear_legacy_patient_assignment(days))
    if "reasoning" in chosen or "reasoning_results" in chosen or not caches:
        removed.extend(_clear_legacy_reasoning(days))
    if "context_tabs" in chosen or not caches:
        removed.extend(_clear_legacy_context_tabs(days))
    dirs = tuple(name for name in chosen if name in FREE_DIR_CACHES)
    if dirs:
        removed.extend(_clear_legacy_directories(dirs))
    return {"days": days, "removed": removed, "count": len(removed)}
