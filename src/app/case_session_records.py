"""Persisted case-session runs. The only writer of ``case_sessions/`` folders.

``CaseSession`` calls these hooks. They use ``run_records`` writers and do not
import ``graph_building``. A closed recorder never recreates a deleted folder.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text

logger = logging.getLogger(__name__)
_LOCK_GUARD = threading.Lock()


def case_sessions_root() -> Path:
    from ecgpipeline.paths import GENERATED_ROOT

    return Path(GENERATED_ROOT) / "case_sessions"


def _safe(value: str) -> str:
    cleaned = []
    for char in str(value or "").strip():
        if char.isalnum() or char in "._-":
            cleaned.append(char)
        else:
            cleaned.append("_")
    token = "".join(cleaned).strip("._")
    return token or "unknown"


def _record_lock(session: Any) -> threading.RLock:
    """One lock on the session, held across the closed-check and the write."""
    from app.app_lock import TrackedRLock

    with _LOCK_GUARD:
        lock = getattr(session, "_record_lock", None)
        if lock is None or not hasattr(lock, "acquire"):
            lock = TrackedRLock("record")
            try:
                session._record_lock = lock
            except Exception:
                pass
        return lock


def _enabled(session: Any) -> bool:
    return not bool(getattr(session, "_records_closed", False))


def close_session_record(session: Any) -> None:
    """Stop the recorder. A later write must not recreate the folder."""
    with _record_lock(session):
        try:
            session._records_closed = True
        except Exception:
            pass
        for span in list((getattr(session, "__dict__", {}).get("_timing_spans") or {}).values()):
            span.finish("error")
        getattr(session, "__dict__", {}).pop("_timing_spans", None)


def session_record_open(session: Any) -> bool:
    """True while this recorder may still create or write a folder."""
    with _record_lock(session):
        return _enabled(session)


def session_record_dir(session: Any) -> Path | None:
    with _record_lock(session):
        path = getattr(session, "record_dir", None)
        if path is None or not _enabled(session):
            return None
        folder = Path(path)
        if not folder.is_dir():
            return None
        return folder


def _read_marker(folder: Path) -> str:
    marker = folder / "patient_id.txt"
    if not marker.is_file():
        return ""
    try:
        return marker.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _hash_folder_name(patient_id: str) -> str:
    digest = hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:8]
    return f"{_safe(patient_id)}-{digest}"


def _casefold_child(root: Path, safe: str) -> Path | None:
    """Directory whose name matches ``safe`` on a case-insensitive volume."""
    folded = safe.casefold()
    if not root.is_dir():
        return None
    for child in root.iterdir():
        if child.is_dir() and not child.name.startswith(".") and child.name.casefold() == folded:
            return child
    return None


def _choose_patient_folder(patient_id: str, *, create: bool) -> Path:
    """Pick the folder for this exact id.

    ``.id-<casefold>`` is created with the first id that claims the safe name,
    so two patients that differ only by case cannot both take it. The caller
    holds the patient lock when ``create`` is true.
    """
    root = case_sessions_root()
    safe = _safe(patient_id)
    claim = root / f".id-{safe.casefold()}"
    claim_owner = ""
    if claim.is_file():
        try:
            claim_owner = claim.read_text(encoding="utf-8").strip()
        except OSError:
            claim_owner = ""
    existing = _casefold_child(root, safe)
    marker = _read_marker(existing) if existing is not None else ""
    taken_by_other = (marker and marker != patient_id) or (claim_owner and claim_owner != patient_id)
    if taken_by_other:
        folder = root / _hash_folder_name(patient_id)
    elif existing is not None:
        folder = existing
    else:
        folder = root / safe
    if not create:
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    _remember_patient(folder, patient_id)
    if not taken_by_other and not claim_owner:
        replace_text(claim, patient_id + "\n")
    return folder


def _patient_folder(patient_id: str) -> Path:
    """Folder for this exact patient id. Does not create it."""
    return _choose_patient_folder(patient_id, create=False)


def _reserve_patient_folder(patient_id: str) -> Path:
    """Claim the patient folder. The caller holds the app mutation lock."""
    root = case_sessions_root()
    root.mkdir(parents=True, exist_ok=True)
    return _choose_patient_folder(patient_id, create=True)


def _remember_patient(folder: Path, patient_id: str) -> None:
    marker = folder / "patient_id.txt"
    if marker.is_file():
        return
    replace_text(marker, str(patient_id) + "\n")


def _patient_folders(patient_id: str) -> list[Path]:
    root = case_sessions_root()
    if not root.is_dir():
        return []
    matched = [
        child
        for child in root.iterdir()
        if child.is_dir() and _marker_matches(child, patient_id)
    ]
    if matched:
        return matched
    direct = root / _safe(patient_id)
    if direct.is_dir() and not (direct / "patient_id.txt").is_file():
        return [direct]
    return []


def _marker_matches(folder: Path, patient_id: str) -> bool:
    marker = folder / "patient_id.txt"
    if not marker.is_file():
        return False
    try:
        return marker.read_text(encoding="utf-8").strip() == patient_id
    except OSError:
        return False


def _values_name(session: Any) -> str:
    from app.typed_values import normalize_kb_path, values_file_name

    kb_path = normalize_kb_path(
        str(getattr(session, "graph_path", "") or ""),
        getattr(session, "graph_root", None),
    )
    return values_file_name(str(getattr(session, "signal_id", "") or ""), kb_path)


def typed_values_write_path(session: Any) -> Path | None:
    """The values file for this session, for a write. The caller holds the app lock.

    A closed recorder gets None: a commit that races a delete never recreates the patient
    folder or the file.
    """
    with _record_lock(session):
        if not _enabled(session):
            return None
        root = case_sessions_root()
        root.mkdir(parents=True, exist_ok=True)
        folder = _choose_patient_folder(str(getattr(session, "patient_id", "") or ""), create=True)
        return folder / _values_name(session)


def typed_values_read_path(session: Any) -> Path:
    """The values file for this session, for a read. Creates nothing."""
    folder = _patient_folder(str(getattr(session, "patient_id", "") or ""))
    return folder / _values_name(session)


def typed_values_files(patient_id: str, signal_id: str) -> list[Path]:
    """Values files of one recording, across every folder of this patient."""
    from app.typed_values import is_values_file, signal_prefix

    prefix = signal_prefix(signal_id)
    found: list[Path] = []
    for root in _patient_folders(patient_id):
        if not root.is_dir():
            continue
        found.extend(
            child
            for child in root.iterdir()
            if child.is_file() and child.name.startswith(prefix) and is_values_file(child.name)
        )
    return found


def start_session_record(session: Any) -> Path | None:
    """Open ``case_sessions/<patient>/<time>-<session>/run_manifest.json``.

    The app lock is taken before the recorder lock so a delete holding the app
    lock cannot deadlock against this reserve.
    """
    from app.app_lock import user_app_lock

    with user_app_lock():
        with _record_lock(session):
            return _start_session_record(session)


def _start_session_record(session: Any) -> Path | None:
    if not _enabled(session):
        return None
    existing = getattr(session, "record_dir", None)
    if existing is not None and Path(existing).is_dir():
        return Path(existing)
    from run_records.manifest import start_manifest

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    patient_id = str(getattr(session, "patient_id", "") or "")
    folder = _reserve_patient_folder(patient_id) / f"{stamp}-{_safe(getattr(session, 'id', ''))}"
    kb_hash = ""
    try:
        from app.cache_resolve import kb_hash_for

        kb_hash = str(kb_hash_for(str(getattr(session, "graph_path", "") or "")) or "")
    except Exception:
        kb_hash = ""
    start_manifest(
        folder,
        kind="case_session",
        run_id=str(getattr(session, "id", "") or folder.name),
        metadata={
            "session_id": str(getattr(session, "id", "") or ""),
            "patient_id": str(getattr(session, "patient_id", "") or ""),
            "signal_id": str(getattr(session, "signal_id", "") or ""),
            "kb_hash": kb_hash,
        },
    )
    session.record_dir = folder
    _remember_patient(folder.parent, patient_id)
    return folder


def record_stage(session: Any, payload: dict[str, Any]) -> None:
    """Append one stage event. String and nested ``detail`` values are dropped."""
    with _record_lock(session):
        _record_stage(session, payload)


def _record_stage(session: Any, payload: dict[str, Any]) -> None:
    folder = _open_folder(session)
    if folder is None:
        return
    from run_records.log import append_event

    event: dict[str, Any] = {
        "event": "stage",
        "stage": str(payload.get("stage") or ""),
        "state": str(payload.get("state") or ""),
        "seq": payload.get("seq"),
    }
    if isinstance(payload.get("progress"), (int, float)) and not isinstance(payload.get("progress"), bool):
        event["progress"] = payload.get("progress")
    detail = payload.get("detail")
    if isinstance(detail, dict):
        numeric = {
            str(key): value
            for key, value in detail.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if numeric:
            event["detail"] = numeric
    append_event(folder, event)
    _time_stage(session, folder, event["stage"], event["state"])


def _time_stage(session: Any, folder: Path, stage: str, state: str) -> None:
    """STA-500: pair each stage's ``running`` with its terminal state as one ``timings.jsonl`` row."""
    from ecgpipeline import step_records

    spans = session.__dict__.setdefault("_timing_spans", {})
    if state == "running":
        if stage not in spans:
            spans[stage] = step_records.open_span(
                stage,
                parent=None,
                record_id=str(getattr(session, "signal_id", "") or ""),
                folder=folder,
                bind=False,
            )
    elif state != "queued":
        span = spans.pop(stage, None)
        if span is not None:
            span.finish("error" if state in {"error", "failed", "stopped"} else "ok")


def _open_folder(session: Any) -> Path | None:
    """Caller holds the recorder lock. A closed or missing folder is not created."""
    if not _enabled(session):
        return None
    path = getattr(session, "record_dir", None)
    if path is None:
        return None
    folder = Path(path)
    if not folder.is_dir():
        return None
    return folder


def _looks_like_run(folder: Path) -> bool:
    from ecgpipeline import step_records

    if (folder / "run_manifest.json").is_file() or (folder / "cost.jsonl").is_file():
        return True
    if any((folder / name).is_file() for name in ("continuation.json", "progress.json")):
        return True
    return step_records.execution_log_path(folder).is_file() or bool(step_records.cost_rows(folder))


def _snapshot_lead(session: Any, source: Path) -> Path | None:
    folder = _open_folder(session)
    if folder is None or not source.is_dir():
        return None
    dest = folder / "children" / "mapping-lead"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        target = dest / relative
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        replace_text(target, text)
    from ecgpipeline.step_records import export_run_steps

    export_run_steps(source, dest)
    return dest


def record_child_run(session: Any, stage: str, path: Path | str, *, snapshot_lead: bool = False) -> str | None:
    """Record a child run id. A lead folder is copied into the session first."""
    with _record_lock(session):
        return _record_child_run(session, stage, path, snapshot_lead=snapshot_lead)


def _record_child_run(session: Any, stage: str, path: Path | str, *, snapshot_lead: bool = False) -> str | None:
    folder = _open_folder(session)
    if folder is None:
        return None
    from app.inspector_service import run_id_for_path
    from run_records.log import append_event

    source = Path(path)
    if snapshot_lead:
        copied = _snapshot_lead(session, source)
        if copied is not None:
            source = copied
    if not source.is_dir():
        return None
    if not snapshot_lead and not _looks_like_run(source):
        return None
    ref = run_id_for_path(source)
    if not ref:
        return None
    append_event(folder, {"event": "child_run", "stage": stage, "run_ref": ref})
    return ref


def record_mapping_children(session: Any, payload: Any) -> None:
    if not isinstance(payload, dict):
        return
    with _record_lock(session):
        lead = payload.get("lead_run_dir")
        if lead:
            _record_child_run(session, "mapping", lead, snapshot_lead=True)
        for item in payload.get("run_dirs") or []:
            _record_child_run(session, "mapping", item)
        artifact = payload.get("mapping_artifact")
        if isinstance(artifact, dict):
            for document in artifact.get("documents") or []:
                if isinstance(document, dict) and document.get("run_dir"):
                    _record_child_run(session, "mapping", document["run_dir"])


def context_run_dir(session: Any, kind: str) -> Path | None:
    """Session-owned folder for one context tab. None once the recorder is closed.

    The app lock is taken before the recorder lock. A background timeout leaves
    the tab without a folder; the stage still finishes.
    """
    from app.app_lock import background_app_lock

    with background_app_lock() as held:
        if not held:
            logger.warning("context folder for %s skipped; the app lock was busy", kind)
            return None
        with _record_lock(session):
            root = _start_session_record(session)
            if root is None:
                return None
            folder = root / "context" / _safe(kind)
            folder.mkdir(parents=True, exist_ok=True)
            return folder


def finalize_session_record(session: Any, status: str) -> None:
    with _record_lock(session):
        folder = _open_folder(session)
        if folder is None or not (folder / "run_manifest.json").is_file():
            return
        _finalize(folder, status)


def _finalize(folder: Path, status: str) -> None:
    from run_records.manifest import finalize_manifest

    name = str(status or "interrupted")
    if name == "waiting":
        name = "completed"
    finalize_manifest(folder, status=name)


def _remove_tree(path: Path) -> None:
    """Retire a session tree under the app lock. A busy run raises."""
    from app.tree_delete import retire_tree

    if not path.exists():
        return
    retire_tree(path, trash_root=case_sessions_root(), background=False)


def _drop_empty_case_root() -> None:
    """Remove an empty case-session root. Lock files are never unlinked."""
    root = case_sessions_root()
    if not root.is_dir():
        return
    if any(child.is_dir() for child in root.iterdir()):
        return
    if any(child.name.startswith(".id-") for child in root.iterdir()):
        return
    if any(child.is_file() for child in root.iterdir()):
        return
    try:
        root.rmdir()
    except OSError:
        return


def _release_patient_claim(patient_id: str) -> None:
    root = case_sessions_root()
    claim = root / f".id-{_safe(patient_id).casefold()}"
    if not claim.is_file():
        return
    try:
        owner = claim.read_text(encoding="utf-8").strip()
    except OSError:
        return
    if owner == patient_id:
        claim.unlink(missing_ok=True)


def drop_closed_session_tree(session: Any) -> None:
    """Remove a folder a closed recorder wrote after its delete.

    The app lock is taken before the recorder lock. A timeout writes a marker
    and leaves the folder for the startup sweep. A second live session under
    the same patient keeps that patient's folder.
    """
    from app.app_lock import AppBusy, background_app_lock
    from app.tree_delete import retire_tree, write_delete_marker

    record = getattr(session, "record_dir", None)
    patient_id = str(getattr(session, "patient_id", "") or "")
    try:
        with background_app_lock() as held:
            if not held:
                raise AppBusy("timeout")
            with _record_lock(session):
                if _enabled(session):
                    return
                record = getattr(session, "record_dir", None)
                patient_id = str(getattr(session, "patient_id", "") or "")
            if not record:
                return
            folder = Path(record)
            parent = folder.parent
            if folder.exists():
                retire_tree(folder, trash_root=case_sessions_root(), background=True)
            if not parent.is_dir():
                _release_patient_claim(patient_id)
                return
            from app.typed_values import is_values_tmp

            kept = [
                child
                for child in parent.iterdir()
                if child.name != "patient_id.txt"
                and not child.name.startswith(".")
                and not is_values_tmp(child.name)
            ]
            if kept:
                return
            retire_tree(parent, trash_root=case_sessions_root(), background=True)
            _release_patient_claim(patient_id)
            _drop_empty_case_root()
    except AppBusy:
        logger.warning("session drop left for the startup sweep; the app lock was busy")
        if record:
            write_delete_marker(case_sessions_root(), Path(record))


_CONTEXT_JOIN_S = 0.25


def _join_context_thread(session: Any) -> None:
    """Wait briefly for an in-flight context tab. Do not hold the recorder lock."""
    join = getattr(session, "_join_context", None)
    if not callable(join):
        return
    try:
        join(timeout=_CONTEXT_JOIN_S)
    except Exception:
        logger.exception("context thread did not stop")


def _matching_sessions(patient_id: str, signal_id: str | None = None) -> list[Any]:
    from app.case_session import _SESSIONS

    ident = str(patient_id or "")
    wanted_signal = str(signal_id or "")
    matched: list[Any] = []
    for session in list(_SESSIONS.values()):
        if str(getattr(session, "patient_id", "") or "") != ident:
            continue
        if wanted_signal and str(getattr(session, "signal_id", "") or "") != wanted_signal:
            continue
        matched.append(session)
    return matched


def close_matching_sessions(patient_id: str, *, signal_id: str | None = None) -> list[Any]:
    """Stop matching recorders. The caller holds the app lock and joins outside it."""
    matched = _matching_sessions(patient_id, signal_id)
    for session in matched:
        close_session_record(session)
        try:
            session.stop()
        except Exception:
            pass
    return matched


def join_sessions(sessions: list[Any]) -> None:
    """Wait for context threads. Must run while the app lock is not held."""
    for session in sessions:
        _join_context_thread(session)


def remove_session_trees(patient_id: str, *, signal_id: str | None = None) -> int:
    """Retire session folders. The caller holds the app lock."""
    ident = str(patient_id or "")
    wanted_signal = str(signal_id or "")
    roots = _patient_folders(ident)
    if not roots:
        return 0
    removed = 0
    if not wanted_signal:
        for root in roots:
            _remove_tree(root)
            removed += 1
        _release_patient_claim(ident)
        _drop_empty_case_root()
        return removed
    from app.tree_delete import retire_trees

    targets: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for folder in list(root.iterdir()):
            manifest_path = folder / "run_manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                import json

                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
            meta = payload.get("metadata") if isinstance(payload, dict) else {}
            if str((meta or {}).get("signal_id") or "") != wanted_signal:
                continue
            targets.append(folder)
    trees = len(targets)
    # This recording's typed values go in the same hold. Other recordings' files stay.
    targets.extend(typed_values_files(ident, wanted_signal))
    if targets:
        retire_trees(targets, trash_root=case_sessions_root(), background=False)
    return trees


def delete_case_session_runs(patient_id: str, *, signal_id: str | None = None) -> int:
    """Close matching live sessions, then remove their run folders.

    The context thread is joined outside the app lock, then the trees are
    retired under a fresh hold.
    """
    from app.app_lock import user_app_lock

    with user_app_lock():
        matched = close_matching_sessions(patient_id, signal_id=signal_id)
    join_sessions(matched)
    with user_app_lock():
        return remove_session_trees(patient_id, signal_id=signal_id)
