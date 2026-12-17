"""Patient profiles are pointers to ECG recordings and context documents.

The registry lives at ``<uploaded_root>/patients.json``. Recordings live at
``uploaded/<patient>/<signal>/{signal.npy,label.json,context.txt}``. Patient-wide
notes stay in ``documents/``. Per-signal context is the sibling ``context.txt``.
"""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from symptom_detection.delineation_cache import cached_signal_ids as delineation_cached_signal_ids
from symptom_detection.delineation_cache import delete_delineation_files
from app.patient_assignment_cache import delete_assignment_files
from kb.qualifier_context import append_missing_patient_lines, split_recording_label
from app.reasoning_cache import delete_reasoning_files
from symptom_detection.rule_cache import cached_signal_ids as rule_cached_signal_ids
from symptom_detection.rule_cache import delete_rule_files
from symptom_detection.signal_catalog import (
    SignalRecord,
    CONTEXT_FILENAME,
    CONTEXT_FORMAT_FILENAME,
    context_format_path,
    context_original_path,
    context_path,
    decode_signal_id,
    encode_signal_id,
    json_path,
    list_records,
    npy_path,
    recording_dir,
)
from literature.packages import original_format_for_suffix
from app.signal_documents import (
    DOCUMENT_SUFFIXES,
    extract_pdf_text,
    original_sidecar,
    resolve_document,
    reset_document_text,
    save_document_text,
    store_document,
)

SCHEMA_VERSION = 1
_ID_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_RESERVED_IDS = {"evaluation", "documents"}


def _registry_mutation(fn):
    """Hold the app lock across one registry load, change, and save."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        from app.app_lock import user_app_lock

        with user_app_lock():
            return fn(*args, **kwargs)

    return wrapped


def registry_path(uploaded_root: Path) -> Path:
    return Path(uploaded_root) / "patients.json"


def list_patients(signal_root: Path, uploaded_root: Path) -> dict[str, Any]:
    registry = ensure_registry(signal_root, uploaded_root)
    cached = delineation_cached_signal_ids() | rule_cached_signal_ids()
    patients = [
        _patient_payload(patient, signal_root, uploaded_root, cached)
        for patient in registry["patients"]
    ]
    return {"patients": patients}


@_registry_mutation
def create_patient(signal_root: Path, uploaded_root: Path, name: str) -> dict[str, str]:
    registry = ensure_registry(signal_root, uploaded_root)
    display = _require_display_name(name, registry["patients"])
    patient_id = _allocate_id(display, {item["id"] for item in registry["patients"]})
    registry["patients"].append({
        "id": patient_id,
        "name": display,
        "kind": "user",
        "signal_ids": [],
        "documents": [],
    })
    _save(uploaded_root, registry)
    return {"id": patient_id, "name": display, "kind": "user"}


@_registry_mutation
def rename_patient(signal_root: Path, uploaded_root: Path, patient_id: str, name: str) -> dict[str, str]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_patient(registry, patient_id)
    display = _require_display_name(name, registry["patients"], allow_id=patient["id"])
    patient["name"] = display
    _save(uploaded_root, registry)
    return {"id": patient["id"], "name": display, "kind": "user"}


def delete_patient(signal_root: Path, uploaded_root: Path, patient_id: str) -> dict[str, str]:
    from app.app_lock import user_app_lock
    from app.case_session_records import close_matching_sessions, join_sessions, remove_session_trees
    from app.tree_delete import TreeBusy
    from mapping.delete import delete_patient_extractions

    with user_app_lock():
        registry = ensure_registry(signal_root, uploaded_root)
        patient = _require_patient(registry, patient_id)
        if patient["signal_ids"]:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Remove this patient's signals before deleting the patient",
            )
        closed = close_matching_sessions(patient_id)
    join_sessions(closed)
    with user_app_lock():
        registry = _load(uploaded_root)
        patient = _require_patient(registry, patient_id)
        if patient["signal_ids"]:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Remove this patient's signals before deleting the patient",
            )
        try:
            delete_patient_extractions(patient_id)
            remove_session_trees(patient_id)
        except TreeBusy as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=exc.detail) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"close the file and retry: {exc}",
            ) from exc
        registry = _load(uploaded_root)
        patient = _require_patient(registry, patient_id)
        if patient["signal_ids"]:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Remove this patient's signals before deleting the patient",
            )
        registry["patients"] = [item for item in registry["patients"] if item["id"] != patient["id"]]
        _save(uploaded_root, registry)
        return {"deleted": patient["id"]}


@_registry_mutation
def add_patient_documents(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    files: list[tuple[str, bytes]],
) -> dict[str, Any]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_patient(registry, patient_id)
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Choose at least one document")
    stored: list[dict[str, str]] = []
    try:
        for filename, data in files:
            stored.append(store_document(uploaded_root, filename, data))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    seen = {item["link"] for item in patient["documents"]}
    for item in stored:
        if item["link"] in seen:
            continue
        patient["documents"].append({
            "name": item["name"],
            "link": item["link"],
            "text_link": item.get("text_link") or item["link"],
        })
        seen.add(item["link"])
    _save(uploaded_root, registry)
    payload = _patient_payload(patient, signal_root, uploaded_root, set())
    warnings = [item["warning"] for item in stored if item.get("warning")]
    return {"patient_id": patient["id"], "documents": payload["documents"], "warnings": warnings}


@_registry_mutation
def rename_patient_document(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    link: str,
    name: str,
) -> dict[str, str]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_patient(registry, patient_id)
    target = str(link or "").strip()
    owned = next((item for item in patient["documents"] if item["link"] == target), None)
    if owned is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown document '{target}'")
    display = " ".join(str(name or "").split())
    if not display:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter a document name")
    folded = display.casefold()
    for item in patient["documents"]:
        if item["link"] != owned["link"] and str(item["name"]).casefold() == folded:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"A document named {item['name']} already exists",
            )
    owned["name"] = display
    _save(uploaded_root, registry)
    return {"patient_id": patient["id"], "link": owned["link"], "name": display}


@_registry_mutation
def rename_patient_signal(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
    name: str,
) -> dict[str, str]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "renamed")
    kind, dataset, old_name = decode_signal_id(signal_id)
    new_name = _require_recording_name(name)
    if new_name == old_name:
        return {"patient_id": patient["id"], "signal_id": signal_id, "name": old_name}
    source = recording_dir(uploaded_root, dataset, old_name)
    dest = recording_dir(uploaded_root, dataset, new_name)
    _rename_recording_dir(source, dest, new_name)
    new_id = encode_signal_id(kind, dataset, new_name)
    patient["signal_ids"] = [new_id if item == signal_id else item for item in patient["signal_ids"]]
    _save(uploaded_root, registry)
    _drop_signal_caches(signal_id)
    return {"patient_id": patient["id"], "signal_id": new_id, "name": new_name}


def delete_patient_signal(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
) -> dict[str, str]:
    from app.app_lock import user_app_lock
    from app.case_session_records import close_matching_sessions, join_sessions, remove_session_trees
    from app.tree_delete import TreeBusy, retire_tree

    with user_app_lock():
        registry = ensure_registry(signal_root, uploaded_root)
        _require_owned_uploaded_signal(registry, patient_id, signal_id, "deleted")
        closed = close_matching_sessions(patient_id, signal_id=signal_id)
    join_sessions(closed)
    with user_app_lock():
        registry = _load(uploaded_root)
        patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "deleted")
        _kind, dataset, name = decode_signal_id(signal_id)
        folder = recording_dir(uploaded_root, dataset, name)
        try:
            if folder.is_dir():
                retire_tree(folder, trash_root=uploaded_root, background=False)
            _drop_signal_caches(signal_id)
            remove_session_trees(patient_id, signal_id=signal_id)
        except TreeBusy as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=exc.detail) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"close the file and retry: {exc}",
            ) from exc
        registry = _load(uploaded_root)
        patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "deleted")
        patient["signal_ids"] = [item for item in patient["signal_ids"] if item != signal_id]
        _save(uploaded_root, registry)
        return {"deleted": signal_id, "patient_id": patient["id"]}


def remove_patient_document(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    link: str,
) -> dict[str, Any]:
    from app.app_lock import user_app_lock
    from app.case_session_records import close_matching_sessions, join_sessions, remove_session_trees
    from app.tree_delete import TreeBusy
    from mapping.delete import delete_document_extractions

    target = str(link or "").strip()
    with user_app_lock():
        registry = ensure_registry(signal_root, uploaded_root)
        patient = _require_patient(registry, patient_id)
        if not any(item["link"] == target for item in patient["documents"]):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown document '{target}'")
        closed = close_matching_sessions(patient_id)
    join_sessions(closed)
    with user_app_lock():
        registry = _load(uploaded_root)
        patient = _require_patient(registry, patient_id)
        removed = next((item for item in patient["documents"] if item["link"] == target), None)
        if removed is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown document '{target}'")
        signal_ids = [str(item) for item in (patient.get("signal_ids") or [])]
        try:
            from app.reasoning_cache import delete_reasoning_files, reasoning_run_dirs_for_signal
            from app.tree_delete import RUN_BUSY_DETAIL, retire_trees
            from reasoning.paths import REASONING_RUNS_ROOT

            run_dirs = []
            for signal_id in signal_ids:
                run_dirs.extend(reasoning_run_dirs_for_signal(signal_id))
            if run_dirs:
                retire_trees(
                    run_dirs,
                    trash_root=REASONING_RUNS_ROOT,
                    background=False,
                    busy_detail=RUN_BUSY_DETAIL,
                )
            for signal_id in signal_ids:
                delete_reasoning_files(signal_id)
            delete_document_extractions(patient_id, target)
            remove_session_trees(patient_id)
            _delete_unreferenced_files(
                signal_root,
                uploaded_root,
                removed,
                except_owner=(patient["id"], target),
            )
        except TreeBusy as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=exc.detail) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"close the file and retry: {exc}",
            ) from exc
        registry = _load(uploaded_root)
        patient = _require_patient(registry, patient_id)
        patient["documents"] = [item for item in patient["documents"] if item["link"] != target]
        _save(uploaded_root, registry)
        payload = _patient_payload(patient, signal_root, uploaded_root, set())
        return {"patient_id": patient["id"], "documents": payload["documents"]}


@_registry_mutation
def update_patient_document_text(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    link: str,
    text: str,
) -> dict[str, str]:
    patient, owned = _require_editable_document(signal_root, uploaded_root, patient_id, link)
    try:
        saved = save_document_text(uploaded_root, owned["link"], text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown document '{link}'") from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"patient_id": patient["id"], "link": owned["link"], "text": saved}


@_registry_mutation
def reset_patient_document_text(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    link: str,
) -> dict[str, str]:
    patient, owned = _require_editable_document(signal_root, uploaded_root, patient_id, link)
    try:
        restored = reset_document_text(uploaded_root, owned["link"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown document '{link}'") from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {"patient_id": patient["id"], "link": owned["link"], "text": restored}


@_registry_mutation
def add_signal_context(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
    filename: str,
    data: bytes,
) -> dict[str, Any]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "given context")
    _kind, dataset, name = decode_signal_id(signal_id)
    if npy_path(uploaded_root, dataset, name).is_file() is False and json_path(uploaded_root, dataset, name).is_file() is False:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown signal '{signal_id}'")
    try:
        text = context_bytes_to_text(filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    dest = context_path(uploaded_root, dataset, name)
    original = context_original_path(uploaded_root, dataset, name)
    previous = dest.read_text(encoding="utf-8", errors="replace") if dest.is_file() else None
    from app.cache_inputs import refuse_signal_runs

    refuse_signal_runs(signal_id)
    write_context_text(dest, text)
    write_context_text(original, text)
    warning = "This PDF has no extractable text." if Path(filename).suffix.lower() == ".pdf" and not text.strip() else ""
    fmt = write_context_format(dest, filename)
    _signal_context_changed_if_needed(patient["id"], signal_id, previous, text)
    return {
        "patient_id": patient["id"],
        "signal_id": signal_id,
        "has_context": True,
        "text": text,
        "warning": warning,
        "original_format": fmt,
    }


def read_signal_context(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
) -> dict[str, Any]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "read")
    _kind, dataset, name = decode_signal_id(signal_id)
    dest = context_path(uploaded_root, dataset, name)
    if not dest.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This signal has no context")
    text = normalize_context_text(dest.read_text(encoding="utf-8", errors="replace"))
    return {
        "patient_id": patient["id"],
        "signal_id": signal_id,
        "text": text,
        "has_original": context_original_path(uploaded_root, dataset, name).is_file(),
        "original_format": read_context_format(dest),
    }


@_registry_mutation
def update_signal_context_text(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
    text: str,
) -> dict[str, str]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "edited")
    _kind, dataset, name = decode_signal_id(signal_id)
    dest = context_path(uploaded_root, dataset, name)
    original = context_original_path(uploaded_root, dataset, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_context_text(text)
    previous = dest.read_text(encoding="utf-8", errors="replace") if dest.is_file() else None
    from app.cache_inputs import refuse_signal_runs

    if normalize_context_text(previous or "") != normalized or previous is None:
        refuse_signal_runs(signal_id)
    if dest.is_file() and not original.is_file():
        write_context_text(original, dest.read_text(encoding="utf-8", errors="replace"))
    elif not original.is_file():
        write_context_text(original, normalized)
    write_context_text(dest, normalized)
    _signal_context_changed_if_needed(patient["id"], signal_id, previous, normalized)
    return {
        "patient_id": patient["id"],
        "signal_id": signal_id,
        "text": normalized,
        "original_format": read_context_format(dest),
    }


@_registry_mutation
def reset_signal_context_text(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
) -> dict[str, str]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "reverted")
    _kind, dataset, name = decode_signal_id(signal_id)
    dest = context_path(uploaded_root, dataset, name)
    original = context_original_path(uploaded_root, dataset, name)
    if not dest.is_file() and not original.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This signal has no context")
    previous = dest.read_text(encoding="utf-8", errors="replace") if dest.is_file() else None
    from app.cache_inputs import refuse_signal_runs

    refuse_signal_runs(signal_id)
    if original.is_file():
        text = normalize_context_text(original.read_text(encoding="utf-8", errors="replace"))
        write_context_text(dest, text)
    else:
        text = normalize_context_text(dest.read_text(encoding="utf-8", errors="replace"))
    _signal_context_changed_if_needed(patient["id"], signal_id, previous, text)
    return {
        "patient_id": patient["id"],
        "signal_id": signal_id,
        "text": text,
        "original_format": read_context_format(dest),
    }


@_registry_mutation
def delete_signal_context(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
) -> dict[str, str]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "cleared")
    _kind, dataset, name = decode_signal_id(signal_id)
    dest = context_path(uploaded_root, dataset, name)
    original = context_original_path(uploaded_root, dataset, name)
    if not dest.is_file() and not original.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This signal has no context")
    from app.cache_inputs import refuse_signal_runs

    refuse_signal_runs(signal_id)
    dest.unlink(missing_ok=True)
    original.unlink(missing_ok=True)
    context_format_path(uploaded_root, dataset, name).unlink(missing_ok=True)
    from app.cache_inputs import signal_context_changed

    signal_context_changed(patient["id"], signal_id)
    return {"deleted": signal_id, "patient_id": patient["id"]}


def normalize_context_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _signal_context_changed_if_needed(
    patient_id: str,
    signal_id: str,
    previous: str | None,
    next_text: str | None,
) -> None:
    before = None if previous is None else normalize_context_text(previous)
    after = None if next_text is None else normalize_context_text(next_text)
    if before == after:
        return
    from app.cache_inputs import signal_context_changed

    signal_context_changed(patient_id, signal_id)


def write_context_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(normalize_context_text(text), encoding="utf-8", newline="\n")


_CONTEXT_FORMATS = {"markdown", "pdf", "text", "docx"}


def context_format_file(context_file: Path) -> Path:
    return context_file.with_name(CONTEXT_FORMAT_FILENAME)


def write_context_format(context_file: Path, filename: str | None) -> str:
    """Remember whether this context upload was markdown, pdf, text, or docx."""
    fmt = original_format_for_suffix(Path(filename or "").suffix)
    if fmt not in _CONTEXT_FORMATS:
        fmt = "text"
    path = context_format_file(context_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(fmt, encoding="utf-8")
    return fmt


def read_context_format(context_file: Path) -> str:
    path = context_format_file(context_file)
    if not path.is_file():
        return "text"
    value = path.read_text(encoding="utf-8", errors="replace").strip().lower()
    return value if value in _CONTEXT_FORMATS else "text"


def context_bytes_to_text(filename: str, data: bytes) -> str:
    if not data:
        raise ValueError("Uploaded document is empty")
    suffix = Path(filename or "").suffix.lower()
    if suffix and suffix not in DOCUMENT_SUFFIXES:
        raise ValueError("Only .txt, .md, and .pdf documents can be uploaded")
    if suffix == ".pdf":
        return normalize_context_text(extract_pdf_text(data))
    return normalize_context_text(data.decode("utf-8", errors="replace"))


def write_recording_label_and_context(
    label_dest: Path,
    context_dest: Path,
    original_dest: Path,
    meta: dict[str, Any],
    context_filename: str | None = None,
    context_bytes: bytes | None = None,
) -> None:
    """Write ``label.json`` and optional ``context.txt``.

    Age, sex, height, and weight from the JSON become context lines. Every
    other annotation field goes under ``ground_truth``. An uploaded context
    file is stored as written. Demographic lines the file does not already
    have are appended. Nothing in the uploaded text is removed.
    """
    payload, generated = split_recording_label(meta)
    if context_bytes is not None:
        text = append_missing_patient_lines(
            context_bytes_to_text(context_filename or "context.txt", context_bytes),
            generated,
        )
    else:
        text = generated
    label_dest.parent.mkdir(parents=True, exist_ok=True)
    label_dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if text.strip():
        body = text if text.endswith("\n") else text + "\n"
        write_context_text(context_dest, body)
        if not original_dest.is_file():
            write_context_text(original_dest, body)
        upload_name = context_filename if context_bytes is not None else None
        write_context_format(context_dest, upload_name)


def _require_editable_document(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    link: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_patient(registry, patient_id)
    target = str(link or "").strip()
    for item in patient["documents"]:
        if item["link"] == target:
            return patient, item
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown document '{target}'")


def require_upload_patient(signal_root: Path, uploaded_root: Path, patient_id: str) -> dict[str, Any]:
    registry = ensure_registry(signal_root, uploaded_root)
    return _require_patient(registry, patient_id)


@_registry_mutation
def assign_signal(signal_root: Path, uploaded_root: Path, patient_id: str, signal_id: str) -> None:
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_patient(registry, patient_id)
    if signal_id not in patient["signal_ids"]:
        patient["signal_ids"].append(signal_id)
        _save(uploaded_root, registry)


@_registry_mutation
def upload_patient_signal(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    filename: str,
    raw_bytes: bytes,
    metadata_filename: str,
    metadata_bytes: bytes,
    context_filename: str | None = None,
    context_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Store one recording and assign it to ``patient_id``.

    The upload route and the CLI both call this. Checks stay in the same order
    as the route: empty recording, empty metadata, ``.json`` metadata, then the
    patient must exist.
    """
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    if not metadata_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded metadata file is empty",
        )
    if Path(metadata_filename or "").suffix.lower() != ".json":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Metadata upload must be a .json file",
        )
    patient = require_upload_patient(signal_root, uploaded_root, patient_id)
    # Local import: signal_service imports this module while it is loading.
    from app.signal_service import upload_signal

    uploaded = upload_signal(
        filename=filename,
        raw_bytes=raw_bytes,
        uploaded_root=uploaded_root,
        dataset=patient["id"],
        metadata_filename=metadata_filename,
        metadata_bytes=metadata_bytes,
        context_filename=context_filename,
        context_bytes=context_bytes,
    )
    assign_signal(signal_root, uploaded_root, patient["id"], uploaded["signal_id"])
    return uploaded


def documents_for_signal(signal_id: str, signal_root: Path, uploaded_root: Path) -> list[dict[str, Any]]:
    """Documents the reasoning agent may read for this recording."""
    from ecgpipeline.signal_ids import parse_signal_id

    try:
        sid = parse_signal_id(signal_id)
    except ValueError:
        sid = None
    if sid is not None and sid.kind == "dataset":
        listed = _dataset_record_documents(sid, uploaded_root, signal_root)
        context = _signal_context_document(signal_id, uploaded_root, signal_root)
        return listed + ([context] if context is not None else [])
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _patient_owning(registry, signal_id)
    if patient is None:
        return []
    loaded: list[dict[str, Any]] = []
    for item in _resolved_documents(patient, uploaded_root):
        loaded.append({
            "name": item["name"],
            "link": item["link"],
            "text": _read_text(uploaded_root, item.get("text_link") or item["link"]),
        })
    context = _signal_context_document(signal_id, uploaded_root, signal_root)
    if context is not None:
        loaded.append(context)
    return loaded


def identities_for_signals(signal_root: Path, uploaded_root: Path) -> dict[str, tuple[str, str]]:
    registry = ensure_registry(signal_root, uploaded_root)
    mapping: dict[str, tuple[str, str]] = {}
    for patient in registry["patients"]:
        for signal_id in patient["signal_ids"]:
            mapping[signal_id] = (patient["id"], patient["name"])
    return mapping


def ensure_registry(signal_root: Path, uploaded_root: Path) -> dict[str, Any]:
    """Load the registry and seed uploaded signals.

    The save takes the background app lock. A timeout logs and returns the
    loaded registry without writing; the next read seeds again.
    """
    import logging

    from app.app_lock import background_app_lock

    with background_app_lock() as held:
        if not held:
            logging.getLogger(__name__).warning(
                "registry seed skipped; the app lock was busy"
            )
            return _load(uploaded_root)
        registry = _load(uploaded_root)
        changed = _seed_uploaded_signals(registry, signal_root, uploaded_root)
        if changed:
            _save(uploaded_root, registry)
        return registry


def _seed_uploaded_signals(registry: dict[str, Any], signal_root: Path, uploaded_root: Path) -> bool:
    owned = {signal_id for patient in registry["patients"] for signal_id in patient["signal_ids"]}
    pending: dict[str, list[str]] = {}
    changed = False
    for record in list_records(signal_root, uploaded_root):
        signal_id = record.signal_id
        if signal_id in owned:
            continue
        pending.setdefault(record.dataset, []).append(signal_id)
        owned.add(signal_id)
    taken = {item["id"] for item in registry["patients"]}
    by_id = {item["id"]: item for item in registry["patients"]}
    for dataset, signal_ids in pending.items():
        patient = by_id.get(dataset)
        if patient is None:
            patient_id = dataset if dataset.lower() not in _RESERVED_IDS else _seed_id(dataset, taken)
            if patient_id not in by_id:
                patient = {
                    "id": patient_id,
                    "name": dataset,
                    "kind": "user",
                    "signal_ids": [],
                    "documents": [],
                }
                registry["patients"].append(patient)
                by_id[patient_id] = patient
                taken.add(patient_id)
            else:
                patient = by_id[patient_id]
        for signal_id in signal_ids:
            if signal_id not in patient["signal_ids"]:
                patient["signal_ids"].append(signal_id)
                changed = True
    return changed


def _patient_payload(
    patient: dict[str, Any],
    signal_root: Path,
    uploaded_root: Path,
    cached: set[str],
) -> dict[str, Any]:
    records: list[SignalRecord] = []
    for signal_id in patient["signal_ids"]:
        record = _record_for_id(signal_id, signal_root, uploaded_root)
        if record is not None:
            records.append(record)
    return {
        "id": patient["id"],
        "name": patient["name"],
        "kind": "user",
        "signal_ids": list(patient["signal_ids"]),
        "documents": _resolved_documents(patient, uploaded_root),
        "datasets": _group_records(records, cached),
    }


def _resolved_documents(patient: dict[str, Any], uploaded_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in patient["documents"]:
        link = str(item.get("link") or "")
        if not link or link in seen or not _document_file_exists(uploaded_root, link):
            continue
        seen.add(link)
        rows.append(_public_document(item, "patient", uploaded_root))
    return rows


class DatasetDocumentsError(ValueError):
    """A dataset record's ``documents/index.json`` does not describe its ``documents/`` folder."""


def _dataset_record_documents(sid: Any, uploaded_root: Path, signal_root: Path | None) -> list[dict[str, Any]]:
    """Documents listed in ``records/<id>/documents/index.json``, in index order.

    The index is a list of ``{"file": <name in documents/>, "name": <display name>}``. Records
    without an index have no documents of their own. A malformed index, a missing file or a
    ``*.txt`` that the index does not list is refused, never skipped.
    """
    from app.signal_sources import source_for

    source = source_for(sid, signal_root=signal_root or uploaded_root, uploaded_root=uploaded_root)
    folder = Path(source.store.record_dir(sid.group, sid.name)) / "documents"
    index_path = folder / "index.json"
    if not index_path.is_file():
        return []
    where = f"{sid.group}/{sid.name}/documents/index.json"
    try:
        entries = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetDocumentsError(f"{where} is not readable JSON: {exc}") from exc
    if not isinstance(entries, list):
        raise DatasetDocumentsError(f"{where} must be a list")
    listed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, entry in enumerate(entries):
        file_name = entry.get("file") if isinstance(entry, dict) else None
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(file_name, str) or not file_name.strip() or not isinstance(name, str) or not name.strip():
            raise DatasetDocumentsError(f"{where} entry {position} needs a non-empty file and name")
        if Path(file_name).name != file_name or file_name == "index.json":
            raise DatasetDocumentsError(f"{where} entry {position}: file must be a plain file name in documents/")
        if file_name in seen:
            raise DatasetDocumentsError(f"{where} lists {file_name} twice")
        seen.add(file_name)
        path = folder / file_name
        if not path.is_file():
            raise DatasetDocumentsError(f"{where} lists {file_name}, which is missing")
        listed.append(
            {
                "name": name,
                "link": f"{sid.group}/{sid.name}/documents/{file_name}",
                "text": path.read_text(encoding="utf-8"),
                "source": "signal",
            }
        )
    unlisted = sorted(path.name for path in folder.glob("*.txt") if path.name not in seen)
    if unlisted:
        raise DatasetDocumentsError(f"{where} does not list {', '.join(unlisted)}")
    return listed


def _signal_context_document(
    signal_id: str,
    uploaded_root: Path,
    signal_root: Path | None = None,
) -> dict[str, Any] | None:
    from app.signal_sources import source_for
    from ecgpipeline.signal_ids import parse_signal_id
    from ecgpipeline.signal_source import UNKNOWN, reasoning_context_text

    try:
        sid = parse_signal_id(signal_id)
    except ValueError:
        return None
    try:
        source = source_for(
            sid,
            signal_root=signal_root or uploaded_root,
            uploaded_root=uploaded_root,
        )
        ctx = source.context(sid)
    except HTTPException:
        return None
    if ctx.text is UNKNOWN:
        return None
    text = reasoning_context_text(ctx)
    return {
        "name": "context",
        "link": f"{sid.group}/{sid.name}/{CONTEXT_FILENAME}",
        "text": text,
        "source": "signal",
    }


def _document_file_exists(uploaded_root: Path, link: str) -> bool:
    try:
        resolve_document(uploaded_root, link)
        return True
    except FileNotFoundError:
        return False


def _public_document(item: dict[str, str], source: str, uploaded_root: Path) -> dict[str, Any]:
    link = str(item.get("link") or "")
    text_link = str(item.get("text_link") or link)
    return {
        "name": str(item.get("name") or Path(link).stem or "document"),
        "link": link,
        "text_link": text_link,
        "source": source,
        "media": "pdf" if Path(link).suffix.lower() == ".pdf" else "text",
        "warning": _pdf_warning(uploaded_root, link, text_link),
        "original_format": original_format_for_suffix(Path(link).suffix),
    }


def _pdf_warning(uploaded_root: Path, link: str, text_link: str) -> str:
    if Path(link).suffix.lower() != ".pdf":
        return ""
    try:
        path = resolve_document(uploaded_root, text_link)
    except FileNotFoundError:
        return "This PDF has no extractable text."
    if path.suffix.lower() == ".pdf" or path.stat().st_size == 0:
        return "This PDF has no extractable text."
    return ""


def _read_text(uploaded_root: Path, link: str) -> str:
    try:
        path = resolve_document(uploaded_root, link)
    except FileNotFoundError:
        return ""
    if path.suffix.lower() == ".pdf":
        try:
            return extract_pdf_text(path.read_bytes())
        except Exception:
            return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _group_records(records: list[SignalRecord], cached: set[str]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for record in records:
        if record.dataset not in grouped:
            order.append(record.dataset)
            grouped[record.dataset] = []
        payload = record.to_api()
        payload["signal_id"] = record.signal_id
        payload["has_cache"] = bool(record.selectable and record.signal_id in cached)
        grouped[record.dataset].append(payload)
    return [{"name": name, "records": grouped[name]} for name in order]


def _record_for_id(signal_id: str, signal_root: Path, uploaded_root: Path) -> SignalRecord | None:
    del signal_root
    try:
        kind, dataset, name = decode_signal_id(signal_id)
    except HTTPException:
        return None
    if kind != "uploaded":
        return None
    npy = npy_path(uploaded_root, dataset, name)
    labels = json_path(uploaded_root, dataset, name)
    ctx = context_path(uploaded_root, dataset, name)
    return SignalRecord(
        kind=kind,
        dataset=dataset,
        name=name,
        npy_path=npy if npy.is_file() else None,
        json_path=labels if labels.is_file() else None,
        context_path=ctx if ctx.is_file() else None,
    )


def _patient_owning(registry: dict[str, Any], signal_id: str) -> dict[str, Any] | None:
    for patient in registry["patients"]:
        if signal_id in patient["signal_ids"]:
            return patient
    return None


def _delete_unreferenced_files(
    signal_root: Path,
    uploaded_root: Path,
    removed: dict[str, str],
    *,
    except_owner: tuple[str, str] | None = None,
) -> None:
    """Delete document bytes nobody still lists.

    ``except_owner`` is the patient and link being removed. The registry on
    disk still lists that row until the caller saves a successful delete.
    """
    del signal_root
    registry = _load(uploaded_root)
    skip_id, skip_link = except_owner or ("", "")
    in_use: set[str] = set()
    for patient in registry["patients"]:
        for item in patient["documents"]:
            if patient["id"] == skip_id and item["link"] == skip_link:
                continue
            in_use.add(item["link"])
            in_use.add(item.get("text_link") or "")
    for link in (removed.get("link"), removed.get("text_link")):
        if not link or link in in_use:
            continue
        try:
            path = resolve_document(uploaded_root, link)
        except FileNotFoundError:
            continue
        path.unlink(missing_ok=True)
        original_sidecar(path).unlink(missing_ok=True)


def _load(uploaded_root: Path) -> dict[str, Any]:
    path = registry_path(uploaded_root)
    raw: Any = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
    patients: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for item in raw.get("patients") or []:
            cleaned = _clean_patient(item)
            if cleaned is not None:
                patients.append(cleaned)
    return {"schema_version": SCHEMA_VERSION, "patients": patients}


def _clean_patient(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    patient_id = str(item.get("id") or "").strip()
    if not patient_id or _ID_UNSAFE.search(patient_id):
        return None
    if patient_id.lower() in _RESERVED_IDS or item.get("kind") == "builtin":
        return None
    name = str(item.get("name") or patient_id).strip() or patient_id
    return {
        "id": patient_id,
        "name": name,
        "kind": "user",
        "signal_ids": _clean_signal_ids(item.get("signal_ids")),
        "documents": _clean_documents(item.get("documents")),
    }


def _clean_signal_ids(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    signal_ids: list[str] = []
    seen: set[str] = set()
    for item in raw:
        signal_id = str(item).strip()
        if not signal_id or signal_id in seen or signal_id.startswith("builtin:"):
            continue
        seen.add(signal_id)
        signal_ids.append(signal_id)
    return signal_ids


def _clean_documents(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        link = str(item.get("link") or "").strip()
        if not link or link in seen:
            continue
        name = str(item.get("name") or Path(link).stem).strip() or "document"
        text_link = str(item.get("text_link") or link).strip() or link
        rows.append({"name": name, "link": link, "text_link": text_link})
        seen.add(link)
    return rows


def _save(uploaded_root: Path, registry: dict[str, Any]) -> None:
    from ecgpipeline.atomic_io import replace_text

    path = registry_path(uploaded_root)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "patients": list(registry["patients"]),
    }
    replace_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    registry["patients"] = payload["patients"]


def _require_owned_uploaded_signal(
    registry: dict[str, Any],
    patient_id: str,
    signal_id: str,
    action: str,
) -> dict[str, Any]:
    del action
    patient = _require_patient(registry, patient_id)
    if signal_id not in patient["signal_ids"]:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown signal '{signal_id}'")
    kind, _dataset, _name = decode_signal_id(signal_id)
    if kind != "uploaded":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="That recording cannot be changed",
        )
    return patient


def _require_recording_name(name: str) -> str:
    token = _ID_UNSAFE.sub("_", str(name or "").strip()).strip("._-")
    if not token or token in {".", ".."}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter a signal name")
    return token


def _rename_recording_dir(source: Path, dest: Path, new_name: str) -> None:
    if not source.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Signal folder is missing")
    dest.parent.mkdir(parents=True, exist_ok=True)
    same = source.exists() and dest.exists() and source.resolve() == dest.resolve()
    if dest.exists() and not same:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A signal named {new_name} already exists",
        )
    if same and source.name != dest.name:
        temp = source.with_name(f"{source.name}__renaming__")
        source.rename(temp)
        temp.rename(dest)
        return
    source.rename(dest)


def _drop_signal_caches(signal_id: str) -> None:
    delete_delineation_files(signal_id)
    delete_rule_files(signal_id)
    delete_reasoning_files(signal_id)
    delete_assignment_files(signal_id)


def _require_patient(registry: dict[str, Any], patient_id: str) -> dict[str, Any]:
    for patient in registry["patients"]:
        if patient["id"] == patient_id:
            return patient
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown patient '{patient_id}'")


def _require_display_name(name: str, patients: list[dict[str, Any]], allow_id: str | None = None) -> str:
    display = " ".join(str(name or "").split())
    if not display:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter a patient name")
    folded = display.casefold()
    for patient in patients:
        if patient["id"] == allow_id:
            continue
        if str(patient["name"]).casefold() == folded:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"A patient named {patient['name']} already exists",
            )
    return display


def _seed_id(dataset: str, taken: set[str]) -> str:
    base = dataset if dataset.lower() not in _RESERVED_IDS else f"{dataset}_recordings"
    candidate = base
    index = 2
    while candidate in taken or candidate.lower() in _RESERVED_IDS:
        candidate = f"{dataset}_{index}"
        index += 1
    return candidate


def _allocate_id(name: str, taken: set[str]) -> str:
    token = _ID_UNSAFE.sub("_", name.strip()).strip("._-")
    if not token or token.lower() in _RESERVED_IDS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="That patient name is reserved")
    base = token[:80]
    candidate = base
    index = 2
    while candidate in taken or candidate.lower() in _RESERVED_IDS:
        suffix = f"_{index}"
        candidate = f"{base[:80 - len(suffix)]}{suffix}"
        index += 1
    return candidate
