"""Durable experiment manifests, immutable attempts, and historical spend.

Writer policy: ``ecgpipeline.store_writer.exclusive_store`` refuses a second
process. The selected attempt is published with a generation compare-and-swap
only after the attempt files exist. Summaries record that generation.
Interrupted attempts stay on disk and are not selected.

Paths are ``by-digest/<full digest>``. A renamed label does not move the
folder. Record folders include the dataset namespace in the identity digest
and store the original record id for verification.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Mapping

from ecgpipeline.portable_paths import (
    PathIdentityError,
    assert_windows_component,
    digests_match,
    full_digest,
    path_component,
    portable_label,
    record_identity,
)
from ecgpipeline.store_writer import (
    DurableWriteError,
    SelectionConflict,
    WriterRefused,
    exclusive_store,
    publish_selection,
    read_json,
    write_json,
)
from evaluation.setup import SCHEMA_VERSION, assert_manifest

INDEX_NAME = "index.json"
LOCK_NAME = "writer.lock"
SUMMARY_NAME = "summary.json"
SETUP_NAME = "setup.json"


class AttemptStoreError(RuntimeError):
    """A durable experiment write failed or was refused."""


def store_root(root: Path) -> Path:
    return Path(root)


def transaction(root: Path):
    """Hold store ownership for one whole attempt, including its producers."""
    return exclusive_store(_lock_path(root))
    return Path(root)


def _lock_path(root: Path) -> Path:
    return store_root(root) / LOCK_NAME


def _catalog_path(root: Path) -> Path:
    return store_root(root) / INDEX_NAME


def setup_dir(root: Path, digest: str) -> Path:
    if not digests_match(digest, digest):
        raise AttemptStoreError("setup digest must be the full 64 hex characters")
    folder = store_root(root) / "by-digest" / digest[:2] / digest
    assert_windows_component(digest[:2])
    assert_windows_component(digest)
    return folder


def publish_setup(root: Path, manifest: Mapping[str, Any], *, actual_kb_hash: str) -> dict[str, Any]:
    """Write the manifest once. A failed write raises and does not report success."""
    try:
        assert_manifest(manifest, actual_kb_hash=actual_kb_hash)
    except ValueError as exc:
        raise AttemptStoreError(str(exc)) from exc
    digest = str(manifest["setup_digest"])
    folder = setup_dir(root, digest)
    try:
        with exclusive_store(_lock_path(root)):
            target = folder / SETUP_NAME
            existing = read_json(target) if target.is_file() else None
            if existing is not None:
                if not digests_match(str(existing.get("setup_digest") or ""), digest):
                    raise AttemptStoreError("setup path collision")
                _remember(root, digest, folder)
                return dict(existing)
            folder.mkdir(parents=True, exist_ok=True)
            write_json(target, dict(manifest))
            record_index = folder / "records.json"
            if not record_index.is_file():
                write_json(record_index, {"records": {}, "generation": 0})
            _remember(root, digest, folder)
            _write_summary(folder, generation=0, selected=None)
    except (DurableWriteError, WriterRefused, SelectionConflict, PathIdentityError) as exc:
        raise AttemptStoreError(str(exc)) from exc
    stored = read_json(folder / SETUP_NAME)
    if stored is None or not digests_match(str(stored.get("setup_digest") or ""), digest):
        raise AttemptStoreError("setup manifest was not durable")
    return stored


def load_setup(root: Path, digest: str, *, actual_kb_hash: str) -> dict[str, Any]:
    """Load only on a full digest match against the selected KB."""
    folder = setup_dir(root, digest)
    payload = read_json(folder / SETUP_NAME)
    if payload is None:
        raise AttemptStoreError("setup manifest is missing")
    try:
        assert_manifest(payload, actual_kb_hash=actual_kb_hash)
    except ValueError as exc:
        raise AttemptStoreError(str(exc)) from exc
    if not digests_match(str(payload.get("setup_digest") or ""), digest):
        raise AttemptStoreError("refusing a prefix or foreign digest")
    return payload


def _remember(root: Path, digest: str, folder: Path) -> None:
    catalog = read_json(_catalog_path(root)) or {"setups": {}}
    setups = dict(catalog.get("setups") or {})
    relative = folder.relative_to(store_root(root)).as_posix()
    setups[digest] = {"path": relative, "schema_version": SCHEMA_VERSION}
    catalog["setups"] = setups
    write_json(_catalog_path(root), catalog)


def locate_setup(root: Path, digest: str) -> Path | None:
    """Find a setup by digest. The label is not part of the lookup."""
    catalog = read_json(_catalog_path(root)) or {}
    row = (catalog.get("setups") or {}).get(digest)
    if isinstance(row, dict) and row.get("path"):
        return store_root(root) / str(row["path"])
    folder = setup_dir(root, digest)
    if (folder / SETUP_NAME).is_file():
        return folder
    return None


def record_dir(root: Path, digest: str, *, dataset_namespace: str, record_id: str) -> Path:
    identity = record_identity(dataset_namespace, record_id)
    component = path_component(portable_label(dataset_namespace), identity)
    return setup_dir(root, digest) / "records" / component


def begin_attempt(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    dataset_namespace: str,
    record_id: str,
    actual_kb_hash: str,
    already_locked: bool = False,
) -> dict[str, Any]:
    """Create an attempt directory that is not selected yet."""
    if already_locked:
        return _begin_attempt_body(
            root,
            manifest,
            dataset_namespace=dataset_namespace,
            record_id=record_id,
            actual_kb_hash=actual_kb_hash,
        )
    try:
        with exclusive_store(_lock_path(root)):
            return _begin_attempt_body(
                root,
                manifest,
                dataset_namespace=dataset_namespace,
                record_id=record_id,
                actual_kb_hash=actual_kb_hash,
            )
    except (DurableWriteError, WriterRefused, PathIdentityError, FileExistsError) as exc:
        raise AttemptStoreError(str(exc)) from exc


def _begin_attempt_body(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    dataset_namespace: str,
    record_id: str,
    actual_kb_hash: str,
) -> dict[str, Any]:
    digest = str(manifest.get("setup_digest") or "")
    load_setup(root, digest, actual_kb_hash=actual_kb_hash)
    folder = record_dir(root, digest, dataset_namespace=dataset_namespace, record_id=record_id)
    attempt_id = f"at-{uuid.uuid4().hex}"
    assert_windows_component(attempt_id)
    attempt = folder / "attempts" / attempt_id
    attempt.mkdir(parents=True, exist_ok=False)
    (attempt / "work" / "mapping").mkdir(parents=True)
    (attempt / "work" / "reasoning").mkdir(parents=True)
    identity = record_identity(dataset_namespace, record_id)
    record_manifest = {
        "dataset_namespace": identity["dataset_namespace"],
        "record_id": identity["record_id"],
        "identity_digest": full_digest(identity),
    }
    record_path = folder / "record.json"
    if record_path.is_file():
        stored = read_json(record_path) or {}
        if stored.get("record_id") != identity["record_id"] or stored.get("dataset_namespace") != identity["dataset_namespace"]:
            raise AttemptStoreError("record path is already another record")
    else:
        write_json(record_path, record_manifest)
    index = folder / "index.json"
    if not index.is_file():
        write_json(index, {"generation": 0, "selected_attempt": None, "record_id": identity["record_id"]})
    generation = int((read_json(index) or {}).get("generation") or 0)
    write_json(
        attempt / "status.json",
        {"attempt_id": attempt_id, "status": "open", "selected": False, "finalized": False, "generation": generation},
    )
    return {
        "attempt_id": attempt_id,
        "attempt_dir": str(attempt),
        "mapping_work": str(attempt / "work" / "mapping"),
        "reasoning_work": str(attempt / "work" / "reasoning"),
        "record_dir": str(folder),
        "generation": generation,
    }


def finish_attempt(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    dataset_namespace: str,
    record_id: str,
    attempt_id: str,
    status: str,
    result: Mapping[str, Any],
    usage: Mapping[str, Any],
    select: bool,
    actual_kb_hash: str,
    expected_generation: int | None = None,
    already_locked: bool = False,
) -> dict[str, Any]:
    """Write artifacts, then maybe select. A finalized attempt is not rewritten."""
    if already_locked:
        return _finish_attempt_body(
            root,
            manifest,
            dataset_namespace=dataset_namespace,
            record_id=record_id,
            attempt_id=attempt_id,
            status=status,
            result=result,
            usage=usage,
            select=select,
            actual_kb_hash=actual_kb_hash,
            expected_generation=expected_generation,
        )
    try:
        with exclusive_store(_lock_path(root)):
            return _finish_attempt_body(
                root,
                manifest,
                dataset_namespace=dataset_namespace,
                record_id=record_id,
                attempt_id=attempt_id,
                status=status,
                result=result,
                usage=usage,
                select=select,
                actual_kb_hash=actual_kb_hash,
                expected_generation=expected_generation,
            )
    except (DurableWriteError, WriterRefused, SelectionConflict) as exc:
        raise AttemptStoreError(str(exc)) from exc


def _finish_attempt_body(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    dataset_namespace: str,
    record_id: str,
    attempt_id: str,
    status: str,
    result: Mapping[str, Any],
    usage: Mapping[str, Any],
    select: bool,
    actual_kb_hash: str,
    expected_generation: int | None,
) -> dict[str, Any]:
    digest = str(manifest.get("setup_digest") or "")
    load_setup(root, digest, actual_kb_hash=actual_kb_hash)
    folder = record_dir(root, digest, dataset_namespace=dataset_namespace, record_id=record_id)
    attempt = folder / "attempts" / attempt_id
    if not attempt.is_dir():
        raise AttemptStoreError("unknown attempt")
    prior = read_json(attempt / "status.json") or {}
    if prior.get("finalized") is True:
        raise AttemptStoreError("attempt is already finalized")
    stored_record = read_json(folder / "record.json") or {}
    if stored_record.get("record_id") != str(record_id) or stored_record.get("dataset_namespace") != str(dataset_namespace):
        raise AttemptStoreError("record manifest does not match the requested record")
    body = {
        "schema_version": SCHEMA_VERSION,
        "setup_id": manifest.get("setup_id"),
        "setup_digest": digest,
        "setup": dict(manifest),
        "dataset_namespace": dataset_namespace,
        "record_id": record_id,
        "attempt_id": attempt_id,
        "status": status,
        "result": dict(result),
        "usage": dict(usage),
    }
    write_json(attempt / "result.json", body)
    write_json(attempt / "usage.json", dict(usage))
    if not (attempt / "result.json").is_file() or not (attempt / "usage.json").is_file():
        raise DurableWriteError("attempt artifacts missing after write")
    current = int((read_json(folder / "index.json") or {}).get("generation") or 0)
    captured = current if expected_generation is None else int(expected_generation)
    selected = False
    stale = False
    if select and status == "complete":
        if captured != current:
            stale = True
        else:
            published = publish_selection(
                folder / "index.json",
                attempt_id=attempt_id,
                expected_generation=captured,
                artifact_ready=True,
                extra={"record_id": record_id, "dataset_namespace": dataset_namespace},
            )
            selected = True
            current = int(published["generation"])
    write_json(
        attempt / "status.json",
        {
            "attempt_id": attempt_id,
            "status": status,
            "selected": selected,
            "finalized": True,
            "generation": current,
            "stale": stale,
        },
    )
    _write_summary(
        setup_dir(root, digest),
        generation=_summary_generation(root, digest),
        selected=_selected_map(root, digest),
    )
    return {"attempt_id": attempt_id, "status": status, "selected": selected, "stale": stale}


def attempt_is_answered(payload: Mapping[str, Any] | None) -> bool:
    """STA-495: a stage output stamped ``answered: true`` came from a doctor's answers, not the model."""
    stages = ((payload or {}).get("result") or {}).get("stages") if isinstance(payload, Mapping) else None
    if not isinstance(stages, Mapping):
        return False
    return any(
        isinstance(cell, Mapping)
        and isinstance(cell.get("output"), Mapping)
        and cell["output"].get("answered") is True
        for cell in stages.values()
    )


def selected_attempt(
    root: Path,
    digest: str,
    *,
    dataset_namespace: str,
    record_id: str,
    actual_kb_hash: str,
) -> dict[str, Any] | None:
    load_setup(root, digest, actual_kb_hash=actual_kb_hash)
    folder = record_dir(root, digest, dataset_namespace=dataset_namespace, record_id=record_id)
    index = read_json(folder / "index.json")
    if not index or not index.get("selected_attempt"):
        return None
    if str(index.get("record_id") or "") != str(record_id):
        raise AttemptStoreError("selected index describes a different record")
    attempt_id = str(index["selected_attempt"])
    payload = read_json(folder / "attempts" / attempt_id / "result.json")
    if payload is None or str(payload.get("status") or "") != "complete":
        return None
    if str(payload.get("record_id") or "") != str(record_id):
        raise AttemptStoreError("selected result does not match the record id")
    payload["selection_generation"] = int(index.get("generation") or 0)
    return payload


def latest_attempt_status(
    root: Path,
    digest: str,
    *,
    dataset_namespace: str,
    record_id: str,
) -> str | None:
    """Status of the newest stored attempt, including one that was not selected."""
    try:
        folder = record_dir(root, digest, dataset_namespace=dataset_namespace, record_id=record_id)
    except AttemptStoreError:
        return None
    attempts = folder / "attempts"
    if not attempts.is_dir():
        return None
    newest: float | None = None
    found: str | None = None
    for child in attempts.iterdir():
        payload = read_json(child / "result.json")
        if not isinstance(payload, dict):
            continue
        stamp = child.stat().st_mtime
        if newest is None or stamp >= newest:
            newest = stamp
            found = str(payload.get("status") or "")
    return found


def historical_spend(root: Path, digest: str) -> dict[str, Any]:
    """Sum usage on every attempt, including failures. Reloads add nothing."""
    folder = setup_dir(root, digest)
    usd = 0.0
    known = True
    calls = 0
    attempts = 0
    if not folder.is_dir():
        return {"usd": 0.0, "usd_known": True, "calls": 0, "attempts": 0}
    for usage_path in folder.rglob("usage.json"):
        payload = read_json(usage_path) or {}
        attempts += 1
        calls += int(payload.get("calls") or 0)
        if payload.get("usd_known") is False or payload.get("usd") is None:
            known = False
            continue
        usd += float(payload.get("usd") or 0.0)
    return {
        "usd": None if not known else round(usd, 8),
        "usd_known": known,
        "calls": calls,
        "attempts": attempts,
    }


def _selected_map(root: Path, digest: str) -> dict[str, Any]:
    selected: dict[str, Any] = {}
    records = setup_dir(root, digest) / "records"
    if not records.is_dir():
        return selected
    for index_path in records.glob("*/index.json"):
        payload = read_json(index_path) or {}
        record_id = str(payload.get("record_id") or "")
        if record_id:
            selected[record_id] = {
                "attempt_id": payload.get("selected_attempt"),
                "generation": int(payload.get("generation") or 0),
            }
    return selected


def _summary_generation(root: Path, digest: str) -> int:
    total = 0
    for row in _selected_map(root, digest).values():
        total += int(row.get("generation") or 0)
    return total


def _write_summary(folder: Path, *, generation: int, selected: Mapping[str, Any] | None) -> dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "selection_generation": int(generation),
        "selected": dict(selected or {}),
        "rebuildable": True,
    }
    write_json(folder / SUMMARY_NAME, payload)
    return payload
