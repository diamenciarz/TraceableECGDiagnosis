"""Cached leaf Patient values for one knowledge base, patient, and signal."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from symptom_detection.cache_input_versions import kb_id, kb_id_from_record
from app.cache_keys import (
    is_legacy_entry,
    patient_values_key_hash,
    require_complete_inputs,
)
from app.patient_records import stored_flagged, stored_records
from symptom_detection.rule_cache import safe_component
from symptom_detection.signal_catalog import decode_signal_id
from ecgpipeline.paths import GENERATED_ROOT
from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value, normalize_patient_datatype
from ecgpipeline.content_hash import key_disk_path, key_filename
from ecgpipeline.atomic_io import cache_write, read_bytes_locked, read_text_locked, write_text_atomic

CACHE_DIR = GENERATED_ROOT / "patient_assignment_cache"
SCHEMA_VERSION = 2
STATUS_OK = "ok"
CACHE_NAME = "patient_assignment"
CACHE_INPUTS = frozenset({
    "signal_content",
    "signal_context",
    "patient_nodes_hash",
    "kb_hash",
    "model_id",
    "prompt_version",
})


def delete_assignment_files(signal_id: str, patient_id: str = "") -> int:
    """Drop Diagnose Patient cache files for this recording, optionally one patient."""
    recording = str(signal_id or "").strip()
    patient = str(patient_id or "").strip()
    if not recording or not CACHE_DIR.exists():
        return 0
    removed = 0
    for path in _iter_assignment_files():
        payload = _read_assignment_payload(path)
        if not isinstance(payload, dict):
            continue
        if str(payload.get("signal_id") or "") != recording:
            continue
        if patient and str(payload.get("patient_id") or "") != patient:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _iter_assignment_files() -> list[Path]:
    if not CACHE_DIR.is_dir():
        return []
    files = list(CACHE_DIR.glob("*.json"))
    files.extend(CACHE_DIR.glob("*/*/*/*/*.json"))
    files.extend(CACHE_DIR.glob("*/*/*/*.json"))
    return files


def clear_for_signal_context(patient_id: str, signal_id: str) -> int:
    return delete_assignment_files(signal_id, patient_id)


def _file_count(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file())


def clear_for_kb(graph_path: str = "", kb_hash: str = "", *, dry_run: bool = False) -> int:
    """Drop assignment files this KB used; shared entries stay if another KB listed them."""
    from app.cache_resolve import kb_hash_for

    ident = str(kb_hash or "").strip() or kb_hash_for(graph_path)
    if not ident:
        ident = kb_id(graph_path)
    if not ident:
        return 0
    removed = 0
    for path in _iter_assignment_files():
        payload = _read_assignment_payload(path)
        if not isinstance(payload, dict):
            continue
        used = [str(item) for item in (payload.get("used_by_kb_hashes") or []) if str(item)]
        attributed = str(payload.get("kb_hash") or "") or (kb_id_from_record(payload) or "")
        if ident not in used and attributed != ident:
            continue
        used = [item for item in used if item != ident]
        if used:
            if not dry_run:
                payload["used_by_kb_hashes"] = used
                try:
                    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                except OSError:
                    continue
            continue
        removed += 1
        if not dry_run:
            try:
                path.unlink()
            except OSError:
                continue
    folder = CACHE_DIR / safe_component(kb_id(graph_path) if graph_path else ident)
    if folder.is_dir() and folder != CACHE_DIR:
        removed += _file_count(folder)
        if not dry_run:
            shutil.rmtree(folder, ignore_errors=True)
    return removed


def _inputs_for(graph_path: str, patient_id: str, signal_id: str, inputs: dict[str, Any] | None = None) -> dict[str, str]:
    if inputs is not None:
        return require_complete_inputs(CACHE_NAME, inputs)
    from app.cache_keys import build_patient_values_inputs
    from app.cache_resolve import (
        nodes_hash_for,
        patient_documents_for,
        patient_values_model_id,
        patient_values_prompt_version,
        signal_content_for,
    )
    from ecgpipeline.content_hash import patient_nodes_hash as hash_nodes
    from app.patient_assignment import leaf_patient_nodes
    from app.config import settings
    from pathlib import Path as _Path

    nodes: list[dict[str, Any]] = []
    try:
        from app.graph_service import validate_graph_path

        path = validate_graph_path(graph_path, settings.graph_root_resolved)
        nodes = leaf_patient_nodes(path)
    except Exception:
        candidate = _Path(graph_path)
        if candidate.is_file():
            nodes = leaf_patient_nodes(candidate)
    built = build_patient_values_inputs(
        signal_content=signal_content_for(signal_id),
        documents=patient_documents_for(signal_id),
        nodes=nodes,
        model_id=patient_values_model_id(),
        prompt_version=patient_values_prompt_version(),
    )
    if not built.get("patient_nodes_hash"):
        built["patient_nodes_hash"] = hash_nodes(nodes) or nodes_hash_for(graph_path)
    return require_complete_inputs(CACHE_NAME, built)


def disk_path(graph_path: str, patient_id: str, signal_id: str, inputs: dict[str, Any] | None = None) -> Path:
    key = patient_values_key_hash(_inputs_for(graph_path, patient_id, signal_id, inputs))
    return key_disk_path(CACHE_DIR, key, ".json")


def _legacy_disk_path(patient_id: str, signal_id: str) -> Path:
    """Pre-KB-key layout: ``<patient>/<kind>/<dataset>/<name>.json``."""
    kind, dataset, name = decode_signal_id(signal_id)
    return (
        CACHE_DIR
        / safe_component(patient_id)
        / kind
        / dataset
        / f"{name}.json"
    )


def _read_assignment_payload(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(read_text_locked(path))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("schema_version") != SCHEMA_VERSION:
        return None
    return payload


def _finished_assignment(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Hit when the run marked ``status=ok``, or a legacy file that already has rows.

    A legacy empty assignments list (poison from an old failure) is a miss.
    """
    if not isinstance(payload, dict):
        return None
    rows = payload.get("assignments")
    if not isinstance(rows, list):
        return None
    finished = str(payload.get("status") or "") == STATUS_OK
    if not finished and not rows:
        return None
    return payload


EXAMPLE_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "demo" / "example-cache"
EXAMPLE_MATCH_FIELDS = ("signal_content", "context_hash", "patient_nodes_hash")


def _load_example_assignment(
    patient_id: str,
    signal_id: str,
    graph_path: str,
    *,
    patient_id_inputs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Bundled example context, used only when no saved cache matches.

    The example was produced for the bundled demo patient. It is accepted when
    the recording, its context documents and the knowledge base's Patient nodes
    match the ones it was made from, whatever model or prompt is selected now.
    """
    if not EXAMPLE_CACHE_DIR.is_dir():
        return None
    try:
        current = _inputs_for(graph_path, patient_id, signal_id, patient_id_inputs)
    except Exception:
        return None
    for path in sorted(EXAMPLE_CACHE_DIR.glob("*.json")):
        payload = _finished_assignment(_read_assignment_payload(path))
        if payload is None:
            continue
        if str(payload.get("patient_id") or "") != str(patient_id):
            continue
        if str(payload.get("signal_id") or "") != str(signal_id):
            continue
        saved = payload.get("inputs")
        if not isinstance(saved, dict):
            continue
        if all(str(saved.get(field) or "") == str(current.get(field) or "") and str(current.get(field) or "")
               for field in EXAMPLE_MATCH_FIELDS):
            return payload
    return None


def load_assignment_cache(
    graph_path: str,
    patient_id: str,
    signal_id: str,
    *,
    inputs: dict[str, Any] | None = None,
    allow_legacy: bool = False,
) -> dict[str, Any] | None:
    try:
        built = _inputs_for(graph_path, patient_id, signal_id, inputs)
        current_key = patient_values_key_hash(built)
        current_path = key_disk_path(CACHE_DIR, current_key, ".json")
        payload = _finished_assignment(_read_assignment_payload(current_path))
        path = current_path if payload is not None else None
    except Exception:
        path = None
        payload = None
    if payload is None:
        payload = _load_example_assignment(patient_id, signal_id, graph_path, patient_id_inputs=inputs)
        if payload is not None:
            return payload
    if payload is not None:
        if is_legacy_entry(CACHE_NAME, payload):
            if allow_legacy:
                payload = dict(payload)
                payload["legacy"] = True
                return payload
            return None
        from app.cache_resolve import kb_hash_for

        ident = kb_hash_for(graph_path)
        used = [str(item) for item in (payload.get("used_by_kb_hashes") or []) if str(item)]
        if ident and ident not in used and path is not None:
            used.append(ident)
            payload["used_by_kb_hashes"] = used
            try:
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except OSError:
                pass
        return payload
    if not allow_legacy:
        return None
    return _load_legacy_assignment(graph_path, patient_id, signal_id)


def _load_legacy_assignment(graph_path: str, patient_id: str, signal_id: str) -> dict[str, Any] | None:
    """Read an old path-keyed file. Never used for a new content-key lookup."""
    from symptom_detection.cache_input_versions import kb_dir

    try:
        kind, dataset, name = decode_signal_id(signal_id)
    except HTTPException:
        return None
    folder = safe_component(kb_dir(graph_path))
    keyed = CACHE_DIR / folder / safe_component(patient_id) / kind / dataset / f"{name}.json"
    payload = _read_assignment_payload(keyed)
    if payload is None:
        payload = _read_assignment_payload(_legacy_disk_path(patient_id, signal_id))
    hit = _finished_assignment(payload)
    if hit is None:
        return None
    attributed = kb_id_from_record(hit)
    wanted = kb_id(graph_path)
    if attributed is None or attributed != wanted:
        return None
    hit = dict(hit)
    hit["legacy"] = True
    return hit


def save_assignment_cache(
    graph_path: str,
    patient_id: str,
    signal_id: str,
    assignments: list[dict[str, Any]],
    records: dict[str, Any] | None = None,
    flagged: list[dict[str, Any]] | None = None,
    *,
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from symptom_detection.cache_input_versions import write_if_current
    from app.cache_resolve import kb_hash_for

    built = _inputs_for(graph_path, patient_id, signal_id, inputs)
    ident = kb_hash_for(graph_path)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS_OK,
        "kb_id": kb_id(graph_path),
        "kb_hash": ident,
        "graph_path": graph_path,
        "patient_id": patient_id,
        "signal_id": signal_id,
        "assignments": list(assignments),
        "inputs": built,
        "used_by_kb_hashes": [ident] if ident else [],
        "legacy": False,
    }
    if records is not None:
        payload["records"] = stored_records(records)
    if flagged is not None:
        payload["flagged"] = stored_flagged(flagged)

    def _write() -> dict[str, Any]:
        path = CACHE_DIR / key_filename(patient_values_key_hash(built), ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = _read_assignment_payload(path)
        if isinstance(existing, dict):
            used = [str(item) for item in (existing.get("used_by_kb_hashes") or []) if str(item)]
            for item in payload["used_by_kb_hashes"]:
                if item not in used:
                    used.append(item)
            payload["used_by_kb_hashes"] = used
        cache_write("patient_assignment_cache", lambda: write_text_atomic(path, json.dumps(payload, indent=2)))
        return payload

    written = write_if_current(CACHE_INPUTS, _write, kb_hash=ident)
    return payload if written is None else written


def load_any_assignment_cache(patient_id: str, signal_id: str) -> dict[str, Any] | None:
    """Newest matching cache for this patient and recording, preferring one with records."""
    if not CACHE_DIR.exists():
        return None
    chosen: dict[str, Any] | None = None
    for path in sorted(_iter_assignment_files(), reverse=True):
        payload = _read_assignment_payload(path)
        if payload is None:
            continue
        if str(payload.get("patient_id") or "") != str(patient_id):
            continue
        if str(payload.get("signal_id") or "") != str(signal_id):
            continue
        hit = _finished_assignment(payload)
        if hit is None:
            continue
        if "records" in hit:
            return hit
        if chosen is None:
            chosen = hit
    return chosen


def merge_assignments(
    nodes: list[dict[str, str]],
    cached_rows: list[Any] | None,
) -> list[dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for item in cached_rows or []:
        if isinstance(item, dict) and item.get("node_name"):
            by_name[str(item["node_name"])] = item
    merged: list[dict[str, Any]] = []
    for node in nodes:
        item = by_name.get(node["node_name"], {})
        row = {
            **node,
            "value": item["value"] if "value" in item else None,
            "quotes": _stored_quotes(item),
            "spans": _stored_spans(item),
        }
        status = str(item.get("status") or "").strip()
        if status:
            row["status"] = status
        reason = str(item.get("reason") or "").strip()
        if reason:
            row["reason"] = reason
        merged.append(row)
    return merged


def _stored_spans(item: dict[str, Any]) -> list[dict[str, Any]]:
    raw = item.get("spans")
    if not isinstance(raw, list):
        return []
    spans: list[dict[str, Any]] = []
    for index, span in enumerate(raw):
        if not isinstance(span, dict):
            continue
        doc_id = str(span.get("doc_id") or "").strip()
        start = span.get("start")
        end = span.get("end")
        if not doc_id or not isinstance(start, int) or not isinstance(end, int):
            continue
        if end <= start:
            continue
        spans.append({"doc_id": doc_id, "start": start, "end": end})
    return spans


def _stored_quotes(item: dict[str, Any]) -> list[str]:
    raw = item.get("quotes")
    if not isinstance(raw, list):
        return []
    quotes: list[str] = []
    for quote in raw:
        if not isinstance(quote, str):
            continue
        text = quote.strip()
        if text:
            quotes.append(text)
    return quotes


def values_from_assignments(rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for row in rows or []:
        key = str(row.get("subject_key") or row.get("node_name") or "").strip()
        if not key or row.get("value") is None:
            continue
        coerced = coerce_patient_value(
            row.get("value"),
            normalize_patient_datatype(row.get("datatype")),
            allowed_values=row.get("allowed_values"),
            node_id=str(row.get("node_name") or row.get("subject_key") or ""),
        )
        if coerced is UNAVAILABLE:
            continue
        values[key] = coerced
    return values


def cached_patient_values(graph_path: str, patient_id: str, signal_id: str) -> dict[str, Any] | None:
    cached = load_assignment_cache(graph_path, patient_id, signal_id)
    if cached is None:
        return None
    return values_from_assignments(cached.get("assignments") if isinstance(cached, dict) else None)


def quote_lookup_from_assignments(rows: list[Any] | None) -> dict[str, str]:
    """Map Patient node ids and subject keys to one display quote string."""
    lookup: dict[str, str] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        quotes = _stored_quotes(row)
        if not quotes:
            continue
        display = quotes[0] if len(quotes) == 1 else " ".join(quotes)
        for key in (row.get("node_name"), row.get("subject_key")):
            name = str(key or "").strip()
            if name:
                lookup[name] = display
    return lookup


def cached_patient_quote_lookup(graph_path: str, patient_id: str, signal_id: str) -> dict[str, str]:
    cached = load_assignment_cache(graph_path, patient_id, signal_id)
    if cached is None:
        return {}
    assignments = cached.get("assignments") if isinstance(cached, dict) else None
    return quote_lookup_from_assignments(assignments if isinstance(assignments, list) else None)


def attach_patient_value_quotes(trace: Any, lookup: dict[str, str]) -> None:
    if not isinstance(trace, dict):
        return
    if str(trace.get("source") or "") == "patient":
        node_name = str(trace.get("node_name") or "").strip()
        subject_key = str(trace.get("subject_key") or node_name).strip()
        quote = lookup.get(subject_key) or lookup.get(node_name)
        if quote:
            trace["value_quote"] = quote
    for child in trace.get("components") or []:
        attach_patient_value_quotes(child, lookup)


def attach_patient_value_quotes_to_rules(rules_payload: dict[str, Any] | None, lookup: dict[str, str]) -> None:
    if not isinstance(rules_payload, dict) or not lookup:
        return
    for rule in rules_payload.get("visualization") or []:
        if not isinstance(rule, dict):
            continue
        for symptom in rule.get("triggered_symptoms") or []:
            attach_patient_value_quotes(symptom, lookup)
