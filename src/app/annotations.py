"""Clinician annotations on patient signals. Agent context, never scored.

``annotations.json`` sits beside a recording. Evaluation never imports this
module. ``dataset:`` ids never get a document or a write.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.canonical_json import canonical_json

SCHEMA = 1
ANNOTATIONS_FILENAME = "annotations.json"
HASH_PREFIX = "an1:"
EN_DASH = "\u2013"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnnotationDiagnosis(_Strict):
    label: str


class AnnotationEvent(_Strict):
    label: str
    sample: int
    color: str | None = None


class AnnotationRange(_Strict):
    label: str
    start_sample: int
    end_sample: int
    leads: list[str] | None = None
    color: str | None = None


class AnnotationsPutRequest(_Strict):
    base_hash: str
    diagnoses: list[AnnotationDiagnosis] = Field(default_factory=list)
    events: list[AnnotationEvent] = Field(default_factory=list)
    ranges: list[AnnotationRange] = Field(default_factory=list)


def empty_payload() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "diagnoses": [],
        "events": [],
        "ranges": [],
        "updated_at": None,
    }


def annotations_hash(payload: dict[str, Any]) -> str:
    material = {
        "schema": int(payload.get("schema") or SCHEMA),
        "diagnoses": list(payload.get("diagnoses") or []),
        "events": list(payload.get("events") or []),
        "ranges": list(payload.get("ranges") or []),
        "updated_at": payload.get("updated_at"),
    }
    digest = hashlib.sha256(canonical_json(material).encode("utf-8")).hexdigest()
    return f"{HASH_PREFIX}{digest[:16]}"


def has_items(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    return bool(payload.get("diagnoses") or payload.get("events") or payload.get("ranges"))


def render_annotations_document(ann: dict[str, Any] | None, fs: float) -> dict[str, Any] | None:
    """Render the agent document. Reads nothing from label.json."""
    if not has_items(ann) or fs <= 0:
        return None
    diagnoses = [item for item in (ann or {}).get("diagnoses") or [] if isinstance(item, dict)]
    events = [item for item in (ann or {}).get("events") or [] if isinstance(item, dict)]
    ranges = [item for item in (ann or {}).get("ranges") or [] if isinstance(item, dict)]
    lines = ["Clinician annotations (times in seconds from the start of this recording)"]
    if diagnoses:
        labels = [_require_label(item.get("label")) for item in diagnoses]
        if len(labels) == 1:
            lines.append(f"Labels: {labels[0]}")
        else:
            lines.append("Labels:")
            lines.extend(f"- {label}" for label in labels)
    if events:
        lines.append("Events:")
        for item in events:
            sample = int(item["sample"])
            lines.append(
                f"- {_format_instant(sample, fs)}: {_require_label(item.get('label'))}"
            )
    if ranges:
        lines.append("Ranges:")
        for item in ranges:
            start = int(item["start_sample"])
            end = int(item["end_sample"])
            leads = item.get("leads")
            lead_part = "all leads"
            if isinstance(leads, list) and leads:
                lead_part = ", ".join(str(name) for name in leads)
            lines.append(
                f"- {_format_span(start, end, fs)}, {lead_part}: {_require_label(item.get('label'))}"
            )
    text = "\n".join(lines)
    link = str((ann or {}).get("link") or "annotations.json")
    return {
        "name": "annotations",
        "link": link,
        "text": text,
        "source": "annotations",
    }


def annotations_document_for_signal(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
) -> dict[str, Any] | None:
    """One entry point for the agent: uploaded signals only, rendered text only."""
    from ecgpipeline.signal_ids import parse_signal_id

    try:
        sid = parse_signal_id(signal_id)
    except ValueError:
        return None
    if sid.kind != "uploaded":
        return None
    try:
        record, bounds = _recording(signal_id, signal_root, uploaded_root)
    except HTTPException:
        return None
    path = Path(record.npy_path).with_name(ANNOTATIONS_FILENAME)
    try:
        stored = _read_file(path)
        if stored is None or not has_items(stored):
            return None
        payload = _validate_against_signal(stored, bounds)
    except HTTPException:
        return None
    payload["link"] = f"{sid.group}/{sid.name}/{ANNOTATIONS_FILENAME}"
    return render_annotations_document(payload, bounds["fs"])


def read_signal_annotations(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
) -> dict[str, Any]:
    patient, record, bounds = _require_patient_signal(
        signal_root, uploaded_root, patient_id, signal_id
    )
    path = Path(record.npy_path).with_name(ANNOTATIONS_FILENAME)
    stored = _read_file(path)
    if stored is None:
        payload = empty_payload()
    else:
        payload = _validate_against_signal(stored, bounds)
    return _public(patient["id"], signal_id, payload, bounds)


def update_signal_annotations(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
    body: AnnotationsPutRequest,
) -> dict[str, Any]:
    patient, record, bounds = _require_patient_signal(
        signal_root, uploaded_root, patient_id, signal_id
    )
    path = Path(record.npy_path).with_name(ANNOTATIONS_FILENAME)
    current = _read_file(path)
    current_payload = empty_payload() if current is None else current
    current_hash = annotations_hash(current_payload)
    if body.base_hash != current_hash:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Annotations changed; reload",
        )
    incoming = {
        "schema": SCHEMA,
        "diagnoses": [item.model_dump() for item in body.diagnoses],
        "events": [item.model_dump() for item in body.events],
        "ranges": [item.model_dump() for item in body.ranges],
        "updated_at": None,
    }
    payload = _validate_against_signal(incoming, bounds)
    payload["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["schema"] = SCHEMA
    written = {
        "schema": SCHEMA,
        "diagnoses": payload["diagnoses"],
        "events": payload["events"],
        "ranges": payload["ranges"],
        "updated_at": payload["updated_at"],
    }
    replace_text(path, json.dumps(written, indent=2, ensure_ascii=False) + "\n")
    return _public(patient["id"], signal_id, written, bounds)


def _require_patient_signal(
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    from app.patients import _require_owned_uploaded_signal, ensure_registry
    from symptom_detection.signal_catalog import decode_signal_id

    kind, _group, _name = decode_signal_id(signal_id)
    if kind != "uploaded":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Annotations are only for patient recordings",
        )
    registry = ensure_registry(signal_root, uploaded_root)
    patient = _require_owned_uploaded_signal(registry, patient_id, signal_id, "annotated")
    record, bounds = _recording(signal_id, signal_root, uploaded_root)
    return patient, record, bounds


def _recording(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
) -> tuple[Any, dict[str, Any]]:
    from symptom_detection.signal_catalog import find_record

    record = find_record(signal_id, signal_root, uploaded_root)
    bounds = _bounds_from_label(record.json_path, getattr(record, "npy_path", None))
    return record, bounds


def _npy_sample_count(npy_path: Path | None) -> int | None:
    """Samples per lead from the .npy header only (no data read, file closed at once)."""
    if npy_path is None or not Path(npy_path).is_file():
        return None
    import numpy as np

    try:
        with Path(npy_path).open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(handle)
            else:
                shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(handle)
    except (OSError, ValueError):
        return None
    if len(shape) != 2:
        return None
    return int(shape[1])


def _bounds_from_label(label_path: Path, npy_path: Path | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(label_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Recording label is missing sampling rate or length",
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Recording label is missing sampling rate or length",
        )
    try:
        fs = float(payload["fs"])
        # Uploaded recordings may store only fs and channels; the length then comes from signal.npy.
        raw_n = payload.get("n_samples")
        n_samples = int(raw_n) if raw_n is not None else int(_npy_sample_count(npy_path) or 0)
        channels = [str(name) for name in payload["channels"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Recording label is missing sampling rate or length",
        ) from exc
    if fs <= 0 or n_samples <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Recording label is missing sampling rate or length",
        )
    return {"fs": fs, "n_samples": n_samples, "channels": channels}


def _read_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="annotations.json is not valid JSON",
        ) from exc
    if not isinstance(raw, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="annotations.json must be an object",
        )
    return raw


def _validate_against_signal(raw: dict[str, Any], bounds: dict[str, Any]) -> dict[str, Any]:
    if "source" in raw or "agent_visible" in raw:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Annotations have no source or agent_visible field",
        )
    try:
        parsed = _StoredAnnotations.model_validate(raw)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=_validation_detail(exc),
        ) from exc
    n_samples = int(bounds["n_samples"])
    channels = [str(name) for name in bounds["channels"]]
    channel_set = {name.casefold(): name for name in channels}
    diagnoses = []
    for item in parsed.diagnoses:
        diagnoses.append({"label": _require_label(item.label)})
    events = []
    for item in parsed.events:
        sample = int(item.sample)
        _require_sample(sample, n_samples)
        events.append(_event_row(item, sample))
    ranges = []
    for item in parsed.ranges:
        start = int(item.start_sample)
        end = int(item.end_sample)
        _require_sample(start, n_samples)
        _require_sample(end, n_samples)
        if start >= end:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Range start must be before end",
            )
        leads = _normalize_leads(item.leads, channel_set)
        ranges.append(_range_row(item, start, end, leads))
    return {
        "schema": SCHEMA,
        "diagnoses": diagnoses,
        "events": events,
        "ranges": ranges,
        "updated_at": parsed.updated_at,
    }


def _event_row(item: AnnotationEvent, sample: int) -> dict[str, Any]:
    row: dict[str, Any] = {
        "label": _require_label(item.label),
        "sample": sample,
    }
    if item.color:
        row["color"] = item.color
    return row


def _range_row(
    item: AnnotationRange,
    start: int,
    end: int,
    leads: list[str] | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "label": _require_label(item.label),
        "start_sample": start,
        "end_sample": end,
    }
    if leads:
        row["leads"] = leads
    if item.color:
        row["color"] = item.color
    return row


def _require_label(value: Any) -> str:
    label = str(value or "").strip()
    if not label:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Annotation label is required",
        )
    return label


def _require_sample(sample: int, n_samples: int) -> None:
    if sample < 0 or sample >= n_samples:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Sample {sample} is outside the recording (length {n_samples})",
        )


def _normalize_leads(
    leads: list[str] | None,
    channel_set: dict[str, str],
) -> list[str] | None:
    if not leads:
        return None
    resolved: list[str] = []
    for name in leads:
        token = str(name or "").strip()
        match = channel_set.get(token.casefold())
        if match is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Lead {token!r} is not in this recording",
            )
        if match not in resolved:
            resolved.append(match)
    return resolved or None


def _validation_detail(exc: ValidationError) -> str:
    for error in exc.errors():
        loc = ".".join(str(part) for part in error.get("loc") or () if part != "body")
        msg = str(error.get("msg") or "invalid")
        extra = error.get("type") == "extra_forbidden"
        if extra and loc:
            return f"Unknown field {loc}"
        if extra:
            return "Unknown field"
        if loc:
            return f"{loc}: {msg}"
        return msg
    return "Invalid annotations"


def _public(
    patient_id: str,
    signal_id: str,
    payload: dict[str, Any],
    bounds: dict[str, Any],
) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "signal_id": signal_id,
        "schema": SCHEMA,
        "diagnoses": list(payload.get("diagnoses") or []),
        "events": list(payload.get("events") or []),
        "ranges": list(payload.get("ranges") or []),
        "updated_at": payload.get("updated_at"),
        "base_hash": annotations_hash(payload),
        "n_samples": int(bounds["n_samples"]),
        "channels": list(bounds["channels"]),
        "fs": float(bounds["fs"]),
    }


def _format_instant(sample: int, fs: float) -> str:
    return f"{sample / fs:.2f} s (sample {sample})"


def _format_span(start: int, end: int, fs: float) -> str:
    return (
        f"{start / fs:.2f}{EN_DASH}{end / fs:.2f} s "
        f"(samples {start}{EN_DASH}{end})"
    )


class _StoredAnnotations(_Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    schema_version: int = Field(default=SCHEMA, alias="schema")
    diagnoses: list[AnnotationDiagnosis] = Field(default_factory=list)
    events: list[AnnotationEvent] = Field(default_factory=list)
    ranges: list[AnnotationRange] = Field(default_factory=list)
    updated_at: str | None = None
