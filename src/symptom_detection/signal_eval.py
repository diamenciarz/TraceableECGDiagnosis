"""Signal loading, delineation slots, and rule-payload helpers (engine layer).

STA-254 moved these internals out of the HTTP-layer signal service. Request-level
orchestration stays in that app module. App settings and patient/document helpers
are injected from the app layer; without the injection these functions fail loudly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

from fastapi import HTTPException, status

from symptom_detection.analysis_window import (
    ensure_min_delineate_range,
    padded_range,
    slot_bounds,
    slot_index_for_sample,
    slots_overlapping,
)
from delineation.errors import DelineatorInferenceError, DelineatorUnavailable, DelineatorUnverified
from ecgpipeline.content_hash import NO_QRS_STATUS
from symptom_detection.delineation_cache import (
    DELINEATION_MISSING_STATUS,
    DELINEATION_OK_STATUS,
    delineation_is_non_evaluable,
    beat_r_peak_sample,
    save_cache,
    shift_heartbeat,
)
from symptom_detection.rule_index_shift import shift_rule_indexes
from symptom_detection.signal_catalog import LABEL_FILENAME, decode_signal_id
from ecgpipeline.signal_ids import SignalId
from ecgpipeline.signal_labels import empty_labels, parse_signal_labels

if TYPE_CHECKING:
    import numpy as np
    from delineation.delineation_utils import Signal

_SOURCE_FOR: Callable[..., Any] | None = None
_LOAD_COMPANION_JSON: Callable[..., Any] | None = None
_IDENTITIES_FOR_SIGNALS: Callable[..., Any] | None = None
_CACHED_PATIENT_VALUES: Callable[..., Any] | None = None
_APPLY_PATIENT_VALUE_OVERRIDES: Callable[..., Any] | None = None
_DOCUMENTS_FOR_SIGNAL: Callable[..., Any] | None = None
_ANNOTATIONS_DOCUMENT_FOR_SIGNAL: Callable[..., Any] | None = None
_ATTACH_PATIENT_VALUE_QUOTES_TO_RULES: Callable[..., Any] | None = None


def set_source_for(resolver: Callable[..., Any] | None = None) -> None:
    """Bind the signal-source resolver used when loading a recording.

    Default is explicit ``None``. App-layer callers pass
    ``app.signal_sources.source_for``.
    """
    global _SOURCE_FOR
    _SOURCE_FOR = resolver


def bind_app_layer(
    *,
    load_companion_json: Callable[..., Any] | None = None,
    identities_for_signals: Callable[..., Any] | None = None,
    cached_patient_values: Callable[..., Any] | None = None,
    apply_patient_value_overrides: Callable[..., Any] | None = None,
    documents_for_signal: Callable[..., Any] | None = None,
    annotations_document_for_signal: Callable[..., Any] | None = None,
    attach_patient_value_quotes_to_rules: Callable[..., Any] | None = None,
) -> None:
    """Bind app-layer helpers. Omit a name to leave its previous binding."""
    global _LOAD_COMPANION_JSON
    global _IDENTITIES_FOR_SIGNALS
    global _CACHED_PATIENT_VALUES
    global _APPLY_PATIENT_VALUE_OVERRIDES
    global _DOCUMENTS_FOR_SIGNAL
    global _ANNOTATIONS_DOCUMENT_FOR_SIGNAL
    global _ATTACH_PATIENT_VALUE_QUOTES_TO_RULES
    if load_companion_json is not None:
        _LOAD_COMPANION_JSON = load_companion_json
    if identities_for_signals is not None:
        _IDENTITIES_FOR_SIGNALS = identities_for_signals
    if cached_patient_values is not None:
        _CACHED_PATIENT_VALUES = cached_patient_values
    if apply_patient_value_overrides is not None:
        _APPLY_PATIENT_VALUE_OVERRIDES = apply_patient_value_overrides
    if documents_for_signal is not None:
        _DOCUMENTS_FOR_SIGNAL = documents_for_signal
    if annotations_document_for_signal is not None:
        _ANNOTATIONS_DOCUMENT_FOR_SIGNAL = annotations_document_for_signal
    if attach_patient_value_quotes_to_rules is not None:
        _ATTACH_PATIENT_VALUE_QUOTES_TO_RULES = attach_patient_value_quotes_to_rules


def _require(resolver: Callable[..., Any] | None, name: str) -> Callable[..., Any]:
    if resolver is None:
        raise TypeError(f"{name} resolver is required")
    return resolver


def _bound_source_for() -> Callable[..., Any]:
    return _require(_SOURCE_FOR, "source_for")


def _bound_load_companion_json() -> Callable[..., Any]:
    return _require(_LOAD_COMPANION_JSON, "load_companion_json")


def _bound_identities_for_signals() -> Callable[..., Any]:
    return _require(_IDENTITIES_FOR_SIGNALS, "identities_for_signals")


def _bound_cached_patient_values() -> Callable[..., Any]:
    return _require(_CACHED_PATIENT_VALUES, "cached_patient_values")


def _bound_apply_patient_value_overrides() -> Callable[..., Any]:
    return _require(_APPLY_PATIENT_VALUE_OVERRIDES, "apply_patient_value_overrides")


def _bound_documents_for_signal() -> Callable[..., Any]:
    return _require(_DOCUMENTS_FOR_SIGNAL, "documents_for_signal")


def _bound_annotations_document_for_signal() -> Callable[..., Any]:
    return _require(_ANNOTATIONS_DOCUMENT_FOR_SIGNAL, "annotations_document_for_signal")


def _bound_attach_patient_value_quotes_to_rules() -> Callable[..., Any]:
    return _require(_ATTACH_PATIENT_VALUE_QUOTES_TO_RULES, "attach_patient_value_quotes_to_rules")


def get_delineator(strategy_name: str | None = None):
    from symptom_detection.delineation_runtime import get_delineator as load_delineator

    return load_delineator(strategy_name)


def _beat_ir():
    from symptom_detection import beat_ir

    return beat_ir


@dataclass
class LoadedSignal:
    signal_id: str
    source_kind: str
    label: str
    sampling_rate: int
    lead_names: list[str]
    signal: dict[str, np.ndarray]
    labels: dict[str, Any] = field(default_factory=empty_labels)


def scripts_hash_for_graph(graph_path: Path) -> str:
    from symptom_detection.ecg_scripts import scripts_hash

    return scripts_hash(Path(graph_path).parent)


def _scalar_patient_values(fields: dict[str, Any] | None) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in (fields or {}).items():
        name = str(key).strip()
        if not name or name.lower() == "documents":
            continue
        if value is None or isinstance(value, (dict, list, tuple)):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        cleaned[name] = value.strip() if isinstance(value, str) else value
    return cleaned


def rule_patient(
    signal_id: str,
    graph_relative_path: str,
    signal_root: Path,
    uploaded_root: Path,
    patient_values: dict[str, Any] | None = None,
    *,
    patient_values_mode: str = "overlay",
) -> tuple[str, dict[str, Any]]:
    """Patient who owns this recording, and the values rules use.

    ``overlay`` starts from the cached assignment and lays request values on top.
    ``exact`` uses only ``patient_values``. Missing keys stay missing, so an
    unresolved mapping subject cannot keep a stale scalar from the app cache
    or from a clinician pick.
    """
    identities_for_signals = _bound_identities_for_signals()
    owner_id, _owner_name = identities_for_signals(signal_root, uploaded_root).get(signal_id, ("", ""))
    if patient_values_mode == "exact":
        return owner_id, _scalar_patient_values(patient_values)
    cached_patient_values = _bound_cached_patient_values()
    apply_patient_value_overrides = _bound_apply_patient_value_overrides()
    cached = cached_patient_values(graph_relative_path, owner_id, signal_id) or {}
    subject = apply_patient_value_overrides(cached, _scalar_patient_values(patient_values))
    return owner_id, subject


def _to_signal_dict(signal_2d: np.ndarray, lead_names: list[str]) -> dict[str, np.ndarray]:
    return {lead: signal_2d[index].astype(float) for index, lead in enumerate(lead_names)}


def resolve_signal_path(signal_id: str, signal_root: Path, uploaded_root: Path) -> tuple[str, Path]:
    source_for = _bound_source_for()
    kind, dataset, name = decode_signal_id(signal_id)
    sid = SignalId(kind, dataset, name)
    source = source_for(sid, signal_root=signal_root, uploaded_root=uploaded_root)
    return sid.kind, source.npy_path(sid)


def _load_labels_for_path(json_file: Path) -> dict[str, Any]:
    if json_file.suffix.lower() != ".json" or not json_file.is_file():
        return empty_labels()
    load_companion_json = _bound_load_companion_json()
    try:
        return parse_signal_labels(load_companion_json(json_file))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to read signal labels '{json_file.name}': {exc}",
        ) from exc


def load_signal(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    default_sampling_rate: int | None = None,
) -> LoadedSignal:
    """Load a complete ``signals/<name>.npy`` + ``labels/<name>.json`` pair."""
    source_for = _bound_source_for()
    del default_sampling_rate
    kind, dataset, name = decode_signal_id(signal_id)
    sid = SignalId(kind, dataset, name)
    source = source_for(sid, signal_root=signal_root, uploaded_root=uploaded_root)
    kernel = source.load(sid)
    labels = _load_labels_for_path(source.label_path(sid))
    lead_names = list(kernel.channels)
    return LoadedSignal(
        signal_id=str(sid),
        source_kind=sid.kind,
        label=f"{sid.kind}/{sid.group}/{sid.name}",
        sampling_rate=int(kernel.fs),
        lead_names=lead_names,
        signal=_to_signal_dict(kernel.samples, lead_names),
        labels=labels,
    )


def load_agent_signal(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    default_sampling_rate: int | None = None,
) -> LoadedSignal:
    """``load_signal`` for callers whose result reaches an agent.

    The labels are reduced to ``AGENT_LABEL_KEYS`` plus the record identity
    (``dataset``, ``record_id``). Every other label.json field (diagnoses,
    delineation, ground truth, documents) stays out of the returned object.
    """
    from dataclasses import replace

    from kb.qualifier_context import reasoning_label_fields

    loaded = load_signal(signal_id, signal_root, uploaded_root, default_sampling_rate)
    raw = _raw_label_payload(signal_id, signal_root, uploaded_root)
    kept: dict[str, Any] = {
        key: loaded.labels.get(key) for key in ("dataset", "record_id") if loaded.labels.get(key) is not None
    }
    kept.update(reasoning_label_fields(raw))
    return replace(loaded, labels=kept)


def _json_indexes(index_payload: Any) -> tuple[list[int], list[list[int]]]:
    if isinstance(index_payload, dict):
        kind = index_payload.get("kind")
        if kind == "points":
            points = [int(v) for v in index_payload.get("points", [])]
            return points, []
        if kind == "ranges":
            ranges = [[int(pair[0]), int(pair[1])] for pair in index_payload.get("ranges", [])]
            return [], ranges
        return [], []

    if isinstance(index_payload, (list, tuple)):
        if index_payload and all(
            isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in index_payload
        ):
            return [], [[int(pair[0]), int(pair[1])] for pair in index_payload]
        return [int(value) for value in index_payload], []

    return [], []


def _collect_metric_contributors(symptom_trace: dict[str, Any]) -> list[dict[str, Any]]:
    contributors: list[dict[str, Any]] = []

    def visit(trace: dict[str, Any]) -> None:
        source = trace.get("source")
        lead = trace.get("lead")
        if source == "metric" and lead not in {None, "derived"}:
            points, ranges = _json_indexes(trace.get("indexes", {}))
            contributors.append(
                {
                    "symptom": trace.get("node_name"),
                    "lead": lead,
                    "points": points,
                    "ranges": ranges,
                }
            )

        for child in trace.get("components", []) or []:
            if isinstance(child, dict):
                visit(child)

    visit(symptom_trace)
    return contributors


def _build_per_hit_regions(symptom_trace: dict[str, Any]) -> list[dict[str, Any]]:
    lead = symptom_trace.get("lead")
    indexes_payload = symptom_trace.get("indexes", {})
    values = symptom_trace.get("value")

    if lead in {None, "derived"}:
        return []

    points, ranges = _json_indexes(indexes_payload)
    if isinstance(values, list):
        truthy_indices = [idx for idx, item in enumerate(values) if bool(item)]
    else:
        truthy_indices = [0] if bool(values) else []

    hits: list[dict[str, Any]] = []
    for idx in truthy_indices:
        if idx < len(points):
            hits.append(
                {
                    "symptom": symptom_trace.get("node_name"),
                    "lead": lead,
                    "point": int(points[idx]),
                    "range": None,
                    "value_index": idx,
                }
            )
        elif idx < len(ranges):
            hits.append(
                {
                    "symptom": symptom_trace.get("node_name"),
                    "lead": lead,
                    "point": None,
                    "range": [int(ranges[idx][0]), int(ranges[idx][1])],
                    "value_index": idx,
                }
            )

    if not hits and truthy_indices:
        for point in points:
            hits.append(
                {
                    "symptom": symptom_trace.get("node_name"),
                    "lead": lead,
                    "point": int(point),
                    "range": None,
                    "value_index": None,
                }
            )
        for start, end in ranges:
            hits.append(
                {
                    "symptom": symptom_trace.get("node_name"),
                    "lead": lead,
                    "point": None,
                    "range": [int(start), int(end)],
                    "value_index": None,
                }
            )

    return hits


def _aggregate_by_lead(contributors: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for entry in contributors:
        lead = str(entry.get("lead"))
        target = grouped.setdefault(
            lead,
            {
                "lead": lead,
                "points": [],
                "ranges": [],
                "symptoms": set(),
            },
        )

        target["points"].extend(entry.get("points", []))
        target["ranges"].extend(entry.get("ranges", []))
        symptom = entry.get("symptom")
        if symptom:
            target["symptoms"].add(str(symptom))

    output: list[dict[str, Any]] = []
    for lead, payload in sorted(grouped.items(), key=lambda item: item[0]):
        unique_points = sorted({int(point) for point in payload["points"]})
        unique_ranges = sorted(
            {
                (int(pair[0]), int(pair[1]))
                for pair in payload["ranges"]
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            }
        )
        output.append(
            {
                "lead": lead,
                "points": unique_points,
                "ranges": [[start, end] for start, end in unique_ranges],
                "symptoms": sorted(payload["symptoms"]),
            }
        )

    return output


def slice_channels(
    channels: dict[str, np.ndarray],
    start: int,
    end: int,
) -> dict[str, np.ndarray]:
    import numpy as np

    return {lead: np.asarray(values)[start:end] for lead, values in channels.items()}


def _delineation_signal(
    loaded_signal: LoadedSignal,
    channels: dict[str, np.ndarray],
    window_start: int,
    source_path: Path | None = None,
    *,
    include_expert_locator: bool = True,
    expert_block: Any = None,
) -> Signal:
    """Build a Signal including record metadata so GroundTruthLudb can load labels."""
    labels = loaded_signal.labels if isinstance(loaded_signal.labels, dict) else {}
    dataset = str(labels.get("dataset") or "").strip() or None
    record_id = labels.get("record_id")
    record_id = str(record_id).strip() if record_id is not None and str(record_id).strip() else None
    signal_id = loaded_signal.signal_id
    if (not dataset or not record_id) and ":" in str(signal_id):
        rest = str(signal_id).split(":", 1)[1].replace("\\", "/").strip("/")
        parts = rest.split("/")
        if len(parts) == 2:
            dataset = dataset or parts[0]
            record_id = record_id or Path(parts[1]).stem
    if not include_expert_locator:
        dataset = None
        record_id = None
    metadata: dict[str, Any] = {
        "signal_id": signal_id if include_expert_locator else "",
        "dataset": dataset,
        "record_id": record_id,
        "window_start_sample": int(window_start),
        "source_kind": loaded_signal.source_kind,
    }
    if source_path is not None and include_expert_locator:
        metadata["source_path"] = str(source_path)
    if expert_block is not None and include_expert_locator:
        from delineation.delineation_utils import EXPERT_BLOCK_KEY

        metadata[EXPERT_BLOCK_KEY] = expert_block
    return {
        "sampling_rate": int(loaded_signal.sampling_rate),
        "channels": channels,
        "metadata": metadata,
    }


def format_time_range(start_sample: int, end_sample: int, sampling_rate: int) -> str:
    fs = max(1, int(sampling_rate))
    start = int(start_sample)
    end = int(end_sample)
    return f"{start / fs:.3f}–{end / fs:.3f} s (samples {start}–{end})"


def append_only_cache_kwargs(source_path: Path | None, sampling_rate: int) -> dict[str, Any]:
    """Cache flags for one recording. Append-only files keep a growing sample count.

    Growth keeps every delineated beat (margin 0). ``sampling_rate`` stays in
    the signature so existing callers do not change; it is not a cache key.
    """
    del sampling_rate
    append_only = False
    if source_path is not None:
        meta_path = source_path.parent / LABEL_FILENAME
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            raw = None
        append_only = bool(isinstance(raw, dict) and raw.get("append_only"))
    return {"append_only": append_only}


def recording_sample_count(channels: dict[str, np.ndarray]) -> int:
    import numpy as np

    lengths = [len(np.asarray(values)) for values in channels.values()]
    return int(max(lengths)) if lengths else 0


# Peak-to-peak amplitude (mV) above which a window is treated as non-flat.
_NONFLAT_PTP_MV = 0.05


def signal_looks_nonflat(
    channels: dict[str, Any],
    start: int,
    end: int,
) -> bool:
    """True when any lead in the span has enough amplitude to expect a QRS."""
    return _signal_looks_nonflat(channels, start, end)


def _signal_looks_nonflat(
    channels: dict[str, Any],
    start: int,
    end: int,
) -> bool:
    """True when any lead in ``[start, end)`` has enough amplitude to expect QRS."""
    import numpy as np

    lo = max(0, int(start))
    hi = int(end)
    if hi <= lo:
        return False
    for values in channels.values():
        arr = np.asarray(values, dtype=float)[lo:hi]
        if arr.size == 0:
            continue
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        if float(np.ptp(finite)) >= _NONFLAT_PTP_MV:
            return True
    return False


def _drop_implausible_empty_coverage(
    cache: Any,
    channels: dict[str, Any],
    start: int,
    end: int,
) -> bool:
    """Uncover cached empty spans whose signal still looks like it has beats."""
    dropped = False
    for cov_start, cov_end in list(getattr(cache, "covered_ranges", []) or []):
        overlap_start = max(int(cov_start), int(start))
        overlap_end = min(int(cov_end), int(end))
        if overlap_end <= overlap_start:
            continue
        if cache.window_r_peaks(overlap_start, overlap_end):
            continue
        if cache.covers_no_qrs(overlap_start, overlap_end):
            continue
        if not _signal_looks_nonflat(channels, overlap_start, overlap_end):
            continue
        cache.drop_coverage(overlap_start, overlap_end)
        dropped = True
    return dropped


def window_delineation_status(
    *,
    slot_snaps: list[dict[str, Any]] | None = None,
    channels: dict[str, Any] | None = None,
    start: int = 0,
    end: int = 0,
    r_peaks: list[int] | None = None,
) -> str:
    """``delineation missing for this window`` or ``ok``."""
    snaps = [snap for snap in (slot_snaps or []) if isinstance(snap, dict)]
    if any(str(snap.get("delineation_status") or "") == NO_QRS_STATUS for snap in snaps):
        return NO_QRS_STATUS
    if any(str(snap.get("delineation_status") or "") == DELINEATION_MISSING_STATUS for snap in snaps):
        return DELINEATION_MISSING_STATUS
    peaks = list(r_peaks) if r_peaks is not None else []
    if r_peaks is None:
        for snap in snaps:
            peaks.extend(int(peak) for peak in (snap.get("r_peaks") or []))
    if peaks:
        return DELINEATION_OK_STATUS
    if channels is not None and _signal_looks_nonflat(channels, start, end):
        return DELINEATION_MISSING_STATUS
    return DELINEATION_OK_STATUS


def peaks_from_valid_snapshots(slot_snaps: list[dict[str, Any]]) -> list[int]:
    """R-peaks from snapshots that were not marked delineation-missing."""
    peaks: list[int] = []
    for snap in slot_snaps:
        if not isinstance(snap, dict):
            continue
        if delineation_is_non_evaluable(snap.get("delineation_status")):
            continue
        peaks.extend(int(peak) for peak in (snap.get("r_peaks") or []))
    return peaks


def used_strategy_from_cleaned(cleaned: Any, requested: str) -> str:
    """Strategy stamped on ``signal['metadata']``, else the requested name."""
    if isinstance(cleaned, dict):
        metadata = cleaned.get("metadata")
        if isinstance(metadata, dict):
            used = str(metadata.get("delineation_strategy") or "").strip()
            if used:
                return used
    return str(requested or "")


def _is_openecg_strategy(strategy: str) -> bool:
    return str(strategy or "").strip() in {"OpenEcg", "openecg"}


def fill_delineation(
    *,
    cache: Any,
    delineator: Any,
    selected_strategy: str,
    loaded_signal: Any,
    full_channels: dict[str, Any],
    start: int,
    end: int,
    n_samples: int,
    fs: int,
    source_path: Path | None,
    signal_id: str,
    persist: bool = True,
    include_expert_locator: bool = True,
    content_hash: str = "",
    expert_block: Any = None,
) -> bool:
    """Delineate samples in ``[start, end)`` that the cache does not cover yet.

    An empty or failed result on a non-flat signal is not stored as valid
    coverage. The next evaluation sees the span as uncovered and retries.
    ``persist=False`` leaves the RAM cache dirty so a flusher can write it.
    """
    mutated = _drop_implausible_empty_coverage(cache, full_channels, start, end)
    interiors = cache.uncovered(start, end)
    filled_gap = False
    rejected = False
    if not interiors and not mutated:
        print("[delineate] skipped (analysis window already cached)", flush=True)
    for interior_start, interior_end in interiors:
        gap_start, gap_end = padded_range(interior_start, interior_end, n_samples, fs)
        gap_start, gap_end = ensure_min_delineate_range(gap_start, gap_end, n_samples, fs)
        if gap_end <= gap_start:
            continue
        print(
            f"[delineate] recording {format_time_range(gap_start, gap_end, fs)}",
            flush=True,
        )
        gap_payload: Signal = _delineation_signal(
            loaded_signal,
            slice_channels(full_channels, gap_start, gap_end),
            gap_start,
            source_path=source_path,
            include_expert_locator=include_expert_locator,
            expert_block=expert_block,
        )
        try:
            cleaned_gap, gap_beats = delineator.delineate(gap_payload)
        except (DelineatorUnavailable, DelineatorUnverified, AssertionError):
            raise
        except DelineatorInferenceError as exc:
            print(f"[delineate] {selected_strategy} {exc.reason}", flush=True)
            cache.inference_reason = exc.reason
            continue
        except Exception as exc:
            reason = f"DelineatorInferenceError: {exc}"
            print(f"[delineate] {selected_strategy} {reason}", flush=True)
            cache.inference_reason = reason
            continue
        used = used_strategy_from_cleaned(cleaned_gap, selected_strategy)
        if used != str(selected_strategy or ""):
            raise AssertionError(
                f"used strategy {used!r} does not match requested {selected_strategy!r}"
            )
        stamped = used if _is_openecg_strategy(selected_strategy) else ""
        if isinstance(cleaned_gap, dict):
            meta = cleaned_gap.get("metadata") if isinstance(cleaned_gap.get("metadata"), dict) else {}
            stamped = str(meta.get("delineation_strategy") or stamped or "").strip()
        if _is_openecg_strategy(selected_strategy) and stamped != "OpenEcg":
            print(
                f"[delineate] refusing {stamped or 'unstamped'} beats under {selected_strategy}",
                flush=True,
            )
            cache.inference_reason = "OpenECG used-strategy stamp is missing or is a fallback"
            rejected = True
            continue
        if used:
            cache.used_strategy = used
        if stamped and hasattr(cache, "record_gap_stamp"):
            cache.record_gap_stamp(stamped)
        elif stamped:
            cache.stamped_strategy = stamped
        gap_meta = cleaned_gap.get("metadata") if isinstance(cleaned_gap, dict) else {}
        cache.absorb_segmentation(gap_meta if isinstance(gap_meta, dict) else {})
        if str((gap_meta or {}).get("delineation_status") or "") == NO_QRS_STATUS:
            cache.note_no_qrs(interior_start, interior_end)
            cache.add_beats([], interior_start, interior_end)
            filled_gap = True
            print(
                f"[delineate] {NO_QRS_STATUS}; zero beats, not scored",
                flush=True,
            )
            continue
        shifted = [shift_heartbeat(beat, gap_start) for beat in (gap_beats or [])]
        if not shifted and _signal_looks_nonflat(full_channels, interior_start, interior_end):
            print(
                f"[delineate] {DELINEATION_MISSING_STATUS}; not caching as valid",
                flush=True,
            )
            continue
        cache.add_beats(shifted, interior_start=interior_start, interior_end=interior_end)
        filled_gap = True
    stamps = {item for item in (getattr(cache, "gap_stamps", []) or []) if item}
    mixed = _is_openecg_strategy(selected_strategy) and stamps != {"OpenEcg"}
    if rejected or mixed:
        return False
    if persist and (filled_gap or mutated):
        source_for = _bound_source_for()
        save_cache(
            signal_id,
            selected_strategy,
            cache,
            content_hash=str(content_hash or ""),
            ground_truth_block=expert_block,
            source_for=source_for,
            identity_digest=str(getattr(cache, "identity_digest", "") or "") or None,
        )
    return filled_gap or mutated


def overlapped_slot_bounds(
    window_start: int,
    window_end: int,
    n_samples: int,
    fs: int,
) -> tuple[list[int], int, int]:
    """Slot indexes touched by the user window, and the union of those slots."""
    slot_indexes = slots_overlapping(window_start, window_end, n_samples, fs)
    if not slot_indexes:
        return [], window_start, window_end
    union_start, _ = slot_bounds(slot_indexes[0], n_samples, fs)
    _, union_end = slot_bounds(slot_indexes[-1], n_samples, fs)
    return slot_indexes, union_start, union_end


def beats_for_slot_peaks(peaks: list[int], fs: int) -> list[dict[str, Any]]:
    """One reasoning beat per owned R-peak, tagged with the slot that owns it."""
    beats: list[dict[str, Any]] = []
    for index, peak in enumerate(peaks):
        sample = int(peak)
        beats.append(
            {
                "ordinal": index,
                "r_peak_sample": sample,
                "time_s": float(sample) / float(max(1, fs)),
                "slot_index": slot_index_for_sample(sample, fs),
            }
        )
    return beats


def peaks_from_heartbeat_records(records: Iterable[Any] | None) -> list[int]:
    """R-peak samples, one per delineation heartbeat, in delineation order."""
    peaks: list[int] = []
    for beat in records or []:
        peak = beat_r_peak_sample(beat)
        if peak is None:
            boundary = getattr(beat, "boundary", None)
            if boundary is None:
                continue
            peak = int(round((int(boundary.start) + int(boundary.end)) / 2))
        peaks.append(int(peak))
    return peaks


def beats_from_heartbeat_records(records: Iterable[Any] | None, fs: int) -> list[dict[str, Any]]:
    """Reasoning beat rows from delineation heartbeat records."""
    return beats_for_slot_peaks(peaks_from_heartbeat_records(records), fs)


def peaks_from_delineation_payload(delineation: Mapping[str, Any] | None) -> list[int]:
    """Unique R-peak samples from the serialized lead → feature map."""
    peaks: list[int] = []
    seen: set[int] = set()
    if not isinstance(delineation, Mapping):
        return peaks
    for lead_feats in delineation.values():
        if not isinstance(lead_feats, Mapping):
            continue
        for sample in lead_feats.get("R_peaks") or []:
            try:
                peak = int(sample)
            except (TypeError, ValueError):
                continue
            if peak in seen:
                continue
            seen.add(peak)
            peaks.append(peak)
    peaks.sort()
    return peaks


def beats_from_evaluate_payload(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Reasoning beat rows from an evaluate payload.

    Prefer the explicit delineation beat list. If that list was dropped,
    rebuild it from per-lead R-peaks on the serialized delineation.
    """
    data = payload if isinstance(payload, Mapping) else {}
    signal = data.get("signal") if isinstance(data.get("signal"), Mapping) else {}
    for candidate in (data.get("beats"), signal.get("beats")):
        if isinstance(candidate, list):
            return list(candidate)
    peaks = peaks_from_delineation_payload(
        signal.get("delineation") if isinstance(signal, Mapping) else None
    )
    if not peaks:
        return []
    try:
        fs = int(signal.get("sampling_rate") or data.get("sampling_rate") or 1)
    except (TypeError, ValueError):
        fs = 1
    return beats_for_slot_peaks(peaks, max(1, fs))


def empty_rules() -> dict[str, Any]:
    return {
        "satisfied_rules": [],
        "triggered_symptoms": [],
        "resulting_diagnoses": [],
        "visualization": [],
    }


def build_rules_payload(
    graph_path: Path,
    cleaned_signals: dict[str, Any],
    sampling_rate: int,
    delineation_ir: Any,
    subject: dict[str, Any] | None,
    patient_quote_lookup: dict[str, str] | None = None,
    *,
    _cache: dict[str, Any] | None = None,
    graph: Any = None,
    rule_overrides: Any = None,
    only_rules: set[str] | None = None,
) -> dict[str, Any]:
    from symptom_detection.AnomalyDetector import AnomalyDetector

    attach_patient_value_quotes_to_rules = _bound_attach_patient_value_quotes_to_rules()
    if graph is not None:
        path = Path(graph_path) if graph_path else None
        script_root = path.parent if path is not None and path.is_file() else None
        anomaly_detector = AnomalyDetector(graph, script_root=script_root)
    else:
        anomaly_detector = AnomalyDetector.from_graphml(graph_path)
    rules_result = anomaly_detector.evaluate_rules(
        ecg_signals=cleaned_signals,
        fs=sampling_rate,
        delineations=delineation_ir,
        include_trace=True,
        subject=subject,
        only_rules=only_rules,
        _cache=_cache,
        overrides=rule_overrides,
    )
    traced_rules = rules_result.get("trace", {}).get("rules", [])
    visual_rules: list[dict[str, Any]] = []
    for traced_rule in traced_rules:
        triggered_symptoms = traced_rule.get("triggered_symptoms", [])
        all_contributors: list[dict[str, Any]] = []
        per_hit_regions: list[dict[str, Any]] = []
        for symptom_trace in triggered_symptoms:
            if not isinstance(symptom_trace, dict):
                continue
            all_contributors.extend(_collect_metric_contributors(symptom_trace))
            per_hit_regions.extend(_build_per_hit_regions(symptom_trace))
        visual_rule = {
            "rule_name": traced_rule.get("rule_name"),
            "satisfied": bool(traced_rule.get("satisfied", True)),
            "formula": str(traced_rule.get("formula") or ""),
            "resulting_diagnoses": traced_rule.get("resulting_diagnoses", []),
            "value": traced_rule.get("value"),
            "beat_ids": traced_rule.get("beat_ids") or [],
            "indexes": traced_rule.get("indexes") or {"kind": "empty", "points": [], "ranges": []},
            "aggregated": _aggregate_by_lead(all_contributors),
            "per_hit": per_hit_regions,
            "triggered_symptoms": triggered_symptoms,
        }
        if traced_rule.get("missing_beat_ids"):
            visual_rule["missing_beat_ids"] = list(traced_rule["missing_beat_ids"])
        if traced_rule.get("unavailable") is True:
            visual_rule["unavailable"] = True
        if traced_rule.get("missing_inputs"):
            visual_rule["missing_inputs"] = list(traced_rule["missing_inputs"])
        visual_rules.append(visual_rule)
    visual_rules.sort(key=lambda item: not bool(item.get("satisfied", True)))
    payload = {
        "satisfied_rules": rules_result.get("satisfied_rules", []),
        "triggered_symptoms": rules_result.get("triggered_symptoms", []),
        "resulting_diagnoses": rules_result.get("resulting_diagnoses", []),
        "visualization": visual_rules,
    }
    attach_patient_value_quotes_to_rules(payload, patient_quote_lookup or {})
    return payload


def clean_channels(delineator: Any, channels: dict[str, Any], fs: int) -> dict[str, Any]:
    import numpy as np

    payload: dict[str, Any] = {
        "sampling_rate": fs,
        "channels": {lead: np.asarray(values).copy() for lead, values in channels.items()},
    }
    if hasattr(delineator, "_clean_signal"):
        cleaned = delineator._clean_signal(payload)
        return {lead: np.asarray(values) for lead, values in cleaned["channels"].items()}
    return payload["channels"]


def slot_is_cached(snap: dict[str, Any] | None, end_sample: int) -> bool:
    return (
        isinstance(snap, dict)
        and isinstance(snap.get("rules"), dict)
        and int(snap.get("end_sample") or -1) == int(end_sample)
    )


def _slot_snapshot_usable(
    snap: dict[str, Any] | None,
    end_sample: int,
    channels: dict[str, Any],
    start: int,
    end: int,
) -> bool:
    """Cached slot snapshots with empty R-peaks on a non-flat signal are stale."""
    if not slot_is_cached(snap, end_sample):
        return False
    assert snap is not None
    if snap.get("r_peaks"):
        return True
    return not _signal_looks_nonflat(channels, start, end)


def materialize_slots(
    *,
    slot_indexes: list[int],
    n_samples: int,
    fs: int,
    full_channels: dict[str, Any],
    cache: Any,
    delineator: Any,
    loaded_signal: Any,
    graph_path: Path,
    subject: dict[str, Any] | None,
    patient_quote_lookup: dict[str, str] | None,
    rule_store: Any,
    kb_stale: bool,
    slot_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Read or evaluate each slot. Returns snapshots, whether any were stored, and whether all were hits."""
    snaps: list[dict[str, Any]] = []
    stored_new = False
    all_cached = True
    beat_ir = _beat_ir()
    for slot in slot_indexes:
        start, end = slot_bounds(slot, n_samples, fs, slot_seconds)
        measure_start, measure_end = padded_range(start, end, n_samples, fs)
        snap = None if kb_stale else rule_store.lookup(slot)
        if _slot_snapshot_usable(snap, end, full_channels, start, end):
            snaps.append(snap)
            continue
        if (
            snap is not None
            and not (snap.get("r_peaks") or [])
            and _signal_looks_nonflat(full_channels, start, end)
        ):
            rule_store.drop_slot(slot)
            stored_new = True
        all_cached = False
        if kb_stale or measure_end <= measure_start:
            snaps.append(
                {
                    "rules": empty_rules(),
                    "slot_index": slot,
                    "start_sample": start,
                    "end_sample": end,
                    "r_peaks": [],
                }
            )
            continue
        owned = cache.select_owned_beats(start, end, measure_start, measure_end)
        r_peaks = [int(peak) for peak in cache.owned_r_peaks(start, end)]
        if not r_peaks and cache.covers_no_qrs(start, end):
            snaps.append(
                {
                    "rules": empty_rules(),
                    "slot_index": slot,
                    "start_sample": start,
                    "end_sample": end,
                    "r_peaks": [],
                    "delineation_status": NO_QRS_STATUS,
                }
            )
            continue
        if not r_peaks and _signal_looks_nonflat(full_channels, start, end):
            snaps.append(
                {
                    "rules": empty_rules(),
                    "slot_index": slot,
                    "start_sample": start,
                    "end_sample": end,
                    "r_peaks": [],
                    "delineation_status": DELINEATION_MISSING_STATUS,
                }
            )
            continue
        cleaned = clean_channels(
            delineator,
            slice_channels(full_channels, measure_start, measure_end),
            fs,
        )
        measure_len = max(1, measure_end - measure_start)
        delineation_ir = beat_ir.build_ir_from_heartbeat_records(
            owned,
            fs=fs,
            signal_length=measure_len,
            lead_names=loaded_signal.lead_names,
            produced_fiducials=cache.produced_fiducials,
            lead_status=cache.lead_status,
            beat_policy=cache.beat_policy or None,
            delineation_status=cache.delineation_status or None,
            fiducial_extras=cache.fiducial_extras,
        )
        rules_payload = build_rules_payload(
            graph_path,
            cleaned,
            int(loaded_signal.sampling_rate),
            delineation_ir,
            subject,
            patient_quote_lookup,
        )
        absolute = shift_rule_indexes(rules_payload, measure_start)
        rule_store.store(slot, absolute, start, end, r_peaks)
        stored_new = True
        stored = rule_store.lookup(slot)
        snaps.append(stored if isinstance(stored, dict) else {
            "rules": absolute,
            "slot_index": slot,
            "start_sample": start,
            "end_sample": end,
            "r_peaks": r_peaks,
        })
    return snaps, stored_new, all_cached and not kb_stale and bool(slot_indexes)


@dataclass
class SpanSnapshot:
    """Frozen samples for one live pass. Work after the copy does not see later appends."""

    signal_id: str
    sampling_rate: int
    lead_names: list[str]
    channels: dict[str, Any]
    n_samples: int
    source_path: Path | None = None
    content_hash: str = ""
    strategy: str = ""


class _CaptureDelineator:
    """Remember a delineate() failure even when the filler swallows it."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.error: BaseException | None = None

    def delineate(self, payload: Any) -> Any:
        try:
            return self._inner.delineate(payload)
        except Exception as exc:
            self.error = exc
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _interior_covered(cache: Any, start: int, end: int) -> bool:
    return not cache.uncovered(int(start), int(end))


def _drop_window_beats(cache: Any, peaks_before: set[int], start: int, end: int) -> None:
    cache.drop_coverage(int(start), int(end))
    kept = []
    for beat in list(cache.beats):
        peak = beat_r_peak_sample(beat)
        if peak is not None and int(peak) not in peaks_before and int(start) <= int(peak) < int(end):
            continue
        kept.append(beat)
    cache.beats = kept


def evaluate_window_span(
    snapshot: SpanSnapshot,
    span: tuple[int, int],
    per_window_interiors: list[tuple[int, int]],
    delineator: Any,
    caches: Mapping[str, Any],
    graph: Path | None,
    subject: dict[str, Any] | None,
    *,
    slot_seconds: float | None = None,
    patient_quote_lookup: dict[str, str] | None = None,
    combine_slots: Any = None,
    rank_slots: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Delineate each interior on its own, then combine one ranking for ``span``.

    A window that raises is returned in ``failed_windows`` and is not stored as
    a valid snapshot. Later interiors still commit. An interior the cache
    already covers is not delineated again. There is no 10 s clamp.
    """
    cache = caches["delineation"]
    rule_store = caches.get("rules")
    graph_path = Path(graph) if graph else None
    fs = int(snapshot.sampling_rate)
    n_samples = int(snapshot.n_samples)
    full_channels = dict(snapshot.channels)
    loaded = LoadedSignal(
        signal_id=snapshot.signal_id,
        source_kind="uploaded",
        label=snapshot.signal_id,
        sampling_rate=fs,
        lead_names=list(snapshot.lead_names),
        signal=full_channels,
    )
    capture = _CaptureDelineator(delineator)
    slot_snaps: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    peaks_before = {
        int(peak)
        for peak in cache.all_r_peaks()
        if peak is not None
    }
    for interior_start, interior_end in per_window_interiors:
        start = int(interior_start)
        end = int(interior_end)
        if end <= start:
            continue
        slot = slot_index_for_sample(start, fs, slot_seconds)
        capture.error = None
        try:
            already = _interior_covered(cache, start, end)
            if not already:
                fill_delineation(
                    cache=cache,
                    delineator=capture,
                    selected_strategy=str(snapshot.strategy or ""),
                    loaded_signal=loaded,
                    full_channels=full_channels,
                    start=start,
                    end=end,
                    n_samples=n_samples,
                    fs=fs,
                    source_path=snapshot.source_path,
                    signal_id=snapshot.signal_id,
                    persist=False,
                    content_hash=str(snapshot.content_hash or ""),
                )
            if capture.error is not None or not _interior_covered(cache, start, end):
                raise RuntimeError(str(capture.error or "delineation did not cover the window"))
            if rule_store is not None and graph_path is not None:
                snaps, _stored, _cached = materialize_slots(
                    slot_indexes=[slot],
                    n_samples=n_samples,
                    fs=fs,
                    full_channels=full_channels,
                    cache=cache,
                    delineator=capture,
                    loaded_signal=loaded,
                    graph_path=graph_path,
                    subject=subject,
                    patient_quote_lookup=patient_quote_lookup,
                    rule_store=rule_store,
                    kb_stale=False,
                    slot_seconds=slot_seconds,
                )
                slot_snaps.extend(snaps)
        except Exception as exc:
            if not _interior_covered(cache, start, end):
                _drop_window_beats(cache, peaks_before, start, end)
            if rule_store is not None:
                try:
                    rule_store.drop_slot(slot)
                except Exception:
                    pass
            failed.append(
                {
                    "start_sample": start,
                    "end_sample": end,
                    "slot_index": slot,
                    "error": str(exc),
                }
            )
            continue
        for beat in cache.beats:
            peak = beat_r_peak_sample(beat)
            if peak is None or int(peak) in peaks_before:
                continue
            if not (start <= int(peak) < end):
                continue
            added.append(
                {
                    "start_sample": int(beat.boundary.start),
                    "end_sample": int(beat.boundary.end),
                    "r_peak": int(peak),
                }
            )
            peaks_before.add(int(peak))
    span_start, span_end = int(span[0]), int(span[1])
    if slot_snaps and graph_path is not None and combine_slots is not None and rank_slots is not None:
        combined = combine_slots(
            slot_snaps,
            peak_start=span_start,
            peak_end=span_end,
            index_origin=span_start,
        )
        rules_payload = combined["rules"] if isinstance(combined.get("rules"), dict) else empty_rules()
        window_peaks = [int(peak) for peak in combined.get("r_peaks") or []]
        ranking = rank_slots(rules_payload, window_peaks)
    else:
        ranking = []
    return slot_snaps, ranking, added, failed


def append_session_annotations(
    documents: list[dict[str, Any]],
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
) -> list[dict[str, Any]]:
    """Append the rendered annotations document, the same rule as ``session_documents``."""
    docs = list(documents)
    rendered = _bound_annotations_document_for_signal()(signal_id, signal_root, uploaded_root)
    if rendered is not None:
        docs.append(rendered)
    return docs


def session_documents(signal_id: str, signal_root: Path, uploaded_root: Path) -> list[dict[str, Any]]:
    documents_for_signal = _bound_documents_for_signal()
    docs = list(documents_for_signal(signal_id, signal_root, uploaded_root))
    return append_session_annotations(docs, signal_id, signal_root, uploaded_root)


def _raw_label_payload(signal_id: str, signal_root: Path, uploaded_root: Path) -> dict[str, Any]:
    """label.json as written, through the recording's own source. ``{}`` when unreadable."""
    try:
        kind, dataset, name = decode_signal_id(signal_id)
        sid = SignalId(kind, dataset, name)
        source = _bound_source_for()(sid, signal_root=signal_root, uploaded_root=uploaded_root)
        label_path = Path(source.label_path(sid))
        if label_path.suffix.lower() != ".json" or not label_path.is_file():
            return {}
        payload = json.loads(label_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def agent_label_view(signal_id: str, signal_root: Path, uploaded_root: Path) -> dict[str, Any]:
    """Exactly ``AGENT_LABEL_KEYS`` from label.json. No other key is copied."""
    from kb.qualifier_context import reasoning_label_fields

    return reasoning_label_fields(_raw_label_payload(signal_id, signal_root, uploaded_root))


# Alias kept for one release.
reasoning_label_opt_in = agent_label_view


def agent_case_labels(
    patient_values: Mapping[str, Any] | None,
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    *,
    unresolved_conflicts: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The one labels block every reasoning entry point hands to the case (STA-395).

    ``{patient_values, **agent_label_view(signal), unresolved_patient_conflicts?}``.
    Seed, ``CaseSession``, the rerun disk path and the legacy builder all call this.
    """
    labels: dict[str, Any] = {
        "patient_values": dict(patient_values or {}),
        **agent_label_view(signal_id, signal_root, uploaded_root),
    }
    if unresolved_conflicts:
        labels["unresolved_patient_conflicts"] = [dict(item) for item in unresolved_conflicts]
    return labels


def agent_labels_digest_for(signal_id: str, signal_root: Path, uploaded_root: Path) -> str:
    """``labels_digest`` of the recording's current label.json (never blank)."""
    from ecgpipeline.content_hash import agent_labels_digest
    from kb.qualifier_context import reasoning_label_fields

    raw = _raw_label_payload(signal_id, signal_root, uploaded_root)
    return agent_labels_digest(reasoning_label_fields(raw), append_only=bool(raw.get("append_only")))
