from __future__ import annotations

from io import BytesIO
from pathlib import Path
import json
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status

from symptom_detection.analysis_window import (
    clamp_analysis_window,
    window_payload,
)
from symptom_detection.delineation_cache import (
    cached_signal_ids as delineation_cached_signal_ids,
    delete_delineation_files,
    disk_path as delineation_disk_path,
    get_cache,
    save_cache,
)
from symptom_detection.signal_eval import (
    LoadedSignal,
    append_only_cache_kwargs,
    beats_for_slot_peaks,
    beats_from_heartbeat_records,
    empty_rules,
    fill_delineation,
    format_time_range,
    get_delineator,
    load_agent_signal,
    load_signal,
    materialize_slots,
    overlapped_slot_bounds,
    peaks_from_valid_snapshots,
    recording_sample_count,
    resolve_signal_path,
    rule_patient,
    scripts_hash_for_graph,
    session_documents,
    slice_channels,
    window_delineation_status,
)
from app.reasoning_log import snapshot_from_ranking
from app.patient_assignment import apply_patient_value_overrides
from app.patient_assignment_cache import (
    attach_patient_value_quotes_to_rules,
    cached_patient_quote_lookup,
    cached_patient_values,
)
from app.annotations import annotations_document_for_signal
from app.patients import documents_for_signal, identities_for_signals
from app.reasoning_cache import (
    delete_reasoning_files,
    get_reasoning_cache,
    reasoning_cache_identity,
    save_reasoning_cache,
)
from app.values_snapshots import (
    REASON_BEFORE_REASONING,
    corrections_switch_state,
    selected_corrections_view,
    snapshot_present,
    write_math_values_snapshot,
)

from symptom_detection.rule_cache import (
    cached_signal_ids as rule_cached_signal_ids,
    delete_rule_cache,
    delete_rule_files,
    get_rule_cache,
    patient_values_key,
    run_key_from_graph_path,
    save_rule_cache,
    stored_stamp_differs,
)
from symptom_detection.signal_catalog import (
    PREFERRED_SIGNAL_ID,
    context_original_path as catalog_context_original_path,
    context_path as catalog_context_path,
    LABEL_FILENAME,
    encode_signal_id,
    find_record,
    json_path as catalog_json_path,
    list_signal_tree,
    npy_path as catalog_npy_path,
    recording_dir,
    sanitize_dataset_name,
)
from app.signal_sources import (
    load_npy_recording,
    normalize_signal_shape,
    npy_sample_count,
    source_for,
)
from app.graph_service import validate_graph_path
from app.signal_labels import (
    load_companion_json,
    recording_from_mapping,
    shift_labels_to_window,
)
from ecgpipeline.signal_labels import parse_signal_labels
from ecgpipeline.atomic_io import key_lock
from delineation.errors import DelineatorRefusal
from delineation.signal_utils import (
    ensure_12_leads,
    load_signal_metadata,
)

if TYPE_CHECKING:
    import numpy as np
    from delineation.delineation_utils import Signal

_ALLOWED_EXTENSIONS = {".npy"}

def _beat_ir():
    from symptom_detection import beat_ir

    return beat_ir


def default_signal_id() -> str:
    """``dataset:ptb_xl/00400_hr`` after STA-278, otherwise the uploaded copy."""
    from ecgpipeline.paths import DATASETS_ROOT

    migrated = DATASETS_ROOT / "ptb_xl" / "records" / "00400_hr" / "signal.npy"
    if migrated.is_file():
        return "dataset:ptb_xl/00400_hr"
    return PREFERRED_SIGNAL_ID


def _heartbeat_boundaries_from_ir(delineation_ir: Any) -> list[int]:
    signal_length = int(getattr(delineation_ir, "signal_length", 0) or 0)
    beats = getattr(delineation_ir, "beats", []) or []
    return sorted(
        {
            int(beat.boundary.start)
            for beat in beats
            if beat.boundary.start > 0 and beat.boundary.start < signal_length
        }
    )


def json_signal_samples(values: Any) -> list[float | None]:
    """JSON numbers for one lead. NaN and infinity become null.

    The stored recording is not modified. Starlette refuses those floats
    (``allow_nan=False``), which is the 500 on a lead that contains one hole.
    """
    import numpy as np

    array = np.asarray(values, dtype=np.float64).reshape(-1)
    listed: list[float | None] = array.tolist()
    for index in np.flatnonzero(~np.isfinite(array)):
        listed[int(index)] = None
    return listed


def serialize_signal_payload(
    loaded_signal: LoadedSignal,
    signal_data: dict[str, np.ndarray] | None = None,
    delineation: dict[str, dict[str, list[int]]] | None = None,
    heartbeat_boundaries: list[int] | None = None,
    window: dict[str, Any] | None = None,
    cached_ranges: list[dict[str, int]] | None = None,
    labels: dict[str, Any] | None = None,
    diagnosis_timeline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = signal_data if signal_data is not None else loaded_signal.signal
    full_n = recording_sample_count(loaded_signal.signal)
    payload: dict[str, Any] = {
        "signal_id": loaded_signal.signal_id,
        "source_kind": loaded_signal.source_kind,
        "label": loaded_signal.label,
        "sampling_rate": loaded_signal.sampling_rate,
        "lead_order": loaded_signal.lead_names,
        "data": {lead: json_signal_samples(values) for lead, values in source.items()},
        "heartbeat_boundaries": heartbeat_boundaries if heartbeat_boundaries is not None else [],
        "n_samples": full_n,
        "duration_seconds": (full_n / float(loaded_signal.sampling_rate)) if loaded_signal.sampling_rate else 0.0,
        "labels": labels if labels is not None else loaded_signal.labels,
    }
    if delineation is not None:
        payload["delineation"] = delineation
    if window is not None:
        payload["window"] = window
    if cached_ranges is not None:
        payload["cached_ranges"] = cached_ranges
    if diagnosis_timeline is not None:
        payload["diagnosis_timeline"] = diagnosis_timeline
    return payload


def cached_rule_ranges_payload(ranges: list[tuple[int, int]]) -> list[dict[str, int]]:
    return [{"start_sample": int(start), "end_sample": int(end)} for start, end in ranges]


def load_cached_rule_context(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    graph_relative_path: str | None,
    graph_root: Path,
    delineation_strategy: str | None,
) -> tuple[list[dict[str, int]], dict[str, Any]]:
    from reasoning.diagnosis_timeline import build_diagnosis_timeline, empty_diagnosis_timeline

    empty = empty_diagnosis_timeline(0)
    if not graph_relative_path:
        return [], empty
    try:
        loaded = load_agent_signal(signal_id, signal_root, uploaded_root)
        _kind, source_path = resolve_signal_path(signal_id, signal_root, uploaded_root)
        source_mtime = float(source_path.stat().st_mtime)
        n_samples = recording_sample_count(loaded.signal)
        _, selected_strategy = get_delineator(delineation_strategy)
        graph_path = validate_graph_path(graph_relative_path, graph_root)
        graph_mtime = float(graph_path.stat().st_mtime)
    except DelineatorRefusal:
        raise
    except Exception:
        return [], empty
    stamp = append_only_cache_kwargs(source_path, int(loaded.sampling_rate))
    delineation = get_cache(
        loaded.signal_id,
        selected_strategy,
        source_mtime=source_mtime,
        n_samples=n_samples,
        source_for=source_for,
        **stamp,
    )
    owner_id, subject = rule_patient(
        loaded.signal_id,
        graph_relative_path,
        signal_root,
        uploaded_root,
    )
    entry = get_rule_cache(
        loaded.signal_id,
        graph_relative_path,
        graph_mtime,
        delineation,
        selected_strategy,
        scripts_hash=scripts_hash_for_graph(graph_path),
        patient_id=owner_id,
        patient_values_key=patient_values_key(subject),
        append_only=bool(stamp["append_only"]),
    )
    reasoning_agent, _default_strategy = reasoning_cache_identity()
    reasoning_strategy = selected_strategy
    reasoning = get_reasoning_cache(
        loaded.signal_id,
        graph_relative_path,
        graph_mtime,
        delineation,
        reasoning_strategy,
        reasoning_agent,
    )
    timeline = build_diagnosis_timeline(
        n_samples=n_samples,
        delineation=delineation,
        rule_store=entry.store,
        reasoning=reasoning,
    )
    if not entry.store.snapshots:
        return [], timeline
    return cached_rule_ranges_payload(entry.store.covered_ranges), timeline


def load_cached_rule_ranges(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    graph_relative_path: str | None,
    graph_root: Path,
    delineation_strategy: str | None,
) -> list[dict[str, int]]:
    ranges, _timeline = load_cached_rule_context(
        signal_id,
        signal_root,
        uploaded_root,
        graph_relative_path,
        graph_root,
        delineation_strategy,
    )
    return ranges


def _normalize_signal_shape(
    signal: np.ndarray,
    expected_channels: int | None = None,
) -> np.ndarray:
    return normalize_signal_shape(signal, expected_channels)


def _npy_sample_count(path: Path) -> int | None:
    return npy_sample_count(path)


def _signal_file_duration(npy: Path, labels: Path) -> tuple[int | None, float | None]:
    n_samples = _npy_sample_count(npy)
    if not n_samples:
        return None, None
    try:
        sampling_rate, _channels = load_signal_metadata(labels)
    except Exception:
        return n_samples, None
    if sampling_rate <= 0:
        return n_samples, None
    return n_samples, float(n_samples) / float(sampling_rate)


def list_signals(signal_root: Path, uploaded_root: Path) -> dict[str, Any]:
    from ecgpipeline.paths import DATASETS_ROOT

    tree = list_signal_tree(signal_root, uploaded_root, datasets_root=DATASETS_ROOT)
    cached_ids = delineation_cached_signal_ids() | rule_cached_signal_ids()
    for item in tree["signals"]:
        record = find_record(item["signal_id"], signal_root, uploaded_root)
        n_samples, duration = _signal_file_duration(record.npy_path, record.json_path)
        item["n_samples"] = n_samples
        item["duration_seconds"] = duration
        item["has_cache"] = item["signal_id"] in cached_ids
    for root in tree.get("roots") or []:
        for dataset in root.get("datasets") or []:
            for record in dataset.get("records") or []:
                signal_id = record.get("signal_id")
                record["has_cache"] = bool(signal_id) and signal_id in cached_ids
    identities = identities_for_signals(signal_root, uploaded_root)
    for item in tree["signals"]:
        patient_id, patient_name = identities.get(item["signal_id"], ("", ""))
        item["patient_id"] = patient_id
        item["patient_name"] = patient_name
    return tree


def _load_signal_from_path(path: Path) -> tuple[np.ndarray, int, list[str]]:
    """Load ``.npy`` + companion JSON or pickle metadata and normalize to 12 leads."""
    return load_npy_recording(path)


def clear_patient_rule_cache(
    signal_id: str,
    graph_relative_path: str,
    patient_id: str,
    signal_root: Path,
    uploaded_root: Path,
    graph_root: Path,
) -> dict[str, int]:
    """Drop stored ECG-rule snapshots for one patient, knowledge base, and signal."""
    from app.graph_service import validate_graph_path

    find_record(signal_id, signal_root, uploaded_root)
    validate_graph_path(graph_relative_path, graph_root)
    if not str(patient_id or "").strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="patient_id is required")
    return {
        "deleted_rules": delete_rule_cache(signal_id, graph_relative_path, patient_id),
    }


def reset_signal_caches(signal_id: str, signal_root: Path, uploaded_root: Path) -> dict[str, int]:
    find_record(signal_id, signal_root, uploaded_root)
    from app.analysis_job import drop_job

    drop_job(signal_id)
    return {
        "deleted_delineation": delete_delineation_files(signal_id),
        "deleted_rules": delete_rule_files(signal_id),
        "deleted_reasoning": delete_reasoning_files(signal_id),
    }


def upload_signal(
    filename: str,
    raw_bytes: bytes,
    uploaded_root: Path,
    dataset: str,
    metadata_filename: str | None = None,
    metadata_bytes: bytes | None = None,
    context_filename: str | None = None,
    context_bytes: bytes | None = None,
) -> dict[str, Any]:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing upload filename",
        )

    base_name = Path(filename).name
    suffix = Path(base_name).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .npy uploads are supported",
        )

    if metadata_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Companion .json metadata is required (same stem as the .npy, "
                "with keys 'fs' and 'channels')"
            ),
        )

    try:
        meta = json.loads(metadata_bytes.decode("utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("metadata must be a JSON object")
        sampling_rate, channel_names = recording_from_mapping(meta, metadata_filename or "metadata.json")
        parse_signal_labels(meta)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Uploaded metadata is not a valid signal .json: {exc}",
        ) from exc

    try:
        import numpy as np

        parsed = np.load(BytesIO(raw_bytes), allow_pickle=False)
        normalized = _normalize_signal_shape(
            parsed,
            expected_channels=len(channel_names),
        )
        ensure_12_leads(normalized, channel_names)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Uploaded file is not a valid ECG .npy matrix: {exc}",
        ) from exc

    dataset_name = sanitize_dataset_name(dataset)
    stem = Path(base_name).stem
    folder = recording_dir(uploaded_root, dataset_name, stem)
    folder.mkdir(parents=True, exist_ok=True)
    target = catalog_npy_path(uploaded_root, dataset_name, stem)
    metadata_target = catalog_json_path(uploaded_root, dataset_name, stem)
    target.write_bytes(raw_bytes)
    from app.patients import write_recording_label_and_context

    write_recording_label_and_context(
        metadata_target,
        catalog_context_path(uploaded_root, dataset_name, stem),
        catalog_context_original_path(uploaded_root, dataset_name, stem),
        meta,
        context_filename=context_filename,
        context_bytes=context_bytes,
    )

    signal_id = encode_signal_id("uploaded", dataset_name, stem)
    return {
        "signal_id": signal_id,
        "label": f"uploaded/{dataset_name}/{stem}",
        "relative_path": f"uploaded/{dataset_name}/{stem}",
        "sampling_rate": sampling_rate,
        "lead_order": channel_names,
        "metadata_path": f"{dataset_name}/{stem}/{LABEL_FILENAME}",
    }


def _serialize_delineation_indices(raw: Any) -> list[int]:
    """Convert delineation index arrays to JSON-safe sample indices (drop NaN/inf)."""
    import numpy as np

    if raw is None:
        return []
    if isinstance(raw, (int, float, np.integer, np.floating)):
        value = float(raw)
        if not np.isfinite(value):
            return []
        return [int(round(value))]

    try:
        arr = np.asarray(raw, dtype=float).ravel()
    except (TypeError, ValueError):
        return []

    if arr.size == 0:
        return []

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return []
    return [int(round(value)) for value in finite.tolist()]


def _serialize_delineations(
    delineations: dict[str, dict[str, Any]],
    lead_names: list[str],
) -> dict[str, dict[str, list[int]]]:
    """Serialize delineator output keyed by lead → feature → sample indices."""
    serialized: dict[str, dict[str, list[int]]] = {}
    for lead in lead_names:
        lead_features = delineations.get(lead)
        if not isinstance(lead_features, dict):
            serialized[lead] = {}
            continue
        feature_payload: dict[str, list[int]] = {}
        for feature_name, values in lead_features.items():
            if feature_name in {"mean_RR"}:
                continue
            indices = _serialize_delineation_indices(values)
            if indices:
                feature_payload[str(feature_name)] = indices
        serialized[lead] = feature_payload
    return serialized


def delineate_signal_window(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    delineation_strategy: str | None = None,
    default_sampling_rate: int | None = None,
    window_start_sample: int | None = None,
    window_end_sample: int | None = None,
) -> dict[str, Any]:
    """Fill the delineation cache for a window and return features, without running rules."""
    import numpy as np

    try:
        delineator, selected_strategy = get_delineator(delineation_strategy)
    except (ValueError, NotImplementedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    loaded_signal = load_agent_signal(
        signal_id=signal_id,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        default_sampling_rate=default_sampling_rate,
    )
    full_channels = {lead: np.asarray(values) for lead, values in loaded_signal.signal.items()}
    n_samples = recording_sample_count(full_channels)
    fs = int(loaded_signal.sampling_rate)
    window_start, window_end = clamp_analysis_window(
        window_start_sample,
        window_end_sample,
        n_samples,
        fs,
    )
    window_meta = window_payload(window_start, window_end, n_samples, fs)

    source_mtime = 0.0
    source_path: Path | None = None
    try:
        _kind, source_path = resolve_signal_path(signal_id, signal_root, uploaded_root)
        source_mtime = float(source_path.stat().st_mtime)
    except Exception:
        source_mtime = 0.0
        source_path = None

    cache = get_cache(
        loaded_signal.signal_id,
        selected_strategy,
        source_mtime=source_mtime,
        n_samples=n_samples,
        source_for=source_for,
        **append_only_cache_kwargs(source_path, fs),
    )
    fill_delineation(
        cache=cache,
        delineator=delineator,
        selected_strategy=selected_strategy,
        loaded_signal=loaded_signal,
        full_channels=full_channels,
        start=window_start,
        end=window_end,
        n_samples=n_samples,
        fs=fs,
        source_path=source_path,
        signal_id=loaded_signal.signal_id,
    )

    window_beats = cache.select_window_beats(window_start, window_end)
    window_length = max(1, window_end - window_start)
    beat_ir = _beat_ir()
    delineation_ir = beat_ir.build_ir_from_heartbeat_records(
        window_beats,
        fs=fs,
        signal_length=window_length,
        lead_names=loaded_signal.lead_names,
    )
    used_strategy = str(getattr(cache, "used_strategy", "") or selected_strategy)
    return {
        "delineation_strategy": selected_strategy,
        "used_strategy": used_strategy,
        "delineation": beat_ir.flatten_delineation_ir(delineation_ir),
        "heartbeat_boundaries": _heartbeat_boundaries_from_ir(delineation_ir),
        "window": window_meta,
        "delineation_status": window_delineation_status(
            channels=full_channels,
            start=window_start,
            end=window_end,
            r_peaks=cache.window_r_peaks(window_start, window_end),
        ),
    }


def evaluation_stale_fields(kb_stale: bool) -> dict[str, bool]:
    """Evaluate flags. ``ontology_stale`` is the STA-215 wire alias for ``kb_stale``."""
    return {"kb_stale": kb_stale, "ontology_stale": kb_stale}


def _case_for_math_run_id(signal_id: str, graph_relative_path: str) -> dict[str, Any] | None:
    try:
        from app.case_session import case_for_signal

        found = case_for_signal(signal_id, graph_relative_path)
    except Exception:
        found = None
    return found if isinstance(found, dict) else None


def evaluate_signal_against_graph(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Single flight per (signal, KB): a second caller waits, then reuses the cached reasoning the first wrote."""
    graph_relative_path = kwargs.get("graph_relative_path", args[0] if args else "")
    signal_id = kwargs.get("signal_id", args[1] if len(args) > 1 else "")
    with key_lock(("evaluate", str(signal_id), run_key_from_graph_path(str(graph_relative_path)))):
        return _evaluate_signal_against_graph_unlocked(*args, **kwargs)


def _evaluate_signal_against_graph_unlocked(
    graph_relative_path: str,
    signal_id: str,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    delineation_strategy: str | None = None,
    default_sampling_rate: int | None = None,
    window_start_sample: int | None = None,
    window_end_sample: int | None = None,
    reasoning_agent: bool = False,
    apply_overlay: bool = True,
    patient_values: dict[str, Any] | None = None,
    accept_session: bool = False,
    patient_values_mode: str = "overlay",
    selected_delineation: dict[str, Any] | None = None,
    *,
    app_reasoning_cache: bool,
    persist_reasoning: bool = True,
) -> dict[str, Any]:
    """Evaluate rules for one window.

    ``app_reasoning_cache`` is required with no default: the app passes True and
    reads or writes the app reasoning cache; es2 passes False and gets math only
    (no cache read, no cache write). ``persist_reasoning=False`` (planning)
    also returns math only, with the cache untouched.
    """
    import numpy as np

    from reasoning.diagnosis_ranking import apply_math_ranking
    from reasoning.diagnosis_timeline import build_diagnosis_timeline, combine_slot_snapshots

    graph_path = validate_graph_path(graph_relative_path, graph_root)
    loaded_signal = load_signal(
        signal_id=signal_id,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        default_sampling_rate=default_sampling_rate,
    )

    full_channels = {lead: np.asarray(values) for lead, values in loaded_signal.signal.items()}
    n_samples = recording_sample_count(full_channels)
    fs = int(loaded_signal.sampling_rate)
    window_start, window_end = clamp_analysis_window(
        window_start_sample,
        window_end_sample,
        n_samples,
        fs,
    )
    window_meta = window_payload(window_start, window_end, n_samples, fs)
    print(
        f"[evaluate] analysis window {format_time_range(window_start, window_end, fs)} "
        f"of {n_samples / max(1, fs):.3f} s recording",
        flush=True,
    )
    slot_indexes, union_start, union_end = overlapped_slot_bounds(
        window_start, window_end, n_samples, fs
    )

    try:
        delineator, selected_strategy = get_delineator(delineation_strategy)
    except (ValueError, NotImplementedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    source_mtime = 0.0
    source_path: Path | None = None
    try:
        _kind, source_path = resolve_signal_path(signal_id, signal_root, uploaded_root)
        source_mtime = float(source_path.stat().st_mtime)
    except Exception:
        source_mtime = 0.0
        source_path = None

    from symptom_detection.delineation_selection import cache_from_selection, has_selection

    consumed_delineation_digest = None
    if has_selection(selected_delineation):
        consumed_delineation_digest = str((selected_delineation or {}).get("digest") or "")
        cache = cache_from_selection(selected_delineation or {})
        filled_gap = False
        window_beats = cache.select_window_beats(window_start, window_end)
    else:
        cache = get_cache(
            loaded_signal.signal_id,
            selected_strategy,
            source_mtime=source_mtime,
            n_samples=n_samples,
            source_for=source_for,
            **append_only_cache_kwargs(source_path, fs),
        )
        filled_gap = fill_delineation(
            cache=cache,
            delineator=delineator,
            selected_strategy=selected_strategy,
            loaded_signal=loaded_signal,
            full_channels=full_channels,
            start=union_start,
            end=union_end,
            n_samples=n_samples,
            fs=fs,
            source_path=source_path,
            signal_id=loaded_signal.signal_id,
        )
        window_beats = cache.select_window_beats(window_start, window_end)

    visible_payload: Signal = {
        "sampling_rate": fs,
        "channels": slice_channels(full_channels, window_start, window_end),
    }
    visible_for_clean: Signal = {
        "sampling_rate": fs,
        "channels": {lead: values.copy() for lead, values in visible_payload["channels"].items()},
    }
    if hasattr(delineator, "_clean_signal"):
        cleaned_signal = delineator._clean_signal(visible_for_clean)
    else:
        cleaned_signal = visible_for_clean
    cleaned_signals = {
        lead: np.asarray(values)
        for lead, values in cleaned_signal["channels"].items()
    }
    window_length = max(1, window_end - window_start)
    beat_ir = _beat_ir()
    delineation_ir = beat_ir.build_ir_from_heartbeat_records(
        window_beats,
        fs=fs,
        signal_length=window_length,
        lead_names=loaded_signal.lead_names,
    )

    graph_mtime = 0.0
    try:
        graph_mtime = float(graph_path.stat().st_mtime)
    except OSError:
        graph_mtime = 0.0
    owner_id, subject = rule_patient(
        loaded_signal.signal_id,
        graph_relative_path,
        signal_root,
        uploaded_root,
        patient_values,
        patient_values_mode=patient_values_mode,
    )
    patient_quote_lookup = cached_patient_quote_lookup(
        graph_relative_path,
        owner_id,
        loaded_signal.signal_id,
    )
    values_key = patient_values_key(subject)
    scripts_hash = scripts_hash_for_graph(graph_path)
    kb_stale = False
    if stored_stamp_differs(
        loaded_signal.signal_id,
        graph_relative_path,
        owner_id,
        graph_mtime,
        scripts_hash,
    ):
        if accept_session:
            delete_rule_cache(loaded_signal.signal_id, graph_relative_path, owner_id)
        else:
            kb_stale = True
    rule_stamp = append_only_cache_kwargs(source_path, fs)
    rule_entry = get_rule_cache(
        loaded_signal.signal_id,
        graph_relative_path,
        graph_mtime,
        cache,
        selected_strategy,
        scripts_hash=scripts_hash,
        patient_id=owner_id,
        patient_values_key=values_key,
        append_only=bool(rule_stamp["append_only"]),
    )
    if not rule_entry.persist:
        if accept_session:
            delete_rule_cache(loaded_signal.signal_id, graph_relative_path, owner_id)
            rule_entry = get_rule_cache(
                loaded_signal.signal_id,
                graph_relative_path,
                graph_mtime,
                cache,
                selected_strategy,
                scripts_hash=scripts_hash,
                patient_id=owner_id,
                patient_values_key=values_key,
                append_only=bool(rule_stamp["append_only"]),
            )
        else:
            kb_stale = True
    rule_store = rule_entry.store
    slot_snaps, stored_new_rules, slots_were_cached = materialize_slots(
        slot_indexes=slot_indexes,
        n_samples=n_samples,
        fs=fs,
        full_channels=full_channels,
        cache=cache,
        delineator=delineator,
        loaded_signal=loaded_signal,
        graph_path=graph_path,
        subject=subject,
        patient_quote_lookup=patient_quote_lookup,
        rule_store=rule_store,
        kb_stale=kb_stale,
    )
    combined = combine_slot_snapshots(
        slot_snaps,
        peak_start=window_start,
        peak_end=window_end,
        index_origin=window_start,
    )
    rules_payload = combined["rules"] if isinstance(combined.get("rules"), dict) else empty_rules()
    window_peaks = [int(peak) for peak in combined.get("r_peaks") or []]
    print(
        f"[evaluate_rules] {len(window_beats)} heartbeats in "
        f"{format_time_range(window_start, window_end, fs)} "
        f"across slots {slot_indexes}"
        f"{' (cached)' if slots_were_cached else ''}",
        flush=True,
    )

    if filled_gap:
        save_cache(loaded_signal.signal_id, selected_strategy, cache, source_for=source_for)
    if stored_new_rules:
        remembered = peaks_from_valid_snapshots(slot_snaps)
        rule_entry.delineation_path = str(
            delineation_disk_path(loaded_signal.signal_id, selected_strategy, source_for=source_for)
        )
        rule_entry.remember_peaks(remembered)
        rule_entry.source_mtime = source_mtime
        rule_entry.n_samples = n_samples
        save_rule_cache(
            loaded_signal.signal_id,
            run_key_from_graph_path(graph_relative_path),
            rule_entry,
        )

    heartbeat_boundaries = _heartbeat_boundaries_from_ir(delineation_ir)
    beats = beats_from_heartbeat_records(window_beats, fs)
    visualization = rules_payload.get("visualization", [])
    # Per-window evaluate matches the prerecorded path at 8518a33d: rank only
    # diagnoses that rules activated. Reasoning start still passes all names.
    diagnosis_ranking = apply_math_ranking(visualization, window_peaks)

    math_ranking = [dict(item) for item in diagnosis_ranking]
    applied = "math"
    reasoning_log: dict[str, Any] | None = None
    corrections_available = False
    corrections_unavailable_reason = REASON_BEFORE_REASONING
    if kb_stale:
        diagnosis_ranking = []
        math_ranking = []
        diagnosis_timeline = build_diagnosis_timeline(
            n_samples=n_samples,
            delineation=cache,
            rule_store=rule_store,
            ranking=[],
            reasoning=None,
        )
    elif not app_reasoning_cache:
        # es2: the app reasoning cache is neither read nor written.
        math_timeline = build_diagnosis_timeline(
            n_samples=n_samples,
            delineation=cache,
            rule_store=rule_store,
            ranking=math_ranking,
            reasoning=None,
        )
        diagnosis_ranking = math_ranking
        diagnosis_timeline = math_timeline
    else:
        math_timeline = build_diagnosis_timeline(
            n_samples=n_samples,
            delineation=cache,
            rule_store=rule_store,
            ranking=math_ranking,
            reasoning=None,
        )
        if not persist_reasoning:
            diagnosis_ranking = math_ranking
            diagnosis_timeline = math_timeline
        else:
            reasoning_agent, _default_strategy = reasoning_cache_identity()
            reasoning_entry = get_reasoning_cache(
                loaded_signal.signal_id,
                graph_relative_path,
                graph_mtime,
                cache,
                selected_strategy,
                reasoning_agent,
            )
            reasoning_entry.math_snapshot = snapshot_from_ranking(math_ranking)
            case = _case_for_math_run_id(loaded_signal.signal_id, graph_relative_path)
            write_math_values_snapshot(
                loaded_signal.signal_id,
                graph_relative_path,
                visualization=visualization,
                ranking=math_ranking,
                timeline=math_timeline,
                case=case,
                peaks=window_peaks,
                entry=reasoning_entry,
            )
            corrections_available, corrections_unavailable_reason = corrections_switch_state(reasoning_entry)
            applied_choice = str(getattr(reasoning_entry, "applied", "math") or "math")
            if snapshot_present(reasoning_entry.corrected_values):
                view = selected_corrections_view(
                    reasoning_entry,
                    applied=applied_choice if apply_overlay else "math",
                    math_visualization=visualization,
                    math_ranking=math_ranking,
                    math_timeline=math_timeline,
                )
                visualization = list(view["visualization"])
                diagnosis_ranking = list(view["ranking"])
                diagnosis_timeline = dict(view["timeline"])
                rules_payload = dict(rules_payload)
                rules_payload["visualization"] = visualization
                applied = str(view["applied"])
                corrections_available = bool(view["available"])
                corrections_unavailable_reason = str(view["reason"] or "")
            else:
                applied = "math"
                diagnosis_ranking = math_ranking
                diagnosis_timeline = math_timeline
            log = annotate_reasoning_log(
                reasoning_entry,
                corrections_available=corrections_available,
                reason=corrections_unavailable_reason,
            )
            reasoning_entry.log = log
            reasoning_log = log or None
            if (
                log
                or reasoning_entry.diagnoses
                or getattr(reasoning_entry, "rules", None)
                or snapshot_present(reasoning_entry.math_values)
                or snapshot_present(reasoning_entry.corrected_values)
            ):
                save_reasoning_cache(
                    loaded_signal.signal_id,
                    run_key_from_graph_path(graph_relative_path),
                    reasoning_entry,
                )

    signal_payload = serialize_signal_payload(
        loaded_signal,
        signal_data=cleaned_signals,
        delineation=beat_ir.flatten_delineation_ir(delineation_ir),
        heartbeat_boundaries=heartbeat_boundaries,
        window=window_meta,
        cached_ranges=cached_rule_ranges_payload(rule_store.covered_ranges),
        labels=shift_labels_to_window(loaded_signal.labels, window_start, window_end),
        diagnosis_timeline=diagnosis_timeline,
    )
    signal_payload["beats"] = beats
    payload = {
        "graph_path": graph_relative_path,
        "delineation_strategy": selected_strategy,
        "used_strategy": str(getattr(cache, "used_strategy", "") or selected_strategy),
        "signal": signal_payload,
        "rules": {
            "satisfied_rules": rules_payload.get("satisfied_rules", []),
            "triggered_symptoms": rules_payload.get("triggered_symptoms", []),
            "resulting_diagnoses": rules_payload.get("resulting_diagnoses", []),
            "visualization": visualization,
        },
        "diagnosis_ranking": diagnosis_ranking,
        "diagnosis_math_ranking": math_ranking,
        "diagnosis_applied": applied,
        "reasoning_log": reasoning_log,
        "corrections_available": bool(corrections_available),
        "corrections_unavailable_reason": corrections_unavailable_reason or None,
        "beats": beats,
        "heartbeat_count": len(window_beats),
        "rules_cached": slots_were_cached,
        "consumed_delineation_digest": consumed_delineation_digest,
        "consumed_patient_values": dict(subject),
        "patient_values_mode": patient_values_mode,
        "graph_mtime": float(rule_store.graph_mtime),
        "scripts_hash": str(rule_entry.scripts_hash or ""),
        **evaluation_stale_fields(kb_stale),
        "delineation_status": window_delineation_status(
            slot_snaps=slot_snaps,
            channels=full_channels,
            start=window_start,
            end=window_end,
            r_peaks=window_peaks,
        ),
    }
    from app.analysis_job import maybe_start_from_evaluate

    if persist_reasoning:
        maybe_start_from_evaluate(
            signal_id=loaded_signal.signal_id,
            graph_relative_path=graph_relative_path,
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            delineation_strategy=selected_strategy,
            patient_values=patient_values,
            window_start_sample=window_start,
            window_end_sample=window_end,
            default_sampling_rate=default_sampling_rate,
            kb_stale=kb_stale,
        )
    return payload


def _reasoning_probe_inputs(
    loaded_signal: LoadedSignal,
    cache: Any,
    window_start: int,
    window_end: int,
    fs: int,
    strategy: str | None,
) -> tuple[dict[str, Any], Any]:
    """Window signals and delineation IR for an inspect_missing probe.

    Cleaning matches rule evaluation so a probe sees the same ECG the rules used.
    """
    import numpy as np

    delineator, _selected = get_delineator(strategy)
    visible = slice_channels(loaded_signal.signal, window_start, window_end)
    channels = {lead: np.asarray(values).copy() for lead, values in visible.items()}
    payload: dict[str, Any] = {"sampling_rate": fs, "channels": channels}
    if hasattr(delineator, "_clean_signal"):
        cleaned_signal = delineator._clean_signal(payload)
        cleaned = {
            lead: np.asarray(values)
            for lead, values in cleaned_signal["channels"].items()
        }
    else:
        cleaned = channels
    window_beats = cache.select_window_beats(window_start, window_end)
    window_length = max(1, window_end - window_start)
    ir = _beat_ir().build_ir_from_heartbeat_records(
        window_beats,
        fs=fs,
        signal_length=window_length,
        lead_names=loaded_signal.lead_names,
    )
    return cleaned, ir


def annotate_reasoning_log(
    entry: Any,
    *,
    corrections_available: bool,
    reason: str | None,
) -> dict[str, Any]:
    """The log the viewer shows. ``current`` follows whether corrections still apply."""
    stored = getattr(entry, "log", None)
    log = dict(stored) if isinstance(stored, dict) else {}
    log["corrections_available"] = bool(corrections_available)
    log["corrections_unavailable_reason"] = reason or None
    log["current"] = bool(corrections_available)
    return log


def set_reasoning_applied(
    signal_id: str,
    graph_relative_path: str,
    signal_root: Path,
    uploaded_root: Path,
    graph_root: Path,
    applied: str,
    delineation_strategy: str | None = None,
) -> dict[str, Any]:
    if applied not in {"math", "reasoning"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="applied must be math or reasoning")
    graph_path = validate_graph_path(graph_relative_path, graph_root)
    loaded = load_agent_signal(signal_id, signal_root, uploaded_root)
    _, selected_strategy = get_delineator(delineation_strategy)
    n_samples = recording_sample_count(loaded.signal)
    source_mtime = float(loaded.npy_path.stat().st_mtime) if getattr(loaded, "npy_path", None) else 0.0
    source_path: Path | None = None
    try:
        _kind, source_path = resolve_signal_path(signal_id, signal_root, uploaded_root)
        source_mtime = float(source_path.stat().st_mtime)
    except Exception:
        source_path = None
    cache = get_cache(
        signal_id,
        selected_strategy,
        source_mtime=source_mtime,
        n_samples=n_samples,
        source_for=source_for,
        **append_only_cache_kwargs(source_path, int(loaded.sampling_rate)),
    )
    reasoning_agent, _default_strategy = reasoning_cache_identity()
    reasoning_strategy = selected_strategy
    entry = get_reasoning_cache(
        signal_id,
        graph_relative_path,
        float(graph_path.stat().st_mtime),
        cache,
        reasoning_strategy,
        reasoning_agent,
    )
    from app.values_snapshots import corrections_switch_state, refuse_reasoning_applied

    if applied == "reasoning":
        refused = refuse_reasoning_applied(entry)
        if refused:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=refused)
    entry.applied = applied
    if not isinstance(entry.log, dict):
        entry.log = {}
    entry.log["applied"] = applied
    available, reason = corrections_switch_state(entry)
    entry.log["corrections_available"] = bool(available)
    entry.log["corrections_unavailable_reason"] = reason or None
    save_reasoning_cache(signal_id, run_key_from_graph_path(graph_relative_path), entry)
    return {
        "applied": applied,
        "log": entry.log,
        "corrections_available": bool(available),
        "corrections_unavailable_reason": reason or None,
    }
