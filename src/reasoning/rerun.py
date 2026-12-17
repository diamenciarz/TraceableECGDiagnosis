"""Re-run ECG math after signal-check and tree-worker overrides.

Loads the window the same way ``seed._load_recording_window`` does, edits copies
of the beats, rebuilds the IR, seeds ``AnomalyDetector``'s ``_cache`` for
feature overrides, passes rule-result overrides into ``evaluate_rules``, and
calls ``build_rules_payload`` per slot without writing the delineation or rule
caches. The rebuilt case is refrozen in the run store.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import networkx as nx
import numpy as np

from symptom_detection.analysis_window import padded_range, slot_bounds, slot_index_for_sample
from reasoning import effective_beats
from reasoning.diagnosis_timeline import combine_slot_snapshots
from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads, case_reads, split_feature_id
from reasoning.refs import canonicalize_lead, expand_beat_spec
from reasoning.run_overrides import (
    BEATS_RECORDING,
    artifact_peak_samples,
    canonical_fiducial,
    effective_entries,
    feature_entries,
    fiducial_entries,
    load_overrides,
    mark_reran,
    rule_entries,
)
from reasoning.run_state import CASE_STORE, ReasoningRunState
from reasoning.seed import _ranking_for, parse_slot_range
from symptom_detection.beat_ir import HeartbeatRecord, build_ir_from_heartbeat_records
from symptom_detection.provenance import SymptomEvaluation

# Case keys a math rerun carries over from the case it replaces (set at run start, not by math).
MAPPED_CONTEXT_CASE_KEYS = ("mapped_context_only", "clinician", "item_routing")

_WINDOW_BY_RUN: dict[str, "RerunWindow"] = {}


@dataclass
class SlotWindow:
    """One analysis slot, fiducials local to the padded measure range."""

    slot_index: int
    start: int
    end: int
    measure_start: int
    measure_end: int
    owned_beats: list[HeartbeatRecord]
    cleaned: dict[str, Any]
    r_peaks_abs: list[int]


@dataclass
class RerunWindow:
    """Cleaned signal and slot-local beats for a math rerun."""

    graph: nx.DiGraph
    fs: int
    n_samples: int
    lead_names: list[str]
    slots: list[SlotWindow]
    signal_id: str = ""
    graph_path: Path | None = None
    graph_relative: str = ""
    subject: dict[str, Any] = field(default_factory=dict)
    labels: dict[str, Any] | None = None
    documents: list[dict[str, Any]] | None = None
    node_history: Any = None
    window_start_s: float | None = None
    window_end_s: float | None = None
    slot_range: str = "all"
    union_start: int = 0
    delineation_status: str = ""
    patient_quote_lookup: dict[str, str] | None = None


@dataclass
class RerunResult:
    case: dict[str, Any]
    visualization: list[dict[str, Any]]
    graph: nx.DiGraph
    reran: bool


def bind_rerun_window(run_dir: Path, window: RerunWindow) -> RerunWindow:
    _WINDOW_BY_RUN[_run_key(run_dir)] = window
    return window


def bound_rerun_window(run_dir: Path) -> RerunWindow | None:
    return _WINDOW_BY_RUN.get(_run_key(run_dir))


def copy_beat(beat: HeartbeatRecord) -> HeartbeatRecord:
    return beat.replace(
        leads={str(lead): dict(feats) for lead, feats in (beat.leads or {}).items()},
    )


def copy_beats(beats: list[HeartbeatRecord]) -> list[HeartbeatRecord]:
    return [copy_beat(beat) for beat in beats]


def window_sample_to_local(sample: int, measure_start: int) -> int:
    return int(sample) - int(measure_start)


def local_sample_to_window(sample: int, measure_start: int) -> int:
    return int(sample) + int(measure_start)


def load_rerun_window(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None = None,
    graph_root: Path | None = None,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    delineation_strategy: str | None = None,
) -> RerunWindow | None:
    """Load cleaned channels and slot-local beats. Prefers a bound test window."""
    bound = bound_rerun_window(state.run_dir)
    if bound is not None:
        return bound
    try:
        return _load_rerun_window_from_disk(
            state,
            graph=graph,
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            delineation_strategy=delineation_strategy,
        )
    except TypeError as exc:
        # Seed/app resolvers are injected at app import. Tools still work from
        # the case payload when that layer is not bound (fixture-only tests).
        if "resolver is required" in str(exc):
            return None
        raise


def apply_fiducial_overrides(
    slots: list[SlotWindow],
    entries: list[Mapping[str, Any]],
    *,
    window_beats: list[dict[str, Any]],
    fs: int,
) -> list[SlotWindow]:
    """Return slot copies with fiducials moved (last write wins).

    An entry names its beat by the R-peak sample when it has one (``move_fiducial``
    writes it), so a later ``beat_artifact`` flag cannot move it onto the wrong
    beat. An entry whose peak was flagged as artifact is ignored.
    """
    copied = [
        SlotWindow(
            slot_index=slot.slot_index,
            start=slot.start,
            end=slot.end,
            measure_start=slot.measure_start,
            measure_end=slot.measure_end,
            owned_beats=copy_beats(slot.owned_beats),
            cleaned=slot.cleaned,
            r_peaks_abs=list(slot.r_peaks_abs),
        )
        for slot in slots
    ]
    by_ordinal = _beats_by_ordinal(window_beats)
    excluded = artifact_peak_samples(entries)
    for entry in fiducial_entries({"entries": list(entries)}):
        lead = canonicalize_lead(str(entry.get("lead") or ""))
        fiducial = canonical_fiducial(entry.get("fiducial"))
        if not lead or not fiducial:
            continue
        try:
            new_sample = int(entry.get("new"))
        except (TypeError, ValueError):
            continue
        if entry.get("r_peak_sample") is not None:
            try:
                peak = int(entry.get("r_peak_sample"))
            except (TypeError, ValueError):
                continue
            if peak in excluded:
                continue
            slot, beat = _slot_beat_for_peak(copied, peak)
        else:
            try:
                ordinal = int(entry.get("beat"))
            except (TypeError, ValueError):
                continue
            slot, beat = _slot_beat_for_ordinal(copied, by_ordinal, ordinal, fs, entries)
        if slot is None or beat is None:
            continue
        local = window_sample_to_local(new_sample, slot.measure_start)
        measure_len = max(0, slot.measure_end - slot.measure_start)
        if local < 0 or (measure_len and local >= measure_len):
            continue
        feats = beat.leads.setdefault(lead, {})
        feats[fiducial] = local
    return copied


def _slot_beat_for_peak(
    slots: list[SlotWindow],
    peak: int,
) -> tuple[SlotWindow | None, HeartbeatRecord | None]:
    for slot in slots:
        for beat in slot.owned_beats:
            local_peak = effective_beats.beat_peak(beat)
            if local_peak is not None and local_sample_to_window(local_peak, slot.measure_start) == int(peak):
                return slot, beat
    return None, None


def effective_slot(slot: SlotWindow, entries: list[Mapping[str, Any]]) -> SlotWindow:
    """The slot without beats flagged as artifact. Beat ids restart at 0 like ``select_owned_beats``."""
    items = []
    for beat in slot.owned_beats:
        local_peak = effective_beats.beat_peak(beat)
        peak = None if local_peak is None else local_sample_to_window(local_peak, slot.measure_start)
        items.append((peak, beat))
    kept = effective_beats.effective_beat_list(items, entries)
    peaks = effective_beats.effective_beat_list([(int(p), None) for p in slot.r_peaks_abs], entries)
    return SlotWindow(
        slot_index=slot.slot_index,
        start=slot.start,
        end=slot.end,
        measure_start=slot.measure_start,
        measure_end=slot.measure_end,
        owned_beats=[item.payload.replace(beat_id=item.ordinal) for item in kept],
        cleaned=slot.cleaned,
        r_peaks_abs=[int(item.peak) for item in peaks if item.peak is not None],
    )


def feature_override_cache(
    graph: nx.DiGraph,
    entries: list[Mapping[str, Any]],
    *,
    ir: Any,
    window_beats: list[dict[str, Any]],
    slot: SlotWindow,
    fs: int,
    ecg_signals: dict[str, Any],
    subject: dict[str, Any] | None,
) -> dict[str, SymptomEvaluation]:
    """Seed ``_evaluate_symptom`` so overridden nodes skip the signal path."""
    from symptom_detection.AnomalyDetector import AnomalyDetector

    cache: dict[str, SymptomEvaluation] = {}
    detector = AnomalyDetector(graph, script_root=None)
    by_ordinal = _beats_by_ordinal(window_beats)
    for entry in feature_entries({"entries": list(entries)}):
        node_id = resolve_feature_node(
            graph,
            str(entry.get("feature") or ""),
            str(entry.get("lead") or ""),
        )
        if not node_id or node_id not in graph:
            continue
        try:
            value = float(entry.get("new"))
        except (TypeError, ValueError):
            continue
        ordinals = _entry_ordinals(entry, window_beats)
        local_ids = _local_beat_ids(slot, by_ordinal, ordinals, fs, entries)
        if not local_ids and str(entry.get("beats") or "all").strip().lower() != "all":
            continue
        evaluation = _seeded_evaluation(
            detector,
            node_id,
            value=value,
            ir=ir,
            local_ids=local_ids,
            ecg_signals=ecg_signals,
            fs=fs,
            subject=subject,
            override_all=str(entry.get("beats") or "all").strip().lower() in {"", "all"},
        )
        if evaluation is not None:
            cache[node_id] = evaluation
    return cache


def evaluate_overrides(
    state: ReasoningRunState,
    overrides: Mapping[str, Any] | None = None,
    *,
    window: RerunWindow | None = None,
    graph: nx.DiGraph | None = None,
    persist: bool = True,
) -> RerunResult:
    """Apply fiducial, feature, and rule overrides. Persist only when asked."""
    payload = dict(overrides) if overrides is not None else load_overrides(state)
    entries = effective_entries(payload.get("entries") or [])
    loaded = window or load_rerun_window(state, graph=graph)
    if loaded is None:
        case = dict(state.read().payload(CASE_STORE))
        return RerunResult(case=case, visualization=_case_visualization(case), graph=graph or nx.DiGraph(), reran=False)
    if not entries and persist:
        case = dict(state.read().payload(CASE_STORE))
        return RerunResult(
            case=case,
            visualization=_case_visualization(case),
            graph=loaded.graph,
            reran=False,
        )

    previous = dict(state.read().payload(CASE_STORE))
    kept_values = _frozen_patient_values(previous)
    if kept_values:
        # STA-491: the rules read the run's own patient values, not the disk subject.
        loaded = dataclasses.replace(loaded, subject={**dict(loaded.subject or {}), **kept_values})
    window_beats = _window_beats_from_slots(loaded.slots, loaded.fs, entries)
    edited_slots = apply_fiducial_overrides(
        loaded.slots,
        entries,
        window_beats=window_beats,
        fs=loaded.fs,
    )
    snaps = [
        _evaluate_slot(
            loaded,
            slot,
            entries=entries,
            window_beats=window_beats,
        )
        for slot in edited_slots
    ]
    combined = combine_slot_snapshots(snaps, index_origin=loaded.union_start)
    rules_payload = combined.get("rules") if isinstance(combined.get("rules"), dict) else {}
    visualization = list(rules_payload.get("visualization") or [])
    peaks = [
        int(item.peak)
        for item in effective_beats.effective_beat_list(
            [(int(peak), None) for peak in (combined.get("r_peaks") or [])],
            entries,
        )
        if item.peak is not None
    ]
    from symptom_detection.signal_eval import beats_for_slot_peaks

    beats = beats_for_slot_peaks(peaks, loaded.fs)
    ranking = _ranking_for(loaded.graph, visualization)
    labels = loaded.labels if loaded.labels is not None else _labels_from_case(previous)
    labels = _keep_run_patient_values(labels, previous)
    documents = loaded.documents if loaded.documents is not None else _documents_from_case(previous)
    previous_recording = previous.get("recording") if isinstance(previous.get("recording"), dict) else {}
    case = build_case_store(
        loaded.graph,
        visualization=visualization,
        ranking=ranking,
        beats=beats,
        labels=labels,
        documents=documents,
        node_history=loaded.node_history,
        signal_id=loaded.signal_id or str(previous_recording.get("signal_id") or ""),
        window_start_s=loaded.window_start_s,
        window_end_s=loaded.window_end_s,
        fs=loaded.fs,
        graph_path=loaded.graph_path,
        delineation_status=loaded.delineation_status or (previous.get("evaluability") or {}).get("delineation_status"),
        case_id=str(previous_recording.get("case_id") or ""),
    )
    case = attach_case_reads(
        case,
        loaded.graph,
        visualization=visualization,
        ranking=ranking,
        beats=beats,
        labels=labels,
        documents=documents,
        node_history=loaded.node_history,
    )
    if isinstance(previous.get("labels"), dict) and labels is not None:
        # Same shape seed leaves for an exact-values run: the labels the tools read.
        case["labels"] = labels
        if isinstance(case.get("reads"), dict):
            case["reads"]["labels"] = labels
    previous_reads = previous.get("reads") if isinstance(previous.get("reads"), dict) else {}
    if isinstance(previous_reads.get("mapping"), dict) and isinstance(case.get("reads"), dict):
        # STA-487: the mapped bundle the run froze at start is not on disk; the rebuild keeps it.
        case["reads"].setdefault("mapping", previous_reads["mapping"])
    for key in ("selected_delineation", "delineation_stamp"):
        # The rebuilt case keeps naming the delineation artifact the run consumed.
        if key in previous and key not in case:
            case[key] = previous[key]
    for key in MAPPED_CONTEXT_CASE_KEYS:
        # The mapped-context flags, clinician answers and note routing come from the run's
        # start, not from the math. Dropping them made a later live update see every tree's
        # routed items as changed and reopen all trees.
        if key in previous and key not in case:
            case[key] = previous[key]
    case["signal_id"] = loaded.signal_id or str(previous.get("signal_id") or "")
    case["graph_path"] = loaded.graph_relative or str(previous.get("graph_path") or "")
    case["slot_range"] = loaded.slot_range or str(previous.get("slot_range") or "all")
    if persist:
        with state.write("rerun_math") as tx:
            tx.replace(CASE_STORE, case)
        mark_reran(state)
    return RerunResult(case=case, visualization=visualization, graph=loaded.graph, reran=True)


def rerun_math(
    state: ReasoningRunState,
    overrides: Mapping[str, Any] | None = None,
    *,
    window: RerunWindow | None = None,
    graph: nx.DiGraph | None = None,
) -> RerunResult:
    """Apply fiducial, feature, and rule overrides, then refreeze the case."""
    return evaluate_overrides(state, overrides, window=window, graph=graph, persist=True)


def resolve_feature_node(graph: nx.DiGraph, feature: str, lead: str = "") -> str | None:
    wanted = str(feature or "").strip()
    if not wanted:
        return None
    lead_c = canonicalize_lead(lead) if str(lead or "").strip() else None
    if wanted in graph.nodes:
        data = graph.nodes[wanted]
        if not lead_c:
            return wanted
        info_lead = _node_lead(wanted, data if isinstance(data, dict) else {})
        if not info_lead or canonicalize_lead(info_lead) == lead_c:
            return wanted
    lower = wanted.lower()
    matches: list[str] = []
    for node, data in graph.nodes(data=True):
        if not isinstance(data, dict) or data.get("type") != "ECG":
            continue
        stem, parsed_lead = split_feature_id(str(node))
        info = _ecg_feature_info(data)
        name = str(info.get("name") or stem or node)
        node_lead = canonicalize_lead(str(info.get("lead") or parsed_lead or ""))
        aliases = {str(node).lower(), stem.lower(), name.lower(), name.lower().replace(" ", "_")}
        if lower not in aliases and not str(node).lower().startswith(lower):
            continue
        if lead_c and node_lead and node_lead != lead_c:
            continue
        matches.append(str(node))
    if lead_c:
        exact = [
            node
            for node in matches
            if f"lead_{lead_c}".lower() in node.lower() or node.lower().endswith(f"_{lead_c.lower()}")
        ]
        if exact:
            return exact[0]
    if len(matches) == 1:
        return matches[0]
    return matches[0] if matches else None


def _run_key(run_dir: Path) -> str:
    return str(Path(run_dir).resolve())


def _load_rerun_window_from_disk(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None,
    graph_root: Path | None,
    signal_root: Path | None,
    uploaded_root: Path | None,
    delineation_strategy: str | None,
) -> RerunWindow | None:
    from symptom_detection.analysis_window import window_payload as _window_payload
    from delineation.errors import DelineatorRefusal
    from symptom_detection.delineation_cache import get_cache
    from symptom_detection.signal_eval import (
        agent_case_labels,
        append_only_cache_kwargs,
        clean_channels,
        get_delineator,
        load_agent_signal,
        overlapped_slot_bounds,
        recording_sample_count,
        resolve_signal_path,
        rule_patient,
        session_documents,
        slice_channels,
        window_delineation_status,
    )
    from fastapi import HTTPException
    from reasoning.seed import (
        _bound_cached_patient_quote_lookup,
        _load_graph,
        _node_history_for,
        _settings,
        resolve_graph_file,
        unresolved_conflicts_for,
    )

    case = state.read().payload(CASE_STORE)
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    signal_id = str(case.get("signal_id") or recording.get("signal_id") or "").strip()
    graph_relative = str(case.get("graph_path") or "").strip()
    slot_range = str(case.get("slot_range") or "all")
    if not signal_id:
        return None
    cached_patient_quote_lookup = _bound_cached_patient_quote_lookup()
    settings = _settings()
    try:
        graph_file, relative = resolve_graph_file(
            graph_path=graph_relative,
            graph_root=graph_root if graph_root is not None else settings.graph_root_resolved,
        )
    except Exception:
        if graph is None:
            return None
        graph_file = Path(graph_relative) if graph_relative else None
        relative = graph_relative
    loaded_graph = graph
    if loaded_graph is None and graph_file is not None:
        try:
            loaded_graph = _load_graph(graph_file)
        except Exception:
            return None
    if loaded_graph is None:
        return None
    try:
        loaded_signal = load_agent_signal(
            signal_id,
            signal_root if signal_root is not None else settings.signal_root_resolved,
            uploaded_root if uploaded_root is not None else settings.uploaded_signal_root_resolved,
        )
    except HTTPException:
        return None
    full_channels = {lead: np.asarray(values) for lead, values in loaded_signal.signal.items()}
    fs = int(loaded_signal.sampling_rate)
    n_samples = recording_sample_count(full_channels)
    window_start, window_end = parse_slot_range(slot_range, n_samples=n_samples, fs=fs)
    slot_indexes, union_start, union_end = overlapped_slot_bounds(
        window_start, window_end, n_samples, fs
    )
    meta = _window_payload(union_start, union_end, n_samples, fs)
    owner_id, subject = rule_patient(
        signal_id,
        relative,
        signal_root if signal_root is not None else settings.signal_root_resolved,
        uploaded_root if uploaded_root is not None else settings.uploaded_signal_root_resolved,
    )
    labels = agent_case_labels(
        subject,
        signal_id,
        signal_root if signal_root is not None else settings.signal_root_resolved,
        uploaded_root if uploaded_root is not None else settings.uploaded_signal_root_resolved,
        unresolved_conflicts=unresolved_conflicts_for(owner_id),
    )
    documents = session_documents(
        signal_id,
        signal_root if signal_root is not None else settings.signal_root_resolved,
        uploaded_root if uploaded_root is not None else settings.uploaded_signal_root_resolved,
    )
    try:
        _kind, source_path = resolve_signal_path(
            signal_id,
            signal_root if signal_root is not None else settings.signal_root_resolved,
            uploaded_root if uploaded_root is not None else settings.uploaded_signal_root_resolved,
        )
        source_mtime = float(source_path.stat().st_mtime)
    except (HTTPException, OSError):
        source_path = None
        source_mtime = 0.0
    try:
        delineator, selected_strategy = get_delineator(delineation_strategy)
    except DelineatorRefusal:
        raise
    except (ValueError, NotImplementedError, HTTPException):
        return None
    stamp = append_only_cache_kwargs(source_path, fs)
    cache = get_cache(
        loaded_signal.signal_id,
        selected_strategy,
        source_mtime=source_mtime,
        n_samples=n_samples,
        **stamp,
    )
    slots: list[SlotWindow] = []
    for slot_index in slot_indexes:
        start, end = slot_bounds(slot_index, n_samples, fs)
        measure_start, measure_end = padded_range(start, end, n_samples, fs)
        owned = cache.select_owned_beats(start, end, measure_start, measure_end)
        cleaned = clean_channels(
            delineator,
            slice_channels(full_channels, measure_start, measure_end),
            fs,
        )
        slots.append(
            SlotWindow(
                slot_index=int(slot_index),
                start=int(start),
                end=int(end),
                measure_start=int(measure_start),
                measure_end=int(measure_end),
                owned_beats=list(owned),
                cleaned=cleaned,
                r_peaks_abs=[int(peak) for peak in cache.owned_r_peaks(start, end)],
            )
        )
    window_peaks = [int(peak) for slot in slots for peak in slot.r_peaks_abs]
    return RerunWindow(
        graph=loaded_graph,
        fs=fs,
        n_samples=n_samples,
        lead_names=list(loaded_signal.lead_names),
        slots=slots,
        signal_id=loaded_signal.signal_id,
        graph_path=graph_file,
        graph_relative=relative,
        subject=subject if isinstance(subject, dict) else {},
        labels=labels if isinstance(labels, dict) else None,
        documents=documents if isinstance(documents, list) else None,
        node_history=_node_history_for(graph_file) if graph_file is not None else None,
        window_start_s=float(meta["start_seconds"]),
        window_end_s=float(meta["end_seconds"]),
        slot_range=slot_range,
        union_start=int(union_start),
        delineation_status=window_delineation_status(
            channels=full_channels,
            start=union_start,
            end=union_end,
            r_peaks=window_peaks,
        ),
        patient_quote_lookup=cached_patient_quote_lookup(
            relative,
            owner_id,
            loaded_signal.signal_id,
        )
        if relative
        else None,
    )


def _evaluate_slot(
    window: RerunWindow,
    slot: SlotWindow,
    *,
    entries: list[Mapping[str, Any]],
    window_beats: list[dict[str, Any]],
) -> dict[str, Any]:
    from symptom_detection.rule_index_shift import shift_rule_indexes
    from symptom_detection.signal_eval import build_rules_payload, empty_rules

    slot = effective_slot(slot, entries)
    measure_len = max(0, slot.measure_end - slot.measure_start)
    if measure_len <= 0 or not slot.owned_beats:
        return {
            "rules": empty_rules(),
            "slot_index": slot.slot_index,
            "start_sample": slot.start,
            "end_sample": slot.end,
            "r_peaks": list(slot.r_peaks_abs),
        }
    ir = build_ir_from_heartbeat_records(
        slot.owned_beats,
        fs=window.fs,
        signal_length=measure_len,
        lead_names=window.lead_names,
    )
    cache = feature_override_cache(
        window.graph,
        list(entries),
        ir=ir,
        window_beats=window_beats,
        slot=slot,
        fs=window.fs,
        ecg_signals=slot.cleaned,
        subject=window.subject,
    )
    graph_path = window.graph_path or Path(".")
    payload = build_rules_payload(
        graph_path,
        slot.cleaned,
        window.fs,
        ir,
        window.subject,
        window.patient_quote_lookup,
        _cache=cache,
        graph=window.graph,
        rule_overrides=rule_overrides_for_slot(
            entries,
            slot=slot,
            window_beats=window_beats,
            fs=window.fs,
        ),
    )
    absolute = shift_rule_indexes(payload, slot.measure_start)
    return {
        "rules": absolute,
        "slot_index": slot.slot_index,
        "start_sample": slot.start,
        "end_sample": slot.end,
        "r_peaks": list(slot.r_peaks_abs),
    }


def _window_beats_from_slots(
    slots: list[SlotWindow],
    fs: int,
    entries: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    from symptom_detection.signal_eval import beats_for_slot_peaks

    items: list[tuple[int | None, Any]] = []
    seen: set[int] = set()
    for slot in slots:
        for peak in slot.r_peaks_abs:
            if int(peak) in seen:
                continue
            seen.add(int(peak))
            items.append((int(peak), None))
    effective = effective_beats.effective_beat_list(items, entries)
    return beats_for_slot_peaks([int(item.peak) for item in effective if item.peak is not None], fs)


def _beats_by_ordinal(window_beats: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for index, row in enumerate(window_beats):
        if not isinstance(row, dict):
            continue
        try:
            ordinal = int(row.get("ordinal") if row.get("ordinal") is not None else index)
        except (TypeError, ValueError):
            ordinal = index
        out[ordinal] = row
    return out


def _slot_beat_for_ordinal(
    slots: list[SlotWindow],
    by_ordinal: dict[int, dict[str, Any]],
    ordinal: int,
    fs: int,
    entries: list[Mapping[str, Any]],
) -> tuple[SlotWindow | None, HeartbeatRecord | None]:
    row = by_ordinal.get(int(ordinal))
    if row is None:
        return None, None
    try:
        peak = int(row.get("r_peak_sample"))
    except (TypeError, ValueError):
        return None, None
    slot_index = row.get("slot_index")
    if slot_index is None:
        slot_index = slot_index_for_sample(peak, fs)
    for slot in slots:
        if int(slot.slot_index) != int(slot_index):
            continue
        for beat in slot.owned_beats:
            local_peak = effective_beats.beat_peak(beat)
            if local_peak is None:
                continue
            if local_sample_to_window(local_peak, slot.measure_start) == peak:
                return slot, beat
        items = []
        for beat in slot.owned_beats:
            local_peak = effective_beats.beat_peak(beat)
            items.append(
                (None if local_peak is None else local_sample_to_window(local_peak, slot.measure_start), beat)
            )
        effective = effective_beats.effective_beat_list(items, entries)
        if 0 <= int(ordinal) < len(effective):
            return slot, effective[int(ordinal)].payload
        if effective:
            return slot, effective[0].payload
    return None, None


def rule_overrides_for_slot(
    entries: list[Mapping[str, Any]],
    *,
    slot: SlotWindow,
    window_beats: list[dict[str, Any]],
    fs: int,
) -> list[dict[str, Any]]:
    """Map run-layer rule overrides onto this slot's IR beat ids."""
    by_ordinal = _beats_by_ordinal(window_beats)
    out: list[dict[str, Any]] = []
    for entry in rule_entries({"entries": list(entries)}):
        rule = str(entry.get("rule") or "").strip()
        if not rule or "value" not in entry:
            continue
        beats = str(entry.get("beats") or "all").strip().lower()
        flag = bool(entry.get("value"))
        if beats in {"", "all", BEATS_RECORDING}:
            out.append({"rule": rule, "value": flag, "beat_ids": None})
            continue
        ordinals = _entry_ordinals(entry, window_beats)
        local_ids = _local_beat_ids(slot, by_ordinal, ordinals, fs, entries)
        out.append({"rule": rule, "value": flag, "beat_ids": local_ids})
    return out


def math_snapshot(case: Mapping[str, Any] | None) -> dict[str, Any]:
    """Rule and diagnosis values used to report before/after after a rerun."""
    from reasoning.case_builder import candidate_math_status
    from reasoning.case_reads import case_reads, candidate_ids

    payload = dict(case or {})
    reads = case_reads(payload)
    snap: dict[str, Any] = {}
    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    for name, row in rules.items():
        if not isinstance(row, dict):
            continue
        snap[str(name)] = {
            "satisfied": bool(row.get("satisfied")),
            "outputs": dict(row.get("outputs") or {}),
            "recording_output": row.get("recording_output"),
        }
        if row.get("unattributed_outputs"):
            snap[str(name)]["unattributed_outputs"] = list(row["unattributed_outputs"])
        if row.get("unattributed_inputs"):
            snap[str(name)]["unattributed_inputs"] = {
                str(feature): list(loose) for feature, loose in row["unattributed_inputs"].items()
            }
    for dx_id in candidate_ids(payload):
        row = None
        for item in payload.get("candidates") or []:
            if isinstance(item, dict) and str(item.get("id") or "") == dx_id:
                row = item
                break
        status = candidate_math_status(payload, dx_id)
        dx_snap: dict[str, Any] = {
            "math_status": status,
            "active_ordinals": list((row or {}).get("active_ordinals") or []),
        }
        if str(status or "").strip().lower() == "pending":
            from reasoning.case_builder import missing_patient_for_math

            missing = missing_patient_for_math(payload, dx_id)
            if missing:
                dx_snap["missing_patient"] = missing
        snap[str(dx_id)] = dx_snap
    features = reads.get("features") if isinstance(reads.get("features"), dict) else {}
    for name, row in features.items():
        if not isinstance(row, dict):
            continue
        node_id = str(row.get("id") or name).strip()
        if not node_id:
            continue
        values: dict[str, float] = {}
        raw_values = row.get("values") if isinstance(row.get("values"), dict) else {}
        for key, value in raw_values.items():
            try:
                values[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        snap[node_id] = {"values": values}
        if row.get("unattributed_values"):
            snap[node_id]["unattributed_values"] = list(row["unattributed_values"])
    return snap


def diff_math_nodes(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Nodes whose rule or diagnosis value changed."""
    changed: list[dict[str, Any]] = []
    names = sorted(set(before) | set(after))
    for name in names:
        left = before.get(name)
        right = after.get(name)
        if left == right:
            continue
        changed.append({"node": name, "before": left, "after": right})
    return changed


def _entry_ordinals(entry: Mapping[str, Any], window_beats: list[dict[str, Any]]) -> list[int]:
    peaks = entry.get("r_peaks")
    if isinstance(peaks, list) and peaks:
        # The entry named its beats by R peak, so a beat flagged as artifact after
        # it was written drops out instead of shifting the ordinals.
        wanted = {int(peak) for peak in peaks if isinstance(peak, (int, float))}
        return [
            int(row["ordinal"])
            for row in window_beats
            if isinstance(row, dict) and row.get("ordinal") is not None and row.get("r_peak_sample") in wanted
        ]
    window = []
    for index, row in enumerate(window_beats):
        try:
            window.append(int(row.get("ordinal") if row.get("ordinal") is not None else index))
        except (TypeError, ValueError):
            window.append(index)
    spec = entry.get("beats")
    if spec is None or str(spec).strip() == "":
        spec = "all"
    ordinals, err = expand_beat_spec(spec, window)
    if err or ordinals is None:
        return []
    return list(ordinals)


def _local_beat_ids(
    slot: SlotWindow,
    by_ordinal: dict[int, dict[str, Any]],
    ordinals: list[int],
    fs: int,
    entries: list[Mapping[str, Any]],
) -> list[int]:
    found: list[int] = []
    for ordinal in ordinals:
        _slot, beat = _slot_beat_for_ordinal([slot], by_ordinal, int(ordinal), fs, entries)
        if beat is not None:
            found.append(int(beat.beat_id))
    return found


def _seeded_evaluation(
    detector: Any,
    node_id: str,
    *,
    value: float,
    ir: Any,
    local_ids: list[int],
    ecg_signals: dict[str, Any],
    fs: int,
    subject: dict[str, Any] | None,
    override_all: bool,
) -> SymptomEvaluation | None:
    beat_ids = [int(beat.beat_id) for beat in (getattr(ir, "beats", None) or [])]
    if override_all or not local_ids:
        targets = set(beat_ids)
    else:
        targets = set(local_ids)
    if not beat_ids:
        array = np.asarray([value], dtype=float)
        return SymptomEvaluation(
            node_name=node_id,
            value=array,
            indexes=np.array([], dtype=int),
            trace={
                "node_name": node_id,
                "source": "override",
                "available": True,
                "value": array.tolist(),
                "beat_ids": [],
            },
            beat_ids=np.array([], dtype=int),
        )
    computed: SymptomEvaluation | None = None
    if not override_all:
        try:
            computed = detector._evaluate_symptom(
                node_id,
                ecg_signals,
                fs,
                ir,
                _cache={},
                subject=subject,
            )
        except Exception:
            computed = None
    values = np.full(len(beat_ids), value, dtype=float)
    if computed is not None and isinstance(computed.value, np.ndarray) and computed.value.size:
        existing = np.asarray(computed.value, dtype=float).ravel()
        for index, beat_id in enumerate(beat_ids):
            if beat_id in targets:
                continue
            if index < existing.size:
                values[index] = existing[index]
    ids = np.asarray(beat_ids, dtype=int)
    return SymptomEvaluation(
        node_name=node_id,
        value=values,
        indexes=np.array([], dtype=int),
        trace={
            "node_name": node_id,
            "source": "override",
            "available": True,
            "value": values.tolist(),
            "beat_ids": ids.tolist(),
        },
        beat_ids=ids,
    )


def _ecg_feature_info(data: Mapping[str, Any]) -> dict[str, Any]:
    raw = data.get("ecg_feature")
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip().startswith("{"):
        import ast

        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _node_lead(node_id: str, data: Mapping[str, Any]) -> str | None:
    info = _ecg_feature_info(data)
    lead = info.get("lead")
    if lead:
        return str(lead)
    _stem, parsed = split_feature_id(node_id)
    return parsed


def _case_visualization(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    reads = case_reads(dict(case))
    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    out: list[dict[str, Any]] = []
    for name, row in rules.items():
        if not isinstance(row, dict):
            continue
        out.append(
            {
                "rule_name": name,
                "formula": row.get("formula") or "",
                "satisfied": bool(row.get("satisfied")),
            }
        )
    return out


def _frozen_patient_values(case: Mapping[str, Any]) -> dict[str, Any]:
    """Patient values an exact-values run froze with its case (empty when it kept none)."""
    reads = case.get("reads") if isinstance(case.get("reads"), dict) else {}
    stored = case.get("labels") if isinstance(case.get("labels"), dict) else reads.get("labels")
    raw = stored.get("patient_values") if isinstance(stored, dict) else None
    return dict(raw) if isinstance(raw, dict) else {}


def _keep_run_patient_values(
    labels: dict[str, Any] | None,
    previous: Mapping[str, Any],
) -> dict[str, Any] | None:
    """STA-487: patient values frozen with the run survive the math rerun.

    An evaluation run hands its mapped values in memory; the disk subject the
    rerun re-reads does not have them. The run's own values win over the disk view.
    """
    reads = previous.get("reads") if isinstance(previous.get("reads"), dict) else {}
    stored = previous.get("labels") if isinstance(previous.get("labels"), dict) else reads.get("labels")
    raw = stored.get("patient_values") if isinstance(stored, dict) else None
    kept = dict(raw) if isinstance(raw, dict) else {}
    if not kept:
        return labels
    merged = dict(labels or {})
    merged["patient_values"] = {**dict(merged.get("patient_values") or {}), **kept}
    return merged


def _labels_from_case(case: Mapping[str, Any]) -> dict[str, Any] | None:
    """Test-only fallback: patient values read back from a stored case.

    The production rerun builds its labels with ``agent_case_labels``.
    """
    reads = case_reads(dict(case))
    patient = reads.get("patient") if isinstance(reads.get("patient"), dict) else {}
    values = patient.get("values") if isinstance(patient.get("values"), dict) else None
    if values:
        return {"patient_values": dict(values)}
    return None


def _documents_from_case(case: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    reads = case_reads(dict(case))
    docs = reads.get("documents")
    if isinstance(docs, dict):
        return [
            {"name": str(row.get("name") or key), "text": str(row.get("text") or row.get("body") or "")}
            for key, row in docs.items()
            if isinstance(row, dict)
        ]
    if isinstance(docs, list):
        return [dict(item) for item in docs if isinstance(item, dict)]
    return None
