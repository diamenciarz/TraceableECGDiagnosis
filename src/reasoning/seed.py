"""Build and pre-close the V5 case on run start (STA-129).

One function loads the window with the same helpers ``/api/signals/reason``
uses, writes ``case.json``, and pre-closes from the V5 package config.
Zero beats is valid input. Callers that already have a graph (the harness)
pass it in and skip the disk loaders.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import networkx as nx
from fastapi import HTTPException

from symptom_detection.delineation_cache import DELINEATION_OK_STATUS
from reasoning.diagnosis_ranking import expand_ranking_with_names, rank_diagnoses
from graph_building.paths import GRAPH_NAME
from reasoning.case_builder import build_case_store
from reasoning.case_id import assign_neutral_case_id, flag_on
from reasoning.case_reads import attach_case_reads
from reasoning import preclose
from ecgpipeline import step_records
from reasoning.run_state import CASE_STORE, ReasoningRunState

_SECONDS_RANGE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*(?:[-–—]|to|:)\s*"
    r"(-?\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*$",
    re.I,
)
_SAMPLES_RANGE = re.compile(
    r"^\s*(?:samples?:)?\s*(\d+)\s*[-–:]\s*(\d+)\s*$",
    re.I,
)
_TIME_UNIT = re.compile(r"(?i)\d\s*(?:s|sec|seconds)\b")


class MissingWindowInput(Exception):
    """A required window input could not be loaded. ``name`` is the input."""

    def __init__(self, name: str, detail: str | None = None) -> None:
        self.name = str(name or "input").strip() or "input"
        text = str(detail or "").strip() or f"Cannot load {self.name}."
        if self.name.lower() not in text.lower():
            text = f"{self.name}: {text}"
        super().__init__(text)


@dataclass
class WindowInputs:
    """Resolved inputs for ``build_case_store`` / ``attach_case_reads``."""

    graph: nx.DiGraph
    visualization: list[dict[str, Any]] = field(default_factory=list)
    beats: list[dict[str, Any]] = field(default_factory=list)
    ranking: list[dict[str, Any]] | None = None
    labels: dict[str, Any] | None = None
    documents: list[dict[str, Any]] | None = None
    node_history: Any = None
    signal_id: str = ""
    fs: int | None = None
    graph_path: str = ""
    graph_file: Path | None = None
    window_start_s: float | None = None
    window_end_s: float | None = None
    slot_range: str = ""
    delineation_status: str = ""
    delineation_stamp: dict[str, Any] = field(default_factory=dict)


def _http_detail(exc: BaseException) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return str(exc).strip() or exc.__class__.__name__


_SETTINGS: Any | None = None
_VALIDATE_GRAPH_PATH: Callable[..., Any] | None = None
_CACHED_PATIENT_QUOTE_LOOKUP: Callable[..., Any] | None = None
_UNRESOLVED_PATIENT_CONFLICTS: Callable[[str], list[dict[str, Any]]] | None = None


def bind_app_layer(
    *,
    settings: Any | None = None,
    validate_graph_path: Callable[..., Any] | None = None,
    cached_patient_quote_lookup: Callable[..., Any] | None = None,
    unresolved_patient_conflicts: Callable[[str], list[dict[str, Any]]] | None = None,
) -> None:
    """Bind app-layer helpers. Omit a name to leave its previous binding."""
    global _SETTINGS
    global _VALIDATE_GRAPH_PATH
    global _CACHED_PATIENT_QUOTE_LOOKUP
    global _UNRESOLVED_PATIENT_CONFLICTS
    if settings is not None:
        _SETTINGS = settings
    if validate_graph_path is not None:
        _VALIDATE_GRAPH_PATH = validate_graph_path
    if cached_patient_quote_lookup is not None:
        _CACHED_PATIENT_QUOTE_LOOKUP = cached_patient_quote_lookup
    if unresolved_patient_conflicts is not None:
        _UNRESOLVED_PATIENT_CONFLICTS = unresolved_patient_conflicts


def _require(resolver: Any, name: str) -> Any:
    if resolver is None:
        raise TypeError(f"{name} resolver is required")
    return resolver


def _settings():
    return _require(_SETTINGS, "settings")


def _bound_validate_graph_path() -> Callable[..., Any]:
    return _require(_VALIDATE_GRAPH_PATH, "validate_graph_path")


def _bound_cached_patient_quote_lookup() -> Callable[..., Any]:
    return _require(_CACHED_PATIENT_QUOTE_LOOKUP, "cached_patient_quote_lookup")


def unresolved_conflicts_for(owner_id: str) -> list[dict[str, Any]]:
    """Unresolved patient-value conflicts of one patient, or ``[]`` when none are bound."""
    lookup = _UNRESOLVED_PATIENT_CONFLICTS
    ident = str(owner_id or "").strip()
    if lookup is None or not ident:
        return []
    return list(lookup(ident) or [])


def parse_slot_range(slot_range: str, *, n_samples: int, fs: int) -> tuple[int, int]:
    """Map a viewer ``slot_range`` string onto the analysis-window sample span.

    A fresh Diagnosis Reasoning Start sends ``${windowStartSample}-${windowEndSample}``
    with no unit (samples). ``0-10s`` / ``0-10 seconds`` stays a time range.
    """
    from symptom_detection.analysis_window import clamp_analysis_window

    text = str(slot_range or "").strip()
    rate = int(fs) if fs else 1
    if not text or text.lower() in {"all", "*"}:
        return clamp_analysis_window(None, None, n_samples, rate)
    if _TIME_UNIT.search(text):
        match = _SECONDS_RANGE.match(text)
        if match:
            start = int(round(float(match.group(1)) * rate))
            end = int(round(float(match.group(2)) * rate))
            return clamp_analysis_window(start, end, n_samples, rate)
    match = _SAMPLES_RANGE.match(text)
    if match:
        return clamp_analysis_window(int(match.group(1)), int(match.group(2)), n_samples, rate)
    return clamp_analysis_window(None, None, n_samples, rate)


def resolve_graph_file(
    *,
    graph_path: str = "",
    graph_run_key: str = "",
    graph_root: Path | None = None,
) -> tuple[Path, str]:
    """Resolve ``graph_path`` or ``{graph_run_key}/Graph.graphml`` via ``validate_graph_path``."""
    relative = str(graph_path or "").strip().replace("\\", "/")
    if not relative:
        key = str(graph_run_key or "").strip().replace("\\", "/").strip("/")
        if key:
            relative = f"{key}/{GRAPH_NAME.as_posix()}"
    if not relative:
        raise MissingWindowInput("graph", "graph_path or graph_run_key is required")
    validate_graph_path = _bound_validate_graph_path()
    root = Path(graph_root) if graph_root is not None else _settings().graph_root_resolved
    try:
        resolved = validate_graph_path(relative, root)
    except HTTPException as exc:
        raise MissingWindowInput("graph", _http_detail(exc)) from exc
    return resolved, relative


def stored_graph_path(case: Mapping[str, Any] | None) -> str:
    """Relative or absolute graph path stored on the case (``graph.path`` or ``graph_path``)."""
    payload = case if isinstance(case, Mapping) else {}
    meta = payload.get("graph") if isinstance(payload.get("graph"), Mapping) else {}
    return str((meta or {}).get("path") or payload.get("graph_path") or "").strip()


def configured_graph_root(graph_root: Path | None = None) -> Path:
    """The bound settings graph root, else ``GRAPH_ROOT`` from ``ecgpipeline.paths``."""
    if graph_root is not None:
        return Path(graph_root)
    try:
        return Path(_settings().graph_root_resolved)
    except TypeError:
        from ecgpipeline.paths import GRAPH_ROOT

        return GRAPH_ROOT


def resolve_stored_graph_path(
    raw: str,
    *,
    graph_root: Path | None = None,
) -> Path:
    """Resolve a stored graph path against the configured graph root.

    Absolute paths that already exist are kept (tests write graphs outside the
    KB root). Relative paths go through ``resolve_graph_file`` when the app
    validator is bound, otherwise they are joined to the graph root.
    """
    text = str(raw or "").strip().replace("\\", "/")
    candidate = Path(text)
    if candidate.is_file():
        return candidate
    if candidate.is_absolute():
        return candidate
    root = configured_graph_root(graph_root)
    if _VALIDATE_GRAPH_PATH is not None:
        try:
            resolved, _relative = resolve_graph_file(graph_path=text, graph_root=root)
            return resolved
        except (MissingWindowInput, TypeError):
            pass
    return (root / text).resolve()


def load_graph_from_case(
    case: Mapping[str, Any] | None,
    *,
    graph_root: Path | None = None,
) -> tuple[nx.DiGraph | None, str | None]:
    """Load the case graph, resolving a relative path against the graph root."""
    raw = stored_graph_path(case)
    if not raw:
        return None, "GraphNotFound: no graph path on the case"
    path = resolve_stored_graph_path(raw, graph_root=graph_root)
    if not path.is_file():
        shown = path if Path(raw).is_absolute() else Path(raw)
        return None, f"GraphNotFound: missing graph file {shown}"
    try:
        from symptom_detection.AnomalyDetector import AnomalyDetector

        return AnomalyDetector.from_graphml(path).graph, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _load_graph(graph_file: Path) -> nx.DiGraph:
    from symptom_detection.AnomalyDetector import AnomalyDetector

    try:
        return AnomalyDetector.from_graphml(graph_file).graph
    except OSError as exc:
        raise MissingWindowInput("graph", f"Cannot read graph file ({exc})") from exc


def _ranking_for(graph: nx.DiGraph, visualization: list[dict[str, Any]]) -> list[dict[str, Any]]:
    diagnosis_ids = [
        str(node)
        for node, data in graph.nodes(data=True)
        if isinstance(data, dict) and data.get("type") == "Diagnosis"
    ]
    return expand_ranking_with_names(rank_diagnoses(visualization), diagnosis_ids)


def _node_history_for(graph_file: Path) -> Path | None:
    history = graph_file.parent / "node_history.json"
    return history if history.is_file() else None


def _load_recording_window(
    *,
    recording_id: str,
    graph_file: Path,
    graph_relative: str,
    slot_range: str,
    signal_root: Path,
    uploaded_root: Path,
    delineation_strategy: str | None = None,
    patient_values: dict[str, Any] | None = None,
    patient_values_mode: str = "overlay",
    documents_override: list[dict[str, Any]] | None = None,
    selected_delineation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Graph-adjacent window: beats, visualization, labels, documents, fs.

    Uses the delineation cache and the rule-cache snapshot for the window.
    Empty beats and an empty visualization are returned as-is; they are not errors.
    """
    from symptom_detection.analysis_window import window_payload
    from delineation.errors import DelineatorRefusal
    from symptom_detection.delineation_cache import get_cache, disk_path as delineation_disk_path
    from reasoning.diagnosis_timeline import combine_slot_snapshots
    from symptom_detection.rule_cache import (
        get_rule_cache,
        patient_values_key as make_patient_values_key,
        run_key_from_graph_path,
        save_rule_cache,
        stored_stamp_differs,
    )
    from symptom_detection.signal_eval import (
        append_only_cache_kwargs,
        beats_for_slot_peaks,
        fill_delineation,
        get_delineator,
        load_agent_signal,
        materialize_slots,
        overlapped_slot_bounds,
        peaks_from_valid_snapshots,
        agent_case_labels,
        recording_sample_count,
        resolve_signal_path,
        rule_patient,
        scripts_hash_for_graph,
        session_documents,
        window_delineation_status,
    )

    cached_patient_quote_lookup = _bound_cached_patient_quote_lookup()
    try:
        loaded_signal = load_agent_signal(recording_id, signal_root, uploaded_root)
    except HTTPException as exc:
        raise MissingWindowInput("recording", _http_detail(exc)) from exc

    import numpy as np

    fs = int(loaded_signal.sampling_rate)
    full_channels = {lead: np.asarray(values) for lead, values in loaded_signal.signal.items()}
    n_samples = recording_sample_count(full_channels)
    window_start, window_end = parse_slot_range(slot_range, n_samples=n_samples, fs=fs)
    slot_indexes, union_start, union_end = overlapped_slot_bounds(
        window_start, window_end, n_samples, fs
    )
    window_meta = window_payload(union_start, union_end, n_samples, fs)
    owner_id, subject = rule_patient(
        recording_id,
        graph_relative,
        signal_root,
        uploaded_root,
        patient_values,
        patient_values_mode=patient_values_mode,
    )
    if documents_override is not None:
        documents = list(documents_override)
    else:
        documents = session_documents(recording_id, signal_root, uploaded_root)
    labels = agent_case_labels(
        subject,
        recording_id,
        signal_root,
        uploaded_root,
        unresolved_conflicts=unresolved_conflicts_for(owner_id),
    )
    empty = {
        "visualization": [],
        "ranking": None,
        "beats": [],
        "labels": labels,
        "documents": documents,
        "fs": fs,
        "window_start_s": float(window_meta["start_seconds"]),
        "window_end_s": float(window_meta["end_seconds"]),
        "signal_id": loaded_signal.signal_id,
        "delineation_status": DELINEATION_OK_STATUS,
    }
    if n_samples <= 0 or not slot_indexes:
        return empty

    try:
        _kind, source_path = resolve_signal_path(recording_id, signal_root, uploaded_root)
        source_mtime = float(source_path.stat().st_mtime)
    except (HTTPException, OSError):
        source_path = None
        source_mtime = 0.0
    try:
        delineator, selected_strategy = get_delineator(delineation_strategy)
    except DelineatorRefusal:
        raise
    except (ValueError, NotImplementedError, HTTPException):
        return empty

    stamp = append_only_cache_kwargs(source_path, fs)
    chosen_delineation = selected_delineation if isinstance(selected_delineation, Mapping) else None
    from symptom_detection.delineation_selection import cache_from_selection, has_selection

    if has_selection(chosen_delineation):
        cache = cache_from_selection(chosen_delineation or {})
    else:
        cache = get_cache(
            loaded_signal.signal_id,
            selected_strategy,
            source_mtime=source_mtime,
            n_samples=n_samples,
            **stamp,
        )
    scripts_hash = scripts_hash_for_graph(graph_file)
    graph_mtime = float(graph_file.stat().st_mtime)
    if stored_stamp_differs(
        loaded_signal.signal_id,
        graph_relative,
        owner_id,
        graph_mtime,
        scripts_hash,
    ):
        raise MissingWindowInput(
            "graph",
            "Accept this knowledge base again before running Diagnosis Reasoning.",
        )
    rule_entry = get_rule_cache(
        loaded_signal.signal_id,
        graph_relative,
        graph_mtime,
        cache,
        selected_strategy,
        scripts_hash=scripts_hash,
        patient_id=owner_id,
        patient_values_key=make_patient_values_key(subject),
        append_only=bool(stamp.get("append_only")),
    )
    if not rule_entry.persist:
        raise MissingWindowInput(
            "graph",
            "Accept this knowledge base again before running Diagnosis Reasoning.",
        )
    selection_given = has_selection(chosen_delineation) or bool(chosen_delineation and chosen_delineation.get("digest"))
    # Hit: the window was already delineated (a selection, or nothing left uncovered); miss: this seed delineated it.
    delineation_cache_hit = True if selection_given else not cache.uncovered(union_start, union_end)
    if not selection_given:
        fill_delineation(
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
    slot_snaps, stored_new, _slots_cached = materialize_slots(
        slot_indexes=slot_indexes,
        n_samples=n_samples,
        fs=fs,
        full_channels=full_channels,
        cache=cache,
        delineator=delineator,
        loaded_signal=loaded_signal,
        graph_path=graph_file,
        subject=subject,
        patient_quote_lookup=cached_patient_quote_lookup(
            graph_relative,
            owner_id,
            loaded_signal.signal_id,
        ),
        rule_store=rule_entry.store,
        kb_stale=False,
    )
    if stored_new:
        remembered = peaks_from_valid_snapshots(slot_snaps)
        rule_entry.delineation_path = str(
            delineation_disk_path(loaded_signal.signal_id, selected_strategy)
        )
        rule_entry.remember_peaks(remembered)
        rule_entry.source_mtime = source_mtime
        rule_entry.n_samples = n_samples
        save_rule_cache(
            loaded_signal.signal_id,
            run_key_from_graph_path(graph_relative),
            rule_entry,
        )
    combined = combine_slot_snapshots(slot_snaps, index_origin=union_start)
    rules_payload = combined.get("rules") if isinstance(combined.get("rules"), dict) else {}
    visualization = list(rules_payload.get("visualization") or [])
    window_peaks = [int(peak) for peak in (combined.get("r_peaks") or [])]
    beats = beats_for_slot_peaks(window_peaks, fs)
    return {
        "visualization": visualization,
        "ranking": None,
        "beats": beats,
        "labels": labels,
        "documents": documents,
        "fs": fs,
        "window_start_s": float(window_meta["start_seconds"]),
        "window_end_s": float(window_meta["end_seconds"]),
        "signal_id": loaded_signal.signal_id,
        "delineation_stamp": {
            **_stamp_for_cache(
                cache,
                loaded_signal.signal_id,
                selected_strategy,
                from_selection=has_selection(chosen_delineation),
            ),
            "cache_hit": delineation_cache_hit,
        },
        "delineation_status": _selection_or_window_status(
            chosen_delineation,
            slot_snaps=slot_snaps,
            channels=full_channels,
            start=union_start,
            end=union_end,
            r_peaks=window_peaks,
        ),
    }


def _stamp_for_cache(
    cache: Any, signal_id: str, strategy: str, *, from_selection: bool = False
) -> dict[str, Any]:
    """The full delineation stamp of the cache this seed read: signal, strategy, identity digest.

    A cache built from a selected artifact must carry the artifact's identity digest:
    there is no key from an empty digest on the evaluation path.
    """
    from reasoning.run_scope import delineation_stamp_from_cache
    from symptom_detection.delineation_cache import cache_key, is_unknown_identity

    digest = str(getattr(cache, "identity_digest", "") or "")
    if from_selection and (not digest.strip() or is_unknown_identity(digest)):
        raise ValueError(
            f"selected delineation for {signal_id} has no identity digest "
            "(output.delineator_identity.digest); refusing to key the delineation with ''"
        )
    key = ""
    if not is_unknown_identity(digest):
        try:
            key = cache_key(signal_id, strategy, identity_digest=digest)[0]
        except (OSError, ValueError, KeyError, TypeError):
            key = ""
    return delineation_stamp_from_cache(
        cache, signal_id=signal_id, strategy=strategy, delineation_key=key
    )


def _selection_or_window_status(selection: Mapping[str, Any] | None, **kwargs: Any) -> str:
    """Prefer a selected ``no_qrs`` stamp over a window inferred from empty peaks."""
    from ecgpipeline.content_hash import NO_QRS_STATUS
    from symptom_detection.signal_eval import window_delineation_status

    if isinstance(selection, Mapping) and str(selection.get("delineation_status") or "") == NO_QRS_STATUS:
        return NO_QRS_STATUS
    return window_delineation_status(**kwargs)


def load_window_inputs(
    *,
    graph_path: str = "",
    graph_run_key: str = "",
    recording_id: str = "",
    slot_range: str = "",
    graph_root: Path | None = None,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    delineation_strategy: str | None = None,
    patient_values: dict[str, Any] | None = None,
    patient_values_mode: str = "overlay",
    documents_override: list[dict[str, Any]] | None = None,
    selected_delineation: Mapping[str, Any] | None = None,
) -> WindowInputs:
    """Load graph, visualization/ranking, beats, labels, documents, node history, fs."""
    graph_file, relative = resolve_graph_file(
        graph_path=graph_path,
        graph_run_key=graph_run_key,
        graph_root=graph_root,
    )
    graph = _load_graph(graph_file)
    node_history = _node_history_for(graph_file)
    signal_id = str(recording_id or "").strip()
    visualization: list[dict[str, Any]] = []
    ranking: list[dict[str, Any]] | None = None
    beats: list[dict[str, Any]] = []
    labels: dict[str, Any] | None = None
    documents: list[dict[str, Any]] | None = None
    fs: int | None = None
    window_start_s: float | None = None
    window_end_s: float | None = None
    delineation_status = DELINEATION_OK_STATUS
    delineation_stamp: dict[str, Any] = {}
    if signal_id:
        settings = _settings()
        loaded = _load_recording_window(
            recording_id=signal_id,
            graph_file=graph_file,
            graph_relative=relative,
            slot_range=slot_range,
            signal_root=signal_root if signal_root is not None else settings.signal_root_resolved,
            uploaded_root=(
                uploaded_root if uploaded_root is not None else settings.uploaded_signal_root_resolved
            ),
            delineation_strategy=delineation_strategy,
            patient_values=patient_values,
            patient_values_mode=patient_values_mode,
            documents_override=documents_override,
            selected_delineation=selected_delineation,
        )
        visualization = list(loaded.get("visualization") or [])
        ranking = loaded.get("ranking") if isinstance(loaded.get("ranking"), list) else None
        beats = list(loaded.get("beats") or [])
        labels = loaded.get("labels") if isinstance(loaded.get("labels"), dict) else None
        documents = loaded.get("documents") if isinstance(loaded.get("documents"), list) else None
        fs = loaded.get("fs") if loaded.get("fs") is not None else None
        window_start_s = loaded.get("window_start_s")
        window_end_s = loaded.get("window_end_s")
        signal_id = str(loaded.get("signal_id") or signal_id)
        delineation_status = str(loaded.get("delineation_status") or DELINEATION_OK_STATUS)
        delineation_stamp = dict(loaded.get("delineation_stamp") or {})
    if ranking is None:
        ranking = _ranking_for(graph, visualization)
    return WindowInputs(
        graph=graph,
        visualization=visualization,
        beats=beats,
        ranking=ranking,
        labels=labels,
        documents=documents,
        node_history=node_history,
        signal_id=signal_id,
        fs=fs if fs is None else int(fs),
        graph_path=relative,
        graph_file=graph_file,
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        slot_range=str(slot_range or "").strip() or "all",
        delineation_status=delineation_status,
        delineation_stamp=delineation_stamp,
    )


def _documents_override_for_seed(
    documents: list[dict[str, Any]] | None,
    mapping_bundle: Mapping[str, Any] | None,
    *,
    recording_id: str,
    signal_root: Path | None,
    uploaded_root: Path | None,
) -> list[dict[str, Any]] | None:
    """Documents passed into a reasoning seed.

    An explicit ``documents`` list is left unchanged. A mapping bundle that
    already has documents gets the rendered annotations document appended by
    the same rule as ``session_documents``. A bundle with no documents returns
    None so the seed loads session documents itself.
    """
    if documents is not None:
        return documents
    if not isinstance(mapping_bundle, Mapping):
        return None
    raw = mapping_bundle.get("documents")
    if not isinstance(raw, list) or not raw:
        return None
    settings = _settings()
    root = Path(signal_root) if signal_root is not None else Path(settings.signal_root_resolved)
    uploaded = Path(uploaded_root) if uploaded_root is not None else Path(settings.uploaded_signal_root_resolved)
    from symptom_detection.signal_eval import append_session_annotations

    return append_session_annotations(list(raw), str(recording_id or ""), root, uploaded)


def _stamp_run_scope(
    run_dir: Path,
    delineation_strategy: str | None,
    delineation_stamp: Mapping[str, Any] | None,
) -> None:
    """Record the delineation this run reasoned over on its scope.

    The report sidecar is saved under (agent, strategy), and every reader of the
    recorded delineation (report, long-signal tools, overlay) needs signal,
    strategy and identity digest. The seed holds the cache it read, so it writes
    the full stamp here. The stamp's strategy (the one the cache was read under) wins, then an explicit one, then one
    already on the scope, then the default.
    """
    from reasoning.run_scope import load_run_scope, save_run_scope
    from symptom_detection.delineation_runtime import resolve_strategy_name

    scope = load_run_scope(run_dir)
    stamp = dict(delineation_stamp or {})
    chosen = (
        str(stamp.get("delineation_strategy") or "").strip()
        or str(delineation_strategy or "").strip()
        or str(scope.get("delineation_strategy") or "").strip()
    )
    # An explicit name is what the run's delineation already resolved; keep it as given.
    scope["delineation_strategy"] = chosen or resolve_strategy_name(None)
    if stamp:
        scope["delineation_stamp"] = stamp
    save_run_scope(run_dir, scope)


def seed_reasoning_run(
    run_dir: Path,
    *,
    graph: nx.DiGraph | None = None,
    visualization: list[dict[str, Any]] | None = None,
    beats: list[dict[str, Any]] | None = None,
    ranking: list[dict[str, Any]] | None = None,
    labels: dict[str, Any] | None = None,
    documents: list[dict[str, Any]] | None = None,
    node_history: Any = None,
    signal_id: str = "",
    fs: int | None = None,
    graph_path: str = "",
    graph_run_key: str = "",
    recording_id: str = "",
    slot_range: str = "",
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    delineation_status: str | None = None,
    graph_root: Path | None = None,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    delineation_strategy: str | None = None,
    config: Mapping[str, Any] | None = None,
    agent_name: str = "V8",
    state: ReasoningRunState | None = None,
    persist: bool = True,
    patient_values: dict[str, Any] | None = None,
    patient_values_mode: str = "overlay",
    mapping_bundle: Mapping[str, Any] | None = None,
    selected_delineation: Mapping[str, Any] | None = None,
    delineation_stamp: Mapping[str, Any] | None = None,
) -> ReasoningRunState:
    """Load missing window inputs, write the case, attach reads, pre-close.

    ``beats=[]`` is valid: beat-dependent rows are not evaluable. Disk loaders
    run only when ``graph`` is omitted. Raises ``MissingWindowInput`` when a
    required input cannot be loaded.
    """
    if graph is None:
        loaded = load_window_inputs(
            graph_path=graph_path,
            graph_run_key=graph_run_key,
            recording_id=recording_id or signal_id,
            slot_range=slot_range,
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            delineation_strategy=delineation_strategy,
            patient_values=patient_values,
            patient_values_mode=patient_values_mode,
            documents_override=_documents_override_for_seed(
                documents,
                mapping_bundle,
                recording_id=recording_id or signal_id,
                signal_root=signal_root,
                uploaded_root=uploaded_root,
            ),
            selected_delineation=selected_delineation,
        )
        graph = loaded.graph
        if visualization is None:
            visualization = loaded.visualization
        if beats is None:
            beats = loaded.beats
        if ranking is None:
            ranking = loaded.ranking
        if labels is None:
            labels = loaded.labels
        if documents is None:
            documents = loaded.documents
        if node_history is None:
            node_history = loaded.node_history
        signal_id = signal_id or loaded.signal_id
        if fs is None:
            fs = loaded.fs
        graph_path = graph_path or loaded.graph_path
        if window_start_s is None:
            window_start_s = loaded.window_start_s
        if window_end_s is None:
            window_end_s = loaded.window_end_s
        slot_range = slot_range or loaded.slot_range
        if not delineation_status:
            delineation_status = loaded.delineation_status
        graph_file = loaded.graph_file
        if delineation_stamp is None:
            delineation_stamp = loaded.delineation_stamp
    else:
        graph_file = Path(graph_path) if graph_path else None

    from reasoning.preclose import resolve_preclose_config
    from reasoning.run_config import load_effective_config

    viz = list(visualization or [])
    window_beats: list[dict[str, Any]] = list(beats) if beats is not None else []
    cfg = load_effective_config(
        run_dir,
        agent_name,
        dict(config) if isinstance(config, Mapping) else None,
        initialize=True,
    )
    sid = str(signal_id or recording_id or "")
    case_id = assign_neutral_case_id(run_dir, sid) if flag_on(cfg) else ""
    stamp = dict(delineation_stamp or {})
    # STA-500: audit rows, not timers. The delineation ran upstream and the case build is the
    # only work here, so neither gets a ts_start/ts_end; the pipeline timeline lives in timings.jsonl.
    # The beats were produced before the case is built (item 5c stamps the origin);
    # this row records what the run was handed: the stamp's digest and hit/miss.
    step_records.write_record(run_dir, "delineation", "started", signal_id=sid)
    step_records.write_record(
        run_dir,
        "delineation",
        "finished",
        status="ok",
        signal_id=sid,
        n_beats=len(window_beats),
        strategy=stamp.get("delineation_strategy") or delineation_strategy,
        digest=(
            str(stamp.get("delineator_identity_digest") or "")
            if isinstance(selected_delineation, Mapping) and selected_delineation
            else stamp.get("delineator_identity_digest") or None
        ),
        delineation_key=stamp.get("delineation_key") or None,
        delineation_status=delineation_status,
        cache_hit=stamp.get("cache_hit"),
    )
    step_records.write_record(run_dir, "rules", "started", signal_id=sid)
    try:
        case = build_case_store(
            graph,
            visualization=viz,
            ranking=ranking,
            beats=window_beats,
            labels=labels,
            documents=documents,
            node_history=node_history,
            signal_id=sid,
            window_start_s=window_start_s,
            window_end_s=window_end_s,
            fs=fs,
            graph_path=graph_file,
            delineation_status=delineation_status,
            case_id=case_id,
        )
        case = attach_case_reads(
            case,
            graph,
            visualization=viz,
            ranking=ranking,
            beats=window_beats,
            labels=labels,
            documents=documents,
            node_history=node_history,
        )
    except BaseException as exc:
        step_records.write_record(run_dir, "rules", "error", signal_id=sid, error=f"{type(exc).__name__}: {exc}")
        raise
    if patient_values_mode == "exact":
        labels = dict(labels or {})
        labels["patient_values"] = dict(patient_values or {})
        case["labels"] = labels
        reads_now = case.setdefault("reads", {})
        if isinstance(reads_now, dict):
            reads_now["labels"] = labels
    if isinstance(selected_delineation, Mapping) and selected_delineation:
        from reasoning.signal_flags import bind_selected_delineation

        bind_selected_delineation(run_dir, selected_delineation)
        case["selected_delineation"] = {
            "digest": selected_delineation.get("digest"),
            "fs": selected_delineation.get("fs"),
            "lead_order": list(selected_delineation.get("lead_order") or []),
            "beat_count": selected_delineation.get("beat_count"),
            "strategy": selected_delineation.get("strategy"),
            # The consumed artifact's beats: the Measurements table reads these, not a cache.
            "beats": [dict(row) for row in selected_delineation.get("beats") or [] if isinstance(row, Mapping)],
        }
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    evaluated = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    step_records.write_record(
        run_dir,
        "rules",
        "finished",
        status="ok",
        signal_id=sid,
        rule_ids=sorted(str(key) for key in evaluated),
        n_rules=len(evaluated),
        reads="case.reads",
    )
    case["signal_id"] = str(signal_id or recording_id or case.get("signal_id") or "")
    if delineation_stamp:
        case["delineation_stamp"] = dict(delineation_stamp)
    case["graph_path"] = str(graph_path or case.get("graph_path") or "")
    case["slot_range"] = str(slot_range or case.get("slot_range") or "all")
    from reasoning.mapped_context import install_on_case, mapped_context_only

    if mapped_context_only(cfg):
        install_on_case(
            case,
            mapping_bundle if isinstance(mapping_bundle, Mapping) else None,
            config=cfg,
            graph=graph,
            signal_id=sid,
        )
    elif mapping_bundle:
        reads = case.setdefault("reads", {})
        if isinstance(reads, dict):
            reads["mapping"] = dict(mapping_bundle)
            bundle_docs = mapping_bundle.get("documents") if isinstance(mapping_bundle.get("documents"), list) else []
            if bundle_docs:
                frozen = reads.setdefault("documents", {})
                if isinstance(frozen, dict):
                    from ecgpipeline.source_ids import assign_document_ids, document_text
                    from reasoning.refs import SCHEME_DOC, format_ref

                    for item in assign_document_ids(bundle_docs):
                        ident = str(item.get("document_id") or "")
                        if not ident:
                            continue
                        frozen[ident] = {
                            "document_id": ident,
                            "name": str(item.get("name") or ident),
                            "ref": format_ref(SCHEME_DOC, ident),
                            "link": str(item.get("link") or ""),
                            "text": document_text(item),
                        }

    run_state = state or ReasoningRunState.load(run_dir)
    with run_state.write("seed_case") as tx:
        tx.replace(CASE_STORE, case)
    preclose.apply_preclose(
        run_state,
        graph=graph,
        visualization=viz,
        config=cfg,
        case=case,
    )
    if persist:
        run_state.persist(label="seed_case")
    _stamp_run_scope(run_dir, delineation_strategy, delineation_stamp)
    return run_state
