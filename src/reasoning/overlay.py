"""Infer the diagnosis overlay from the ledger (STA-119 / R8, design §2.12)."""

from __future__ import annotations

from typing import Any, Mapping

from symptom_detection.cache_input_versions import kb_dir
from app.reasoning_cache import (
    DiagnosisReasoning,
    ReasoningCacheEntry,
)
from app.reasoning_log import empty_log, snapshot_from_ranking
from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status
from reasoning.case_reads import candidate_ids, candidate_row, window_ordinals
from reasoning.preclose import STATUS_ABSENT, STATUS_PRESENT
from reasoning.refs import BEATS_ALL, expand_beat_spec, parse_beat_spec
from reasoning.run_state import EVIDENCE_ITEMS_KEY, LEDGER_ROWS_KEY, ReasoningRunState

ACTION_KEEP = "keep"
ACTION_ENABLE = "enable"
ACTION_DISABLE = "disable"
ACTION_RESTRICT = "restrict"
OVERLAY_ACTIONS = (ACTION_KEEP, ACTION_ENABLE, ACTION_DISABLE, ACTION_RESTRICT)


def _ledger_rows(ledger: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    payload = ledger if isinstance(ledger, Mapping) else {}
    rows = payload.get(LEDGER_ROWS_KEY) if isinstance(payload.get(LEDGER_ROWS_KEY), dict) else {}
    if not rows and isinstance(payload.get("rows"), dict):
        rows = payload.get("rows") or {}
    return {str(key): dict(value) for key, value in rows.items() if isinstance(value, dict)}


def _evidence_items(evidence: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    payload = evidence if isinstance(evidence, Mapping) else {}
    items = payload.get(EVIDENCE_ITEMS_KEY) if isinstance(payload.get(EVIDENCE_ITEMS_KEY), dict) else {}
    if not items and isinstance(payload.get("items"), dict):
        items = payload.get("items") or {}
    return {str(key): dict(value) for key, value in items.items() if isinstance(value, dict)}


def math_fired(case: Mapping[str, Any], diagnosis_id: str) -> bool:
    row = candidate_row(case if isinstance(case, dict) else None, diagnosis_id) or {}
    status = candidate_math_status(case if isinstance(case, Mapping) else {}, diagnosis_id).strip().lower()
    if status in {"present", "fired", "active"}:
        return True
    if status in {"absent", "not_fired", "inactive"}:
        return False
    if status == MATH_STATUS_PENDING:
        return False
    active = row.get("active_ordinals") or []
    try:
        return any(int(item) >= 0 for item in active)
    except (TypeError, ValueError):
        return bool(active)


def _beats_are_subset(beats: str, window: list[int]) -> bool:
    text = str(beats or "").strip() or BEATS_ALL
    if text.lower() == BEATS_ALL:
        return False
    if not window:
        return False
    canonical, err = parse_beat_spec(text)
    if err or canonical is None or canonical == BEATS_ALL:
        return False
    ordinals, expand_err = expand_beat_spec(canonical, window)
    if expand_err or ordinals is None:
        return False
    window_set = set(window)
    chosen = set(ordinals)
    if not chosen or chosen == window_set:
        return False
    return chosen.issubset(window_set)


def infer_overlay_action(
    *,
    status: str,
    math_is_fired: bool,
    beats: str = BEATS_ALL,
    window: list[int] | None = None,
) -> str:
    """present+fired=keep; present+not fired=enable; absent+fired=disable; subset=restrict."""
    status_text = str(status or "").strip().lower()
    beat_text = str(beats or BEATS_ALL).strip() or BEATS_ALL
    if status_text == STATUS_PRESENT and _beats_are_subset(beat_text, list(window or [])):
        if math_is_fired:
            return ACTION_RESTRICT
        return ACTION_ENABLE
    if status_text == STATUS_PRESENT:
        return ACTION_KEEP if math_is_fired else ACTION_ENABLE
    if status_text == STATUS_ABSENT:
        return ACTION_DISABLE if math_is_fired else ACTION_KEEP
    if status_text == MATH_STATUS_PENDING:
        return ACTION_KEEP
    return ACTION_KEEP


def _evidence_weight(row: Mapping[str, Any], items: Mapping[str, Mapping[str, Any]]) -> int:
    weight = 0
    for eid in row.get("evidence_ids") or []:
        item = items.get(str(eid))
        if not isinstance(item, Mapping) or item.get("retired"):
            continue
        direction = str(item.get("direction") or "")
        weight += 2 if direction == "supports" else 1
    return weight


def overlay_order(
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> list[str]:
    """Present diagnoses by evidence weight, then the rest in math/candidate order."""
    cand = candidate_ids(case if isinstance(case, dict) else None)
    rows = _ledger_rows(ledger)
    items = _evidence_items(evidence)
    present = [dx_id for dx_id in cand if str((rows.get(dx_id) or {}).get("status") or "") == STATUS_PRESENT]
    extra_present = [
        dx_id
        for dx_id in rows
        if dx_id not in present and str((rows.get(dx_id) or {}).get("status") or "") == STATUS_PRESENT
    ]
    present.extend(extra_present)
    index = {dx_id: offset for offset, dx_id in enumerate(cand)}
    present.sort(
        key=lambda dx_id: (
            -_evidence_weight(rows.get(dx_id) or {}, items),
            index.get(dx_id, len(index)),
            dx_id,
        )
    )
    rest = [dx_id for dx_id in cand if dx_id not in present]
    rest.extend(dx_id for dx_id in rows if dx_id not in present and dx_id not in rest)
    return present + rest


def _ordinal_to_peak(case: Mapping[str, Any]) -> dict[int, int]:
    beat_index = case.get("beat_index") if isinstance(case.get("beat_index"), dict) else {}
    raw = beat_index.get("peak_to_ordinal") if isinstance(beat_index, dict) else {}
    out: dict[int, int] = {}
    if isinstance(raw, dict):
        for peak, ordinal in raw.items():
            try:
                out[int(ordinal)] = int(peak)
            except (TypeError, ValueError):
                continue
    return out


def _peaks_for_ordinals(case: Mapping[str, Any], ordinals: list[int]) -> list[int]:
    mapping = _ordinal_to_peak(case)
    peaks: list[int] = []
    for ordinal in ordinals:
        peak = mapping.get(int(ordinal))
        if peak is None:
            continue
        if peak not in peaks:
            peaks.append(peak)
    return peaks


def _math_peaks(case: Mapping[str, Any], diagnosis_id: str) -> list[int]:
    row = candidate_row(case if isinstance(case, dict) else None, diagnosis_id) or {}
    ordinals: list[int] = []
    for item in row.get("active_ordinals") or []:
        try:
            ordinals.append(int(item))
        except (TypeError, ValueError):
            continue
    return _peaks_for_ordinals(case, ordinals)


def _row_peaks(case: Mapping[str, Any], beats: str) -> list[int]:
    window = window_ordinals(case if isinstance(case, dict) else None)
    text = str(beats or BEATS_ALL).strip() or BEATS_ALL
    if text.lower() == BEATS_ALL:
        return _peaks_for_ordinals(case, window)
    canonical, err = parse_beat_spec(text)
    if err or canonical is None:
        return _peaks_for_ordinals(case, window)
    ordinals, expand_err = expand_beat_spec(canonical, window)
    if expand_err or ordinals is None:
        return _peaks_for_ordinals(case, window)
    return _peaks_for_ordinals(case, ordinals)


def _motivations_for_row(
    row: Mapping[str, Any],
    items: Mapping[str, Mapping[str, Any]],
    *,
    action: str,
    peaks: list[int],
) -> list[dict[str, Any]]:
    motivations: list[dict[str, Any]] = []
    for eid in row.get("evidence_ids") or []:
        item = items.get(str(eid))
        if not isinstance(item, Mapping) or item.get("retired"):
            continue
        refs = [str(ref) for ref in (item.get("refs") or []) if str(ref).strip()]
        motivations.append(
            {
                "text": str(item.get("claim") or "").strip(),
                "citations": [{"kind": "ref", "id": ref} for ref in refs],
                "r_peaks": list(peaks),
                "evidence_id": str(eid),
                "direction": str(item.get("direction") or ""),
                "action": action,
            }
        )
    return motivations


def infer_overlay(
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``{order, diagnoses}`` with keep/enable/disable/restrict per candidate."""
    rows = _ledger_rows(ledger)
    items = _evidence_items(evidence)
    window = window_ordinals(case if isinstance(case, dict) else None)
    order = overlay_order(case, ledger, evidence)
    diagnoses: dict[str, Any] = {}
    for dx_id in order:
        row = rows.get(dx_id) or {}
        status = str(row.get("status") or "")
        beats = str(row.get("beats") or BEATS_ALL)
        fired = math_fired(case, dx_id)
        action = infer_overlay_action(
            status=status,
            math_is_fired=fired,
            beats=beats,
            window=window,
        )
        if action == ACTION_KEEP:
            peaks = _math_peaks(case, dx_id)
            if peaks:
                recording_active = None
            elif fired:
                recording_active = True
            else:
                recording_active = False if not window else None
        elif action == ACTION_ENABLE:
            peaks = _row_peaks(case, beats)
            recording_active = True if not peaks else None
        elif action == ACTION_DISABLE:
            peaks = []
            recording_active = False
        else:
            peaks = _row_peaks(case, beats)
            recording_active = None
        diagnoses[dx_id] = {
            "action": action,
            "status": status,
            "beats": beats,
            "active_r_peaks": list(peaks),
            "recording_active": recording_active,
            "motivations": _motivations_for_row(row, items, action=action, peaks=peaks),
        }
    return {"order": order, "diagnoses": diagnoses}


def _signal_id(case: Mapping[str, Any]) -> str:
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    return str(
        (recording or {}).get("signal_id")
        or case.get("signal_id")
        or ""
    ).strip()


def _graph_path(case: Mapping[str, Any]) -> str:
    graph = case.get("graph") if isinstance(case.get("graph"), dict) else {}
    return str(
        (graph or {}).get("path")
        or case.get("graph_path")
        or ""
    ).strip()


def _graph_mtime(case: Mapping[str, Any]) -> float:
    graph = case.get("graph") if isinstance(case.get("graph"), dict) else {}
    raw = (graph or {}).get("mtime_ns")
    try:
        if raw is not None:
            return float(raw) / 1_000_000_000.0
    except (TypeError, ValueError):
        pass
    try:
        return float(case.get("graph_mtime") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _window_peaks(case: Mapping[str, Any]) -> list[int]:
    mapping = _ordinal_to_peak(case)
    window = window_ordinals(case if isinstance(case, dict) else None)
    if mapping and window:
        return _peaks_for_ordinals(case, window)
    return sorted(mapping.values())


def overlay_to_cache_entry(
    overlay: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    agent_name: str,
    report_markdown: str = "",
    applied: str = "reasoning",
) -> ReasoningCacheEntry:
    diagnoses: dict[str, DiagnosisReasoning] = {}
    raw = overlay.get("diagnoses") if isinstance(overlay.get("diagnoses"), dict) else {}
    for name, item in raw.items():
        if not isinstance(item, dict):
            continue
        recording = item.get("recording_active")
        diagnoses[str(name)] = DiagnosisReasoning(
            active_r_peaks=[int(peak) for peak in (item.get("active_r_peaks") or [])],
            motivations=list(item.get("motivations") or []),
            action=str(item.get("action") or ACTION_KEEP),
            recording_active=recording if isinstance(recording, bool) else None,
        )
    order = [str(item) for item in (overlay.get("order") or [])]
    signal_id = _signal_id(case)
    graph_path = _graph_path(case)
    peaks = _window_peaks(case)
    ranking = [
        {
            "name": name,
            "active": bool(
                (raw.get(name) or {}).get("recording_active")
                if isinstance(raw.get(name), dict) and (raw.get(name) or {}).get("recording_active") is not None
                else (raw.get(name) or {}).get("active_r_peaks")
            ),
            "active_r_peaks": list((raw.get(name) or {}).get("active_r_peaks") or []),
        }
        for name in order
        if isinstance(raw.get(name), dict)
    ]
    log = empty_log(signal_id=signal_id, graph_path=graph_path, agent_name=agent_name)
    log["status"] = "committed"
    log["applied"] = applied
    log["overlay"] = snapshot_from_ranking(ranking)
    log["report"] = [{"type": "text", "markdown": report_markdown}] if report_markdown else []
    return ReasoningCacheEntry(
        order=order,
        diagnoses=diagnoses,
        rules={},
        covered_r_peaks=list(peaks),
        graph_mtime=_graph_mtime(case),
        applied=applied,
        log=log,
        graph_path=graph_path,
        signal_id=signal_id,
        agent_version=str(agent_name),
    )


def _merge_existing_entry(entry: ReasoningCacheEntry, existing: ReasoningCacheEntry | None) -> ReasoningCacheEntry:
    if existing is None:
        return entry
    if not entry.math_snapshot and existing.math_snapshot:
        entry.math_snapshot = dict(existing.math_snapshot)
    if not entry.math_values and existing.math_values:
        entry.math_values = dict(existing.math_values)
    if not entry.corrected_values and existing.corrected_values:
        entry.corrected_values = dict(existing.corrected_values)
    if not entry.sessions and existing.sessions:
        entry.sessions = list(existing.sessions)
    if not entry.covered_r_peaks and existing.covered_r_peaks:
        entry.covered_r_peaks = list(existing.covered_r_peaks)
    if existing.delineation_path and not entry.delineation_path:
        entry.delineation_path = existing.delineation_path
    if existing.graph_mtime and not entry.graph_mtime:
        entry.graph_mtime = existing.graph_mtime
    if existing.graph_path and not entry.graph_path:
        entry.graph_path = existing.graph_path
    if existing.signal_id and not entry.signal_id:
        entry.signal_id = existing.signal_id
    return entry


def _with_correction_entry_ids(
    state: ReasoningRunState,
    case: Mapping[str, Any],
    visualization: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    try:
        from reasoning.report_wiki import apply_correction_entry_ids
        from reasoning.rerun import bound_rerun_window
        from reasoning.run_overrides import load_overrides

        window = bound_rerun_window(state.run_dir)
        graph = window.graph if window is not None else None
        return apply_correction_entry_ids(
            visualization,
            load_overrides(state),
            case=case,
            graph=graph,
        )
    except Exception:
        return visualization


def _corrected_visualization(
    state: ReasoningRunState,
    case: Mapping[str, Any],
    base: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    from app.values_snapshots import visualization_from_case

    try:
        from reasoning.rerun import evaluate_overrides

        result = evaluate_overrides(state, persist=False)
        viz = list(result.visualization or []) if result is not None else []
        if result is not None and getattr(result, "reran", False) and viz:
            return viz
        if viz and any(isinstance(item, dict) and "triggered_symptoms" in item for item in viz):
            return viz
    except Exception:
        viz = []
    return visualization_from_case(case, base or viz)


def overlay_ranking(
    auto: list[dict[str, Any]],
    cache: ReasoningCacheEntry,
    window_peaks: list[int],
) -> list[dict[str, Any]]:
    """Apply stored diagnosis corrections onto the math ranking for this window."""
    window = set(int(p) for p in window_peaks)
    by_name = {item["name"]: dict(item) for item in auto}
    names = list(cache.order) if cache.order else [item["name"] for item in auto]
    for name in by_name:
        if name not in names:
            names.append(name)
    for name in cache.diagnoses:
        if name not in names:
            names.append(name)
    overlay: list[dict[str, Any]] = []
    for name in names:
        base = by_name.get(
            name,
            {
                "name": name,
                "active": False,
                "concurrent_support": 0,
                "index_fraction": 0.0,
                "citations": [],
            },
        )
        stored = cache.diagnoses.get(name)
        action = str(getattr(stored, "action", "") or "") if stored is not None else ""
        if stored is not None and action:
            modified = action != "keep"
        else:
            modified = bool(stored and stored.motivations)
        active_peaks = [p for p in (stored.active_r_peaks if stored else []) if p in window]
        if stored is not None:
            if stored.recording_active is not None:
                base["active"] = bool(stored.recording_active)
                base["active_r_peaks"] = []
            else:
                base["active"] = bool(active_peaks)
                base["active_r_peaks"] = active_peaks
            base["motivations"] = list(stored.motivations)
            base["source"] = "reasoning" if modified else "auto"
            base["modified"] = modified
            if action:
                base["action"] = action
        else:
            base["active_r_peaks"] = []
            base["source"] = "auto"
            base["modified"] = False
            base["motivations"] = []
        overlay.append(base)
    overlay.sort(
        key=lambda item: (
            0 if item.get("active") else 1,
            names.index(item["name"]) if item["name"] in names else 999,
        )
    )
    for index, item in enumerate(overlay):
        item["rank"] = index
    return overlay


def _corrected_ranking(
    overlay: Mapping[str, Any],
    entry: ReasoningCacheEntry,
    math_ranking: list[dict[str, Any]],
    window_peaks: list[int],
) -> list[dict[str, Any]]:
    ranking = overlay_ranking(math_ranking, entry, window_peaks)
    for item in ranking:
        if isinstance(item, dict):
            item["modified"] = False
    if ranking:
        return ranking
    order = [str(name) for name in (overlay.get("order") or [])]
    raw = overlay.get("diagnoses") if isinstance(overlay.get("diagnoses"), dict) else {}
    built: list[dict[str, Any]] = []
    for name in order:
        item = raw.get(name) if isinstance(raw.get(name), dict) else {}
        peaks = list(item.get("active_r_peaks") or [])
        recording = item.get("recording_active")
        active = bool(recording) if isinstance(recording, bool) else bool(peaks)
        built.append(
            {
                "name": name,
                "active": active,
                "active_r_peaks": [] if isinstance(recording, bool) else peaks,
                "modified": False,
                "source": "reasoning",
                "rank": len(built),
            }
        )
    return built


def _effective_cache(cache: Any, entries: list[Mapping[str, Any]]) -> Any:
    """The recorded cache with only the beats of the one effective beat list."""
    import copy

    from reasoning import effective_beats

    by_start = sorted(cache.beats, key=lambda beat: beat.boundary.start)
    effective = effective_beats.effective_beat_list(
        [(effective_beats.beat_peak(beat), beat) for beat in by_start],
        entries,
    )
    filtered = copy.copy(cache)
    filtered.beats = [item.payload for item in effective]
    return filtered


def _corrected_timeline(
    case: Mapping[str, Any],
    ranking: list[dict[str, Any]],
    entry: ReasoningCacheEntry,
    entries: list[Mapping[str, Any]],
) -> dict[str, Any]:
    from reasoning.diagnosis_timeline import build_diagnosis_timeline, empty_diagnosis_timeline

    n_samples = 0
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    try:
        n_samples = int((recording or {}).get("n_samples") or case.get("n_samples") or 0)
    except (TypeError, ValueError):
        n_samples = 0
    cache = None
    rule_store = None
    signal_id = _signal_id(case)
    graph_path = _graph_path(case)
    try:
        from symptom_detection.delineation_cache import NotRecorded, recorded_delineation, recorded_identity
        from symptom_detection.rule_cache import get_rule_cache

        identity = recorded_identity(case) if signal_id else NotRecorded()
        found = recorded_delineation(case) if signal_id else NotRecorded()
        if signal_id and not isinstance(identity, NotRecorded) and not isinstance(found, NotRecorded):
            cache = _effective_cache(found, entries)
            _recorded_signal, strategy, digest = identity
            rule_entry = get_rule_cache(
                signal_id,
                graph_path,
                _graph_mtime(case),
                cache,
                strategy,
                identity_digest=digest,
            )
            rule_store = getattr(rule_entry, "store", None)
            if not n_samples:
                n_samples = int(getattr(cache, "n_samples", 0) or 0)
    except Exception:
        cache = None
        rule_store = None
    try:
        return build_diagnosis_timeline(
            n_samples=n_samples,
            delineation=cache,
            rule_store=rule_store,
            ranking=ranking,
            reasoning=entry,
        )
    except Exception:
        return empty_diagnosis_timeline(n_samples)


def write_corrections_sidecar(
    state: ReasoningRunState,
    overlay: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    agent_name: str,
    report_markdown: str = "",
    applied: str = "reasoning",
) -> str | None:
    """Write the corrections snapshot the Math/Reasoning switch reads.

    A finished reasoning run stores corrected ranking, visualization, and
    timeline next to the math snapshot. ``POST /api/signals/reason/applied``
    selects which of those two views evaluate returns.
    """
    signal_id = _signal_id(case)
    graph_path = _graph_path(case)
    if not signal_id or not graph_path:
        return None
    agent = str(agent_name or "").strip()
    if not agent:
        raise ValueError("write_corrections_sidecar needs the run's agent")
    run_key = kb_dir(graph_path)
    # The run's own strategy, stamped on its scope at seed time.
    from app.reasoning_cache import current_reasoning_inputs, load_exact_entry, reasoning_cache_identity
    from reasoning.run_scope import load_run_scope

    strategy = str(load_run_scope(state).get("delineation_strategy") or "").strip()
    if not strategy:
        _agent, strategy = reasoning_cache_identity(agent, None)
    existing = load_exact_entry(signal_id, graph_path, agent_version=agent, strategy=strategy)
    entry = overlay_to_cache_entry(
        overlay,
        case=case,
        report_markdown=report_markdown,
        agent_name=agent,
        applied=applied,
    )
    entry.inputs = current_reasoning_inputs(signal_id, graph_path, agent_version=agent, strategy=strategy)
    entry = _merge_existing_entry(entry, existing)
    math_snap = entry.math_values if isinstance(entry.math_values, dict) else {}
    visualization = _corrected_visualization(
        state,
        case,
        list(math_snap.get("visualization") or []),
    )
    visualization = _with_correction_entry_ids(state, case, visualization)
    ranking = _corrected_ranking(
        overlay,
        entry,
        list(math_snap.get("ranking") or []),
        _window_peaks(case),
    )
    from reasoning.run_overrides import load_overrides

    timeline = _corrected_timeline(case, ranking, entry, list(load_overrides(state).get("entries") or []))
    math_run_id = str(math_snap.get("math_run_id") or "")
    if not math_run_id:
        from app.values_snapshots import math_run_id_for

        math_run_id = math_run_id_for(case)
    from app.values_snapshots import write_corrected_values_snapshot

    write_corrected_values_snapshot(
        signal_id,
        graph_path,
        visualization=visualization,
        ranking=ranking,
        timeline=timeline,
        math_run_id=math_run_id,
        entry=entry,
    )
    from app.reasoning_cache import sidecar_path_for

    return str(sidecar_path_for(signal_id, graph_path, run_key=run_key, agent_version=agent, strategy=strategy))
