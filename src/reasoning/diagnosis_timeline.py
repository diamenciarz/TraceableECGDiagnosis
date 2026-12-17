"""Compact per-heartbeat diagnosis grid across cached rule snapshots."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable

from symptom_detection.delineation_cache import SignalDelineationCache, beat_r_peak_sample
from ecgpipeline.beat_values import beat_values
from reasoning.diagnosis_ranking import rule_truthy_beats
from app.reasoning_cache import ReasoningCacheEntry
from symptom_detection.rule_cache import GraphRuleStore
from symptom_detection.rule_index_shift import shift_rule_indexes


def empty_diagnosis_timeline(n_samples: int = 0) -> dict[str, Any]:
    return {
        "n_samples": int(max(0, n_samples)),
        "diagnoses": [],
        "heartbeats": [],
        "values": {},
        "cached_ranges": [],
    }


def _snapshot_slot_index(key: object, snap: dict[str, Any]) -> int | None:
    raw = snap.get("slot_index")
    if raw is None:
        raw = key
    text = str(raw).strip()
    if not text or text[0] == "-" or not text.isdigit():
        return None
    return int(text)


def _snapshot_r_peaks(snap: dict[str, Any]) -> list[int]:
    raw = snap.get("r_peaks")
    if not isinstance(raw, list):
        return []
    peaks: list[int] = []
    for item in raw:
        try:
            peaks.append(int(item))
        except (TypeError, ValueError):
            continue
    return peaks


def _in_ranges(sample: int, ranges: Iterable[tuple[int, int]]) -> bool:
    value = int(sample)
    for start, end in ranges:
        if int(start) <= value < int(end):
            return True
    return False


def _map_truthy_peaks(rule: dict[str, Any], window_peaks: list[int]) -> set[int]:
    peak_set = set(int(peak) for peak in window_peaks)
    mapped: set[int] = set()
    for ordinal in rule_truthy_beats(rule):
        index = int(ordinal)
        if 0 <= index < len(window_peaks):
            mapped.add(int(window_peaks[index]))
        elif index in peak_set:
            mapped.add(index)
    return mapped


def _collect_math_active(rule_store: GraphRuleStore | None) -> tuple[dict[str, set[int]], list[str]]:
    active: dict[str, set[int]] = {}
    order: list[str] = []
    if rule_store is None:
        return active, order
    for _slot_index, window_peaks, visualization in iter_slot_snapshots(rule_store):
        for rule in visualization:
            if not isinstance(rule, dict):
                continue
            names = [str(name).strip() or "(no diagnosis)" for name in (rule.get("resulting_diagnoses") or [])]
            if not names:
                names = ["(no diagnosis)"]
            for name in names:
                if name not in active:
                    active[name] = set()
                    order.append(name)
            if rule.get("satisfied") is False:
                continue
            peaks = _map_truthy_peaks(rule, window_peaks)
            for name in names:
                active[name].update(peaks)
    return active, order


def _ordered_names(
    ranking: list[dict[str, Any]] | None,
    snapshot_order: list[str],
    reasoning: ReasoningCacheEntry | None,
    math_active: dict[str, set[int]],
) -> list[str]:
    names: list[str] = []

    def add(name: str) -> None:
        key = str(name).strip() or "(no diagnosis)"
        if key not in names:
            names.append(key)

    if ranking:
        for item in ranking:
            add(str(item.get("name") or ""))
    if reasoning:
        for name in reasoning.order:
            add(name)
        for name in reasoning.diagnoses:
            add(name)
    for name in snapshot_order:
        add(name)
    for name in math_active:
        add(name)
    return names


def _beat_is_cached(
    start: int,
    end: int,
    r_peak: int | None,
    covered: list[tuple[int, int]],
) -> bool:
    if r_peak is not None:
        return _in_ranges(r_peak, covered)
    mid = int(round((int(start) + int(end)) / 2))
    if _in_ranges(mid, covered):
        return True
    for range_start, range_end in covered:
        if int(start) < int(range_end) and int(end) > int(range_start):
            return True
    return False


def _value_for_peak(
    name: str,
    peak: int | None,
    cached: bool,
    math_active: dict[str, set[int]],
    reasoning: ReasoningCacheEntry | None,
) -> bool | None:
    if not cached:
        return None
    if peak is None:
        return False
    stored = reasoning.diagnoses.get(name) if reasoning else None
    covered = set(int(p) for p in reasoning.covered_r_peaks) if reasoning else set()
    if stored is not None and peak in covered:
        return peak in set(int(p) for p in stored.active_r_peaks)
    return peak in math_active.get(name, set())


def build_diagnosis_timeline(
    *,
    n_samples: int,
    delineation: SignalDelineationCache | None,
    rule_store: GraphRuleStore | None,
    ranking: list[dict[str, Any]] | None = None,
    reasoning: ReasoningCacheEntry | None = None,
) -> dict[str, Any]:
    covered = list(rule_store.covered_ranges) if rule_store else []
    math_active, snapshot_order = _collect_math_active(rule_store)
    usable_reasoning = reasoning if reasoning and (reasoning.diagnoses or reasoning.order) else None
    names = _ordered_names(ranking, snapshot_order, usable_reasoning, math_active)

    heartbeats: list[dict[str, Any]] = []
    if delineation is not None:
        for beat in delineation.beats:
            start = int(beat.boundary.start)
            end = int(beat.boundary.end)
            if end <= start:
                continue
            peak = beat_r_peak_sample(beat)
            heartbeats.append(
                {
                    "start_sample": start,
                    "end_sample": end,
                    "r_peak": int(peak) if peak is not None else None,
                }
            )
        heartbeats.sort(key=lambda item: (item["start_sample"], item["r_peak"] if item["r_peak"] is not None else 0))

    unique_names: list[str] = []
    seen_names: set[str] = set()
    for name in names:
        if name in seen_names:
            continue
        seen_names.add(name)
        unique_names.append(name)
    names = unique_names
    diagnoses = [{"name": name, "kind": "boolean"} for name in names]
    values: dict[str, list[bool | None]] = {name: [] for name in names}
    for beat in heartbeats:
        peak = beat["r_peak"]
        cached = _beat_is_cached(beat["start_sample"], beat["end_sample"], peak, covered)
        for name in names:
            values[name].append(_value_for_peak(name, peak, cached, math_active, usable_reasoning))

    return {
        "n_samples": int(max(0, n_samples)),
        "diagnoses": diagnoses,
        "heartbeats": heartbeats,
        "values": values,
        "cached_ranges": [{"start_sample": int(start), "end_sample": int(end)} for start, end in covered],
    }


def _beat_identity(beat: dict[str, Any]) -> tuple[int, int | None]:
    peak = beat.get("r_peak")
    return (int(beat.get("start_sample") or 0), int(peak) if peak is not None else None)


def timeline_delta(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    """Splice description of how ``current`` extends ``previous``.

    ``keep`` is the shared heartbeat prefix. Everything after that is replaced
    by ``heartbeats_added`` and ``values_added``, which also covers a tail beat
    that was re-delineated.
    """
    prev_beats = list((previous or {}).get("heartbeats") or [])
    cur_beats = list(current.get("heartbeats") or [])
    shared = 0
    while shared < len(prev_beats) and shared < len(cur_beats):
        if _beat_identity(prev_beats[shared]) != _beat_identity(cur_beats[shared]):
            break
        shared += 1
    names = [str(item.get("name") or "") for item in (current.get("diagnoses") or [])]
    values = current.get("values") if isinstance(current.get("values"), dict) else {}
    values_added = {
        name: list((values.get(name) or [])[shared:])
        for name in names
    }
    return {
        "kind": "splice",
        "n_samples": int(current.get("n_samples") or 0),
        "keep": shared,
        "heartbeats_added": cur_beats[shared:],
        "diagnoses": list(current.get("diagnoses") or []),
        "values_added": values_added,
        "cached_ranges": list(current.get("cached_ranges") or []),
    }


def apply_timeline_delta(previous: dict[str, Any] | None, delta: dict[str, Any] | None) -> dict[str, Any]:
    """Apply a :func:`timeline_delta` splice. Used by tests and the same shape the viewer uses."""
    if not isinstance(delta, dict):
        return previous or empty_diagnosis_timeline(0)
    if previous is None or int(delta.get("keep") or 0) == 0 and not (previous or {}).get("heartbeats"):
        base = empty_diagnosis_timeline(int(delta.get("n_samples") or 0))
    else:
        base = previous or empty_diagnosis_timeline(0)
    keep = max(0, int(delta.get("keep") or 0))
    heartbeats = list(base.get("heartbeats") or [])[:keep]
    heartbeats.extend(delta.get("heartbeats_added") or [])
    diagnoses = list(delta.get("diagnoses") or base.get("diagnoses") or [])
    names = [str(item.get("name") or "") for item in diagnoses if isinstance(item, dict)]
    values_added = delta.get("values_added") if isinstance(delta.get("values_added"), dict) else {}
    prev_values = base.get("values") if isinstance(base.get("values"), dict) else {}
    values: dict[str, list[Any]] = {}
    for name in names:
        kept = list(prev_values.get(name) or [])[:keep]
        kept.extend(list(values_added.get(name) or []))
        values[name] = kept
    return {
        "n_samples": int(delta.get("n_samples") or 0),
        "diagnoses": diagnoses,
        "heartbeats": heartbeats,
        "values": values,
        "cached_ranges": list(delta.get("cached_ranges") or []),
    }


def snapshot_visualization(snap: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(snap, dict):
        return []
    rules = snap.get("rules")
    if isinstance(rules, dict):
        rows = rules.get("visualization") or []
    elif isinstance(rules, list):
        rows = rules
    else:
        rows = snap.get("visualization") or []
    if not isinstance(rows, list):
        return []
    return [item for item in rows if isinstance(item, dict)]


def iter_slot_snapshots(
    rule_store: GraphRuleStore | None,
) -> list[tuple[int, list[int], list[dict[str, Any]]]]:
    """Cached slots as ``(slot_index, r_peaks, visualization)``, slot order.

    A snapshot whose key is not a slot index is ignored.
    """
    if rule_store is None:
        return []
    rows: list[tuple[int, list[int], list[dict[str, Any]]]] = []
    for key, snap in (rule_store.snapshots or {}).items():
        if not isinstance(snap, dict):
            continue
        index = _snapshot_slot_index(key, snap)
        if index is None:
            continue
        rows.append((index, _snapshot_r_peaks(snap), snapshot_visualization(snap)))
    rows.sort(key=lambda item: item[0])
    return rows


def snapshot_windows(rule_store: GraphRuleStore | None) -> list[tuple[list[int], list[dict[str, Any]]]]:
    return [(peaks, visualization) for _index, peaks, visualization in iter_slot_snapshots(rule_store)]


def _ordinal_spec(spec: str) -> tuple[set[int] | None, str | None]:
    from reasoning.report_model import parse_beats_spec

    return parse_beats_spec(spec)


def parse_trend_range(spec: str) -> dict[str, Any]:
    """Parse a trend range.

    Three forms: a beat span such as ``2-8``, ``windows:0-1`` for the analysis
    windows, or ``all`` for the whole recording.
    """
    text = str(spec or "").strip()
    if not text or text.lower() == "all":
        return {"kind": "all"}
    lower = text.lower()
    if lower.startswith("samples:"):
        return {"error": f"Unknown range form {text!r}"}
    if lower.startswith("windows:"):
        ordinals, err = _ordinal_spec(text.split(":", 1)[1])
        if err or ordinals is None:
            return {"error": err or "Invalid windows range"}
        return {"kind": "windows", "indexes": ordinals}
    ordinals, err = _ordinal_spec(text)
    if err or ordinals is None:
        return {"error": err or "Invalid range"}
    return {"kind": "beats", "ordinals": ordinals}


def _peak_for_ordinal(ordinal: int, peaks: list[int]) -> int | None:
    if 0 <= int(ordinal) < len(peaks):
        return int(peaks[int(ordinal)])
    return None


def _feature_names(visualizations: Iterable[list[dict[str, Any]]]) -> list[str]:
    names: list[str] = []

    def walk(trace: dict[str, Any]) -> None:
        name = str(trace.get("node_name") or "").strip()
        if name and name not in names:
            names.append(name)
        for child in trace.get("components") or []:
            if isinstance(child, dict):
                walk(child)

    for rules in visualizations:
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            for trace in rule.get("triggered_symptoms") or []:
                if isinstance(trace, dict):
                    walk(trace)
    return names


def _collect_feature(
    visualization: list[dict[str, Any]], feature: str
) -> tuple[bool, dict[int, Any], list[Any]]:
    """``(found, beat -> value, values without beat ids)`` for one feature name."""
    found = False
    values: dict[int, Any] = {}
    unattributed: list[Any] = []

    def walk(trace: dict[str, Any]) -> None:
        nonlocal found
        if str(trace.get("node_name") or "") == feature:
            found = True
            raw = trace.get("value")
            if isinstance(raw, list):
                split = beat_values(trace)
                values.update(split.attributed)
                unattributed.extend(split.unattributed)
            elif raw is not None:
                values.setdefault(-1, raw)
        for child in trace.get("components") or []:
            if isinstance(child, dict):
                walk(child)

    for rule in visualization:
        for trace in rule.get("triggered_symptoms") or []:
            if isinstance(trace, dict):
                walk(trace)
    return found, values, unattributed


def _delineation_rows(delineation: SignalDelineationCache | None) -> list[dict[str, Any]]:
    if delineation is None:
        return []
    rows: list[dict[str, Any]] = []
    for beat in getattr(delineation, "beats", None) or []:
        try:
            start = int(beat.boundary.start)
            end = int(beat.boundary.end)
        except (AttributeError, TypeError, ValueError):
            continue
        peak = beat_r_peak_sample(beat)
        rows.append(
            {
                "start_sample": start,
                "end_sample": end,
                "r_peak": int(peak) if peak is not None else None,
            }
        )
    rows.sort(key=lambda item: (item["start_sample"], item["r_peak"] if item["r_peak"] is not None else 0))
    return rows


def feature_trend(
    feature: str,
    range_spec: str = "",
    *,
    rule_store: GraphRuleStore | None = None,
    delineation: SignalDelineationCache | None = None,
    visualization: list[dict[str, Any]] | None = None,
    beats: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One feature's values across cached rule windows.

    Windows come from the rule cache. Delineation supplies beat bounds and
    the gaps between cached windows, the same coverage the diagnosis timeline uses.
    """
    slot_rows = iter_slot_snapshots(rule_store)
    if not slot_rows:
        peaks: list[int] = []
        for beat in beats or []:
            if not isinstance(beat, dict):
                continue
            try:
                peaks.append(int(beat["r_peak_sample"]))
            except (TypeError, ValueError, KeyError):
                continue
        slot_rows = [(0, peaks, [item for item in (visualization or []) if isinstance(item, dict)])]

    delineation_rows = _delineation_rows(delineation)
    n_beats = len(delineation_rows)
    if n_beats <= 0:
        n_beats = max((len(window_peaks) for _slot, window_peaks, _rules in slot_rows), default=0)
    n_windows = len(slot_rows)
    from reasoning.report_model import _bounds_text, trend_range_help

    beat_text, window_text = _bounds_text(set(range(n_beats)), n_windows)
    range_help = trend_range_help(beats=beat_text, windows=window_text)
    known_features = _feature_names(rules for _slot, _peaks, rules in slot_rows)

    def fail(message: str) -> dict[str, Any]:
        return {"ok": False, "error": f"{message}. {range_help}"}

    name = str(feature or "").strip()
    if not name:
        shown = ", ".join(known_features) if known_features else "(none)"
        return fail(f"inspect_trend requires a feature id. Valid features: {shown}")
    parsed = parse_trend_range(range_spec)
    if parsed.get("error"):
        return fail(str(parsed["error"]))

    bounds_by_peak = {
        int(row["r_peak"]): row
        for row in delineation_rows
        if row.get("r_peak") is not None
    }
    kind = str(parsed.get("kind") or "all")
    beat_filter = parsed.get("ordinals") if kind == "beats" else None
    window_filter = parsed.get("indexes") if kind == "windows" else None
    if kind == "beats" and beat_filter is not None and n_beats > 0:
        bad_beats = sorted(item for item in beat_filter if item < 0 or item >= n_beats)
        if bad_beats:
            return fail(f"Out-of-window beats {bad_beats[0]}")
    if kind == "windows" and window_filter is not None and n_windows > 0:
        bad_windows = sorted(item for item in window_filter if item < 0 or item >= n_windows)
        if bad_windows:
            return fail(f"Out-of-range windows {bad_windows[0]}")

    matched = False
    covered_peaks: set[int] = set()
    collected: list[tuple[int, int, list[int], bool, dict[int, Any], list[Any]]] = []
    for index, (slot_index, peaks, rules) in enumerate(slot_rows):
        covered_peaks.update(int(peak) for peak in peaks)
        found, values, loose = _collect_feature(rules, name)
        matched = matched or found
        collected.append((index, slot_index, peaks, found, values, loose))

    payload_windows: list[dict[str, Any]] = []
    for index, slot_index, peaks, found, values, loose in collected:
        if window_filter is not None and index not in window_filter:
            continue
        if not found:
            continue
        beat_rows: list[dict[str, Any]] = []
        ordinals = sorted(ordinal for ordinal in values if ordinal >= 0)
        for ordinal in ordinals:
            if beat_filter is not None and ordinal not in beat_filter:
                continue
            peak = _peak_for_ordinal(ordinal, peaks)
            row: dict[str, Any] = {"ordinal": ordinal, "r_peak": peak, "value": values[ordinal]}
            bounds = bounds_by_peak.get(int(peak)) if peak is not None else None
            if bounds:
                row["start_sample"] = bounds["start_sample"]
                row["end_sample"] = bounds["end_sample"]
            beat_rows.append(row)
        if not beat_rows and not loose:
            continue
        window_row: dict[str, Any] = {
            "index": index,
            "slot_index": slot_index,
            "gap": False,
            "r_peaks": [int(peak) for peak in peaks],
            "beats": beat_rows,
        }
        if loose:
            window_row["unattributed_values"] = list(loose)
        payload_windows.append(window_row)

    if kind == "all" and delineation_rows:
        gap_beats: list[dict[str, Any]] = []
        for row in delineation_rows:
            peak = row.get("r_peak")
            if peak is None or int(peak) in covered_peaks:
                continue
            gap_beats.append(
                {
                    "ordinal": None,
                    "r_peak": int(peak),
                    "value": None,
                    "start_sample": row["start_sample"],
                    "end_sample": row["end_sample"],
                }
            )
        if gap_beats:
            payload_windows.append({"index": None, "gap": True, "r_peaks": [], "beats": gap_beats})

    if not matched:
        shown = ", ".join(known_features) if known_features else "(none)"
        return {"ok": False, "error": f"Unknown feature {name}. Valid features: {shown}."}

    def sort_key(window: dict[str, Any]) -> tuple[int, int]:
        peaks = [int(peak) for peak in (window.get("r_peaks") or []) if peak is not None]
        beat_peaks = [
            int(beat["r_peak"])
            for beat in (window.get("beats") or [])
            if isinstance(beat, dict) and beat.get("r_peak") is not None
        ]
        first = min(peaks or beat_peaks or [0])
        return (first, 1 if window.get("gap") else 0)

    payload_windows.sort(key=sort_key)
    covered = list(rule_store.covered_ranges) if rule_store else []
    return {
        "ok": True,
        "feature": name,
        "range": str(range_spec or "").strip() or "all",
        "windows": payload_windows,
        "cached_ranges": [{"start_sample": int(start), "end_sample": int(end)} for start, end in covered],
    }


def _resolve_peak(raw: object, old_peaks: list[int]) -> int | None:
    try:
        index = int(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if 0 <= index < len(old_peaks):
        return int(old_peaks[index])
    return None


def _reindex_tree(node: Any, old_peaks: list[int], peak_to_new: dict[int, int]) -> Any:
    """Copy ``node``, rewriting beat ids through ``old_peaks`` onto ``peak_to_new``."""
    if isinstance(node, list):
        return [_reindex_tree(item, old_peaks, peak_to_new) for item in node]
    if not isinstance(node, dict):
        return node
    beat_ids = node.get("beat_ids")
    new_ids: list[int] | None = None
    keep: list[int] | None = None
    if isinstance(beat_ids, list) and beat_ids:
        new_ids = []
        keep = []
        for pos, raw in enumerate(beat_ids):
            peak = _resolve_peak(raw, old_peaks)
            if peak is None or peak not in peak_to_new:
                continue
            new_ids.append(peak_to_new[peak])
            keep.append(pos)
    out: dict[str, Any] = {}
    for key, item in node.items():
        if key == "beat_ids" and new_ids is not None:
            out[key] = list(new_ids)
        elif key == "value" and isinstance(item, list) and keep is not None:
            out[key] = [item[pos] for pos in keep if pos < len(item)]
        else:
            out[key] = _reindex_tree(item, old_peaks, peak_to_new)
    return out


def _concat_rule(dest: dict[str, Any], src: dict[str, Any]) -> None:
    dest["satisfied"] = bool(dest.get("satisfied")) or bool(src.get("satisfied"))
    for key in ("beat_ids", "value"):
        if isinstance(dest.get(key), list) or isinstance(src.get(key), list):
            dest[key] = list(dest.get(key) or []) + list(src.get(key) or [])
    diagnoses = [str(item) for item in (dest.get("resulting_diagnoses") or [])]
    for item in src.get("resulting_diagnoses") or []:
        text = str(item)
        if text not in diagnoses:
            diagnoses.append(text)
    if diagnoses:
        dest["resulting_diagnoses"] = diagnoses
    traces = list(dest.get("triggered_symptoms") or [])
    traces.extend(src.get("triggered_symptoms") or [])
    if traces:
        dest["triggered_symptoms"] = traces


def _merge_visualizations(parts: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for rules in parts:
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            name = str(rule.get("rule_name") or "")
            if name not in grouped:
                grouped[name] = rule
                order.append(name)
                continue
            _concat_rule(grouped[name], rule)
    return [grouped[name] for name in order]


def combine_slot_snapshots(
    snaps: list[dict[str, Any]],
    peak_start: int | None = None,
    peak_end: int | None = None,
    index_origin: int | None = None,
) -> dict[str, Any]:
    """Merge slot snapshots into one rules payload with global beat ordinals.

    Beat ids in each snapshot index that snapshot's ``r_peaks``. Peaks outside
    ``[peak_start, peak_end)`` are dropped when those bounds are set. Sample
    indexes are shifted by ``-index_origin`` when an origin is given. Stored
    snapshots are not mutated.
    """
    ordered_peaks: list[int] = []
    seen: set[int] = set()
    prepared: list[tuple[list[int], dict[str, Any]]] = []
    for snap in snaps:
        if not isinstance(snap, dict):
            continue
        old = _snapshot_r_peaks(snap)
        rules = snap.get("rules") if isinstance(snap.get("rules"), dict) else {}
        prepared.append((old, rules))
        for peak in old:
            if peak_start is not None and peak_end is not None:
                if not (int(peak_start) <= int(peak) < int(peak_end)):
                    continue
            if peak in seen:
                continue
            seen.add(peak)
            ordered_peaks.append(int(peak))
    peak_to_new = {peak: index for index, peak in enumerate(ordered_peaks)}
    visualizations: list[list[dict[str, Any]]] = []
    satisfied: list[Any] = []
    triggered: list[Any] = []
    diagnoses: list[Any] = []
    for old, rules in prepared:
        remapped: list[dict[str, Any]] = []
        for rule in rules.get("visualization") or []:
            if isinstance(rule, dict):
                remapped.append(_reindex_tree(deepcopy(rule), old, peak_to_new))
        visualizations.append(remapped)
        for name in rules.get("satisfied_rules") or []:
            if name not in satisfied:
                satisfied.append(name)
        for name in rules.get("triggered_symptoms") or []:
            if name not in triggered:
                triggered.append(name)
        for name in rules.get("resulting_diagnoses") or []:
            if name not in diagnoses:
                diagnoses.append(name)
    payload: dict[str, Any] = {
        "satisfied_rules": satisfied,
        "triggered_symptoms": triggered,
        "resulting_diagnoses": diagnoses,
        "visualization": _merge_visualizations(visualizations),
    }
    if index_origin is not None:
        payload = shift_rule_indexes(payload, -int(index_origin))
    return {"rules": payload, "r_peaks": ordered_peaks}
