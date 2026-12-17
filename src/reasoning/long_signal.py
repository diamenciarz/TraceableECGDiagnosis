"""Whole-recording rule_timeline, feature_series, and inspect_beat_signal.

Pure functions over the U6a delineation and rule caches; LangChain tools wrap
them. No tool returns a per-beat list of feature values.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

from langchain_core.tools import tool

from symptom_detection.delineation_cache import (
    SignalDelineationCache,
    beat_r_peak_sample,
)
from symptom_detection.rule_cache import GraphRuleStore, get_rule_cache
from reasoning import effective_beats
from ecgpipeline.beat_values import beat_values
from reasoning.diagnosis_timeline import _collect_feature, iter_slot_snapshots
from reasoning.report_model import STANDARD_LEADS
from reasoning.case_reads import (
    case_reads,
    feature_ids,
    rule_ids,
    split_feature_id,
)
from reasoning.errors import tool_error
from reasoning.preclose import _expression_cutoffs, _expression_or_branches
from reasoning.refs import canonicalize_lead
from reasoning.report_measurements import median_of
from reasoning.rerun import (
    RerunWindow,
    apply_fiducial_overrides,
    load_rerun_window,
    local_sample_to_window,
)
from reasoning.run_overrides import (
    KIND_FEATURE,
    KIND_FIDUCIAL,
    KIND_RULE,
    artifact_peak_samples,
    effective_entries,
    fiducial_label,
    load_overrides,
    units_payload,
)
from reasoning.run_scope import clip_points_to_scope, sample_in_ranges, scoped_ranges
from reasoning.run_state import CASE_STORE, ReasoningRunState
from symptom_detection.beat_ir import HeartbeatRecord
from symptom_detection.ecg_features import NUMERICAL_METRICS, unit_for_feature
# How many timeline segments (or feature_series bins) fit in one tool output.
# Readability choice, not a clinical threshold.
SEGMENTS_PER_OUTPUT = 6

# One SI minute, used only to report share-above per minute from sample times.
_MINUTE_SECONDS = 60.0

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


@dataclass(frozen=True)
class BeatPoint:
    beat: int
    value: float
    r_peak: int | None = None


def beat_to_beat_spread(values: Sequence[float]) -> float:
    """Noise-band width: median of consecutive |x[i+1] - x[i]| on the series."""
    if len(values) < 2:
        return 0.0
    diffs = [abs(float(values[i + 1]) - float(values[i])) for i in range(len(values) - 1)]
    found = median_of(diffs)
    return float(found) if found is not None else 0.0


def in_band_run_merge_length(values: Sequence[float], threshold: float, spread: float) -> int:
    """Merge length in beats: median length of consecutive in-band runs.

    A beat is in-band when ``|value - threshold| <= spread``. Runs with strictly
    fewer beats than this median are merged into their neighbours. No in-band
    runs means a merge length of 0, so nothing is merged.
    """
    if not values:
        return 0
    lengths: list[float] = []
    current = 0
    for value in values:
        if abs(float(value) - float(threshold)) <= float(spread):
            current += 1
            continue
        if current:
            lengths.append(float(current))
            current = 0
    if current:
        lengths.append(float(current))
    found = median_of(lengths)
    if found is None:
        return 0
    return max(0, int(found))


def meets_threshold(value: float, threshold: float, op: str) -> bool:
    if op == ">":
        return value > threshold
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    if op == "==":
        return value == threshold
    if op == "!=":
        return value != threshold
    return value >= threshold


def classify_sides(
    values: Sequence[float],
    threshold: float,
    op: str,
    spread: float,
) -> list[bool] | None:
    """Above/below the threshold, with in-band beats inheriting the last real side.

    ``None`` means every value sits in the noise band (borderline).
    """
    if not values:
        return []
    raw = [meets_threshold(float(item), threshold, op) for item in values]
    band = [abs(float(item) - threshold) <= spread for item in values]
    if all(band):
        return None
    last: bool | None = None
    for flag, above in zip(band, raw):
        if not flag:
            last = above
            break
    sides: list[bool] = []
    for flag, above in zip(band, raw):
        if flag and last is not None:
            sides.append(last)
        else:
            sides.append(above)
            last = above
    return sides


def form_runs(sides: Sequence[bool]) -> list[tuple[int, int, bool]]:
    """Inclusive ``(start, end, above)`` runs over classified beats."""
    if not sides:
        return []
    runs: list[tuple[int, int, bool]] = []
    start = 0
    current = bool(sides[0])
    for index, side in enumerate(sides):
        if bool(side) == current:
            continue
        runs.append((start, index - 1, current))
        start = index
        current = bool(side)
    runs.append((start, len(sides) - 1, current))
    return runs


def merge_short_runs(
    runs: list[tuple[int, int, bool]],
    merge_length: int,
) -> list[tuple[int, int, bool]]:
    """Absorb runs strictly shorter than ``merge_length`` beats into neighbours."""
    if merge_length <= 0 or len(runs) <= 1:
        return list(runs)
    merged = list(runs)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for index, (start, end, _above) in enumerate(merged):
            length = end - start + 1
            if length >= merge_length:
                continue
            if index > 0:
                prev_start, _prev_end, prev_above = merged[index - 1]
                if index + 1 < len(merged) and merged[index + 1][2] == prev_above:
                    next_start, next_end, next_above = merged[index + 1]
                    merged[index - 1 : index + 2] = [(prev_start, next_end, next_above)]
                else:
                    merged[index - 1] = (prev_start, end, prev_above)
                    del merged[index]
            elif index + 1 < len(merged):
                _n_start, n_end, n_above = merged[index + 1]
                merged[index : index + 2] = [(start, n_end, n_above)]
            else:
                continue
            changed = True
            break
    return merged


def segment_payloads(
    points: Sequence[BeatPoint],
    runs: Sequence[tuple[int, int, bool]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for start, end, above in runs:
        chunk = [float(points[index].value) for index in range(start, end + 1)]
        median = median_of(chunk)
        rows.append(
            {
                "start": int(points[start].beat),
                "end": int(points[end].beat),
                "side": "above" if above else "below",
                "median": median,
            }
        )
    return rows


def share_above_summary(
    points: Sequence[BeatPoint],
    sides: Sequence[bool],
    *,
    fs: int | None,
) -> dict[str, Any]:
    above_vals = [float(point.value) for point, side in zip(points, sides) if side]
    below_vals = [float(point.value) for point, side in zip(points, sides) if not side]
    n = len(sides)
    share = (len(above_vals) / n) if n else 0.0
    longest = 0
    current = 0
    for side in sides:
        if side:
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return {
        "share_above": share,
        "median_above": median_of(above_vals),
        "median_below": median_of(below_vals),
        "longest_run_above": longest,
        "share_above_per_minute": _share_above_per_minute(points, sides, fs),
    }


def rule_timeline_from_series(
    points: Sequence[BeatPoint],
    *,
    threshold: float,
    op: str = ">=",
    full: bool = False,
    fs: int | None = None,
    rule_id: str = "",
    feature_id: str = "",
    unit: str = "",
    overrides: Sequence[Mapping[str, Any]] | None = None,
    unattributed_values: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Segment a feature series at ``threshold`` using the series' own noise band."""
    values = [float(point.value) for point in points]
    spread = beat_to_beat_spread(values)
    merge_length = in_band_run_merge_length(values, threshold, spread)
    payload: dict[str, Any] = {
        "rule": rule_id,
        "feature": feature_id,
        "threshold": threshold,
        "op": op,
        "unit": unit,
        "n": len(points),
        "spread": spread,
        "merge_length_beats": merge_length,
    }
    if overrides:
        payload["overrides"] = [dict(item) for item in overrides]
    if unattributed_values:
        payload["unattributed_values"] = list(unattributed_values)
    if not points:
        payload["kind"] = "empty"
        return payload
    sides = classify_sides(values, threshold, op, spread)
    if sides is None:
        closest = min(range(len(points)), key=lambda index: abs(values[index] - threshold))
        payload["kind"] = "borderline"
        payload["median"] = median_of(values)
        payload["inspect_beat_signal"] = {
            "lead": None,
            "beat": int(points[closest].beat),
        }
        return payload
    runs = merge_short_runs(form_runs(sides), merge_length)
    segments = segment_payloads(points, runs)
    if full:
        payload["kind"] = "segments" if len(segments) != 1 else "steady"
        payload["segments"] = segments
        if len(segments) == 1:
            payload.update(segments[0])
        return payload
    if len(segments) <= 1:
        payload["kind"] = "steady"
        if segments:
            payload.update(segments[0])
        return payload
    if len(segments) <= SEGMENTS_PER_OUTPUT:
        payload["kind"] = "segments"
        payload["segments"] = segments
        return payload
    payload["kind"] = "share_above"
    payload.update(share_above_summary(points, sides, fs=fs))
    return payload


def feature_series_bins(
    points: Sequence[BeatPoint],
    *,
    feature_id: str = "",
    lead: str | None = None,
    unit: str = "",
    overrides: Sequence[Mapping[str, Any]] | None = None,
    unattributed_values: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Per-bin median, min and max. Bin count follows ``SEGMENTS_PER_OUTPUT``.

    ``unattributed_values`` are values with no beat id: listed as such, never binned.
    """
    payload: dict[str, Any] = {
        "feature": feature_id,
        "lead": lead,
        "unit": unit,
        "n": len(points),
        "bins": [],
    }
    if overrides:
        payload["overrides"] = [dict(item) for item in overrides]
    if unattributed_values:
        payload["unattributed_values"] = list(unattributed_values)
    if not points:
        return payload
    bin_count = min(SEGMENTS_PER_OUTPUT, len(points))
    size = len(points) / bin_count
    bins: list[dict[str, Any]] = []
    for index in range(bin_count):
        start = int(index * size)
        end = len(points) if index == bin_count - 1 else int((index + 1) * size)
        end = max(end, start + 1)
        chunk = list(points[start:end])
        if not chunk:
            continue
        values = [float(item.value) for item in chunk]
        bins.append(
            {
                "start": int(chunk[0].beat),
                "end": int(chunk[-1].beat),
                "n": len(chunk),
                "median": median_of(values),
                "min": min(values),
                "max": max(values),
            }
        )
    payload["bins"] = bins
    return payload


BEAT_ROW_WIDTH = 10
BEAT_VALUE_DECIMALS = 3


def beat_signal_rows(samples: Sequence[int], values: Sequence[float]) -> list[list[Any]]:
    """Rows of up to 10 values led by the window sample index of the first value.

    Row ``r``, value ``j`` is sample ``r[0] + j`` at value ``r[1 + j]``. Values are
    cleaned mV rounded to 3 decimals.
    """
    rows: list[list[Any]] = []
    for start in range(0, len(values), BEAT_ROW_WIDTH):
        chunk = values[start : start + BEAT_ROW_WIDTH]
        rows.append(
            [int(samples[start])] + [round(float(item), BEAT_VALUE_DECIMALS) for item in chunk]
        )
    return rows


def beat_signal_payload(
    *,
    lead: str,
    beat: int,
    record: HeartbeatRecord,
    channel: Sequence[float],
    index_origin: int,
    fs: int,
    overrides: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """One beat's samples and fiducials. Rows of 10 mV values led by the sample index."""
    local_start = max(0, int(record.boundary.start))
    local_end = max(local_start, int(record.boundary.end))
    local_end = min(local_end, len(channel))
    samples = list(range(local_start, local_end))
    values = [float(channel[index]) for index in samples if 0 <= index < len(channel)]
    indexes = [int(index) + int(index_origin) for index in samples[: len(values)]]
    feats = (record.leads or {}).get(lead) or {}
    delineation: dict[str, int] = {}
    for key, sample in feats.items():
        try:
            local = int(sample)
        except (TypeError, ValueError):
            continue
        label = fiducial_label(str(key))
        if label:
            delineation[label] = local + int(index_origin)
    row = {
        "beat": int(beat),
        "sample_rate_hz": int(fs),
        "units": units_payload(),
        "rows": beat_signal_rows(indexes, values),
        "delineation": delineation,
    }
    payload: dict[str, Any] = {"lead": lead, "beats": [row]}
    if overrides:
        payload["overrides"] = [dict(item) for item in overrides]
    return payload


def slice_points(points: Sequence[BeatPoint], start: int | None, end: int | None) -> list[BeatPoint]:
    if not points:
        return []
    lo = int(points[0].beat) if start is None else int(start)
    hi = int(points[-1].beat) if end is None else int(end)
    if lo > hi:
        lo, hi = hi, lo
    return [point for point in points if lo <= int(point.beat) <= hi]


def near_ids(ident: str, allowed: Sequence[str]) -> list[str]:
    wanted = str(ident or "").strip().lower()
    ranked = sorted(
        allowed,
        key=lambda name: SequenceMatcher(None, wanted, str(name).lower()).ratio(),
        reverse=True,
    )
    out: list[str] = []
    for name in ranked:
        text = str(name).strip()
        if text and text not in out:
            out.append(text)
        if len(out) >= SEGMENTS_PER_OUTPUT:
            break
    return out


def unknown_id_error(field: str, ident: str, allowed: Sequence[str], example: Mapping[str, Any]) -> str:
    shown = near_ids(ident, allowed)
    return (
        tool_error(field, f"{ident} is not a {field}", shown or "(none)").rstrip(".")
        + f". Example: {json.dumps(dict(example), ensure_ascii=False)}."
    )


def _feature_series_example(
    feature_id: str,
    allowed_leads: Sequence[str] | None = None,
) -> dict[str, str]:
    """Example args for feature_series. Omit lead when the feature is not per-lead."""
    example: dict[str, str] = {"feature_id": str(feature_id or "qrs_duration")}
    if allowed_leads:
        example["lead"] = str(allowed_leads[0])
    return example


def collect_feature_points(
    *,
    feature: str,
    lead: str | None = None,
    rule_store: GraphRuleStore | None = None,
    delineation: SignalDelineationCache | None = None,
    case: Mapping[str, Any] | None = None,
    entries: Sequence[Mapping[str, Any]] = (),
) -> list[BeatPoint]:
    """Per-beat values from the rule cache, falling back to the frozen case window."""
    wanted_lead = canonicalize_lead(lead) if lead else None
    from_cache = _points_from_rule_store(feature, wanted_lead, rule_store, delineation, entries)
    if from_cache:
        return from_cache
    from_case = _points_from_case(feature, wanted_lead, case)
    if from_case:
        return from_case
    stem, _lead = split_feature_id(feature)
    if wanted_lead is None and stem in NUMERICAL_METRICS:
        from_cache = _points_from_rule_store(stem, None, rule_store, delineation, entries)
        if from_cache:
            return from_cache
        return _points_from_case(stem, None, case)
    return []


def _allowed_leads_for_feature(
    feature: str,
    case: Mapping[str, Any] | None,
    rule_store: GraphRuleStore | None,
    delineation: SignalDelineationCache | None = None,
    entries: Sequence[Mapping[str, Any]] = (),
) -> list[str] | None:
    """Leads that carry values for ``feature`` on this recording.

    ``None`` means the feature is lead-agnostic here (values are not keyed by lead).
    """
    _stem, named = split_feature_id(feature)
    if named:
        return [canonicalize_lead(named)]
    from reasoning.case_reads import _feature_rows

    per_lead: set[str] = set()
    lead_free = False
    for row in _feature_rows(dict(case) if case else None, feature, None):
        if not isinstance(row, dict):
            continue
        raw = row.get("lead")
        if raw:
            per_lead.add(canonicalize_lead(str(raw)))
        elif row.get("values"):
            lead_free = True
    if rule_store is not None:
        for _slot, _peaks, visualization in iter_slot_snapshots(rule_store):
            for rule in visualization:
                for trace in rule.get("triggered_symptoms") or []:
                    if not isinstance(trace, dict):
                        continue
                    node = str(trace.get("node_name") or "").strip()
                    if not node or not _feature_name_matches(node, feature, None):
                        continue
                    _node_stem, node_lead = split_feature_id(node)
                    if node_lead:
                        per_lead.add(canonicalize_lead(node_lead))
                    elif trace.get("value") is not None:
                        lead_free = True
    if lead_free:
        return None
    if per_lead:
        return sorted(per_lead, key=lambda item: (STANDARD_LEADS.index(item) if item in STANDARD_LEADS else 99, item))
    if collect_feature_points(
        feature=feature,
        lead=None,
        case=case,
        rule_store=rule_store,
        delineation=delineation,
        entries=entries,
    ) or collect_unattributed_feature_values(feature=feature, rule_store=rule_store, case=case):
        return None
    return []


def worker_rule_timelines(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: Any = None,
) -> str:
    """``rule_timeline`` text for each rule on this worker's tree, in tree order."""
    from reasoning.tree_overrides import tree_rule_ids

    case = state.read().payload(CASE_STORE)
    names = tree_rule_ids(graph, diagnosis, case=case)
    if not names:
        return ""
    blocks: list[str] = []
    for name in names:
        blocks.append(format_rule_timeline(state, name, graph=graph))
    return "\n\n".join(blocks)


def format_rule_timeline(
    state: ReasoningRunState,
    rule_id: Any,
    *,
    start: Any = None,
    end: Any = None,
    full: Any = False,
    graph: Any = None,
) -> str:
    try:
        case = state.read().payload(CASE_STORE)
        allowed = _known_rule_ids(case, graph)
        name, err = _coerce_kb_id(rule_id, "rule_id", allowed, {"rule_id": "Wide_QRS_Rule"})
        if err:
            return err
        assert name is not None
        formula, feature, op, threshold, unit = _rule_cutoff(case, graph, name)
        start_i, end_i, range_err = _coerce_optional_range(start, end)
        if range_err:
            return range_err
        caches = _caches_for(state)
        fs = _sampling_rate(state, case)
        full_flag = _coerce_bool(full)
        branch_specs = _branch_specs_from_formula(formula, graph)
        multi = len(branch_specs) > 1 or (
            len(branch_specs) == 1 and len(branch_specs[0]["cutoffs"]) > 1
        )
        if multi:
            points_by_feature: dict[str, list[BeatPoint]] = {}
            units_by_feature: dict[str, str] = {}
            unattributed_by_feature: dict[str, list[Any]] = {}
            for spec in branch_specs:
                names = [item[0] for item in spec["cutoffs"]]
                if spec.get("bare"):
                    names.append(str(spec["bare"]))
                for feat in names:
                    if feat in points_by_feature:
                        continue
                    collected = collect_feature_points(
                        feature=feat,
                        rule_store=caches.get("rule_store"),
                        delineation=caches.get("delineation"),
                        case=case,
                        entries=caches.get("entries", ()),
                    )
                    collected = clip_points_to_scope(collected, scoped_ranges(state))
                    points_by_feature[feat] = slice_points(collected, start_i, end_i)
                    units_by_feature[feat] = _feature_unit(case, feat)
                    loose = collect_unattributed_feature_values(
                        feature=feat, rule_store=caches.get("rule_store"), case=case
                    )
                    if loose:
                        unattributed_by_feature[feat] = loose
            overrides = _matching_overrides(state, rule=name)
            payload = rule_timeline_for_branches(
                branch_specs,
                points_by_feature,
                full=full_flag,
                fs=fs,
                rule_id=name,
                units_by_feature=units_by_feature,
                overrides=overrides,
            )
            if unattributed_by_feature:
                payload["unattributed_values"] = unattributed_by_feature
            if payload.get("kind") == "borderline":
                hint = payload.get("inspect_beat_signal")
                if isinstance(hint, dict) and not hint.get("lead"):
                    hint["lead"] = _lead_for_feature(str(payload.get("feature") or feature), case)
            if formula:
                payload["formula"] = formula
            return json.dumps(payload, ensure_ascii=False)
        if threshold is None or not feature:
            return tool_error(
                "rule_id",
                f"{name} has no numeric threshold on a feature",
                allowed or ["(none)"],
            )
        points = collect_feature_points(
            feature=feature,
            rule_store=caches.get("rule_store"),
            delineation=caches.get("delineation"),
            case=case,
            entries=caches.get("entries", ()),
        )
        points = clip_points_to_scope(points, scoped_ranges(state))
        points = slice_points(points, start_i, end_i)
        overrides = _matching_overrides(state, rule=name, feature=feature)
        payload = rule_timeline_from_series(
            points,
            threshold=float(threshold),
            op=op or ">=",
            full=full_flag,
            fs=fs,
            rule_id=name,
            feature_id=feature,
            unit=unit,
            overrides=overrides,
            unattributed_values=collect_unattributed_feature_values(
                feature=feature, rule_store=caches.get("rule_store"), case=case
            ),
        )
        if payload.get("kind") == "borderline":
            hint = payload.get("inspect_beat_signal")
            if isinstance(hint, dict):
                hint["lead"] = _lead_for_feature(feature, case)
        if formula:
            payload["formula"] = formula
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("rule_id", str(exc) or "invalid rule_timeline", "a KB rule id")


def format_feature_series(
    state: ReasoningRunState,
    feature_id: Any,
    *,
    lead: Any = None,
    start: Any = None,
    end: Any = None,
    graph: Any = None,
) -> str:
    try:
        case = state.read().payload(CASE_STORE)
        caches = _caches_for(state)
        allowed = _resolvable_feature_ids(case, graph, state)
        example_id = allowed[0] if allowed else "qrs_duration"
        example_leads = (
            _allowed_leads_for_feature(
                example_id,
                case,
                caches.get("rule_store"),
                caches.get("delineation"),
                caches.get("entries", ()),
            )
            if allowed
            else None
        )
        name, err = _coerce_kb_id(
            feature_id,
            "feature_id",
            allowed,
            _feature_series_example(example_id, example_leads),
        )
        if err:
            return err
        assert name is not None
        lead_name, lead_err = _coerce_optional_lead(lead)
        if lead_err:
            return lead_err
        mismatch = _named_lead_mismatch(name, lead_name)
        if mismatch:
            return mismatch
        start_i, end_i, range_err = _coerce_optional_range(start, end)
        if range_err:
            return range_err
        allowed_leads = _allowed_leads_for_feature(
            name,
            case,
            caches.get("rule_store"),
            caches.get("delineation"),
            caches.get("entries", ()),
        )
        collect_lead = lead_name
        if lead_name:
            if allowed_leads is None:
                collect_lead = None
            elif allowed_leads:
                wanted = canonicalize_lead(lead_name)
                have = {canonicalize_lead(item) for item in allowed_leads}
                if wanted not in have:
                    return tool_error(
                        "lead",
                        f"{lead_name} is not a lead of {name}",
                        allowed_leads,
                    )
            elif lead_name:
                return tool_error(
                    "lead",
                    f"{lead_name} is not a lead of {name}",
                    ["(omit lead)"],
                )
        points = collect_feature_points(
            feature=name,
            lead=collect_lead,
            rule_store=caches.get("rule_store"),
            delineation=caches.get("delineation"),
            case=case,
            entries=caches.get("entries", ()),
        )
        loose = collect_unattributed_feature_values(
            feature=name, lead=collect_lead, rule_store=caches.get("rule_store"), case=case
        )
        if not points and not loose:
            return (
                tool_error(
                    "feature_id",
                    f"{name} has no values on this recording",
                    allowed or ["(none)"],
                ).rstrip(".")
                + f". Example: {json.dumps(_feature_series_example(name, allowed_leads), ensure_ascii=False)}."
            )
        points = clip_points_to_scope(points, scoped_ranges(state))
        points = slice_points(points, start_i, end_i)
        unit = _feature_unit(case, name)
        overrides = _matching_overrides(state, feature=name, lead=lead_name)
        payload = feature_series_bins(
            points,
            feature_id=name,
            lead=lead_name,
            unit=unit,
            overrides=overrides,
            unattributed_values=loose,
        )
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("feature_id", str(exc) or "invalid feature_series", "a KB feature id")


def format_inspect_beat_signal(
    state: ReasoningRunState,
    lead: Any,
    beat: Any,
    *,
    graph: Any = None,
) -> str:
    del graph
    try:
        window = load_rerun_window(state)
        allowed_leads = list(window.lead_names) if window is not None else list(STANDARD_LEADS)
        lead_name, lead_err = _coerce_lead(lead, allowed_leads)
        if lead_err:
            return lead_err
        assert lead_name is not None
        try:
            ordinal = int(beat)
        except (TypeError, ValueError):
            return tool_error("beat", "beat must be an integer ordinal", "a recording beat index such as 0")
        record, channel, origin, fs, beat_err = _resolve_beat_channel(state, window, lead_name, ordinal)
        if beat_err:
            return beat_err
        assert record is not None and channel is not None and fs is not None
        ranges = scoped_ranges(state)
        if ranges:
            peak = beat_r_peak_sample(record)
            if origin is not None and peak is not None and peak < int(origin):
                peak = int(peak) + int(origin)
            if not sample_in_ranges(peak if peak is not None else origin, ranges):
                return tool_error(
                    "beat",
                    f"{ordinal} is outside this run's sample range",
                    "a beat inside the ranges this run recorded",
                )
        overrides = _matching_overrides(state, lead=lead_name, beat=ordinal)
        payload = beat_signal_payload(
            lead=lead_name,
            beat=ordinal,
            record=record,
            channel=channel,
            index_origin=int(origin or 0),
            fs=int(fs),
            overrides=overrides,
        )
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("beat", str(exc) or "invalid inspect_beat_signal", "a recording beat index such as 0")


def make_long_signal_tools(state: ReasoningRunState, *, graph: Any = None) -> list[Any]:
    """Bind the three long-signal tools. KB ids only; overrides are printed."""

    @tool("rule_timeline")
    def rule_timeline(
        rule_id: str,
        start: int | None = None,
        end: int | None = None,
        full: bool = False,
    ) -> str:
        """How this rule's input features sit vs its KB threshold over the recording.

        Every top-level OR branch (or lead pair) is included. Each beat lists
        which branch fired. The summary is taken from the branch that decides
        the rule.

        Segments split at the rule's own threshold. Noise around that threshold is
        the feature's beat-to-beat spread. Crossings inside that band are noise;
        short in-band runs merge. A series sitting at the threshold inside the
        band is borderline and points at inspect_beat_signal.

        Example: {"rule_id": "Wide_QRS_Rule"}
        Example: {"rule_id": "Wide_QRS_Rule", "start": 0, "end": 80, "full": true}
        """
        return format_rule_timeline(state, rule_id, start=start, end=end, full=full, graph=graph)

    @tool("feature_series")
    def feature_series(
        feature_id: str,
        lead: str | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> str:
        """Per-bin median, min and max of a feature over the recording range you pick.

        A lead named in feature_id must match lead= when both are set.
        Omit lead when the feature is not per-lead.

        Example: {"feature_id": "qrs_duration"}
        Example: {"feature_id": "qrs_duration", "lead": "V1"}
        Example: {"feature_id": "qrs_duration", "lead": "V1", "start": 0, "end": 80}
        """
        return format_feature_series(
            state, feature_id, lead=lead, start=start, end=end, graph=graph
        )

    @tool("inspect_beat_signal")
    def inspect_beat_signal(lead: str, beat: int) -> str:
        """One beat's cleaned samples and labelled fiducials, anywhere on the recording.

        Samples come as `rows` of up to 10 values in mV, rounded to 3 decimals. Each
        row starts with the window sample index of its first value: row r, value j
        is sample r[0] + j at value r[1 + j]. `delineation` maps each fiducial to its
        window sample index, the same index `move_fiducial` takes.

        Example: {"lead": "V2", "beat": 4}
        """
        return format_inspect_beat_signal(state, lead, beat, graph=graph)

    return [rule_timeline, feature_series, inspect_beat_signal]


def _share_above_per_minute(
    points: Sequence[BeatPoint],
    sides: Sequence[bool],
    fs: int | None,
) -> list[dict[str, Any]]:
    if not points or not fs or int(fs) <= 0:
        return []
    buckets: dict[int, list[bool]] = {}
    for point, side in zip(points, sides):
        peak = point.r_peak
        if peak is None:
            continue
        minute = int(int(peak) / (int(fs) * _MINUTE_SECONDS))
        buckets.setdefault(minute, []).append(bool(side))
    rows: list[dict[str, Any]] = []
    for minute in sorted(buckets):
        flags = buckets[minute]
        share = sum(1 for item in flags if item) / len(flags) if flags else 0.0
        rows.append({"minute": minute, "share_above": share, "n": len(flags)})
    return rows


def _points_from_rule_store(
    feature: str,
    lead: str | None,
    rule_store: GraphRuleStore | None,
    delineation: SignalDelineationCache | None,
    entries: Sequence[Mapping[str, Any]],
) -> list[BeatPoint]:
    if rule_store is None:
        return []
    names = _feature_name_candidates(feature, lead)
    peak_to_ordinal: dict[int, int] = {}
    excluded = artifact_peak_samples(entries)
    if delineation is not None:
        for item in effective_beats.effective_beat_list(
            [(int(peak), None) for peak in delineation.all_r_peaks()],
            entries,
        ):
            peak_to_ordinal[int(item.peak)] = item.ordinal
    collected: dict[int, list[float]] = {}
    peaks_for_beat: dict[int, int] = {}
    for _slot, window_peaks, visualization in iter_slot_snapshots(rule_store):
        matched, _loose = _collect_matching_feature(visualization, feature, lead, names)
        for local_beat, raw in matched.items():
            try:
                number = float(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(raw, bool):
                continue
            peak = None
            if 0 <= int(local_beat) < len(window_peaks):
                peak = int(window_peaks[int(local_beat)])
            if peak is not None and peak in excluded:
                continue
            ordinal = peak_to_ordinal.get(int(peak)) if peak is not None else None
            if ordinal is None:
                ordinal = int(local_beat)
            collected.setdefault(int(ordinal), []).append(number)
            if peak is not None:
                peaks_for_beat[int(ordinal)] = peak
    if not collected:
        return []
    points: list[BeatPoint] = []
    for ordinal in sorted(collected):
        median = median_of(collected[ordinal])
        if median is None:
            continue
        points.append(BeatPoint(beat=int(ordinal), value=float(median), r_peak=peaks_for_beat.get(int(ordinal))))
    return points


def _points_from_case(
    feature: str,
    lead: str | None,
    case: Mapping[str, Any] | None,
) -> list[BeatPoint]:
    if not case:
        return []
    from reasoning.case_reads import _feature_rows

    rows = _feature_rows(dict(case), feature, [lead] if lead else None)
    if not rows:
        reads = case_reads(dict(case))
        rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
        collected: dict[int, list[float]] = {}
        for row in rules.values():
            if not isinstance(row, dict):
                continue
            per_beat = row.get("inputs_per_beat") if isinstance(row.get("inputs_per_beat"), dict) else {}
            for key, extras in per_beat.items():
                if not isinstance(extras, dict):
                    continue
                try:
                    ordinal = int(key)
                except (TypeError, ValueError):
                    continue
                for name, raw in extras.items():
                    if not _feature_name_matches(str(name), feature, lead):
                        continue
                    try:
                        collected.setdefault(ordinal, []).append(float(raw))
                    except (TypeError, ValueError):
                        continue
        if collected:
            return [
                BeatPoint(beat=ordinal, value=float(median_of(vals) or vals[0]))
                for ordinal, vals in sorted(collected.items())
                if vals
            ]
        return []
    by_beat: dict[int, list[float]] = {}
    peaks: dict[int, int] = {}
    beat_index = case.get("beat_index") if isinstance(case.get("beat_index"), dict) else {}
    peak_map = beat_index.get("peak_to_ordinal") if isinstance(beat_index, dict) else {}
    ordinal_to_peak = {}
    if isinstance(peak_map, dict):
        for peak, ordinal in peak_map.items():
            try:
                ordinal_to_peak[int(ordinal)] = int(peak)
            except (TypeError, ValueError):
                continue
    for row in rows:
        values = row.get("values") if isinstance(row.get("values"), dict) else {}
        for key, raw in values.items():
            try:
                ordinal = int(key)
                number = float(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(raw, bool):
                continue
            by_beat.setdefault(ordinal, []).append(number)
            if ordinal in ordinal_to_peak:
                peaks[ordinal] = ordinal_to_peak[ordinal]
    return [
        BeatPoint(beat=ordinal, value=float(median_of(vals) or vals[0]), r_peak=peaks.get(ordinal))
        for ordinal, vals in sorted(by_beat.items())
        if vals
    ]


def _named_lead_mismatch(feature: str, lead: str | None) -> str | None:
    _stem, named = split_feature_id(feature)
    wanted = canonicalize_lead(lead) if lead else None
    if named and wanted and canonicalize_lead(named) != wanted:
        return tool_error(
            "lead",
            f"{feature} names lead {named}, which does not match lead={wanted}",
            named,
        )
    return None


def _feature_name_candidates(feature: str, lead: str | None) -> list[str]:
    name = str(feature or "").strip()
    if not name:
        return []
    stem, lead_from_id = split_feature_id(name)
    chosen = canonicalize_lead(lead) if lead else lead_from_id
    if lead and lead_from_id and canonicalize_lead(lead_from_id) != canonicalize_lead(lead):
        chosen = lead_from_id
    stems = [stem]
    if stem.lower() != stem:
        stems.append(stem.lower())
    names = [name]
    if name.lower() != name:
        names.append(name.lower())
    for item_stem in stems:
        if chosen:
            names.append(f"{item_stem}_lead_{chosen}")
            names.append(f"{item_stem}_{chosen}")
        elif item_stem and item_stem not in names:
            names.append(item_stem)
        if not chosen:
            for lead_name in STANDARD_LEADS:
                names.append(f"{item_stem}_lead_{lead_name}")
                names.append(f"{item_stem}_{lead_name}")
    out: list[str] = []
    for item in names:
        if item and item not in out:
            out.append(item)
    return out


def _collect_matching_feature(
    visualization: Sequence[Mapping[str, Any]],
    feature: str,
    lead: str | None,
    names: Sequence[str],
) -> tuple[dict[int, Any], list[Any]]:
    """``(beat -> value, values without beat ids)`` for traces matching ``feature``."""
    wanted = {str(item) for item in names if str(item).strip()}
    values: dict[int, Any] = {}
    unattributed: list[Any] = []

    def walk(trace: Mapping[str, Any]) -> None:
        node = str(trace.get("node_name") or "").strip()
        if node and (node in wanted or _feature_name_matches(node, feature, lead)):
            raw = trace.get("value")
            if isinstance(raw, list):
                split = beat_values(trace)
                values.update(split.attributed)
                unattributed.extend(split.unattributed)
            elif raw is not None:
                values.setdefault(-1, raw)
        for child in trace.get("components") or []:
            if isinstance(child, Mapping):
                walk(child)

    for rule in visualization:
        if not isinstance(rule, Mapping):
            continue
        for trace in rule.get("triggered_symptoms") or []:
            if isinstance(trace, Mapping):
                walk(trace)
    if values or unattributed:
        return values, unattributed
    for name in names:
        _found, collected, loose = _collect_feature(list(visualization), name)
        if collected or loose:
            return collected, loose
    return values, unattributed


def _unattributed_from_rule_store(
    feature: str, lead: str | None, rule_store: GraphRuleStore | None
) -> list[Any]:
    if rule_store is None:
        return []
    names = _feature_name_candidates(feature, lead)
    out: list[Any] = []
    for _slot, _peaks, visualization in iter_slot_snapshots(rule_store):
        _by_beat, loose = _collect_matching_feature(visualization, feature, lead, names)
        out.extend(loose)
    return out


def _unattributed_from_case(feature: str, lead: str | None, case: Mapping[str, Any] | None) -> list[Any]:
    if not case:
        return []
    from reasoning.case_reads import _feature_rows

    out: list[Any] = []
    for row in _feature_rows(dict(case), feature, [lead] if lead else None):
        loose = row.get("unattributed_values") if isinstance(row, dict) else None
        if isinstance(loose, list):
            out.extend(loose)
    return out


def collect_unattributed_feature_values(
    *,
    feature: str,
    lead: str | None = None,
    rule_store: GraphRuleStore | None = None,
    case: Mapping[str, Any] | None = None,
) -> list[Any]:
    """Values of ``feature`` that carry no beat ids: visible, but never a beat point.

    Same lookup order as ``collect_feature_points``: rule cache, then the frozen case.
    """
    wanted_lead = canonicalize_lead(lead) if lead else None
    found = _unattributed_from_rule_store(feature, wanted_lead, rule_store) or _unattributed_from_case(
        feature, wanted_lead, case
    )
    if found:
        return found
    stem, _lead = split_feature_id(feature)
    if wanted_lead is None and stem in NUMERICAL_METRICS:
        return _unattributed_from_rule_store(stem, None, rule_store) or _unattributed_from_case(stem, None, case)
    return []


def _feature_name_matches(node_name: str, feature: str, lead: str | None) -> bool:
    node = str(node_name or "").strip()
    if not node:
        return False
    _feat_stem, feat_lead = split_feature_id(feature)
    wanted = canonicalize_lead(lead) if lead else feat_lead
    if feat_lead and lead and canonicalize_lead(feat_lead) != canonicalize_lead(lead):
        return False
    if node in _feature_name_candidates(feature, lead):
        return True
    node_stem, node_lead = split_feature_id(node)
    if (
        node_stem.lower() != _feat_stem.lower()
        and node.lower() != feature.lower()
        and _feat_stem.lower() not in node.lower()
    ):
        return False
    if wanted and node_lead and canonicalize_lead(node_lead) != wanted:
        return False
    if wanted and not node_lead:
        return False
    if not wanted and (_feat_stem in NUMERICAL_METRICS or feature in NUMERICAL_METRICS):
        return True
    return True


def _branch_specs_from_formula(formula: str, graph: Any) -> list[dict[str, Any]]:
    texts = _expression_or_branches(formula) if formula else []
    specs: list[dict[str, Any]] = []
    for text in texts:
        cutoffs = [
            (name, cmp_op, cutoff)
            for name, cmp_op, cutoff in _expression_cutoffs(text)
            if not _is_patient_node(graph, name)
        ]
        spec: dict[str, Any] = {"formula": text, "cutoffs": cutoffs, "bare": ""}
        if not cutoffs:
            ident = _bare_identifier(text)
            if ident and not _is_patient_node(graph, ident):
                spec["bare"] = ident
        specs.append(spec)
    return specs


def _bare_identifier(expr: str) -> str:
    text = str(expr or "").strip()
    if not text:
        return ""
    try:
        from symptom_detection.formula_engine import FormulaRejected, parse_formula

        tree = parse_formula(text)
    except (SyntaxError, FormulaRejected):
        return ""
    body = tree.body
    if isinstance(body, ast.Name):
        return str(body.id)
    if isinstance(body, ast.Attribute):
        return ast.unparse(body).strip()
    return ""


def _branch_label(formula: str, cutoffs: Sequence[tuple[str, str, float]], bare: str = "") -> str:
    leads: list[str] = []
    for name, _op, _cutoff in cutoffs:
        _stem, lead = split_feature_id(name)
        if lead and lead not in leads:
            leads.append(lead)
    if leads:
        return "+".join(leads)
    return bare or formula


def _branch_fired_beats(
    cutoffs: Sequence[tuple[str, str, float]],
    points_by_feature: Mapping[str, Sequence[BeatPoint]],
    *,
    bare: str = "",
) -> list[int]:
    if cutoffs:
        by_beat: dict[int, list[tuple[float, str, float]]] = {}
        for name, op, threshold in cutoffs:
            for point in points_by_feature.get(name) or []:
                by_beat.setdefault(int(point.beat), []).append((float(point.value), op, float(threshold)))
        needed = len(cutoffs)
        fired = [
            beat
            for beat, rows in by_beat.items()
            if len(rows) == needed and all(meets_threshold(value, thresh, op) for value, op, thresh in rows)
        ]
        return sorted(fired)
    if bare:
        return sorted(
            int(point.beat)
            for point in points_by_feature.get(bare) or []
            if float(point.value)
        )
    return []


def _feature_payloads_for_branch(
    cutoffs: Sequence[tuple[str, str, float]],
    points_by_feature: Mapping[str, Sequence[BeatPoint]],
    units_by_feature: Mapping[str, str],
    *,
    full: bool,
    fs: int | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, op, threshold in cutoffs:
        unit = units_by_feature.get(name) or unit_for_feature(name)
        payload = rule_timeline_from_series(
            list(points_by_feature.get(name) or []),
            threshold=float(threshold),
            op=op or ">=",
            full=full,
            fs=fs,
            feature_id=name,
            unit=unit,
        )
        rows.append(payload)
    return rows


def _conjunction_summary(
    fired: Sequence[int],
    all_beats: Sequence[int],
    cutoffs: Sequence[tuple[str, str, float]],
    points_by_feature: Mapping[str, Sequence[BeatPoint]],
    units_by_feature: Mapping[str, str],
) -> dict[str, Any]:
    fired_set = {int(item) for item in fired}
    if not all_beats:
        return {"kind": "empty", "n": 0}
    sides = [beat in fired_set for beat in all_beats]
    if all(sides):
        kind, side = "steady", "above"
    elif not any(sides):
        kind, side = "steady", "below"
    else:
        kind, side = "segments", "above" if sides[0] else "below"
    medians: list[float] = []
    unit = ""
    feature = ""
    threshold = None
    op = ">="
    if cutoffs:
        name, op, threshold = cutoffs[0]
        feature = name
        unit = units_by_feature.get(name) or unit_for_feature(name)
        for feat, _op, _thresh in cutoffs:
            values = [float(point.value) for point in points_by_feature.get(feat) or [] if int(point.beat) in fired_set]
            if not values:
                values = [float(point.value) for point in points_by_feature.get(feat) or []]
            found = median_of(values)
            if found is not None:
                medians.append(float(found))
    return {
        "kind": kind,
        "side": side,
        "feature": feature,
        "threshold": threshold,
        "op": op,
        "unit": unit,
        "median": min(medians) if medians else None,
        "n": len(all_beats),
        "start": int(all_beats[0]) if all_beats else None,
        "end": int(all_beats[-1]) if all_beats else None,
    }


def rule_timeline_for_branches(
    branch_specs: Sequence[Mapping[str, Any]],
    points_by_feature: Mapping[str, Sequence[BeatPoint]],
    *,
    full: bool = False,
    fs: int | None = None,
    rule_id: str = "",
    units_by_feature: Mapping[str, str] | None = None,
    overrides: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Timeline covering every top-level OR branch; summary from the deciding branch."""
    units = dict(units_by_feature or {})
    prepared: list[dict[str, Any]] = []
    seen_beats: set[int] = set()
    for spec in branch_specs:
        cutoffs = list(spec.get("cutoffs") or [])
        bare = str(spec.get("bare") or "")
        formula = str(spec.get("formula") or "")
        label = _branch_label(formula, cutoffs, bare)
        fired = _branch_fired_beats(cutoffs, points_by_feature, bare=bare)
        features = _feature_payloads_for_branch(cutoffs, points_by_feature, units, full=full, fs=fs)
        names = [name for name, _op, _thresh in cutoffs]
        if bare:
            names.append(bare)
        for name in names:
            for point in points_by_feature.get(name) or []:
                seen_beats.add(int(point.beat))
        prepared.append(
            {
                "id": label,
                "formula": formula,
                "cutoffs": cutoffs,
                "bare": bare,
                "fired_beats": fired,
                "features": features,
            }
        )
    all_beats = sorted(seen_beats)
    branch_rows: list[dict[str, Any]] = []
    for item in prepared:
        summary = _conjunction_summary(
            item["fired_beats"],
            all_beats,
            item["cutoffs"],
            points_by_feature,
            units,
        )
        if item["fired_beats"] and summary.get("side") == "below":
            summary["side"] = "above"
        branch_rows.append(
            {
                "id": item["id"],
                "formula": item["formula"],
                "fired_beats": item["fired_beats"],
                "features": item["features"],
                "kind": summary.get("kind"),
                "side": summary.get("side"),
                "median": summary.get("median"),
                "n": summary.get("n"),
            }
        )
    fired_per_beat: dict[str, list[str]] = {str(beat): [] for beat in all_beats}
    for row in branch_rows:
        for beat in row.get("fired_beats") or []:
            fired_per_beat.setdefault(str(int(beat)), []).append(str(row["id"]))
    deciding = _deciding_branch_row(branch_rows)
    payload: dict[str, Any] = {
        "rule": rule_id,
        "n": len(all_beats),
        "branches": branch_rows,
        "fired_per_beat": fired_per_beat,
        "deciding_branch": deciding.get("id") if deciding else "",
    }
    if overrides:
        payload["overrides"] = [dict(item) for item in overrides]
    if deciding is None:
        payload["kind"] = "empty"
        return payload
    match = next((item for item in prepared if item["id"] == deciding.get("id")), prepared[0])
    cutoffs = list(match.get("cutoffs") or [])
    if len(cutoffs) == 1:
        name, op, threshold = cutoffs[0]
        single = rule_timeline_from_series(
            list(points_by_feature.get(name) or []),
            threshold=float(threshold),
            op=op or ">=",
            full=full,
            fs=fs,
            rule_id=rule_id,
            feature_id=name,
            unit=units.get(name) or unit_for_feature(name),
        )
        if deciding.get("fired_beats") and single.get("side") == "below":
            single["side"] = "above"
        payload.update(single)
    else:
        summary = _conjunction_summary(
            list(deciding.get("fired_beats") or []),
            all_beats,
            cutoffs,
            points_by_feature,
            units,
        )
        payload.update(summary)
        payload["feature"] = str(deciding.get("formula") or payload.get("feature") or "")
        payload["rule"] = rule_id
    payload["branches"] = branch_rows
    payload["fired_per_beat"] = fired_per_beat
    payload["deciding_branch"] = deciding.get("id")
    if deciding.get("fired_beats") and payload.get("side") == "below":
        payload["side"] = "above"
    return payload


def _deciding_branch_row(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    firing = [row for row in rows if row.get("fired_beats")]
    if not firing:
        return dict(rows[0])
    return dict(max(firing, key=lambda row: len(list(row.get("fired_beats") or []))))


def _rule_cutoff(
    case: Mapping[str, Any],
    graph: Any,
    rule_id: str,
) -> tuple[str, str, str, float | None, str]:
    formula = ""
    unit = ""
    reads = case_reads(dict(case))
    row = (reads.get("rules") or {}).get(rule_id) if isinstance(reads.get("rules"), dict) else None
    if isinstance(row, dict) and row.get("formula"):
        formula = str(row.get("formula") or "")
    if graph is not None and getattr(graph, "has_node", None) and graph.has_node(rule_id):
        data = graph.nodes[rule_id]
        if isinstance(data, dict) and data.get("formula"):
            formula = str(data.get("formula") or formula)
    cutoffs = _expression_cutoffs(formula)
    feature = ""
    op = ">="
    threshold: float | None = None
    chosen: tuple[str, str, float] | None = None
    for name, cmp_op, cutoff in cutoffs:
        if _is_patient_node(graph, name):
            continue
        chosen = (name, cmp_op, cutoff)
        break
    if chosen is None and cutoffs:
        chosen = cutoffs[0]
    if chosen is not None:
        feature, op, threshold = chosen
        unit = _feature_unit(case, feature)
    return formula, feature, op, threshold, unit


def _is_patient_node(graph: Any, name: str) -> bool:
    if graph is None or not getattr(graph, "has_node", None) or not graph.has_node(name):
        return False
    data = graph.nodes[name]
    return isinstance(data, dict) and str(data.get("type") or "") == "Patient"


def _feature_unit(case: Mapping[str, Any], feature_id: str) -> str:
    features = case_reads(dict(case)).get("features") or {}
    direct = features.get(feature_id) if isinstance(features, dict) else None
    if isinstance(direct, dict) and direct.get("unit"):
        return str(direct["unit"])
    stem, _lead = split_feature_id(feature_id)
    if isinstance(features, dict):
        for item in features.values():
            if not isinstance(item, dict):
                continue
            if str(item.get("id") or "") == feature_id or str(item.get("stem") or "") == stem:
                if item.get("unit"):
                    return str(item["unit"])
    return unit_for_feature(feature_id)


def _lead_for_feature(feature: str, case: Mapping[str, Any]) -> str | None:
    _stem, lead = split_feature_id(feature)
    if lead:
        return lead
    features = case_reads(dict(case)).get("features") or {}
    if isinstance(features, dict):
        for item in features.values():
            if not isinstance(item, dict):
                continue
            if str(item.get("stem") or item.get("id") or "") in {feature, str(item.get("id") or "")}:
                if item.get("lead"):
                    return canonicalize_lead(str(item["lead"]))
    return None


def _known_rule_ids(case: Mapping[str, Any], graph: Any) -> list[str]:
    found: list[str] = list(rule_ids(dict(case)))
    if graph is not None and getattr(graph, "nodes", None):
        for name, data in graph.nodes(data=True):
            if isinstance(data, dict) and data.get("type") == "Rule" and str(name) not in found:
                found.append(str(name))
    return found


def _known_feature_ids(case: Mapping[str, Any], graph: Any, state: ReasoningRunState) -> list[str]:
    found: list[str] = list(feature_ids(dict(case)))
    known = set(found)
    if graph is not None and getattr(graph, "nodes", None):
        for name, data in graph.nodes(data=True):
            if not isinstance(data, dict):
                continue
            if data.get("type") in {"ECG", "Feature"} and str(name) not in found:
                found.append(str(name))
                known.add(str(name))
    caches = _caches_for(state)
    store = caches.get("rule_store")
    if store is not None:
        for _slot, _peaks, visualization in iter_slot_snapshots(store):
            for rule in visualization:
                for trace in rule.get("triggered_symptoms") or []:
                    if not isinstance(trace, dict):
                        continue
                    node = str(trace.get("node_name") or "").strip()
                    if node and node not in found and _is_feature_name(node, case, graph, known):
                        found.append(node)
                        known.add(node)
    return found


def _resolvable_feature_ids(
    case: Mapping[str, Any], graph: Any, state: ReasoningRunState
) -> list[str]:
    """Feature ids that both Allowed and collect_feature_points can serve."""
    caches = _caches_for(state)
    rule_store = caches.get("rule_store")
    delineation = caches.get("delineation")
    found: list[str] = []
    seen_lower: set[str] = set()
    for ident in _known_feature_ids(case, graph, state):
        key = ident.lower()
        if key in seen_lower:
            continue
        if collect_feature_points(
            feature=ident,
            rule_store=rule_store,
            delineation=delineation,
            case=case,
            entries=caches.get("entries", ()),
        ) or collect_unattributed_feature_values(feature=ident, rule_store=rule_store, case=case):
            found.append(ident)
            seen_lower.add(key)
    return found


def _is_feature_name(
    name: str,
    case: Mapping[str, Any],
    graph: Any,
    known: set[str],
) -> bool:
    if name in known:
        return True
    if graph is not None and getattr(graph, "has_node", None) and graph.has_node(name):
        data = graph.nodes[name]
        return isinstance(data, dict) and data.get("type") in {"ECG", "Feature"}
    stem, lead = split_feature_id(name)
    if stem in known or stem.lower() in {item.lower() for item in known}:
        return True
    return bool(lead)


def _canonical_allowed_id(name: str, allowed: Sequence[str]) -> str | None:
    """Match ``name`` to an allowed id (case, stem, alias, or scheme prefix)."""
    text = str(name or "").strip()
    if not text:
        return None
    allowed_list = [str(item) for item in allowed if str(item).strip()]
    if text in allowed_list:
        return text
    stripped = text
    if ":" in text:
        scheme, rest = text.split(":", 1)
        if scheme.lower() in {"feature", "rule", "node", "ecg"} and rest.strip():
            stripped = rest.strip()
            if stripped in allowed_list:
                return stripped
    lower_map = {item.lower(): item for item in allowed_list}
    if text.lower() in lower_map:
        return lower_map[text.lower()]
    if stripped.lower() in lower_map:
        return lower_map[stripped.lower()]
    stem, _lead = split_feature_id(stripped)
    if stem.lower() in lower_map:
        return lower_map[stem.lower()]
    stem_l = stem.lower()
    for item in allowed_list:
        item_stem, _item_lead = split_feature_id(item)
        if item_stem.lower() == stem_l or item.lower() == stem_l:
            return item
    return None


def _coerce_kb_id(
    raw: Any,
    field: str,
    allowed: Sequence[str],
    example: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    name = str(raw or "").strip()
    if not name:
        return None, unknown_id_error(field, name or "(empty)", allowed, example)
    matched = _canonical_allowed_id(name, allowed)
    if matched is None:
        return None, unknown_id_error(field, name, allowed, example)
    return matched, None


def _coerce_optional_range(start: Any, end: Any) -> tuple[int | None, int | None, str | None]:
    start_i: int | None = None
    end_i: int | None = None
    if start is not None and str(start).strip() != "":
        try:
            start_i = int(start)
        except (TypeError, ValueError):
            return None, None, tool_error("start", "start must be a beat ordinal", "an integer beat index")
    if end is not None and str(end).strip() != "":
        try:
            end_i = int(end)
        except (TypeError, ValueError):
            return None, None, tool_error("end", "end must be a beat ordinal", "an integer beat index")
    return start_i, end_i, None


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes"}


def _coerce_lead(lead: Any, allowed: Sequence[str]) -> tuple[str | None, str | None]:
    name = canonicalize_lead(str(lead or "").strip())
    if not name:
        return None, tool_error("lead", "a lead name is required", allowed or list(STANDARD_LEADS))
    have = {canonicalize_lead(item) for item in allowed if str(item).strip()}
    if have and name not in have:
        return None, tool_error("lead", f"{lead} is not a lead of this recording", allowed)
    return name, None


def _coerce_optional_lead(lead: Any) -> tuple[str | None, str | None]:
    text = str(lead or "").strip()
    if not text:
        return None, None
    name = canonicalize_lead(text)
    if name not in set(STANDARD_LEADS):
        return None, tool_error("lead", f"{lead} is not a standard lead", list(STANDARD_LEADS))
    return name, None


def _caches_for(state: ReasoningRunState) -> dict[str, Any]:
    case = state.read().payload(CASE_STORE)
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    signal_id = str(case.get("signal_id") or recording.get("signal_id") or "").strip()
    graph_path = str(case.get("graph_path") or (case.get("graph") or {}).get("path") or "").strip()
    window = load_rerun_window(state)
    from symptom_detection.delineation_cache import NotRecorded, recorded_delineation, recorded_identity

    scope = case.get("run_scope") if isinstance(case.get("run_scope"), dict) else case
    found = recorded_delineation(scope) if signal_id else NotRecorded()
    delineation = None if isinstance(found, NotRecorded) else found
    identity = recorded_identity(scope) if signal_id else NotRecorded()
    rule_store = None
    if signal_id and not isinstance(identity, NotRecorded):
        _recorded_signal, strategy, digest = identity
        entry = get_rule_cache(
            signal_id,
            graph_path or "Graph.graphml",
            0.0,
            delineation,
            strategy,
            identity_digest=digest,
        )
        if entry.store.snapshots:
            rule_store = entry.store
    entries = list(load_overrides(state).get("entries") or [])
    return {"delineation": delineation, "rule_store": rule_store, "window": window, "entries": entries}


def _sampling_rate(state: ReasoningRunState, case: Mapping[str, Any]) -> int | None:
    window = load_rerun_window(state)
    if window is not None and window.fs:
        return int(window.fs)
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    for key in ("fs", "sampling_rate", "sample_rate"):
        raw = recording.get(key) if recording else None
        if raw is None:
            raw = case.get(key)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _matching_overrides(
    state: ReasoningRunState,
    *,
    rule: str | None = None,
    feature: str | None = None,
    lead: str | None = None,
    beat: int | None = None,
) -> list[dict[str, Any]]:
    payload = load_overrides(state)
    rows: list[dict[str, Any]] = []
    for entry in effective_entries(payload.get("entries") or []):
        kind = str(entry.get("kind") or "")
        if kind == KIND_RULE and rule and str(entry.get("rule") or "") == rule:
            rows.append(_override_view(entry))
            continue
        if kind == KIND_FEATURE:
            entry_feat = str(entry.get("feature") or entry.get("node") or "")
            if feature and not _feature_name_matches(entry_feat, feature, lead):
                continue
            if lead and entry.get("lead") and canonicalize_lead(str(entry.get("lead"))) != lead:
                continue
            if feature or lead:
                rows.append(_override_view(entry))
            continue
        if kind == KIND_FIDUCIAL and beat is not None:
            try:
                entry_beat = int(entry.get("beat"))
            except (TypeError, ValueError):
                continue
            if entry_beat != int(beat):
                continue
            if lead and entry.get("lead") and canonicalize_lead(str(entry.get("lead"))) != lead:
                continue
            rows.append(_override_view(entry))
    return rows


def _override_view(entry: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(entry.get("kind") or "")
    view: dict[str, Any] = {"kind": kind, "reason": str(entry.get("reason") or "")}
    if kind == KIND_RULE:
        view["rule"] = entry.get("rule")
        view["value"] = entry.get("value")
        view["beats"] = entry.get("beats")
    elif kind == KIND_FEATURE:
        view["feature"] = entry.get("feature") or entry.get("node")
        view["lead"] = entry.get("lead")
        view["new"] = entry.get("new")
        view["beats"] = entry.get("beats")
    elif kind == KIND_FIDUCIAL:
        view["fiducial"] = entry.get("fiducial")
        view["lead"] = entry.get("lead")
        view["beat"] = entry.get("beat")
        view["new"] = entry.get("new")
    else:
        view.update({str(key): entry.get(key) for key in entry if key not in {"id"}})
    return view


def _ordered_cache_beats(
    cache: SignalDelineationCache,
    entries: Sequence[Mapping[str, Any]],
) -> list[tuple[int, HeartbeatRecord, int | None]]:
    """Cache beats as ``(ordinal, record, r_peak)`` from the one effective beat list."""
    by_start = sorted(cache.beats, key=lambda beat: beat.boundary.start)
    effective = effective_beats.effective_beat_list(
        [(effective_beats.beat_peak(beat), beat) for beat in by_start],
        entries,
    )
    return [(item.ordinal, item.payload, item.peak) for item in effective]


def _resolve_beat_channel(
    state: ReasoningRunState,
    window: RerunWindow | None,
    lead: str,
    ordinal: int,
) -> tuple[HeartbeatRecord | None, list[float] | None, int | None, int | None, str | None]:
    caches = _caches_for(state)
    cache = caches.get("delineation")
    entries = caches.get("entries", ())
    if window is not None:
        from reasoning.rerun import _beats_by_ordinal, _window_beats_from_slots

        window_beats = _window_beats_from_slots(window.slots, window.fs, entries)
        slots = apply_fiducial_overrides(
            window.slots,
            list(entries),
            window_beats=window_beats,
            fs=window.fs,
        )
        window_beats = _window_beats_from_slots(slots, window.fs, entries)
        by_ordinal = _beats_by_ordinal(window_beats)
    else:
        slots = []
        by_ordinal = {}

    record: HeartbeatRecord | None = None
    abs_peak: int | None = None
    if cache is not None and cache.beats:
        ordered = _ordered_cache_beats(cache, entries)
        if 0 <= ordinal < len(ordered):
            _index, record, abs_peak = ordered[ordinal]
    if record is None and window is not None:
        from reasoning.rerun import _slot_beat_for_ordinal

        slot, record = _slot_beat_for_ordinal(slots, by_ordinal, ordinal, window.fs, entries)
        if slot is not None and record is not None:
            channel = slot.cleaned.get(lead)
            if channel is None:
                return None, None, None, None, tool_error(
                    "lead", f"{lead} is not a lead of this recording", window.lead_names
                )
            return record, [float(item) for item in channel], int(slot.measure_start), int(window.fs), None
        allowed = _allowed_beats(cache, window, entries)
        return None, None, None, None, tool_error(
            "beat",
            f"{ordinal} is not an analysable beat",
            allowed,
        )

    if record is None:
        allowed = _allowed_beats(cache, window, entries)
        return None, None, None, None, tool_error(
            "beat",
            f"{ordinal} is not an analysable beat",
            allowed,
        )

    slot = _slot_covering_peak(slots, abs_peak, record)
    if slot is not None:
        channel = slot.cleaned.get(lead)
        if channel is None:
            allowed = list(window.lead_names) if window is not None else list(STANDARD_LEADS)
            return None, None, None, None, tool_error(
                "lead", f"{lead} is not a lead of this recording", allowed
            )
        local = _record_shifted_to_measure(record, slot.measure_start) if _record_is_absolute(record, slot) else record
        return local, [float(item) for item in channel], int(slot.measure_start), int(window.fs if window else 0), None

    loaded = _load_recording_slice(state, lead, record)
    if loaded is not None:
        channel, origin, fs = loaded
        return record, channel, origin, fs, None

    if window is not None:
        from reasoning.rerun import _slot_beat_for_ordinal

        slot, window_record = _slot_beat_for_ordinal(slots, by_ordinal, ordinal, window.fs, entries)
        if slot is not None and window_record is not None:
            channel = slot.cleaned.get(lead)
            if channel is None:
                return None, None, None, None, tool_error(
                    "lead", f"{lead} is not a lead of this recording", window.lead_names
                )
            return window_record, [float(item) for item in channel], int(slot.measure_start), int(window.fs), None

    allowed = _allowed_beats(cache, window, entries)
    return None, None, None, None, tool_error(
        "beat",
        f"{ordinal} is not an analysable beat of the bound window",
        allowed,
    )


def _allowed_beats(
    cache: SignalDelineationCache | None,
    window: RerunWindow | None,
    entries: Sequence[Mapping[str, Any]],
) -> str:
    if cache is not None and cache.beats:
        n = len(_ordered_cache_beats(cache, entries))
        return f"0-{n - 1}" if n > 1 else ("0" if n else "(none)")
    if window is not None:
        from reasoning.rerun import _window_beats_from_slots

        n = len(_window_beats_from_slots(window.slots, window.fs, entries))
        return f"0-{n - 1}" if n > 1 else ("0" if n else "(none)")
    return "(none)"


def _slot_covering_peak(slots: Sequence[Any], peak: int | None, record: HeartbeatRecord) -> Any:
    sample = int(peak) if peak is not None else int(record.boundary.start)
    for slot in slots:
        if int(slot.measure_start) <= sample < int(slot.measure_end):
            return slot
        for owned in slot.owned_beats:
            local = effective_beats.beat_peak(owned)
            if local is None:
                continue
            abs_peak = local_sample_to_window(local, slot.measure_start)
            if peak is not None and abs_peak == int(peak):
                return slot
    return None


def _record_is_absolute(record: HeartbeatRecord, slot: Any) -> bool:
    peak = beat_r_peak_sample(record)
    if peak is None:
        return int(record.boundary.start) >= int(slot.measure_start)
    return int(peak) >= int(slot.measure_start)


def _record_shifted_to_measure(record: HeartbeatRecord, measure_start: int) -> HeartbeatRecord:
    from symptom_detection.delineation_cache import shift_heartbeat

    return shift_heartbeat(record, -int(measure_start), beat_id=record.beat_id)


def _load_recording_slice(
    state: ReasoningRunState,
    lead: str,
    record: HeartbeatRecord,
) -> tuple[list[float], int, int] | None:
    try:
        from symptom_detection.signal_eval import clean_channels, get_delineator, load_agent_signal, slice_channels
        from reasoning.seed import _settings
    except Exception:
        return None
    case = state.read().payload(CASE_STORE)
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    signal_id = str(case.get("signal_id") or recording.get("signal_id") or "").strip()
    if not signal_id:
        return None
    settings = _settings()
    try:
        loaded = load_agent_signal(signal_id, settings.signal_root_resolved, settings.uploaded_signal_root_resolved)
    except Exception:
        return None
    fs = int(loaded.sampling_rate)
    start = max(0, int(record.boundary.start))
    end = max(start + 1, int(record.boundary.end))
    full = {name: values for name, values in loaded.signal.items()}
    try:
        from symptom_detection.delineation_cache import NotRecorded, recorded_identity

        identity = recorded_identity(case)
        if isinstance(identity, NotRecorded):
            return None
        _recorded_signal, strategy, _digest = identity
        delineator, _strategy = get_delineator(strategy)
        sliced = slice_channels(full, start, end)
        cleaned = clean_channels(delineator, sliced, fs)
    except Exception:
        return None
    channel = cleaned.get(lead)
    if channel is None:
        return None
    return [float(item) for item in channel], start, fs


__all__ = [
    "SEGMENTS_PER_OUTPUT",
    "BeatPoint",
    "beat_signal_payload",
    "beat_to_beat_spread",
    "classify_sides",
    "_allowed_leads_for_feature",
    "_resolvable_feature_ids",
    "collect_feature_points",
    "feature_series_bins",
    "format_feature_series",
    "format_inspect_beat_signal",
    "format_rule_timeline",
    "in_band_run_merge_length",
    "make_long_signal_tools",
    "rule_timeline_from_series",
    "rule_timeline_for_branches",
    "unknown_id_error",
    "worker_rule_timelines",
]
