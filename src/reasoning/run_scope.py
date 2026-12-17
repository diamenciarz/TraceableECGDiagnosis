"""Click-time reasoning run scope (STA-182 / U7).

A run records the delineated and evaluated sample ranges at the moment the
doctor clicks Run. Case reads and long-signal tools use that snapshot for the
whole run so later chunks cannot move medians or rule results under the report.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from ecgpipeline.atomic_io import write_text_atomic
from symptom_detection.analysis_window import ANALYSIS_WINDOW_SECONDS, merge_ranges, samples_for_seconds, subtract_covered
from symptom_detection.rule_cache import patient_values_key
from reasoning.run_state import ReasoningRunState

SCOPE_FILENAME = "run_scope.json"
CHANGES_FILENAME = "changes_since_last_run.json"

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)
logger = logging.getLogger(__name__)


def ranges_from_payload(raw: Any) -> list[tuple[int, int]]:
    """Normalize covered-range dicts or pairs to half-open ``(start, end)`` tuples."""
    rows: list[tuple[int, int]] = []
    for item in raw or []:
        if isinstance(item, Mapping):
            start = item.get("start_sample", item.get("start"))
            end = item.get("end_sample", item.get("end"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            start, end = item[0], item[1]
        else:
            continue
        try:
            lo = int(start)
            hi = int(end)
        except (TypeError, ValueError):
            continue
        if hi > lo:
            rows.append((lo, hi))
    return merge_ranges(rows)


def ranges_payload(ranges: Sequence[tuple[int, int]]) -> list[dict[str, int]]:
    return [{"start_sample": int(start), "end_sample": int(end)} for start, end in ranges]


def analysed_end_sample(ranges: Sequence[tuple[int, int]]) -> int:
    if not ranges:
        return 0
    return max(int(end) for _start, end in ranges)


def analysed_has_gaps(ranges: Sequence[tuple[int, int]]) -> bool:
    """True when ``[0, last_covered_end)`` is not fully covered."""
    merged = merge_ranges([(int(start), int(end)) for start, end in ranges if int(end) > int(start)])
    if not merged:
        return True
    last = analysed_end_sample(merged)
    return bool(subtract_covered((0, last), list(merged)))


def sample_in_ranges(sample: int | None, ranges: Sequence[tuple[int, int]]) -> bool:
    if sample is None:
        return False
    try:
        value = int(sample)
    except (TypeError, ValueError):
        return False
    for start, end in ranges:
        if int(start) <= value < int(end):
            return True
    return False


def failed_slot_rows(scope: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Failed windows as the run reads them: explicit slots, not silent gaps."""
    return [
        {"start_sample": int(start), "end_sample": int(end), "status": "failed"}
        for start, end in ranges_from_payload((scope or {}).get("failed_ranges"))
    ]


def format_failed_slots_for_prompt(scope: Mapping[str, Any] | None) -> str:
    rows = failed_slot_rows(scope)
    if not rows:
        return ""
    lines = ["Failed slots (delineation failed, not a silent gap):"]
    lines.extend(f"- [{row['start_sample']}, {row['end_sample']})" for row in rows)
    return "\n".join(lines)


def attach_failed_slots(case: dict[str, Any], scope: Mapping[str, Any] | None) -> dict[str, Any]:
    """Add failed windows to the case inspect payload the read tools return."""
    rows = failed_slot_rows(scope)
    if not rows:
        return case
    reads = case.get("reads")
    if not isinstance(reads, dict):
        reads = {}
        case["reads"] = reads
    slots = [item for item in (reads.get("slots") or []) if isinstance(item, dict)]
    seen = {
        (int(item.get("start_sample") or -1), int(item.get("end_sample") or -1))
        for item in slots
        if item.get("status") == "failed"
    }
    for row in rows:
        key = (int(row["start_sample"]), int(row["end_sample"]))
        if key in seen:
            continue
        slots.append(dict(row))
        seen.add(key)
    reads["slots"] = slots
    case["failed_slots"] = [dict(row) for row in rows]
    return case


def union_slot_range(ranges: Sequence[tuple[int, int]]) -> str:
    merged = merge_ranges(list(ranges))
    if not merged:
        return "0-0"
    return f"{merged[0][0]}-{analysed_end_sample(merged)}"


def recorded_run_ready(*, delineation_done: bool, math_done: bool, reasoning_running: bool) -> bool:
    return bool(delineation_done and math_done and not reasoning_running)


def live_run_ready(
    *,
    covered_ranges: Sequence[tuple[int, int]],
    sampling_rate: int,
    last_run_end_sample: int | None,
    reasoning_running: bool,
    analysed_end: int | None = None,
    failed_ranges: Sequence[tuple[int, int]] | None = None,
    allow_partial: bool = False,
    window_seconds: float | None = None,
) -> bool:
    """True when a live run may start on the committed watermark.

    Recorded failed windows are explicit gaps, not silent holes. A trailing
    partial slot counts only when ``allow_partial`` is set (session end).
    """
    if reasoning_running:
        return False
    current_end = int(analysed_end) if analysed_end is not None else analysed_end_sample(covered_ranges)
    if current_end <= 0:
        return False
    if failed_ranges is None:
        if analysed_has_gaps(covered_ranges):
            return False
    else:
        unexplained: list[tuple[int, int]] = []
        for gap in subtract_covered((0, current_end), list(covered_ranges)):
            unexplained.extend(subtract_covered(gap, list(failed_ranges)))
        if unexplained:
            return False
    if last_run_end_sample is None:
        return True
    if allow_partial:
        return current_end > int(last_run_end_sample)
    seconds = ANALYSIS_WINDOW_SECONDS if window_seconds is None else float(window_seconds)
    needed = samples_for_seconds(seconds, int(sampling_rate) or 1)
    return current_end - int(last_run_end_sample) >= needed


def snapshot_run_scope(
    *,
    covered_ranges: Sequence[tuple[int, int]] | Sequence[Mapping[str, Any]],
    delineation_stamp: Mapping[str, Any] | None = None,
    rule_cache_stamp: Mapping[str, Any] | None = None,
    values: Mapping[str, Any] | None = None,
    sampling_rate: int | None = None,
    previous_run_id: str = "",
) -> dict[str, Any]:
    ranges = ranges_from_payload(covered_ranges)
    values_key = patient_values_key(dict(values or {}))
    return {
        "covered_ranges": ranges_payload(ranges),
        "delineation_stamp": dict(delineation_stamp or {}),
        "rule_cache_stamp": dict(rule_cache_stamp or {}),
        "patient_values_key": values_key,
        "sampling_rate": int(sampling_rate or 0),
        "previous_run_id": str(previous_run_id or ""),
        "rerun": bool(previous_run_id),
    }


def save_run_scope(run_dir: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(payload)
    path = Path(run_dir) / SCOPE_FILENAME
    write_text_atomic(path, json.dumps(body, indent=2, ensure_ascii=False) + "\n")
    return body


RUN_ORIGINS = ("app", "evaluation")


def stamp_run_origin(run_dir: Path, origin: str) -> dict[str, Any]:
    """Record who started this run ("app" or "evaluation") on its scope.

    Every run start calls this after the seed. A missing or unknown origin
    raises, so a start path cannot forget to say which side it is on.
    """
    chosen = str(origin or "").strip()
    if chosen not in RUN_ORIGINS:
        raise ValueError(f"run origin must be one of {RUN_ORIGINS}, got {origin!r}")
    scope = load_run_scope(run_dir)
    scope["origin"] = chosen
    return save_run_scope(run_dir, scope)


def load_run_scope(state_or_dir: ReasoningRunState | Path) -> dict[str, Any]:
    run_dir = state_or_dir.run_dir if isinstance(state_or_dir, ReasoningRunState) else Path(state_or_dir)
    path = run_dir / SCOPE_FILENAME
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except _BAD_INPUT:
        return {}
    return payload if isinstance(payload, dict) else {}


def scoped_ranges(state: ReasoningRunState) -> list[tuple[int, int]] | None:
    payload = load_run_scope(state)
    if not payload:
        return None
    ranges = ranges_from_payload(payload.get("covered_ranges"))
    if not ranges:
        logger.warning(
            "run_scope %s has empty covered_ranges; falling back to the full signal",
            Path(state.run_dir) / SCOPE_FILENAME,
        )
        return None
    return ranges


def clip_points_to_scope(points: Sequence[Any], ranges: Sequence[tuple[int, int]] | None) -> list[Any]:
    if ranges is None:
        return list(points)
    if not ranges:
        logger.warning("empty scope ranges; using the full signal")
        return list(points)
    kept: list[Any] = []
    for point in points:
        peak = getattr(point, "r_peak", None)
        if peak is None and isinstance(point, Mapping):
            peak = point.get("r_peak")
        if sample_in_ranges(peak, ranges):
            kept.append(point)
    return kept


def save_changes_since_last_run(run_dir: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(payload)
    path = Path(run_dir) / CHANGES_FILENAME
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return body


def load_changes_since_last_run(state_or_dir: ReasoningRunState | Path) -> dict[str, Any]:
    run_dir = state_or_dir.run_dir if isinstance(state_or_dir, ReasoningRunState) else Path(state_or_dir)
    path = run_dir / CHANGES_FILENAME
    if not path.is_file():
        return {"nodes": [], "diagnoses": [], "previous_run_id": ""}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except _BAD_INPUT:
        return {"nodes": [], "diagnoses": [], "previous_run_id": ""}
    if not isinstance(payload, dict):
        return {"nodes": [], "diagnoses": [], "previous_run_id": ""}
    return payload


def format_changes_for_prompt(payload: Mapping[str, Any] | None) -> str:
    body = dict(payload or {})
    nodes = [item for item in (body.get("nodes") or []) if isinstance(item, Mapping)]
    diagnoses = [str(name).strip() for name in (body.get("diagnoses") or []) if str(name).strip()]
    reasons = [str(item).strip() for item in (body.get("reasons") or []) if str(item).strip()]
    if not nodes and not diagnoses and not reasons:
        return ""
    lines = ["Changes since the previous run:"]
    for item in nodes:
        name = str(item.get("node") or "").strip()
        if not name:
            continue
        lines.append(f"- {name}")
    if diagnoses:
        lines.append("Diagnoses touched: " + ", ".join(diagnoses))
    if reasons:
        lines.append("Also reopened:")
        lines.extend(f"- {item}" for item in reasons)
    return "\n".join(lines)


BEAT_MATCH_SECONDS = 0.05
DEFAULT_SAMPLING_RATE = 250


def _case_peaks(case: Any) -> dict[int, str] | None:
    """``{r_peak_sample: ordinal}`` from ``beat_index.peak_to_ordinal``; None when absent."""
    index = case.get("beat_index") if isinstance(case, Mapping) else None
    raw = index.get("peak_to_ordinal") if isinstance(index, Mapping) else None
    if not isinstance(raw, Mapping) or not raw:
        return None
    peaks: dict[int, str] = {}
    for peak, ordinal in raw.items():
        try:
            peaks[int(peak)] = str(int(ordinal))
        except (TypeError, ValueError):
            continue
    return peaks or None


def _sampling_rate(*cases: Any) -> int:
    for case in cases:
        if not isinstance(case, Mapping):
            continue
        delineation = case.get("selected_delineation")
        recording = case.get("recording")
        sources = (
            delineation if isinstance(delineation, Mapping) else {},
            case,
            recording if isinstance(recording, Mapping) else {},
        )
        for source in sources:
            for key in ("fs", "sampling_rate"):
                try:
                    value = int(source.get(key))
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    return value
    return DEFAULT_SAMPLING_RATE


def beat_alignment(prev_case: Any, new_case: Any) -> dict[str, str] | None:
    """Map each new-window beat ordinal to the previous-window ordinal of the SAME beat.

    Per-beat ``outputs`` are keyed by the beat's ordinal inside its own window, so the same key
    names a different beat once the window shifts. Two beats are the same when their R peaks lie
    within ``BEAT_MATCH_SECONDS`` (sample rate from the case, ``DEFAULT_SAMPLING_RATE`` if unset).
    Each beat is matched at most once, to the nearest peak. Returns None when either case has no
    ``beat_index.peak_to_ordinal``, or when fewer than half of the smaller window's beats match
    (fs wrong or peaks unalignable): callers then keep the old same-key comparison.
    """
    before = _case_peaks(prev_case)
    after = _case_peaks(new_case)
    if before is None or after is None:
        return None
    tolerance = max(1, int(round(BEAT_MATCH_SECONDS * _sampling_rate(new_case, prev_case))))
    left = sorted(before)
    mapping: dict[str, str] = {}
    used: set[int] = set()
    for peak in sorted(after):
        best = None
        for candidate in left:
            if candidate in used or abs(candidate - peak) > tolerance:
                continue
            if best is None or abs(candidate - peak) < abs(best - peak):
                best = candidate
        if best is not None:
            used.add(best)
            mapping[after[peak]] = before[best]
    if len(mapping) * 2 < min(len(before), len(after)):
        return None
    return mapping


def _beat_outputs_differ(
    left: Mapping[str, Any], right: Mapping[str, Any], alignment: Mapping[str, str] | None = None
) -> bool:
    """Per-beat booleans compared on the beats both windows have.

    A new window lets beats enter and leave; that alone is not an outcome change, and None vs a
    boolean on a beat present in one window only is not a flip. With an ``alignment`` (new ordinal
    -> previous ordinal) the same beat is compared even when its ordinal moved; without one the
    same key is compared (legacy). ``satisfied`` and ``recording_output`` carry any aggregate effect.
    """
    if alignment is None:
        shared = set(left) & set(right)
        return any(left[key] != right[key] for key in shared)
    for new_key, old_key in alignment.items():
        if new_key in right and old_key in left and left[old_key] != right[new_key]:
            return True
    return False


def _node_kind(row: Any) -> str:
    if not isinstance(row, Mapping):
        return ""
    if "math_status" in row:
        return "diagnosis"
    if "satisfied" in row:
        return "rule"
    if "values" in row or "unattributed_values" in row:
        return "feature"
    return ""


def math_outcome_changed(item: Mapping[str, Any], alignment: Mapping[str, str] | None = None) -> bool:
    """True when a diff row is a change in an outcome, not just in raw numbers.

    Outcomes are a rule's ``satisfied``, its per-beat ``outputs`` (shared beats), its
    ``recording_output``, a diagnosis' ``math_status`` and the facts that explain a pending
    status. A node that appears or disappears counts, so does a feature that has values on one
    side and none on the other (present vs missing). Anything unrecognised counts too.
    """
    before = item.get("before")
    after = item.get("after")
    kind = _node_kind(after) or _node_kind(before)
    if kind in {"rule", "diagnosis"} and (not isinstance(before, Mapping) or not isinstance(after, Mapping)):
        return True
    if kind == "rule":
        if before.get("satisfied") != after.get("satisfied"):
            return True
        if before.get("recording_output") != after.get("recording_output"):
            return True
        if before.get("unattributed_outputs") != after.get("unattributed_outputs"):
            return True
        return _beat_outputs_differ(
            dict(before.get("outputs") or {}), dict(after.get("outputs") or {}), alignment
        )
    if kind == "diagnosis":
        return before.get("math_status") != after.get("math_status") or before.get("missing_patient") != after.get(
            "missing_patient"
        )
    if kind == "feature":
        if not isinstance(before, Mapping) or not isinstance(after, Mapping):
            return True
        had = bool(before.get("values")) or bool(before.get("unattributed_values"))
        has = bool(after.get("values")) or bool(after.get("unattributed_values"))
        return had != has
    return True


def _diagnosis_dependencies(case: Mapping[str, Any], graph: Any, dx_id: str) -> set[str]:
    """The diagnosis, its rules and their inputs, following rule to rule edges all the way up."""
    from reasoning.tree_overrides import tree_nodes

    nodes = set(tree_nodes(graph, dx_id, case=case))
    if graph is None:
        return nodes
    stack = [name for name in nodes if graph.has_node(name) and graph.nodes[name].get("type") == "Rule"]
    while stack:
        rule = stack.pop()
        for upstream in graph.predecessors(rule):
            if upstream in nodes:
                continue
            if graph.nodes[upstream].get("type") in {"ECG", "Patient", "Symptom", "Rule"}:
                nodes.add(str(upstream))
                if graph.nodes[upstream].get("type") == "Rule":
                    stack.append(upstream)
    return nodes


def diagnoses_touched_by_math_diff(
    changed: Sequence[Mapping[str, Any]],
    *,
    case: Mapping[str, Any] | None,
    graph: Any = None,
    outcomes_only: bool = False,
    alignment: Mapping[str, str] | None = None,
) -> list[str]:
    """KB diagnoses whose rule or feature values shifted between scopes.

    With ``outcomes_only`` a diagnosis is touched only when a node in its own math tree changed
    outcome (see ``math_outcome_changed``; ``alignment`` from ``beat_alignment`` matches beats by peak); raw feature values moving by themselves touch nothing.
    """
    from reasoning.case_reads import candidate_ids, case_reads
    from reasoning.report_wiki import _diagnoses_for_feature, _diagnoses_for_rule

    payload = dict(case or {})
    candidates = set(candidate_ids(payload))
    found: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        dx_id = str(name or "").strip()
        if not dx_id or dx_id in seen:
            return
        if candidates and dx_id not in candidates:
            return
        seen.add(dx_id)
        found.append(dx_id)

    if outcomes_only:
        moved = {
            str((item or {}).get("node") or "").strip()
            for item in changed
            if str((item or {}).get("node") or "").strip() and math_outcome_changed(item, alignment)
        }
        if not moved:
            return []
        for dx_id in sorted(candidates):
            if moved & _diagnosis_dependencies(payload, graph, dx_id):
                add(dx_id)
        # The case's own rule and formula links name direct targets even where the graph lacks a node.
        for node in sorted(moved):
            add(node)
            for dx_id in _diagnoses_for_rule(payload, node, graph):
                add(dx_id)
            for row in _diagnoses_for_feature(payload, node, graph):
                add(str((row or {}).get("id") or ""))
        return found

    reads = case_reads(payload)
    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    features = reads.get("features") if isinstance(reads.get("features"), dict) else {}
    for item in changed:
        node = str((item or {}).get("node") or "").strip()
        if not node:
            continue
        add(node)
        if node in rules:
            for dx_id in _diagnoses_for_rule(payload, node, graph):
                add(dx_id)
        if node in features or any(
            isinstance(row, dict) and str(row.get("id") or "") == node
            for row in (features or {}).values()
            if isinstance(row, dict)
        ):
            for row in _diagnoses_for_feature(payload, node, graph):
                add(str((row or {}).get("id") or ""))
    return found


def delineation_stamp_from_cache(
    cache: Any,
    *,
    signal_id: str = "",
    strategy: str = "",
    delineation_key: str = "",
) -> dict[str, Any]:
    """Click-time delineation identity. Pre-existing runs have no strategy and read as not recorded."""
    if cache is None:
        return {}
    chosen = str(
        strategy
        or getattr(cache, "used_strategy", "")
        or getattr(cache, "stamped_strategy", "")
        or ""
    ).strip()
    from symptom_detection.delineation_cache import is_unknown_identity

    digest = str(getattr(cache, "identity_digest", "") or "")
    if is_unknown_identity(digest):
        digest = ""
    if is_unknown_identity(delineation_key):
        delineation_key = ""
    cpu = ""
    try:
        from delineation.cpu_class import cpu_class

        cpu = cpu_class()
    except (OSError, ValueError, TypeError, ImportError):
        cpu = ""
    return {
        "source_mtime": float(getattr(cache, "source_mtime", 0.0) or 0.0),
        "n_samples": int(getattr(cache, "n_samples", 0) or 0),
        "delineation_strategy": chosen,
        "delineator_identity_digest": digest,
        "delineation_key": str(delineation_key or ""),
        "cpu_class": cpu,
        "signal_id": str(signal_id or ""),
    }


def rule_cache_stamp_from_entry(entry: Any) -> dict[str, Any]:
    if entry is None:
        return {}
    store = getattr(entry, "store", None)
    return {
        "graph_mtime": float(getattr(store, "graph_mtime", 0.0) or getattr(entry, "graph_mtime", 0.0) or 0.0),
        "scripts_hash": str(getattr(entry, "scripts_hash", "") or ""),
        "patient_values_key": str(getattr(entry, "patient_values_key", "") or ""),
        "n_samples": int(getattr(entry, "n_samples", 0) or 0),
        "source_mtime": float(getattr(entry, "source_mtime", 0.0) or 0.0),
    }


__all__ = [
    "CHANGES_FILENAME",
    "SCOPE_FILENAME",
    "analysed_end_sample",
    "analysed_has_gaps",
    "clip_points_to_scope",
    "delineation_stamp_from_cache",
    "attach_failed_slots",
    "beat_alignment",
    "diagnoses_touched_by_math_diff",
    "math_outcome_changed",
    "failed_slot_rows",
    "format_changes_for_prompt",
    "format_failed_slots_for_prompt",
    "live_run_ready",
    "load_changes_since_last_run",
    "load_run_scope",
    "ranges_from_payload",
    "ranges_payload",
    "recorded_run_ready",
    "rule_cache_stamp_from_entry",
    "sample_in_ranges",
    "save_changes_since_last_run",
    "save_run_scope",
    "scoped_ranges",
    "snapshot_run_scope",
    "union_slot_range",
]
