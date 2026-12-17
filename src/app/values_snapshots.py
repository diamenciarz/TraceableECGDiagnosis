"""Math and corrected rule-card / ranking / timeline snapshots (STA-196 / WK6)."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from typing import Any, Mapping, Sequence

from app.reasoning_cache import (
    ReasoningCacheEntry,
    load_exact_entry,
    reasoning_cache_identity,
    save_reasoning_cache,
)
from symptom_detection.rule_cache import run_key_from_graph_path
from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.beat_values import beat_values

REASON_BEFORE_REASONING = "Available after the reasoning agent finishes"
REASON_MATH_CHANGED = "Math changed after reasoning. Run reasoning again to see corrections"


def plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return plain_value(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return plain_value(value.tolist())
        except Exception:
            pass
    return value


def math_run_id_for(case: Mapping[str, Any] | None) -> str:
    from reasoning.rerun import math_snapshot

    snap = math_snapshot(case)
    return hashlib.sha256(canonical_json(snap).encode("utf-8")).hexdigest()


def stub_case_from_visualization(
    visualization: list[dict[str, Any]] | None,
    ranking: list[dict[str, Any]] | None = None,
    peaks: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Case-shaped stand-in for a run with no case reads.

    Values are keyed by beat id through ``beat_values``; a list without ids stays
    unattributed and never becomes beats ``0..n-1``. ``peaks`` is the beat/peak
    list the ranking's ``active_r_peaks`` were taken from: a candidate's
    ``active_ordinals`` are the indexes of its active peaks in that list.
    """
    from reasoning.pack import iter_traces

    rules: dict[str, Any] = {}
    features: dict[str, Any] = {}
    for rule in visualization or []:
        if not isinstance(rule, Mapping):
            continue
        name = str(rule.get("rule_name") or "")
        if not name:
            continue
        raw = rule.get("value")
        outputs: dict[str, Any] = {}
        unattributed_outputs: list[Any] = []
        recording_output = None
        if isinstance(raw, list):
            split = beat_values(rule)
            for beat, value in split.attributed:
                outputs[str(beat)] = value
            unattributed_outputs = list(split.unattributed)
        elif raw is not None:
            recording_output = raw
        rules[name] = {
            "satisfied": bool(rule.get("satisfied")),
            "outputs": outputs,
            "recording_output": recording_output,
        }
        if unattributed_outputs:
            rules[name]["unattributed_outputs"] = unattributed_outputs
        for trace in iter_traces(dict(rule)):
            if not isinstance(trace, Mapping):
                continue
            node_id = str(trace.get("node_name") or "").strip()
            if not node_id:
                continue
            values: dict[str, float] = {}
            loose: list[float] = []
            value = trace.get("value")
            if isinstance(value, list):
                split = beat_values(trace)
                for beat, item in split.attributed:
                    if isinstance(item, (int, float)) and not isinstance(item, bool):
                        values[str(beat)] = float(item)
                loose = [
                    float(item)
                    for item in split.unattributed
                    if isinstance(item, (int, float)) and not isinstance(item, bool)
                ]
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                values["0"] = float(value)
            if not values and not loose:
                continue
            existing = features.get(node_id) if isinstance(features.get(node_id), dict) else {"values": {}}
            existing_values = existing.get("values") if isinstance(existing.get("values"), dict) else {}
            existing_values.update(values)
            entry: dict[str, Any] = {"values": existing_values}
            existing_loose = list(existing.get("unattributed_values") or []) + loose
            if existing_loose:
                entry["unattributed_values"] = existing_loose
            features[node_id] = entry
    candidates: list[dict[str, Any]] = []
    for item in ranking or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "")
        if not name:
            continue
        from reasoning.case_builder import math_status_from_rules

        active = list(item.get("active_r_peaks") or [])
        ordinals = {int(peak): index for index, peak in enumerate(peaks or [])}
        active_ordinals = sorted({ordinals[int(peak)] for peak in active if int(peak) in ordinals})
        linked = [
            rule
            for rule in (visualization or [])
            if isinstance(rule, Mapping)
            and name in [str(hit) for hit in (rule.get("resulting_diagnoses") or [])]
        ]
        candidates.append(
            {
                "id": name,
                "math_status": math_status_from_rules(active_ordinals, linked),
                "active_ordinals": active_ordinals,
            }
        )
    return {"reads": {"rules": rules, "features": features}, "candidates": candidates}


def math_run_id_for_results(
    case: Mapping[str, Any] | None,
    visualization: list[dict[str, Any]] | None = None,
    ranking: list[dict[str, Any]] | None = None,
    peaks: Sequence[int] | None = None,
) -> str:
    from reasoning.case_reads import case_reads

    if case is not None and case_reads(dict(case)):
        return math_run_id_for(case)
    return math_run_id_for(stub_case_from_visualization(visualization, ranking, peaks=peaks))


def empty_values_snapshot() -> dict[str, Any]:
    return {
        "math_run_id": "",
        "visualization": [],
        "ranking": [],
        "timeline": {},
    }


def make_values_snapshot(
    *,
    math_run_id: str,
    visualization: list[dict[str, Any]] | None,
    ranking: list[dict[str, Any]] | None,
    timeline: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "math_run_id": str(math_run_id or ""),
        "visualization": deepcopy(list(visualization or [])),
        "ranking": deepcopy(list(ranking or [])),
        "timeline": deepcopy(dict(timeline or {})),
    }


def snapshot_present(snap: Mapping[str, Any] | None) -> bool:
    if not isinstance(snap, Mapping) or not snap:
        return False
    if str(snap.get("math_run_id") or "").strip():
        return True
    if snap.get("visualization") or snap.get("ranking"):
        return True
    timeline = snap.get("timeline")
    return bool(isinstance(timeline, Mapping) and (timeline.get("diagnoses") or timeline.get("values")))


def refuse_reasoning_applied(entry: ReasoningCacheEntry | None) -> str | None:
    available, reason = corrections_switch_state(entry)
    if entry is None:
        return reason
    if snapshot_present(entry.math_values) or snapshot_present(entry.corrected_values):
        return None if available else reason
    if not entry.diagnoses and not getattr(entry, "rules", None):
        return REASON_BEFORE_REASONING
    return None


def corrections_switch_state(entry: ReasoningCacheEntry | None) -> tuple[bool, str]:
    if entry is None:
        return False, REASON_BEFORE_REASONING
    snap1 = entry.math_values if isinstance(entry.math_values, dict) else {}
    snap2 = entry.corrected_values if isinstance(entry.corrected_values, dict) else {}
    if not snapshot_present(snap2):
        return False, REASON_BEFORE_REASONING
    id1 = str(snap1.get("math_run_id") or "")
    id2 = str(snap2.get("math_run_id") or "")
    if not id1 or not id2 or id1 != id2:
        return False, REASON_MATH_CHANGED
    return True, ""


def rule_card_values(rule: Mapping[str, Any] | None) -> Any:
    payload = rule if isinstance(rule, Mapping) else {}
    return plain_value(
        {
            "satisfied": payload.get("satisfied"),
            "value": payload.get("value"),
            "beat_ids": payload.get("beat_ids"),
            "triggered_symptoms": payload.get("triggered_symptoms"),
        }
    )


def changed_rule_names(math_snap: Mapping[str, Any] | None, corr_snap: Mapping[str, Any] | None) -> set[str]:
    math_rules = {
        str(rule.get("rule_name") or ""): rule
        for rule in (math_snap or {}).get("visualization") or []
        if isinstance(rule, Mapping) and str(rule.get("rule_name") or "")
    }
    corr_rules = {
        str(rule.get("rule_name") or ""): rule
        for rule in (corr_snap or {}).get("visualization") or []
        if isinstance(rule, Mapping) and str(rule.get("rule_name") or "")
    }
    names = set(math_rules) | set(corr_rules)
    changed: set[str] = set()
    for name in names:
        if rule_card_values(math_rules.get(name)) != rule_card_values(corr_rules.get(name)):
            changed.add(name)
    return changed


def diagnoses_for_rules(visualization: list[Any], names: set[str]) -> set[str]:
    diagnoses: set[str] = set()
    for rule in visualization:
        if not isinstance(rule, Mapping):
            continue
        if str(rule.get("rule_name") or "") not in names:
            continue
        for item in rule.get("resulting_diagnoses") or []:
            text = str(item or "").strip()
            if text:
                diagnoses.add(text)
    return diagnoses


def apply_modified_flags(
    math_snap: Mapping[str, Any] | None,
    corr_snap: Mapping[str, Any] | None,
    *,
    visualization: list[dict[str, Any]],
    ranking: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    changed = changed_rule_names(math_snap, corr_snap)
    diagnoses = diagnoses_for_rules(list((math_snap or {}).get("visualization") or []) + list(visualization), changed)
    viz = deepcopy(visualization)
    rank = deepcopy(ranking)
    for rule in viz:
        if isinstance(rule, dict):
            rule["modified"] = str(rule.get("rule_name") or "") in changed
    for item in rank:
        if isinstance(item, dict):
            modified = str(item.get("name") or "") in diagnoses
            item["modified"] = modified
            if modified:
                item["source"] = "reasoning"
    return viz, rank


def clear_modified_flags(
    visualization: list[dict[str, Any]],
    ranking: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    viz = deepcopy(visualization)
    rank = deepcopy(ranking)
    for rule in viz:
        if isinstance(rule, dict):
            rule["modified"] = False
    for item in rank:
        if isinstance(item, dict):
            item["modified"] = False
    return viz, rank


def visualization_from_case(
    case: Mapping[str, Any] | None,
    base: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    from reasoning.case_reads import case_reads

    reads = case_reads(dict(case or {}))
    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    by_name: dict[str, dict[str, Any]] = {}
    for rule in base or []:
        if isinstance(rule, dict) and str(rule.get("rule_name") or ""):
            by_name[str(rule.get("rule_name"))] = deepcopy(rule)
    names: list[str] = list(by_name)
    for name in rules:
        if name not in names:
            names.append(str(name))
    out: list[dict[str, Any]] = []
    for name in names:
        row = rules.get(name) if isinstance(rules.get(name), dict) else {}
        item = by_name.get(name) or {
            "rule_name": name,
            "resulting_diagnoses": list((row or {}).get("diagnoses") or []),
            "aggregated": [],
            "per_hit": [],
            "triggered_symptoms": [],
        }
        if row:
            outputs = row.get("outputs") if isinstance(row.get("outputs"), dict) else {}
            if outputs:
                keys = sorted(outputs, key=lambda key: int(key) if str(key).isdigit() else 0)
                item["value"] = [outputs[key] for key in keys]
            elif row.get("recording_output") is not None:
                item["value"] = row.get("recording_output")
            item["satisfied"] = bool(row.get("satisfied"))
            if row.get("formula") and not item.get("formula"):
                item["formula"] = row.get("formula")
            diagnoses = list(row.get("diagnoses") or [])
            if diagnoses and not item.get("resulting_diagnoses"):
                item["resulting_diagnoses"] = diagnoses
        out.append(item)
    return out


def selected_corrections_view(
    entry: ReasoningCacheEntry,
    *,
    applied: str,
    math_visualization: list[dict[str, Any]],
    math_ranking: list[dict[str, Any]],
    math_timeline: Mapping[str, Any],
) -> dict[str, Any]:
    available, reason = corrections_switch_state(entry)
    want = str(applied or "math")
    if want == "reasoning" and available:
        snap2 = entry.corrected_values if isinstance(entry.corrected_values, dict) else {}
        visualization, ranking = apply_modified_flags(
            entry.math_values,
            snap2,
            visualization=list(snap2.get("visualization") or math_visualization),
            ranking=list(snap2.get("ranking") or math_ranking),
        )
        return {
            "applied": "reasoning",
            "visualization": visualization,
            "ranking": ranking,
            "timeline": dict(snap2.get("timeline") or math_timeline),
            "available": True,
            "reason": "",
        }
    if snapshot_present(entry.math_values):
        snap1 = entry.math_values if isinstance(entry.math_values, dict) else {}
        visualization = deepcopy(list(snap1.get("visualization") or math_visualization))
        ranking = deepcopy(list(snap1.get("ranking") or math_ranking))
        if snapshot_present(entry.corrected_values):
            changed = changed_rule_names(entry.math_values, entry.corrected_values)
            corr_viz = list((entry.corrected_values or {}).get("visualization") or [])
            ids_by_name = {
                str(rule.get("rule_name") or ""): list(rule.get("correction_entry_ids") or [])
                for rule in corr_viz
                if isinstance(rule, dict)
            }
            for rule in visualization:
                if not isinstance(rule, dict):
                    continue
                name = str(rule.get("rule_name") or "")
                rule["modified"] = name in changed
                rule["correction_entry_ids"] = ids_by_name.get(name, [])
        else:
            visualization, ranking = clear_modified_flags(visualization, ranking)
        return {
            "applied": "math",
            "visualization": visualization,
            "ranking": ranking,
            "timeline": dict(snap1.get("timeline") or math_timeline),
            "available": available,
            "reason": reason,
        }
    return {
        "applied": "math",
        "visualization": math_visualization,
        "ranking": math_ranking,
        "timeline": dict(math_timeline),
        "available": available,
        "reason": reason,
    }


def write_math_values_snapshot(
    signal_id: str,
    graph_relative_path: str,
    *,
    visualization: list[dict[str, Any]],
    ranking: list[dict[str, Any]],
    timeline: Mapping[str, Any],
    case: Mapping[str, Any] | None = None,
    peaks: Sequence[int] | None = None,
    entry: ReasoningCacheEntry,
) -> dict[str, Any]:
    """Store the math snapshot on ``entry``, the entry ``get_reasoning_cache`` returned.

    There is no blank entry: a snapshot without the inputs and the agent the
    entry was read under has no key to be saved under.
    """
    run_key = run_key_from_graph_path(graph_relative_path)
    stored = entry
    stored.graph_path = str(stored.graph_path or graph_relative_path)
    stored.signal_id = str(stored.signal_id or signal_id)
    run_id = math_run_id_for_results(case, visualization, ranking, peaks=peaks)
    snap = make_values_snapshot(
        math_run_id=run_id,
        visualization=visualization,
        ranking=ranking,
        timeline=timeline,
    )
    stored.math_values = snap
    save_reasoning_cache(signal_id, run_key, stored)
    return snap


def update_math_run_id(
    signal_id: str,
    graph_relative_path: str,
    case: Mapping[str, Any] | None,
    *,
    agent_version: str | None = None,
    strategy: str | None = None,
) -> str:
    run_id = math_run_id_for(case)
    run_key = run_key_from_graph_path(graph_relative_path)
    agent, resolved = reasoning_cache_identity(agent_version, strategy)
    entry = load_exact_entry(signal_id, graph_relative_path, agent_version=agent, strategy=resolved)
    if entry is None:
        return run_id
    snap = dict(entry.math_values or {})
    if not snapshot_present(snap) and not snap:
        return run_id
    snap["math_run_id"] = run_id
    entry.math_values = snap
    save_reasoning_cache(signal_id, run_key, entry)
    return run_id


def write_corrected_values_snapshot(
    signal_id: str,
    graph_relative_path: str,
    *,
    visualization: list[dict[str, Any]],
    ranking: list[dict[str, Any]],
    timeline: Mapping[str, Any],
    math_run_id: str,
    entry: ReasoningCacheEntry,
) -> dict[str, Any]:
    snap = make_values_snapshot(
        math_run_id=math_run_id,
        visualization=visualization,
        ranking=ranking,
        timeline=timeline,
    )
    entry.corrected_values = snap
    save_reasoning_cache(signal_id, run_key_from_graph_path(graph_relative_path), entry)
    return snap
