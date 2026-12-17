"""Compact case-file pack for Reasoning Agent V2 (no LLM)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from kb.display_names import default_display_name
from kb.node_history import load_node_history, reasoning_history_events
from kb.qualifier_context import (
    build_reasoning_context_pack,
    format_patient_context,
    incoming_math_tree,
    node_payload,
)
from kb.quote_spans import (
    copy_stated_figures,
    format_span_display,
    is_span_payload,
    spans_from,
)
from ecgpipeline.beat_values import beat_values
from reasoning.diagnosis_ranking import (
    expand_ranking_with_names,
    rank_diagnoses,
    rule_index_fraction,
    rule_is_recording_scoped,
    rule_truthy_beats,
)
from symptom_detection.ecg_features import unit_for_feature

_ST_DEVIATION_PREFIXES = (
    "ST_deviation_J_point",
    "ST_deviation_60ms",
    "ST_deviation_80ms",
)
FAMILY_TOKENS = ("NSTEMI", "STEMI", "MINOCA", "LBBB", "RBBB", "occlusion")
_SPLIT_TOKEN = re.compile(r"[^a-z0-9]+")

_NO_DIAGNOSES_NOTE = "Math stands; no Diagnosis nodes on the graph (no model call)."


def should_skip_reasoning_llm(pack: dict | None) -> bool:
    """True when the graph has no Diagnosis nodes — do not call the model."""
    if not isinstance(pack, dict):
        return False
    if not pack.get("has_diagnoses"):
        return True
    return not bool(pack.get("diagnoses"))


def build_case_pack(
    graph: nx.DiGraph,
    *,
    visualization: list[dict],
    ranking: list[dict] | None = None,
    beats: list[dict] | None = None,
    labels: dict | None = None,
    documents: list[dict] | None = None,
    node_history: dict | list | Path | str | None = None,
    signal_id: str = "",
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    fs: int | None = None,
    case_id: str = "",
) -> dict[str, Any]:
    visualization = [rule for rule in (visualization or []) if isinstance(rule, dict)]
    docs = normalize_documents(documents)
    patient = patient_from_labels(labels)
    patient_context = format_patient_context(patient)
    window = window_ordinals(beats, visualization)
    window_set = set(window)
    peak_map = peak_to_ordinal(beats)
    slot_indexes = slot_indexes_from_beats(beats)
    start_s, end_s = window_times(window_start_s, window_end_s, beats, fs)

    diagnosis_ids = _diagnosis_ids(graph)
    if not diagnosis_ids:
        allowed = _allowed_links(
            graph,
            diagnosis_ids=[],
            rules=[],
            features=[],
            qualifier_ids=[],
            patient=patient,
            patient_nodes=[],
            excerpts={},
            window=window,
        )
        case_file = _render_empty_case(
            signal_id=signal_id,
            window=window,
            start_s=start_s,
            end_s=end_s,
            patient=patient,
            documents=docs,
            slots=slot_indexes,
            case_id=case_id,
        )
        return {
            "has_diagnoses": False,
            "diagnoses": [],
            "families": [],
            "qualifiers": [],
            "qualifier_graph": "(no qualifiers)",
            "patient": patient,
            "patient_context": patient_context,
            "documents": docs,
            "allowed_links": allowed,
            "excerpts": {},
            "case_file": case_file,
            "citation_rule": "",
        }

    ranking_rows = expand_ranking_with_names(
        [dict(item) for item in ranking] if ranking is not None else rank_diagnoses(visualization),
        diagnosis_ids,
    )
    ordered_ids = _order_diagnoses(diagnosis_ids, ranking_rows)
    ranking_by_name = {str(item.get("name") or ""): item for item in ranking_rows}

    fired_rules = [
        str(rule.get("rule_name") or "")
        for rule in visualization
        if rule.get("satisfied") and rule.get("rule_name")
    ]
    true_ecg = true_ecg_names(graph, visualization)
    true_patients = true_patient_nodes(graph, patient, visualization)
    present_ids = _present_diagnosis_ids(
        ordered_ids,
        visualization,
        ranking_by_name,
        window_set,
        peak_map,
    )
    seed_pack = build_reasoning_context_pack(
        graph,
        candidate_diagnoses=present_ids,
        fired_rules=fired_rules,
        true_symptoms=true_ecg,
        patient_context=patient_context,
        true_ecg=true_ecg,
        true_patients=true_patients,
    )
    active_qualifiers = list(seed_pack.get("qualifiers") or [])
    active_ids = {str(item.get("id")) for item in active_qualifiers if item.get("id")}

    diagnoses: list[dict[str, Any]] = []
    cited_features: list[str] = []
    cited_rules: list[str] = []
    pack_nodes: set[str] = set(ordered_ids)
    pack_nodes.update(true_patients)
    pack_nodes.update(active_ids)

    for dx_id in ordered_ids:
        tree = incoming_math_tree(graph, dx_id)
        pack_nodes.update(tree)
        rank_row = ranking_by_name.get(dx_id) or {}
        rules_for = [
            rule
            for rule in visualization
            if dx_id in [str(name) for name in (rule.get("resulting_diagnoses") or [])]
        ]
        active_ordinals = _diagnosis_active_ordinals(
            dx_id, rules_for, window_set, rank_row, peak_map
        )
        inactive_ordinals = [o for o in window if o not in set(active_ordinals)]
        rule_summaries = [
            _rule_summary(graph, rule, window_set) for rule in rules_for if rule.get("rule_name")
        ]
        cited_rules.extend(item["id"] for item in rule_summaries)
        features = _feature_summaries(graph, rules_for, window_set)
        cited_features.extend(item["id"] for item in features)
        for item in features:
            pack_nodes.add(item["id"])
        for item in rule_summaries:
            pack_nodes.add(item["id"])
        dx_qualifiers = [
            item
            for item in active_qualifiers
            if any(target in tree or target == dx_id for target in (item.get("qualifies") or []))
        ]
        inactive_related = sorted(
            qid
            for qid in _related_qualifiers(graph, tree)
            if qid not in active_ids
        )
        diagnoses.append(
            {
                "id": dx_id,
                "label": _display_name(graph, dx_id),
                "active_ordinals": active_ordinals,
                "inactive_ordinals": inactive_ordinals,
                "concurrent_support": int(rank_row.get("concurrent_support") or 0),
                "index_fraction": float(rank_row.get("index_fraction") or 0.0),
                "rules": rule_summaries,
                "qualifiers": dx_qualifiers,
                "inactive_qualifiers": inactive_related,
                "features": features,
            }
        )

    families, other_ids = _group_families(graph, ordered_ids, visualization, active_ids)
    events = _history_events(node_history)
    excerpts = collect_excerpts(events, pack_nodes)
    allowed = _allowed_links(
        graph,
        diagnosis_ids=ordered_ids,
        rules=cited_rules,
        features=cited_features,
        qualifier_ids=sorted(active_ids | {qid for dx in diagnoses for qid in dx["inactive_qualifiers"]}),
        patient=patient,
        patient_nodes=true_patients,
        excerpts=excerpts,
        window=window,
    )
    case_file = render_case_file(
        graph,
        signal_id=signal_id,
        window=window,
        start_s=start_s,
        end_s=end_s,
        patient=patient,
        documents=docs,
        diagnoses=diagnoses,
        slots=slot_indexes,
        families=families,
        other_ids=other_ids,
        excerpts=excerpts,
        case_id=case_id,
    )
    return {
        "has_diagnoses": True,
        "diagnoses": diagnoses,
        "families": families,
        "qualifiers": active_qualifiers,
        "qualifier_graph": str(seed_pack.get("qualifier_graph") or ""),
        "patient": patient,
        "patient_context": patient_context,
        "documents": docs,
        "allowed_links": allowed,
        "excerpts": excerpts,
        "case_file": case_file,
        "citation_rule": str(seed_pack.get("citation_rule") or ""),
    }


def format_ordinal_ranges(ordinals: Iterable[int]) -> str:
    nums = sorted({int(o) for o in ordinals})
    if not nums:
        return "(none)"
    parts: list[str] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        parts.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = n
    parts.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(parts)


def _diagnosis_ids(graph: nx.DiGraph) -> list[str]:
    return [str(node) for node, data in graph.nodes(data=True) if data.get("type") == "Diagnosis"]


def _display_name(graph: nx.DiGraph, node_id: str) -> str:
    if graph.has_node(node_id):
        raw = graph.nodes[node_id].get("Name")
        if raw:
            text = str(raw).strip()
            if text:
                return text
    return default_display_name(node_id) or str(node_id)


def _edge_rel(graph: nx.DiGraph, source: str, target: str) -> str | None:
    data = graph.get_edge_data(source, target) or {}
    if isinstance(data, dict) and 0 in data and isinstance(data[0], dict):
        data = data[0]
    return data.get("relationship") if isinstance(data, dict) else None


def _is_st_deviation_id(node_id: str) -> bool:
    return any(str(node_id).startswith(prefix) for prefix in _ST_DEVIATION_PREFIXES)


def is_numeric_value(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    return isinstance(value, (int, float))


def _fmt_num(value: float) -> str:
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _fmt_stats(stats: dict[str, float], unit: str) -> str:
    unit_s = f" {unit}" if unit else ""
    lo, hi, mean = stats["min"], stats["max"], stats["mean"]
    span = f"{_fmt_num(lo)}{_fmt_stats_range(hi, lo)}{unit_s}"
    return f"{span} (mean {_fmt_num(mean)})"


def _fmt_stats_range(hi: float, lo: float) -> str:
    if hi == lo:
        return ""
    return f"-{_fmt_num(hi)}"


def stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "min": float(min(values)),
        "max": float(max(values)),
        "mean": float(sum(values) / len(values)),
    }


def iter_traces(rule: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for trace in rule.get("triggered_symptoms") or []:
        if isinstance(trace, dict):
            yield from _walk_trace(trace)


def _walk_trace(trace: dict[str, Any]) -> Iterable[dict[str, Any]]:
    yield trace
    for child in trace.get("components") or []:
        if isinstance(child, dict):
            yield from _walk_trace(child)


def trace_pairs(trace: dict[str, Any]) -> list[tuple[int, Any]]:
    """Beat-attributed ``(beat_id, value)`` pairs; a value list without beat ids is not beats.

    A scalar value is still read as beat 0 (a recording-level patient input; pinned by
    tests/reasoning/test_caseB_st_deviation_score_evaluable.py). That is a scalar, not a
    value list, so it is outside STA-464.
    """
    values = trace.get("value")
    if values is not None and not isinstance(values, list):
        return [(0, values)]
    return list(beat_values(trace).attributed)


def window_ordinals(beats: list[dict] | None, visualization: list[dict]) -> list[int]:
    if beats:
        out: list[int] = []
        for index, beat in enumerate(beats):
            if isinstance(beat, dict) and beat.get("ordinal") is not None:
                try:
                    out.append(int(beat["ordinal"]))
                    continue
                except (TypeError, ValueError):
                    pass
            out.append(index)
        return out
    max_id = -1
    for rule in visualization:
        for raw in rule.get("beat_ids") or []:
            try:
                max_id = max(max_id, int(raw))
            except (TypeError, ValueError):
                continue
        for beat, _value in beat_values(rule).attributed:
            max_id = max(max_id, beat)
        for trace in iter_traces(rule):
            for raw in trace.get("beat_ids") or []:
                try:
                    max_id = max(max_id, int(raw))
                except (TypeError, ValueError):
                    continue
    return list(range(max_id + 1)) if max_id >= 0 else []


def peak_to_ordinal(beats: list[dict] | None) -> dict[int, int]:
    mapping: dict[int, int] = {}
    if not beats:
        return mapping
    for index, beat in enumerate(beats):
        if not isinstance(beat, dict):
            continue
        try:
            ordinal = int(beat["ordinal"]) if beat.get("ordinal") is not None else index
        except (TypeError, ValueError):
            ordinal = index
        peak = beat.get("r_peak_sample")
        if peak is None:
            continue
        try:
            mapping[int(peak)] = ordinal
        except (TypeError, ValueError):
            continue
    return mapping


def _beat_time_s(beat: dict[str, Any], fs: int | None) -> float | None:
    if beat.get("time_s") is not None:
        try:
            return float(beat["time_s"])
        except (TypeError, ValueError):
            pass
    peak = beat.get("r_peak_sample")
    if peak is not None and fs:
        try:
            return float(peak) / float(fs)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    return None


def window_times(
    window_start_s: float | None,
    window_end_s: float | None,
    beats: list[dict] | None,
    fs: int | None,
) -> tuple[float | None, float | None]:
    if window_start_s is not None and window_end_s is not None:
        return float(window_start_s), float(window_end_s)
    times = [_beat_time_s(beat, fs) for beat in (beats or []) if isinstance(beat, dict)]
    present = [t for t in times if t is not None]
    if not present:
        return window_start_s, window_end_s
    start = float(window_start_s) if window_start_s is not None else min(present)
    end = float(window_end_s) if window_end_s is not None else max(present)
    return start, end


def patient_from_labels(labels: dict | None) -> dict[str, Any]:
    """Patient fields for a case pack.

    ``patient_values`` is the rule subject: the cached LLM assignment with
    clinician overrides already applied. label.json and context text are not read.
    """
    if not isinstance(labels, dict):
        return {}
    raw = labels.get("patient_values")
    if not isinstance(raw, dict):
        return {}
    fields: dict[str, Any] = {}
    for key, value in raw.items():
        name = str(key).strip()
        if not name or name.lower() == "documents":
            continue
        if value is None or isinstance(value, (dict, list, tuple)):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        fields[name] = value.strip() if isinstance(value, str) else value
    return fields


def normalize_documents(documents: list[dict] | None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not documents:
        return out
    for item in documents:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        link = str(item.get("link") or "").strip()
        if not name and not link:
            continue
        out.append({"name": name or link, "link": link})
    return out


def true_ecg_names(graph: nx.DiGraph, visualization: list[dict]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for rule in visualization:
        if not rule.get("satisfied"):
            continue
        for trace in iter_traces(rule):
            name = str(trace.get("node_name") or "")
            if not name or name in seen:
                continue
            node_type = graph.nodes[name].get("type") if graph.has_node(name) else None
            if node_type in {"Patient", "Rule", "Diagnosis", "Qualifier"}:
                continue
            seen.add(name)
            names.append(name)
    return names


def _patients_available_in_traces(visualization: list[dict[str, Any]] | None) -> list[str]:
    """Derived Patient nodes whose formula already evaluated as available."""
    found: list[str] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        source = str(node.get("source") or "")
        name = str(node.get("node_name") or "")
        if name and node.get("available") and source in {"patient", "patient_formula"}:
            if name not in seen:
                seen.add(name)
                found.append(name)
        walk(node.get("components"))
        walk(node.get("triggered_symptoms"))

    for rule in visualization or []:
        if isinstance(rule, dict):
            walk(rule)
    return found


def true_patient_nodes(
    graph: nx.DiGraph,
    patient: dict[str, Any],
    visualization: list[dict[str, Any]] | None = None,
) -> list[str]:
    keys = {str(key).lower() for key in patient}
    out: list[str] = []
    seen: set[str] = set()
    for node, data in graph.nodes(data=True):
        if data.get("type") != "Patient":
            continue
        subject_key = str(data.get("subject_key") or node)
        matched = (
            str(node) in patient
            or subject_key in patient
            or str(node).lower() in keys
            or subject_key.lower() in keys
        )
        if matched and str(node) not in seen:
            seen.add(str(node))
            out.append(str(node))
    for name in _patients_available_in_traces(visualization):
        if name not in seen and graph.has_node(name) and graph.nodes[name].get("type") == "Patient":
            seen.add(name)
            out.append(name)
    return out


def _order_diagnoses(diagnosis_ids: list[str], ranking: list[dict[str, Any]]) -> list[str]:
    known = set(diagnosis_ids)
    ordered: list[str] = []
    seen: set[str] = set()
    for item in ranking:
        name = str(item.get("name") or "")
        if name in known and name not in seen:
            ordered.append(name)
            seen.add(name)
    for name in diagnosis_ids:
        if name not in seen:
            ordered.append(name)
    return ordered


def _rule_window_ordinals(rule: dict[str, Any], window: set[int]) -> set[int]:
    ids: list[int] = []
    for raw in rule.get("beat_ids") or []:
        try:
            ids.append(int(raw))
        except (TypeError, ValueError):
            continue
    if ids:
        return {item for item in ids if item in window}
    attributed = {beat for beat, _value in beat_values(rule).attributed}
    if attributed:
        return {beat for beat in attributed if beat in window}
    return set(window)


def _recording_rule_present(rule: dict[str, Any]) -> bool:
    if not isinstance(rule, dict) or not rule_is_recording_scoped(rule):
        return False
    if rule.get("satisfied"):
        return True
    value = rule.get("value")
    if isinstance(value, bool):
        return value
    return False


def _present_diagnosis_ids(
    ordered_ids: list[str],
    visualization: list[dict[str, Any]],
    ranking_by_name: dict[str, dict[str, Any]],
    window_set: set[int],
    peak_map: dict[int, int],
) -> list[str]:
    """Diagnoses the math found present, including recording-level fired rules."""
    present: list[str] = []
    for dx_id in ordered_ids:
        rank_row = ranking_by_name.get(dx_id) or {}
        rules_for = [
            rule
            for rule in visualization
            if dx_id in [str(name) for name in (rule.get("resulting_diagnoses") or [])]
        ]
        active_ordinals = _diagnosis_active_ordinals(
            dx_id, rules_for, window_set, rank_row, peak_map
        )
        if active_ordinals or any(_recording_rule_present(rule) for rule in rules_for):
            present.append(dx_id)
    return present


def _diagnosis_active_ordinals(
    diagnosis_id: str,
    rules: list[dict[str, Any]],
    window: set[int],
    ranking_entry: dict[str, Any],
    peak_map: dict[int, int],
) -> list[int]:
    active: set[int] = set()
    for rule in rules:
        if not rule.get("satisfied"):
            continue
        active.update(ordinal for ordinal in rule_truthy_beats(rule) if ordinal in window)
    if active:
        return sorted(active)
    for peak in ranking_entry.get("active_r_peaks") or []:
        try:
            peak_i = int(peak)
        except (TypeError, ValueError):
            continue
        if peak_i in peak_map and peak_map[peak_i] in window:
            active.add(peak_map[peak_i])
        elif peak_i in window:
            active.add(peak_i)
    return sorted(active)


def _rule_summary(graph: nx.DiGraph, rule: dict[str, Any], window: set[int]) -> dict[str, Any]:
    rule_id = str(rule.get("rule_name") or "")
    true_beats = {ordinal for ordinal in rule_truthy_beats(rule) if ordinal in window}
    false_beats = _rule_window_ordinals(rule, window) - true_beats
    return {
        "id": rule_id,
        "label": _display_name(graph, rule_id),
        "satisfied": bool(rule.get("satisfied")),
        "true_ordinals": sorted(true_beats),
        "false_ordinals": sorted(false_beats),
        "index_fraction": float(rule_index_fraction(rule)),
    }


def is_cited_ecg(graph: nx.DiGraph, node_id: str) -> bool:
    if _is_st_deviation_id(node_id):
        return True
    return bool(graph.has_node(node_id) and graph.nodes[node_id].get("type") == "ECG")


def _feature_unit(graph: nx.DiGraph, node_id: str, trace: dict[str, Any]) -> str:
    defined = unit_for_feature(node_id)
    if defined:
        return defined
    for source in (trace, graph.nodes[node_id] if graph.has_node(node_id) else {}):
        if not isinstance(source, dict):
            continue
        unit = source.get("unit")
        if unit:
            return str(unit)
    return ""


def _feature_summaries(
    graph: nx.DiGraph,
    rules: list[dict[str, Any]],
    window: set[int],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for rule in rules:
        true_beats = {ordinal for ordinal in rule_truthy_beats(rule) if ordinal in window}
        rule_ordinals = _rule_window_ordinals(rule, window)
        false_beats = (rule_ordinals or window) - true_beats
        rule_id = str(rule.get("rule_name") or "")
        for trace in iter_traces(rule):
            node_id = str(trace.get("node_name") or "")
            if not node_id or not is_cited_ecg(graph, node_id):
                continue
            key = (rule_id, node_id)
            if key in seen:
                continue
            pairs = [
                (ordinal, value)
                for ordinal, value in trace_pairs(trace)
                if ordinal in window and is_numeric_value(value)
            ]
            if not pairs:
                continue
            seen.add(key)
            true_vals = [float(value) for ordinal, value in pairs if ordinal in true_beats]
            false_vals = [float(value) for ordinal, value in pairs if ordinal in false_beats]
            out.append(
                {
                    "id": node_id,
                    "label": _display_name(graph, node_id),
                    "rule_id": rule_id,
                    "unit": _feature_unit(graph, node_id, trace),
                    "true_ordinals": sorted({ordinal for ordinal, _ in pairs if ordinal in true_beats}),
                    "false_ordinals": sorted({ordinal for ordinal, _ in pairs if ordinal in false_beats}),
                    "true": stats(true_vals),
                    "false": stats(false_vals),
                }
            )
    return out


def _related_qualifiers(graph: nx.DiGraph, tree: set[str]) -> set[str]:
    related: set[str] = set()
    for node, data in graph.nodes(data=True):
        if data.get("type") != "Qualifier":
            continue
        payload = node_payload(graph, node)
        if any(target in tree for target in payload.get("qualifies") or []):
            related.add(str(node))
            continue
        if any(source in tree for source in payload.get("triggered_by") or []):
            related.add(str(node))
    return related


def _name_tokens(node_id: str, label: str) -> set[str]:
    parts = {part for part in _SPLIT_TOKEN.split(f"{node_id} {label}".lower()) if part}
    return {token for token in FAMILY_TOKENS if token.lower() in parts}


def _all_pairs(items: list[str]) -> list[tuple[str, str]]:
    return [(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items))]


def _family_pairs(
    graph: nx.DiGraph,
    diagnosis_ids: list[str],
    visualization: list[dict],
    active_qualifier_ids: set[str],
) -> list[tuple[str, str]]:
    idset = set(diagnosis_ids)
    pairs: list[tuple[str, str]] = []
    for source, target in graph.edges():
        if source in idset and target in idset:
            pairs.append((str(source), str(target)))
    for node, data in graph.nodes(data=True):
        if data.get("type") != "Rule":
            continue
        hits = [
            str(succ)
            for succ in graph.successors(node)
            if succ in idset and _edge_rel(graph, node, succ) in (None, "results_in")
        ]
        pairs.extend(_all_pairs(list(dict.fromkeys(hits))))
    for rule in visualization:
        hits = [
            str(name)
            for name in (rule.get("resulting_diagnoses") or [])
            if str(name) in idset
        ]
        pairs.extend(_all_pairs(list(dict.fromkeys(hits))))
    for qid in active_qualifier_ids:
        payload = node_payload(graph, qid) if graph.has_node(qid) else {}
        hits = [str(target) for target in payload.get("qualifies") or [] if target in idset]
        pairs.extend(_all_pairs(list(dict.fromkeys(hits))))
    token_map: dict[str, list[str]] = {}
    for dx_id in diagnosis_ids:
        for token in _name_tokens(dx_id, _display_name(graph, dx_id)):
            token_map.setdefault(token, []).append(dx_id)
    for members in token_map.values():
        pairs.extend(_all_pairs(list(dict.fromkeys(members))))
    return pairs


def _union_components(ids: list[str], pairs: list[tuple[str, str]]) -> list[list[str]]:
    parent = {item: item for item in ids}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        if left not in parent or right not in parent:
            return
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            parent[root_r] = root_l

    for left, right in pairs:
        union(str(left), str(right))
    groups: dict[str, list[str]] = {}
    for item in ids:
        groups.setdefault(find(item), []).append(item)
    return list(groups.values())


def _family_title(graph: nx.DiGraph, members: list[str]) -> str:
    token_sets = [_name_tokens(member, _display_name(graph, member)) for member in members]
    shared = set.intersection(*token_sets) if token_sets else set()
    for token in FAMILY_TOKENS:
        if token in shared:
            return token
    labels = [_display_name(graph, member) for member in members]
    return " / ".join(labels[:3])


def _group_families(
    graph: nx.DiGraph,
    diagnosis_ids: list[str],
    visualization: list[dict],
    active_qualifier_ids: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    components = _union_components(
        diagnosis_ids,
        _family_pairs(graph, diagnosis_ids, visualization, active_qualifier_ids),
    )
    families: list[dict[str, Any]] = []
    other: list[str] = []
    for group in components:
        if len(group) >= 2:
            families.append({"title": _family_title(graph, group), "diagnoses": group})
        else:
            other.extend(group)
    return families, other


def _history_events(node_history: dict | list | Path | str | None) -> list[dict[str, Any]]:
    if node_history is None:
        return []
    if isinstance(node_history, (str, Path)):
        try:
            payload = load_node_history(Path(node_history))
        except (OSError, TypeError, ValueError):
            return []
        return reasoning_history_events(payload)
    return reasoning_history_events(node_history)


def collect_excerpts(
    events: list[dict[str, Any]],
    pack_nodes: set[str],
) -> dict[str, list[dict[str, Any]]]:
    excerpts: dict[str, list[dict[str, Any]]] = {}
    seen: dict[str, set[tuple[str, str]]] = {}
    for event in events:
        node = str(event.get("node") or "")
        if not node or node not in pack_nodes:
            continue
        quotes = event.get("quotes") or []
        rows: list[tuple[str, str, bool, list[dict[str, str]] | None]] = []
        if is_span_payload(quotes):
            for span in spans_from(quotes):
                rows.append(
                    (
                        str(span.get("section_id") or ""),
                        format_span_display(span),
                        span.get("states_certainty") is True,
                        copy_stated_figures(span.get("stated_figures")),
                    )
                )
        for sid, text, flagged, figures in rows:
            if not text:
                continue
            stamp = (sid, text)
            used = seen.setdefault(node, set())
            if stamp in used:
                continue
            used.add(stamp)
            row: dict[str, Any] = {"source_id": sid, "sentence": text}
            if flagged:
                row["states_certainty"] = True
            if figures:
                row["stated_figures"] = figures
            excerpts.setdefault(node, []).append(row)
    return excerpts


def _add_link(
    links: list[dict[str, str]],
    seen: set[tuple[str, str]],
    scheme: str,
    identifier: str,
    label: str,
) -> None:
    key = (scheme, identifier)
    if not identifier or key in seen:
        return
    seen.add(key)
    links.append(
        {
            "scheme": scheme,
            "id": identifier,
            "label": label or identifier,
            "href": f"{scheme}:{identifier}",
        }
    )


def _allowed_links(
    graph: nx.DiGraph,
    *,
    diagnosis_ids: list[str],
    rules: list[str],
    features: list[str],
    qualifier_ids: list[str],
    patient: dict[str, Any],
    patient_nodes: list[str],
    excerpts: dict[str, list[dict[str, Any]]],
    window: list[int],
) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for dx_id in diagnosis_ids:
        _add_link(links, seen, "node", dx_id, _display_name(graph, dx_id))
    for rule_id in dict.fromkeys(rules):
        _add_link(links, seen, "rule", rule_id, _display_name(graph, rule_id))
        _add_link(links, seen, "node", rule_id, _display_name(graph, rule_id))
    for feat_id in dict.fromkeys(features):
        _add_link(links, seen, "feature", feat_id, _display_name(graph, feat_id))
        _add_link(links, seen, "node", feat_id, _display_name(graph, feat_id))
    for qid in dict.fromkeys(qualifier_ids):
        payload = node_payload(graph, qid) if graph.has_node(qid) else {}
        label = str(payload.get("description") or payload.get("text") or _display_name(graph, qid))
        _add_link(links, seen, "node", qid, label)
        for source_id in payload.get("sources") or []:
            _add_link(links, seen, "source", str(source_id), str(source_id))
        quote = payload.get("quote") or []
        if is_span_payload(quote):
            for span in spans_from(quote):
                source_id = str(span.get("section_id") or "")
                _add_link(links, seen, "source", source_id, source_id)
                _add_link(links, seen, "quote", source_id, format_span_display(span))
    for node_id in patient_nodes:
        _add_link(links, seen, "node", node_id, _display_name(graph, node_id))
    for field, value in patient.items():
        _add_link(links, seen, "patient", str(field), default_display_name(str(field)) or str(field))
        _ = value
    for rows in excerpts.values():
        for row in rows:
            source_id = str(row.get("source_id") or "")
            sentence = str(row.get("sentence") or "")
            _add_link(links, seen, "source", source_id, source_id)
            _add_link(links, seen, "quote", source_id, sentence or f"Quote ({source_id})")
    for ordinal in window:
        _add_link(links, seen, "beat", str(ordinal), f"Beat {ordinal}")
    return links


def _patient_line(patient: dict[str, Any]) -> str:
    if not patient:
        return "(none)"
    return "; ".join(f"{key} {value}" for key, value in patient.items())


def _documents_line(documents: list[dict[str, str]]) -> str:
    names = [item["name"] for item in documents if item.get("name")]
    return ", ".join(names) if names else "(none)"


def slot_indexes_from_beats(beats: list[dict] | None) -> list[int]:
    slots: list[int] = []
    for beat in beats or []:
        if not isinstance(beat, dict) or beat.get("slot_index") is None:
            continue
        try:
            index = int(beat["slot_index"])
        except (TypeError, ValueError):
            continue
        if index not in slots:
            slots.append(index)
    return slots


def _window_line(
    window: list[int],
    start_s: float | None,
    end_s: float | None,
    slots: list[int] | None = None,
) -> str:
    n_beats = len(window)
    beat_word = "beat" if n_beats == 1 else "beats"
    ordinals = f"ordinals {format_ordinal_ranges(window)}" if window else "no beats"
    prefix = f"slots {format_ordinal_ranges(slots)} · " if slots else ""
    if start_s is not None and end_s is not None:
        return f"{prefix}{start_s:.1f}-{end_s:.1f} s · {n_beats} {beat_word} ({ordinals})"
    return f"{prefix}{n_beats} {beat_word} ({ordinals})"


def _recording_heading(signal_id: str, case_id: str = "") -> str:
    shown = str(case_id or signal_id or "").strip() or "(unknown)"
    return f"Recording: {shown}"


def _render_empty_case(
    *,
    signal_id: str,
    window: list[int],
    start_s: float | None,
    end_s: float | None,
    patient: dict[str, Any],
    documents: list[dict[str, str]],
    slots: list[int] | None = None,
    case_id: str = "",
) -> str:
    lines = ["# Case"]
    lines.append(_recording_heading(signal_id, case_id))
    lines.append(f"Window: {_window_line(window, start_s, end_s, slots)}")
    lines.append(f"Patient: {_patient_line(patient)}")
    lines.append(f"Documents: {_documents_line(documents)}")
    lines.append("")
    lines.append(_NO_DIAGNOSES_NOTE)
    return "\n".join(lines)


def _math_line(dx: dict[str, Any]) -> str:
    active = dx.get("active_ordinals") or []
    inactive = dx.get("inactive_ordinals") or []
    if not active:
        return "Math: inactive"
    line = f"Math: active on beats {format_ordinal_ranges(active)}"
    if inactive:
        line += f"; inactive {format_ordinal_ranges(inactive)}"
    return line


def _rules_line(dx: dict[str, Any]) -> str:
    rules = dx.get("rules") or []
    if not rules:
        return "Rules: (none)"
    parts: list[str] = []
    for rule in rules:
        flag = "satisfied" if rule.get("satisfied") else "unsatisfied"
        true_s = format_ordinal_ranges(rule.get("true_ordinals") or [])
        false_s = format_ordinal_ranges(rule.get("false_ordinals") or [])
        frac = float(rule.get("index_fraction") or 0.0)
        extra = f"; true {true_s}; false {false_s}; index {frac:.2f}"
        support = dx.get("concurrent_support")
        if support:
            extra += f"; concurrent {int(support)}"
        parts.append(f"{rule['id']} {flag}{extra}")
    return "Rules: " + "; ".join(parts)


def _qualifiers_block(dx: dict[str, Any]) -> list[str]:
    active = dx.get("qualifiers") or []
    inactive = dx.get("inactive_qualifiers") or []
    lines: list[str] = []
    if not active:
        lines.append("(no active qualifiers)")
    else:
        lines.append("Qualifiers (active):")
        for item in active:
            activation = item.get("activation") or "?"
            text = str(item.get("text") or item.get("description") or "").strip()
            qualifies = ", ".join(str(t) for t in (item.get("qualifies") or []))
            bit = f"- [{activation}] {item.get('id')}"
            if text:
                bit += f": {text}"
            if qualifies:
                bit += f" (qualifies {qualifies})"
            lines.append(bit)
    if inactive:
        listed = ", ".join(f"{qid} (inactive, not in play)" for qid in inactive)
        lines.append(f"Qualifiers (inactive): {listed}")
    return lines


def _features_block(dx: dict[str, Any]) -> list[str]:
    features = dx.get("features") or []
    if not features:
        return []
    lines = ["Features:"]
    for feat in features:
        label = feat.get("label") or feat.get("id")
        unit = str(feat.get("unit") or "")
        chunks: list[str] = []
        true_ords = feat.get("true_ordinals") or []
        false_ords = feat.get("false_ordinals") or []
        if feat.get("true") and true_ords:
            chunks.append(
                f"true beats {format_ordinal_ranges(true_ords)} → {_fmt_stats(feat['true'], unit)}"
            )
        if feat.get("false") and false_ords:
            chunks.append(
                f"false beats {format_ordinal_ranges(false_ords)} → {_fmt_stats(feat['false'], unit)}"
            )
        if chunks:
            lines.append(f"- {label}: " + "; ".join(chunks))
        else:
            lines.append(f"- {label}")
    return lines


def _excerpts_block(dx_id: str, dx: dict[str, Any], excerpts: dict[str, list[dict[str, Any]]]) -> list[str]:
    node_ids = [dx_id]
    node_ids.extend(rule["id"] for rule in dx.get("rules") or [])
    node_ids.extend(item["id"] for item in dx.get("qualifiers") or [])
    node_ids.extend(item["id"] for item in dx.get("features") or [])
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for node_id in node_ids:
        for row in excerpts.get(node_id) or []:
            stamp = (node_id, row.get("source_id") or "", row.get("sentence") or "")
            if stamp in seen:
                continue
            seen.add(stamp)
            rows.append({"node": node_id, **row})
    if not rows:
        return []
    lines = ["Excerpts:"]
    for row in rows:
        lines.append(f"- {row['source_id']}: {row['sentence']}")
    return lines


def _render_diagnosis(
    graph: nx.DiGraph,
    dx: dict[str, Any],
    excerpts: dict[str, list[dict[str, Any]]],
) -> list[str]:
    dx_id = str(dx["id"])
    lines = [f"## {dx_id}"]
    label = dx.get("label") or _display_name(graph, dx_id)
    if label and label != dx_id:
        lines.append(f"Label: {label}")
    lines.append(_math_line(dx))
    lines.append(_rules_line(dx))
    lines.extend(_qualifiers_block(dx))
    lines.extend(_features_block(dx))
    lines.extend(_excerpts_block(dx_id, dx, excerpts))
    return lines


def render_case_file(
    graph: nx.DiGraph,
    *,
    signal_id: str,
    window: list[int],
    start_s: float | None,
    end_s: float | None,
    patient: dict[str, Any],
    documents: list[dict[str, str]],
    diagnoses: list[dict[str, Any]],
    families: list[dict[str, Any]],
    other_ids: list[str],
    excerpts: dict[str, list[dict[str, Any]]],
    slots: list[int] | None = None,
    case_id: str = "",
) -> str:
    by_id = {dx["id"]: dx for dx in diagnoses}
    lines = ["# Case"]
    lines.append(_recording_heading(signal_id, case_id))
    lines.append(f"Window: {_window_line(window, start_s, end_s, slots)}")
    lines.append(f"Patient: {_patient_line(patient)}")
    lines.append(f"Documents: {_documents_line(documents)}")
    review_notes = str(graph.graph.get("review_notes") or "").strip()
    if review_notes:
        lines.append("")
        lines.append("# Literature notes")
        lines.append(review_notes)
    for family in families:
        lines.append("")
        lines.append(f"# Family: {family['title']}")
        for dx_id in family["diagnoses"]:
            dx = by_id.get(dx_id)
            if dx is None:
                continue
            lines.append("")
            lines.extend(_render_diagnosis(graph, dx, excerpts))
    if other_ids:
        lines.append("")
        lines.append("# Other diagnoses")
        for dx_id in other_ids:
            dx = by_id.get(dx_id)
            if dx is None:
                continue
            lines.append("")
            lines.extend(_render_diagnosis(graph, dx, excerpts))
    return "\n".join(lines).strip() + "\n"
