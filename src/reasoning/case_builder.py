"""Build the frozen ``case`` store for one recording slot (STA-114 / R4)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import networkx as nx

from ecgpipeline.content_hash import NO_QRS_STATUS
from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS, DELINEATION_OK_STATUS
from ecgpipeline.beat_values import beat_values
from reasoning.diagnosis_ranking import rule_is_recording_scoped, rule_truthy_beats
from reasoning.pack import (
    is_cited_ecg,
    iter_traces,
    normalize_documents,
    patient_from_labels,
    peak_to_ordinal,
    slot_indexes_from_beats,
    trace_pairs,
    window_ordinals,
    window_times,
    build_case_pack,
)
from reasoning.case_reads import _rule_formula, case_reads, split_feature_id
from symptom_detection.formula_engine import FormulaRejected, check_formula
from reasoning.refs import canonicalize_lead
CASE_SCHEMA_VERSION = 1

RULE_STATUS_FIRED = "fired"
RULE_STATUS_NOT_FIRED = "not_fired"
RULE_STATUS_NOT_EVALUABLE = "not_evaluable"

MATH_STATUS_PRESENT = "present"
MATH_STATUS_ABSENT = "absent"
MATH_STATUS_PENDING = "pending"
MATH_STATUS_UNKNOWN = "unknown"
MATH_STATUS_UNKNOWN_NO_RULE = "unknown (no rule)"


def build_case_store(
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
    graph_path: str | Path | None = None,
    delineation_status: str | None = None,
    case_id: str = "",
) -> dict[str, Any]:
    """Assemble evaluability-first case inputs for ``ReasoningRunState``."""
    viz = [rule for rule in (visualization or []) if isinstance(rule, dict)]
    if beats is not None and len(beats) == 0:
        window: list[int] = []
    else:
        window = window_ordinals(beats, viz)
    window_set = set(window)
    pack = build_case_pack(
        graph,
        visualization=viz,
        ranking=ranking,
        beats=beats,
        labels=labels,
        documents=documents,
        node_history=node_history,
        signal_id=signal_id,
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        fs=fs,
        case_id=case_id,
    )
    start_s, end_s = window_times(window_start_s, window_end_s, beats, fs)
    patient = pack.get("patient") if isinstance(pack.get("patient"), dict) else patient_from_labels(labels)
    docs = pack.get("documents") if isinstance(pack.get("documents"), list) else normalize_documents(documents)

    rule_eval = _rule_evaluability(graph, viz, window_set)
    window_analysable = _window_analysable_beats(window_set, rule_eval)
    noisy_leads = _noisy_leads(
        visualization=viz,
        beats=beats,
        labels=labels if isinstance(labels, dict) else {},
        pack=pack if isinstance(pack, dict) else {},
    )

    patient_payload = patient if isinstance(patient, dict) else {}
    missing_patient_fields = _missing_patient_fields(graph, patient_payload)
    candidates = _candidates_from_pack(
        pack,
        visualization=viz,
        graph=graph,
        rule_eval=rule_eval,
        missing_patient_fields=missing_patient_fields,
    )
    if not window_set:
        for row in candidates:
            row["active_ordinals"] = []
            row["inactive_ordinals"] = []
    excerpts = pack.get("excerpts") if isinstance(pack.get("excerpts"), dict) else {}
    case_facts = _case_facts(
        analysable_beats=window_analysable,
        excerpts=excerpts,
        documents=docs,
        patient=patient if isinstance(patient, dict) else {},
        graph=graph,
        pack=pack,
        delineation_status=delineation_status,
        noisy_leads=noisy_leads,
    )
    fingerprints = {
        str(dx.get("id") or ""): _diagnosis_fingerprint(dx, rule_eval, patient if isinstance(patient, dict) else {})
        for dx in pack.get("diagnoses") or []
        if isinstance(dx, dict) and dx.get("id")
    }

    graph_meta: dict[str, Any] = {}
    if graph_path is not None:
        path = Path(graph_path)
        graph_meta["path"] = str(path)
        try:
            stat = path.stat()
            graph_meta["mtime_ns"] = int(stat.st_mtime_ns)
        except OSError:
            graph_meta["mtime_ns"] = None

    payload = {
        "schema_version": CASE_SCHEMA_VERSION,
        "recording": {
            "signal_id": str(signal_id or ""),
            "window_start_s": start_s,
            "window_end_s": end_s,
            **({"case_id": str(case_id)} if str(case_id or "").strip() else {}),
        },
        "graph": graph_meta,
        "candidates": candidates,
        "beat_index": {
            "ordinals": list(window),
            "count": len(window),
            "peak_to_ordinal": peak_to_ordinal(beats),
            "slot_indexes": slot_indexes_from_beats(beats),
            "window_start_s": start_s,
            "window_end_s": end_s,
        },
        "evaluability": {
            "analysable_beats": window_analysable,
            "case_facts": case_facts,
            "delineation_status": _stored_delineation_status(delineation_status),
            "rules": rule_eval,
            "noisy_leads": noisy_leads,
            "patient_fields": _patient_field_availability(
                graph,
                patient if isinstance(patient, dict) else {},
            ),
            "documents": [{"name": str(item.get("name") or ""), "link": str(item.get("link") or "")} for item in docs],
        },
        "fingerprints": fingerprints,
    }
    conflicts = _unresolved_patient_conflicts(
        labels if isinstance(labels, dict) else {}
    )
    if conflicts:
        payload["evaluability"]["unresolved_patient_conflicts"] = conflicts
    return payload


def _candidates_from_pack(
    pack: dict[str, Any],
    visualization: list[dict[str, Any]] | None = None,
    *,
    graph: nx.DiGraph | None = None,
    rule_eval: dict[str, dict[str, Any]] | None = None,
    missing_patient_fields: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    viz = [rule for rule in (visualization or []) if isinstance(rule, dict)]
    eval_rows = rule_eval if isinstance(rule_eval, dict) else {}
    missing_fields = [str(name) for name in (missing_patient_fields or []) if str(name).strip()]
    for item in pack.get("diagnoses") or []:
        if not isinstance(item, dict):
            continue
        dx_id = str(item.get("id") or "").strip()
        if not dx_id:
            continue
        active = [int(v) for v in (item.get("active_ordinals") or [])]
        inactive = [int(v) for v in (item.get("inactive_ordinals") or [])]
        dx_rules: list[dict[str, Any]] = []
        for rule in viz:
            if dx_id not in [str(name) for name in (rule.get("resulting_diagnoses") or [])]:
                continue
            payload = dict(rule)
            meta = eval_rows.get(str(rule.get("rule_name") or "")) or {}
            if isinstance(meta, dict):
                if meta.get("missing_patient"):
                    payload["missing_patient"] = True
                if meta.get("status") and "status" not in payload:
                    payload["status"] = meta.get("status")
                if meta.get("unavailable"):
                    payload["unavailable"] = True
                if meta.get("missing_inputs") and not payload.get("missing_inputs"):
                    payload["missing_inputs"] = list(meta.get("missing_inputs") or [])
            dx_rules.append(payload)
        status = math_status_from_rules(active, dx_rules, graph=graph)
        row: dict[str, Any] = {
            "id": dx_id,
            "label": str(item.get("label") or dx_id),
            "math_status": status,
            "active_ordinals": active,
            "inactive_ordinals": inactive,
            "rules": [
                str(entry.get("id") or entry.get("rule_name") or "")
                for entry in (item.get("rules") or [])
                if isinstance(entry, dict)
            ],
        }
        if status == MATH_STATUS_PENDING:
            row["missing_patient"] = _missing_names_from_rules(dx_rules, missing_fields, graph)
        rows.append(row)
    return rows


def _recording_rule_present(rule: Mapping[str, Any]) -> bool:
    if not isinstance(rule, Mapping):
        return False
    payload = dict(rule)
    if not rule_is_recording_scoped(payload):
        return False
    if payload.get("satisfied"):
        return True
    if str(payload.get("status") or "") == RULE_STATUS_FIRED:
        return True
    value = payload.get("value")
    if isinstance(value, bool):
        return value
    return False


def _rule_has_missing_patient(rule: Mapping[str, Any], graph: nx.DiGraph | None = None) -> bool:
    if rule.get("missing_patient"):
        return True
    for trace in iter_traces(dict(rule)):
        if trace.get("missing_patient"):
            return True
        node = str(trace.get("node_name") or "").strip()
        if (
            graph is not None
            and node
            and graph.has_node(node)
            and graph.nodes[node].get("type") == "Patient"
            and trace.get("available") is False
        ):
            return True
    for name in rule.get("missing_inputs") or []:
        text = str(name).strip()
        if not text:
            continue
        if graph is not None and graph.has_node(text) and graph.nodes[text].get("type") == "Patient":
            return True
    return False


def _rule_blocked_by_other_than_patient(
    rule: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
) -> bool:
    """True when a rule is not evaluable for a reason other than missing patient."""
    for trace in iter_traces(dict(rule)):
        if trace.get("available") is False and not trace.get("missing_patient"):
            node = str(trace.get("node_name") or "").strip()
            source = str(trace.get("source") or "")
            if source in {"script", "ecg"}:
                return True
            if graph is not None and node and graph.has_node(node):
                if graph.nodes[node].get("type") not in {None, "Patient"}:
                    return True
            elif source not in {"", "patient", "patient_formula"}:
                return True
    has_patient = _rule_has_missing_patient(rule, graph)
    for name in rule.get("missing_inputs") or []:
        text = str(name).strip()
        if not text:
            continue
        if graph is not None and graph.has_node(text):
            if graph.nodes[text].get("type") != "Patient":
                return True
        elif not has_patient:
            return True
    if has_patient:
        return False
    if rule.get("unavailable") or rule.get("missing_inputs"):
        return True
    if str(rule.get("status") or "") == RULE_STATUS_NOT_EVALUABLE:
        return True
    return False


def _stored_rule_unknown(rule: Mapping[str, Any]) -> bool | None:
    """True when the stored value is unknown, False when it is a known bool.

    ``None`` means the row has no value to reduce.
    """
    if "value" not in rule and not rule.get("unavailable"):
        return None
    from symptom_detection.AnomalyDetector import AnomalyDetector

    reduced = AnomalyDetector.reduce_stored_rule_value(
        rule.get("value"),
        unavailable=bool(rule.get("unavailable")),
    )
    if reduced is None:
        return True
    return False


def _rule_is_blocking(rule: Mapping[str, Any]) -> bool:
    if _recording_rule_present(rule):
        return False
    known = _stored_rule_unknown(rule)
    if known is False:
        return False
    if known is True:
        return True
    if rule.get("unavailable") or rule.get("missing_inputs") or rule.get("missing_patient"):
        return True
    if str(rule.get("status") or "") == RULE_STATUS_NOT_EVALUABLE:
        return True
    for trace in iter_traces(dict(rule)):
        if trace.get("missing_patient") or trace.get("available") is False:
            return True
    return False


def _missing_names_from_rules(
    rules: list[Mapping[str, Any]],
    missing_fields: list[str],
    graph: nx.DiGraph | None = None,
) -> list[str]:
    mentioned: list[str] = []
    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Mapping):
            continue
        names: list[str] = []
        for raw in rule.get("missing_inputs") or []:
            text = str(raw).strip()
            if text:
                names.append(text)
        for trace in iter_traces(dict(rule)):
            node = str(trace.get("node_name") or "").strip()
            if not node:
                continue
            if trace.get("missing_patient") or (
                graph is not None
                and graph.has_node(node)
                and graph.nodes[node].get("type") == "Patient"
                and trace.get("available") is False
            ):
                names.append(node)
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            mentioned.append(name)
    missing_set = {str(name) for name in missing_fields}
    # Names this diagnosis's own rules wait on. Never the global missing list.
    return [name for name in mentioned if not missing_set or name in missing_set]


def math_status_from_rules(
    active_ordinals: list[int] | None,
    rules: list[Mapping[str, Any]] | None = None,
    *,
    graph: nx.DiGraph | None = None,
) -> str:
    """``present`` when any beat is active or a recording-scoped rule fired.

    ``pending`` when the diagnosis is not present and every blocking rule is
    waiting on a missing patient value. ``unknown`` when a blocking rule is
    not a patient gap. ``unknown (no rule)`` when the diagnosis has no rule.
    Known false rules are ``absent``. An unknown engine value is never absent.
    """
    if active_ordinals:
        return MATH_STATUS_PRESENT
    payload = [rule for rule in (rules or []) if isinstance(rule, Mapping)]
    for rule in payload:
        if _recording_rule_present(rule):
            return MATH_STATUS_PRESENT
    if not payload:
        return MATH_STATUS_UNKNOWN_NO_RULE
    blocking = [rule for rule in payload if _rule_is_blocking(rule)]
    if blocking and all(
        _rule_has_missing_patient(rule, graph) and not _rule_blocked_by_other_than_patient(rule, graph)
        for rule in blocking
    ):
        return MATH_STATUS_PENDING
    if blocking:
        return MATH_STATUS_UNKNOWN
    return MATH_STATUS_ABSENT


def math_status_is_decided(status: str | None) -> bool:
    """Present and absent are decided; pending and unknown labels are not."""
    return str(status or "").strip().lower() in {MATH_STATUS_PRESENT, MATH_STATUS_ABSENT}


def _math_status(active_ordinals: list[int], rules: list[dict[str, Any]] | None = None) -> str:
    return math_status_from_rules(active_ordinals, rules)


def _int_ordinals(raw: Any) -> list[int]:
    out: list[int] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def _math_rules_from_case(case: Mapping[str, Any], diagnosis_id: str, row: Mapping[str, Any]) -> list[dict[str, Any]]:
    names = [str(name).strip() for name in (row.get("rules") or []) if str(name).strip()]
    reads = case_reads(dict(case)) if case else {}
    frozen_rules = reads.get("rules") or {}
    if not isinstance(frozen_rules, dict):
        frozen_rules = {}
    if not names:
        frozen_dx = (reads.get("diagnoses") or {}).get(diagnosis_id) or {}
        names = [str(name).strip() for name in (frozen_dx.get("rules") or []) if str(name).strip()]
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    eval_rules = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    out: list[dict[str, Any]] = []
    for name in names:
        frozen = frozen_rules.get(name) if isinstance(frozen_rules.get(name), dict) else {}
        meta = eval_rules.get(name) if isinstance(eval_rules.get(name), dict) else {}
        recording = frozen.get("recording_output")
        outputs = frozen.get("outputs") if isinstance(frozen.get("outputs"), dict) else {}
        satisfied = frozen.get("satisfied") if "satisfied" in frozen else meta.get("satisfied")
        status = frozen.get("status") or meta.get("status")
        ecg_dependent = (
            frozen.get("ecg_dependent") if "ecg_dependent" in frozen else meta.get("ecg_dependent")
        )
        missing_patient = bool(frozen.get("missing_patient") or meta.get("missing_patient"))
        unavailable = bool(
            frozen.get("unavailable")
            or meta.get("unavailable")
            or str(status or "") == RULE_STATUS_NOT_EVALUABLE
        )
        missing_inputs = list(frozen.get("missing_inputs") or meta.get("missing_inputs") or [])
        flags = {
            "satisfied": satisfied,
            "status": status,
            "unavailable": unavailable,
            "missing_inputs": missing_inputs,
            "missing_patient": missing_patient,
        }
        if recording is not None:
            out.append({"value": recording, "beat_ids": [], **flags})
        elif outputs:
            out.append(
                {
                    "value": list(outputs.values()),
                    "beat_ids": list(outputs.keys()),
                    **flags,
                }
            )
        elif ecg_dependent is False:
            fired = bool(satisfied) or str(status or "") == RULE_STATUS_FIRED
            out.append({"value": fired, "beat_ids": [], **flags})
        else:
            out.append(
                {
                    "value": [bool(satisfied)],
                    "beat_ids": [],
                    **flags,
                }
            )
    return out


def candidate_math_status(case: Mapping[str, Any] | None, diagnosis_id: str) -> str:
    """Shared present/absent/pending label for a candidate.

    A fired or satisfied recording-scoped rule counts as present even when
    ``active_ordinals`` is empty. Coverage, the report, and inspect_diagnosis
    all call this so the label cannot diverge. Pending means the only blocking
    rules are waiting on a missing patient value.
    """
    dx_id = str(diagnosis_id or "").strip()
    if not dx_id or not isinstance(case, Mapping):
        return "?"
    row: Mapping[str, Any] | None = None
    for item in case.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        ident = str(item.get("id") or item.get("diagnosis") or "").strip()
        if ident == dx_id:
            row = item
            break
    if row is None:
        return "?"
    active = _int_ordinals(row.get("active_ordinals") or [])
    rules = _math_rules_from_case(case, dx_id, row)
    computed = math_status_from_rules(active, rules)
    if computed == MATH_STATUS_PRESENT:
        return MATH_STATUS_PRESENT
    if active or rules:
        return computed
    stored = str(row.get("math_status") or "").strip()
    if not stored or stored == MATH_STATUS_ABSENT:
        return MATH_STATUS_UNKNOWN_NO_RULE
    return stored


def missing_patient_for_math(case: Mapping[str, Any] | None, diagnosis_id: str) -> list[str]:
    """Patient fields still needed when math_status is pending."""
    dx_id = str(diagnosis_id or "").strip()
    if not dx_id or not isinstance(case, Mapping):
        return []
    for item in case.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        ident = str(item.get("id") or item.get("diagnosis") or "").strip()
        if ident != dx_id:
            continue
        listed = item.get("missing_patient")
        if isinstance(listed, list) and listed:
            return [str(name).strip() for name in listed if str(name).strip()]
        break
    reads = case_reads(dict(case))
    frozen = ((reads.get("diagnoses") or {}) if isinstance(reads, dict) else {}).get(dx_id) or {}
    refs = frozen.get("missing_patient") if isinstance(frozen, dict) else None
    names: list[str] = []
    seen: set[str] = set()
    for ref in refs or []:
        text = str(ref or "").strip()
        if ":" in text:
            text = text.split(":", 1)[-1]
        if not text or text in seen:
            continue
        seen.add(text)
        names.append(text)
    return names


def _rule_ecg_dependent(graph: nx.DiGraph, rule: dict[str, Any]) -> bool:
    if rule_is_recording_scoped(rule):
        for trace in iter_traces(rule):
            node_name = str(trace.get("node_name") or "")
            if node_name and is_cited_ecg(graph, node_name):
                return True
        return bool(rule.get("beat_ids") or isinstance(rule.get("value"), list))
    for trace in iter_traces(rule):
        node_name = str(trace.get("node_name") or "")
        if not node_name:
            continue
        if is_cited_ecg(graph, node_name):
            return True
        if graph.has_node(node_name) and graph.nodes[node_name].get("type") == "ECG":
            return True
    return bool(rule.get("beat_ids") or isinstance(rule.get("value"), list))


def _trace_value_at(trace: dict[str, Any], beat: int) -> Any:
    for ordinal, value in trace_pairs(trace):
        if ordinal == beat:
            return value
    return None


def _beat_has_trace_value(trace: dict[str, Any], beat: int) -> bool:
    value = _trace_value_at(trace, beat)
    if value is None:
        return False
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    return bool(value)


def _evaluable_beats_for_rule(
    graph: nx.DiGraph,
    rule: dict[str, Any],
    window: set[int],
) -> set[int]:
    if rule.get("unavailable"):
        return set()
    missing = rule.get("missing_inputs") or []
    if missing:
        return set()

    if rule_is_recording_scoped(rule):
        return set(window) if window else ({0} if not _rule_ecg_dependent(graph, rule) else set())

    own_pairs = _rule_value_pairs(rule)
    if own_pairs is not None:
        missing = set()
        for raw in rule.get("missing_beat_ids") or []:
            try:
                missing.add(int(raw))
            except (TypeError, ValueError):
                continue
        return {
            beat
            for beat, value in own_pairs
            if beat in window and beat not in missing and value is not None
        }

    ecg_traces = [
        trace
        for trace in iter_traces(rule)
        if is_cited_ecg(graph, str(trace.get("node_name") or ""))
    ]
    if not ecg_traces:
        return set(window)

    required = _formula_input_ecg_traces(graph, rule, ecg_traces)
    candidates = set(window)
    for trace in required:
        candidates = {beat for beat in candidates if _beat_has_trace_value(trace, beat)}
    return candidates


def _formula_operand_names(formula: str | None) -> set[str] | None:
    """Node names a rule formula reads, or None when it cannot be parsed."""
    text = str(formula or "").strip()
    if not text:
        return None
    try:
        tree = check_formula(text)
    except (SyntaxError, FormulaRejected):
        return None
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id not in called
        and node.id.lower() not in {"true", "false", "none"}
    }


def _formula_input_ecg_traces(
    graph: nx.DiGraph,
    rule: dict[str, Any],
    ecg_traces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """ECG traces the formula reads directly.

    A derived score (``st_deviation_score_12_lead``) carries its component
    leads as child traces. The formula does not read them, so a beat is not
    made unevaluable because a component lead is absent. When the formula is
    unknown or names none of the traced ECG features, every ECG trace is kept.
    """
    operands = _formula_operand_names(_rule_formula(rule, graph, str(rule.get("rule_name") or "")))
    if not operands:
        return ecg_traces
    named = [trace for trace in ecg_traces if str(trace.get("node_name") or "") in operands]
    return named or ecg_traces


def _rule_value_pairs(rule: dict[str, Any]) -> list[tuple[int, Any]] | None:
    if not isinstance(rule.get("value"), list):
        return None
    attributed = beat_values(rule).attributed
    return list(attributed) if attributed else None


def _rule_evaluability(
    graph: nx.DiGraph,
    visualization: list[dict],
    window: set[int],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rule in visualization:
        rule_id = str(rule.get("rule_name") or "").strip()
        if not rule_id:
            continue
        ecg_dependent = _rule_ecg_dependent(graph, rule)
        evaluable_beats = _evaluable_beats_for_rule(graph, rule, window)
        status = _rule_status(rule, evaluable_beats, ecg_dependent=ecg_dependent, window=window)
        out[rule_id] = {
            "analysable_beats": len(evaluable_beats),
            "evaluable_ordinals": sorted(evaluable_beats),
            "ecg_dependent": ecg_dependent,
            "status": status,
            "satisfied": bool(rule.get("satisfied")),
            "unavailable": bool(rule.get("unavailable")),
            "missing_inputs": list(rule.get("missing_inputs") or []),
            "missing_patient": _rule_has_missing_patient(rule, graph),
        }
    return out


def _rule_status(
    rule: dict[str, Any],
    evaluable_beats: set[int],
    *,
    ecg_dependent: bool,
    window: set[int],
) -> str:
    if rule.get("unavailable") or rule.get("missing_inputs"):
        return RULE_STATUS_NOT_EVALUABLE
    if ecg_dependent and not window:
        return RULE_STATUS_NOT_EVALUABLE
    if not evaluable_beats:
        return RULE_STATUS_NOT_EVALUABLE
    if rule.get("satisfied"):
        return RULE_STATUS_FIRED
    true_beats = {beat for beat in rule_truthy_beats(rule) if beat in evaluable_beats}
    if true_beats:
        return RULE_STATUS_FIRED
    return RULE_STATUS_NOT_FIRED


def _window_analysable_beats(window: set[int], rule_eval: dict[str, dict[str, Any]]) -> int:
    if not window:
        return 0
    beats_with_data: set[int] = set()
    for meta in rule_eval.values():
        if not meta.get("ecg_dependent"):
            continue
        for beat in meta.get("evaluable_ordinals") or []:
            try:
                beats_with_data.add(int(beat))
            except (TypeError, ValueError):
                continue
    if beats_with_data:
        return len(beats_with_data & window)
    return len(window)


def _stored_delineation_status(delineation_status: str | None) -> str:
    """Keep ``no_qrs`` and missing. Any other value stays the ok status.

    Collapsing ``no_qrs`` to ok would let a later scorer treat the window as
    zero findings.
    """
    status = str(delineation_status or "").strip()
    if status == NO_QRS_STATUS:
        return NO_QRS_STATUS
    if status == DELINEATION_MISSING_STATUS:
        return DELINEATION_MISSING_STATUS
    return DELINEATION_OK_STATUS


def _case_facts(
    *,
    analysable_beats: int,
    excerpts: dict[str, Any],
    documents: list[dict[str, str]],
    patient: dict[str, Any],
    graph: nx.DiGraph,
    pack: dict[str, Any],
    delineation_status: str | None = None,
    noisy_leads: list[str] | None = None,
) -> list[str]:
    facts: list[str] = []
    status = str(delineation_status or "").strip()
    if status == NO_QRS_STATUS:
        facts.append(NO_QRS_STATUS)
    elif status == DELINEATION_MISSING_STATUS:
        facts.append(DELINEATION_MISSING_STATUS)
    elif analysable_beats == 0:
        facts.append("0 analysable beats in the window")
    else:
        facts.append(f"{analysable_beats} analysable beats in the window")

    leads = [str(item).strip() for item in (noisy_leads or []) if str(item).strip()]
    if leads:
        facts.append("noisy or unusable leads: " + ", ".join(leads))

    if not documents:
        facts.append("no uploaded documents for this case")

    missing_patient = _missing_patient_fields(graph, patient)
    if missing_patient:
        facts.append("missing patient fields: " + ", ".join(missing_patient))

    return facts


def _missing_numeric(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        return not value.strip()
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isnan(number)


def _flag_unreliable(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    return bool(
        payload.get("unavailable")
        or payload.get("unreliable")
        or payload.get("uncertain")
        or payload.get("noisy")
        or payload.get("unusable")
    )


def _lead_from_name(name: Any) -> str | None:
    text = str(name or "").strip()
    if not text:
        return None
    _stem, lead = split_feature_id(text)
    if lead:
        return canonicalize_lead(lead)
    return canonicalize_lead(text) if text else None


def _mark_lead(bucket: dict[str, str], lead: str | None, status: str) -> None:
    name = canonicalize_lead(str(lead or "").strip())
    if not name:
        return
    current = bucket.get(name)
    if current == "noisy" or (current == "missing" and status != "noisy"):
        return
    bucket[name] = status


def _noisy_leads(
    *,
    visualization: list[dict[str, Any]],
    beats: list[dict] | None,
    labels: dict[str, Any],
    pack: dict[str, Any],
) -> list[str]:
    """Leads the pipeline already marked noisy, missing, or unusable.

    Technical quality lists these names. Status is ``noisy`` when a rule or
    trace carries a quality flag, and ``missing`` when every value on that
    lead is absent.
    """
    statuses: dict[str, str] = {}
    for rule in visualization:
        if not isinstance(rule, dict):
            continue
        rule_flagged = _flag_unreliable(rule)
        for trace in iter_traces(rule):
            lead = _lead_from_name(trace.get("node_name") or trace.get("lead"))
            if trace.get("lead"):
                lead = canonicalize_lead(str(trace.get("lead"))) or lead
            values = trace.get("value")
            missing = isinstance(values, list) and bool(values) and all(
                _missing_numeric(item) for item in values
            )
            if _flag_unreliable(trace) or rule_flagged:
                _mark_lead(statuses, lead, "noisy")
            elif missing:
                _mark_lead(statuses, lead, "missing")

    mentioned = set(statuses)
    present_on_beats: set[str] = set()
    for beat in beats or []:
        if not isinstance(beat, dict):
            continue
        for lead in beat.get("noisy_leads") or []:
            _mark_lead(statuses, str(lead), "noisy")
        for lead in beat.get("unusable_leads") or beat.get("missing_leads") or []:
            _mark_lead(statuses, str(lead), "missing")
        quality = beat.get("quality")
        if isinstance(quality, dict):
            for lead, flag in quality.items():
                if _flag_unreliable({"noisy": flag}) or str(flag).strip().lower() in {
                    "noisy",
                    "missing",
                    "unusable",
                    "bad",
                }:
                    _mark_lead(statuses, str(lead), "noisy")
        leads_map = beat.get("leads")
        if isinstance(leads_map, dict):
            for lead, feats in leads_map.items():
                name = canonicalize_lead(str(lead))
                if name:
                    present_on_beats.add(name)
                if isinstance(feats, dict) and _flag_unreliable(feats):
                    _mark_lead(statuses, str(lead), "noisy")

    channels: list[str] = []
    for source in (labels, pack, pack.get("recording") if isinstance(pack.get("recording"), dict) else {}):
        if not isinstance(source, dict):
            continue
        raw = source.get("channels") or source.get("lead_names")
        if isinstance(raw, list):
            channels.extend(canonicalize_lead(str(item)) for item in raw if str(item).strip())
    channel_set = {item for item in channels if item}
    if channel_set:
        for lead in sorted(mentioned):
            if lead not in channel_set:
                _mark_lead(statuses, lead, "missing")
    if present_on_beats and mentioned:
        for lead in sorted(mentioned):
            if lead not in present_on_beats and lead not in statuses:
                _mark_lead(statuses, lead, "missing")

    ordered = sorted(statuses, key=lambda name: (name.lower(), name))
    out: list[str] = []
    for lead in ordered:
        status = statuses[lead]
        out.append(f"{lead} {status}")
    return out


def _missing_patient_fields(graph: nx.DiGraph, patient: dict[str, Any]) -> list[str]:
    required: set[str] = set()
    for node, data in graph.nodes(data=True):
        if data.get("type") != "Patient":
            continue
        name = str(node).strip()
        if name:
            required.add(name)
    missing = [name for name in sorted(required) if name not in patient]
    return missing


def _patient_field_availability(graph: nx.DiGraph, patient: dict[str, Any]) -> dict[str, list[str]]:
    present = sorted(str(key) for key in patient if str(key).strip())
    missing = _missing_patient_fields(graph, patient)
    return {"available": present, "missing": missing}


def _unresolved_patient_conflicts(labels: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Copy mapping conflicts from labels onto the case evaluability block."""
    raw = labels.get("unresolved_patient_conflicts")
    if not isinstance(raw, list):
        return []
    conflicts: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("node_name") or item.get("subject_key") or "").strip()
        values = [value for value in (item.get("values") or []) if value is not None]
        if not name or len(values) < 2:
            continue
        conflicts.append(
            {
                "node_name": name,
                "label": str(item.get("label") or name),
                "values": values,
                "unit": str(item.get("unit") or "").strip(),
            }
        )
    return conflicts


def _diagnosis_fingerprint(
    dx: dict[str, Any],
    rule_eval: dict[str, dict[str, Any]],
    patient: dict[str, Any],
) -> str:
    rule_names = [
        str(row.get("id") or "")
        for row in (dx.get("rules") or [])
        if isinstance(row, dict) and row.get("id")
    ]
    rules_payload = {
        name: {
            "status": (rule_eval.get(name) or {}).get("status"),
            "analysable_beats": (rule_eval.get(name) or {}).get("analysable_beats"),
            "satisfied": (rule_eval.get(name) or {}).get("satisfied"),
        }
        for name in rule_names
        if name in rule_eval
    }
    features_payload = []
    for feat in dx.get("features") or []:
        if not isinstance(feat, dict):
            continue
        features_payload.append(
            {
                "id": str(feat.get("id") or ""),
                "true": feat.get("true"),
                "false": feat.get("false"),
                "true_ordinals": feat.get("true_ordinals"),
                "false_ordinals": feat.get("false_ordinals"),
            }
        )
    payload = {
        "diagnosis": str(dx.get("id") or ""),
        "active_ordinals": list(dx.get("active_ordinals") or []),
        "rules": rules_payload,
        "features": features_payload,
        "patient_keys": sorted(str(k) for k in patient),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()
