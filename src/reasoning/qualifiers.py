"""Activated qualifiers for one diagnosis (STA-142).

``active_qualifiers_for(case, X)`` is the single walk used by inspect and
pre-close. Seeds are diagnosis X, that diagnosis's fired rules, and true
patient/ECG facts — not every candidate, and not other candidates' math
trees. A missing trigger is not activated. Agent-facing rows carry K3
targets / effect / condition and the R1 fact when one exists.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import networkx as nx

from reasoning.pack import (
    patient_from_labels,
    true_ecg_names,
    true_patient_nodes,
)
from kb.qualifier_context import collect_active_qualifiers, node_payload
from kb.qualifier_fields import (
    parse_condition,
    parse_effect,
    parse_targets,
    qualifies_targets,
    resolved_condition,
)

AGENT_QUALIFIER_FIELDS = (
    "id",
    "text",
    "targets",
    "effect",
    "condition",
    "applies",
    "outcome",
    "reason",
    "source",
)

RULE_STATUS_FIRED = "fired"


def qualifier_agent_row(
    qid: str,
    payload: Mapping[str, Any] | None = None,
    *,
    fact: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
) -> dict[str, Any]:
    """Qualifier row the agent sees: K3 fields plus the R1 fact when present."""
    data = dict(payload or {})
    ident = str(qid or data.get("id") or "").strip()
    text = " ".join(str(data.get("text") or data.get("description") or "").split())
    row: dict[str, Any] = {"id": ident, "text": text}

    targets = _agent_targets(ident, data, graph=graph)
    if targets:
        row["targets"] = targets

    effect_raw = data.get("effect")
    if graph is not None and ident and graph.has_node(ident):
        effect_raw = graph.nodes[ident].get("effect", effect_raw)
    effect, _err = parse_effect(effect_raw)
    if effect is None and isinstance(effect_raw, dict) and str(effect_raw.get("kind") or "").strip():
        effect = {
            "kind": str(effect_raw.get("kind") or "").strip(),
            "how": str(effect_raw.get("how") or "").strip(),
        }
    if effect and effect.get("kind"):
        row["effect"] = {"kind": str(effect["kind"]), "how": str(effect.get("how") or "")}

    condition = _agent_condition(ident, data, graph=graph, text=text)
    if condition is not None:
        row["condition"] = condition

    if isinstance(fact, Mapping):
        from reasoning.qualifier_eval import fact_outcome

        outcome = fact_outcome(fact)
        if outcome is not None:
            row["outcome"] = outcome
            row["applies"] = True if outcome == "applies" else (False if outcome == "does_not_apply" else None)
        reason = str(fact.get("reason") or "").strip()
        if reason:
            row["reason"] = reason
        source = str(fact.get("source") or "").strip()
        if source:
            row["source"] = source
    return row


def active_qualifiers_for(
    case: Mapping[str, Any] | None,
    diagnosis_id: str,
    *,
    graph: nx.DiGraph | None = None,
    visualization: list[dict] | None = None,
    patient: Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Activated qualifiers attached to ``diagnosis_id`` or its rules."""
    dx_id = str(diagnosis_id or "").strip()
    payload = case if isinstance(case, Mapping) else {}
    if not dx_id:
        return []
    facts = _facts_for_rows(payload)
    if graph is None:
        return _frozen_activated(payload, dx_id, facts=facts)
    viz = [rule for rule in (visualization or []) if isinstance(rule, dict)]
    evaluability = payload.get("evaluability") if isinstance(payload.get("evaluability"), dict) else {}
    rule_eval = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    rule_ids = _rule_ids_for_diagnosis(graph, payload, dx_id, viz)
    fired = _fired_rule_ids(rule_ids, viz, rule_eval)
    patient_values = _patient_values(payload, patient=patient, labels=labels)
    active_ids = collect_active_qualifiers(
        graph,
        present_diagnoses=[dx_id],
        fired_rules=fired,
        true_ecg=true_ecg_names(graph, viz),
        true_patients=true_patient_nodes(graph, patient_values, viz),
    )
    allowed = {dx_id, *rule_ids}
    out: list[dict[str, Any]] = []
    for qid in sorted(active_ids):
        if not graph.has_node(qid):
            continue
        row = node_payload(graph, qid)
        qualifies = {str(item) for item in (row.get("qualifies") or [])}
        triggered_by = {str(item) for item in (row.get("triggered_by") or [])}
        if not (qualifies & allowed or triggered_by & set(rule_ids)):
            continue
        fact = facts.get(qid) if facts else None
        out.append(qualifier_agent_row(qid, row, fact=fact, graph=graph))
    return out


def classify_case_qualifiers(
    graph: nx.DiGraph,
    case: Mapping[str, Any] | None,
    visualization: list[dict] | None = None,
    *,
    patient: Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-qualifier active flag from ``active_qualifiers_for`` on every candidate."""
    payload = case if isinstance(case, Mapping) else {}
    activated: set[str] = set()
    for row in payload.get("candidates") or []:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        for item in active_qualifiers_for(
            payload,
            str(row["id"]),
            graph=graph,
            visualization=visualization,
            patient=patient,
            labels=labels,
        ):
            qid = str(item.get("id") or "").strip()
            if qid:
                activated.add(qid)
    states: dict[str, dict[str, Any]] = {}
    for node, data in graph.nodes(data=True):
        if not isinstance(data, dict) or data.get("type") != "Qualifier":
            continue
        qid = str(node)
        states[qid] = {"active": qid in activated}
    return states


def qualifier_payloads(
    graph: nx.DiGraph,
    classified: Mapping[str, Mapping[str, Any]],
    *,
    active_only: bool = True,
) -> list[dict[str, Any]]:
    """``node_payload`` rows for classified qualifiers, in id order."""
    out: list[dict[str, Any]] = []
    for qid in sorted(classified):
        row = classified.get(qid) or {}
        if active_only and row.get("active") is not True:
            continue
        if not graph.has_node(qid):
            continue
        payload = node_payload(graph, qid)
        data = graph.nodes[qid]
        payload["active"] = row.get("active") is True
        payload["caveat"] = data.get("caveat")
        payload["kind"] = data.get("kind")
        payload["role"] = data.get("role")
        out.append(payload)
    return out


def _frozen_activated(
    case: Mapping[str, Any],
    diagnosis_id: str,
    *,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    from reasoning.case_reads import case_reads

    reads = case_reads(dict(case))
    frozen = (reads.get("diagnoses") or {}).get(diagnosis_id) or {}
    catalog = reads.get("qualifiers") if isinstance(reads.get("qualifiers"), dict) else {}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in frozen.get("qualifiers") or []:
        qid = str(raw or "").strip()
        if not qid or qid in seen:
            continue
        seen.add(qid)
        row = catalog.get(qid) if isinstance(catalog.get(qid), dict) else {}
        if row.get("active") is not True:
            continue
        fact = facts.get(qid) if facts else None
        out.append(qualifier_agent_row(qid, row if isinstance(row, dict) else {}, fact=fact))
    return out


def _agent_targets(
    qid: str,
    data: Mapping[str, Any],
    *,
    graph: nx.DiGraph | None = None,
) -> list[str]:
    parsed, _err = parse_targets(data.get("targets"))
    if parsed:
        return list(parsed)
    if graph is not None and qid and graph.has_node(qid):
        stored, _err = parse_targets(graph.nodes[qid].get("targets"))
        if stored:
            return list(stored)
        return list(qualifies_targets(graph, qid))
    return [str(item).strip() for item in (data.get("qualifies") or []) if str(item).strip()]


def _agent_condition(
    qid: str,
    data: Mapping[str, Any],
    *,
    graph: nx.DiGraph | None = None,
    text: str = "",
) -> dict[str, Any] | None:
    condition = None
    if graph is not None and qid and graph.has_node(qid):
        condition = resolved_condition(graph, qid)
    if condition is None:
        parsed, _err = parse_condition(data.get("condition"))
        condition = parsed
    if condition is None:
        activation = str(data.get("activation") or "").strip().lower()
        if activation == "triggered":
            condition = {
                "type": "boolean",
                "trigger": [
                    str(item).strip()
                    for item in (data.get("triggered_by") or [])
                    if str(item).strip()
                ],
            }
        elif activation in {"always", "text"}:
            condition = {"type": "text", "text": text}
    if not isinstance(condition, dict):
        return None
    kind = str(condition.get("type") or "").strip()
    if kind == "boolean":
        triggers = [str(item).strip() for item in (condition.get("trigger") or []) if str(item).strip()]
        if not triggers:
            triggers = [
                str(item).strip() for item in (data.get("triggered_by") or []) if str(item).strip()
            ]
        return {"type": "boolean", "trigger": triggers}
    if kind == "text":
        return {"type": "text", "text": str(condition.get("text") or text)}
    return None


def _facts_for_rows(case: Mapping[str, Any]) -> dict[str, dict[str, Any]] | None:
    from reasoning.qualifier_eval import facts_from_case

    return facts_from_case(case)


def _rule_ids_for_diagnosis(
    graph: nx.DiGraph,
    case: Mapping[str, Any],
    diagnosis_id: str,
    visualization: list[dict[str, Any]],
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def add(name: Any) -> None:
        text = str(name or "").strip()
        if text and text not in seen:
            seen.add(text)
            found.append(text)

    for row in case.get("candidates") or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("id") or row.get("diagnosis") or "").strip() != diagnosis_id:
            continue
        for item in row.get("rules") or []:
            add(item)
    from reasoning.case_reads import diagnosis_rule_ids

    for item in diagnosis_rule_ids(dict(case), diagnosis_id):
        add(item)
    if graph is not None and graph.has_node(diagnosis_id):
        for predecessor in graph.predecessors(diagnosis_id):
            if graph.nodes[predecessor].get("type") == "Rule":
                add(predecessor)
    for rule in visualization:
        diagnoses = [str(name) for name in (rule.get("resulting_diagnoses") or [])]
        if diagnosis_id in diagnoses:
            add(rule.get("rule_name"))
    return found


def _fired_rule_ids(
    rule_ids: list[str],
    visualization: list[dict[str, Any]],
    rule_eval: Mapping[str, Any],
) -> list[str]:
    allowed = {str(name) for name in rule_ids if str(name).strip()}
    found: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        text = str(name or "").strip()
        if text and text in allowed and text not in seen:
            seen.add(text)
            found.append(text)

    for rule in visualization:
        if rule.get("satisfied") and rule.get("rule_name"):
            add(str(rule.get("rule_name")))
    for name, meta in rule_eval.items():
        if isinstance(meta, dict) and (
            meta.get("status") == RULE_STATUS_FIRED or meta.get("satisfied")
        ):
            add(str(name))
    return found


def _patient_values(
    case: Mapping[str, Any],
    *,
    patient: Mapping[str, Any] | None,
    labels: Mapping[str, Any] | None,
) -> dict[str, Any]:
    values = dict(patient) if isinstance(patient, Mapping) else {}
    if not values:
        from_labels = patient_from_labels(dict(labels) if isinstance(labels, Mapping) else None)
        if isinstance(from_labels, dict):
            values = dict(from_labels)
    reads = case.get("reads") if isinstance(case.get("reads"), dict) else {}
    frozen_patient = reads.get("patient") if isinstance(reads.get("patient"), dict) else {}
    for name, row in frozen_patient.items():
        if not isinstance(row, dict) or row.get("present") is False:
            continue
        field = str(name).strip()
        if not field:
            continue
        stored = row.get("value")
        values.setdefault(field, True if stored is None else stored)
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    patient_fields = (
        evaluability.get("patient_fields")
        if isinstance(evaluability.get("patient_fields"), dict)
        else {}
    )
    for name in patient_fields.get("available") or []:
        text = str(name).strip()
        if text:
            values.setdefault(text, True)
    return values
