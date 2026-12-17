"""Pre-close uncontested diagnosis ledger rows before the first model call (STA-115 / R4b)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import networkx as nx

from ecgpipeline.content_hash import NO_QRS_STATUS
from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS
from reasoning.diagnosis_ranking import rule_is_recording_scoped, rule_truthy_beats
from kb.qualifier_context import incoming_math_tree
from reasoning.pack import iter_traces, trace_pairs
from graph_building.run_state import thaw
from reasoning.case_builder import (
    MATH_STATUS_UNKNOWN,
    MATH_STATUS_UNKNOWN_NO_RULE,
    RULE_STATUS_FIRED,
    RULE_STATUS_NOT_EVALUABLE,
    RULE_STATUS_NOT_FIRED,
    math_status_from_rules,
)
from reasoning.run_state import (
    EVIDENCE_ITEMS_KEY,
    EVIDENCE_STORE,
    LEDGER_ROWS_KEY,
    LEDGER_STORE,
    ReasoningRunState,
)

DEFAULT_MIN_BEATS = 3
DEFAULT_MARGIN_FRACTION = 0.10

STATUS_OPEN = "open"


class PrecloseConfigError(ValueError):
    """Enabled flag or thresholds are not the types the ablation allows."""
STATUS_PRESENT = "present"
STATUS_ABSENT = "absent"
STATUS_UNDETERMINED = "undetermined"

DECIDED_BY_CODE = "code"

NOTE_NOT_EVALUABLE = "not evaluable"
NOTE_PRESENT = "every path rule fired on every analysable beat"
NOTE_ABSENT = "evaluated and not met; deciding values more than the margin from the cut-off"


def resolve_preclose_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Read the effective pre-close block, including ``enabled``.

    ``config`` may be the package config (with a ``preclose`` block) or the
    block itself. Missing ``enabled`` defaults to on, which is today's behaviour.
    A present ``enabled`` must be a real boolean. Thresholds must be finite;
    ``enabled="false"`` and non-numeric margins are rejected, not coerced.
    """
    raw: Mapping[str, Any] = config or {}
    if "preclose" in raw and isinstance(raw.get("preclose"), Mapping):
        raw = raw["preclose"]
    if "enabled" in raw:
        enabled = raw.get("enabled")
        if type(enabled) is not bool:
            raise PrecloseConfigError("preclose.enabled must be a boolean")
    else:
        enabled = True
    return {
        "enabled": enabled,
        "min_beats": _require_beat_count(raw.get("min_beats")),
        "margin_fraction": _require_margin(raw.get("margin_fraction"), "margin_fraction"),
        "margin_by_feature": {
            str(name): _require_margin(value, f"margin_by_feature.{name}")
            for name, value in dict(raw.get("margin_by_feature") or {}).items()
            if str(name).strip()
        },
    }


def _require_beat_count(value: Any) -> int:
    if value is None:
        return DEFAULT_MIN_BEATS
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PrecloseConfigError("preclose.min_beats must be an integer >= 1")
    return value


def _require_margin(value: Any, label: str) -> float:
    if value is None and label == "margin_fraction":
        return DEFAULT_MARGIN_FRACTION
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PrecloseConfigError(f"preclose.{label} must be a finite number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")) or number < 0:
        raise PrecloseConfigError(f"preclose.{label} must be a finite number >= 0")
    return number


def preclose_uncontested_rows(
    case: Mapping[str, Any],
    *,
    graph: nx.DiGraph,
    visualization: list[dict] | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Decide the rows the math already settles.

    Returns ``{"rows": {diagnosis_id: ledger_row}, "items": {evidence_id: item}}``.
    Every candidate gets a row. Uncontested present / absent / not-evaluable
    rows are closed with ``decided_by="code"`` and evidence items; everything
    else stays ``open``.
    """
    settings = resolve_preclose_config(config)
    if settings.get("enabled") is not True:
        return _open_candidate_rows(case)
    viz = [rule for rule in (visualization or []) if isinstance(rule, dict)]
    viz_by_name = {
        str(rule.get("rule_name") or "").strip(): rule
        for rule in viz
        if str(rule.get("rule_name") or "").strip()
    }
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    delineation_status = str(evaluability.get("delineation_status") or "").strip()
    rule_eval = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    patient_fields = (
        evaluability.get("patient_fields")
        if isinstance(evaluability.get("patient_fields"), dict)
        else {}
    )
    available_patient = {
        str(name)
        for name in (patient_fields.get("available") or [])
        if str(name).strip()
    }
    rows: dict[str, dict[str, Any]] = {}
    items: dict[str, dict[str, Any]] = {}
    next_evidence = 1

    for candidate in case.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        dx_id = str(candidate.get("id") or "").strip()
        if not dx_id:
            continue
        decision, evidence = _decide_candidate(
            dx_id,
            candidate=candidate,
            graph=graph,
            viz_by_name=viz_by_name,
            rule_eval=rule_eval,
            available_patient=available_patient,
            active_qualifiers=_qualifiers_keeping_open(graph, case, viz, dx_id),
            settings=settings,
            delineation_status=delineation_status,
        )
        evidence_ids: list[str] = []
        for item in evidence:
            eid = f"E{next_evidence}"
            next_evidence += 1
            items[eid] = item
            evidence_ids.append(eid)
        rows[dx_id] = _ledger_row(decision, evidence_ids)

    return {"rows": rows, "items": items}


def preclose_status_snapshot(
    case: Mapping[str, Any],
    *,
    graph: nx.DiGraph,
    visualization: list[dict] | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Diagnosis ledger statuses the qualifier-fact step records as before/after."""
    result = preclose_uncontested_rows(
        case,
        graph=graph,
        visualization=visualization,
        config=config,
    )
    snap: dict[str, Any] = {}
    for dx_id, row in (result.get("rows") or {}).items():
        name = str(dx_id or "").strip()
        if not name or not isinstance(row, dict):
            continue
        snap[name] = {"status": str(row.get("status") or "")}
    return snap


def apply_preclose(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph,
    visualization: list[dict] | None = None,
    config: Mapping[str, Any] | None = None,
    case: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write pre-closed ledger rows and evidence items onto ``state``.

    An empty ledger is replaced outright, so the default-on seed matches the
    historical row order and evidence ids. A later call keeps rows the agent
    already decided and refreshes only code or still-open rows. Off seeds every
    candidate open and writes no code evidence, without erasing those agent rows.
    """
    snapshot = state.read()
    payload = dict(case) if case is not None else snapshot.payload("case")
    fresh = preclose_uncontested_rows(
        payload,
        graph=graph,
        visualization=visualization,
        config=config,
    )
    with state.write("preclose") as tx:
        ledger = thaw(tx.current(LEDGER_STORE))
        evidence = thaw(tx.current(EVIDENCE_STORE))
        if not isinstance(ledger, dict):
            ledger = {"schema_version": 1, LEDGER_ROWS_KEY: {}}
        if not isinstance(evidence, dict):
            evidence = {"schema_version": 1, EVIDENCE_ITEMS_KEY: {}}
        existing_rows = ledger.get(LEDGER_ROWS_KEY) if isinstance(ledger.get(LEDGER_ROWS_KEY), dict) else {}
        existing_items = evidence.get(EVIDENCE_ITEMS_KEY) if isinstance(evidence.get(EVIDENCE_ITEMS_KEY), dict) else {}
        merged = _merge_preclose(existing_rows, existing_items, fresh)
        ledger[LEDGER_ROWS_KEY] = merged["rows"]
        evidence[EVIDENCE_ITEMS_KEY] = merged["items"]
        tx.replace(LEDGER_STORE, ledger)
        tx.replace(EVIDENCE_STORE, evidence)
    from reasoning.mapped_context import assign_routing, mapped_context_only
    from reasoning.run_state import CASE_STORE

    if isinstance(payload, dict) and (mapped_context_only(payload) or mapped_context_only(config)):
        assign_routing(payload, graph, ledger)
        with state.write("route_items") as tx:
            tx.replace(CASE_STORE, payload)
    return merged


def _open_candidate_rows(case: Mapping[str, Any]) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    for candidate in case.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        dx_id = str(candidate.get("id") or "").strip()
        if not dx_id:
            continue
        rows[dx_id] = _ledger_row(
            {"status": STATUS_OPEN, "note": "", "missing_fields": []},
            [],
        )
    return {"rows": rows, "items": {}}


def _agent_decision(row: Mapping[str, Any] | None) -> bool:
    if not isinstance(row, Mapping):
        return False
    return str(row.get("decided_by") or "") == "agent"


def _merge_preclose(
    existing_rows: Mapping[str, Any],
    existing_items: Mapping[str, Any],
    fresh: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep agent rows and their evidence, then give fresh code rows new ids.

    Surviving evidence ids are reserved first. A later agent row cannot lose
    its item because an earlier code row reused the same id.
    """
    if not existing_rows:
        return {"rows": dict(fresh.get("rows") or {}), "items": dict(fresh.get("items") or {})}
    rows: dict[str, Any] = {}
    items: dict[str, Any] = {}
    for dx_id, new_row in (fresh.get("rows") or {}).items():
        old = existing_rows.get(dx_id)
        if not _agent_decision(old):
            continue
        kept = dict(old)
        rows[dx_id] = kept
        for eid in kept.get("evidence_ids") or []:
            key = str(eid)
            if key in existing_items:
                items[key] = existing_items[key]
    next_evidence = 1
    for dx_id, new_row in (fresh.get("rows") or {}).items():
        if dx_id in rows:
            continue
        copied = dict(new_row)
        rebound: list[str] = []
        for eid in list(copied.get("evidence_ids") or []):
            source = (fresh.get("items") or {}).get(eid)
            if not isinstance(source, dict):
                continue
            while f"E{next_evidence}" in items:
                next_evidence += 1
            new_id = f"E{next_evidence}"
            next_evidence += 1
            items[new_id] = dict(source)
            rebound.append(new_id)
        copied["evidence_ids"] = rebound
        rows[dx_id] = copied
    return {"rows": rows, "items": items}


def _ledger_row(decision: dict[str, Any], evidence_ids: list[str]) -> dict[str, Any]:
    status = str(decision["status"])
    closed = status != STATUS_OPEN
    return {
        "status": status,
        "decided_by": DECIDED_BY_CODE if closed else None,
        "evidence_ids": list(evidence_ids),
        "missing_fields": list(decision.get("missing_fields") or []),
        "note": str(decision.get("note") or ""),
        "previous": None,
    }


def _decide_candidate(
    dx_id: str,
    *,
    candidate: Mapping[str, Any],
    graph: nx.DiGraph,
    viz_by_name: dict[str, dict[str, Any]],
    rule_eval: Mapping[str, Any],
    available_patient: set[str],
    active_qualifiers: list[dict[str, Any]],
    settings: Mapping[str, Any],
    delineation_status: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rule_ids = [
        str(name)
        for name in (candidate.get("rules") or [])
        if str(name).strip()
    ]
    missing_patient = _missing_needed_patient_fields(graph, dx_id, available_patient)

    open_row = {
        "status": STATUS_OPEN,
        "note": "",
        "missing_fields": missing_patient,
    }
    if not rule_ids:
        return open_row, []

    math_rules: list[dict[str, Any]] = []
    for rule_id in rule_ids:
        rule = dict(viz_by_name.get(rule_id) or {})
        meta = rule_eval.get(rule_id) if isinstance(rule_eval.get(rule_id), Mapping) else {}
        for key in ("unavailable", "missing_patient", "missing_inputs", "status", "value"):
            if key not in rule and isinstance(meta, Mapping) and key in meta:
                rule[key] = meta[key]
        math_rules.append(rule)
    math_status = math_status_from_rules(
        list(candidate.get("active_ordinals") or []),
        math_rules,
        graph=graph,
    )
    if math_status in {MATH_STATUS_UNKNOWN, MATH_STATUS_UNKNOWN_NO_RULE}:
        return open_row, []

    metas = [rule_eval.get(rule_id) or {} for rule_id in rule_ids]
    statuses = [str(meta.get("status") or "") for meta in metas]

    if missing_patient:
        return open_row, []
    if active_qualifiers:
        return open_row, []

    if str(delineation_status or "").strip() == NO_QRS_STATUS:
        return _not_evaluable_decision(
            rule_ids, metas, viz_by_name, delineation_status=delineation_status
        )

    if (
        delineation_status == DELINEATION_MISSING_STATUS
        and all(status not in (RULE_STATUS_FIRED, RULE_STATUS_NOT_FIRED) for status in statuses)
    ):
        return _not_evaluable_decision(
            rule_ids, metas, viz_by_name, delineation_status=delineation_status
        )

    if all(status == RULE_STATUS_NOT_EVALUABLE for status in statuses):
        return _not_evaluable_decision(
            rule_ids, metas, viz_by_name, delineation_status=delineation_status
        )

    if any(status == RULE_STATUS_NOT_EVALUABLE for status in statuses):
        if _not_evaluable_is_patient_only(rule_ids, viz_by_name, graph):
            return open_row, []
        return _not_evaluable_decision(
            rule_ids, metas, viz_by_name, delineation_status=delineation_status
        )

    if all(status == RULE_STATUS_FIRED for status in statuses):
        if all(
            _fired_on_every_evaluable_beat(viz_by_name.get(rule_id) or {}, rule_eval.get(rule_id) or {})
            for rule_id in rule_ids
        ):
            return _present_decision(rule_ids, metas, viz_by_name)
        return open_row, []

    if all(status == RULE_STATUS_NOT_FIRED for status in statuses):
        return _absent_or_open(
            rule_ids,
            metas=metas,
            viz_by_name=viz_by_name,
            graph=graph,
            settings=settings,
            open_row=open_row,
        )

    return open_row, []


def _not_evaluable_decision(
    rule_ids: list[str],
    metas: list[Mapping[str, Any]],
    viz_by_name: Mapping[str, dict[str, Any]],
    *,
    delineation_status: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    missing_inputs: list[str] = []
    analysable = 0
    for rule_id, meta in zip(rule_ids, metas):
        try:
            analysable = max(analysable, int(meta.get("analysable_beats") or 0))
        except (TypeError, ValueError):
            pass
        rule = viz_by_name.get(rule_id) or {}
        for name in rule.get("missing_inputs") or []:
            text = str(name).strip()
            if text and text not in missing_inputs:
                missing_inputs.append(text)

    if missing_inputs:
        claim = "missing input: " + ", ".join(missing_inputs)
    elif str(delineation_status or "").strip() == NO_QRS_STATUS:
        claim = f"{NO_QRS_STATUS}; criterion could not be checked"
    elif str(delineation_status or "").strip() == DELINEATION_MISSING_STATUS:
        claim = f"{DELINEATION_MISSING_STATUS}; criterion could not be checked"
    else:
        claim = "0 analysable beats; criterion not evaluable"
        if analysable:
            claim = "criterion not evaluable (no usable inputs on this window)"

    refs = [f"rule:{rule_id}" for rule_id in rule_ids]
    item = _evidence_item(
        direction="caveat",
        claim=claim,
        refs=refs,
        resolved={
            "analysable_beats": analysable,
            "missing_inputs": missing_inputs,
            "rules": {
                rule_id: {
                    "status": RULE_STATUS_NOT_EVALUABLE,
                    "analysable_beats": (metas[index].get("analysable_beats") or 0),
                }
                for index, rule_id in enumerate(rule_ids)
            },
        },
    )
    return (
        {
            "status": STATUS_UNDETERMINED,
            "note": NOTE_NOT_EVALUABLE,
            "missing_fields": missing_inputs,
        },
        [item],
    )


def _present_decision(
    rule_ids: list[str],
    metas: list[Mapping[str, Any]],
    viz_by_name: Mapping[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    refs: list[str] = []
    resolved_rules: dict[str, Any] = {}
    beat_count = 0
    for rule_id, meta in zip(rule_ids, metas):
        ordinals = [int(b) for b in (meta.get("evaluable_ordinals") or [])]
        beat_count = max(beat_count, len(ordinals))
        span = _ordinal_span(ordinals)
        refs.append(f"rule:{rule_id}@{span}")
        rule = viz_by_name.get(rule_id) or {}
        for trace in iter_traces(rule):
            feature = str(trace.get("node_name") or "").strip()
            if feature:
                refs.append(f"feature:{feature}@{span}")
        resolved_rules[rule_id] = {
            "status": RULE_STATUS_FIRED,
            "analysable_beats": meta.get("analysable_beats") or len(ordinals),
            "evaluable_ordinals": ordinals,
        }
    claim = (
        f"every path rule fired on every analysable beat ({beat_count} beats)"
        if beat_count
        else "every path rule fired on every analysable beat"
    )
    item = _evidence_item(
        direction="supports",
        claim=claim,
        refs=_unique(refs),
        resolved={"rules": resolved_rules},
    )
    return ({"status": STATUS_PRESENT, "note": NOTE_PRESENT, "missing_fields": []}, [item])


def _absent_or_open(
    rule_ids: list[str],
    *,
    metas: list[Mapping[str, Any]],
    viz_by_name: Mapping[str, dict[str, Any]],
    graph: nx.DiGraph,
    settings: Mapping[str, Any],
    open_row: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    min_beats = int(settings["min_beats"])
    for meta in metas:
        try:
            count = int(meta.get("analysable_beats") or 0)
        except (TypeError, ValueError):
            count = 0
        if count < min_beats:
            return open_row, []
    if _truthy_on_evaluable(viz_by_name, rule_ids, metas):
        return open_row, []

    samples_by_rule: dict[str, list[dict[str, Any]]] = {}
    for rule_id, meta in zip(rule_ids, metas):
        rule = viz_by_name.get(rule_id) or {}
        if _noisy_rule(rule):
            return open_row, []
        samples = _deciding_samples(
            rule,
            graph=graph,
            rule_id=rule_id,
            evaluable_ordinals=[int(b) for b in (meta.get("evaluable_ordinals") or [])],
        )
        if samples is None:
            return open_row, []
        if not _all_outside_margin(samples, settings):
            return open_row, []
        samples_by_rule[rule_id] = samples

    refs: list[str] = []
    resolved: dict[str, Any] = {"rules": {}, "deciding_values": []}
    for rule_id, meta in zip(rule_ids, metas):
        ordinals = [int(b) for b in (meta.get("evaluable_ordinals") or [])]
        span = _ordinal_span(ordinals)
        refs.append(f"rule:{rule_id}@{span}")
        resolved["rules"][rule_id] = {
            "status": RULE_STATUS_NOT_FIRED,
            "analysable_beats": meta.get("analysable_beats") or len(ordinals),
            "evaluable_ordinals": ordinals,
        }
        for sample in samples_by_rule[rule_id]:
            feature = str(sample["feature"])
            refs.append(f"feature:{feature}@{span}")
            resolved["deciding_values"].append(sample)

    claim = (
        "criterion evaluated and not met; every deciding value is more than "
        f"{_pct(settings['margin_fraction'])} of its cut-off away from it"
    )
    item = _evidence_item(
        direction="against",
        claim=claim,
        refs=_unique(refs),
        resolved=resolved,
    )
    return ({"status": STATUS_ABSENT, "note": NOTE_ABSENT, "missing_fields": []}, [item])


def _evidence_item(
    *,
    direction: str,
    claim: str,
    refs: list[str],
    resolved: dict[str, Any],
) -> dict[str, Any]:
    return {
        "direction": direction,
        "claim": claim,
        "refs": list(refs),
        "resolved": resolved,
        "source": DECIDED_BY_CODE,
    }


def _fired_on_every_evaluable_beat(rule: Mapping[str, Any], meta: Mapping[str, Any]) -> bool:
    ordinals = [int(b) for b in (meta.get("evaluable_ordinals") or [])]
    if not ordinals:
        return False
    if rule_is_recording_scoped(rule):
        return bool(rule.get("satisfied")) or _truthy(rule.get("value"))
    true_beats = rule_truthy_beats(rule)
    return all(beat in true_beats for beat in ordinals)


def _truthy_on_evaluable(
    viz_by_name: Mapping[str, dict[str, Any]],
    rule_ids: list[str],
    metas: list[Mapping[str, Any]],
) -> bool:
    for rule_id, meta in zip(rule_ids, metas):
        rule = viz_by_name.get(rule_id) or {}
        ordinals = {int(b) for b in (meta.get("evaluable_ordinals") or [])}
        if rule_is_recording_scoped(rule):
            if _truthy(rule.get("value")) or rule.get("satisfied"):
                return True
            continue
        if any(beat in ordinals for beat in rule_truthy_beats(rule)):
            return True
    return False


def _noisy_rule(rule: Mapping[str, Any]) -> bool:
    if _flag_unreliable(rule):
        return True
    for trace in iter_traces(rule):
        if _flag_unreliable(trace):
            return True
    return False


def _flag_unreliable(payload: Mapping[str, Any]) -> bool:
    return bool(
        payload.get("unavailable")
        or payload.get("unreliable")
        or payload.get("uncertain")
        or payload.get("noisy")
    )


def _deciding_samples(
    rule: Mapping[str, Any],
    *,
    graph: nx.DiGraph,
    rule_id: str,
    evaluable_ordinals: list[int],
) -> list[dict[str, Any]] | None:
    """Numeric (feature, value, cut-off) samples, or ``None`` when the margin cannot be checked."""
    formula = _rule_formula(rule, graph, rule_id)
    cutoffs = _expression_cutoffs(formula) if formula else []
    traces = _numeric_traces(rule)
    if not cutoffs:
        if traces:
            return None
        return []

    evaluable = set(evaluable_ordinals)
    samples: list[dict[str, Any]] = []
    for feature, op, cutoff in cutoffs:
        matched = _match_trace(feature, traces)
        if matched is None:
            return None
        name, values = matched
        if not values:
            return None
        used = False
        for beat, value in values.items():
            if evaluable and beat not in evaluable:
                continue
            used = True
            samples.append(
                {
                    "feature": name,
                    "beat": beat,
                    "value": value,
                    "cutoff": cutoff,
                    "op": op,
                }
            )
        if not used:
            if rule_is_recording_scoped(rule) and values:
                beat, value = next(iter(values.items()))
                samples.append(
                    {
                        "feature": name,
                        "beat": beat,
                        "value": value,
                        "cutoff": cutoff,
                        "op": op,
                    }
                )
            else:
                return None
    return samples


def _all_outside_margin(
    samples: list[dict[str, Any]],
    settings: Mapping[str, Any],
) -> bool:
    default_margin = float(settings["margin_fraction"])
    by_feature = settings.get("margin_by_feature") or {}
    for sample in samples:
        margin = _margin_for(str(sample["feature"]), default_margin, by_feature)
        cutoff = float(sample["cutoff"])
        value = float(sample["value"])
        if abs(value - cutoff) <= margin * abs(cutoff):
            return False
    return True


def _margin_for(
    feature: str,
    default_margin: float,
    by_feature: Mapping[str, float],
) -> float:
    if feature in by_feature:
        return float(by_feature[feature])
    best_key = ""
    for key in by_feature:
        if feature == key or feature.startswith(f"{key}_") or key.startswith(f"{feature}_"):
            if len(key) > len(best_key):
                best_key = key
    if best_key:
        return float(by_feature[best_key])
    return default_margin


def _numeric_traces(rule: Mapping[str, Any]) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for trace in iter_traces(rule):
        name = str(trace.get("node_name") or "").strip()
        if not name:
            continue
        values: dict[int, float] = {}
        for beat, value in trace_pairs(trace):
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, (int, float)):
                values[int(beat)] = float(value)
        if values:
            out[name] = values
    return out


def _match_trace(
    feature: str,
    traces: Mapping[str, dict[int, float]],
) -> tuple[str, dict[int, float]] | None:
    if feature in traces:
        return feature, traces[feature]
    matches = [
        name
        for name in traces
        if name == feature or name.startswith(f"{feature}_") or feature.startswith(f"{name}_")
    ]
    if len(matches) == 1:
        name = matches[0]
        return name, traces[name]
    return None


def _rule_formula(rule: Mapping[str, Any], graph: nx.DiGraph, rule_id: str) -> str:
    for key in ("formula", "expression"):
        text = rule.get(key)
        if isinstance(text, str) and text.strip():
            return text.strip()
    if graph.has_node(rule_id):
        data = graph.nodes[rule_id]
        if isinstance(data, dict):
            for key in ("formula", "expression"):
                text = data.get(key)
                if isinstance(text, str) and text.strip():
                    return text.strip()
    return ""


def _expression_cutoffs(expr: str) -> list[tuple[str, str, float]]:
    from graph_building.formula_cutoffs import expression_cutoffs

    return expression_cutoffs(expr)


def _expression_or_branches(expr: str) -> list[str]:
    from graph_building.formula_cutoffs import expression_or_branches

    return expression_or_branches(expr)


def _active_qualifiers(
    graph: nx.DiGraph,
    case: Mapping[str, Any],
    visualization: list[dict[str, Any]],
    diagnosis_id: str,
) -> list[dict[str, Any]]:
    from reasoning.qualifiers import active_qualifiers_for

    return active_qualifiers_for(
        case,
        diagnosis_id,
        graph=graph,
        visualization=visualization,
    )


def _qualifiers_keeping_open(
    graph: nx.DiGraph,
    case: Mapping[str, Any],
    visualization: list[dict[str, Any]],
    diagnosis_id: str,
) -> list[dict[str, Any]]:
    """A row stays open when an applying or undetermined fact hits its tree, else the legacy active set."""
    from reasoning.qualifier_eval import (
        applying_facts_for_diagnosis,
        facts_from_case,
        pending_text_for_diagnosis,
        undetermined_facts_for_diagnosis,
    )

    facts = facts_from_case(case)
    if facts is None:
        active = _active_qualifiers(graph, case, visualization, diagnosis_id)
        pending = pending_text_for_diagnosis(graph, case, diagnosis_id, {})
        if pending:
            return list(active) + [{"qualifier": qid, "applies": None} for qid in pending]
        return active
    # ``applies: None`` is the pending (not yet judged) marker. A judged
    # ``undetermined`` fact keeps the row open too and keeps its own outcome.
    applying = applying_facts_for_diagnosis(graph, diagnosis_id, facts, case=case)
    undetermined = undetermined_facts_for_diagnosis(graph, diagnosis_id, facts, case=case)
    if applying or undetermined:
        return applying + undetermined
    pending = pending_text_for_diagnosis(graph, case, diagnosis_id, facts)
    if pending:
        return [{"qualifier": qid, "applies": None} for qid in pending]
    return []


def _missing_needed_patient_fields(
    graph: nx.DiGraph,
    dx_id: str,
    available: set[str],
) -> list[str]:
    missing: list[str] = []
    available_l = {name.lower() for name in available}
    for node in incoming_math_tree(graph, dx_id):
        if not graph.has_node(node):
            continue
        data = graph.nodes[node]
        if data.get("type") != "Patient":
            continue
        subject_key = str(data.get("subject_key") or node)
        aliases = {str(node), subject_key, str(node).lower(), subject_key.lower()}
        if aliases & available or aliases & available_l:
            continue
        name = str(node)
        if name not in missing:
            missing.append(name)
    return missing


def _not_evaluable_is_patient_only(
    rule_ids: list[str],
    viz_by_name: Mapping[str, dict[str, Any]],
    graph: nx.DiGraph,
) -> bool:
    names: list[str] = []
    for rule_id in rule_ids:
        for raw in (viz_by_name.get(rule_id) or {}).get("missing_inputs") or []:
            text = str(raw).strip()
            if text:
                names.append(text)
    if not names:
        return False
    for name in names:
        if graph.has_node(name) and graph.nodes[name].get("type") == "Patient":
            continue
        return False
    return True


def _ordinal_span(ordinals: list[int]) -> str:
    if not ordinals:
        return "all"
    if len(ordinals) == 1:
        return str(ordinals[0])
    sequential = ordinals == list(range(ordinals[0], ordinals[0] + len(ordinals)))
    if sequential:
        return f"{ordinals[0]}-{ordinals[-1]}"
    return ",".join(str(n) for n in ordinals)


def _unique(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _pct(fraction: float) -> str:
    text = f"{fraction * 100:.1f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0:
        return False
    return bool(value)
