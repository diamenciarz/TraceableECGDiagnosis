"""Worker return_result enrichment and lead-view helpers (STA-157 / R3)."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import networkx as nx

from reasoning.report_model import STANDARD_LEADS
from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status
from reasoning.case_reads import candidate_ids, case_reads, diagnosis_rule_ids, feature_ids, rule_ids
from reasoning.errors import tool_error
from reasoning.fired_beats import fired_ordinals, has_only_unattributed_outputs
from reasoning.preclose import STATUS_UNDETERMINED
from reasoning.refs import BEATS_ALL, SCHEME_RULE, compact_ordinals, format_ref
from reasoning.rerun import diff_math_nodes, math_snapshot
from reasoning.run_overrides import (
    KIND_QUALIFIER,
    KIND_RULE,
    effective_entries,
    load_overrides,
    qualifier_entries,
    rule_entries,
)
from reasoning.run_state import CASE_STORE, ReasoningRunState
from reasoning.tree_overrides import tree_nodes
from reasoning.worker_log import load_worker_events

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)
_LEAD_IDS = {item for item in STANDARD_LEADS} | {item.lower() for item in STANDARD_LEADS}


def concern_allowed_ids(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
) -> list[str]:
    case = state.read().payload(CASE_STORE)
    allowed: set[str] = set(candidate_ids(case))
    allowed |= set(feature_ids(case))
    allowed |= set(rule_ids(case))
    allowed |= set(diagnosis_rule_ids(dict(case), diagnosis))
    allowed |= set(_LEAD_IDS)
    allowed |= {canonicalize_lead(item) for item in STANDARD_LEADS}
    if graph is not None:
        allowed |= tree_nodes(graph, diagnosis, case=case)
    return sorted(item for item in allowed if str(item).strip())


def canonicalize_lead(lead: str) -> str:
    from reasoning.refs import canonicalize_lead as _canon

    return _canon(lead)


def coerce_concerns(value: Any, allowed: Sequence[str]) -> tuple[list[dict[str, str]] | None, str | None]:
    if value is None or value == "":
        return [], None
    parsed = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return [], None
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return None, f"concerns is not valid JSON: {exc}"
        else:
            return None, "concerns must be a list of {node, note} objects"
    if isinstance(parsed, tuple):
        parsed = list(parsed)
    if not isinstance(parsed, list):
        return None, "concerns must be a list of {node, note} objects"
    allowed_set = {str(item).strip() for item in allowed if str(item).strip()}
    allowed_set |= {item.lower() for item in allowed_set}
    rows: list[dict[str, str]] = []
    for index, item in enumerate(parsed):
        if not isinstance(item, Mapping):
            return None, f"concern {index + 1} must be an object with node and note"
        node = str(item.get("node") or "").strip()
        note = str(item.get("note") or "").strip()
        if not node:
            return None, f"concern {index + 1} needs a node id"
        if not note:
            return None, f"concern {index + 1} needs a one-sentence note"
        canon = canonicalize_lead(node)
        if node not in allowed_set and canon not in allowed_set and node.lower() not in allowed_set:
            return None, f"{node} is not a lead or case node id"
        rows.append({"node": canon if canon in allowed_set else node, "note": note})
    return rows, None


def tree_math_snapshot(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
) -> dict[str, Any]:
    case = state.read().payload(CASE_STORE)
    full = math_snapshot(case)
    nodes = tree_nodes(graph, diagnosis, case=case)
    return {name: full[name] for name in sorted(nodes) if name in full}


def infer_worker_beats(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
    overrides: list[dict[str, Any]] | None = None,
) -> str:
    case = state.read().payload(CASE_STORE)
    snap = math_snapshot(case).get(str(diagnosis or "").strip()) or {}
    active: list[int] = []
    for item in snap.get("active_ordinals") or []:
        try:
            active.append(int(item))
        except (TypeError, ValueError):
            continue
    beat_specs: list[str] = []
    if active:
        beat_specs.append(compact_ordinals(active))
    for entry in overrides or []:
        if str(entry.get("kind") or "") != KIND_RULE:
            continue
        spec = str(entry.get("beats") or "").strip()
        if spec and spec not in beat_specs:
            beat_specs.append(spec)
    if not beat_specs:
        return BEATS_ALL
    if len(beat_specs) == 1:
        return beat_specs[0]
    return beat_specs[0]


def worker_tree_overrides(state: ReasoningRunState, diagnosis: str) -> list[dict[str, Any]]:
    dx_id = str(diagnosis or "").strip()
    payload = load_overrides(state)
    found: list[dict[str, Any]] = []
    for entry in effective_entries(payload.get("entries") or []):
        if str(entry.get("by") or "") != dx_id:
            continue
        if str(entry.get("kind") or "") not in {KIND_RULE, KIND_QUALIFIER}:
            continue
        found.append(dict(entry))
    return found


def worker_qualifier_results(state: ReasoningRunState, diagnosis: str) -> list[dict[str, Any]]:
    dx_id = str(diagnosis or "").strip()
    return [dict(item) for item in qualifier_entries(load_overrides(state)) if str(item.get("by") or "") == dx_id]


def worker_rule_overrides(state: ReasoningRunState, diagnosis: str) -> list[dict[str, Any]]:
    dx_id = str(diagnosis or "").strip()
    return [dict(item) for item in rule_entries(load_overrides(state)) if str(item.get("by") or "") == dx_id]


def session_math_changed(
    run_dir: Any,
    worker_id: str,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None,
    state: ReasoningRunState,
) -> list[dict[str, Any]]:
    before: dict[str, Any] = {}
    for event in load_worker_events(run_dir, worker_id):
        if str(event.get("kind") or "") != "started":
            continue
        snap = event.get("math_tree")
        if isinstance(snap, dict):
            before = dict(snap)
            break
    if not before:
        return []
    after = tree_math_snapshot(state, diagnosis, graph=graph)
    return diff_math_nodes(before, after)


def infer_worker_refs(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
    overrides: list[dict[str, Any]] | None = None,
) -> list[str]:
    case = state.read().payload(CASE_STORE)
    reads = case_reads(case)
    tree = tree_nodes(graph, diagnosis, case=case)
    refs: list[str] = []
    seen: set[str] = set()

    def add(ref: str) -> None:
        text = str(ref or "").strip()
        if text and text not in seen:
            seen.add(text)
            refs.append(text)

    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    eval_meta = (case or {}).get("evaluability") or {}
    eval_rules = eval_meta.get("rules") if isinstance(eval_meta.get("rules"), dict) else {}

    def rule_ref(rule_id: str, beats_spec: str | None = None) -> str:
        """The ref for one rule: where it fired, never the diagnosis beats."""
        if beats_spec:
            return format_ref(SCHEME_RULE, rule_id, beats=beats_spec)
        row = rules.get(rule_id)
        row = row if isinstance(row, dict) else {}
        fired = fired_ordinals(row)
        if fired:
            return format_ref(SCHEME_RULE, rule_id, beats=fired)
        if has_only_unattributed_outputs(row):
            return format_ref(SCHEME_RULE, rule_id, beats=None)
        meta = eval_rules.get(rule_id) if isinstance(eval_rules.get(rule_id), dict) else {}
        evaluable = row.get("evaluable_ordinals") or meta.get("evaluable_ordinals") or []
        return format_ref(SCHEME_RULE, rule_id, beats=[int(item) for item in evaluable] or None)

    for name, row in rules.items():
        if name not in tree:
            continue
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or "") == "fired" or row.get("satisfied"):
            add(rule_ref(name))
    for entry in overrides or []:
        if str(entry.get("kind") or "") != KIND_RULE:
            continue
        rule = str(entry.get("rule") or "").strip()
        if not rule:
            continue
        add(rule_ref(rule, str(entry.get("beats") or "").strip() or None))
    from reasoning.qualifier_eval import OUTCOME_APPLIES, fact_outcome, load_facts

    facts = load_facts(state)
    for qid, row in facts.items():
        if fact_outcome(row) != OUTCOME_APPLIES:
            continue
        hosts = {str(item) for item in (row.get("targets") or []) if str(item).strip()}
        if not (hosts & tree):
            continue
        for trigger in row.get("reads") or []:
            trigger_id = str(trigger).strip()
            if trigger_id in tree:
                add(rule_ref(trigger_id))
    return refs


def complete_worker_result(
    state: ReasoningRunState,
    diagnosis: str,
    worker_fields: Mapping[str, Any],
    *,
    graph: nx.DiGraph | None = None,
    run_dir: Any = None,
    worker_id: str = "",
) -> dict[str, Any]:
    dx_id = str(diagnosis or "").strip()
    wid = str(worker_id or dx_id).strip()
    overrides = worker_tree_overrides(state, dx_id)
    rule_overrides = worker_rule_overrides(state, dx_id)
    qualifier_results = worker_qualifier_results(state, dx_id)
    from reasoning.tree_overrides import undetermined_qualifier_rows

    qualifiers_undetermined = [
        {"qualifier": str(row.get("qualifier") or ""), "reason": str(row.get("reason") or "")}
        for row in undetermined_qualifier_rows(state, dx_id, graph=graph)
    ]
    refs = infer_worker_refs(state, dx_id, graph=graph, overrides=rule_overrides)
    beats = infer_worker_beats(state, dx_id, graph=graph, overrides=rule_overrides)
    math_changed: list[dict[str, Any]] = []
    if run_dir is not None:
        math_changed = session_math_changed(run_dir, wid, dx_id, graph=graph, state=state)
    payload = {
        "verdict": str(worker_fields.get("verdict") or "").strip(),
        "reasoning": str(worker_fields.get("reasoning") or "").strip(),
        "concerns": list(worker_fields.get("concerns") or []),
        "report_snippet": str(worker_fields.get("report_snippet") or "").strip(),
        "beats": beats,
        "overrides": rule_overrides,
        "qualifiers_applied": qualifier_results,
        "qualifiers_undetermined": qualifiers_undetermined,
        "math_changed": math_changed,
        "refs": refs,
        "argument": str(worker_fields.get("reasoning") or "").strip(),
    }
    return payload


def worker_result_is_changed_or_uncertain(
    state: ReasoningRunState,
    diagnosis: str,
    result: Mapping[str, Any],
    *,
    graph: nx.DiGraph | None = None,
) -> bool:
    if not isinstance(result, Mapping):
        return False
    if result.get("overrides") or result.get("qualifiers_applied") or result.get("qualifiers_undetermined"):
        return True
    concerns = result.get("concerns")
    if isinstance(concerns, list) and concerns:
        return True
    verdict = str(result.get("verdict") or "").strip().lower()
    if verdict == STATUS_UNDETERMINED:
        return True
    case = state.read().payload(CASE_STORE)
    math_status = candidate_math_status(case, diagnosis)
    math_text = str(math_status or "").strip().lower()
    if math_text == MATH_STATUS_PENDING:
        return True
    if verdict and verdict != math_text:
        return True
    if result.get("math_changed"):
        return True
    return False


def worker_status_line(result: Mapping[str, Any]) -> str:
    verdict = str(result.get("verdict") or "").strip()
    reasoning = str(result.get("reasoning") or result.get("argument") or "").strip()
    snippet = str(result.get("report_snippet") or "").strip()
    text = reasoning or snippet
    if verdict and text:
        return f"{verdict}: {text}"
    return verdict or text or ""


def concern_error(message: str, allowed: Sequence[str]) -> str:
    return tool_error("concerns", message, allowed or ["(none)"])


__all__ = [
    "coerce_concerns",
    "complete_worker_result",
    "concern_allowed_ids",
    "concern_error",
    "infer_worker_refs",
    "tree_math_snapshot",
    "worker_result_is_changed_or_uncertain",
    "worker_status_line",
]
