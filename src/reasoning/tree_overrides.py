"""Tree-worker rule overrides, math propagation, and stale-qualifier re-eval."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import networkx as nx
from langchain_core.tools import tool

from kb.qualifier_context import incoming_math_tree
from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status
from reasoning.case_reads import candidate_ids, case_reads, diagnosis_rule_ids, window_ordinals
from reasoning.errors import tool_error
from reasoning.preclose import (
    STATUS_ABSENT,
    STATUS_OPEN,
    STATUS_PRESENT,
    STATUS_UNDETERMINED,
    preclose_status_snapshot,
)
from reasoning.refs import expand_beat_spec
from reasoning.rerun import diff_math_nodes, math_snapshot, rerun_math
from reasoning.run_overrides import (
    BEATS_RECORDING,
    KIND_QUALIFIER,
    KIND_RULE,
    append_entry,
    load_overrides,
    reason_error,
    reason_tool_error,
    record_override_effect,
)
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState
from reasoning.worker_log import load_worker_events, record_worker_event

CLEAN_TREE_REASONING = "Math result stands; no active qualifiers."
_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)
_TRUE = {"true", "yes", "1"}
_FALSE = {"false", "no", "0"}
VERDICTS = (STATUS_PRESENT, STATUS_ABSENT, STATUS_UNDETERMINED)


def tree_nodes(graph: nx.DiGraph | None, diagnosis: str, *, case: Mapping[str, Any] | None = None) -> set[str]:
    dx_id = str(diagnosis or "").strip()
    nodes = {dx_id} if dx_id else set()
    if graph is not None and dx_id:
        nodes |= incoming_math_tree(graph, dx_id)
    if case is not None and dx_id:
        nodes |= set(diagnosis_rule_ids(dict(case), dx_id))
    return {str(item) for item in nodes if str(item).strip()}


def tree_rule_ids(graph: nx.DiGraph | None, diagnosis: str, *, case: Mapping[str, Any] | None = None) -> list[str]:
    nodes = tree_nodes(graph, diagnosis, case=case)
    found: list[str] = []
    if graph is None:
        return sorted(nodes)
    for name in sorted(nodes):
        if graph.has_node(name) and graph.nodes[name].get("type") == "Rule":
            found.append(str(name))
    return found


def tree_qualifier_ids(
    graph: nx.DiGraph | None,
    diagnosis: str,
    *,
    case: Mapping[str, Any] | None = None,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    from reasoning.qualifier_eval import qualifier_ids, qualifier_targets

    tree = tree_nodes(graph, diagnosis, case=case)
    found: list[str] = []
    seen: set[str] = set()
    if graph is not None:
        for qid in qualifier_ids(graph):
            hosts = set(qualifier_targets(graph, qid))
            if hosts & tree and qid not in seen:
                seen.add(qid)
                found.append(qid)
    for qid, row in (facts or {}).items():
        if not isinstance(row, Mapping):
            continue
        hosts = {str(item) for item in (row.get("targets") or []) if str(item).strip()}
        name = str(row.get("qualifier") or qid)
        if name in seen:
            continue
        if hosts & tree:
            seen.add(name)
            found.append(name)
    return found


def diagnoses_hosting_qualifiers(
    graph: nx.DiGraph | None,
    qualifier_ids: Sequence[str],
    *,
    case: Mapping[str, Any] | None = None,
) -> list[str]:
    """Candidate diagnoses whose tree hosts any of ``qualifier_ids`` (``tree_qualifier_ids``)."""
    wanted = {str(item).strip() for item in qualifier_ids if str(item).strip()}
    if not wanted:
        return []
    return [
        dx_id
        for dx_id in candidate_ids(case)
        if wanted & set(tree_qualifier_ids(graph, dx_id, case=case))
    ]


def split_diagnoses_for_workers(
    state: ReasoningRunState,
    graph: nx.DiGraph | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(need_worker, clean)`` for every candidate diagnosis."""
    snapshot = state.read()
    case = snapshot.payload(CASE_STORE)
    names = candidate_ids(case)
    need: list[str] = []
    clean: list[str] = []
    live_update = is_live_update_run(state)
    for dx_id in names:
        if live_update and not _row_open(snapshot, dx_id) and not _tree_has_concern(state, dx_id):
            # Live update: a row ``apply_live_rerun`` closed keeps its previous decision.
            # Qualifier rows that apply to it must not start a tree (nor a code-written result).
            continue
        if tree_needs_worker(state, dx_id, graph=graph, case=case):
            need.append(dx_id)
        else:
            clean.append(dx_id)
    return need, clean


def is_live_update_run(state: ReasoningRunState) -> bool:
    """True for a run seeded by ``apply_live_rerun`` (it writes ``changes_since_last_run``)."""
    from reasoning.run_scope import load_changes_since_last_run

    return bool(str(load_changes_since_last_run(state).get("previous_run_id") or "").strip())


def _row_open(snapshot: Any, dx_id: str) -> bool:
    ledger = snapshot.payload(LEDGER_STORE)
    rows = ledger.get("rows") if isinstance(ledger.get("rows"), dict) else {}
    row = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
    return str((row or {}).get("status") or STATUS_OPEN) == STATUS_OPEN


def tree_needs_worker(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
    case: Mapping[str, Any] | None = None,
) -> bool:
    dx_id = str(diagnosis or "").strip()
    if not dx_id:
        return False
    snapshot = state.read()
    payload = dict(case) if case is not None else snapshot.payload(CASE_STORE)
    ledger = snapshot.payload(LEDGER_STORE)
    rows = ledger.get("rows") if isinstance(ledger.get("rows"), dict) else {}
    row = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
    if str((row or {}).get("status") or STATUS_OPEN) == STATUS_OPEN:
        return True
    if _applying_ids(state, dx_id, graph=graph, case=payload):
        return True
    if undetermined_qualifier_rows(state, dx_id, graph=graph, case=payload):
        return True
    if _tree_has_concern(state, dx_id):
        return True
    return False


def code_written_result(state: ReasoningRunState, diagnosis: str, *, graph: nx.DiGraph | None = None) -> dict[str, Any]:
    """R3-shaped result for a tree with no applying qualifiers, open row, or concern."""
    case = state.read().payload(CASE_STORE)
    status = candidate_math_status(case, diagnosis)
    if status == MATH_STATUS_PENDING:
        status = STATUS_UNDETERMINED
    elif status not in VERDICTS:
        status = STATUS_UNDETERMINED if status in {"", "?"} else str(status)
    label = _diagnosis_label(graph, diagnosis, case)
    snippet = f"{label} is present." if status == STATUS_PRESENT else ""
    return {
        "verdict": status,
        "reasoning": CLEAN_TREE_REASONING,
        "concerns": [],
        "report_snippet": snippet,
    }


def override_rule(
    state: ReasoningRunState,
    diagnosis: str,
    graph: nx.DiGraph | None,
    rule: Any,
    beats: Any,
    value: Any,
    reason: Any,
    propagate: Any = False,
    *,
    llm: Any = None,
    model_name: str = "",
    agent_name: str = "V8",
) -> str:
    try:
        why = reason_error(reason)
        if why:
            return reason_tool_error()
        dx_id = str(diagnosis or "").strip()
        case = state.read().payload(CASE_STORE)
        allowed = tree_rule_ids(graph, dx_id, case=case)
        name = str(rule or "").strip()
        if not name:
            return tool_error("rule", "a rule id is required", allowed or ["(none)"])
        if name not in set(allowed):
            return tool_error("rule", f"{name} is not in this tree", allowed or ["(none)"])
        flag, value_err = _coerce_bool(value, field="value")
        if value_err:
            return value_err
        beat_text, beat_err = _coerce_override_beats(state, beats)
        if beat_err:
            return beat_err
        prop, prop_err = _coerce_bool(propagate, field="propagate")
        if prop_err:
            return prop_err
        old = _rule_old_value(case, name)
        entry = {
            "kind": KIND_RULE,
            "rule": name,
            "beats": beat_text,
            "value": flag,
            "old": old,
            "reason": str(reason).strip(),
            "by": dx_id,
            "propagate": prop,
        }
        stored = append_entry(state, entry)
        applied = (stored.get("entries") or [])[-1] if stored.get("entries") else entry
        entry_id = str((applied or {}).get("id") or "")
        before = math_snapshot(state.read().payload(CASE_STORE))
        changed_nodes = [name]
        changed: list[dict[str, Any]] = []
        reran = False
        if prop:
            result = rerun_math(state, load_overrides(state), graph=graph)
            reran = bool(result.reran)
            after = math_snapshot(state.read().payload(CASE_STORE))
            changed = diff_math_nodes(before, after)
            if changed:
                changed_nodes = [str(item.get("node") or "") for item in changed if item.get("node")]
            else:
                changed_nodes = [name]
        record_override_effect(
            state, [entry_id], changed, label="tree_override_effect", graph=graph
        )
        stale = reevaluate_stale_facts(
            state,
            graph,
            changed_nodes,
            actor_dx=dx_id,
            llm=llm,
            model_name=model_name,
            agent_name=agent_name,
        )
        payload = {
            **entry,
            "reran": reran,
            "changed": changed,
            "reevaluated": list(stale.get("reevaluated") or []),
            "qualifier_changed": list(stale.get("qualifier_changed") or []),
        }
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        case = state.read().payload(CASE_STORE)
        allowed = tree_rule_ids(graph, str(diagnosis or ""), case=case)
        return tool_error("rule", str(exc) or "invalid override_rule", allowed or ["(none)"])


def apply_qualifier(
    state: ReasoningRunState,
    diagnosis: str,
    graph: nx.DiGraph | None,
    qualifier: Any,
    applies: Any,
    reason: Any,
    *,
    llm: Any = None,
    model_name: str = "",
    agent_name: str = "V8",
) -> str:
    from reasoning.qualifier_eval import SOURCE_JUDGED, fact_row, load_facts, qualifier_targets, save_facts

    try:
        why = reason_error(reason)
        if why:
            return reason_tool_error()
        dx_id = str(diagnosis or "").strip()
        case = state.read().payload(CASE_STORE)
        facts = load_facts(state)
        allowed = tree_qualifier_ids(graph, dx_id, case=case, facts=facts)
        qid = str(qualifier or "").strip()
        if not qid:
            return tool_error("qualifier", "a qualifier id is required", allowed or ["(none)"])
        if qid not in set(allowed):
            return tool_error("qualifier", f"{qid} is not in this tree", allowed or ["(none)"])
        flag, applies_err = _coerce_bool(applies, field="applies")
        if applies_err:
            return applies_err
        previous = facts.get(qid) if isinstance(facts.get(qid), dict) else {}
        before_applying = _applying_map(state, graph, facts=facts, case=case)
        before_status = preclose_status_snapshot(case, graph=graph) if graph is not None else {}
        targets = list(previous.get("targets") or [])
        if not targets and graph is not None:
            targets = list(qualifier_targets(graph, qid))
        facts[qid] = fact_row(
            qid,
            applies=flag,
            source=SOURCE_JUDGED,
            reads=previous.get("reads") or [],
            passages=previous.get("passages") or [],
            reason=str(reason).strip(),
            targets=targets,
        )
        entry = {
            "kind": KIND_QUALIFIER,
            "qualifier": qid,
            "applies": flag,
            "reason": str(reason).strip(),
            "by": dx_id,
        }
        stored = append_entry(state, entry)
        save_facts(state, facts, case=state.read().payload(CASE_STORE))
        applied = (stored.get("entries") or [])[-1] if stored.get("entries") else entry
        after_case = state.read().payload(CASE_STORE)
        after_status = (
            preclose_status_snapshot(after_case, graph=graph) if graph is not None else {}
        )
        record_override_effect(
            state,
            [str((applied or {}).get("id") or "")],
            diff_math_nodes(before_status, after_status),
            label="tree_qualifier_effect",
            graph=graph,
        )
        changed = _emit_qualifier_changed(state, graph, actor_dx=dx_id, before=before_applying)
        payload = {**entry, "qualifier_changed": list(changed)}
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        from reasoning.qualifier_eval import load_facts as _load

        case = state.read().payload(CASE_STORE)
        allowed = tree_qualifier_ids(graph, str(diagnosis or ""), case=case, facts=_load(state))
        return tool_error("qualifier", str(exc) or "invalid apply_qualifier", allowed or ["(none)"])


def reevaluate_stale_facts(
    state: ReasoningRunState,
    graph: nx.DiGraph | None,
    changed_nodes: Sequence[str],
    *,
    actor_dx: str,
    llm: Any = None,
    model_name: str = "",
    agent_name: str = "V8",
) -> dict[str, Any]:
    """Re-run facts whose logged graph ``reads`` include a changed node."""
    from kb.qualifier_fields import is_boolean_condition, qualifier_needs_judgement
    from reasoning.qualifier_eval import (
        boolean_facts,
        load_facts,
        save_facts,
    )
    from reasoning.qualifier_judge import judge_qualifier

    changed = {str(item).strip() for item in changed_nodes if str(item).strip()}
    if not changed or graph is None:
        return {"reevaluated": [], "qualifier_changed": []}
    case = state.read().payload(CASE_STORE)
    facts = load_facts(state)
    before_applying = _applying_map(state, graph, facts=facts, case=case)
    stale = [
        str(qid)
        for qid, row in facts.items()
        if isinstance(row, Mapping) and set(row.get("reads") or []) & changed
    ]
    if not stale:
        return {"reevaluated": [], "qualifier_changed": []}
    boolean_stale = [
        qid
        for qid in stale
        if is_boolean_condition(graph, qid) or not qualifier_needs_judgement(graph, qid)
    ]
    text_stale = [qid for qid in stale if qid not in set(boolean_stale)]
    drop = set(boolean_stale)
    if llm is not None:
        drop |= set(text_stale)
    remaining = {qid: dict(row) for qid, row in facts.items() if qid not in drop}
    updated = boolean_facts(case, graph, facts=remaining)
    reevaluated = [qid for qid in boolean_stale]
    for qid in text_stale:
        if llm is None:
            continue
        updated[qid] = judge_qualifier(state, qid, llm=llm, graph=graph, agent_name=agent_name)
        reevaluated.append(qid)
    save_facts(state, updated, case=state.read().payload(CASE_STORE))
    qualifier_changed = _emit_qualifier_changed(
        state,
        graph,
        actor_dx=actor_dx,
        before=before_applying,
    )
    return {"reevaluated": reevaluated, "qualifier_changed": qualifier_changed}


def make_tree_override_tools(
    state: ReasoningRunState,
    *,
    diagnosis: str,
    graph: nx.DiGraph | None = None,
    llm: Any = None,
    model_name: str = "",
    agent_name: str = "V8",
) -> list[Any]:
    dx_id = str(diagnosis or "").strip()

    @tool("override_rule")
    def override_rule_call(rule: str, beats: str, value: bool, reason: str, propagate: bool = False) -> str:
        """Override a rule result on this diagnosis tree. The reason stays on the override.

        Recording-scoped rules take beats ``recording``. Beat-scoped rules take a
        beat range. ``propagate`` recomputes dependent rules and diagnoses from
        the new value.

        Example: {"rule": "ST_Elevation_Rule", "beats": "3-7", "value": false, "reason": "Paced beats; ST-T not readable.", "propagate": true}
        Example: {"rule": "Wide_QRS_Rule", "beats": "recording", "value": true, "reason": "The QRS criterion holds on this recording.", "propagate": true}
        """
        return override_rule(
            state,
            dx_id,
            graph,
            rule,
            beats,
            value,
            reason,
            propagate,
            llm=llm,
            model_name=model_name,
            agent_name=agent_name,
        )

    @tool("apply_qualifier")
    def apply_qualifier_call(qualifier: str, applies: bool, reason: str) -> str:
        """Record a judged qualifier fact this worker revisits.

        Example: {"qualifier": "Paced_Rhythm_Qualifier", "applies": true, "reason": "Pacing spikes precede each QRS on this window."}
        """
        return apply_qualifier(
            state,
            dx_id,
            graph,
            qualifier,
            applies,
            reason,
            llm=llm,
            model_name=model_name,
            agent_name=agent_name,
        )

    return [override_rule_call, apply_qualifier_call]


def _applying_ids(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None,
    case: Mapping[str, Any] | None = None,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    from reasoning.qualifier_eval import (
        OUTCOME_APPLIES,
        applying_facts_for_diagnosis,
        fact_outcome,
        load_facts,
    )

    payload = dict(case) if case is not None else state.read().payload(CASE_STORE)
    known = facts if facts is not None else load_facts(state)
    if graph is not None:
        rows = applying_facts_for_diagnosis(graph, diagnosis, known, case=payload)
        return [str(row.get("qualifier") or "") for row in rows if row.get("qualifier")]
    tree = tree_nodes(graph, diagnosis, case=payload)
    found: list[str] = []
    for qid, row in known.items():
        if fact_outcome(row) != OUTCOME_APPLIES:
            continue
        hosts = {str(item) for item in (row.get("targets") or []) if str(item).strip()}
        if hosts & tree:
            found.append(str(row.get("qualifier") or qid))
    return found


def undetermined_qualifier_rows(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None,
    case: Mapping[str, Any] | None = None,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Judged qualifiers on this tree that are neither applying nor not-applying: ``undetermined``."""
    from reasoning.qualifier_eval import (
        OUTCOME_UNDETERMINED,
        fact_outcome,
        load_facts,
        undetermined_facts_for_diagnosis,
    )

    payload = dict(case) if case is not None else state.read().payload(CASE_STORE)
    known = facts if facts is not None else load_facts(state)
    if graph is not None:
        return undetermined_facts_for_diagnosis(graph, diagnosis, known, case=payload)
    tree = tree_nodes(graph, diagnosis, case=payload)
    found: list[dict[str, Any]] = []
    for qid, row in known.items():
        if fact_outcome(row) != OUTCOME_UNDETERMINED:
            continue
        hosts = {str(item) for item in (row.get("targets") or []) if str(item).strip()}
        if hosts & tree:
            found.append(dict(row))
    return found


def _applying_map(
    state: ReasoningRunState,
    graph: nx.DiGraph | None,
    *,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
    case: Mapping[str, Any] | None = None,
) -> dict[str, set[str]]:
    payload = dict(case) if case is not None else state.read().payload(CASE_STORE)
    out: dict[str, set[str]] = {}
    for dx_id in candidate_ids(payload):
        out[dx_id] = set(_applying_ids(state, dx_id, graph=graph, case=payload, facts=facts))
    return out


def _emit_qualifier_changed(
    state: ReasoningRunState,
    graph: nx.DiGraph | None,
    *,
    actor_dx: str,
    before: Mapping[str, set[str]],
) -> list[dict[str, Any]]:
    after = _applying_map(state, graph)
    events: list[dict[str, Any]] = []
    actor = str(actor_dx or "").strip()
    affected: list[str] = []
    for dx_id, now in after.items():
        if dx_id == actor:
            continue
        was = before.get(dx_id) or set()
        if now == was:
            continue
        payload = {
            "tree": dx_id,
            "added": sorted(now - was),
            "removed": sorted(was - now),
        }
        record_worker_event(state.run_dir, actor or dx_id, "qualifier_changed", payload)
        events.append(payload)
        affected.append(dx_id)
    if affected:
        from reasoning.freeze import mark_tree_reeval

        mark_tree_reeval(state, affected)
    return events


def _tree_has_concern(state: ReasoningRunState, diagnosis: str) -> bool:
    for event in load_worker_events(state.run_dir, str(diagnosis or "").strip()):
        if str(event.get("kind") or "") != "result":
            continue
        concerns = event.get("concerns")
        if isinstance(concerns, list) and concerns:
            return True
    return False


def _diagnosis_label(graph: nx.DiGraph | None, diagnosis: str, case: Mapping[str, Any]) -> str:
    dx_id = str(diagnosis or "").strip()
    if graph is not None and graph.has_node(dx_id):
        name = str(graph.nodes[dx_id].get("Name") or graph.nodes[dx_id].get("name") or "").strip()
        if name:
            return name
    reads = case_reads(dict(case)).get("diagnoses") if case else {}
    row = reads.get(dx_id) if isinstance(reads, dict) else None
    if isinstance(row, dict):
        label = str(row.get("Name") or row.get("name") or "").strip()
        if label:
            return label
    return dx_id


def _rule_old_value(case: Mapping[str, Any], rule: str) -> Any:
    reads = case_reads(dict(case))
    row = (reads.get("rules") or {}).get(rule) if isinstance(reads.get("rules"), dict) else None
    if not isinstance(row, dict):
        return None
    if row.get("recording_output") is not None:
        return row.get("recording_output")
    outputs = row.get("outputs")
    if isinstance(outputs, dict) and outputs:
        return dict(outputs)
    return row.get("satisfied")


def _coerce_bool(value: Any, *, field: str) -> tuple[bool | None, str | None]:
    if isinstance(value, bool):
        return value, None
    if isinstance(value, (int, float)) and value in (0, 1) and not isinstance(value, bool):
        if int(value) in (0, 1) and float(value) in (0.0, 1.0):
            return bool(int(value)), None
    text = str(value or "").strip().lower()
    if text in _TRUE:
        return True, None
    if text in _FALSE:
        return False, None
    return None, tool_error(field, "must be true or false", [True, False])


def _coerce_override_beats(state: ReasoningRunState, beats: Any) -> tuple[str | None, str | None]:
    text = str(beats or "").strip()
    if not text:
        return None, tool_error(
            "beats",
            "a beat range or recording is required",
            f"{BEATS_RECORDING}, all, or a beat range such as 3-7",
        )
    lower = text.lower()
    if lower in {BEATS_RECORDING, "all"}:
        return BEATS_RECORDING if lower == BEATS_RECORDING else "all", None
    ordinals = window_ordinals(state.read().payload(CASE_STORE))
    expanded, err = expand_beat_spec(text, ordinals)
    if err or expanded is None:
        allowed = ",".join(str(item) for item in ordinals) if ordinals else "(none)"
        return None, tool_error("beats", err or "invalid beat range", allowed)
    return text, None
