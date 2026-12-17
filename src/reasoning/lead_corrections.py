"""Lead global corrections: conflicts, accept_verdicts, signal-check resume (STA-158 / R4)."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import networkx as nx

from reasoning.case_reads import candidate_ids, diagnosis_rule_ids, split_feature_id, window_ordinals
from reasoning.decide import decide
from reasoning.errors import error_without_allowed_dump, tool_error
from reasoning.freeze import (
    freeze_values,
    maybe_auto_freeze,
    reeval_pending,
)
from reasoning.preclose import STATUS_ABSENT, STATUS_PRESENT, STATUS_UNDETERMINED
from reasoning.refs import BEATS_ALL, SCHEME_RULE, canonicalize_lead, expand_beat_spec, format_ref
from reasoning.run_overrides import (
    BEATS_RECORDING,
    KIND_RULE,
)
from reasoning.run_state import CASE_STORE, ReasoningRunState
from reasoning.tree_overrides import tree_nodes
from reasoning.worker_log import START_ERROR_WORKER_ID, load_worker_events, load_worker_index
from reasoning.worker_spec import is_signal_check_worker_id, item_from_tree_id
from reasoning.workers import diagnosis_dependencies, linked_diagnoses

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)
_CLOSED = {STATUS_PRESENT, STATUS_ABSENT, STATUS_UNDETERMINED}


def latest_result_event(run_dir: Any, worker_id: str) -> dict[str, Any]:
    latest: dict[str, Any] = {}
    for event in load_worker_events(run_dir, str(worker_id or "").strip()):
        if str(event.get("kind") or "") == "result":
            latest = dict(event)
    return latest


def latest_results(state: ReasoningRunState) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    index = load_worker_index(state.run_dir)
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        worker_id = str(row.get("id") or "").strip()
        if (
            not worker_id
            or worker_id == START_ERROR_WORKER_ID
            or is_signal_check_worker_id(worker_id)
        ):
            continue
        diagnosis = str(row.get("diagnosis") or item_from_tree_id(worker_id)).strip() or worker_id
        result = latest_result_event(state.run_dir, worker_id)
        if result:
            found[diagnosis] = result
    return found


def trees_owning_node(
    state: ReasoningRunState,
    node: str,
    *,
    graph: nx.DiGraph | None,
) -> list[str]:
    case = state.read().payload(CASE_STORE)
    target = str(node or "").strip()
    if not target:
        return []
    canon = canonicalize_lead(target)
    owners: list[str] = []
    for dx_id in candidate_ids(case):
        tree = tree_nodes(graph, dx_id, case=case)
        if target in tree or canon in tree:
            owners.append(dx_id)
            continue
        for item in tree:
            _stem, lead = split_feature_id(str(item))
            if lead and canonicalize_lead(lead) == canon:
                owners.append(dx_id)
                break
    return owners


def attributed_concerns(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for dx_id, result in latest_results(state).items():
        for item in result.get("concerns") or []:
            if not isinstance(item, Mapping):
                continue
            node = str(item.get("node") or "").strip()
            note = str(item.get("note") or "").strip()
            if not node or not note:
                continue
            owners = trees_owning_node(state, node, graph=graph) or [dx_id]
            for owner in owners:
                rows.append({"node": node, "note": note, "from": dx_id, "tree": owner})
    return rows


def list_conflicts(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None,
) -> list[dict[str, Any]]:
    case = state.read().payload(CASE_STORE)
    among = candidate_ids(case)
    window = window_ordinals(case)
    results = latest_results(state)
    found: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def add(item: dict[str, Any]) -> None:
        trees = tuple(sorted(str(name) for name in (item.get("trees") or []) if str(name).strip()))
        key = (str(item.get("kind") or ""), trees)
        if key in seen:
            return
        seen.add(key)
        found.append(item)

    for actor, events in _qualifier_changed_events(state):
        tree = str(events.get("tree") or "").strip()
        if not tree:
            continue
        trees = [
            name
            for name in (actor, tree)
            if name and not is_signal_check_worker_id(name)
        ]
        if tree not in trees:
            trees.append(tree)
        add(
            {
                "kind": "qualifier_changed",
                "trees": sorted(set(trees)),
                "added": list(events.get("added") or []),
                "removed": list(events.get("removed") or []),
            }
        )

    if graph is None:
        return found
    for dx_id, result in results.items():
        for other in linked_diagnoses(graph, dx_id, among=among):
            peer = results.get(other)
            if not peer:
                continue
            clash = _proposal_clash(
                state,
                graph,
                left_id=dx_id,
                left=result,
                right_id=other,
                right=peer,
                window=window,
            )
            if clash:
                add(clash)
    return found


def uncontested_ids(state: ReasoningRunState, *, graph: nx.DiGraph | None) -> list[str]:
    contested: set[str] = set()
    for item in list_conflicts(state, graph=graph):
        for name in item.get("trees") or []:
            text = str(name or "").strip()
            if text:
                contested.add(text)
    allowed: list[str] = []
    results = latest_results(state)
    for dx_id in candidate_ids(state.read().payload(CASE_STORE)):
        result = results.get(dx_id) or {}
        if not str(result.get("verdict") or "").strip():
            continue
        if dx_id in contested:
            continue
        allowed.append(dx_id)
    return allowed


def _error_for_diagnosis(diagnosis: str, error: str) -> str:
    """``Error: <dx>: <field>: <why>`` so a failed batch names the diagnosis first."""
    head = "Error: "
    text = str(error)
    body = text[len(head):] if text.startswith(head) else text
    return f"{head}{diagnosis}: {body}"


def accept_verdicts(
    state: ReasoningRunState,
    diagnoses: Any,
    *,
    graph: nx.DiGraph | None = None,
) -> str:
    """Write ledger rows for uncontested worker proposals via ``decide``."""
    try:
        allowed = uncontested_ids(state, graph=graph)
        names, err = _coerce_diagnoses(diagnoses, allowed, state)
        if err:
            return err
        results = latest_results(state)
        written: list[Any] = []
        for dx_id in names:
            result = results.get(dx_id) or {}
            payload, decide_err = _decide_from_result(state, dx_id, result)
            if decide_err:
                return _error_for_diagnosis(dx_id, decide_err)
            written.append(json.loads(payload) if payload.lstrip().startswith("{") else payload)
        maybe_auto_freeze(state)
        return json.dumps({"accepted": names, "rows": written}, ensure_ascii=False, default=str)
    except _BAD_INPUT as exc:
        return tool_error(
            "diagnoses",
            str(exc) or "invalid accept_verdicts",
            uncontested_ids(state, graph=graph) or ["(none)"],
        )


def resume_signal_check(
    state: ReasoningRunState,
    concern: Any,
    *,
    llm: Any,
    graph: nx.DiGraph | None = None,
    model_name: str = "",
    agent_name: str = "V8",
) -> str:
    """Resume the phase 0 worker. Downstream work lives on SIGNAL_CHECK_KIND.after_resume."""
    from reasoning.signal_check import resume_signal_check_worker

    try:
        text = str(concern or "").strip()
        if not text:
            return tool_error(
                "concern",
                "a concern is required",
                "V2 amplitude looks clipped on beats 1-2.",
            )
        if llm is None:
            return tool_error(
                "concern",
                "a model is required to resume the signal check",
                "V2 amplitude looks clipped on beats 1-2.",
            )
        outcome = resume_signal_check_worker(
            state,
            text,
            llm=llm,
            model_name=model_name,
            agent_name=agent_name,
            graph=graph,
        )
        payload = dict(outcome.after or {})
        if not payload:
            payload = {
                "status": outcome.status,
                "summary": outcome.argument or "",
                "error": outcome.error,
                "pending": reeval_pending(state),
            }
        return json.dumps(payload, ensure_ascii=False, default=str)
    except _BAD_INPUT as exc:
        return tool_error(
            "concern",
            str(exc) or "invalid resume_signal_check",
            "V2 amplitude looks clipped on beats 1-2.",
        )


def _affected_trees(
    state: ReasoningRunState,
    graph: nx.DiGraph | None,
    changed: Sequence[Mapping[str, Any]],
    qualifier_changed: Sequence[Mapping[str, Any]],
) -> list[str]:
    case = state.read().payload(CASE_STORE)
    nodes = {str(item.get("node") or "").strip() for item in changed if item.get("node")}
    found: list[str] = []
    seen: set[str] = set()
    for dx_id in candidate_ids(case):
        tree = tree_nodes(graph, dx_id, case=case)
        if nodes & tree and dx_id not in seen:
            seen.add(dx_id)
            found.append(dx_id)
    for item in qualifier_changed:
        tree = str(item.get("tree") or "").strip()
        if tree and tree not in seen:
            seen.add(tree)
            found.append(tree)
    return found


def _qualifier_changed_events(state: ReasoningRunState) -> list[tuple[str, dict[str, Any]]]:
    """Read qualifier_changed events from disk. The event is not an index row."""
    from ecgpipeline.worker_threads import worker_id_from_dir_name
    from reasoning.worker_log import workers_root

    rows: list[tuple[str, dict[str, Any]]] = []
    index = load_worker_index(state.run_dir)
    diagnosis_by_id = {
        str(row.get("id") or "").strip(): str(row.get("diagnosis") or row.get("id") or "").strip()
        for row in (index.get("workers") or [])
        if isinstance(row, dict) and str(row.get("id") or "").strip()
    }
    root = workers_root(state.run_dir)
    if not root.is_dir():
        return rows
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        worker_id = worker_id_from_dir_name(path.name)
        if not worker_id or worker_id == START_ERROR_WORKER_ID:
            continue
        diagnosis = diagnosis_by_id.get(worker_id) or item_from_tree_id(worker_id) or worker_id
        for event in load_worker_events(state.run_dir, worker_id):
            if str(event.get("kind") or "") != "qualifier_changed":
                continue
            rows.append((diagnosis, dict(event)))
    return rows


def _proposal_clash(
    state: ReasoningRunState,
    graph: nx.DiGraph,
    *,
    left_id: str,
    left: Mapping[str, Any],
    right_id: str,
    right: Mapping[str, Any],
    window: Sequence[int],
) -> dict[str, Any] | None:
    left_verdict = str(left.get("verdict") or "").strip().lower()
    right_verdict = str(right.get("verdict") or "").strip().lower()
    case = state.read().payload(CASE_STORE)
    left_tree = tree_nodes(graph, left_id, case=case)
    left_deps = diagnosis_dependencies(graph, left_id)
    left_beats = str(left.get("beats") or BEATS_ALL).strip() or BEATS_ALL
    if left_verdict == STATUS_PRESENT and right_verdict == STATUS_ABSENT and right_id in left_deps:
        right_beats = str(right.get("beats") or BEATS_ALL).strip() or BEATS_ALL
        if _beats_overlap(left_beats, right_beats, window):
            return {
                "kind": "proposals",
                "trees": sorted([left_id, right_id]),
                "beats": left_beats,
                "note": f"{left_id} proposes present while {right_id} proposes absent on a linked input",
            }
    for entry in right.get("overrides") or []:
        if not isinstance(entry, Mapping):
            continue
        if str(entry.get("kind") or "") != KIND_RULE:
            continue
        if entry.get("value") is True:
            continue
        rule = str(entry.get("rule") or "").strip()
        if not rule:
            continue
        if rule not in left_tree and right_id not in left_deps:
            continue
        spec = str(entry.get("beats") or BEATS_ALL).strip() or BEATS_ALL
        if not _beats_overlap(left_beats, spec, window):
            continue
        if left_verdict != STATUS_PRESENT:
            continue
        return {
            "kind": "proposals",
            "trees": sorted([left_id, right_id]),
            "beats": spec,
            "note": f"{left_id} proposes present while {right_id} override removes its input",
        }
    return None


def _beats_overlap(left: str, right: str, window: Sequence[int]) -> bool:
    a = str(left or BEATS_ALL).strip() or BEATS_ALL
    b = str(right or BEATS_ALL).strip() or BEATS_ALL
    if a.lower() in {BEATS_ALL, BEATS_RECORDING} or b.lower() in {BEATS_ALL, BEATS_RECORDING}:
        return True
    left_ord, left_err = expand_beat_spec(a, window)
    right_ord, right_err = expand_beat_spec(b, window)
    if left_err or right_err or left_ord is None or right_ord is None:
        return True
    return bool(set(left_ord) & set(right_ord))


def _decide_from_result(
    state: ReasoningRunState,
    diagnosis: str,
    result: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    verdict = str(result.get("verdict") or "").strip().lower()
    if verdict not in _CLOSED:
        return None, tool_error(
            "diagnoses",
            f"{diagnosis} has a conflict or no proposal",
            uncontested_ids(state, graph=_graph_from_state(state)) or ["(none)"],
        )
    reasoning = str(result.get("reasoning") or result.get("argument") or "").strip()
    refs = [str(item) for item in (result.get("refs") or []) if str(item).strip()]
    beats = str(result.get("beats") or BEATS_ALL).strip() or BEATS_ALL
    if not refs:
        case = state.read().payload(CASE_STORE)
        for rule in diagnosis_rule_ids(case, diagnosis):
            refs.append(format_ref(SCHEME_RULE, rule, beats=beats))
    items: list[dict[str, Any]] = []
    if verdict == STATUS_PRESENT:
        items = [{"direction": "supports", "claim": reasoning or verdict, "refs": refs}]
    elif verdict == STATUS_ABSENT:
        items = [{"direction": "against", "claim": reasoning or verdict, "refs": refs}]
    elif refs and reasoning:
        items = [{"direction": "caveat", "claim": reasoning, "refs": refs}]
    payload = decide(
        state,
        diagnosis,
        verdict,
        evidence_items=items or None,
        beats=beats,
    )
    if str(payload).startswith("Error:"):
        return None, error_without_allowed_dump(
            payload,
            f"inspect_diagnosis(diagnoses=[{diagnosis!r}]) shows this diagnosis's rule refs, "
            "inspect_rule(rule=<id>) one rule",
        )
    return payload, None


def _graph_from_state(state: ReasoningRunState) -> nx.DiGraph | None:
    from reasoning.seed import load_graph_from_case

    graph, _err = load_graph_from_case(state.read().payload(CASE_STORE))
    return graph


def _coerce_diagnoses(
    value: Any,
    allowed: Sequence[str],
    state: ReasoningRunState,
) -> tuple[list[str] | None, str | None]:
    parsed = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None, tool_error(
                "diagnoses",
                "a list of diagnosis ids is required",
                allowed or ["(none)"],
            )
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return None, tool_error(
                    "diagnoses",
                    f"diagnoses is not valid JSON: {exc}",
                    allowed or ["(none)"],
                )
        else:
            parsed = [text]
    if isinstance(parsed, tuple):
        parsed = list(parsed)
    if not isinstance(parsed, list) or not parsed:
        return None, tool_error(
            "diagnoses",
            "a list of diagnosis ids is required",
            allowed or ["(none)"],
        )
    names: list[str] = []
    candidates = set(candidate_ids(state.read().payload(CASE_STORE)))
    allowed_set = set(allowed)
    for item in parsed:
        dx_id = str(item or "").strip()
        if not dx_id:
            return None, tool_error(
                "diagnoses",
                "a diagnosis id is required",
                allowed or ["(none)"],
            )
        if dx_id not in candidates:
            if not candidates:
                from reasoning.errors import EMPTY_CANDIDATES_ERROR
                from reasoning.worker_log import record_start_error

                record_start_error(state.run_dir, EMPTY_CANDIDATES_ERROR)
            return None, tool_error("diagnoses", f"{dx_id} is not a candidate", sorted(candidates) or ["(none)"])
        if dx_id not in allowed_set:
            return None, tool_error(
                "diagnoses",
                f"{dx_id} has a conflict or no proposal",
                allowed or ["(none)"],
            )
        if dx_id not in names:
            names.append(dx_id)
    return names, None


__all__ = [
    "accept_verdicts",
    "attributed_concerns",
    "freeze_values",
    "latest_result_event",
    "latest_results",
    "list_conflicts",
    "resume_signal_check",
    "trees_owning_node",
    "uncontested_ids",
]
