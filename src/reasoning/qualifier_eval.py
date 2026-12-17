"""Phase 1: evaluate Qualifier conditions during pre-close (STA-155 / R1).

Code evaluates boolean triggers from graph state. Each in-scope text-condition
Qualifier gets one condition-judge call (``qualifier_judge``). Facts land on the run for pre-close and later tree workers.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from reasoning.pack import true_ecg_names, true_patient_nodes
from kb.qualifier_context import incoming_math_tree
from kb.qualifier_fields import (
    is_boolean_condition,
    is_text_condition,
    parse_targets,
    qualifier_needs_judgement,
    qualifies_targets,
    resolved_condition,
    trigger_sources,
)
from reasoning.case_builder import RULE_STATUS_FIRED
from reasoning.case_reads import case_reads, candidate_ids, diagnosis_rule_ids
from reasoning.preclose import apply_preclose, preclose_status_snapshot
from reasoning.rerun import diff_math_nodes
from reasoning.run_overrides import (
    KIND_QUALIFIER,
    ensure_entry_ids,
    load_overrides,
    next_entry_id,
    record_override_effect,
    save_overrides,
)
from reasoning.qualifiers import _patient_values
from reasoning.run_state import CASE_STORE, QUALIFIER_FACTS_STORE, ReasoningRunState
from graph_building.run_state import thaw

SOURCE_CODE = "code"
SOURCE_JUDGED = "judged"
OUTCOME_APPLIES = "applies"
OUTCOME_DOES_NOT_APPLY = "does_not_apply"
OUTCOME_UNDETERMINED = "undetermined"
OUTCOMES = (OUTCOME_APPLIES, OUTCOME_DOES_NOT_APPLY, OUTCOME_UNDETERMINED)
IDLE_QUALIFIER_REASON = "Condition holds on this case."

_FACT_LOCKS: dict[str, threading.RLock] = {}
_FACT_LOCKS_GUARD = threading.Lock()


def facts_lock(state: ReasoningRunState) -> threading.RLock:
    """One lock per run for the read-modify-write of the facts store."""
    key = str(state.run_dir)
    with _FACT_LOCKS_GUARD:
        return _FACT_LOCKS.setdefault(key, threading.RLock())


def fact_outcome(row: Mapping[str, Any] | None) -> str | None:
    """``applies`` / ``does_not_apply`` / ``undetermined``, or ``None`` when not judged."""
    if not isinstance(row, Mapping):
        return None
    outcome = row.get("outcome")
    if outcome in OUTCOMES:
        return str(outcome)
    if row.get("failed"):
        return OUTCOME_UNDETERMINED
    applies = row.get("applies")
    if applies is True:
        return OUTCOME_APPLIES
    if applies is False:
        return OUTCOME_DOES_NOT_APPLY
    return None


class IdleQualifierEvalModel(BaseChatModel):
    """Provider stand-in: answers every judge with one ``return_condition`` call."""

    cursor: int = 0
    applies: bool = True
    outcome: str | None = None
    reason: str = IDLE_QUALIFIER_REASON
    evidence: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "idle-qualifier-eval"

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        token_usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}
        outcome = self.outcome or (OUTCOME_APPLIES if self.applies else OUTCOME_DOES_NOT_APPLY)
        self.cursor += 1
        message = AIMessage(
            content="Condition decided from the case facts.",
            tool_calls=[
                {
                    "name": "return_condition",
                    "args": {"outcome": outcome, "reason": self.reason, "evidence": list(self.evidence)},
                    "id": f"qe-return-{self.cursor}",
                    "type": "tool_call",
                }
            ],
            response_metadata={"token_usage": token_usage},
        )
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )

    def bind_tools(self, tools: Sequence[BaseTool | dict], **kwargs: Any) -> "IdleQualifierEvalModel":
        del tools, kwargs
        return self

    def with_config(self, config: dict | None = None, **kwargs: Any) -> "IdleQualifierEvalModel":
        del config, kwargs
        return self


def qualifier_ids(graph: nx.DiGraph) -> list[str]:
    found: list[str] = []
    for node, data in graph.nodes(data=True):
        if isinstance(data, dict) and data.get("type") == "Qualifier":
            found.append(str(node))
    return found


def qualifier_targets(graph: nx.DiGraph, qid: str) -> list[str]:
    """Host node ids: structured ``targets`` when present, else ``qualifies`` edges."""
    if not graph.has_node(qid):
        return []
    parsed, _err = parse_targets(graph.nodes[qid].get("targets"))
    if parsed:
        return list(parsed)
    return list(qualifies_targets(graph, qid))


def qualifier_trigger_ids(graph: nx.DiGraph, qid: str) -> list[str]:
    condition = resolved_condition(graph, qid)
    if condition and condition.get("type") == "boolean":
        names = [str(item).strip() for item in (condition.get("trigger") or []) if str(item).strip()]
        if names:
            return names
    return list(trigger_sources(graph, qid))


def fact_row(
    qid: str,
    *,
    applies: bool | None = None,
    outcome: str | None = None,
    source: str,
    reads: Sequence[str] | None = None,
    passages: Sequence[Any] | None = None,
    reason: str = "",
    targets: Sequence[str] | None = None,
    failed: bool = False,
    error: str = "",
) -> dict[str, Any]:
    """One fact. ``outcome`` is canonical; ``applies`` is True / False, or None when undetermined."""
    if outcome is None:
        outcome = OUTCOME_APPLIES if applies else OUTCOME_DOES_NOT_APPLY
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}, got {outcome!r}")
    row: dict[str, Any] = {
        "qualifier": str(qid),
        "outcome": outcome,
        "applies": {OUTCOME_APPLIES: True, OUTCOME_DOES_NOT_APPLY: False}.get(outcome),
        "source": source,
        "reads": [str(item) for item in (reads or []) if str(item).strip()],
        "passages": [item for item in (passages or [])],
    }
    if failed:
        # The judge did not return a valid answer. The fact is undetermined, not
        # false, and a resume judges it again.
        row["failed"] = True
    if error:
        row["error"] = str(error)
    text = str(reason or "").strip()
    if text:
        row["reason"] = text
    if targets is not None:
        row["targets"] = [str(item) for item in targets if str(item).strip()]
    return row


def facts_from_case(case: Mapping[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    """Stored facts, or ``None`` when phase 1 has not run."""
    if not isinstance(case, Mapping):
        return None
    raw = case.get("qualifier_facts")
    if raw is None:
        return None
    if isinstance(raw, dict) and "facts" in raw and isinstance(raw.get("facts"), dict):
        raw = raw["facts"]
    if not isinstance(raw, dict):
        return None
    out: dict[str, dict[str, Any]] = {}
    for key, row in raw.items():
        if isinstance(row, dict):
            out[str(row.get("qualifier") or key)] = dict(row)
    return out


def load_facts(state: ReasoningRunState) -> dict[str, dict[str, Any]]:
    payload = thaw(state.read().payload(QUALIFIER_FACTS_STORE))
    if not isinstance(payload, dict):
        return {}
    raw = payload.get("facts")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, row in raw.items():
        if isinstance(row, dict):
            out[str(row.get("qualifier") or key)] = dict(row)
    if out:
        return out
    attached = facts_from_case(state.read().payload(CASE_STORE))
    return attached or {}


def save_facts(
    state: ReasoningRunState,
    facts: Mapping[str, Mapping[str, Any]],
    *,
    case: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    body_facts = {str(qid): dict(row) for qid, row in facts.items() if isinstance(row, Mapping)}
    from reasoning.qualifier_judge import judge_counts

    # eval status: the judge counts travel with the facts they are computed from
    store = {"schema_version": 1, "facts": body_facts, "status": judge_counts(body_facts)}
    with facts_lock(state), state.write("qualifier_eval") as tx:
        # Merge into the case as it is now, inside the write. A snapshot read before the
        # write can be older than a concurrent case write (signal check, preclose routing),
        # and replacing the store with it dropped keys such as item_routing.
        current = tx.current(CASE_STORE)
        if isinstance(current, Mapping) and current:
            snapshot = dict(current)
        else:
            snapshot = dict(case) if case is not None else dict(state.read().payload(CASE_STORE))
        snapshot["qualifier_facts"] = body_facts
        tx.replace(QUALIFIER_FACTS_STORE, store)
        tx.replace(CASE_STORE, snapshot)
    return body_facts


def diagnosis_tree(
    graph: nx.DiGraph,
    case: Mapping[str, Any] | None,
    diagnosis_id: str,
) -> set[str]:
    """Math tree plus chain Rules from case reads and their upstream inputs."""
    dx_id = str(diagnosis_id or "").strip()
    tree = set(incoming_math_tree(graph, dx_id)) | {dx_id}
    if case is None:
        return tree
    for rule_id in diagnosis_rule_ids(dict(case), dx_id):
        tree.add(rule_id)
        if graph.has_node(rule_id):
            for upstream in graph.predecessors(rule_id):
                up_type = graph.nodes[upstream].get("type")
                if up_type in {"ECG", "Patient", "Symptom", "Rule"}:
                    tree.add(str(upstream))
    return tree


def candidate_trees(case: Mapping[str, Any], graph: nx.DiGraph) -> dict[str, set[str]]:
    trees: dict[str, set[str]] = {}
    for dx_id in candidate_ids(dict(case)):
        trees[dx_id] = diagnosis_tree(graph, case, dx_id)
    return trees


def text_qualifiers_in_scope(case: Mapping[str, Any], graph: nx.DiGraph) -> list[str]:
    """Text-condition Qualifiers that need judgement and sit in a candidate tree."""
    trees = candidate_trees(case, graph)
    union = set().union(*trees.values()) if trees else set()
    found: list[str] = []
    for qid in qualifier_ids(graph):
        if not qualifier_needs_judgement(graph, qid):
            continue
        hosts = set(qualifier_targets(graph, qid))
        if hosts & union:
            found.append(qid)
    return found


def boolean_facts(
    case: Mapping[str, Any],
    graph: nx.DiGraph,
    *,
    visualization: list[dict] | None = None,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
    truth: Mapping[str, set[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate boolean triggers from graph state. Does not call a model.

    ``truth`` is ``_truth_sets`` of the same arguments when the caller already has it.

    A child that still waits on an unevaluated text-condition parent is omitted
    so a later wave can fill it in.
    """
    if truth is None:
        truth = _truth_sets(case, graph, visualization=visualization)
    known = {str(qid): dict(row) for qid, row in (facts or {}).items() if isinstance(row, Mapping)}
    for qid in qualifier_ids(graph):
        if qid in known:
            continue
        if is_text_condition(graph, qid) and not qualifier_needs_judgement(graph, qid):
            known[qid] = fact_row(
                qid,
                applies=True,
                source=SOURCE_CODE,
                targets=qualifier_targets(graph, qid),
            )
    pending = [
        qid
        for qid in qualifier_ids(graph)
        if is_boolean_condition(graph, qid) and qid not in known
    ]
    changed = True
    while changed:
        changed = False
        remaining: list[str] = []
        for qid in pending:
            triggers = qualifier_trigger_ids(graph, qid)
            waiting, _parent_false, applies = _boolean_from_triggers(
                graph, triggers, truth=truth, facts=known
            )
            if waiting:
                remaining.append(qid)
                continue
            undetermined_parents = [] if applies else _undetermined_parents(triggers, known)
            if undetermined_parents:
                known[qid] = fact_row(
                    qid,
                    outcome=OUTCOME_UNDETERMINED,
                    source=SOURCE_CODE,
                    reads=triggers,
                    reason="Undetermined: parent qualifier " + ", ".join(undetermined_parents) + " is undetermined.",
                    targets=qualifier_targets(graph, qid),
                )
                changed = True
                continue
            known[qid] = fact_row(
                qid,
                applies=bool(applies),
                source=SOURCE_CODE,
                reads=triggers,
                targets=qualifier_targets(graph, qid),
            )
            changed = True
        pending = remaining
    return known


def evaluation_waves(graph: nx.DiGraph, qualifier_ids_in_scope: Sequence[str]) -> list[list[str]]:
    """Topo waves of in-scope text Qualifiers. A child waits on a parent fact."""
    nodes = [str(name).strip() for name in qualifier_ids_in_scope if str(name).strip()]
    if not nodes:
        return []
    allowed = set(nodes)
    dep_graph = nx.DiGraph()
    dep_graph.add_nodes_from(nodes)
    for qid in nodes:
        for parent in _qualifier_parents(graph, qid):
            if parent in allowed and parent != qid:
                dep_graph.add_edge(parent, qid)
    return _topo_waves(dep_graph)








def applying_facts_for_diagnosis(
    graph: nx.DiGraph,
    diagnosis_id: str,
    facts: Mapping[str, Mapping[str, Any]],
    *,
    case: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Facts that apply on this diagnosis's math tree."""
    dx_id = str(diagnosis_id or "").strip()
    tree = diagnosis_tree(graph, case, dx_id)
    out: list[dict[str, Any]] = []
    for qid, row in facts.items():
        if fact_outcome(row) != OUTCOME_APPLIES:
            continue
        hosts = set(row.get("targets") or [])
        if not hosts and graph.has_node(str(qid)):
            hosts = set(qualifier_targets(graph, str(qid)))
        if hosts & tree:
            out.append(dict(row))
    out.sort(key=lambda item: str(item.get("qualifier") or ""))
    return out


def undetermined_facts_for_diagnosis(
    graph: nx.DiGraph,
    diagnosis_id: str,
    facts: Mapping[str, Mapping[str, Any]],
    *,
    case: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Judged facts on this diagnosis's tree whose outcome is ``undetermined`` (shown distinctly)."""
    dx_id = str(diagnosis_id or "").strip()
    tree = diagnosis_tree(graph, case, dx_id)
    out: list[dict[str, Any]] = []
    for qid, row in facts.items():
        if fact_outcome(row) != OUTCOME_UNDETERMINED:
            continue
        hosts = set(row.get("targets") or [])
        if not hosts and graph.has_node(str(qid)):
            hosts = set(qualifier_targets(graph, str(qid)))
        if hosts & tree:
            out.append(dict(row))
    out.sort(key=lambda item: str(item.get("qualifier") or ""))
    return out


def pending_text_for_diagnosis(
    graph: nx.DiGraph,
    case: Mapping[str, Any],
    diagnosis_id: str,
    facts: Mapping[str, Mapping[str, Any]] | None,
) -> list[str]:
    """needs_judgement Qualifiers on this tree that do not yet have a fact."""
    dx_id = str(diagnosis_id or "").strip()
    tree = diagnosis_tree(graph, case, dx_id)
    known = facts or {}
    pending: list[str] = []
    for qid in qualifier_ids(graph):
        if qid in known:
            continue
        if not qualifier_needs_judgement(graph, qid):
            continue
        if set(qualifier_targets(graph, qid)) & tree:
            pending.append(qid)
    return pending


















def run_qualifier_eval_phase(
    state: ReasoningRunState,
    *,
    llm: Any,
    graph: nx.DiGraph | None = None,
    visualization: list[dict] | None = None,
    model_name: str = "",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Boolean facts in code, then in-scope text evaluators, then pre-close from facts."""
    resolved = graph if graph is not None else _graph_from_state(state)
    case = state.read().payload(CASE_STORE)
    if resolved is None:
        return {}
    scoped = text_qualifiers_in_scope(case, resolved)
    # A resume keeps every qualifier an evaluator already judged and re-runs the
    # rest (never judged, timed out, errored).
    prior_facts = dict(load_facts(state))
    judged = {
        qid: row for qid, row in prior_facts.items() if qid in scoped and is_judged_fact(row)
    }
    facts = boolean_facts(case, resolved, visualization=visualization, facts=judged)
    facts = _run_judges_by_dependency(
        state,
        resolved,
        scoped,
        facts,
        case=case,
        visualization=visualization,
        llm=llm,
        agent_name=agent_name,
        config=config,
    )
    facts = boolean_facts(case, resolved, visualization=visualization, facts=facts)
    for qid in scoped:
        if qid in facts:
            continue
        skipped = _skip_if_parent_false(resolved, qid, facts)
        if skipped is not None:
            facts[qid] = skipped
    before_status = preclose_status_snapshot(
        case,
        graph=resolved,
        visualization=visualization,
        config=config,
    )
    save_facts(state, facts, case=state.read().payload(CASE_STORE))
    apply_preclose(
        state,
        graph=resolved,
        visualization=visualization,
        config=config,
        case=state.read().payload(CASE_STORE),
    )
    after_case = state.read().payload(CASE_STORE)
    after_status = preclose_status_snapshot(
        after_case,
        graph=resolved,
        visualization=visualization,
        config=config,
    )
    _record_qualifier_eval_effect(
        state,
        resolved,
        facts,
        before_status,
        after_status,
        prior_facts=prior_facts,
    )
    from reasoning.qualifier_judge import judge_counts

    counts = judge_counts(facts)
    from run_records.log import append_event

    append_event(Path(state.run_dir), {"event": "qualifier_judges_done", **counts})
    return facts



def qualifier_dependencies(graph: nx.DiGraph, scoped: Sequence[str]) -> dict[str, list[str]]:
    """What each in-scope qualifier must wait for so it sees what the wave schedule showed it.

    The wave schedule judged a qualifier after every earlier wave, and decided whether to skip it
    from the facts of those waves. Only qualifiers that are its ancestors in the trigger graph can
    change that decision (a boolean parent is computed from its own ancestors alone), so those in
    earlier waves are all it needs. The walk goes through boolean and out-of-scope qualifiers and
    stops at an in-scope one, whose own fact already carries what lies behind it. An in-scope
    ancestor in the same or a later wave (a cycle, or reached only through a boolean node) was
    never visible to it in the wave schedule, so it is not awaited.
    """
    waves = evaluation_waves(graph, scoped)
    wave_of = {qid: index for index, wave in enumerate(waves) for qid in wave}
    deps: dict[str, list[str]] = {}
    for qid in wave_of:
        found: set[str] = set()
        seen: set[str] = {qid}
        stack = list(_qualifier_parents(graph, qid))
        while stack:
            parent = stack.pop()
            if parent in seen:
                continue
            seen.add(parent)
            if parent in wave_of:
                if wave_of[parent] < wave_of[qid]:
                    found.add(parent)
                continue
            stack.extend(_qualifier_parents(graph, parent))
        deps[qid] = sorted(found)
    return deps


def _run_judges_by_dependency(
    state: ReasoningRunState,
    graph: nx.DiGraph,
    scoped: Sequence[str],
    facts: dict[str, dict[str, Any]],
    *,
    case: Mapping[str, Any],
    visualization: list[dict] | None,
    llm: Any,
    agent_name: str,
    config: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Judge each in-scope qualifier as soon as its own ancestors are done (no wave barrier).

    Same decisions as the wave loop: a qualifier is skipped or judged from ``start`` (the facts
    before the phase) plus the facts of its dependencies, never from a sibling that happens to
    have finished. The facts it is judged on are the case, graph and its own quotes, which no
    fact changes. Returns ``start`` plus every fact decided here.
    """
    from concurrent.futures import FIRST_COMPLETED, wait

    from reasoning.qualifier_judge import judge_submitter

    deps = qualifier_dependencies(graph, scoped)
    order = [qid for wave in evaluation_waves(graph, scoped) for qid in wave]
    start = {qid: dict(row) for qid, row in facts.items()}
    all_facts = dict(start)
    decided: dict[str, dict[str, Any]] = {}
    done: set[str] = set()
    truth = _truth_sets(case, graph, visualization=visualization)

    def keep(qid: str, fact: dict[str, Any]) -> None:
        # Keep each judgement as soon as it exists: a resume mid-phase
        # must not lose the qualifiers already done.
        with facts_lock(state):
            decided[qid] = fact
            all_facts[qid] = fact
            save_facts(state, all_facts, case=state.read().payload(CASE_STORE))

    def skip_for(qid: str) -> dict[str, Any] | None:
        if not _qualifier_parents(graph, qid):
            return None
        with facts_lock(state):
            seen = dict(start)
            seen.update({dep: decided[dep] for dep in deps[qid] if dep in decided})
        view = boolean_facts(case, graph, visualization=visualization, facts=seen, truth=truth)
        return _skip_if_parent_false(graph, qid, view)

    pending = list(order)
    running: dict[Any, str] = {}
    failure: BaseException | None = None
    with judge_submitter(
        state,
        llm_for=lambda qid: _model_for(llm, qid),
        graph=graph,
        agent_name=agent_name,
        config=config,
        on_fact=keep,
    ) as submit:
        while pending or running:
            if failure is None:
                for qid in list(pending):
                    if not all(dep in done for dep in deps[qid]):
                        continue
                    pending.remove(qid)
                    if qid in start:
                        done.add(qid)
                        continue
                    skipped = skip_for(qid)
                    if skipped is not None:
                        with facts_lock(state):
                            decided[qid] = skipped
                            all_facts[qid] = skipped
                        done.add(qid)
                        continue
                    running[submit(qid)] = qid
            if not running:
                if pending and failure is None:
                    raise RuntimeError("qualifier dependencies are cyclic: " + ", ".join(sorted(pending)))
                break
            finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for future in finished:
                qid = running.pop(future)
                try:
                    future.result()
                except BaseException as exc:  # first failure wins; let the others settle
                    if failure is None:
                        failure = exc
                    continue
                done.add(qid)
    if failure is not None:
        raise failure
    return all_facts


def _record_qualifier_eval_effect(
    state: ReasoningRunState,
    graph: nx.DiGraph,
    facts: Mapping[str, Mapping[str, Any]],
    before_status: Mapping[str, Any],
    after_status: Mapping[str, Any],
    *,
    prior_facts: Mapping[str, Any] | None = None,
) -> None:
    if not facts:
        return
    from reasoning.run_overrides import attach_qualifier_before

    current = load_overrides(state)
    current["entries"] = ensure_entry_ids(current.get("entries") or [])
    ids: list[str] = []
    for qid, row in facts.items():
        if not isinstance(row, Mapping):
            continue
        targets = [str(item).strip() for item in (row.get("targets") or []) if str(item).strip()]
        if not targets:
            targets = list(qualifier_targets(graph, str(qid)))
        item = attach_qualifier_before(
            state,
            {
                "kind": KIND_QUALIFIER,
                "qualifier": str(qid),
                "applies": row.get("applies"),
                "outcome": fact_outcome(row),
                "reason": str(row.get("reason") or "").strip(),
                "by": targets[0] if targets else "",
            },
            prior_facts=prior_facts,
        )
        item["id"] = next_entry_id(current["entries"])
        current["entries"].append(item)
        ids.append(str(item["id"]))
    save_overrides(state, current, label="qualifier_eval_entries")
    record_override_effect(
        state,
        ids,
        diff_math_nodes(before_status, after_status),
        label="qualifier_eval_effect",
        graph=graph,
    )




def is_judged_fact(row: Mapping[str, Any] | None) -> bool:
    """A fact an evaluator really judged. A failed or undetermined judge is not one: a rerun judges it again."""
    return (
        isinstance(row, Mapping)
        and row.get("source") == SOURCE_JUDGED
        and not row.get("failed")
        and fact_outcome(row) in (OUTCOME_APPLIES, OUTCOME_DOES_NOT_APPLY)
    )


def _skip_if_parent_false(
    graph: nx.DiGraph,
    qid: str,
    facts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    parents = _qualifier_parents(graph, qid)
    if not parents:
        return None
    waiting = False
    false_parent = False
    undetermined_parent = False
    for parent in parents:
        row = facts.get(parent)
        if row is None:
            if is_text_condition(graph, parent):
                waiting = True
            continue
        outcome = fact_outcome(row)
        if outcome == OUTCOME_UNDETERMINED:
            undetermined_parent = True
        elif outcome != OUTCOME_APPLIES:
            false_parent = True
    if false_parent:
        return fact_row(
            qid,
            applies=False,
            source=SOURCE_CODE,
            reads=qualifier_trigger_ids(graph, qid),
            targets=qualifier_targets(graph, qid),
        )
    if undetermined_parent:
        return fact_row(
            qid,
            outcome=OUTCOME_UNDETERMINED,
            source=SOURCE_CODE,
            reads=qualifier_trigger_ids(graph, qid),
            reason="Undetermined: a parent qualifier is undetermined.",
            targets=qualifier_targets(graph, qid),
        )
    if waiting:
        return None
    return None


def _topo_waves(dep_graph: nx.DiGraph) -> list[list[str]]:
    """Same SCC wave builder as ``workers.build_waves``, over an explicit dep graph."""
    if not dep_graph.nodes:
        return []
    sccs = [tuple(sorted(component)) for component in nx.strongly_connected_components(dep_graph)]
    index_of: dict[str, int] = {}
    for index, members in enumerate(sccs):
        for name in members:
            index_of[str(name)] = index
    cond = nx.DiGraph()
    cond.add_nodes_from(range(len(sccs)))
    for src, dst in dep_graph.edges():
        left, right = index_of[str(src)], index_of[str(dst)]
        if left != right:
            cond.add_edge(left, right)
    remaining = set(cond.nodes())
    waves: list[list[str]] = []
    while remaining:
        ready = [
            index
            for index in remaining
            if all(pred not in remaining for pred in cond.predecessors(index))
        ]
        if not ready:
            ready = sorted(remaining)
        members: list[str] = []
        for index in sorted(ready):
            members.extend(sccs[index])
        waves.append(sorted(members))
        remaining -= set(ready)
    return waves


def _qualifier_parents(graph: nx.DiGraph, qid: str) -> list[str]:
    found: list[str] = []
    for name in qualifier_trigger_ids(graph, qid):
        if graph.has_node(name) and graph.nodes[name].get("type") == "Qualifier":
            found.append(str(name))
    return found


def _boolean_from_triggers(
    graph: nx.DiGraph,
    triggers: Sequence[str],
    *,
    truth: Mapping[str, set[str]],
    facts: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, bool, bool]:
    """Return ``(waiting, parent_false, applies)`` for a boolean Qualifier.

    Triggers are OR: one true parent or graph node is enough. Wait only when
    nothing has applied yet and a Qualifier parent still has no fact.
    """
    unresolved = False
    applies = False
    if not triggers:
        return False, False, False
    for name in triggers:
        pred = str(name)
        if not pred:
            continue
        pred_type = graph.nodes[pred].get("type") if graph.has_node(pred) else None
        if pred_type == "Qualifier":
            row = facts.get(pred)
            if row is None:
                unresolved = True
                continue
            if fact_outcome(row) == OUTCOME_APPLIES:
                applies = True
            continue
        if _pred_true(pred, pred_type, truth):
            applies = True
    if applies:
        return False, False, True
    if unresolved:
        return True, False, False
    return False, True, False


def _undetermined_parents(
    triggers: Sequence[str],
    facts: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    return [
        str(name)
        for name in triggers
        if fact_outcome(facts.get(str(name))) == OUTCOME_UNDETERMINED
    ]


def _pred_true(pred: str, pred_type: Any, truth: Mapping[str, set[str]]) -> bool:
    if pred_type == "Rule":
        return pred in truth["fired"]
    if pred_type == "Patient":
        return pred in truth["patients"]
    if pred_type in {"ECG", "Symptom"}:
        return pred in truth["ecg"]
    if pred_type == "Diagnosis":
        return pred in truth["present"]
    return pred in truth["fired"] or pred in truth["ecg"] or pred in truth["patients"] or pred in truth["present"]


def _truth_sets(
    case: Mapping[str, Any],
    graph: nx.DiGraph,
    *,
    visualization: list[dict] | None = None,
) -> dict[str, set[str]]:
    viz = [rule for rule in (visualization or _visualization_from_case(case)) if isinstance(rule, dict)]
    eval_rules = ((case.get("evaluability") or {}).get("rules") or {}) if isinstance(case.get("evaluability"), dict) else {}
    fired = _fired_rule_names(viz, eval_rules if isinstance(eval_rules, dict) else {})
    present = _present_diagnoses(graph, viz, fired)
    patient_values = _patient_values(dict(case), patient=None, labels=None)
    true_ecg = set(true_ecg_names(graph, viz))
    for name in fired:
        if not graph.has_node(name):
            continue
        for pred in graph.predecessors(name):
            if graph.nodes[pred].get("type") in {"ECG", "Symptom"}:
                true_ecg.add(str(pred))
    true_patients = set(true_patient_nodes(graph, patient_values, viz))
    return {
        "fired": fired,
        "present": present,
        "ecg": true_ecg,
        "patients": true_patients,
    }


def _fired_rule_names(visualization: list[dict[str, Any]], rule_eval: Mapping[str, Any]) -> set[str]:
    fired: set[str] = set()
    for rule in visualization:
        if rule.get("satisfied") and rule.get("rule_name"):
            fired.add(str(rule.get("rule_name")))
    for name, meta in rule_eval.items():
        if isinstance(meta, dict) and (
            meta.get("status") == RULE_STATUS_FIRED or meta.get("satisfied")
        ):
            fired.add(str(name))
    return fired


def _present_diagnoses(graph: nx.DiGraph, visualization: list[dict[str, Any]], fired: set[str]) -> set[str]:
    present: set[str] = set()
    for rule in visualization:
        if not rule.get("satisfied"):
            continue
        for name in rule.get("resulting_diagnoses") or []:
            text = str(name or "").strip()
            if text:
                present.add(text)
    for rule_id in fired:
        if not graph.has_node(rule_id):
            continue
        for succ in graph.successors(rule_id):
            if graph.nodes[succ].get("type") == "Diagnosis":
                present.add(str(succ))
    return present


def _visualization_from_case(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    reads = case_reads(dict(case))
    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    out: list[dict[str, Any]] = []
    for name, row in rules.items():
        if not isinstance(row, dict):
            continue
        out.append(
            {
                "rule_name": name,
                "formula": row.get("formula") or "",
                "satisfied": bool(row.get("satisfied") or row.get("status") == RULE_STATUS_FIRED),
                "resulting_diagnoses": list(row.get("diagnoses") or []),
            }
        )
    return out


















def _model_for(llm: Any, qid: str) -> Any:
    if callable(llm) and not hasattr(llm, "_generate"):
        return llm(qid)
    if getattr(llm, "_llm_type", None) == "idle-qualifier-eval":
        return IdleQualifierEvalModel(
            applies=bool(getattr(llm, "applies", True)),
            outcome=getattr(llm, "outcome", None),
            evidence=list(getattr(llm, "evidence", None) or []),
            reason=str(getattr(llm, "reason", None) or IDLE_QUALIFIER_REASON),
        )
    return llm


def _graph_from_state(state: ReasoningRunState) -> nx.DiGraph | None:
    from reasoning.seed import load_graph_from_case

    graph, _err = load_graph_from_case(state.read().payload(CASE_STORE))
    return graph


def _llm_for_qualifier_eval(llm: Any, qualifier_eval_llm: Any) -> Any:
    if qualifier_eval_llm is not None:
        return qualifier_eval_llm
    return llm



















__all__ = [
    "IdleQualifierEvalModel",
    "OUTCOMES",
    "OUTCOME_APPLIES",
    "OUTCOME_DOES_NOT_APPLY",
    "OUTCOME_UNDETERMINED",
    "SOURCE_CODE",
    "SOURCE_JUDGED",
    "applying_facts_for_diagnosis",
    "boolean_facts",
    "evaluation_waves",
    "fact_outcome",
    "fact_row",
    "facts_from_case",
    "facts_lock",
    "is_judged_fact",
    "load_facts",
    "pending_text_for_diagnosis",
    "qualifier_targets",
    "run_qualifier_eval_phase",
    "save_facts",
    "text_qualifiers_in_scope",
    "undetermined_facts_for_diagnosis",
]
