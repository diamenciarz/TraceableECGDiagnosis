"""Parallel per-diagnosis workers for V5 (STA-143 / W1).

Open ledger rows get a worker. Waves follow KB diagnosis links, with
strongly connected components sharing a wave. Workers see a shared cached
prefix, then their own lean inspect_diagnosis and linked-row context. They
return an argument or ask a question; only the lead calls ``decide``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import networkx as nx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from graph_building.GraphBuilder import formula_variable_names
from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status, missing_patient_for_math
from reasoning.case_reads import candidate_ids
from reasoning.errors import tool_error
from reasoning.lead_worker import (
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_SUSPENDED,
    THREAD_FILENAME,
    WORKER_CASE_ID,
    LeadWorker,
    WorkerKind,
    WorkerOutcome,
    _record_event,
    build_shared_case_message,
    error_outcome,
    load_worker_thread,
    save_worker_thread,
)
from reasoning.worker_spec import (
    WorkerOutput,
    WorkerPrompt,
    WorkerSpec,
    WorkerTaskMessage,
    WorkerTools,
    item_from_tree_id,
    worker_id_of,
)
from reasoning.preclose import (
    STATUS_ABSENT,
    STATUS_OPEN,
    STATUS_PRESENT,
    STATUS_UNDETERMINED,
)
from reasoning.long_signal import make_long_signal_tools, worker_rule_timelines
from reasoning.read_tools import inspect_diagnosis, make_read_tools
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState
from reasoning.tree_overrides import (
    CLEAN_TREE_REASONING,
    code_written_result,
    make_tree_override_tools,
    split_diagnoses_for_workers,
)
from reasoning.worker_return import (
    coerce_concerns,
    complete_worker_result,
    concern_allowed_ids,
    concern_error,
    tree_math_snapshot,
)
WORKER_SYSTEM_ID = "reasoning-worker-system"
WORKER_OWN_ID = "reasoning-worker-own"
VERDICTS = (STATUS_PRESENT, STATUS_ABSENT, STATUS_UNDETERMINED)
_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


def worker_id_for(diagnosis: str) -> str:
    return str(diagnosis or "").strip()


def open_diagnoses_for_workers(
    state: ReasoningRunState,
    graph: nx.DiGraph | None = None,
) -> list[str]:
    """Trees that get an LLM worker: applying facts, an open row, or a concern."""
    need, _clean = split_diagnoses_for_workers(state, graph)
    return need


def diagnosis_dependencies(graph: nx.DiGraph, diagnosis_id: str) -> set[str]:
    """Diagnoses this row's rules take as boolean inputs (not ``subtype_of``)."""
    dx_id = str(diagnosis_id or "").strip()
    if not dx_id or not graph.has_node(dx_id):
        return set()
    deps: set[str] = set()
    for pred in graph.predecessors(dx_id):
        if graph.nodes[pred].get("type") != "Rule":
            continue
        rel = _edge_rel(graph, pred, dx_id)
        if rel not in (None, "", "results_in"):
            continue
        formula = str(graph.nodes[pred].get("formula") or "")
        deps |= _named_diagnoses(graph, formula, set())
        for upstream in graph.predecessors(pred):
            if graph.nodes[upstream].get("type") == "Diagnosis":
                deps.add(str(upstream))
    deps.discard(dx_id)
    return deps


def linked_diagnoses(graph: nx.DiGraph, diagnosis_id: str, *, among: Sequence[str] | None = None) -> list[str]:
    """KB-linked diagnoses in either direction, in stable order."""
    dx_id = str(diagnosis_id or "").strip()
    allowed = {str(name).strip() for name in (among or []) if str(name).strip()}
    found: set[str] = set(diagnosis_dependencies(graph, dx_id))
    pool = allowed or {
        str(node)
        for node, data in graph.nodes(data=True)
        if isinstance(data, dict) and data.get("type") == "Diagnosis"
    }
    for other in pool:
        if other == dx_id:
            continue
        if dx_id in diagnosis_dependencies(graph, other):
            found.add(other)
    if allowed:
        found &= allowed
    found.discard(dx_id)
    return sorted(found)


def build_waves(graph: nx.DiGraph, open_diagnoses: Sequence[str]) -> list[list[str]]:
    """Topo waves of open diagnoses. Mutually linked rows share a wave."""
    nodes: list[str] = []
    seen: set[str] = set()
    for raw in open_diagnoses:
        name = str(raw or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        nodes.append(name)
    if not nodes:
        return []
    dep_graph = nx.DiGraph()
    dep_graph.add_nodes_from(nodes)
    for dx_id in nodes:
        for prereq in diagnosis_dependencies(graph, dx_id):
            if prereq in seen and prereq != dx_id:
                dep_graph.add_edge(prereq, dx_id)
    sccs = [tuple(sorted(component)) for component in nx.strongly_connected_components(dep_graph)]
    index_of: dict[str, int] = {}
    for index, members in enumerate(sccs):
        for name in members:
            index_of[name] = index
    cond = nx.DiGraph()
    cond.add_nodes_from(range(len(sccs)))
    for src, dst in dep_graph.edges():
        left, right = index_of[src], index_of[dst]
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


def tree_kind_for(agent_name: str = "V8") -> WorkerKind | WorkerSpec:
    del agent_name
    return TREE_SPEC


def build_worker_system_prompt(agent_name: str = "V8") -> str:
    return tree_kind_for(agent_name).system_prompt_text(agent_name)


def worker_prefix_messages(
    state: ReasoningRunState,
    *,
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
) -> list[BaseMessage]:
    """Shared system + case-context messages (byte-identical across workers)."""
    return [
        SystemMessage(content=build_worker_system_prompt(agent_name), id=WORKER_SYSTEM_ID),
        HumanMessage(
            content=build_shared_case_message(
                state,
                recording_id=recording_id,
                graph_label=graph_label,
                slot_range=slot_range,
                operator_goal=operator_goal,
                agent_name=agent_name,
            ),
            id=WORKER_CASE_ID,
        ),
    ]


def worker_own_message(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
    prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome] | None = None,
) -> HumanMessage:
    dx_id = str(diagnosis or "").strip()
    snapshot = state.read()
    case = snapshot.payload(CASE_STORE)
    ledger = snapshot.payload(LEDGER_STORE)
    inspect = inspect_diagnosis(case, [dx_id], ledger=ledger)
    linked = _linked_context(
        state,
        dx_id,
        graph=graph,
        prior_results=prior_results or {},
    )
    timelines = worker_rule_timelines(state, dx_id, graph=graph)
    prefix = f"{timelines}\n\n" if timelines.strip() else ""
    from reasoning.context_notes import model_note_text, notes_for_diagnosis

    from reasoning.mapped_context import delivery_text, mapped_context_only

    if mapped_context_only(case if isinstance(case, dict) else None):
        routed = delivery_text(case if isinstance(case, dict) else {}, "tree", dx_id)
        notes_block = f"{routed}\n\n" if routed else ""
    else:
        note_rows = notes_for_diagnosis(case if isinstance(case, dict) else {}, dx_id, graph)
        note_text = "\n".join(model_note_text(note, case if isinstance(case, dict) else {}) for note in note_rows)
        notes_block = (
            "Context notes for this diagnosis (full text; read_context_note recovers one note):\n"
            f"{note_text}\n\n"
            if note_text
            else ""
        )
    body = (
        f"{prefix}"
        f"{notes_block}"
        f"Your diagnosis is {dx_id}.\n\n"
        f"{inspect}\n\n"
        "Linked diagnoses (math_status, fired rules, verdicts so far):\n"
        f"{json.dumps(linked, ensure_ascii=False, sort_keys=True)}"
    )
    return HumanMessage(content=body, id=WORKER_OWN_ID)


def worker_start_messages(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
    prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome] | None = None,
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
) -> list[BaseMessage]:
    prefix = worker_prefix_messages(
        state,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        agent_name=agent_name,
    )
    return list(prefix) + [
        worker_own_message(state, diagnosis, graph=graph, prior_results=prior_results)
    ]


def make_worker_tools(
    state: ReasoningRunState,
    holder: dict[str, Any],
    *,
    diagnosis: str = "",
    graph: nx.DiGraph | None = None,
    llm: Any = None,
    model_name: str = "",
    agent_name: str = "V8",
) -> list[Any]:
    """Read tools, long-signal tools, tree overrides, and ``return_result`` / ``ask_lead``. No ``decide``."""
    worker = SimpleNamespace(
        graph=graph,
        llm=llm,
        model_name=model_name,
        agent_name=agent_name,
        kind=tree_kind_for(agent_name),
    )
    kind = worker.kind
    make_tools = kind.tools.make_tools if isinstance(kind, WorkerSpec) else kind.make_tools
    bind_result_tools = (
        kind.tools.bind_result_tools if isinstance(kind, WorkerSpec) else kind.bind_result_tools
    )
    tools = list(make_tools(state, holder, item=diagnosis, worker=worker) or ())
    if bind_result_tools is not None:
        tools.extend(bind_result_tools(state, holder, item=diagnosis, worker=worker) or ())
    return tools


def _tree_lead_worker(
    state: ReasoningRunState,
    llm: Any,
    *,
    graph: nx.DiGraph | None = None,
    model_name: str = "",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
    prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome] | None = None,
) -> LeadWorker:
    return LeadWorker(
        state,
        tree_kind_for(agent_name),
        llm,
        model_name,
        agent_name=agent_name,
        graph=graph,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        config=config,
        prior_results=prior_results,
    )


def run_open_workers(
    state: ReasoningRunState,
    *,
    llm: Any,
    graph: nx.DiGraph,
    model_name: str = "",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
    prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome] | None = None,
) -> list[WorkerOutcome]:
    """Fan out workers for every tree. Clean trees get a code-written result."""
    open_ids, clean_ids = split_diagnoses_for_workers(state, graph)
    collected: dict[str, WorkerOutcome] = {}
    for key, value in (prior_results or {}).items():
        if isinstance(value, WorkerOutcome):
            collected[str(key)] = value
    outcomes: list[WorkerOutcome] = [
        _code_written_outcome(state, diagnosis, graph=graph, agent_name=agent_name)
        for diagnosis in clean_ids
    ]
    for item in outcomes:
        collected[item.diagnosis] = item
    worker = _tree_lead_worker(
        state,
        llm,
        graph=graph,
        model_name=model_name,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        agent_name=agent_name,
        config=config,
        prior_results=collected,
    )
    waves = build_waves(graph, open_ids)
    for wave_index, diagnoses in enumerate(waves):
        worker.prior_results = collected
        wave_results = worker.run_wave(diagnoses, wave=wave_index)
        for item in wave_results:
            collected[item.diagnosis] = item
            outcomes.append(item)
    return outcomes


def run_wave(
    state: ReasoningRunState,
    diagnoses: Sequence[str],
    *,
    llm: Any,
    graph: nx.DiGraph,
    wave: int,
    model_name: str = "",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
    prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome] | None = None,
) -> list[WorkerOutcome]:
    """Run one wave concurrently. A worker failure becomes an error result."""
    worker = _tree_lead_worker(
        state,
        llm,
        graph=graph,
        model_name=model_name,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        agent_name=agent_name,
        config=config,
        prior_results=prior_results,
    )
    return worker.run_wave(diagnoses, wave=wave)


def run_worker(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    llm: Any,
    graph: nx.DiGraph | None = None,
    wave: int | None = None,
    model_name: str = "",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
    prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome] | None = None,
    messages: Sequence[Any] | None = None,
) -> WorkerOutcome:
    """Run one diagnosis worker. Never raises to the caller."""
    dx_id = str(diagnosis or "").strip()
    worker = _tree_lead_worker(
        state,
        llm,
        graph=graph,
        model_name=model_name,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        agent_name=agent_name,
        config=config,
        prior_results=prior_results,
    )
    if messages is not None:
        return worker.continue_messages(dx_id, messages, wave=wave)
    return worker.start(dx_id, wave=wave)


def resume_worker(
    state: ReasoningRunState,
    diagnosis: str,
    message: str,
    *,
    llm: Any,
    graph: nx.DiGraph | None = None,
    model_name: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
) -> WorkerOutcome:
    """Continue a suspended worker with the lead's answer. Same prefix stays intact."""
    dx_id = item_from_tree_id(diagnosis)
    worker = _tree_lead_worker(
        state,
        llm,
        graph=graph,
        model_name=model_name,
        agent_name=agent_name,
        config=config,
    )
    return worker.resume(worker_id_of(worker.kind, dx_id), message, item=dx_id)


def _bind_result_tools(
    state: ReasoningRunState,
    holder: dict[str, Any],
    *,
    diagnosis: str = "",
    graph: nx.DiGraph | None = None,
    worker_id: str | None = None,
) -> list[Any]:
    allowed_dx = candidate_ids(state.read().payload(CASE_STORE))

    @tool("return_result")
    def return_result(
        verdict: str,
        reasoning: str,
        concerns: list[dict[str, str]],
        report_snippet: str,
    ) -> str:
        """Return this diagnosis's result to the lead in four fields.

        verdict (present / absent / undetermined) is read by the lead's decide.
        Beats default to the math; change them only through override_rule.

        reasoning is read by the lead: one line for a clean tree, a paragraph
        when contested. Say how any interpret-only qualifier shaped the verdict.

        concerns is a list of {"node": <lead, feature, rule or diagnosis id>,
        "note": <one sentence>} for the lead. Empty when none. A computable
        condition belongs in the formula, not here.

        report_snippet is 1-2 sentences in clinician language for the report
        phase, with no tool or node names.

        Example: {"verdict": "absent", "reasoning": "Math result stands; no active qualifiers.", "concerns": [], "report_snippet": "QRS duration is normal."}
        Example: {"verdict": "present", "reasoning": "ST rule fired on beats 3-9. Paced-rhythm qualifier does not apply: no pacing spikes and native P waves precede each QRS, so the ST result stands.", "concerns": [{"node": "V2", "note": "V2 amplitude looks clipped on beats 1-2."}], "report_snippet": "ST elevation in V1-V3 on beats 3-9, consistent with anterior injury."}
        """
        if holder.get("kind"):
            return tool_error(
                "return_result",
                "was already called",
                "stop after a successful return_result or ask_lead",
            )
        try:
            status = str(verdict or "").strip().lower()
            if status not in VERDICTS:
                got = verdict if str(verdict or "").strip() else "(empty)"
                return tool_error("verdict", f"{got} is not a verdict", VERDICTS)
            claim = str(reasoning or "").strip()
            if not claim:
                return tool_error(
                    "reasoning",
                    "reasoning is required",
                    "one line or a short paragraph for the lead",
                )
            snippet = str(report_snippet or "").strip()
            if not snippet:
                return tool_error(
                    "report_snippet",
                    "a report snippet is required",
                    "1-2 clinician-facing sentences with no tool or node names",
                )
            allowed = concern_allowed_ids(state, diagnosis, graph=graph)
            concern_rows, concern_err = coerce_concerns(concerns, allowed)
            if concern_err:
                return concern_error(concern_err, allowed)
            payload = {
                "verdict": status,
                "reasoning": claim,
                "concerns": list(concern_rows or []),
                "report_snippet": snippet,
            }
            holder["kind"] = "result"
            holder["payload"] = payload
            stored = complete_worker_result(
                state,
                diagnosis,
                payload,
                graph=graph,
                run_dir=state.run_dir,
                worker_id=worker_id if worker_id is not None else worker_id_for(diagnosis),
            )
            return json.dumps(stored, ensure_ascii=False)
        except _BAD_INPUT as exc:
            return tool_error("verdict", str(exc) or "invalid return_result", VERDICTS)

    @tool("ask_lead")
    def ask_lead(question: str, depends_on: str) -> str:
        """Ask the lead about another diagnosis and suspend this worker.

        depends_on is that diagnosis id. The conversation is persisted and
        ask_worker continues it with the same prefix.

        Example: {"question": "Is Right_Bundle_Branch_Block present on this window?", "depends_on": "Right_Bundle_Branch_Block"}
        """
        if holder.get("kind"):
            return tool_error(
                "ask_lead",
                "was already called",
                "stop after a successful return_result or ask_lead",
            )
        try:
            text = str(question or "").strip()
            if not text:
                return tool_error(
                    "question",
                    "a question is required",
                    "what you need from the lead about depends_on",
                )
            target = str(depends_on or "").strip()
            if not target:
                return tool_error("depends_on", "a diagnosis id is required", allowed_dx or ["(none)"])
            if allowed_dx and target not in set(allowed_dx):
                return tool_error("depends_on", f"{target} is not a candidate", allowed_dx)
            payload = {"question": text, "depends_on": target}
            holder["kind"] = "question"
            holder["payload"] = payload
            return json.dumps(payload, ensure_ascii=False)
        except _BAD_INPUT as exc:
            return tool_error("depends_on", str(exc) or "invalid ask_lead", allowed_dx or ["(none)"])

    return [return_result, ask_lead]


def _linked_context(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None,
    prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome],
) -> list[dict[str, Any]]:
    snapshot = state.read()
    case = snapshot.payload(CASE_STORE)
    ledger = snapshot.payload(LEDGER_STORE)
    among = candidate_ids(case)
    names = linked_diagnoses(graph, diagnosis, among=among) if graph is not None else []
    rows: list[dict[str, Any]] = []
    for other in names:
        inspect = inspect_diagnosis(case, [other], ledger=ledger)
        try:
            payload = json.loads(inspect)
        except json.JSONDecodeError:
            payload = {}
        dx_row = {}
        diagnoses = payload.get("diagnoses") if isinstance(payload, dict) else None
        if isinstance(diagnoses, list) and diagnoses and isinstance(diagnoses[0], dict):
            dx_row = diagnoses[0]
        fired = [
            str(rule.get("ref") or "")
            for rule in (dx_row.get("rules") or [])
            if isinstance(rule, dict) and str(rule.get("status") or "") == "fired" and rule.get("ref")
        ]
        math_status = dx_row.get("math_status") or candidate_math_status(case, other)
        entry: dict[str, Any] = {
            "id": other,
            "math_status": math_status,
            "fired_rules": fired,
        }
        if str(math_status or "").strip().lower() == MATH_STATUS_PENDING:
            missing = dx_row.get("missing_patient") or missing_patient_for_math(case, other)
            if missing:
                entry["missing_patient"] = missing
        prior = prior_results.get(other)
        if isinstance(prior, WorkerOutcome):
            entry["verdict"] = prior.as_verdict_row()
        elif isinstance(prior, Mapping):
            entry["verdict"] = dict(prior)
        else:
            ledger_row = (ledger.get("rows") or {}).get(other) if isinstance(ledger.get("rows"), dict) else {}
            if isinstance(ledger_row, dict) and ledger_row.get("status"):
                entry["verdict"] = {
                    "status": ledger_row.get("status"),
                    "decided_by": ledger_row.get("decided_by"),
                }
        rows.append(entry)
    return rows


def _named_diagnoses(graph: nx.DiGraph, formula: str, seen: set[str]) -> set[str]:
    found: set[str] = set()
    if not str(formula or "").strip():
        return found
    try:
        names = formula_variable_names(str(formula))
    except ValueError:
        return found
    for var in names:
        if var in seen or var not in graph:
            continue
        seen.add(var)
        kind = graph.nodes[var].get("type")
        if kind == "Diagnosis":
            found.add(str(var))
            continue
        if kind in {"Patient", "Rule", "ECG"}:
            child = str(graph.nodes[var].get("formula") or "").strip()
            if child:
                found |= _named_diagnoses(graph, child, seen)
    return found


def _edge_rel(graph: nx.DiGraph, src: str, dst: str) -> str:
    data = graph.get_edge_data(src, dst) or {}
    if isinstance(data, dict) and data and not any(key in data for key in ("relationship", "relation")):
        first = next(iter(data.values()), {})
        if isinstance(first, dict):
            data = first
    return str(data.get("relationship") or data.get("relation") or "")


def _coerce_str_list(value: Any, *, field: str) -> tuple[list[str] | None, str | None]:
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
                return None, f"{field} is not valid JSON: {exc}"
        else:
            return [text], None
    if isinstance(parsed, tuple):
        parsed = list(parsed)
    if not isinstance(parsed, list):
        return None, f"{field} must be a list of ids"
    names: list[str] = []
    for item in parsed:
        text = str(item or "").strip()
        if text:
            names.append(text)
    return names, None


def _code_written_outcome(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    graph: nx.DiGraph | None = None,
    wave: int | None = None,
    agent_name: str = "V8",
) -> WorkerOutcome:
    dx_id = str(diagnosis or "").strip()
    worker_id = worker_id_of(tree_kind_for(agent_name), dx_id)
    worker_fields = code_written_result(state, dx_id, graph=graph)
    _record_event(
        state.run_dir,
        worker_id,
        "started",
        {
            "wave": wave,
            "diagnosis": dx_id,
            "by": "code",
            "math_tree": tree_math_snapshot(state, dx_id, graph=graph),
        },
    )
    stored = complete_worker_result(
        state,
        dx_id,
        worker_fields,
        graph=graph,
        run_dir=state.run_dir,
        worker_id=worker_id,
    )
    stored["by"] = "code"
    _record_event(state.run_dir, worker_id, "result", stored)
    reasoning = str(stored.get("reasoning") or CLEAN_TREE_REASONING)
    refs = [str(item) for item in (stored.get("refs") or []) if str(item).strip()]
    return WorkerOutcome(
        diagnosis=dx_id,
        worker_id=worker_id,
        wave=wave,
        status=STATUS_FINISHED,
        verdict=str(stored.get("verdict") or ""),
        reasoning=reasoning,
        concerns=list(stored.get("concerns") or []),
        report_snippet=str(stored.get("report_snippet") or ""),
        refs=refs,
        argument=reasoning,
    )


def _error_outcome(
    state: ReasoningRunState,
    diagnosis: str,
    *,
    wave: int | None = None,
    error: str,
    already_logged: bool = False,
) -> WorkerOutcome:
    return error_outcome(
        state,
        diagnosis,
        worker_id=worker_id_for(diagnosis),
        wave=wave,
        error=error,
        already_logged=already_logged,
    )


def _tree_make_tools(state, holder, *, item, worker, **_):
    del holder
    return (
        list(make_read_tools(state))
        + make_long_signal_tools(state, graph=worker.graph)
        + make_tree_override_tools(
            state,
            diagnosis=str(item),
            graph=worker.graph,
            llm=worker.llm,
            model_name=worker.model_name,
            agent_name=worker.agent_name,
        )
    )


def _tree_bind_result_tools(state, holder, *, item, worker, **_):
    return _bind_result_tools(
        state,
        holder,
        diagnosis=str(item),
        graph=worker.graph,
        worker_id=worker_id_of(worker.kind, item),
    )


def _tree_own_message(state, item, *, worker, **_):
    return worker_own_message(
        state,
        str(item),
        graph=worker.graph,
        prior_results=worker.prior_results,
    )


def _tree_prefix(state, *, worker, **_):
    return worker_prefix_messages(
        state,
        recording_id=worker.recording_id,
        graph_label=worker.graph_label,
        slot_range=worker.slot_range,
        operator_goal=worker.operator_goal,
        agent_name=worker.agent_name,
    )


def _tree_started(item, *, worker_id, wave, worker, **_):
    del worker_id
    return {
        "wave": wave,
        "diagnosis": str(item),
        "math_tree": tree_math_snapshot(worker.state, str(item), graph=worker.graph),
    }


def _tree_parse(holder, *, item, worker_id, wave, worker, **_):
    diagnosis = str(item)
    if holder.get("kind") == "question":
        payload = dict(holder.get("payload") or {})
        depends_on = str(payload.get("depends_on") or "")
        question = str(payload.get("question") or "")
        _record_event(
            worker.state.run_dir,
            worker_id,
            "question",
            {"question": question, "depends_on": depends_on},
        )
        _record_event(
            worker.state.run_dir,
            worker_id,
            "wait_edge",
            {"from": worker_id, "on": depends_on},
        )
        return WorkerOutcome(
            diagnosis=diagnosis,
            worker_id=worker_id,
            wave=wave,
            status=STATUS_SUSPENDED,
            question=question,
            depends_on=depends_on,
        )
    if holder.get("kind") == "result":
        worker_fields = dict(holder.get("payload") or {})
        payload = complete_worker_result(
            worker.state,
            diagnosis,
            worker_fields,
            graph=worker.graph,
            run_dir=worker.state.run_dir,
            worker_id=worker_id,
        )
        refs = [str(row) for row in (payload.get("refs") or []) if str(row).strip()]
        reasoning = str(payload.get("reasoning") or "")
        concerns = [
            dict(row)
            for row in (payload.get("concerns") or [])
            if isinstance(row, dict)
        ]
        _record_event(worker.state.run_dir, worker_id, "result", payload)
        return WorkerOutcome(
            diagnosis=diagnosis,
            worker_id=worker_id,
            wave=wave,
            status=STATUS_FINISHED,
            verdict=str(payload.get("verdict") or ""),
            reasoning=reasoning,
            concerns=concerns,
            report_snippet=str(payload.get("report_snippet") or ""),
            refs=refs,
            argument=reasoning,
        )
    return None


def _tree_before_resume(item, worker_id, *, worker, **_):
    del item, worker_id
    from reasoning.run_overrides import load_overrides

    return {"overrides_n": len(load_overrides(worker.state).get("entries") or [])}


def _tree_after_resume(outcome, *, worker, item, before, **_):
    from reasoning.freeze import mark_tree_reeval
    from reasoning.run_overrides import load_overrides

    after_n = len(load_overrides(worker.state).get("entries") or [])
    if after_n > int((before or {}).get("overrides_n") or 0):
        mark_tree_reeval(worker.state, [str(item)])
        return {"tree_pending": True, "diagnosis": str(item)}
    return None


TREE_KIND = WorkerKind(
    name="tree",
    prompt_file="worker",
    skill_names=(),
    role="worker",
    system_id=WORKER_SYSTEM_ID,
    include_shared_case=True,
    no_result_error="worker returned no result",
    restore_wave=True,
    worker_id_for=lambda item: worker_id_for(str(item)),
    make_tools=_tree_make_tools,
    bind_result_tools=_tree_bind_result_tools,
    own_message=_tree_own_message,
    build_prefix=_tree_prefix,
    parse_outcome=_tree_parse,
    started_payload=_tree_started,
    resume_event_payload=lambda item, worker_id, **_: {"diagnosis": str(item)},
    before_resume=_tree_before_resume,
    after_resume=_tree_after_resume,
)

TREE_SPEC = WorkerSpec(
    name="tree",
    prompt=WorkerPrompt(file="worker", system_id=WORKER_SYSTEM_ID),
    skills=(),
    tools=WorkerTools(make_tools=_tree_make_tools, bind_result_tools=_tree_bind_result_tools),
    output=WorkerOutput(parse_outcome=_tree_parse),
    task_message=WorkerTaskMessage(
        own_message=_tree_own_message,
        build_prefix=_tree_prefix,
        started_payload=_tree_started,
    ),
    include_shared_case=True,
    before_resume=_tree_before_resume,
    after_resume=_tree_after_resume,
)


__all__ = [
    "STATUS_ERROR",
    "STATUS_FINISHED",
    "STATUS_SUSPENDED",
    "TREE_KIND",
    "TREE_SPEC",
    "tree_kind_for",
    "WORKER_CASE_ID",
    "WORKER_OWN_ID",
    "WORKER_SYSTEM_ID",
    "WorkerOutcome",
    "build_shared_case_message",
    "build_waves",
    "build_worker_system_prompt",
    "diagnosis_dependencies",
    "linked_diagnoses",
    "load_worker_thread",
    "make_worker_tools",
    "CLEAN_TREE_REASONING",
    "open_diagnoses_for_workers",
    "resume_worker",
    "run_open_workers",
    "run_wave",
    "run_worker",
    "save_worker_thread",
    "worker_id_for",
    "worker_own_message",
    "worker_prefix_messages",
    "worker_start_messages",
]
