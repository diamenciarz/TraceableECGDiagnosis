"""Lead tools for driving V5 diagnosis workers (STA-145 / W2, STA-158 / R4).

``worker_status``, ``wait_for_workers``, ``ask_worker``, ``wait_for``,
``reopen``, ``accept_verdicts`` and ``freeze_values``. The lead still calls
``decide`` for contested rows. ``wait_for_workers`` returns a compact
delta with counts, or the fixed "all workers finished" JSON; ``worker_status``
is a table of every worker.
Wait edges, questions and answers go through ``worker_log``. ``ask_worker``
resumes a tree, signal-check, or qualifier worker from its saved thread.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
from langchain_core.tools import tool

from reasoning.case_reads import candidate_ids
from reasoning.errors import EMPTY_CANDIDATES_ERROR, tool_error
from reasoning.freeze import describe_pending, freeze_values, reeval_pending
from reasoning.lead_corrections import (
    accept_verdicts,
    attributed_concerns,
    list_conflicts,
)
from reasoning.preclose import (
    DECIDED_BY_CODE,
    STATUS_ABSENT,
    STATUS_OPEN,
    STATUS_PRESENT,
    STATUS_UNDETERMINED,
)
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState
from reasoning.worker_return import worker_result_is_changed_or_uncertain, worker_status_line
from reasoning.worker_log import (
    START_ERROR_WORKER_ID,
    load_worker_events,
    load_worker_index,
    record_start_error,
    record_worker_event,
)
from reasoning.worker_spec import (
    derived_worker_id,
    is_context_tabs_worker_id,
    is_qualifier_worker_id,
    is_signal_check_worker_id,
    item_from_tree_id,
    parse_derived_worker_id,
    resolve_tree_worker_id,
    v7_spec_by_name,
)
from reasoning.worker_lifecycle import (
    LEAD_STATE_CANCELLED,
    LEAD_STATE_DONE,
    LEAD_STATE_ERROR,
    LEAD_STATE_SUSPENDED,
    LEAD_STATE_TIMED_OUT,
    SETTLED_LEAD_STATES,
    lead_state as _lead_state,
)
from reasoning.worker_wait import (
    start_open_workers_background,
    wait_for_workers,
    worker_status_table,
)
from reasoning.workers import (
    WorkerOutcome,
    resume_worker,
    run_open_workers,
    run_worker,
    worker_id_for,
)

WORKER_LEAD_TOOL_NAMES = (
    "worker_status",
    "wait_for_workers",
    "ask_worker",
    "wait_for",
    "reopen",
    "accept_verdicts",
    "freeze_values",
)
ASK_WORKER_ALTERNATIVE = "Start a new worker instead"
_CLOSED_STATUSES = (STATUS_PRESENT, STATUS_ABSENT, STATUS_UNDETERMINED)
_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


@dataclass
class WorkerLeadContext:
    """Bound inputs the lead tools close over."""

    state: ReasoningRunState
    llm: Any = None
    graph: nx.DiGraph | None = None
    model_name: str = ""
    agent_name: str = "V8"
    recording_id: str = ""
    graph_label: str = ""
    slot_range: str = ""
    operator_goal: str = ""
    config: Mapping[str, Any] | None = None


def worker_status(state: ReasoningRunState, graph: nx.DiGraph | None = None) -> str:
    """Per worker: diagnosis, wave, state, verdict, question, wait edges, and conflicts."""
    index = load_worker_index(state.run_dir)
    workers: list[dict[str, Any]] = []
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
        workers.append(_status_row(state, row, graph=graph))
    if graph is None:
        graph, _graph_err = _resolve_graph_with_error(
            WorkerLeadContext(state=state),
        )
    by_tree: dict[str, list[dict[str, str]]] = {}
    for item in attributed_concerns(state, graph=graph):
        by_tree.setdefault(str(item.get("tree") or ""), []).append(
            {"node": item["node"], "note": item["note"], "from": item["from"]}
        )
    flagged = {
        str(item.get("id") or "")
        for item in reeval_pending(state)
        if item.get("kind") == "tree" and item.get("id")
    }
    for row in workers:
        diagnosis = str(row.get("diagnosis") or row.get("id") or "")
        extra = by_tree.get(diagnosis) or []
        if extra:
            merged = [dict(item) for item in (row.get("concerns") or []) if isinstance(item, dict)]
            seen = {(item.get("node"), item.get("note"), item.get("from")) for item in merged}
            for item in extra:
                key = (item.get("node"), item.get("note"), item.get("from"))
                if key in seen:
                    continue
                seen.add(key)
                merged.append(item)
            row["concerns"] = merged
        if diagnosis in flagged:
            row["reeval"] = True
    workers.sort(
        key=lambda item: (
            0
            if item.get("reeval")
            or item.get("concerns")
            or worker_result_is_changed_or_uncertain(
                state,
                str(item.get("diagnosis") or item.get("id") or ""),
                _latest_result_event(state.run_dir, str(item.get("id") or "")),
                graph=graph,
            )
            else 1,
            item.get("wave") if item.get("wave") is not None else 10_000,
            str(item.get("diagnosis") or item.get("id") or ""),
        )
    )
    payload: dict[str, Any] = {
        "workers": workers,
        "wait_edges": list(index.get("wait_edges") or []),
        "conflicts": list_conflicts(state, graph=graph),
    }
    start_error = str(index.get("start_error") or "").strip()
    if start_error:
        payload["start_error"] = start_error
    pending = reeval_pending(state)
    if pending:
        payload["pending"] = describe_pending(pending)
    return json.dumps(payload, ensure_ascii=False)


def ask_worker(
    state: ReasoningRunState,
    worker_id: Any,
    question: Any,
    *,
    llm: Any,
    graph: nx.DiGraph | None = None,
    model_name: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
    context_findings: Sequence[Any] | None = None,
) -> str:
    """Resume one worker from its saved thread. Returns that worker's next result."""
    from ecgpipeline.worker_threads import (
        list_resumable_worker_ids,
        load_worker_thread,
        missing_thread_error,
        unknown_worker_error,
    )
    from reasoning.lead_worker import LeadWorker
    from reasoning.run_overrides import SIGNAL_CHECK_WORKER_ID

    try:
        wid = str(worker_id or "").strip()
        if not wid:
            return unknown_worker_error("", state.run_dir, alternative=ASK_WORKER_ALTERNATIVE)
        if llm is None:
            return tool_error(
                "worker_id",
                "a model is required to resume a worker",
                list_resumable_worker_ids(state.run_dir) or ["(none)"],
            )
        text = str(question or "").strip()
        if not text:
            return tool_error(
                "question",
                "a follow-up question is required",
                'ask_worker("worker-003", "Does section 4.2 give a different cut-off for women?")',
            )
        if is_qualifier_worker_id(wid):
            return _ask_qualifier_judge(state, wid, text, llm=llm, graph=graph)
        thread = load_worker_thread(state.run_dir, wid)
        known = set(_worker_ids(state)) | set(list_resumable_worker_ids(state.run_dir))
        fresh_signal_check = not thread and wid == SIGNAL_CHECK_WORKER_ID
        if not thread and not fresh_signal_check:
            if wid not in known:
                return unknown_worker_error(wid, state.run_dir, alternative=ASK_WORKER_ALTERNATIVE)
            return missing_thread_error(wid, state.run_dir, alternative=ASK_WORKER_ALTERNATIVE)
        context_err, context_block = _reasoning_context_block(state, context_findings)
        if context_err:
            return context_err
        message = text if not context_block else f"{text}\n\n{context_block}"
        if fresh_signal_check:
            # Code checked first and found nothing, so the agent has no thread yet. The
            # lead's call starts it on the flags (maybe none) plus the concern.
            from reasoning.signal_check import start_signal_check_with_concern

            outcome = start_signal_check_with_concern(
                state,
                message,
                llm=llm,
                model_name=model_name,
                agent_name=agent_name,
                graph=graph,
                config=config,
            )
            payload = _outcome_payload(outcome)
            if outcome.after:
                for key, value in outcome.after.items():
                    payload.setdefault(key, value)
            return json.dumps(payload, ensure_ascii=False, default=str)
        kind, item = _kind_for_worker_id(wid, agent_name=agent_name)
        worker = LeadWorker(
            state,
            kind,
            llm,
            model_name,
            agent_name=agent_name,
            graph=graph,
            config=config,
        )
        outcome = worker.resume(wid, message, item=item)
        if getattr(kind, "name", None) == "tree":
            _drain_waiters(
                state,
                str(item),
                llm=llm,
                graph=graph,
                model_name=model_name,
                agent_name=agent_name,
                config=config,
                finished=outcome,
            )
        payload = _outcome_payload(outcome)
        if outcome.after:
            for key, value in outcome.after.items():
                payload.setdefault(key, value)
        return json.dumps(payload, ensure_ascii=False, default=str)
    except _BAD_INPUT as exc:
        from ecgpipeline.worker_threads import list_resumable_worker_ids as _ids

        return tool_error(
            "worker_id",
            str(exc) or "invalid ask_worker",
            _ids(state.run_dir) or ["(none)"],
        )


def _ask_qualifier_judge(
    state: ReasoningRunState,
    worker_id: str,
    question: str,
    *,
    llm: Any,
    graph: nx.DiGraph | None,
) -> str:
    """Follow-up to a condition judge: its saved messages plus the question, one more call."""
    from reasoning.qualifier_eval import fact_outcome
    from reasoning.qualifier_judge import follow_up, steps_dir

    parsed = parse_derived_worker_id(worker_id)
    qid = parsed[1] if parsed is not None else worker_id.split(":", 1)[-1]
    if graph is None:
        graph = _graph_for_status(state)
    if graph is None:
        return tool_error("worker_id", "the KB graph is not available to resume a judge", [worker_id])
    if not (steps_dir(state, qid) / "messages.jsonl").is_file():
        from ecgpipeline.worker_threads import missing_thread_error

        return missing_thread_error(worker_id, state.run_dir, alternative=ASK_WORKER_ALTERNATIVE)
    old, new = follow_up(state, qid, question, llm=_judge_model(llm, qid), graph=graph)
    payload: dict[str, Any] = {
        "worker_id": worker_id,
        "qualifier": qid,
        "outcome": fact_outcome(new),
        "applies": new.get("applies"),
        "reason": new.get("reason"),
        "facts_updated": True,
    }
    if new.get("failed"):
        payload["error"] = new.get("error")
    if fact_outcome(old) != fact_outcome(new):
        from reasoning.freeze import mark_tree_reeval
        from reasoning.tree_overrides import diagnoses_hosting_qualifiers

        case = state.read().payload(CASE_STORE)
        affected = diagnoses_hosting_qualifiers(graph, [qid], case=case)
        if affected:
            mark_tree_reeval(state, affected)
            payload["pending_trees"] = affected
    return json.dumps(payload, ensure_ascii=False, default=str)


def _judge_model(llm: Any, qid: str) -> Any:
    from reasoning.qualifier_eval import _model_for

    return _model_for(llm, qid)


def _kind_for_worker_id(worker_id: str, agent_name: str = "V8"):
    from reasoning.run_overrides import SIGNAL_CHECK_WORKER_ID
    from reasoning.workers import TREE_SPEC

    del agent_name
    wid = str(worker_id or "").strip()
    parsed = parse_derived_worker_id(wid)
    if parsed is not None:
        spec = v7_spec_by_name(parsed[0])
        if spec is not None:
            return spec, parsed[1]
    if is_signal_check_worker_id(wid):
        spec = v7_spec_by_name("signal_check")
        return spec or TREE_SPEC, SIGNAL_CHECK_WORKER_ID
    return TREE_SPEC, item_from_tree_id(wid)


def _reasoning_context_block(
    state: ReasoningRunState,
    context_findings: Sequence[Any] | None,
) -> tuple[str | None, str]:
    ids = [str(item or "").strip() for item in (context_findings or []) if str(item or "").strip()]
    if not ids:
        return None, ""
    valid = _worker_ids(state)
    unknown = [item for item in ids if item not in set(valid)]
    if unknown:
        shown = ", ".join(valid) if valid else "(none)"
        return (
            tool_error(
                "context_findings",
                f"{unknown[0]!r} is not a worker finding id",
                shown,
            ),
            "",
        )
    lines = [
        "## Read-only context",
        "Attached by the lead as ids. Use only to settle findings or conflicts in your own tree.",
        "This block is not your own messages.",
    ]
    for finding_id in ids:
        result = _latest_result_event(state.run_dir, finding_id)
        lines.append(f"### Context finding {finding_id}")
        if result:
            lines.append(json.dumps(result, ensure_ascii=False, default=str))
        else:
            lines.append("(no stored result)")
    return None, "\n".join(lines)


def wait_for(
    state: ReasoningRunState,
    dx_a: Any,
    on: Any,
    *,
    llm: Any = None,
    graph: nx.DiGraph | None = None,
    model_name: str = "",
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
) -> str:
    """Hold A's question until B finishes, then resume A with B's result.

    Cycle check is on the wait graph: a wait that would close a loop is not
    registered. Workers stay suspended.
    """
    try:
        a_id, a_err = _coerce_dx(state, dx_a, field="dx_a")
        if a_err:
            return a_err
        b_id, b_err = _coerce_dx(state, on, field="on")
        if b_err:
            return b_err
        if a_id == b_id:
            return tool_error("on", f"{b_id} is the same diagnosis as dx_a", _candidate_ids(state))
        if not _has_worker(state, a_id):
            return tool_error("dx_a", f"no worker for {a_id}", _worker_ids(state) or ["(none)"])
        a_wid = resolve_tree_worker_id(_worker_ids(state), a_id)
        a_state = _lead_state_of(state.run_dir, a_wid)
        if a_state in SETTLED_LEAD_STATES and a_state != LEAD_STATE_SUSPENDED:
            index = load_worker_index(state.run_dir)
            row = next(
                (
                    item
                    for item in (index.get("workers") or [])
                    if isinstance(item, dict) and str(item.get("id") or "") in {a_id, a_wid}
                ),
                {"id": a_wid, "diagnosis": a_id, "state": a_state},
            )
            return json.dumps(_status_row(state, row), ensure_ascii=False)

        edges = _wait_edges(state)
        if wait_would_cycle(edges, a_id, b_id):
            findings = findings_so_far(state.run_dir, b_id)
            return (
                f"{b_id} is waiting on {a_id}; answer {a_id} now from current findings: {findings}"
            )

        record_worker_event(
            state.run_dir,
            a_wid,
            "wait_edge",
            {"from": a_id, "on": b_id},
        )
        b_state = _lead_state_of(state.run_dir, b_id)
        if b_state not in SETTLED_LEAD_STATES or b_state == LEAD_STATE_SUSPENDED:
            return json.dumps(
                {
                    "status": "waiting",
                    "from": a_id,
                    "on": b_id,
                    "state": _lead_state_of(state.run_dir, a_id),
                },
                ensure_ascii=False,
            )
        if llm is None:
            return tool_error(
                "dx_a",
                "a model is required to resume a worker",
                _worker_ids(state) or ["(none)"],
            )
        outcome = _resume_with_peer(
            state,
            a_id,
            b_id,
            llm=llm,
            graph=graph,
            model_name=model_name,
            agent_name=agent_name,
            config=config,
        )
        _drain_waiters(
            state,
            a_id,
            llm=llm,
            graph=graph,
            model_name=model_name,
            agent_name=agent_name,
            config=config,
            finished=outcome,
        )
        return json.dumps(_outcome_payload(outcome), ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("dx_a", str(exc) or "invalid wait_for", _candidate_ids(state) or ["(none)"])


def reopen(
    state: ReasoningRunState,
    dx: Any,
    *,
    llm: Any,
    graph: nx.DiGraph | None = None,
    model_name: str = "",
    agent_name: str = "V8",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    config: Mapping[str, Any] | None = None,
) -> str:
    """Start a worker for a diagnosis code-closed in pre-close."""
    try:
        dx_id, err = _coerce_dx(state, dx, field="dx")
        if err:
            return err
        closed = _code_closed_ids(state)
        if dx_id not in set(closed):
            return tool_error(
                "dx",
                f"{dx_id} is not a code-closed pre-close row",
                closed or ["(none)"],
            )
        if llm is None:
            return tool_error("dx", "a model is required to start a worker", closed or ["(none)"])
        outcome = run_worker(
            state,
            dx_id,
            llm=llm,
            graph=graph,
            model_name=model_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
            agent_name=agent_name,
            config=config,
        )
        _drain_waiters(
            state,
            dx_id,
            llm=llm,
            graph=graph,
            model_name=model_name,
            agent_name=agent_name,
            config=config,
            finished=outcome,
        )
        return json.dumps(_outcome_payload(outcome), ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("dx", str(exc) or "invalid reopen", _code_closed_ids(state) or ["(none)"])


def wait_would_cycle(edges: list[dict[str, str]], src: str, dst: str) -> bool:
    """True if adding ``src`` waits-on ``dst`` would close a loop."""
    left = item_from_tree_id(str(src or "").strip())
    right = item_from_tree_id(str(dst or "").strip())
    if not left or not right or left == right:
        return True
    graph = nx.DiGraph()
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        a = item_from_tree_id(str(edge.get("from") or "").strip())
        b = item_from_tree_id(str(edge.get("on") or "").strip())
        if a and b:
            graph.add_edge(a, b)
    graph.add_nodes_from([left, right])
    try:
        return nx.has_path(graph, right, left)
    except nx.NetworkXError:
        return False


def findings_so_far(run_dir: Path, worker_id: str) -> str:
    """Compact current findings for a cycle-redirect message."""
    reasoning = ""
    question = ""
    verdict = ""
    error = ""
    refs: list[str] = []
    events = load_worker_events(run_dir, worker_id)
    if not events:
        derived = derived_worker_id("tree", worker_id)
        if derived != worker_id:
            events = load_worker_events(run_dir, derived)
    for event in events:
        kind = str(event.get("kind") or "")
        if kind == "result":
            verdict = str(event.get("verdict") or "").strip()
            reasoning = str(event.get("reasoning") or event.get("argument") or "").strip()
            refs = [str(item) for item in (event.get("refs") or []) if str(item).strip()]
        elif kind == "question":
            question = str(event.get("question") or "").strip()
        elif kind in {"error", "timed_out", "cancelled"}:
            error = str(event.get("error") or event.get("reason") or "").strip()
    parts: list[str] = []
    if verdict:
        parts.append(verdict)
    if reasoning:
        parts.append(reasoning)
    if refs:
        parts.append("refs " + ", ".join(refs))
    if question:
        parts.append(question)
    if error:
        parts.append(error)
    return " ".join(parts) if parts else "(none yet)"


def make_worker_lead_tools(
    state: ReasoningRunState,
    *,
    llm: Any = None,
    graph: nx.DiGraph | None = None,
    model_name: str = "",
    agent_name: str = "V8",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    config: Mapping[str, Any] | None = None,
) -> list[Any]:
    """LangChain lead tools bound to ``state`` (and the run's model when given)."""
    ctx = WorkerLeadContext(
        state=state,
        llm=llm,
        graph=graph,
        model_name=model_name,
        agent_name=agent_name,
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        config=config,
    )

    @tool("worker_status")
    def worker_status_call() -> str:
        """Show every diagnosis worker: diagnosis, wave, state, verdict, and last event time.

        A table of all workers, not a delta. Open rows that still have no worker
        are started in KB-link waves, and it waits exactly as wait_for_workers
        does, until every started worker is settled. State is running,
        suspended (with its question), done, error, timed_out or cancelled;
        settled rows carry their verdict, reasoning, question or error, and
        last_event_at. The counts finished, failed and still_running follow.
        When every worker is finished and each result was already delivered, the
        result is {"all_workers_finished": true, "finished": N, "failed": F,
        "undelivered": 0, "message": "..."}; the message says nothing is running.

        Example: {}
        Example: {"workers": [{"id": "tree:Sinus_Rhythm", "diagnosis": "Sinus_Rhythm", "state": "done", "verdict": "present", "last_event_at": "2026-12-02T11:12:04+00:00"}], "finished": 1, "failed": 0, "still_running": 0, "done": true}
        Example: {"workers": [], "start_error": "RuntimeError: worker fan-out failed"}
        """
        return worker_status_table(
            ctx,
            start_workers=_start_v7_open_workers,
        )

    @tool("wait_for_workers")
    def wait_for_workers_call() -> str:
        """Wait until every started diagnosis worker is done, then return what changed.

        Starts open-row workers on the first call. Blocks, inside this one
        call, until no worker is left running: each has a result, an error,
        was cancelled, hit the configured wall-clock limit (it is then marked
        timed_out), or paused with a question for you. It does not return when
        the first worker finishes. A worker you resume joins the next wait. The
        result lists those workers (results, questions, or ids) in one delta
        with the counts finished, failed and still_running; results you already
        received are not repeated. When every worker is finished and each
        result was delivered, the result is {"all_workers_finished": true,
        "finished": N, "failed": F, "undelivered": 0, "message": "..."}.

        Example: {}
        Example: {"workers": [{"id": "tree:Sinus_Rhythm", "diagnosis": "Sinus_Rhythm", "state": "done", "verdict": "present"}], "finished": 1, "failed": 0, "still_running": 0, "done": true, "message": "All 1 worker is finished. Nothing is running. Continue with your decisions."}
        """
        return wait_for_workers(
            ctx,
            start_workers=_start_v7_open_workers,
        )

    @tool("ask_worker")
    def ask_worker_call(
        worker_id: str,
        question: str,
        context_findings: list[str] | None = None,
    ) -> str:
        """Ask a follow-up of a finished worker in its own thread.

        The stored thread already holds the case, so the worker does not re-read.
        The one exception is signal_check when code flagged nothing: the agent has
        no thread yet, so this call starts it (from the code flags, if any, plus
        your question) and the answer comes from that fresh start.
        Phrase the question as a question; do not state findings or values in it
        (pass those as finding ids in context_findings). Extra context is ids only.

        Example: ask_worker("worker-003", "Does section 4.2 give a different cut-off for women?")
        Example: {"worker_id": "Anterior_Ischaemia", "question": "Does Right_Bundle_Branch_Block change this tree?", "context_findings": ["Right_Bundle_Branch_Block"]}
        Example: {"worker_id": "signal_check", "question": "Does V2 look clipped on beats 1-2?"}
        """
        return ask_worker(
            ctx.state,
            worker_id,
            question,
            llm=ctx.llm,
            graph=_resolve_graph(ctx),
            model_name=ctx.model_name,
            agent_name=ctx.agent_name,
            config=ctx.config,
            context_findings=context_findings,
        )

    @tool("wait_for")
    def wait_for_call(dx_a: str, on: str) -> str:
        """Hold A's question until B finishes, then resume A with B's result.

        Registers a wait edge A→B. If that edge would close a loop, the wait is
        not registered and the tool returns B's findings so the lead can answer A
        now. Workers stay suspended.

        Example: {"dx_a": "Anterior_Ischaemia", "on": "Conduction_Block"}
        Example: {"dx_a": "Long_QT", "on": "Right_Bundle_Branch_Block"}
        """
        return wait_for(
            ctx.state,
            dx_a,
            on,
            llm=ctx.llm,
            graph=_resolve_graph(ctx),
            model_name=ctx.model_name,
            agent_name=ctx.agent_name,
            config=ctx.config,
        )

    @tool("reopen")
    def reopen_call(dx: str) -> str:
        """Start a worker for a diagnosis code-closed in pre-close.

        The worker returns an argument; the lead still calls decide.

        Example: {"dx": "STEMI"}
        Example: {"dx": "Right_Bundle_Branch_Block"}
        """
        return reopen(
            ctx.state,
            dx,
            llm=ctx.llm,
            graph=_resolve_graph(ctx),
            model_name=ctx.model_name,
            agent_name=ctx.agent_name,
            recording_id=ctx.recording_id,
            graph_label=ctx.graph_label,
            slot_range=ctx.slot_range,
            operator_goal=ctx.operator_goal,
            config=ctx.config,
        )

    @tool("accept_verdicts")
    def accept_verdicts_call(diagnoses: list[str]) -> str:
        """Accept uncontested worker proposals and write a ledger row for each.

        Code calls decide with the worker's reasoning as the claim and the refs
        attached to the result as evidence. A contested or missing proposal is
        rejected; those rows still go through decide.

        Example: {"diagnoses": ["Sinus_Rhythm", "Right_Bundle_Branch_Block"]}
        """
        return accept_verdicts(ctx.state, diagnoses, graph=_resolve_graph(ctx))

    @tool("freeze_values")
    def freeze_values_call() -> str:
        """Snapshot case values, overrides, facts and the ledger for the report.

        Once every candidate is decided and no re-evaluation is pending, the
        snapshot is what the report reads. If re-evaluation is still pending,
        the tool returns what is pending instead of freezing.

        Example: {}
        """
        return freeze_values(ctx.state)

    tools = [
        worker_status_call,
        ask_worker_call,
        wait_for_call,
        reopen_call,
        accept_verdicts_call,
        freeze_values_call,
    ]
    tools.insert(1, wait_for_workers_call)
    return tools


def _start_v7_open_workers(ctx: WorkerLeadContext) -> None:
    start_open_workers_background(ctx, _maybe_start_open_workers)


def _maybe_start_open_workers(ctx: WorkerLeadContext) -> None:
    """Fan out open-row workers, and again for trees marked for re-eval."""
    if ctx.llm is None:
        return
    from reasoning.freeze import reeval_pending

    pending_trees = [
        str(item.get("id") or "").strip()
        for item in reeval_pending(ctx.state)
        if item.get("kind") == "tree" and str(item.get("id") or "").strip()
    ]
    if _diagnosis_workers_started(ctx.state) and not pending_trees:
        return
    index = load_worker_index(ctx.state.run_dir)
    if str(index.get("start_error") or "").strip():
        return
    graph, err = _resolve_graph_with_error(ctx)
    if graph is None:
        if err:
            _record_start_error(ctx.state.run_dir, err)
        return
    if not _candidate_ids(ctx.state):
        _record_start_error(ctx.state.run_dir, EMPTY_CANDIDATES_ERROR)
        return
    try:
        if pending_trees and _diagnosis_workers_started(ctx.state):
            from reasoning.workers import run_worker

            for dx_id in pending_trees:
                run_worker(
                    ctx.state,
                    dx_id,
                    llm=ctx.llm,
                    graph=graph,
                    model_name=ctx.model_name,
                    recording_id=ctx.recording_id,
                    graph_label=ctx.graph_label,
                    slot_range=ctx.slot_range,
                    operator_goal=ctx.operator_goal,
                    agent_name=ctx.agent_name,
                    config=ctx.config,
                )
            return
        run_open_workers(
            ctx.state,
            llm=ctx.llm,
            graph=graph,
            model_name=ctx.model_name,
            recording_id=ctx.recording_id,
            graph_label=ctx.graph_label,
            slot_range=ctx.slot_range,
            operator_goal=ctx.operator_goal,
            agent_name=ctx.agent_name,
            config=ctx.config,
        )
    except Exception as exc:
        from reasoning.lead_worker import _abort_on_worker_unreachable, _reraise_unreachable

        _reraise_unreachable(
            exc,
            run_dir=ctx.state.run_dir,
            enabled=_abort_on_worker_unreachable(ctx.config),
        )
        _record_start_error(ctx.state.run_dir, f"{type(exc).__name__}: {exc}")


def _record_start_error(run_dir: Path, message: str) -> None:
    record_start_error(run_dir, message)


def _resolve_graph(ctx: WorkerLeadContext) -> nx.DiGraph | None:
    graph, _err = _resolve_graph_with_error(ctx)
    return graph


def _resolve_graph_with_error(ctx: WorkerLeadContext) -> tuple[nx.DiGraph | None, str | None]:
    if ctx.graph is not None:
        return ctx.graph, None
    from reasoning.seed import load_graph_from_case

    return load_graph_from_case(ctx.state.read().payload(CASE_STORE))


def _status_row(
    state: ReasoningRunState,
    row: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
) -> dict[str, Any]:
    run_dir = state.run_dir
    worker_id = str(row.get("id") or "").strip()
    diagnosis = str(row.get("diagnosis") or worker_id).strip() or worker_id
    lead_state = _lead_state(str(row.get("state") or ""))
    payload: dict[str, Any] = {
        "id": worker_id,
        "diagnosis": diagnosis,
        "wave": row.get("wave"),
        "state": lead_state,
    }
    question = ""
    depends_on = ""
    verdict = ""
    reasoning = ""
    report_snippet = ""
    concerns: list[dict[str, str]] = []
    refs: list[str] = []
    error = ""
    result_event: dict[str, Any] = {}
    for event in load_worker_events(run_dir, worker_id):
        kind = str(event.get("kind") or "")
        if kind == "question":
            question = str(event.get("question") or "").strip()
            depends_on = str(event.get("depends_on") or "").strip()
        elif kind == "result":
            result_event = dict(event)
            verdict = str(event.get("verdict") or "").strip()
            reasoning = str(event.get("reasoning") or event.get("argument") or "").strip()
            report_snippet = str(event.get("report_snippet") or "").strip()
            concerns = [
                dict(item)
                for item in (event.get("concerns") or [])
                if isinstance(item, dict)
            ]
            refs = [str(item) for item in (event.get("refs") or []) if str(item).strip()]
        elif kind in {"error", "timed_out", "cancelled"}:
            error = str(event.get("error") or event.get("reason") or "").strip()
    if question:
        payload["question"] = question
    if depends_on:
        payload["depends_on"] = depends_on
    if verdict:
        payload["verdict"] = verdict
    if graph is None:
        graph = _graph_for_status(state)
    changed = worker_result_is_changed_or_uncertain(
        state,
        diagnosis,
        result_event,
        graph=graph,
    )
    if changed:
        if reasoning:
            payload["reasoning"] = reasoning
        if report_snippet:
            payload["report_snippet"] = report_snippet
        if concerns:
            payload["concerns"] = concerns
        if refs:
            payload["refs"] = refs
        for key in ("beats", "overrides", "qualifiers_applied", "qualifiers_undetermined", "math_changed"):
            if result_event.get(key):
                payload[key] = result_event.get(key)
        if reasoning:
            payload["argument"] = reasoning
    else:
        line = worker_status_line(result_event) if result_event else worker_status_line({"verdict": verdict})
        if line:
            payload["line"] = line
        elif reasoning:
            payload["line"] = reasoning
    if error:
        payload["error"] = error
    return payload


def _latest_result_event(run_dir: Path, worker_id: str) -> dict[str, Any]:
    latest: dict[str, Any] = {}
    for event in load_worker_events(run_dir, worker_id):
        if str(event.get("kind") or "") == "result":
            latest = dict(event)
    return latest


def _graph_for_status(state: ReasoningRunState) -> nx.DiGraph | None:
    from reasoning.seed import load_graph_from_case

    graph, _err = load_graph_from_case(state.read().payload(CASE_STORE))
    return graph


def _outcome_payload(outcome: WorkerOutcome) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "diagnosis": outcome.diagnosis,
        "state": _lead_state(outcome.status),
    }
    if outcome.wave is not None:
        payload["wave"] = outcome.wave
    if outcome.verdict:
        payload["verdict"] = outcome.verdict
    if outcome.reasoning:
        payload["reasoning"] = outcome.reasoning
    if outcome.concerns:
        payload["concerns"] = list(outcome.concerns)
    if outcome.report_snippet:
        payload["report_snippet"] = outcome.report_snippet
    if outcome.refs:
        payload["refs"] = list(outcome.refs)
    if outcome.argument:
        payload["argument"] = outcome.argument
    if outcome.question:
        payload["question"] = outcome.question
    if outcome.depends_on:
        payload["depends_on"] = outcome.depends_on
    if outcome.error:
        payload["error"] = outcome.error
    return payload


def _lead_state_of(run_dir: Path, worker_id: str) -> str:
    index = load_worker_index(run_dir)
    wanted = str(worker_id or "").strip()
    derived = derived_worker_id("tree", wanted)
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        rid = str(row.get("id") or "")
        if rid == wanted or rid == derived:
            return _lead_state(str(row.get("state") or ""))
    return ""


def _wait_edges(state: ReasoningRunState) -> list[dict[str, str]]:
    index = load_worker_index(state.run_dir)
    edges: list[dict[str, str]] = []
    for item in index.get("wait_edges") or []:
        if not isinstance(item, dict):
            continue
        src = str(item.get("from") or "").strip()
        dst = str(item.get("on") or "").strip()
        if src and dst:
            edges.append({"from": src, "on": dst})
    return edges


def _candidate_ids(state: ReasoningRunState) -> list[str]:
    return candidate_ids(state.read().payload(CASE_STORE))


def _worker_ids(state: ReasoningRunState) -> list[str]:
    index = load_worker_index(state.run_dir)
    names: list[str] = []
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        wid = str(row.get("id") or "").strip()
        if wid and wid != START_ERROR_WORKER_ID:
            names.append(wid)
    return names


def _is_tree_worker_id(state: ReasoningRunState, worker_id: str) -> bool:
    wid = str(worker_id or "").strip()
    if not wid or wid == START_ERROR_WORKER_ID or is_signal_check_worker_id(wid):
        return False
    if is_qualifier_worker_id(wid) or is_context_tabs_worker_id(wid):
        return False
    return item_from_tree_id(wid) in set(_candidate_ids(state))


def _diagnosis_workers_started(state: ReasoningRunState) -> bool:
    return any(_is_tree_worker_id(state, wid) for wid in _worker_ids(state))


def _has_worker(state: ReasoningRunState, dx_id: str) -> bool:
    ids = set(_worker_ids(state))
    return worker_id_for(dx_id) in ids or derived_worker_id("tree", dx_id) in ids


def _code_closed_ids(state: ReasoningRunState) -> list[str]:
    snapshot = state.read()
    case = snapshot.payload(CASE_STORE)
    ledger = snapshot.payload(LEDGER_STORE)
    rows = ledger.get("rows") if isinstance(ledger.get("rows"), dict) else {}
    found: list[str] = []
    for dx_id in candidate_ids(case):
        row = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
        if str((row or {}).get("status") or STATUS_OPEN) not in _CLOSED_STATUSES:
            continue
        if str((row or {}).get("decided_by") or "") != DECIDED_BY_CODE:
            continue
        found.append(dx_id)
    return found


def _coerce_dx(state: ReasoningRunState, value: Any, *, field: str) -> tuple[str | None, str | None]:
    dx_id = str(value or "").strip()
    allowed = _candidate_ids(state)
    if not dx_id:
        return None, tool_error(field, "a diagnosis id is required", allowed or ["(none)"])
    if dx_id not in set(allowed):
        if not allowed:
            _record_start_error(state.run_dir, EMPTY_CANDIDATES_ERROR)
        return None, tool_error(field, f"{dx_id} is not a candidate", allowed or ["(none)"])
    return dx_id, None


def _peer_message(run_dir: Path, peer_id: str) -> str:
    findings = findings_so_far(run_dir, peer_id)
    state = _lead_state_of(run_dir, peer_id)
    if state in {LEAD_STATE_ERROR, LEAD_STATE_TIMED_OUT, LEAD_STATE_CANCELLED}:
        return f"{peer_id} error: {findings}"
    if state == LEAD_STATE_DONE:
        return f"{peer_id} finished: {findings}"
    return f"{peer_id} current findings: {findings}"


def _resume_with_peer(
    state: ReasoningRunState,
    waiter: str,
    peer: str,
    *,
    llm: Any,
    graph: nx.DiGraph | None,
    model_name: str,
    agent_name: str,
    config: Mapping[str, Any] | None,
) -> WorkerOutcome:
    message = _peer_message(state.run_dir, peer)
    return resume_worker(
        state,
        waiter,
        message,
        llm=llm,
        graph=graph,
        model_name=model_name,
        agent_name=agent_name,
        config=config,
    )


def _drain_waiters(
    state: ReasoningRunState,
    finished_dx: str,
    *,
    llm: Any,
    graph: nx.DiGraph | None,
    model_name: str,
    agent_name: str,
    config: Mapping[str, Any] | None,
    finished: WorkerOutcome | None = None,
    seen: set[str] | None = None,
) -> None:
    done_state = _lead_state(finished.status) if finished is not None else _lead_state_of(state.run_dir, finished_dx)
    if done_state not in SETTLED_LEAD_STATES or done_state == LEAD_STATE_SUSPENDED:
        return
    visited = seen if seen is not None else set()
    finished_item = item_from_tree_id(finished_dx)
    if finished_item in visited:
        return
    visited.add(finished_item)
    for edge in _wait_edges(state):
        if item_from_tree_id(edge.get("on") or "") != finished_item:
            continue
        waiter = edge.get("from") or ""
        if not waiter or item_from_tree_id(waiter) in visited:
            continue
        if _lead_state_of(state.run_dir, waiter) != LEAD_STATE_SUSPENDED:
            continue
        if llm is None:
            continue
        outcome = _resume_with_peer(
            state,
            waiter,
            finished_dx,
            llm=llm,
            graph=graph,
            model_name=model_name,
            agent_name=agent_name,
            config=config,
        )
        _drain_waiters(
            state,
            waiter,
            llm=llm,
            graph=graph,
            model_name=model_name,
            agent_name=agent_name,
            config=config,
            finished=outcome,
            seen=visited,
        )


__all__ = [
    "WORKER_LEAD_TOOL_NAMES",
    "WorkerLeadContext",
    "ask_worker",
    "findings_so_far",
    "make_worker_lead_tools",
    "reopen",
    "wait_for",
    "wait_for_workers",
    "wait_would_cycle",
    "worker_status",
]
