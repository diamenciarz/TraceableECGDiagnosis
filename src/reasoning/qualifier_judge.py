"""Condition judges: one model call per text-condition Qualifier (Case B item 6).

Each judge reads one prompt that already carries everything it may use (patient
values, context statements, the signal findings of its target diagnoses, the
qualifier and its source quotes) and answers
with one forced ``return_condition`` call. No tools, no loop. Judges run in
parallel through the shared ``WorkerPool``.

Outcomes are ``applies`` / ``does_not_apply`` / ``undetermined``. A judge that
cannot decide from the prompt, and a judge that failed, are ``undetermined``:
never ``applies=false``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from agent_harness.worker_pool import WorkerPool, WorkerPoolStopped, notify_first_request_started
from kb.qualifier_context import incoming_math_tree, node_payload
from reasoning.case_id import redact_model_text
from reasoning.case_reads import case_reads, feature_ids
from reasoning.qualifier_eval import (
    OUTCOME_APPLIES,
    OUTCOME_DOES_NOT_APPLY,
    OUTCOME_UNDETERMINED,
    OUTCOMES,
    SOURCE_JUDGED,
    fact_row,
    facts_lock,
    load_facts,
    qualifier_targets,
    save_facts,
)
from reasoning.read_tools import inspect_feature, inspect_rule
from reasoning.run_state import CASE_STORE, ReasoningRunState

TOOL_NAME = "return_condition"
MAX_REASON_CHARS = 400
DEFAULT_MAX_IN_FLIGHT = 16
RETRY_EVENT = "qualifier_judge_retry"
STEPS_DIRNAME = "steps"
MESSAGES_FILENAME = "messages.jsonl"
JUDGE_SYSTEM_ID = "reasoning-qualifier-judge-system"
JUDGE_CASE_ID = "reasoning-qualifier-judge-case"
JUDGE_TAIL_ID = "reasoning-qualifier-judge-own"


@tool(TOOL_NAME)
def return_condition(outcome: str, reason: str, evidence: list[str] | None = None) -> str:
    """Record whether this Qualifier's condition applies.

    outcome is one of applies, does_not_apply, undetermined. reason is one
    sentence (at most 400 characters); for undetermined it names the missing
    input. evidence lists ids that appear in the prompt (patient:<key>,
    note:<id>, doc:<name>, rule:<id>@<beats>, feature:<id>@<beats>[:<lead>]).

    A condition that only names the interpretation task is satisfied by the run
    (applies); a condition that requires a patient fact, history or document is
    judged on it; a leading "Always" does not decide which.

    Example: {"outcome": "applies", "reason": "Referral note says a pacemaker was implanted.", "evidence": ["doc:referral_note"]}
    """
    return json.dumps({"outcome": outcome, "reason": reason, "evidence": evidence or []})


# --- prompt -----------------------------------------------------------------


def judge_system_text(agent_name: str = "V9") -> str:
    from agent_harness.prompt_loader import load_prompt
    from reasoning.turn_loop import package_dir

    return load_prompt(package_dir(agent_name), "qualifier_eval")


def case_block(case: Mapping[str, Any]) -> tuple[str, set[str]]:
    """The case block shared by every judge, and the evidence ids it contains."""
    from reasoning.mapped_context import mapped_context_only

    ids: set[str] = set()
    lines: list[str] = ["Patient values (id = value unit):"]
    patient = case_reads(dict(case)).get("patient") or {}
    missing: list[str] = []
    for key in sorted(patient):
        row = patient[key]
        if not isinstance(row, Mapping):
            continue
        if row.get("present"):
            ident = f"patient:{key}"
            ids.add(ident)
            unit = str(row.get("unit") or "").strip()
            value = row.get("value")
            lines.append(f"- {ident} = {json.dumps(value, ensure_ascii=False)}{(' ' + unit) if unit else ''}")
        else:
            missing.append(str(key))
    if len(lines) == 1:
        lines.append("(none)")
    fields = (case.get("evaluability") or {}).get("patient_fields") or {}
    for name in fields.get("missing") or []:
        if str(name) not in missing:
            missing.append(str(name))
    lines.append("Missing patient fields: " + (", ".join(sorted(missing)) if missing else "(none)"))
    lines.append("")
    if mapped_context_only(dict(case)):
        from reasoning.context_notes import mapping_notes
        from reasoning.mapped_context import model_item, notes_for_reasoning

        bundle = case_reads(dict(case)).get("mapping") or {}
        notes = notes_for_reasoning(mapping_notes(dict(case)), bundle.get("note_verdicts") or [])
        lines.append("Context statements:")
        if not notes:
            lines.append("(none)")
        for note in notes:
            item = model_item(note, case)
            ident = f"note:{item.get('id')}"
            ids.add(ident)
            lines.append(f"- {ident}: {item.get('text') or ''}")
            why = str(item.get("why_relevant") or "").strip()
            if why:
                lines.append(f"  relevance: {why}")
    else:
        docs = case_reads(dict(case)).get("documents") or {}
        lines.append("Context documents:")
        shown = 0
        for key, row in (docs.items() if isinstance(docs, Mapping) else []):
            if not isinstance(row, Mapping):
                continue
            name = str(row.get("name") or key or "").strip()
            if not name:
                continue
            text = redact_model_text(
                str(row.get("text") or row.get("body") or row.get("content") or ""), dict(case)
            )
            ident = f"doc:{name}"
            ids.add(ident)
            lines.append(f"[{ident}]")
            lines.append(text)
            shown += 1
        if not shown:
            lines.append("(none)")
    return "\n".join(lines), ids


def signal_findings(case: Mapping[str, Any], graph: nx.DiGraph, qid: str) -> tuple[str, set[str]]:
    """Findings of the qualifier's target diagnoses, from the frozen case reads.

    qualifier -> targets -> incoming rules (``incoming_math_tree``) -> the
    features those rules read. Rules and features are rendered from the same
    payloads ``inspect_rule`` / ``inspect_feature`` return to the lead.
    """
    rules = (case_reads(dict(case)).get("rules") or {}) if isinstance(case, Mapping) else {}
    tree: set[str] = set()
    for target in qualifier_targets(graph, qid):
        tree |= incoming_math_tree(graph, target)
    ids: set[str] = set()
    rule_lines: list[str] = []
    feature_names: list[str] = []
    for name in sorted(n for n in tree if graph.nodes[n].get("type") == "Rule" and n in rules):
        payload = json.loads(inspect_rule(dict(case), name))
        ids.add(payload["ref"])
        rule_lines.append(
            f"- {payload['ref']} [{payload.get('status')}] {payload.get('formula')}: {payload.get('output_runs')}"
        )
        for item in payload.get("beat_inputs") or []:
            if item.get("feature") and item["feature"] not in feature_names:
                feature_names.append(item["feature"])
    feature_lines: list[str] = []
    real_features = set(feature_ids(dict(case)))
    # Rule beat inputs also name non-features (scores, derived values); only features have lead reads.
    for name in (n for n in feature_names if n in real_features):
        for lead in json.loads(inspect_feature(dict(case), name)).get("leads") or []:
            ids.add(lead["ref"])
            unit = f" {lead['unit']}" if lead.get("unit") else ""
            stats = (
                f"min {lead['min']:.3g}, mean {lead['mean']:.3g}, max {lead['max']:.3g}{unit}"
                if "min" in lead
                else "no values"
            )
            feature_lines.append(f"- {lead['ref']}: {stats} (n={lead['n']})")
    lines = ["Signal findings (rules of the target diagnoses; true = fired, runs are per evaluable beat):"]
    lines += rule_lines or ["(no rules)"]
    lines.append("Features those rules read (per lead, over all beats):")
    lines += feature_lines or ["(none)"]
    return "\n".join(lines), ids


def qualifier_tail(graph: nx.DiGraph, qid: str, case: Mapping[str, Any] | None = None) -> str:
    """The per-qualifier tail: the qualifier, its quotes and targets, plus routed mapped items."""
    payload = node_payload(graph, qid) if graph.has_node(qid) else {}
    body = {
        "qualifier": qid,
        "text": str(payload.get("text") or payload.get("description") or ""),
        "condition": payload.get("condition") or {},
        "source_quotes": payload.get("quote") or payload.get("sources") or [],
        "target_diagnoses": qualifier_targets(graph, qid),
    }
    text = "Qualifier to judge:\n" + json.dumps(body, ensure_ascii=False, sort_keys=True)
    from reasoning.mapped_context import delivery_text

    extra = delivery_text(dict(case), "qualifier", qid) if isinstance(case, Mapping) else ""
    return f"{text}\n\n{extra}" if extra else text


def judge_messages(
    case: Mapping[str, Any],
    graph: nx.DiGraph,
    qid: str,
    *,
    agent_name: str = "V9",
) -> tuple[list[BaseMessage], set[str]]:
    block, ids = case_block(case)
    findings, finding_ids = signal_findings(case, graph, qid)
    block, ids = f"{block}\n\n{findings}", ids | finding_ids
    messages: list[BaseMessage] = [
        SystemMessage(content=judge_system_text(agent_name), id=JUDGE_SYSTEM_ID),
        HumanMessage(content=block, id=JUDGE_CASE_ID),
        HumanMessage(content=qualifier_tail(graph, qid, case), id=JUDGE_TAIL_ID),
    ]
    return messages, ids


# --- validation -------------------------------------------------------------


def validate_answer(message: Any, allowed_ids: set[str]) -> tuple[dict[str, Any] | None, str]:
    """``(answer, "")`` for one valid return_condition call, else ``(None, error)``."""
    calls = list(getattr(message, "tool_calls", None) or [])
    named = [call for call in calls if call.get("name") == TOOL_NAME]
    if len(named) != 1 or len(calls) != 1:
        return None, f"call {TOOL_NAME} exactly once (got {len(calls)} tool calls, {len(named)} named {TOOL_NAME})"
    args = named[0].get("args")
    if not isinstance(args, Mapping):
        return None, f"{TOOL_NAME} arguments must be an object"
    outcome = args.get("outcome")
    if outcome is None:
        return None, f"outcome is required and must be one of {', '.join(OUTCOMES)}"
    if outcome not in OUTCOMES:
        return None, f"outcome={json.dumps(outcome)} must be one of {', '.join(OUTCOMES)}"
    reason = args.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, "reason must be a non-empty string"
    if len(reason.strip()) > MAX_REASON_CHARS:
        return None, f"reason is {len(reason.strip())} characters; the limit is {MAX_REASON_CHARS}"
    evidence = args.get("evidence", [])
    if evidence is None:
        evidence = []
    if not isinstance(evidence, list):
        return None, "evidence must be a list of ids"
    for index, item in enumerate(evidence):
        if not isinstance(item, str) or item not in allowed_ids:
            return None, f"evidence[{index}]={json.dumps(item)} is not in the prompt"
    if outcome == "applies" and not evidence:
        return None, "evidence must name at least one id when outcome is applies"
    return {"outcome": outcome, "reason": reason.strip(), "evidence": list(evidence)}, ""


# --- one judge --------------------------------------------------------------


def step_id_for(qid: str) -> str:
    return f"qualifier:{qid}"


def steps_dir(state: ReasoningRunState, qid: str) -> Path:
    """The judge's one step folder (item 8: ``work/steps/qualifier%3A<id>/``)."""
    from ecgpipeline import step_records

    return step_records.step_dir(state.run_dir, step_id_for(qid))


def _persist(state: ReasoningRunState, qid: str, messages: Sequence[BaseMessage]) -> None:
    from ecgpipeline import step_records

    step_records.append_messages(state.run_dir, step_id_for(qid), list(messages))


@contextmanager
def _judge_step(state: ReasoningRunState, qid: str) -> Iterator[None]:
    """Bind the judge as an agent so its model call lands in its step record and the ledger."""
    from ecgpipeline import step_records
    from run_records.context import bound_agent

    step_id = step_id_for(qid)
    with step_records.timed("qualifier_judge"), bound_agent(
        Path(state.run_dir), agent_id=f"qualifier_eval:{qid}", role="qualifier_eval", worker_kind="qualifier_eval"
    ):
        step_records.mark_started(state.run_dir, step_id, qualifier=qid)
        try:
            yield
        except BaseException as exc:
            step_records.write_record(state.run_dir, step_id, "error", error=f"{type(exc).__name__}: {exc}")
            step_records.mark_finished(state.run_dir, step_id, status="error", error=type(exc).__name__)
            raise
        step_records.mark_finished(state.run_dir, step_id, status="ok")


def _load_persisted(state: ReasoningRunState, qid: str) -> list[BaseMessage]:
    from langchain_core.load import load as load_lc

    path = steps_dir(state, qid) / MESSAGES_FILENAME
    if not path.is_file():
        return []
    out: list[BaseMessage] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = {key: value for key, value in json.loads(line).items() if key not in {"at", "reasoning"}}
        loaded = load_lc(row, allowed_objects="messages")
        if isinstance(loaded, BaseMessage):
            out.append(loaded)
    return out


def _log_retry(state: ReasoningRunState, qid: str, reason: str) -> None:
    from ecgpipeline.llm_resilience import record_invalid_body_retry
    from run_records.log import append_event

    append_event(
        Path(state.run_dir),
        {"event": RETRY_EVENT, "qualifier": qid, "reason": reason, "attempt": 1},
    )
    record_invalid_body_retry(attempt=1, agent_id=f"qualifier_judge:{qid}")


def _converse(
    state: ReasoningRunState,
    qid: str,
    model: Any,
    messages: list[BaseMessage],
    allowed_ids: set[str],
) -> tuple[dict[str, Any] | None, str]:
    """One call, plus at most one retry with the validation error. Mutates ``messages``."""
    bound = model.bind_tools([return_condition], tool_choice=TOOL_NAME)
    error = ""
    for attempt in (0, 1):
        reply = bound.invoke(messages)
        notify_first_request_started()
        messages.append(reply)
        answer, error = validate_answer(reply, allowed_ids)
        if answer is not None:
            return answer, ""
        if attempt == 1:
            break
        _log_retry(state, qid, error)
        calls = list(getattr(reply, "tool_calls", None) or [])
        if calls:
            for call in calls:
                messages.append(ToolMessage(content=f"Error: {error}", tool_call_id=str(call.get("id") or "call")))
        else:
            messages.append(HumanMessage(content=f"Error: {error}"))
    return None, error


def _fact_from_answer(graph: nx.DiGraph, qid: str, answer: dict[str, Any]) -> dict[str, Any]:
    return fact_row(
        qid,
        outcome=answer["outcome"],
        source=SOURCE_JUDGED,
        reads=answer["evidence"],
        reason=answer["reason"],
        targets=qualifier_targets(graph, qid),
    )


def _failed_fact(graph: nx.DiGraph, qid: str, error: str) -> dict[str, Any]:
    return fact_row(
        qid,
        outcome=OUTCOME_UNDETERMINED,
        source=SOURCE_JUDGED,
        reason="The judge did not return a valid answer.",
        targets=qualifier_targets(graph, qid),
        failed=True,
        error=error,
    )


def judge_qualifier(
    state: ReasoningRunState,
    qid: str,
    *,
    llm: Any,
    graph: nx.DiGraph,
    agent_name: str = "V9",
) -> dict[str, Any]:
    """Judge one qualifier with one call (two with a retry). Returns the fact."""
    from ecgpipeline.llm_settings import ModelUnreachable

    case = state.read().payload(CASE_STORE)
    messages, ids = judge_messages(case, graph, qid, agent_name=agent_name)
    try:
        with _judge_step(state, qid):
            answer, error = _converse(state, qid, llm, messages, ids)
            _persist(state, qid, messages)
    except (WorkerPoolStopped, ModelUnreachable):
        raise
    except Exception as exc:  # a provider error fails this judge, not the phase
        answer, error = None, f"{type(exc).__name__}: {exc}"
        _persist(state, qid, messages)
    if answer is None:
        return _failed_fact(graph, qid, error)
    return _fact_from_answer(graph, qid, answer)


def follow_up(
    state: ReasoningRunState,
    qid: str,
    question: str,
    *,
    llm: Any,
    graph: nx.DiGraph,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Append the question to the persisted judge messages and make one more call.

    Returns ``(old_fact, new_fact)``; the new fact is saved.
    """
    messages = _load_persisted(state, qid)
    if not messages:
        raise ValueError(f"qualifier {qid} has no saved judge messages")
    case = state.read().payload(CASE_STORE)
    _msgs, ids = judge_messages(case, graph, qid)
    messages.append(HumanMessage(content=question))
    with _judge_step(state, qid):
        answer, error = _converse(state, qid, llm, messages, ids)
        _persist(state, qid, messages)
    fact = _failed_fact(graph, qid, error) if answer is None else _fact_from_answer(graph, qid, answer)
    with facts_lock(state):
        facts = dict(load_facts(state))
        old = dict(facts.get(qid) or {})
        facts[qid] = fact
        save_facts(state, facts, case=state.read().payload(CASE_STORE))
    return old, fact


# --- many judges ------------------------------------------------------------


def max_in_flight(config: Mapping[str, Any] | None) -> int:
    raw = (config or {}).get("qualifier_judge") if isinstance(config, Mapping) else None
    if isinstance(raw, Mapping) and "max_in_flight" in raw:
        value = int(raw["max_in_flight"])
        if value < 1:
            raise ValueError("qualifier_judge.max_in_flight must be >= 1 (0 is not allowed)")
        return value
    pool_cfg = (config or {}).get("worker_pool") if isinstance(config, Mapping) else None
    if isinstance(pool_cfg, Mapping) and "max_width" in pool_cfg:
        return max(1, int(pool_cfg["max_width"]))
    return DEFAULT_MAX_IN_FLIGHT


@contextmanager
def judge_submitter(
    state: ReasoningRunState,
    *,
    llm_for: Any,
    graph: nx.DiGraph,
    agent_name: str = "V9",
    config: Mapping[str, Any] | None = None,
    on_fact: Any = None,
) -> Iterator[Any]:
    """Yield ``submit(qid) -> Future`` that runs one judge through the shared pool.

    ``on_fact(qid, fact)`` runs in the worker as each judge ends, before its
    future completes. The in-flight cap and the pool are the ones
    ``run_judges`` always used.
    """
    cap = max_in_flight(config)
    pool = WorkerPool.attached(config) or WorkerPool.current()
    owned = pool is None
    if pool is None:
        pool = WorkerPool(cap, cap)
    gate = threading.Semaphore(cap)

    def job(qid: str) -> dict[str, Any]:
        with gate:
            fact = judge_qualifier(state, qid, llm=llm_for(qid), graph=graph, agent_name=agent_name)
        if on_fact is not None:
            on_fact(qid, fact)
        return fact

    try:
        yield lambda qid: pool.submit(job, qid)
    finally:
        if owned:
            pool.shutdown()


def run_judges(
    state: ReasoningRunState,
    qids: Sequence[str],
    *,
    llm_for: Any,
    graph: nx.DiGraph,
    agent_name: str = "V9",
    config: Mapping[str, Any] | None = None,
    on_fact: Any = None,
) -> dict[str, dict[str, Any]]:
    """Judge ``qids`` in parallel through the shared pool. ``on_fact(qid, fact)`` runs as each ends."""
    if not qids:
        return {}
    results: dict[str, dict[str, Any]] = {}

    def record(qid: str, fact: dict[str, Any]) -> None:
        results[qid] = fact
        if on_fact is not None:
            on_fact(qid, fact)

    with judge_submitter(
        state, llm_for=llm_for, graph=graph, agent_name=agent_name, config=config, on_fact=record
    ) as submit:
        futures = [submit(qid) for qid in qids]
        for future in futures:
            future.result()
    return results


def judge_counts(facts: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    from reasoning.qualifier_eval import fact_outcome

    judged = [row for row in facts.values() if isinstance(row, Mapping) and row.get("source") == SOURCE_JUDGED]
    return {
        "judges_total": len(judged),
        "judges_failed": sum(1 for row in judged if row.get("failed")),
        "judges_undetermined": sum(1 for row in judged if fact_outcome(row) == OUTCOME_UNDETERMINED),
    }


__all__ = [
    "OUTCOME_APPLIES",
    "OUTCOME_DOES_NOT_APPLY",
    "OUTCOME_UNDETERMINED",
    "RETRY_EVENT",
    "case_block",
    "follow_up",
    "judge_counts",
    "judge_submitter",
    "judge_messages",
    "judge_qualifier",
    "max_in_flight",
    "qualifier_tail",
    "return_condition",
    "run_judges",
    "signal_findings",
    "validate_answer",
]
