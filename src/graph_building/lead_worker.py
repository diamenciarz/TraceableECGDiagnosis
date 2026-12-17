"""Lead builder and short-lived section workers.

The lead writes the graph. A worker gets its section in the first message,
calls ``submit_finding`` per finding, and ends with ``finalize``. Code checks
each finding, writes the ledger, and logs the lead's decision.
``findings.json`` is verified citation data: a fork copies it with the draft.
"""

from __future__ import annotations

import contextvars
import copy
import inspect
import json
import threading
from dataclasses import dataclass

_AUDIT_RULE_ID: contextvars.ContextVar[str] = contextvars.ContextVar("audit_rule_id", default="")
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from langchain.tools import tool
from langchain_core.messages import HumanMessage
from pydantic import Field, create_model

from agent_harness.context_clear import assemble_cache_markers
from agent_harness.errors import WorkerErrorAction, WorkerErrorPolicy
from agent_harness.prompt_cache import enable_worker_tail_cache, prompt_cache_isolated
from agent_harness.worker_pool import WorkerPool, WorkerPoolStopped
from graph_building.tool_errors import tool_error as _error
from graph_building.control import RunStopped, raise_if_checkpoint_stop, raise_if_stopped, stop_mode

from graph_building.content_overlap import overlap_payload
from graph_building.finding_check import FindingJudge, check_finding_quotes
from graph_building.global_rules import STANDARD_TERMS_SENTENCE, RulesError, load_rules
from graph_building.paths import FINDINGS_FILENAME
from kb.quote_spans import (
    coerce_section,
    copy_stated_figures,
    quote_text_from_span,
    resolve_quote_offsets,
    spans_from,
)
from graph_building.quote_spans import verify_quote_span
from graph_building.sources import is_builtin_source
from graph_building.batch_args import payload_node_id
from graph_building.tool_descriptions import rewrite_cite_description
from graph_building.tool_schema import apply_v5_tool_contracts
from ecgpipeline.worker_threads import save_worker_thread
from graph_building.section_ledger import (
    FINDING_LIMIT,
    LedgerError,
    add_closed_section_nodes,
    append_questions,
    attach_visit_workers,
    fail_section as ledger_fail_section,
    finish_section as ledger_finish_section,
    get_ledger_tools,
    load_ledger,
    normalize_question,
    record_answers,
    record_conflict,
    reopen_failed_section,
    revisit_section,
    start_section,
)
from graph_building.workers import (
    WorkerActivityLogger,
    dispatch_turn,
    record_worker_event,
    record_worker_tool,
)
from graph_building.run_state import (
    FINDINGS_STORE,
    LEDGER_STORE,
    RULES_STORE,
    ApplyOutcome,
    Snapshot,
    SnapshotGraph,
    WorkerResult,
    apply_worker_result,
    commit_point,
    get_run_state,
    mutate_store,
    store_payload,
    thaw,
    unfrozen_copy,
)
from run_records.context import bound_agent, current_agent
from run_records.log import append_event, log_relation_decision, log_tool_call

# Spec example for a first visit, when the lead cannot know what to ask yet.
DEFAULT_QUESTION = "What diagnostic knowledge does this section contain?"
# Own choice. Parallelism changes speed only.
DEFAULT_MAX_PARALLEL = 4
# Own choice. One ask_sections call may start this many workers.
DEFAULT_MAX_ASK_SECTIONS = 10
WORKER_ID_WIDTH = 3
# Own choice. The spec lists these as the examples.
DECISIONS = ("created", "merged_into", "conflict_resolved", "related", "rejected")
RELATIONS = ("adds_to", "conflicts_with", "related_to")
RELATIONS_WITH_TARGET = ("adds_to", "conflicts_with", "related_to")
VERDICT_CODE_REJECT = "code_reject"
VERDICT_JUDGE_REJECT = "judge_reject"
VERDICT_ACCEPTED = "accepted"
SCHEMA_VERSION = 1
# Own choice: a heading or criterion longer than this is not briefing text.
BRIEFING_TEXT_LIMIT = 400
FINISH_READY_NOTE = (
    "Every question has an answer. Decide remaining findings and call "
    "finish_sections."
)

SCHEMA_REMINDER = (
    "ECG formulas combine ECG nodes. Patient formulas combine Patient nodes. "
    "A Rule mixes those parents and can point at a Diagnosis. "
    "A Qualifier holds prose for the later reasoning pass. "
    "Every literature node cites a quote span. "
    "Omit relation for a new node. Otherwise a finding relation is adds_to, "
    "conflicts_with, or related_to."
)

_V5_WORKER_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "data/graph_building/agents/V5/prompts/worker.txt"
)


def _default_worker_system() -> str:
    text = _V5_WORKER_PROMPT_PATH.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"worker prompt is empty: {_V5_WORKER_PROMPT_PATH}")
    return text


WORKER_SYSTEM = _default_worker_system()

Lookup = Callable[[str], Any]
WorkerRunner = Callable[..., Any]


class FindingsError(ValueError):
    """The findings file cannot be read as the expected object."""




def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())


def findings_path(run_path: Path) -> Path:
    return Path(run_path) / FINDINGS_FILENAME


def _blank() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "next_worker": 1,
        "findings": {},
        "sections": {},
    }


def _normalize_findings(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise FindingsError(_error("findings", "must be a JSON object", "an object of findings"))
    payload.setdefault("schema_version", SCHEMA_VERSION)
    if not isinstance(payload.get("findings"), dict):
        payload["findings"] = {}
    if not isinstance(payload.get("sections"), dict):
        payload["sections"] = {}
    try:
        payload["next_worker"] = int(payload.get("next_worker") or 1)
    except (TypeError, ValueError):
        payload["next_worker"] = 1
    return payload


def _read_findings(run_path: Path) -> dict[str, Any]:
    return _normalize_findings(store_payload(run_path, FINDINGS_STORE))


def parallel_workers(config: dict[str, Any] | None) -> int:
    """Worker cap from config. Missing or unusable values use the default."""
    raw = DEFAULT_MAX_PARALLEL
    if isinstance(config, dict) and "max_parallel_workers" in config:
        raw = config.get("max_parallel_workers")
    try:
        number = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_PARALLEL
    if number < 1:
        return 1
    return number


def ask_sections_limit(config: dict[str, Any] | None) -> int:
    """How many workers one ask_sections call may start. Missing values use the default."""
    raw = DEFAULT_MAX_ASK_SECTIONS
    if isinstance(config, dict) and "max_ask_sections" in config:
        raw = config.get("max_ask_sections")
    try:
        number = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_ASK_SECTIONS
    if number < 1:
        return 1
    return number


def related_node_briefings_full(config: dict[str, Any] | None) -> bool:
    """V7 related-node briefings are unclipped and include neighbour names."""
    return bool(isinstance(config, dict) and config.get("full_related_node_briefings"))


def _abort_if_policy(
    policy: WorkerErrorPolicy | None,
    exc: BaseException,
    run_path: Path,
) -> None:
    """Re-raise provider-down failures when V7 opted into the shared policy."""
    if policy is None:
        return
    if policy.classify(exc) is WorkerErrorAction.ABORT_RUN:
        policy.abort(run_path, exc)


def format_worker_id(number: int, width: int = WORKER_ID_WIDTH) -> str:
    """Zero-padded worker id, at least ``width`` digits: worker-001."""
    return f"worker-{int(number):0{width}d}"


def namespaced_finding_id(worker_id: str, finding_id: str) -> str:
    """Finding id assigned by code: worker-001/f1."""
    return f"{worker_id}/{finding_id}"


def _lead_id(explicit: str | None = None) -> str:
    chosen = str(explicit or "").strip()
    if chosen:
        return chosen
    agent = current_agent()
    if agent is not None and str(agent.agent_id or "").strip():
        return str(agent.agent_id).strip()
    return "lead"


def _parent_call_id() -> str | None:
    from graph_building.progress import current_tool_call_id

    return current_tool_call_id()


def _log_tool(
    name: str,
    arguments: dict[str, Any],
    result: Any,
    *,
    verdict: str | None = None,
) -> None:
    agent = current_agent()
    if agent is None or not str(agent.agent_id or "").strip():
        return
    from datetime import datetime, timezone

    from graph_building.progress import current_tool_call_id, execution_stamp

    call_id = current_tool_call_id()
    stamp = execution_stamp(agent.run_dir, call_id or "") or {}
    ended_at = datetime.now(timezone.utc).isoformat()
    started_at = str(stamp.get("started_at") or "") or None
    worker_role = str(agent.role or "") in {"worker", "audit_worker"}
    parent_call = str(agent.agent_id).strip() if worker_role else None
    rule_id = str(_AUDIT_RULE_ID.get() or "").strip() or None
    log_tool_call(
        agent.run_dir,
        agent_id=agent.agent_id,
        parent_id=agent.parent_id,
        role=agent.role,
        tool=name,
        arguments=arguments,
        result=result,
        call_id=call_id,
        parent_call_id=parent_call,
        turn=agent.turn,
        started_at=started_at,
        ended_at=ended_at,
    )
    if worker_role:
        record_worker_tool(
            agent.run_dir,
            worker_id=agent.agent_id,
            tool=name,
            arguments=arguments,
            result=result,
            parent_id=agent.parent_id,
            role=agent.role,
            checkpoint_index=agent.checkpoint_index,
            turn=agent.turn,
            verdict=verdict,
            call_id=call_id,
            parent_call_id=parent_call,
            started_at=started_at,
            rule_id=rule_id,
            ended_at=ended_at,
        )


def _record(lookup: Lookup | None, section_id: str):
    if lookup is None or not str(section_id or "").strip():
        return None
    try:
        raw = lookup(str(section_id))
    except Exception:
        return None
    if raw is None:
        return None
    return coerce_section(str(section_id), raw)


def _parse_list(value: Any, field: str) -> list[Any] | str:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text[0] in "[{":
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                return _error(field, "is not valid JSON", "a JSON list")
        else:
            return [text]
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return list(value)
    return _error(field, f"got {type(value).__name__}", "a list")


def _clip_line(text: str, limit: int = FINDING_LIMIT) -> str:
    flat = " ".join(str(text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"


def _parse_stated_figures(raw: Any) -> list[dict[str, str]] | str | None:
    if raw is None:
        return None
    parsed = raw
    if isinstance(raw, str):
        parsed = _parse_list(raw, "stated_figures")
        if isinstance(parsed, str):
            return parsed
    if not isinstance(parsed, list):
        return _error("stated_figures", f"got {type(raw).__name__}", "a list of {label, value}")
    figures: list[dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            return _error(
                "stated_figures",
                "contains a non-object item",
                "{label, value} copied from the quote",
            )
        if "label" not in item or "value" not in item:
            return _error(
                "stated_figures",
                "is missing label or value",
                "{label, value} copied from the quote",
            )
        figures.append({"label": str(item["label"]), "value": str(item["value"])})
    return figures or None


def _stated_figures_in_text(figures: list[dict[str, str]], text: str) -> str | None:
    for item in figures:
        if item["label"] not in text or item["value"] not in text:
            return _error(
                "stated_figures",
                "is not an exact substring of the quote text",
                "label and value copied from the quote",
            )
    return None


def _quote_entry(item: Any) -> dict[str, Any] | str:
    if isinstance(item, dict):
        text = quote_text_from_span(item)
        if not text.strip():
            return _error("quotes", "contains an empty quote", "exact quotes copied from the section")
        row: dict[str, Any] = {"text": text}
        if item.get("states_certainty") is True:
            row["states_certainty"] = True
        if "stated_figures" in item:
            figures = _parse_stated_figures(item.get("stated_figures"))
            if isinstance(figures, str):
                return figures
            if figures:
                row["stated_figures"] = figures
        return row
    text = str(item or "")
    if not text.strip():
        return _error("quotes", "contains an empty quote", "exact quotes copied from the section")
    return {"text": text}


def _quote_list(value: Any) -> list[dict[str, Any]] | str:
    parsed = _parse_list(value, "quotes")
    if isinstance(parsed, str):
        return parsed
    quotes: list[dict[str, Any]] = []
    for item in parsed:
        row = _quote_entry(item)
        if isinstance(row, str):
            return row
        quotes.append(row)
    if not quotes:
        return _error("quotes", "is empty", "at least one quote copied from the section")
    return quotes


ATTACHED_SECTION_QUOTE_GUIDANCE = (
    "quote text from your own section or from a context section the lead attached"
)


def _quote_span_for_section(
    quote: dict[str, Any],
    *,
    section_id: str,
    lookup: Lookup,
    label: str,
) -> dict[str, Any] | str:
    record = _record(lookup, section_id)
    if record is None:
        return _error("section_id", f"{section_id!r} is unknown", "the dispatched section")
    text = str(quote.get("text") or "")
    resolved = resolve_quote_offsets(record.text, text)
    if isinstance(resolved, str):
        return resolved
    start, end = resolved
    prepared: dict[str, Any] = {
        "section_id": section_id,
        "source_version": str(record.source_version or "").strip(),
        "start": start,
        "end": end,
        "text": record.text[start:end],
    }
    if quote.get("states_certainty") is True:
        prepared["states_certainty"] = True
    figures = copy_stated_figures(quote.get("stated_figures"))
    if figures:
        prepared["stated_figures"] = figures
    checked = verify_quote_span(lookup, prepared, proposal=label)
    if isinstance(checked, str):
        return checked.removeprefix("Error: ")
    if figures:
        mismatch = _stated_figures_in_text(figures, str(checked.get("text") or ""))
        if mismatch:
            return mismatch
        checked["stated_figures"] = figures
    return checked


def _resolve_quotes(
    quotes: list[dict[str, Any]],
    *,
    section_id: str,
    lookup: Lookup,
    label: str = "quotes",
    context_section_ids: Sequence[str] | None = None,
    known_section_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]] | str:
    own = str(section_id or "").strip()
    if _record(lookup, own) is None:
        return _error("section_id", f"{own!r} is unknown", "the dispatched section")
    allowed = [own]
    for sid in context_section_ids or []:
        text = str(sid or "").strip()
        if text and text not in allowed:
            allowed.append(text)
    extra = [str(item or "").strip() for item in (known_section_ids or []) if str(item or "").strip()]
    verified: list[dict[str, Any]] = []
    for index, quote in enumerate(quotes):
        field = f"{label}[{index}]" if len(quotes) > 1 else label
        matched: dict[str, Any] | None = None
        last_miss = ""
        for sid in allowed:
            checked = _quote_span_for_section(quote, section_id=sid, lookup=lookup, label=label)
            if isinstance(checked, str):
                last_miss = checked
                continue
            matched = checked
            break
        if matched is None:
            foreign = ""
            for sid in extra:
                if sid in allowed:
                    continue
                checked = _quote_span_for_section(quote, section_id=sid, lookup=lookup, label=label)
                if isinstance(checked, dict):
                    foreign = sid
                    break
            if foreign:
                return _error(
                    field,
                    f"matches section {foreign!r}, which was not given as context",
                    ATTACHED_SECTION_QUOTE_GUIDANCE,
                )
            return _error(
                field,
                last_miss or "does not match the own section",
                "the exact quote copied from the section; if it matches more than once, a longer quote",
            )
        verified.append(matched)
    return verified


def _normalize_relation(value: Any) -> str | None:
    if value is None:
        return ""
    return str(value).strip()


def validate_finding(
    claim: Any,
    quotes: Any,
    *,
    section_id: str,
    lookup: Lookup,
    named_node_ids: set[str] | None = None,
    relation: Any = None,
    target: Any = None,
    context_section_ids: Sequence[str] | None = None,
    known_section_ids: Sequence[str] | None = None,
) -> dict[str, Any] | str:
    """Code-check one ``submit_finding`` call. Does not call the judge."""
    statement = str(claim or "").strip()
    if not statement:
        return _error("claim", "is empty", "one self-contained claim")
    parsed_quotes = _quote_list(quotes)
    if isinstance(parsed_quotes, str):
        return parsed_quotes
    chosen_relation = _normalize_relation(relation)
    if chosen_relation is None:
        chosen_relation = ""
    if chosen_relation == "new":
        return _error(
            "relation",
            "'new' is not a relation",
            "omit relation for a new node, or use " + ", ".join(RELATIONS),
        )
    if chosen_relation and chosen_relation not in RELATIONS:
        return _error(
            "relation",
            f"{chosen_relation!r} is not a relation",
            "omit relation for a new node, or use " + ", ".join(RELATIONS),
        )
    chosen_target = str(target or "").strip()
    if not chosen_relation and chosen_target:
        return _error(
            "node_id",
            "is set when relation is omitted",
            "omit node_id for a new node",
        )
    if chosen_relation in RELATIONS_WITH_TARGET and not chosen_target:
        return _error(
            "node_id",
            f"relation {chosen_relation!r} has no node_id",
            "a node id named in this worker's questions",
        )
    allowed_targets = set(named_node_ids or [])
    if chosen_target and chosen_target not in allowed_targets:
        known = ", ".join(sorted(allowed_targets)) or "none"
        return _error(
            "node_id",
            f"{chosen_target!r} is not a node id named in this worker's questions",
            f"one of the node ids on the questions. Named: {known}",
        )
    section = str(section_id or "").strip()
    if not section:
        return _error("section_id", "is empty", "the dispatched section")
    spans = _resolve_quotes(
        parsed_quotes,
        section_id=section,
        lookup=lookup,
        context_section_ids=context_section_ids,
        known_section_ids=known_section_ids,
    )
    if isinstance(spans, str):
        return spans
    return {
        "statement": statement,
        "quotes": [str(item.get("text") or "") for item in parsed_quotes],
        "spans": spans,
        "relation": chosen_relation,
        "target": chosen_target,
    }


def _default_answers(expected: list[str], finding_ids: set[str]) -> dict[str, Any] | str:
    if len(expected) != 1:
        return _error(
            "answers",
            "is empty",
            "a map keyed by question index (\"1\", \"2\", ...) to finding ids or not_found_here",
        )
    question = expected[0]
    if finding_ids:
        return {question: sorted(finding_ids)}
    return {question: "not_found_here"}


def validate_finalize(
    *,
    digest: Any,
    answers: Any,
    pointers: Any,
    questions: list[str],
    finding_ids: set[str],
) -> dict[str, Any] | str:
    """Check one ``finalize`` call. Return the normalized result, or an error string."""
    expected = [_clean(question) for question in questions if _clean(question)]
    if not expected:
        return _error("questions", "is empty", "the questions this worker was asked")
    if answers is None or answers == {}:
        answers = _default_answers(expected, finding_ids)
        if isinstance(answers, str):
            return answers
    parsed_answers = _parse_answer_map(answers, expected=expected, finding_ids=finding_ids)
    if isinstance(parsed_answers, str):
        return parsed_answers
    pointers_raw = [] if pointers is None else pointers
    parsed_pointers = _parse_list(pointers_raw, "pointers")
    if isinstance(parsed_pointers, str):
        return parsed_pointers
    notes: list[str] = []
    for item in parsed_pointers:
        text = str(item or "").strip()
        if not text:
            return _error("pointers", "contains an empty string", "short notes, or an empty list")
        notes.append(text)
    checked_digest = _digest(str(digest or ""))
    if checked_digest.startswith("Error:"):
        return checked_digest
    return {
        "answers": parsed_answers,
        "pointers": notes,
        "digest": checked_digest,
    }


def _parse_answer_map(
    value: Any,
    *,
    expected: list[str],
    finding_ids: set[str],
) -> list[dict[str, Any]] | str:
    raw = value
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return _error("answers", "is empty", "a map of every question to finding ids or not_found_here")
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            return _error("answers", "is not valid JSON", "a map of every question to finding ids or not_found_here")
    if not isinstance(raw, dict):
        return _error("answers", f"got {type(raw).__name__}", "a map of every question to finding ids or not_found_here")
    if not raw:
        return _error("answers", "is empty", "a map of every question to finding ids or not_found_here")
    by_key: dict[str, dict[str, Any]] = {}
    for question, payload in raw.items():
        key_text = str(question or "").strip()
        if not key_text:
            return _error("answers", "contains an empty question", "the questions this worker was asked")
        if key_text.isdigit():
            index = int(key_text)
            if index < 1 or index > len(expected):
                return _error(
                    f"answers[{key_text!r}]",
                    "is not a question index for this worker",
                    f"1 through {len(expected)}",
                )
            text = expected[index - 1]
        else:
            text = _clean(key_text)
        key = normalize_question(text)
        if key in by_key:
            return _error(
                f"question {text!r}",
                "is repeated in this result",
                "each question once",
            )
        parsed = _parse_one_answer(text, payload, finding_ids=finding_ids)
        if isinstance(parsed, str):
            return parsed
        by_key[key] = parsed
    missing = [question for question in expected if normalize_question(question) not in by_key]
    if missing:
        shown = missing[0]
        return _error(
            f"question {shown!r} field answers",
            "has no answer",
            "finding ids for that question, or not_found_here",
        )
    extra = [
        row["question"]
        for row in by_key.values()
        if normalize_question(row["question"]) not in {normalize_question(q) for q in expected}
    ]
    if extra:
        return _error(
            f"question {extra[0]!r}",
            "was not asked",
            "only the questions in this dispatch",
        )
    ordered: list[dict[str, Any]] = []
    for question in expected:
        row = by_key[normalize_question(question)]
        ordered.append({**row, "question": question})
    return ordered


def _parse_one_answer(question: str, payload: Any, *, finding_ids: set[str]) -> dict[str, Any] | str:
    if payload is True or payload == "not_found_here":
        return {"question": question, "answer": "not_found_here", "finding_ids": []}
    if isinstance(payload, dict):
        flag = payload.get("not_found_here")
        status = str(payload.get("answer") or payload.get("status") or "").strip()
        if flag is True or status == "not_found_here":
            ids = payload.get("finding_ids") or payload.get("findings") or []
            if ids:
                return _error(
                    f"question {question!r} field finding_ids",
                    "is set for not_found_here",
                    "omit finding ids when the answer is not_found_here",
                )
            return {"question": question, "answer": "not_found_here", "finding_ids": []}
        payload = payload.get("finding_ids")
        if payload is None:
            payload = []
    if isinstance(payload, str):
        token = payload.strip()
        if token == "not_found_here":
            return {"question": question, "answer": "not_found_here", "finding_ids": []}
        payload = [token]
    if not isinstance(payload, list):
        return _error(
            f"question {question!r} field finding_ids",
            "is not a list",
            "finding ids, or not_found_here",
        )
    ids = [str(fid or "").strip() for fid in payload]
    if any(not fid for fid in ids):
        return _error(
            f"question {question!r} field finding_ids",
            "contains an empty id",
            "finding ids returned by submit_finding",
        )
    if not ids:
        return _error(
            f"question {question!r} field answers",
            "has no answer",
            "finding ids, or not_found_here",
        )
    for fid in ids:
        if fid not in finding_ids:
            return _error(
                f"question {question!r} field finding_ids",
                f"{fid!r} is not a finding submitted in this worker",
                "an id returned by submit_finding",
            )
    return {"question": question, "answer": "found", "finding_ids": ids}


def _digest(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return _error("digest", "is empty", "one or two non-empty lines")
    lines = [line.strip() for line in raw.splitlines()]
    if any(not line for line in lines):
        return _error("digest", "has a blank line", "one or two non-empty lines")
    if len(lines) > 2:
        return _error("digest", f"has {len(lines)} lines", "at most two lines")
    return "\n".join(lines)


def _graph_g(graph: Any) -> Any:
    """NetworkX graph from a GraphBuilder, SnapshotGraph, or DiGraph."""
    if graph is None:
        return None
    nodes = getattr(graph, "G", None)
    if nodes is not None:
        return nodes
    if hasattr(graph, "has_node"):
        return graph
    return None


def _snapshot_for_worker(run_path: Path, graph: Any | None) -> Snapshot:
    """Committed state only: ``read()`` never shows another transaction's draft graph."""
    return get_run_state(run_path).read()


def _ledger_entry_from_payload(payload: Mapping[str, Any] | None, section_id: str) -> dict[str, Any] | None:
    sections = payload.get("sections") if isinstance(payload, dict) else None
    if not isinstance(sections, dict):
        return None
    entry = sections.get(section_id)
    return entry if isinstance(entry, dict) else None


def _ledger_entry(run_path: Path, section_id: str) -> dict[str, Any] | None:
    try:
        payload = load_ledger(run_path)
    except Exception:
        return None
    return _ledger_entry_from_payload(payload, section_id)


def _question_rows(entry: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not entry:
        return []
    rows = entry.get("questions")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _node_ids_from_ledger(entry: dict[str, Any] | None) -> list[str]:
    if not entry:
        return []
    raw = entry.get("node_ids")
    if not isinstance(raw, list):
        return []
    ids: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and text not in ids:
            ids.append(text)
    return ids


def _search_node_ids(graph: Any, query: str) -> list[str]:
    from graph_building.search import DEFAULT_TOP_K, closest_match

    text = str(query or "").strip()
    nodes = _graph_g(graph)
    if not text or nodes is None:
        return []
    ids = [str(node_id) for node_id in nodes.nodes]
    scored: dict[str, float] = {}
    for match in closest_match(text, ids, top_k=DEFAULT_TOP_K):
        node_id = ids[match.index]
        scored[node_id] = max(scored.get(node_id, 0.0), match.score)
    display_to_id: dict[str, str] = {}
    try:
        pairs = list(nodes.nodes(data=True))
    except Exception:
        pairs = []
    for node_id, data in pairs:
        if not isinstance(data, dict):
            continue
        display = str(data.get("Name") or "").strip()
        if display:
            display_to_id[display] = str(node_id)
    displays = list(display_to_id)
    for match in closest_match(text, displays, top_k=DEFAULT_TOP_K):
        node_id = display_to_id[displays[match.index]]
        scored[node_id] = max(scored.get(node_id, 0.0), match.score)
    ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
    return [node_id for node_id, _score in ranked[:DEFAULT_TOP_K]]


def _node_line(graph: Any, node_id: str) -> str | None:
    nodes = _graph_g(graph)
    if nodes is None or not nodes.has_node(node_id):
        return None
    data = dict(nodes.nodes[node_id])
    name = str(data.get("Name") or "").strip()
    kind = str(data.get("type") or "").strip()
    formula = _clip_line(str(data.get("formula") or ""), BRIEFING_TEXT_LIMIT)
    criterion = _clip_line(str(data.get("description") or ""), BRIEFING_TEXT_LIMIT)
    bits = [node_id]
    if name:
        bits.append(name)
    if kind:
        bits.append(kind)
    line = " | ".join(bits)
    if formula:
        line += f" | formula: {formula}"
    if criterion:
        line += f" | criterion: {criterion}"
    return line


def expand_node_fields(graph: Any, node_id: str) -> dict[str, str] | None:
    """Name, type, value, formula, and description for a worker prompt. No length cap."""
    nodes = _graph_g(graph)
    if nodes is None or not nodes.has_node(node_id):
        return None
    data = dict(nodes.nodes[node_id])
    return {
        "id": str(node_id),
        "name": str(data.get("Name") or "").strip(),
        "type": str(data.get("type") or "").strip(),
        "value": str(data.get("value") or "").strip(),
        "formula": str(data.get("formula") or "").strip(),
        "description": str(data.get("description") or "").strip(),
    }


def format_expanded_node(fields: dict[str, str]) -> str:
    lines = [f"- {fields.get('id') or ''}"]
    for key in ("name", "type", "value", "formula", "description"):
        text = str(fields.get(key) or "").strip()
        if text:
            lines.append(f"  {key}: {text}")
    return "\n".join(lines)


def _neighbour_names(graph: Any, node_id: str) -> list[str]:
    """Sorted neighbour display names. No edge attributes, no neighbour bodies."""
    nodes = _graph_g(graph)
    if nodes is None or not nodes.has_node(node_id):
        return []
    adjacent: list[Any] = []
    if hasattr(nodes, "predecessors"):
        adjacent.extend(nodes.predecessors(node_id))
    if hasattr(nodes, "successors"):
        adjacent.extend(nodes.successors(node_id))
    seen: set[str] = set()
    names: list[str] = []
    for raw in adjacent:
        nid = str(raw or "").strip()
        if not nid or nid == node_id or nid in seen:
            continue
        seen.add(nid)
        data = dict(nodes.nodes[nid]) if nodes.has_node(nid) else {}
        names.append(str(data.get("Name") or "").strip() or nid)
    return sorted(names)


def worker_inputs_payload(
    *,
    lookup: Lookup | None,
    graph: Any | None,
    section_id: str,
    visit_kind: str,
    revisit_reason: str,
    question_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Lead request fields for workers.jsonl and the Subagents panel. No section text."""
    record = _record(lookup, section_id)
    title = str(record.section or "").strip() if record is not None else ""
    nodes_graph = _graph_g(graph)
    questions: list[dict[str, Any]] = []
    for row in question_rows:
        node_ids = [str(item).strip() for item in row.get("node_ids") or [] if str(item).strip()]
        node_names: dict[str, str] = {}
        for node_id in node_ids:
            if nodes_graph is not None and nodes_graph.has_node(node_id):
                name = str(nodes_graph.nodes[node_id].get("Name") or "").strip()
                if name:
                    node_names[node_id] = name
        item: dict[str, Any] = {
            "question": str(row.get("question") or ""),
            "node_ids": node_ids,
        }
        if node_names:
            item["node_names"] = node_names
        questions.append(item)
    return {
        "section_id": section_id,
        "section_title": title,
        "visit_kind": str(visit_kind or "continue"),
        "revisit_reason": str(revisit_reason or ""),
        "questions": questions,
    }


def named_node_ids_from_questions(rows: list[dict[str, Any]] | None) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for row in rows or []:
        for item in row.get("node_ids") or []:
            text = str(item or "").strip()
            if text and text not in seen:
                seen.add(text)
                ids.append(text)
    return ids


def unknown_node_ids(graph: Any, node_ids: list[str]) -> list[str]:
    missing: list[str] = []
    nodes = _graph_g(graph)
    for node_id in node_ids:
        if nodes is None or not nodes.has_node(node_id):
            missing.append(node_id)
    return missing


def _rule_relevant(rule: dict[str, Any], section_id: str, heading: str, source_id: str) -> bool:
    source_ids = [str(item).strip() for item in rule.get("source_ids") or [] if str(item).strip()]
    section_source = section_id.split("/")[0] if "/" in section_id else section_id
    if source_id and source_id in source_ids:
        return True
    if section_source and section_source in source_ids:
        return True
    applies_to = [str(item or "").strip() for item in rule.get("applies_to") or [] if str(item or "").strip()]
    if str(rule.get("scope") or "").strip() == "corpus" and not applies_to and not source_ids:
        return True
    haystack = f"{heading} {section_id}".casefold()
    matched_applies = False
    for item in applies_to:
        token = str(item or "").strip().casefold()
        if token and token in haystack:
            matched_applies = True
            break
    return matched_applies


def _rule_lines_from_payload(
    payload: Mapping[str, Any] | None,
    section_id: str,
    heading: str,
    source_id: str,
) -> list[str]:
    rows = payload.get("rules") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return ["Unavailable."]
    lines: list[str] = []
    for rule in rows:
        if not isinstance(rule, dict) or not _rule_relevant(rule, section_id, heading, source_id):
            continue
        statement = " ".join(str(rule.get("statement") or "").split())
        if not statement:
            continue
        rule_id = str(rule.get("id") or "").strip() or "rule"
        lines.append(f"- {rule_id}: {statement}")
    return lines


def _rule_lines(run_path: Path, section_id: str, heading: str, source_id: str) -> list[str]:
    try:
        payload = load_rules(run_path)
    except RulesError:
        return ["Unavailable."]
    return _rule_lines_from_payload(payload, section_id, heading, source_id)


def build_briefing(
    section_id: str,
    *,
    run_path: Path | None = None,
    lookup: Lookup | None = None,
    graph: Any | None = None,
    snapshot: Snapshot | None = None,
    full_related_node_briefings: bool = False,
) -> str:
    """Compact briefing for one section. Reads only the snapshot. No quote text."""
    section_id = str(section_id or "").strip()
    if snapshot is None and run_path is not None:
        snapshot = get_run_state(run_path).read()
    if graph is None and snapshot is not None:
        graph = snapshot.graph
    record = _record(lookup, section_id)
    heading = ""
    source_id = ""
    source_version = ""
    if record is not None:
        source_version = str(record.source_version or "").strip()
        source_id = str(record.source_id or "").strip()
        candidate = str(record.section or "").strip()
        if candidate and candidate != record.text and len(candidate) <= BRIEFING_TEXT_LIMIT:
            heading = candidate
    ledger_payload = snapshot.payload(LEDGER_STORE) if snapshot is not None else None
    entry = _ledger_entry_from_payload(ledger_payload, section_id)
    lines = [f"Section {section_id}"]
    if source_version:
        lines.append(f"source_version: {source_version}")
    if heading:
        lines.append(f"heading: {heading}")
    lines.append("Schema:")
    lines.append(SCHEMA_REMINDER)

    lines.append("Related nodes:")
    node_ids: list[str] = []
    seen: set[str] = set()
    for node_id in _node_ids_from_ledger(entry) + _search_node_ids(graph, heading):
        if node_id in seen:
            continue
        seen.add(node_id)
        node_ids.append(node_id)
    related_blocks: list[str] = []
    for node_id in node_ids:
        if full_related_node_briefings:
            fields = expand_node_fields(graph, node_id)
            if fields is None:
                continue
            block = format_expanded_node(fields)
            neighbours = _neighbour_names(graph, node_id)
            if neighbours:
                block += "\n  neighbours: " + ", ".join(neighbours)
            related_blocks.append(block)
            continue
        line = _node_line(graph, node_id)
        if line:
            related_blocks.append(f"- {line}")
    lines.extend(related_blocks)
    if not related_blocks:
        lines.append("None.")

    lines.append("Open questions:")
    open_questions = [
        _clean(row.get("question"))
        for row in _question_rows(entry)
        if _clean(row.get("question")) and not str(row.get("answer") or "").strip()
    ]
    lines.extend(f"- {question}" for question in open_questions)
    if not open_questions:
        lines.append("None.")

    lines.append("Open conflicts:")
    conflicts = entry.get("open_conflicts") if isinstance(entry, dict) else None
    conflict_lines: list[str] = []
    if isinstance(conflicts, list):
        for conflict in conflicts:
            if not isinstance(conflict, dict):
                continue
            summary = " ".join(str(conflict.get("summary") or "").split())
            node_id = str(conflict.get("node_id") or "").strip()
            conflict_id = str(conflict.get("id") or "").strip()
            if not summary and not node_id:
                continue
            prefix = " ".join(bit for bit in (conflict_id, node_id) if bit)
            conflict_lines.append(f"- {prefix}: {summary}".rstrip(": "))
    lines.extend(conflict_lines)
    if not conflict_lines:
        lines.append("None.")

    lines.append("Global rules:")
    lines.append(STANDARD_TERMS_SENTENCE)
    rules_payload = snapshot.payload(RULES_STORE) if snapshot is not None else None
    rule_lines = _rule_lines_from_payload(rules_payload, section_id, heading, source_id)
    lines.extend(rule_lines or ["None."])
    return "\n".join(lines).strip() + "\n"


def _holder_lock(holder: dict[str, Any]) -> threading.Lock:
    lock = holder.get("_lock")
    if lock is None:
        lock = threading.Lock()
        holder["_lock"] = lock
    return lock


def make_worker_tools(
    *,
    lookup: Lookup,
    section_ids: set[str],
    questions: list[str],
    holder: dict[str, Any],
    graph: Any | None = None,
    named_node_ids: set[str] | None = None,
    finding_judge: FindingJudge | None = None,
    worker_id: str = "",
    section_id: str = "",
    context_section_ids: Sequence[str] | None = None,
    known_section_ids: Sequence[str] | None = None,
    tool_contract_version: str | None = None,
) -> list[Any]:
    """``submit_finding`` and ``finalize``. The section is already in the first message."""
    allowed = set(section_ids)
    dispatched = str(section_id or "").strip()
    if not dispatched and len(allowed) == 1:
        dispatched = next(iter(allowed))
    named = set(named_node_ids or [])
    context_ids = [str(item).strip() for item in (context_section_ids or []) if str(item).strip()]
    known_ids = [str(item).strip() for item in (known_section_ids or []) if str(item).strip()]
    holder.setdefault("findings", [])
    holder.setdefault("next_finding", 1)
    holder.setdefault("context_sections", list(holder.get("context_sections") or context_ids))
    holder.setdefault("context_findings", list(holder.get("context_findings") or []))
    lock = _holder_lock(holder)

    def _finished() -> bool:
        return holder.get("submission") is not None

    @tool("submit_finding")
    def submit_finding(
        claim: str,
        quotes: list,
        relation: str = "",
        node_id: str = "",
    ) -> str:
        """Submit one finding. Code assigns the id and returns it on success.

        claim: a self-contained statement.
        quotes: exact quotes copied from the section, or {text, states_certainty, stated_figures}.
        Quote just enough to support the claim. Set states_certainty true when that
        sentence itself states how certain or likely the diagnosis is.
        When the sentence gives a figure for that certainty or test performance,
        add stated_figures as [{label, value}] copied exactly from the quote.
        Inline reference numbers glued after punctuation may be omitted.
        relation: omit for a new node. Otherwise adds_to, conflicts_with, or related_to.
        node_id: required for those three relations, and must be a node id named in the questions.
        Retry if the quote check or the claim check rejects the finding.
        """
        arguments = {
            "claim": claim,
            "quotes": quotes,
            "relation": relation,
            "node_id": node_id,
        }
        with lock:
            if _finished():
                result = _error(
                    "submit_finding",
                    "was called after finalize",
                    "stop after a successful finalize",
                )
                _log_tool("submit_finding", arguments, result, verdict=VERDICT_CODE_REJECT)
                return result
        checked = validate_finding(
            claim,
            quotes,
            section_id=dispatched,
            lookup=lookup,
            named_node_ids=named,
            relation=relation,
            target=node_id,
            context_section_ids=context_ids,
            known_section_ids=known_ids,
        )
        if isinstance(checked, str):
            _log_tool("submit_finding", arguments, checked, verdict=VERDICT_CODE_REJECT)
            return checked
        overlap = overlap_payload(
            graph,
            checked["statement"],
            section_id=dispatched,
            lookup=lookup,
        )
        try:
            verdict = check_finding_quotes(
                checked["statement"],
                checked["quotes"],
                judge=finding_judge,
                overlap_nodes=list(overlap.get("judge_nodes") or []),
            )
        except Exception as exc:
            result = _error(
                "claim",
                f"finding check failed ({exc})",
                "quotes that support the claim, then retry",
            )
            _log_tool("submit_finding", arguments, result, verdict=VERDICT_JUDGE_REJECT)
            return result
        if not verdict.get("supported"):
            reason = str(verdict.get("reason") or "The quotes do not support the claim.")
            result = _error(
                "claim",
                f"not supported. {reason}",
                "quotes that support the claim, then retry",
            )
            _log_tool("submit_finding", arguments, result, verdict=VERDICT_JUDGE_REJECT)
            return result
        with lock:
            if _finished():
                result = _error(
                    "submit_finding",
                    "was called after finalize",
                    "stop after a successful finalize",
                )
                _log_tool("submit_finding", arguments, result, verdict=VERDICT_CODE_REJECT)
                return result
            local_id = f"f{int(holder.get('next_finding') or 1)}"
            holder["next_finding"] = int(holder.get("next_finding") or 1) + 1
            finding_id = namespaced_finding_id(worker_id, local_id) if worker_id else local_id
            row: dict[str, Any] = {
                "id": finding_id,
                "statement": checked["statement"],
                "spans": checked["spans"],
                "relation": checked["relation"],
                "target": checked["target"],
                "context_sections": list(holder.get("context_sections") or []),
                "context_findings": list(holder.get("context_findings") or []),
            }
            if verdict.get("overlap"):
                row["overlap_flag"] = True
            holder["findings"].append(row)
            result = f"Accepted {finding_id}."
            _log_tool("submit_finding", arguments, result, verdict=VERDICT_ACCEPTED)
            return result

    @tool("finalize")
    def finalize(digest: str, answers: dict | None = None, pointers: list | None = None) -> str:
        """End this assignment after every finding is submitted.

        digest: at most two lines.
        answers: with one question, omit to use every submitted finding id (or not_found_here).
        With several questions, map each index ("1", "2", ...) to finding ids or not_found_here.
        pointers: short notes about a place the section refers to that you cannot open.
        Call once. After a successful finalize, stop.
        """
        arguments = {"digest": digest, "answers": answers, "pointers": pointers}
        with lock:
            if _finished():
                result = _error(
                    "finalize",
                    "was already called",
                    "stop after a successful finalize",
                )
                _log_tool("finalize", arguments, result)
                return result
            known = {str(row.get("id") or "") for row in holder.get("findings") or []}
            checked = validate_finalize(
                digest=digest,
                answers=answers,
                pointers=pointers,
                questions=questions,
                finding_ids=known,
            )
            _log_tool(
                "finalize",
                arguments,
                checked if isinstance(checked, str) else "finalized",
            )
            if isinstance(checked, str):
                return checked
            holder["submission"] = {
                "answers": checked["answers"],
                "findings": list(holder.get("findings") or []),
                "pointers": checked["pointers"],
                "digest": checked["digest"],
            }
            return "Finalized."

    tools = [submit_finding, finalize]
    if str(tool_contract_version or "").strip():
        from agent_harness.tool_contracts import ToolContract
        from graph_building.tool_schema import builder_tool_contract_spec

        ToolContract.apply(
            tools,
            builder_tool_contract_spec(agent_version=str(tool_contract_version).strip()),
        )
    else:
        apply_v5_tool_contracts(tools)
    return tools


READ_ONLY_CONTEXT_HEADING = "## Read-only context"
EARLIER_FINDINGS_HEADING = "## Answers by an earlier worker to a different, earlier question"


def format_earlier_findings_block(rows: Sequence[Mapping[str, Any]] | None) -> str:
    """Labelled earlier-question block. Not this worker's own tool calls."""
    if not rows:
        return ""
    lines = [
        EARLIER_FINDINGS_HEADING,
        "These are answers by an earlier worker to a different, earlier question.",
        "Use them only to judge whether they overlap with your new question or are unrelated.",
        "They are not your own tool calls for the new question.",
        "",
    ]
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        question = str(row.get("question") or "").strip()
        if question:
            lines.append(f"Question: {question}")
        for finding in row.get("findings") or []:
            if not isinstance(finding, Mapping):
                continue
            fid = str(finding.get("id") or "").strip()
            statement = str(finding.get("statement") or "").strip()
            if fid or statement:
                lines.append(f"- {fid}: {statement}".strip(": "))
        lines.append("")
    return "\n".join(lines).rstrip()


def format_readonly_context_block(
    *,
    lookup: Lookup | None,
    section_texts: Mapping[str, str] | None,
    findings: Sequence[Mapping[str, Any]] | None,
) -> str:
    """Lead-attached ids expanded as a separate read-only block."""
    texts = dict(section_texts or {})
    rows = [row for row in (findings or []) if isinstance(row, Mapping)]
    if not texts and not rows:
        return ""
    lines = [
        READ_ONLY_CONTEXT_HEADING,
        "Attached by the lead as ids. You may draw findings from this context in light of your own section.",
        "This block is not your own messages.",
        "",
    ]
    for section_id, text in texts.items():
        lines.append(f"### Context section {section_id}")
        body = str(text or "").rstrip()
        if lookup is not None and not body:
            record = _record(lookup, section_id)
            body = record.text if record is not None else ""
        lines.append(body or "(empty)")
        lines.append("")
    for finding in rows:
        fid = str(finding.get("id") or "").strip()
        lines.append(f"### Context finding {fid or '(id)'}")
        statement = str(finding.get("statement") or "").strip()
        if statement:
            lines.append(f"statement: {statement}")
        for span in finding.get("spans") or []:
            if isinstance(span, Mapping):
                source = str(span.get("section_id") or "").strip()
                quote = str(span.get("text") or "").strip()
                if quote:
                    prefix = f"[{source}] " if source else ""
                    lines.append(f"quote: {prefix}{quote}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _worker_task(
    section_id: str,
    questions: list[str],
    briefing: str,
    *,
    section_text: str = "",
    question_rows: list[dict[str, Any]] | None = None,
    graph: Any | None = None,
    earlier_findings_block: str = "",
    context_block: str = "",
    folded_headings: Sequence[Mapping[str, Any]] = (),
) -> str:
    lines = [
        f"Section: {section_id}",
        "",
        "Section text:",
        str(section_text or "").rstrip() or "(empty)",
        "",
    ]
    if folded_headings:
        lines.append("Headings without text that belong to this section (no section of their own):")
        lines.extend(f"- {item.get('title') or item.get('section_id')}" for item in folded_headings)
        lines.append("")
    lines.append("Questions:")
    rows = question_rows or [{"question": question, "node_ids": []} for question in questions]
    for row in rows:
        question = _clean(row.get("question"))
        if not question:
            continue
        lines.append(f"- {question}")
        node_ids = [str(item or "").strip() for item in (row.get("node_ids") or []) if str(item or "").strip()]
        if node_ids:
            lines.append("  nodes:")
            for node_id in node_ids:
                fields = expand_node_fields(graph, node_id)
                if fields is None:
                    lines.append(f"- {node_id}")
                    continue
                for line in format_expanded_node(fields).splitlines():
                    lines.append(f"  {line}")
        lines.append("")
    if earlier_findings_block:
        lines.append(earlier_findings_block)
        lines.append("")
    if context_block:
        lines.append(context_block)
        lines.append("")
    lines.extend(
        [
            "Briefing:",
            briefing.strip(),
        ]
    )
    return "\n".join(lines)


# Stable id of the worker system message: the cache marks the shared system block by id.
KB_WORKER_SYSTEM_ID = "kb-worker-system"


def _default_runner(
    *,
    model: Any,
    tools: list[Any],
    system_prompt: str,
    section_id: str,
    questions: list[str],
    briefing: str,
    progress_logger: Any | None = None,
    run_path: Path | None = None,
    message: str = "",
    section_text: str = "",
    question_rows: list[dict[str, Any]] | None = None,
    graph: Any | None = None,
) -> Any:
    if model is None:
        return _error("worker", "has no model", "pass worker_runner, or a model")
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import SystemMessage

    from agent_harness.worker_stream import stream_worker_messages

    class ParallelToolCalls(AgentMiddleware):
        """Workers may call several tools in one turn."""

        def wrap_model_call(self, request, handler):
            request.model_settings["parallel_tool_calls"] = True
            return handler(request)

        async def awrap_model_call(self, request, handler):
            request.model_settings["parallel_tool_calls"] = True
            return await handler(request)

        def wrap_tool_call(self, request, handler):
            from graph_building.progress import track_tool_call

            return track_tool_call(request, handler, run_path=run_path)

        async def awrap_tool_call(self, request, handler):
            from graph_building.progress import atrack_tool_call

            return await atrack_tool_call(request, handler, run_path=run_path)

    system = SystemMessage(content=system_prompt, id=KB_WORKER_SYSTEM_ID)
    agent = create_agent(
        model,
        tools,
        system_prompt=system,
        middleware=[ParallelToolCalls()],
    )
    task = message or _worker_task(
        section_id,
        questions,
        briefing,
        section_text=section_text,
        question_rows=question_rows,
        graph=graph,
    )
    if prompt_cache_isolated(model):
        enable_worker_tail_cache(assemble_cache_markers, prefix=[system])
    thread = stream_worker_messages(
        agent,
        [HumanMessage(content=task)],
        run_path=run_path,
        progress_logger=progress_logger,
        raise_if_stopped=raise_if_stopped,
        raise_if_checkpoint_stop=raise_if_checkpoint_stop,
    )
    output = getattr(thread[-1], "content", "") if thread else ""
    return output or "", list(thread)


def _reserve_worker_ids(run_path: Path, count: int) -> list[str] | str:
    if count < 1:
        return []
    return get_run_state(run_path).reserve_worker_ids(count)


def _apply_submission(
    run_path: Path,
    *,
    section_id: str,
    worker_id: str,
    submission: dict[str, Any],
    snapshot_version: int,
    cache_row: Any = None,
    graph: Any | None = None,
    ok: bool = True,
    error: str | None = None,
) -> ApplyOutcome:
    state = get_run_state(run_path)
    worker_result = WorkerResult.from_submission(
        worker_id=worker_id,
        section_id=section_id,
        snapshot_version=snapshot_version,
        submission=submission,
        cache_row=cache_row,
        ok=ok,
        error=error,
    )
    return apply_worker_result(state, worker_result, graph=graph)


def _store_submission(
    run_path: Path,
    *,
    section_id: str,
    worker_id: str,
    submission: dict[str, Any],
    snapshot_version: int = 0,
    cache_row: Any = None,
    graph: Any | None = None,
) -> ApplyOutcome:
    return _apply_submission(
        run_path,
        section_id=section_id,
        worker_id=worker_id,
        submission=submission,
        snapshot_version=snapshot_version,
        cache_row=cache_row,
        graph=graph,
    )


def _store_findings_only(
    run_path: Path,
    *,
    section_id: str,
    worker_id: str,
    findings: list[dict[str, Any]],
    snapshot_version: int = 0,
    graph: Any | None = None,
) -> ApplyOutcome | None:
    """Keep already-accepted findings after a worker crash. Leaves digest alone."""
    if not findings:
        return None
    return _apply_submission(
        run_path,
        section_id=section_id,
        worker_id=worker_id,
        submission={"findings": findings, "answers": [], "pointers": [], "digest": ""},
        snapshot_version=snapshot_version,
        graph=graph,
        ok=False,
        error="worker crashed",
    )


def _record_on_ledger(
    run_path: Path,
    section_id: str,
    submission: dict[str, Any],
    lookup: Lookup | None,
) -> str | None:
    entry = _ledger_entry(run_path, section_id)
    status = str(entry.get("status") or "") if entry else ""
    answered = {
        normalize_question(str(row.get("question") or ""))
        for row in _question_rows(entry)
        if str(row.get("answer") or "").strip()
    }
    rows: list[dict[str, Any]] = []
    for answer in submission["answers"]:
        if normalize_question(str(answer.get("question") or "")) in answered:
            continue
        if answer["answer"] == "not_found_here":
            rows.append({"question": answer["question"], "answer": "not_found_here"})
            continue
        ids = [str(fid) for fid in answer.get("finding_ids") or [] if str(fid)]
        rows.append(
            {
                "question": answer["question"],
                "answer": "found",
                "finding_ids": ids,
            }
        )
    if status != "in_progress":
        if rows or any(str(row.get("relation") or "") == "conflicts_with" for row in submission["findings"]):
            append_event(
                Path(run_path),
                {
                    "event": "ledger_record_skipped",
                    "section_id": section_id,
                    "status": status,
                },
            )
        return None
    if rows:
        message = record_answers(run_path, section_id, rows, lookup)
        if str(message).startswith("Error:"):
            return message
    for finding in submission["findings"]:
        if finding["relation"] != "conflicts_with":
            continue
        conflict = record_conflict(
            run_path,
            section_id,
            _clip_line(finding["statement"]),
            finding.get("target") or "",
            lookup,
        )
        if str(conflict).startswith("Error:"):
            return conflict
    return None


def _submission_from_result(result: dict[str, Any]) -> dict[str, Any]:
    findings = [row for row in (result.get("findings") or []) if isinstance(row, dict)]
    return {
        "answers": [row for row in (result.get("answers") or []) if isinstance(row, dict)],
        "findings": findings,
        "digest": str(result.get("digest") or ""),
        "pointers": [str(item) for item in (result.get("pointers") or [])],
    }


def _compact_finding(finding: dict[str, Any]) -> dict[str, Any]:
    row = {
        "id": finding["id"],
        "statement": finding["statement"],
        "relation": finding["relation"],
        "target": finding.get("target") or "",
    }
    if finding.get("overlap_flag"):
        row["overlap_flag"] = True
    return row


def _finding_with_overlap(
    finding: dict[str, Any],
    graph: Any | None,
    lookup: Lookup | None,
    section_id: str = "",
) -> dict[str, Any]:
    row = dict(finding)
    extra = overlap_payload(
        graph,
        str(row.get("statement") or ""),
        section_id=str(row.get("section_id") or section_id or ""),
        lookup=lookup,
    )
    if extra.get("existing_nodes"):
        row["existing_nodes"] = extra["existing_nodes"]
    if extra.get("merge_first"):
        row["merge_first"] = extra["merge_first"]
    return row


def _empty_worker_result(
    *,
    worker_id: str,
    section_id: str,
    snapshot_version: int,
    error: str,
    findings: list[dict[str, Any]] | tuple[Any, ...] = (),
) -> WorkerResult:
    return WorkerResult(
        worker_id=worker_id,
        section_id=section_id,
        snapshot_version=snapshot_version,
        findings=tuple(findings),
        ok=False,
        error=error,
    )


@dataclass(frozen=True)
class WorkerKind:
    """One builder-worker role. Section and audit share ``run_builder_worker``."""

    role: str


def _folded_headings(run_path: Path, section_id: str) -> list[dict[str, Any]]:
    try:
        entry = _ledger_entry(run_path, section_id)
    except Exception:
        return []
    return list((entry or {}).get("folded_headings") or [])


def _section_prepare(job: dict[str, Any]) -> dict[str, Any]:
    run_path = job["run_path"]
    section_id = job["section_id"]
    questions = job["questions"]
    lookup = job["lookup"]
    graph = job["graph"]
    snapshot = job.get("snapshot")
    if snapshot is None:
        snapshot = _snapshot_for_worker(run_path, graph)
    job["snapshot"] = snapshot
    job["snapshot_version"] = snapshot.version
    snap_graph = snapshot.graph if snapshot.graph is not None else graph
    holder: dict[str, Any] = {
        "context_sections": [
            str(item).strip() for item in (job.get("context_sections") or []) if str(item).strip()
        ],
        "context_findings": [
            str(row.get("id") or "").strip()
            for row in (job.get("context_findings") or [])
            if isinstance(row, Mapping) and str(row.get("id") or "").strip()
        ],
    }
    rows = job.get("question_rows") or [
        {"question": question, "node_ids": []} for question in questions
    ]
    briefing = build_briefing(
        section_id,
        run_path=run_path,
        lookup=lookup,
        snapshot=snapshot,
        full_related_node_briefings=bool(job.get("full_related_node_briefings")),
    )
    record = _record(lookup, section_id)
    section_text = record.text if record is not None else ""
    named = set(named_node_ids_from_questions(rows))
    context_texts: dict[str, str] = {}
    for sid in holder["context_sections"]:
        extra = _record(lookup, sid)
        context_texts[sid] = extra.text if extra is not None else ""
    earlier_block = format_earlier_findings_block(job.get("earlier_findings"))
    context_block = format_readonly_context_block(
        lookup=lookup,
        section_texts=context_texts,
        findings=job.get("context_findings"),
    )
    message = _worker_task(
        section_id,
        questions,
        briefing,
        section_text=section_text,
        question_rows=rows,
        graph=snap_graph,
        earlier_findings_block=earlier_block,
        context_block=context_block,
        folded_headings=_folded_headings(run_path, section_id),
    )
    tools = make_worker_tools(
        lookup=lookup,
        section_ids={section_id},
        questions=questions,
        holder=holder,
        graph=snap_graph,
        named_node_ids=named,
        finding_judge=job.get("finding_judge"),
        worker_id=job["worker_id"],
        section_id=section_id,
        context_section_ids=holder["context_sections"],
        known_section_ids=job.get("known_section_ids"),
        tool_contract_version=job.get("tool_contract_version"),
    )
    prompt = str(job.get("system_prompt") or "").strip() or WORKER_SYSTEM
    return {
        "message": message,
        "tools": tools,
        "system_prompt": prompt,
        "holder": holder,
        "graph": snap_graph,
        "briefing": briefing,
        "section_text": section_text,
        "questions": questions,
        "question_rows": rows,
        "section_id": section_id,
        "activity_section_id": section_id,
    }


def _section_success(
    job: dict[str, Any],
    holder: dict[str, Any],
    produced: Any,
    identity: dict[str, Any],
) -> WorkerResult:
    run_path = job["run_path"]
    worker_id = job["worker_id"]
    section_id = job["section_id"]
    snapshot_version = int(job.get("snapshot_version") or 0)
    submission = holder.get("submission")
    if submission is None and isinstance(produced, str) and produced.startswith("Error:"):
        record_worker_event(run_path, {"event": "failed", **identity, "error": produced[:500]})
        return _empty_worker_result(
            worker_id=worker_id,
            section_id=section_id,
            snapshot_version=snapshot_version,
            error=produced,
        )
    if submission is None:
        missing = _error(
            "finalize",
            "was not called",
            "one finalize call that answers every question",
        )
        record_worker_event(run_path, {"event": "failed", **identity, "error": missing[:500]})
        return _empty_worker_result(
            worker_id=worker_id,
            section_id=section_id,
            snapshot_version=snapshot_version,
            error=missing,
        )
    record_worker_event(run_path, {"event": "finished", **identity})
    return WorkerResult.from_submission(
        worker_id=worker_id,
        section_id=section_id,
        snapshot_version=snapshot_version,
        submission=submission,
        ok=True,
    )


def _section_crashed(job: dict[str, Any], holder: dict[str, Any], exc: BaseException) -> str:
    findings = [row for row in (holder.get("findings") or []) if isinstance(row, dict)]
    why = str(exc).strip() or type(exc).__name__
    section_id = job.get("section_id")
    return (
        f"Error: worker crashed on section {section_id}: {why}. "
        f"Kept {len(findings)} already-accepted finding(s). "
        "The section is still in_progress; ask_sections can re-ask it."
    )


SECTION_WORKER = WorkerKind(role="worker")


def run_builder_worker(
    *,
    kind: WorkerKind,
    job: dict[str, Any],
    run_path: Path,
    worker_id: str,
    lead_id: str,
    worker_runner: WorkerRunner | None,
    model: Any,
    checkpoint_index: int = 0,
    turn: int = 0,
    parent_call_id: str | None = None,
    inputs: dict[str, Any] | None = None,
    worker_error_policy: WorkerErrorPolicy | None = None,
) -> WorkerResult:
    """Run one builder worker. Section workers keep the pre-extraction bytes."""
    job = dict(job)
    job["run_path"] = run_path
    job["worker_id"] = worker_id
    job["lead_id"] = lead_id
    identity: dict[str, Any] = {
        "worker_id": worker_id,
        "parent_id": lead_id,
        "role": kind.role,
        "checkpoint_index": checkpoint_index,
        "turn": turn,
    }
    if kind.role == "worker":
        identity["section_id"] = job.get("section_id")
    elif str(job.get("rule_id") or "").strip():
        identity["rule_id"] = str(job.get("rule_id")).strip()
    parent_call = str(parent_call_id or "").strip()
    if parent_call:
        identity["parent_call_id"] = parent_call
    prepare = job.get("prepare") or (_section_prepare if kind.role == "worker" else None)
    if prepare is None:
        raise ValueError(f"worker kind {kind.role} has no prepare")
    thread_messages: list[Any] = []
    produced: Any = ""
    holder: dict[str, Any] = {}
    try:
        prepared = prepare(job)
        holder = prepared["holder"]
        message = prepared["message"]
        thread_messages = list(prepared.get("thread_messages") or [HumanMessage(content=message)])
        prompt = prepared["system_prompt"]
        tools = prepared["tools"]
        if stop_mode(run_path) == "immediate":
            record_worker_event(run_path, {"event": "stopped", **identity})
            return _empty_worker_result(
                worker_id=worker_id,
                section_id=str(job.get("section_id") or ""),
                snapshot_version=int(job.get("snapshot_version") or 0),
                error=_error("worker", "stopped by operator", "a finalize result"),
            )
        started = {"event": "started", **identity}
        if inputs is not None:
            started["inputs"] = inputs
        record_worker_event(run_path, started)
        activity = WorkerActivityLogger(
            run_path,
            worker_id=worker_id,
            parent_id=lead_id,
            role=kind.role,
            checkpoint_index=checkpoint_index,
            turn=turn,
            section_id=str(prepared.get("activity_section_id") or ""),
        )
        raise_if_stopped(run_path)
        rule_token = _AUDIT_RULE_ID.set(str(job.get("rule_id") or ""))
        try:
            with bound_agent(
                run_path,
                agent_id=worker_id,
                parent_id=lead_id,
                role=kind.role,
                checkpoint_index=checkpoint_index,
                turn=turn,
            ):
                if worker_runner is None:
                    produced, streamed = _default_runner(
                        model=model,
                        tools=tools,
                        system_prompt=prompt,
                        section_id=str(prepared.get("section_id") or ""),
                        questions=list(prepared.get("questions") or []),
                        briefing=str(prepared.get("briefing") or ""),
                        progress_logger=activity,
                        run_path=run_path,
                        message=message,
                        section_text=str(prepared.get("section_text") or ""),
                        question_rows=list(prepared.get("question_rows") or []),
                        graph=prepared.get("graph"),
                    )
                    if streamed:
                        thread_messages = streamed
                else:
                    produced = worker_runner(
                        briefing=str(prepared.get("briefing") or ""),
                        tools=tools,
                        questions=list(prepared.get("questions") or []),
                        section_id=str(prepared.get("section_id") or ""),
                        system_prompt=prompt,
                        run_path=run_path,
                        message=message,
                        section_text=str(prepared.get("section_text") or ""),
                        question_rows=list(prepared.get("question_rows") or []),
                    )
        finally:
            _AUDIT_RULE_ID.reset(rule_token)
    except RunStopped as exc:
        if thread_messages:
            save_worker_thread(run_path, worker_id, thread_messages)
        record_worker_event(run_path, {"event": "stopped", **identity, "error": str(exc)[:500]})
        return _empty_worker_result(
            worker_id=worker_id,
            section_id=str(job.get("section_id") or ""),
            snapshot_version=int(job.get("snapshot_version") or 0),
            error="Stopped by operator.",
        )
    except Exception as exc:
        _abort_if_policy(worker_error_policy, exc, run_path)
        if thread_messages:
            save_worker_thread(run_path, worker_id, thread_messages)
        findings = [row for row in (holder.get("findings") or []) if isinstance(row, dict)]
        if kind.role == "worker":
            error = _section_crashed(job, holder, exc)
        else:
            why = str(exc).strip() or type(exc).__name__
            error = (
                f"Error: worker crashed on rule {job.get('rule_id')}: {why}. "
                f"Kept {len(findings)} already-accepted finding(s)."
            )
        record_worker_event(run_path, {"event": "failed", **identity, "error": error[:500]})
        return WorkerResult(
            worker_id=worker_id,
            section_id=str(job.get("section_id") or ""),
            snapshot_version=int(job.get("snapshot_version") or 0),
            findings=tuple(findings),
            ok=False,
            error=error,
        )
    if thread_messages:
        save_worker_thread(run_path, worker_id, thread_messages)
    success = job.get("success") or (_section_success if kind.role == "worker" else None)
    if success is None:
        record_worker_event(run_path, {"event": "finished", **identity})
        return WorkerResult(
            worker_id=worker_id,
            section_id=str(job.get("section_id") or ""),
            snapshot_version=int(job.get("snapshot_version") or 0),
            ok=True,
        )
    return success(job, holder, produced, identity)


def _run_worker(
    *,
    run_path: Path,
    section_id: str,
    questions: list[str],
    worker_id: str,
    lead_id: str,
    lookup: Lookup,
    graph: Any | None,
    worker_runner: WorkerRunner | None,
    model: Any,
    system_prompt: str,
    checkpoint_index: int = 0,
    turn: int = 0,
    question_rows: list[dict[str, Any]] | None = None,
    finding_judge: FindingJudge | None = None,
    inputs: dict[str, Any] | None = None,
    parent_call_id: str | None = None,
    snapshot: Snapshot | None = None,
    earlier_findings: Sequence[Mapping[str, Any]] | None = None,
    context_sections: Sequence[str] | None = None,
    context_findings: Sequence[Mapping[str, Any]] | None = None,
    known_section_ids: Sequence[str] | None = None,
    full_related_node_briefings: bool = False,
    worker_error_policy: WorkerErrorPolicy | None = None,
    tool_contract_version: str | None = None,
) -> WorkerResult:
    return run_builder_worker(
        kind=SECTION_WORKER,
        job={
            "section_id": section_id,
            "questions": questions,
            "lookup": lookup,
            "graph": graph,
            "system_prompt": system_prompt,
            "question_rows": question_rows,
            "finding_judge": finding_judge,
            "snapshot": snapshot,
            "earlier_findings": earlier_findings,
            "context_sections": context_sections,
            "context_findings": context_findings,
            "known_section_ids": known_section_ids,
            "full_related_node_briefings": full_related_node_briefings,
            "tool_contract_version": tool_contract_version,
        },
        run_path=run_path,
        worker_id=worker_id,
        lead_id=lead_id,
        worker_runner=worker_runner,
        model=model,
        checkpoint_index=checkpoint_index,
        turn=turn,
        parent_call_id=parent_call_id,
        inputs=inputs,
        worker_error_policy=worker_error_policy,
    )



def _request_question_rows(value: Any) -> list[dict[str, Any]] | str:
    if value is None:
        return []
    parsed = _parse_list(value, "questions")
    if isinstance(parsed, str):
        return parsed
    rows: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            if item.get("context"):
                return _error(
                    "context",
                    "is free text",
                    "phrase the question as a question; pass extra context as "
                    "context_sections / context_findings ids on the request",
                )
            text = _clean(item.get("question") or item.get("text"))
            node_ids = _parse_node_ids(item.get("node_ids"))
            if isinstance(node_ids, str):
                return node_ids
        else:
            text = _clean(item)
            node_ids = []
        if not text:
            return _error("questions", "contains an empty question", "one or more questions")
        rows.append({"question": text, "node_ids": node_ids})
    return rows


def _parse_node_ids(value: Any) -> list[str] | str:
    if value is None or value == "":
        return []
    parsed = _parse_list(value, "node_ids")
    if isinstance(parsed, str):
        return parsed
    ids: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        text = str(item or "").strip()
        if not text:
            return _error("node_ids", "contains an empty id", "graph node ids named for this question")
        if text not in seen:
            seen.add(text)
            ids.append(text)
    return ids


def _prepared(
    section_id: str,
    questions: list[str],
    question_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rows = question_rows or [
        {"question": question, "node_ids": []} for question in questions
    ]
    return {"section_id": section_id, "questions": questions, "question_rows": rows}


def _check_named_nodes(graph: Any, rows: list[dict[str, Any]]) -> str | None:
    named = named_node_ids_from_questions(rows)
    if not named:
        return None
    missing = unknown_node_ids(graph, named)
    if not missing:
        return None
    shown = missing[0]
    return _error(
        f"node_ids {shown!r}",
        "is not a graph node",
        "node ids from the graph; the lead passes ids only",
    )


def _fill_node_ids_from_ledger(
    requested_rows: list[dict[str, Any]],
    ledger_rows: list[dict[str, Any]],
) -> None:
    """A repeat of a ledger question keeps the node ids it was first asked with."""
    prior = {
        normalize_question(str(row.get("question") or "")): [
            str(item).strip()
            for item in (row.get("node_ids") or [])
            if str(item).strip()
        ]
        for row in ledger_rows
        if isinstance(row, dict)
    }
    for row in requested_rows:
        if row.get("node_ids"):
            continue
        nodes = prior.get(normalize_question(str(row.get("question") or "")))
        if nodes:
            row["node_ids"] = list(nodes)


def _ledger_question_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        question = _clean(row.get("question"))
        if not question:
            continue
        nodes = [
            str(item).strip()
            for item in (row.get("node_ids") or [])
            if str(item).strip()
        ]
        out.append({"question": question, "node_ids": nodes})
    return out


def _attach_question_node_ids(run_path: Path, classified: Mapping[str, Any]) -> None:
    """Keep named nodes on ledger questions so a later omitted re-ask still has them."""
    mapping: dict[str, list[str]] = {}
    for row in classified.get("worker_rows") or classified.get("request_question_rows") or []:
        if not isinstance(row, Mapping):
            continue
        question = _clean(row.get("question"))
        nodes = [
            str(item).strip()
            for item in (row.get("node_ids") or [])
            if str(item).strip()
        ]
        if question and nodes:
            mapping[normalize_question(question)] = nodes
    if not mapping:
        return

    def mutate(payload: dict[str, Any]) -> None:
        sections = payload.get("sections")
        if not isinstance(sections, dict):
            return
        entry = sections.get(classified["section_id"])
        if not isinstance(entry, dict):
            return
        for qrow in entry.get("questions") or []:
            if not isinstance(qrow, dict):
                continue
            nodes = mapping.get(normalize_question(qrow.get("question")))
            if not nodes:
                continue
            existing = [
                str(item).strip()
                for item in (qrow.get("node_ids") or [])
                if str(item).strip()
            ]
            for node in nodes:
                if node not in existing:
                    existing.append(node)
            qrow["node_ids"] = existing

    mutate_store(run_path, LEDGER_STORE, mutate, label="question-nodes")


def _known_section_ids(lookup: Lookup | None, run_path: Path | None = None) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            ids.append(text)

    attached = getattr(lookup, "section_ids", None) if lookup is not None else None
    if isinstance(attached, (list, tuple, set)):
        for item in attached:
            add(item)
    if lookup is not None:
        for cell in getattr(lookup, "__closure__", None) or ():
            value = getattr(cell, "cell_contents", None)
            if isinstance(value, dict):
                for key in value:
                    add(key)
    if run_path is not None:
        try:
            payload = load_ledger(run_path)
        except Exception:
            payload = None
        sections = payload.get("sections") if isinstance(payload, dict) else None
        if isinstance(sections, dict):
            for key in sections:
                add(key)
    return ids


def _known_finding_ids(run_path: Path) -> list[str]:
    try:
        payload = _read_findings(run_path)
    except FindingsError:
        return []
    findings = payload.get("findings")
    if not isinstance(findings, dict):
        return []
    return [str(fid) for fid in findings if str(fid).strip()]


def _parse_id_list(value: Any, field: str) -> list[str] | str:
    if value is None or value == "":
        return []
    parsed = _parse_list(value, field)
    if isinstance(parsed, str):
        return parsed
    ids: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        text = str(item or "").strip()
        if not text:
            return _error(field, "contains an empty id", f"{field} ids")
        if text not in seen:
            seen.add(text)
            ids.append(text)
    return ids


def _request_context(
    request: Mapping[str, Any],
    *,
    lookup: Lookup | None,
    run_path: Path,
) -> dict[str, Any] | str:
    if request.get("context") not in (None, "", [], {}):
        return _error(
            "context",
            "is free text",
            "phrase the question as a question; pass extra context as "
            "context_sections / context_findings ids",
        )
    sections = _parse_id_list(request.get("context_sections"), "context_sections")
    if isinstance(sections, str):
        return sections
    findings = _parse_id_list(request.get("context_findings"), "context_findings")
    if isinstance(findings, str):
        return findings
    known_sections = _known_section_ids(lookup, run_path)
    for sid in sections:
        if _record(lookup, sid) is None:
            shown = ", ".join(known_sections) if known_sections else "(none)"
            return _error(
                "context_sections",
                f"{sid!r} is not a known section id",
                shown,
            )
    known_findings = _known_finding_ids(run_path)
    known_set = set(known_findings)
    for fid in findings:
        if fid not in known_set:
            shown = ", ".join(known_findings) if known_findings else "(none)"
            return _error(
                "context_findings",
                f"{fid!r} is not a known finding id",
                shown,
            )
    finding_rows: list[dict[str, Any]] = []
    if findings:
        try:
            payload = _read_findings(run_path)
        except FindingsError:
            payload = {"findings": {}}
        stored = payload.get("findings") if isinstance(payload.get("findings"), dict) else {}
        for fid in findings:
            row = stored.get(fid)
            if isinstance(row, Mapping):
                finding_rows.append(dict(row))
    return {
        "context_sections": sections,
        "context_findings": findings,
        "context_finding_rows": finding_rows,
    }


def _earlier_findings_for_section(run_path: Path, section_id: str) -> list[dict[str, Any]]:
    entry = _ledger_entry(run_path, section_id)
    try:
        payload = _read_findings(run_path)
    except FindingsError:
        payload = {"findings": {}}
    stored = payload.get("findings") if isinstance(payload.get("findings"), dict) else {}
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for qrow in _question_rows(entry):
        question = _clean(qrow.get("question"))
        if not question or not str(qrow.get("answer") or "").strip():
            continue
        findings: list[dict[str, Any]] = []
        for fid in qrow.get("finding_ids") or []:
            text = str(fid or "").strip()
            if not text:
                continue
            seen_ids.add(text)
            row = stored.get(text)
            if isinstance(row, Mapping):
                findings.append(dict(row))
        rows.append({"question": question, "findings": findings})
    extra: list[dict[str, Any]] = []
    for fid, row in stored.items():
        if not isinstance(row, Mapping):
            continue
        if str(row.get("section_id") or "") != section_id:
            continue
        if str(fid) in seen_ids:
            continue
        extra.append(dict(row))
    if extra:
        rows.append({"question": "(earlier findings)", "findings": extra})
    return rows


def _stored_section_result(
    run_path: Path,
    section_id: str,
    questions: Sequence[str],
    *,
    note: str = "",
    graph: Any | None = None,
    lookup: Lookup | None = None,
) -> dict[str, Any]:
    try:
        payload = _read_findings(run_path)
    except FindingsError:
        payload = {"findings": {}, "sections": {}}
    slot = payload.get("sections", {}).get(section_id) if isinstance(payload.get("sections"), dict) else None
    if not isinstance(slot, dict):
        slot = {}
    stored = payload.get("findings") if isinstance(payload.get("findings"), dict) else {}
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fid in slot.get("finding_ids") or []:
        text = str(fid or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        row = stored.get(text)
        if isinstance(row, dict) and "statement" in row:
            findings.append(
                _finding_with_overlap(_compact_finding(row), graph, lookup, section_id)
            )
    wanted = {normalize_question(question) for question in questions if _clean(question)}
    answers: list[dict[str, Any]] = []
    for qrow in _question_rows(_ledger_entry(run_path, section_id)):
        question = _clean(qrow.get("question"))
        if wanted and normalize_question(question) not in wanted:
            continue
        if not str(qrow.get("answer") or "").strip():
            continue
        answers.append(
            {
                "question": question,
                "answer": str(qrow.get("answer") or ""),
                "finding_ids": [str(fid) for fid in (qrow.get("finding_ids") or []) if str(fid)],
            }
        )
    result: dict[str, Any] = {
        "section_id": section_id,
        "ok": True,
        "answers": answers,
        "findings": findings,
        "pointers": [str(item) for item in (slot.get("pointers") or []) if str(item)],
        "digest": str(slot.get("digest") or ""),
    }
    if note:
        result["note"] = note
    return result


def _closed_ledger_ids(run_path: Path) -> set[str]:
    try:
        payload = load_ledger(run_path)
    except Exception:
        return set()
    sections = payload.get("sections") if isinstance(payload, dict) else None
    if not isinstance(sections, dict):
        return set()
    closed: set[str] = set()
    for sid, entry in sections.items():
        if isinstance(entry, dict) and str(entry.get("status") or "") in {"done", "failed"}:
            closed.add(str(sid))
    return closed


def _open_section_tokens_for_results(run_path: Path, results: Sequence[Any]) -> int:
    closed = _closed_ledger_ids(run_path)
    open_rows = [
        row
        for row in results
        if isinstance(row, dict) and str(row.get("section_id") or "") not in closed
    ]
    if not open_rows:
        return 0
    return max(0, len(json.dumps(open_rows, ensure_ascii=False)) // 4)


def _classify_section(
    run_path: Path,
    request: dict[str, Any],
    graph: Any | None,
    lookup: Lookup | None,
) -> dict[str, Any] | str:
    section_id = str(request.get("section_id") or "").strip()
    if not section_id:
        return _error(
            "section_id",
            "is empty",
            "a section id from list_sections or find_sections",
        )
    requested_rows = _request_question_rows(request.get("questions"))
    if isinstance(requested_rows, str):
        return requested_rows
    context = _request_context(request, lookup=lookup, run_path=run_path)
    if isinstance(context, str):
        return context
    omitted = not requested_rows
    reason = str(request.get("reason") or "").strip()
    entry = _ledger_entry(run_path, section_id)
    status = str(entry.get("status") or "pending") if entry else "pending"
    rows = _question_rows(entry)
    known = {normalize_question(str(row.get("question") or "")) for row in rows}
    open_questions = [
        _clean(row.get("question"))
        for row in rows
        if _clean(row.get("question")) and not str(row.get("answer") or "").strip()
    ]
    if not rows and omitted:
        requested_rows = [{"question": DEFAULT_QUESTION, "node_ids": []}]
    elif status == "failed" and omitted:
        requested_rows = _ledger_question_rows(rows)
    elif status == "in_progress" and omitted and open_questions:
        requested_rows = [{"question": question, "node_ids": []} for question in open_questions]
    if isinstance(requested_rows, list):
        _fill_node_ids_from_ledger(requested_rows, rows)
    named_error = _check_named_nodes(graph, requested_rows)
    if named_error:
        return named_error
    requested = [row["question"] for row in requested_rows]
    classified: dict[str, Any] = {
        "section_id": section_id,
        "worker_questions": requested,
        "worker_rows": requested_rows,
        "all_questions": requested,
        "request_question_rows": requested_rows,
        "start": False,
        "revisit": False,
        "reopen": False,
        "follow_up": False,
        "finish_ready": False,
        "reason": reason,
        "visit_kind": "continue",
        "note": "",
        "ledger_questions": [
            question for question in requested if normalize_question(question) not in known
        ],
        **context,
    }

    if status == "done":
        if omitted:
            if not reason:
                return _error(
                    "reason",
                    "is empty",
                    "a done section needs a reason and at least one new question",
                )
            return _error(
                "questions",
                "is empty",
                "at least one new question, plus a reason, to revisit a done section",
            )
        if classified["ledger_questions"]:
            if not reason:
                return _error(
                    "reason",
                    "is empty",
                    "a done section needs a reason and at least one new question",
                )
            classified["revisit"] = True
            classified["visit_kind"] = "revisit"
            return classified
        classified["worker_questions"] = []
        classified["worker_rows"] = []
        classified["visit_kind"] = "done_repeat"
        return classified

    if status == "failed":
        classified["reopen"] = True
        classified["visit_kind"] = "reopen"
        classified["ledger_questions"] = [
            question for question in requested if normalize_question(question) not in known
        ]
        return classified

    if status == "in_progress":
        if omitted:
            if not open_questions:
                classified["visit_kind"] = "finish_ready"
                classified["note"] = FINISH_READY_NOTE
                classified["worker_questions"] = []
                classified["worker_rows"] = []
                classified["ledger_questions"] = []
                classified["finish_ready"] = True
                classified["all_questions"] = [
                    _clean(row.get("question"))
                    for row in rows
                    if _clean(row.get("question"))
                ]
                return classified
            classified["visit_kind"] = "continue"
            classified["ledger_questions"] = []
            return classified
        if classified["ledger_questions"]:
            classified["follow_up"] = True
            classified["visit_kind"] = "follow_up"
        else:
            classified["visit_kind"] = "continue"
        return classified

    if not rows:
        questions = requested or [DEFAULT_QUESTION]
        question_rows = requested_rows or [{"question": questions[0], "node_ids": []}]
        if len(requested or questions) != 1:
            return _error(
                "questions",
                f"has {len(requested or questions)} questions on a first visit",
                "exactly one broad question, or omit questions to use the default",
            )
        classified["worker_questions"] = requested or questions
        classified["worker_rows"] = requested_rows or question_rows
        classified["all_questions"] = requested or questions
        classified["request_question_rows"] = requested_rows or question_rows
        classified["ledger_questions"] = requested or questions
        classified["start"] = True
        classified["visit_kind"] = "first_visit"
        return classified

    if omitted:
        return _error("questions", "is empty", "at least one new question")
    if classified["ledger_questions"]:
        classified["start"] = True
    return classified


def _commit_section(
    run_path: Path,
    classified: dict[str, Any],
    lookup: Lookup | None,
    lead_id: str,
) -> str | None:
    section_id = classified["section_id"]
    ledger_questions = classified.get("ledger_questions") or []
    if classified.get("revisit"):
        message = revisit_section(
            run_path,
            section_id,
            classified.get("reason") or "",
            ledger_questions,
            lookup,
            lead_id,
        )
        if str(message).startswith("Error:"):
            return message
    elif classified.get("reopen"):
        message = reopen_failed_section(run_path, section_id, ledger_questions, lookup)
        if str(message).startswith("Error:"):
            return message
    elif classified.get("follow_up"):
        message = append_questions(run_path, section_id, ledger_questions, lookup)
        if str(message).startswith("Error:"):
            return message
    elif classified.get("start"):
        message = start_section(run_path, section_id, ledger_questions, lookup)
        if str(message).startswith("Error:"):
            entry = _ledger_entry(run_path, section_id)
            if entry and str(entry.get("status") or "") == "in_progress":
                _attach_question_node_ids(run_path, classified)
                return None
            return message
    _attach_question_node_ids(run_path, classified)
    return None


def _answer_dicts(result: WorkerResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in result.ledger_answers:
        if isinstance(item, Mapping):
            ids = item.get("finding_ids") or item.get("findings") or []
            rows.append(
                {
                    "question": str(item.get("question") or ""),
                    "answer": str(item.get("answer") or ""),
                    "finding_ids": [str(fid) for fid in ids if str(fid)],
                }
            )
    return rows


def _finding_dicts(result: WorkerResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in result.findings:
        if isinstance(item, Mapping):
            row = dict(item)
            if "statement" in row and "id" in row:
                rows.append(_compact_finding(row) if "relation" in row else row)
            else:
                rows.append(row)
        else:
            rows.append(
                {
                    "id": str(getattr(item, "id", "") or ""),
                    "statement": str(getattr(item, "statement", "") or ""),
                    "relation": str(getattr(item, "relation", "") or ""),
                    "target": str(getattr(item, "target", "") or ""),
                }
            )
    return rows


def _public_from_worker_result(
    result: WorkerResult,
    *,
    note: str = "",
    graph: Any | None = None,
    lookup: Lookup | None = None,
) -> dict[str, Any]:
    findings = [
        _finding_with_overlap(row, graph, lookup, result.section_id)
        for row in _finding_dicts(result)
    ]
    payload: dict[str, Any] = {
        "section_id": result.section_id,
        "ok": result.ok,
        "answers": _answer_dicts(result),
        "findings": findings,
        "pointers": list(result.pointers),
        "digest": result.digest,
    }
    if result.error:
        payload["error"] = result.error
    if note:
        payload["note"] = note
    if not result.ok and result.findings:
        payload["crashed"] = True
    return payload


def _apply_finished_worker(
    run_path: Path,
    result: WorkerResult,
    *,
    graph: Any | None,
    question_rows: list[dict[str, Any]] | None = None,
    note: str = "",
    lookup: Lookup | None = None,
) -> dict[str, Any]:
    del question_rows
    applied = apply_worker_result(get_run_state(run_path), result, graph=graph)
    public = _public_from_worker_result(result, note=note, graph=graph, lookup=lookup)
    if applied.dropped:
        public["dropped"] = applied.dropped
        public["partial"] = applied.partial
    if applied.note:
        public["note"] = (
            f"{public['note']} {applied.note}".strip()
            if public.get("note")
            else applied.note
        )
    if applied.merged_ids:
        for finding in public.get("findings") or []:
            if not isinstance(finding, dict):
                continue
            fid = str(finding.get("id") or "")
            if fid in applied.merged_ids:
                finding["id"] = applied.merged_ids[fid]
    if not applied.ok and result.ok:
        public["ok"] = False
        public["error"] = applied.note or "Error: worker result could not be applied."
        public["partial"] = applied.partial
    elif applied.partial:
        public["ok"] = True
        public["partial"] = True
    return public


def ask_sections(
    run_path: Path,
    requests: Any,
    *,
    lookup: Lookup,
    graph: Any | None = None,
    worker_runner: WorkerRunner | None = None,
    model: Any = None,
    max_parallel_workers: int = DEFAULT_MAX_PARALLEL,
    max_ask_sections: int = DEFAULT_MAX_ASK_SECTIONS,
    lead_id: str | None = None,
    system_prompt: str = "",
    finding_judge: FindingJudge | None = None,
    full_related_node_briefings: bool = False,
    worker_error_policy: WorkerErrorPolicy | None = None,
    worker_pool: WorkerPool | None = None,
    tool_contract_version: str | None = None,
) -> str:
    """Dispatch sections to short-lived workers and return compact findings.

    A covered section starts a fresh worker that also receives earlier findings
    in a labelled block. Extra context is ids only. The return has id, statement,
    relation, target, pointers, and digests. Cite those finding ids in findings
    on graph writes.
    """
    parsed = _parse_requests(requests)
    if isinstance(parsed, str):
        return parsed
    seen: set[str] = set()
    for request in parsed:
        section_id = str(request.get("section_id") or "").strip()
        if section_id in seen:
            return _error(
                f"section_id {section_id!r}",
                "is repeated in this call",
                "each section once per call",
            )
        if section_id:
            seen.add(section_id)
    cap = ask_sections_limit({"max_ask_sections": max_ask_sections})
    lead = _lead_id(lead_id)
    classified_rows: list[dict[str, Any] | str] = []
    worker_needed = 0
    for request in parsed:
        classified = _classify_section(run_path, request, graph, lookup)
        classified_rows.append(classified)
        if isinstance(classified, dict) and classified.get("worker_questions"):
            worker_needed += 1
    if worker_needed > cap:
        return _error(
            "requests",
            f"has {worker_needed} sections that need a worker; this call may start at most {cap} workers",
            "choose the most relevant sections for this turn and ask for the rest later",
        )
    ordered: list[dict[str, Any] | None] = [None] * len(parsed)
    jobs: list[tuple[int, dict[str, Any]]] = []
    for index, classified in enumerate(classified_rows):
        section_id = str(parsed[index].get("section_id") or "").strip()
        if isinstance(classified, str):
            ordered[index] = {"section_id": section_id, "ok": False, "error": classified}
            continue
        if classified.get("worker_questions"):
            holder = get_run_state(run_path).section_in_flight(classified["section_id"])
            if holder:
                ordered[index] = {
                    "section_id": classified["section_id"],
                    "ok": False,
                    "error": (
                        f"Error: section_id {classified['section_id']!r}: is already in "
                        f"flight with {holder}. Allowed: wait for that worker, or ask a "
                        "different section."
                    ),
                }
                continue
        committed = _commit_section(run_path, classified, lookup, lead)
        if committed:
            ordered[index] = {"section_id": section_id, "ok": False, "error": committed}
            continue
        if classified.get("worker_questions"):
            prepared = _prepared(
                classified["section_id"],
                classified["worker_questions"],
                classified.get("worker_rows"),
            )
            prepared["note"] = classified.get("note") or ""
            prepared["inputs"] = worker_inputs_payload(
                lookup=lookup,
                graph=graph,
                section_id=classified["section_id"],
                visit_kind=str(classified.get("visit_kind") or "continue"),
                revisit_reason=str(classified.get("reason") or ""),
                question_rows=prepared.get("question_rows") or [],
            )
            prepared["earlier_findings"] = _earlier_findings_for_section(
                run_path, classified["section_id"]
            )
            prepared["context_sections"] = list(classified.get("context_sections") or [])
            prepared["context_findings"] = list(classified.get("context_finding_rows") or [])
            prepared["known_section_ids"] = _known_section_ids(lookup, run_path)
            jobs.append((index, prepared))
        else:
            ordered[index] = _stored_section_result(
                run_path,
                classified["section_id"],
                classified.get("all_questions") or [],
                note=str(classified.get("note") or ""),
                graph=graph,
                lookup=lookup,
            )
    checkpoint, turn = 0, 0
    if jobs:
        checkpoint, turn = dispatch_turn(run_path)
        reserved = _reserve_worker_ids(run_path, len(jobs))
        if isinstance(reserved, str):
            for index, prepared in jobs:
                ordered[index] = {
                    "section_id": prepared["section_id"],
                    "ok": False,
                    "error": reserved,
                }
            jobs = []
        else:
            parent_call = _parent_call_id()
            for worker_id, (index, prepared) in zip(reserved, jobs):
                prepared["worker_id"] = worker_id
                prepared["checkpoint_index"] = checkpoint
                prepared["turn"] = turn
                if parent_call:
                    prepared["parent_call_id"] = parent_call
                queued = {
                    "event": "queued",
                    "worker_id": worker_id,
                    "parent_id": lead,
                    "role": "worker",
                    "checkpoint_index": checkpoint,
                    "turn": turn,
                    "section_id": prepared["section_id"],
                }
                if parent_call:
                    queued["parent_call_id"] = parent_call
                record_worker_event(run_path, queued)
                attach_visit_workers(
                    run_path,
                    prepared["section_id"],
                    [worker_id],
                    call_id=parent_call or "",
                )
            state = get_run_state(run_path)
            snapshot = _snapshot_for_worker(run_path, graph)
            for index, prepared in jobs:
                prepared["snapshot"] = snapshot
                state.mark_section(prepared["section_id"], prepared["worker_id"])
    workers = parallel_workers({"max_parallel_workers": max_parallel_workers})
    if jobs and stop_mode(run_path) == "immediate":
        for index, prepared in jobs:
            stopped = {
                "event": "stopped",
                "worker_id": prepared.get("worker_id"),
                "parent_id": lead,
                "role": "worker",
                "checkpoint_index": prepared.get("checkpoint_index"),
                "turn": prepared.get("turn"),
                "section_id": prepared["section_id"],
            }
            parent_call = str(prepared.get("parent_call_id") or "") or _parent_call_id()
            if parent_call:
                stopped["parent_call_id"] = parent_call
            record_worker_event(run_path, stopped)
            ordered[index] = {
                "section_id": prepared["section_id"],
                "ok": False,
                "error": "Stopped by operator.",
            }
        jobs = []
    if jobs:
        pool_cap = max(1, min(workers, len(jobs)))

        def run_job(item: tuple[int, dict[str, Any]]) -> tuple[int, WorkerResult]:
            index, prepared = item
            try:
                result = _run_worker(
                    run_path=run_path,
                    section_id=prepared["section_id"],
                    questions=prepared["questions"],
                    worker_id=prepared["worker_id"],
                    lead_id=lead,
                    lookup=lookup,
                    graph=graph,
                    worker_runner=worker_runner,
                    model=model,
                    system_prompt=system_prompt,
                    checkpoint_index=int(prepared.get("checkpoint_index") or 0),
                    turn=int(prepared.get("turn") or 0),
                    question_rows=prepared.get("question_rows"),
                    finding_judge=finding_judge,
                    inputs=prepared.get("inputs"),
                    parent_call_id=str(prepared.get("parent_call_id") or "") or None,
                    snapshot=prepared.get("snapshot"),
                    earlier_findings=prepared.get("earlier_findings"),
                    context_sections=prepared.get("context_sections"),
                    context_findings=prepared.get("context_findings"),
                    known_section_ids=prepared.get("known_section_ids"),
                    full_related_node_briefings=full_related_node_briefings,
                    worker_error_policy=worker_error_policy,
                    tool_contract_version=tool_contract_version,
                )
            except Exception as exc:
                _abort_if_policy(worker_error_policy, exc, run_path)
                why = str(exc).strip() or type(exc).__name__
                result = _empty_worker_result(
                    worker_id=str(prepared.get("worker_id") or ""),
                    section_id=str(prepared.get("section_id") or ""),
                    snapshot_version=int(getattr(prepared.get("snapshot"), "version", 0) or 0),
                    error=(
                        f"Error: worker crashed on section {prepared.get('section_id')}: {why}. "
                        "The section is still in_progress; ask_sections can re-ask it."
                    ),
                )
            return index, result

        if worker_pool is not None:
            futures = {worker_pool.submit(run_job, item): item for item in jobs}
            outstanding = set(futures)
            while outstanding:
                if stop_mode(run_path) == "immediate":
                    worker_pool.interrupt()
                done, outstanding = wait(
                    outstanding,
                    timeout=0.25,
                    return_when=FIRST_COMPLETED,
                )
                for fut in done:
                    prepared = futures[fut][1]
                    try:
                        index, result = fut.result()
                    except WorkerPoolStopped:
                        index = futures[fut][0]
                        ordered[index] = {
                            "section_id": prepared["section_id"],
                            "ok": False,
                            "error": "Stopped by operator.",
                        }
                        get_run_state(run_path).release_section(
                            prepared["section_id"],
                            str(prepared.get("worker_id") or ""),
                        )
                        continue
                    except Exception as exc:
                        _abort_if_policy(worker_error_policy, exc, run_path)
                        why = str(exc).strip() or type(exc).__name__
                        index = futures[fut][0]
                        result = _empty_worker_result(
                            worker_id=str(prepared.get("worker_id") or ""),
                            section_id=str(prepared.get("section_id") or ""),
                            snapshot_version=int(
                                getattr(prepared.get("snapshot"), "version", 0) or 0
                            ),
                            error=(
                                f"Error: worker crashed on section "
                                f"{prepared.get('section_id')}: {why}. "
                                "The section is still in_progress; ask_sections can re-ask it."
                            ),
                        )
                    ordered[index] = _apply_finished_worker(
                        run_path,
                        result,
                        graph=graph,
                        question_rows=prepared.get("question_rows"),
                        note=str(prepared.get("note") or ""),
                        lookup=lookup,
                    )
                    get_run_state(run_path).release_section(
                        prepared["section_id"],
                        str(prepared.get("worker_id") or ""),
                    )
        else:
            with ThreadPoolExecutor(max_workers=pool_cap) as pool:
                futures = {pool.submit(run_job, item): item for item in jobs}
                outstanding = set(futures)
                while outstanding:
                    if stop_mode(run_path) == "immediate":
                        for fut in outstanding:
                            fut.cancel()
                        break
                    done, outstanding = wait(
                        outstanding,
                        timeout=0.25,
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done:
                        if fut.cancelled():
                            continue
                        prepared = futures[fut][1]
                        try:
                            index, result = fut.result()
                        except Exception as exc:
                            _abort_if_policy(worker_error_policy, exc, run_path)
                            why = str(exc).strip() or type(exc).__name__
                            index = futures[fut][0]
                            result = _empty_worker_result(
                                worker_id=str(prepared.get("worker_id") or ""),
                                section_id=str(prepared.get("section_id") or ""),
                                snapshot_version=int(
                                    getattr(prepared.get("snapshot"), "version", 0) or 0
                                ),
                                error=(
                                    f"Error: worker crashed on section "
                                    f"{prepared.get('section_id')}: {why}. "
                                    "The section is still in_progress; ask_sections can re-ask it."
                                ),
                            )
                        ordered[index] = _apply_finished_worker(
                            run_path,
                            result,
                            graph=graph,
                            question_rows=prepared.get("question_rows"),
                            note=str(prepared.get("note") or ""),
                            lookup=lookup,
                        )
                        get_run_state(run_path).release_section(
                            prepared["section_id"],
                            str(prepared.get("worker_id") or ""),
                        )
        if stop_mode(run_path) == "immediate":
            for index, prepared in jobs:
                if ordered[index] is None:
                    ordered[index] = {
                        "section_id": prepared["section_id"],
                        "ok": False,
                        "error": "Stopped by operator.",
                    }
                get_run_state(run_path).release_section(
                    prepared["section_id"],
                    str(prepared.get("worker_id") or ""),
                )
    for index, prepared in jobs:
        get_run_state(run_path).release_section(
            prepared["section_id"],
            str(prepared.get("worker_id") or ""),
        )
    results = [row if row is not None else {"ok": False, "error": _error("worker", "did not return", "a result")} for row in ordered]
    payload = {
        "results": results,
        "open_section_results_tokens": _open_section_tokens_for_results(run_path, results),
    }
    return commit_point(run_path, json.dumps(payload, ensure_ascii=False))


def _parse_requests(requests: Any) -> list[dict[str, Any]] | str:
    if isinstance(requests, str):
        text = requests.strip()
        if not text:
            return _error("requests", "is empty", "one or more objects with section_id")
        try:
            requests = json.loads(text)
        except json.JSONDecodeError:
            return _error("requests", "is not valid JSON", "a list of objects with section_id")
    if isinstance(requests, dict):
        requests = [requests]
    if not isinstance(requests, list):
        return _error("requests", f"got {type(requests).__name__}", "a list of objects with section_id")
    if not requests:
        return _error("requests", "is empty", "one or more objects with section_id")
    rows: list[dict[str, Any]] = []
    for item in requests:
        if not isinstance(item, dict):
            return _error("requests", "each request must be an object", "section_id, questions, and optional reason")
        rows.append(item)
    return rows


def _section_digest(run_path: Path, section_id: str) -> str:
    try:
        payload = _read_findings(run_path)
    except FindingsError:
        return ""
    slot = payload.get("sections", {}).get(section_id)
    if not isinstance(slot, dict):
        return ""
    return str(slot.get("digest") or "")


def _undecided_rows(run_path: Path, section_id: str) -> list[dict[str, Any]] | str:
    try:
        payload = _read_findings(run_path)
    except FindingsError as exc:
        return str(exc)
    pending: list[dict[str, Any]] = []
    for row in payload.get("findings", {}).values():
        if not isinstance(row, dict):
            continue
        if str(row.get("section_id") or "") != section_id:
            continue
        if not str(row.get("decision") or "").strip():
            pending.append(row)
    return pending


def _undecided(run_path: Path, section_id: str) -> list[str] | str:
    pending = _undecided_rows(run_path, section_id)
    if isinstance(pending, str):
        return pending
    return [str(row.get("id") or "") for row in pending]


def _reject_undecided(
    run_path: Path,
    section_id: str,
    note: str,
    *,
    lead_id: str | None = None,
    skip_ids: set[str] | None = None,
) -> list[str] | str:
    root = Path(run_path)
    rejected: list[dict[str, Any]] = []
    try:
        state = get_run_state(root)
        with state.write("reject_undecided") as tx:
            payload = tx._mutable(FINDINGS_STORE)
            findings = payload.setdefault("findings", {})
            if not isinstance(findings, dict):
                findings = {}
                payload["findings"] = findings
            for fid, row in list(findings.items()):
                if not isinstance(row, (dict, Mapping)):
                    continue
                current = dict(thaw(row))
                if str(current.get("section_id") or "") != section_id:
                    continue
                if str(current.get("decision") or "").strip():
                    continue
                if skip_ids and str(current.get("id") or fid) in skip_ids:
                    continue
                current["decision"] = "rejected"
                current["decision_target"] = ""
                current["decision_reason"] = note
                findings[fid] = current
                rejected.append(dict(current))
            if not rejected:
                tx.discard_draft(FINDINGS_STORE)
    except FindingsError as exc:
        return str(exc)
    decider = _lead_id(lead_id)
    agent = current_agent()
    role = agent.role if agent is not None and agent.role else "lead"
    ids: list[str] = []
    for row in rejected:
        finding_id = str(row.get("id") or "").strip()
        if finding_id:
            ids.append(finding_id)
        hint = str(row.get("relation") or "")
        if not hint:
            continue
        log_relation_decision(
            root,
            hint_agent_id=str(row.get("worker_id") or "").strip() or "worker",
            decision_agent_id=decider,
            hint=hint,
            decision="rejected",
            hint_target=str(row.get("target") or "") or None,
            decision_target=None,
            section_id=section_id or None,
            finding_id=finding_id,
            role=role,
        )
    return ids


def _rejected_findings_suffix(ids: list[str]) -> str:
    cleaned = [str(item).strip() for item in ids if str(item).strip()]
    if not cleaned:
        return ""
    word = "finding" if len(cleaned) == 1 else "findings"
    return f" Rejected {len(cleaned)} undecided {word}: {', '.join(cleaned)}."


def _node_ids_from_decisions(run_path: Path, section_id: str) -> list[str] | str:
    try:
        payload = _read_findings(run_path)
    except FindingsError as exc:
        return str(exc)
    ids: list[str] = []
    seen: set[str] = set()
    for row in payload.get("findings", {}).values():
        if not isinstance(row, dict):
            continue
        if str(row.get("section_id") or "") != section_id:
            continue
        target = str(row.get("decision_target") or "").strip()
        if not target or target in seen:
            continue
        seen.add(target)
        ids.append(target)
    return ids


def _rules_missing_results_in(graph: Any, node_ids: Any, section_id: str) -> list[str]:
    if graph is None or not hasattr(graph, "G"):
        return []
    wanted = {str(item).strip() for item in (node_ids or []) if str(item).strip()}
    lines: list[str] = []
    for name, data in graph.G.nodes(data=True):
        if str(data.get("type") or "") != "Rule":
            continue
        sources = [str(item) for item in (data.get("sources") or [])]
        from_section = section_id in sources
        if name not in wanted and not from_section:
            continue
        has_results_in = any(
            str((graph.G.get_edge_data(name, succ) or {}).get("relationship") or "") == "results_in"
            for succ in graph.G.successors(name)
        )
        if not has_results_in:
            lines.append(f"Rule {name} has no results_in edge; add one or remove the rule.")
    return lines


def finish_section(
    run_path: Path,
    section_id: str,
    node_ids: Any = None,
    digest: str = "",
    lookup: Lookup | None = None,
    reject_rest: bool = False,
    lead_id: str | None = None,
    graph: Any = None,
) -> str:
    """Finish a section once every finding from it has a decision.

    An empty digest keeps the worker digest. Omit node_ids to derive them
    from finding decision targets. reject_rest rejects remaining undecided
    findings from this section and the reply lists how many and which ids.
    """
    section_id = str(section_id or "").strip()
    pending = _undecided_rows(run_path, section_id)
    if isinstance(pending, str):
        return pending
    from graph_building.tree_write import draft_finding_ids

    cited = draft_finding_ids(run_path)
    in_draft = [row for row in pending if str(row.get("id") or "") in cited]
    pending = [row for row in pending if str(row.get("id") or "") not in cited]
    rejected_ids: list[str] = []
    if pending and reject_rest:
        rejected = _reject_undecided(
            run_path,
            section_id,
            "finish_section reject_rest",
            lead_id=lead_id,
            skip_ids=cited,
        )
        if isinstance(rejected, str):
            return rejected
        rejected_ids = rejected
        pending = []
    if in_draft:
        shown = ", ".join(str(row.get("id") or "") for row in in_draft)
        return _error(
            f"section {section_id!r}",
            f"findings are pending in the draft ({shown})",
            "commit the draft with propose_tree, then finish_sections",
        )
    if pending:
        shown = "; ".join(
            f"{row.get('id')}: {row.get('statement') or ''}" for row in pending
        )
        return _error(
            f"section {section_id!r}",
            f"findings are undecided ({shown})",
            "decide_finding for each id, then finish_sections",
        )
    text = str(digest or "").strip()
    if not text:
        text = _section_digest(run_path, section_id).strip()
    if not text:
        return _error("digest", "is empty", "one or two lines, or the worker digest from ask_sections")
    if node_ids is None or node_ids == [] or node_ids == "":
        derived = _node_ids_from_decisions(run_path, section_id)
        if isinstance(derived, str):
            return derived
        node_ids = derived
    missing_rules = _rules_missing_results_in(graph, node_ids, section_id)
    if missing_rules:
        return "Error: " + " ".join(missing_rules)
    message = ledger_finish_section(run_path, section_id, node_ids, text, lookup)
    if str(message).startswith("Error:"):
        return message
    suffix = _rejected_findings_suffix(rejected_ids)
    try:
        from graph_building.section_ledger import load_ledger
        from graph_building.unused_nodes import (
            all_sections_closed,
            format_finish_section_unused_block,
            open_section_count,
        )

        ledger = load_ledger(run_path)
        open_n = open_section_count(ledger)
        block = format_finish_section_unused_block(
            graph,
            section_id,
            node_ids,
            open_sections=open_n,
            all_sections_done=all_sections_closed(ledger),
            lookup=lookup,
        )
        if block:
            return f"{message}{suffix}\n\n{block}"
    except Exception:
        pass
    return f"{message}{suffix}"


def decide_finding(
    run_path: Path,
    finding_id: str,
    decision: str,
    node_id: str = "",
    reason: str = "",
    *,
    lead_id: str | None = None,
) -> str:
    """Record the lead's decision and log it beside the worker's relation hint.

    A rejection needs a non-empty reason. The reason is stored on the finding.
    """
    messages = decide_findings(
        run_path,
        [(finding_id, decision, node_id, reason)],
        lead_id=lead_id,
    )
    if not messages:
        return _error("finding_id", "is empty", "an id returned by ask_sections")
    return messages[0]


def decide_findings(
    run_path: Path,
    rows: list[tuple[str, str, str, str]],
    *,
    lead_id: str | None = None,
) -> list[str]:
    """Record one or more finding decisions in a single transaction."""
    prepared: list[tuple[str, str, str, str]] = []
    errors: dict[int, str] = {}
    for index, (finding_id, decision, node_id, reason) in enumerate(rows):
        fid = str(finding_id or "").strip()
        chosen = str(decision or "").strip()
        target = str(node_id or "").strip()
        why = str(reason or "").strip()
        if not fid:
            errors[index] = _error("finding_id", "is empty", "an id returned by ask_sections")
            continue
        if chosen not in DECISIONS:
            errors[index] = _error(
                "decision",
                f"{chosen!r} is not a decision",
                ", ".join(DECISIONS),
            )
            continue
        if chosen == "rejected" and not why:
            errors[index] = _error(
                "reason",
                "is empty",
                "one line on why you will not encode this finding; a rejection is refused without it",
            )
            continue
        prepared.append((fid, chosen, target, why))
    logged: list[dict[str, Any]] = []
    messages: dict[int, str] = dict(errors)
    if prepared:
        try:
            state = get_run_state(run_path)
            with state.write("decide_findings") as tx:
                payload = _normalize_findings(thaw(tx.current(FINDINGS_STORE)))
                findings = payload.get("findings") or {}
                applied = 0
                for fid, chosen, target, why in prepared:
                    row = findings.get(fid)
                    if not isinstance(row, (dict, Mapping)):
                        section_id = _infer_section_id(payload, fid, [])
                        shown = ", ".join(_ids_for_section(payload, section_id)) or "none"
                        # Keep index alignment via a second pass below.
                        logged.append(
                            {
                                "id": fid,
                                "error": _error(
                                    f"finding_id {fid!r}",
                                    "is unknown",
                                    f"an id returned by ask_sections. Known for this section: {shown}",
                                ),
                            }
                        )
                        continue
                    current = dict(thaw(row))
                    current["decision"] = chosen
                    current["decision_target"] = target
                    if why:
                        current["decision_reason"] = why
                    else:
                        current.pop("decision_reason", None)
                    findings[fid] = current
                    applied += 1
                    logged.append(
                        {
                            "id": fid,
                            "decision": chosen,
                            "decision_target": target,
                            "hint": str(current.get("relation") or ""),
                            "hint_target": str(current.get("target") or ""),
                            "worker_id": str(current.get("worker_id") or "").strip() or "worker",
                            "section_id": str(current.get("section_id") or ""),
                        }
                    )
                if applied:
                    payload["findings"] = findings
                    tx.replace(FINDINGS_STORE, payload)
        except FindingsError as exc:
            return [str(exc)]
    decider = _lead_id(lead_id)
    agent = current_agent()
    role = agent.role if agent is not None and agent.role else "lead"
    out: list[str] = []
    log_index = 0
    for index, _row in enumerate(rows):
        if index in messages:
            out.append(messages[index])
            continue
        item = logged[log_index]
        log_index += 1
        if item.get("error"):
            out.append(str(item["error"]))
            continue
        hint = str(item.get("hint") or "")
        if hint:
            log_relation_decision(
                Path(run_path),
                hint_agent_id=str(item.get("worker_id") or "worker"),
                decision_agent_id=decider,
                hint=hint,
                decision=str(item.get("decision") or ""),
                hint_target=str(item.get("hint_target") or "") or None,
                decision_target=str(item.get("decision_target") or "") or None,
                section_id=str(item.get("section_id") or "") or None,
                finding_id=str(item.get("id") or ""),
                role=role,
            )
        out.append(f"Decided {item['id']} as {item['decision']}.")
    return out


def fail_section(
    run_path: Path,
    section_id: str,
    reason: str,
    lookup: Lookup | None = None,
    lead_id: str | None = None,
) -> str:
    """Fail a section and reject its remaining undecided findings."""
    message = ledger_fail_section(run_path, section_id, reason, lookup)
    if str(message).startswith("Error:"):
        return message
    rejected = _reject_undecided(
        run_path,
        str(section_id or "").strip(),
        f"section failed: {str(reason).strip()}",
        lead_id=lead_id,
    )
    if isinstance(rejected, str):
        return rejected
    return f"{message}{_rejected_findings_suffix(rejected)}"


def _section_batch_row(section_id: str, message: str) -> dict[str, Any]:
    text = str(message or "").strip()
    if text.startswith("Error:") or text.startswith("ArithmeticError"):
        return {"section_id": section_id, "ok": False, "error": text}
    return {"section_id": section_id, "ok": True, "message": text}


def _parse_section_id_list(section_ids: Any) -> list[str] | str:
    if isinstance(section_ids, str):
        text = section_ids.strip()
        if not text:
            return _error("section_ids", "is empty", "one or more section ids")
        try:
            section_ids = json.loads(text)
        except json.JSONDecodeError:
            return _error("section_ids", "is not valid JSON", "a list of section ids")
    if not isinstance(section_ids, list):
        return _error("section_ids", f"got {type(section_ids).__name__}", "a list of section ids")
    parsed = [str(item).strip() for item in section_ids if str(item).strip()]
    if not parsed:
        return _error("section_ids", "is empty", "one or more section ids")
    return parsed


def _parse_fail_section_items(items: Any) -> list[dict[str, str]] | str:
    if isinstance(items, str):
        text = items.strip()
        if not text:
            return _error("items", "is empty", "one or more objects with section_id and reason")
        try:
            items = json.loads(text)
        except json.JSONDecodeError:
            return _error("items", "is not valid JSON", "a list of objects with section_id and reason")
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return _error("items", f"got {type(items).__name__}", "a list of objects with section_id and reason")
    parsed: list[dict[str, str]] = []
    for index, raw in enumerate(items):
        if not isinstance(raw, dict):
            return _error(f"items[{index}]", f"got {type(raw).__name__}", "an object with section_id and reason")
        section_id = str(raw.get("section_id") or "").strip()
        reason = str(raw.get("reason") or "").strip()
        if not section_id:
            return _error(f"items[{index}].section_id", "is empty", "a section id")
        if not reason:
            return _error(f"items[{index}].reason", "is empty", "why the section cannot be encoded")
        parsed.append({"section_id": section_id, "reason": reason})
    if not parsed:
        return _error("items", "is empty", "one or more objects with section_id and reason")
    return parsed


def finish_sections(
    run_path: Path,
    section_ids: Any,
    lookup: Lookup | None = None,
    graph: Any | None = None,
    lead_id: str | None = None,
) -> str:
    """Close multiple sections; each runs the same checks as finish_section."""
    parsed = _parse_section_id_list(section_ids)
    if isinstance(parsed, str):
        return parsed
    results = [
        _section_batch_row(
            section_id,
            finish_section(
                run_path,
                section_id,
                None,
                "",
                lookup,
                reject_rest=False,
                lead_id=lead_id,
                graph=graph,
            ),
        )
        for section_id in parsed
    ]
    return json.dumps({"results": results}, ensure_ascii=False)


def fail_sections(
    run_path: Path,
    items: Any,
    lookup: Lookup | None = None,
    lead_id: str | None = None,
) -> str:
    """Fail multiple sections; each runs the same logic as fail_section."""
    parsed = _parse_fail_section_items(items)
    if isinstance(parsed, str):
        return parsed
    results = [
        _section_batch_row(
            row["section_id"],
            fail_section(run_path, row["section_id"], row["reason"], lookup, lead_id=lead_id),
        )
        for row in parsed
    ]
    return json.dumps({"results": results}, ensure_ascii=False)


def _finding_view(
    row: dict[str, Any],
    *,
    graph: Any | None = None,
    lookup: Lookup | None = None,
) -> dict[str, Any]:
    view = {
        "id": row.get("id"),
        "statement": row.get("statement") or "",
        "relation": row.get("relation") or "",
        "target": row.get("target") or "",
        "decision": str(row.get("decision") or "").strip() or "undecided",
        "decision_target": row.get("decision_target") or "",
    }
    if str(row.get("decision_reason") or "").strip():
        view["decision_reason"] = str(row["decision_reason"])
    if view["decision"] != "undecided":
        # The overlap list answers "create or link?". A decided finding has no such choice left.
        return view
    if row.get("overlap_flag"):
        view["overlap_flag"] = True
    return _finding_with_overlap(view, graph, lookup, str(row.get("section_id") or ""))


def read_findings(
    run_path: Path,
    section_id: str = "",
    ids: Any = None,
    *,
    graph: Any | None = None,
    lookup: Lookup | None = None,
) -> str:
    """Return stored findings by section or by id. Never includes span objects.

    Existing nodes that already cover a finding (``existing_nodes``, ``merge_first``) are
    listed for undecided findings only. For a decided finding, call ``query_node_names``.
    """
    section_id = str(section_id or "").strip()
    parsed_ids = _finding_id_list(ids) if ids not in (None, "", []) else []
    if isinstance(parsed_ids, str):
        return parsed_ids
    if not section_id and not parsed_ids:
        return _error(
            "read_findings",
            "needs a section_id or ids",
            "section_id for every finding of that section, or ids for specific findings",
        )
    try:
        payload = _read_findings(run_path)
    except FindingsError as exc:
        return str(exc)
    findings = payload.get("findings") or {}
    rows: list[dict[str, Any]] = []
    if parsed_ids:
        for fid in parsed_ids:
            row = findings.get(fid)
            if not isinstance(row, dict):
                inferred = _infer_section_id(payload, fid, [])
                shown = ", ".join(_ids_for_section(payload, inferred)) or "none"
                return _error(
                    f"finding_id {fid!r}",
                    "is unknown",
                    f"a finding id from this section. Known: {shown}",
                )
            item = dict(row)
            item["id"] = str(item.get("id") or fid)
            rows.append(_finding_view(item, graph=graph, lookup=lookup))
    else:
        for fid, row in findings.items():
            if not isinstance(row, dict):
                continue
            if str(row.get("section_id") or "") != section_id:
                continue
            item = dict(row)
            item["id"] = str(item.get("id") or fid)
            rows.append(_finding_view(item, graph=graph, lookup=lookup))
        if not rows:
            return _error(
                f"section_id {section_id!r}",
                "has no findings",
                "a section id returned by ask_sections",
            )
    return json.dumps({"findings": rows}, ensure_ascii=False)


_SPAN_ARG_NAMES = frozenset(
    {"quote", "quotes", "new_quote", "old_quote", "from_section", "to_section"}
)
_DROP_SCHEMA_FIELDS = _SPAN_ARG_NAMES | {"sources", "source_ids"}
_TOP_QUOTE_FIELD = {
    "merge_nodes": "quote",
    "resolve_conflict": "quotes",
    "split_node": "quote",
    "add_citation": "quote",
    "refine_criterion": "quote",
    "supersede_edition": "new_quote",
    "apply_global_rule": "quote",
    "define_ecg_script": "quote",
    "revise_ecg_script": "quote",
    "write_ecg_script": "quote",
    "record_global_rule": "quote",
}
_NESTED_LIST_KEYS = ("nodes", "links", "edges", "parts")
_WRITE_OK_PREFIXES = ("Error", "ArithmeticError", "Nothing written", "No change")


def _finding_id_list(value: Any) -> list[str] | str:
    raw = value
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text[:1] in "[":
            try:
                raw = json.loads(text)
            except json.JSONDecodeError:
                raw = [text]
        else:
            raw = [text]
    if raw is None:
        return []
    if not isinstance(raw, list):
        return _error("findings", f"got {type(raw).__name__}", "a list of finding ids from ask_sections")
    ids: list[str] = []
    for item in raw:
        fid = str(item or "").strip()
        if not fid:
            return _error("findings", "contains an empty id", "finding ids from ask_sections")
        ids.append(fid)
    return ids


def _ids_for_section(payload: dict[str, Any], section_id: str) -> list[str]:
    wanted = str(section_id or "")
    found: list[str] = []
    for fid, row in payload.get("findings", {}).items():
        if not isinstance(row, dict):
            continue
        if str(row.get("section_id") or "") == wanted:
            found.append(str(fid))
    return found


def _infer_section_id(payload: dict[str, Any], unknown_id: str, known_rows: list[dict[str, Any]]) -> str:
    prefix = unknown_id.split("/")[0] if "/" in unknown_id else ""
    for row in payload.get("findings", {}).values():
        if not isinstance(row, dict):
            continue
        worker_id = str(row.get("worker_id") or "")
        finding_id = str(row.get("id") or "")
        if prefix and (worker_id == prefix or finding_id.startswith(prefix + "/")):
            return str(row.get("section_id") or "")
    sections = {str(row.get("section_id") or "") for row in known_rows if str(row.get("section_id") or "")}
    if len(sections) == 1:
        return next(iter(sections))
    return ""


def expand_finding_ids(
    run_path: Path,
    ids: Any,
    payload: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | str:
    """Return verified spans with text for finding ids, or an Error string.

    Reads ``findings.json`` once unless ``payload`` is already loaded.
    An unknown id lists the valid finding ids for that section only.
    """
    parsed = _finding_id_list(ids)
    if isinstance(parsed, str):
        return parsed
    if payload is None:
        try:
            payload = _read_findings(run_path)
        except FindingsError as exc:
            return str(exc)
    return _expand_ids(payload, parsed)


def _expand_ids(payload: dict[str, Any], ids: list[str]) -> list[dict[str, Any]] | str:
    findings = payload.get("findings") or {}
    known_rows: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    for fid in ids:
        row = findings.get(fid)
        if not isinstance(row, dict):
            section_id = _infer_section_id(payload, fid, known_rows)
            shown = ", ".join(_ids_for_section(payload, section_id)) or "none"
            return _error(
                f"finding_id {fid!r}",
                "is unknown",
                f"a finding id from this section. Known: {shown}",
            )
        known_rows.append(row)
        for span in row.get("spans") or []:
            if isinstance(span, dict):
                spans.append(dict(span))
    return spans


def _jsonish(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, (dict, list, str)):
        try:
            return dump(by_alias=True)
        except TypeError:
            return dump()
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in "[{":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def _item_rows(value: Any) -> list[dict[str, Any]]:
    parsed = _jsonish(value)
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    return []


def _sources_from_spans(spans: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for span in spans:
        sid = str(span.get("section_id") or "").strip()
        if sid and sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out


def _decision_for_node(graph: Any, name: str, action: str = "") -> str:
    chosen = str(action or "").strip().lower()
    if chosen == "modify":
        return "merged_into"
    if chosen == "add":
        return "created"
    if graph is not None and hasattr(graph, "G") and graph.G.has_node(name):
        return "merged_into"
    return "created"


def _citations_for_call(name: str, kwargs: dict[str, Any], graph: Any) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []

    def add(ids: list[str] | str, node: str, decision: str) -> None:
        if isinstance(ids, str) or not node:
            return
        for fid in ids:
            if fid:
                rows.append((fid, node, decision))

    if name in {"propose_tree", "remove_from_draft"}:
        for item in _item_rows(kwargs.get("nodes")):
            node = payload_node_id(item)
            add(
                _finding_id_list(item.get("findings")),
                node,
                _decision_for_node(graph, node, str(item.get("action") or "")),
            )
    elif name in {"link_qualifier", "trigger_qualifier"}:
        for item in _item_rows(kwargs.get("links")):
            add(_finding_id_list(item.get("findings")), str(item.get("from") or ""), "merged_into")
    elif name == "add_or_update_edge":
        for item in _item_rows(kwargs.get("edges")):
            add(_finding_id_list(item.get("findings")), str(item.get("from") or ""), "merged_into")
    elif name == "merge_nodes":
        add(_finding_id_list(kwargs.get("findings")), str(kwargs.get("new_node_id") or ""), "merged_into")
    elif name == "split_node":
        shared = _finding_id_list(kwargs.get("findings"))
        parts = _item_rows(kwargs.get("parts"))
        if parts:
            for item in parts:
                part_ids = _finding_id_list(item.get("findings"))
                if isinstance(part_ids, str) or not part_ids:
                    part_ids = shared
                add(part_ids, payload_node_id(item), "created")
        else:
            add(shared, str(kwargs.get("node_id") or ""), "merged_into")
    elif name in {
        "add_citation",
        "refine_criterion",
        "supersede_edition",
        "apply_global_rule",
        "resolve_conflict",
    }:
        add(_finding_id_list(kwargs.get("findings")), str(kwargs.get("node_id") or ""), "merged_into")
    elif name == "link_cross_reference":
        add(_finding_id_list(kwargs.get("findings")), str(kwargs.get("from") or ""), "merged_into")
    elif name == "define_ecg_script":
        add(_finding_id_list(kwargs.get("findings")), str(kwargs.get("node_id") or ""), "created")
    elif name == "revise_ecg_script":
        add(_finding_id_list(kwargs.get("findings")), str(kwargs.get("node_id") or ""), "merged_into")
    elif name == "write_ecg_script":
        decision = (
            "created"
            if str(kwargs.get("action") or "").strip().lower() == "add"
            else "merged_into"
        )
        add(_finding_id_list(kwargs.get("findings")), str(kwargs.get("node_id") or ""), decision)
    seen: set[str] = set()
    unique: list[tuple[str, str, str]] = []
    for fid, node, decision in rows:
        if fid in seen:
            continue
        seen.add(fid)
        unique.append((fid, node, decision))
    return unique


def _citations_for_committed_write(
    name: str,
    kwargs: dict[str, Any],
    args: list[Any],
    run_path: Path,
    graph: Any,
) -> list[tuple[str, str, str]]:
    citations = _citations_for_call(name, kwargs, graph)
    if not citations:
        for arg in args:
            if isinstance(arg, dict):
                citations.extend(
                    _citations_for_call(
                        name,
                        arg if "findings" in arg or "nodes" in arg else {"nodes": arg},
                        graph,
                    )
                )
            elif isinstance(arg, list) and name == "propose_tree":
                citations.extend(_citations_for_call(name, {"nodes": arg}, graph))
    return citations


def _closed_section_write_notes(
    run_path: Path,
    citations: list[tuple[str, str, str]],
) -> str:
    if not citations:
        return ""
    try:
        payload = _read_findings(run_path)
    except FindingsError:
        return ""
    try:
        ledger = load_ledger(run_path)
    except LedgerError:
        return ""
    sections = ledger.get("sections") or {}
    grouped: dict[str, list[tuple[str, str]]] = {}
    seen: set[str] = set()
    for finding_id, node, _decision in citations:
        if finding_id in seen:
            continue
        seen.add(finding_id)
        row = payload.get("findings", {}).get(finding_id)
        if not isinstance(row, dict):
            continue
        section_id = str(row.get("section_id") or "").strip()
        if not section_id:
            continue
        entry = sections.get(section_id)
        if not isinstance(entry, dict):
            continue
        if str(entry.get("status") or "") not in {"done", "failed"}:
            continue
        grouped.setdefault(section_id, []).append((finding_id, str(node or "").strip()))
    notes: list[str] = []
    for section_id, rows in grouped.items():
        node_ids = [node for _fid, node in rows if node]
        finding_ids = [fid for fid, _node in rows]
        updated = add_closed_section_nodes(run_path, section_id, node_ids)
        if not updated or str(updated).startswith("Error:"):
            shown = ", ".join(node_ids) if node_ids else "none"
            updated = f"Updated closed section {section_id}. Nodes: {shown}."
        notes.append(f"{updated} Accepted {', '.join(finding_ids)}.")
    return "\n".join(notes)


def _reject_span_args(value: Any) -> str | None:
    parsed = _jsonish(value)
    if isinstance(parsed, list):
        for item in parsed:
            err = _reject_span_args(item)
            if err:
                return err
        return None
    if not isinstance(parsed, dict):
        return None
    for key in _SPAN_ARG_NAMES:
        if key in parsed:
            return _error(
                key,
                "is not an argument",
                "findings: a list of finding ids from ask_sections",
            )
    for key in _NESTED_LIST_KEYS:
        if key in parsed:
            err = _reject_span_args(parsed.get(key))
            if err:
                return err
    return None


def _apply_spans(
    item: dict[str, Any],
    field: str,
    spans: list[dict[str, Any]],
    *,
    include_sources: bool,
) -> None:
    if field == "quotes" and len(spans) == 1:
        item[field] = spans
    elif field in {"quote", "new_quote"} and len(spans) == 1:
        item[field] = spans[0]
    else:
        item[field] = spans if len(spans) != 1 or field == "quotes" else spans[0]
    if include_sources:
        item["sources"] = _sources_from_spans(spans)


def _builtin_only_sources(item: dict[str, Any]) -> bool:
    raw = item.get("sources")
    if raw is None:
        return False
    values = raw if isinstance(raw, list) else [raw]
    ids = [str(sid).strip() for sid in values if str(sid).strip()]
    return bool(ids) and all(is_builtin_source(sid) for sid in ids)


def _expand_item(
    item: dict[str, Any],
    run_path: Path,
    field: str,
    *,
    required: bool,
    payload: dict[str, Any] | None,
    include_sources: bool,
) -> str | None:
    if "findings" not in item:
        if required and not _builtin_only_sources(item):
            return _error(
                "findings",
                "is empty",
                "finding ids from ask_sections",
            )
        return None
    parsed = _finding_id_list(item.get("findings"))
    if isinstance(parsed, str):
        return parsed
    if not parsed:
        if required and not _builtin_only_sources(item):
            return _error("findings", "is empty", "finding ids from ask_sections")
        return None
    spans = expand_finding_ids(run_path, parsed, payload)
    if isinstance(spans, str):
        return spans
    _apply_spans(item, field, spans, include_sources=include_sources)
    return None


def _kwargs_include_sources(signature_names: set[str] | None) -> bool:
    return signature_names is not None and "sources" in signature_names


def _expand_kwargs(
    name: str,
    kwargs: dict[str, Any],
    run_path: Path,
    graph: Any,
    history: Any,
    payload: dict[str, Any] | None,
    *,
    signature_names: set[str] | None = None,
) -> str | None:
    required = name not in {
        "propose_tree",
        "view_draft",
        "remove_from_draft",
        "discard_draft",
    }
    for key in _NESTED_LIST_KEYS:
        if key not in kwargs:
            continue
        parsed = _jsonish(kwargs.get(key))
        rows = _item_rows(parsed)
        if not rows:
            continue
        for item in rows:
            err = _expand_item(
                item,
                run_path,
                "quote",
                required=required,
                payload=payload,
                include_sources=True,
            )
            if err:
                return err
        kwargs[key] = parsed if not isinstance(kwargs.get(key), str) else json.dumps(parsed, ensure_ascii=False)
    if name == "link_cross_reference":
        parsed = _finding_id_list(kwargs.get("findings"))
        if isinstance(parsed, str):
            return parsed
        if len(parsed) != 2:
            return _error(
                "findings",
                f"got {len(parsed)} ids",
                "two finding ids, referring section then referred section",
            )
        left = expand_finding_ids(run_path, [parsed[0]], payload)
        if isinstance(left, str):
            return left
        right = expand_finding_ids(run_path, [parsed[1]], payload)
        if isinstance(right, str):
            return right
        if not left or not right:
            return _error("findings", "did not expand to quote spans", "finding ids from ask_sections")
        kwargs["from_section"] = left[0]
        kwargs["to_section"] = right[0]
        kwargs.pop("findings", None)
        return None
    if name == "supersede_edition":
        parsed = _finding_id_list(kwargs.get("findings"))
        if isinstance(parsed, str):
            return parsed
        if not parsed:
            return _error("findings", "is empty", "finding ids for the new edition")
        spans = expand_finding_ids(run_path, parsed, payload)
        if isinstance(spans, str):
            return spans
        if not spans:
            return _error("findings", "did not expand to quote spans", "finding ids from ask_sections")
        kwargs["new_quote"] = spans[0]
        old, old_err = _choose_old_quote(graph, history, str(kwargs.get("node_id") or ""), spans[0])
        if old_err:
            return old_err
        kwargs["old_quote"] = old
        kwargs.pop("findings", None)
        return None
    dest = _TOP_QUOTE_FIELD.get(name)
    if dest is None and "findings" not in kwargs:
        return None
    if dest is not None:
        err = _expand_item(
            kwargs,
            run_path,
            dest,
            required=True,
            payload=payload,
            include_sources=_kwargs_include_sources(signature_names),
        )
        if err:
            return err
        kwargs.pop("findings", None)
        if dest != "quote":
            kwargs.pop("quote", None)
        if name == "record_global_rule":
            kwargs.pop("source_ids", None)
    return None


def _choose_old_quote(
    graph: Any,
    history: Any,
    node: str,
    new_span: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    found: list[dict[str, Any]] = []
    if graph is not None and hasattr(graph, "G") and graph.G.has_node(node):
        found.extend(spans_from(graph.G.nodes[node].get("quote")))
    if history is not None:
        events = history.events_for_node(node) if hasattr(history, "events_for_node") else []
        for event in events:
            found.extend(spans_from(event.get("quotes")))
    source_id = str(new_span.get("source_id") or "")
    new_key = (new_span.get("section_id"), new_span.get("start"), new_span.get("end"))
    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for span in found:
        key = (span.get("section_id"), span.get("start"), span.get("end"))
        if key in seen or key == new_key:
            continue
        seen.add(key)
        unique.append(span)
    same = [span for span in unique if str(span.get("source_id") or "") == source_id]
    if not same:
        if unique:
            return None, _error(
                "old_quote",
                f"the node has no passage from document {source_id!r} to replace",
                "a passage from an older edition of that same document on the node, "
                "or add the new passage with add_citation",
            )
        return None, _error(
            "old_quote",
            "could not be chosen from the node's stored citations",
            "a node that already cites that source",
        )
    return dict(same[0]), None


def _after_committed_write(
    run_path: Path,
    result: Any,
    citations: list[tuple[str, str, str]],
    committed: list[tuple[str, str, str]],
) -> Any:
    """Runs inside the call's transaction: the decide joins it and commits with the write."""
    text = str(result or "")
    if text.startswith(_WRITE_OK_PREFIXES) or "Nothing written" in text:
        return result
    rows = committed or citations
    seen: set[str] = set()
    accepted: list[tuple[str, str, str]] = []
    for finding_id, node, decision in rows:
        if finding_id in seen:
            continue
        seen.add(finding_id)
        accepted.append((finding_id, node, decision))
    if accepted:
        decide_findings(
            run_path,
            [(finding_id, decision, node, "") for finding_id, node, decision in accepted],
        )
    extra_note = _closed_section_write_notes(run_path, accepted)
    if extra_note:
        return f"{text.rstrip()}\n{extra_note}"
    return result


def _prose_targets(graph: Any, node: str) -> list[str]:
    """Nodes tied to ``node`` that can hold a finding's content: Qualifiers that qualify it,
    and Rules that result in it."""
    out: list[str] = []
    g = graph.G
    for src, _dst, data in g.in_edges(node, data=True):
        rel = str(data.get("relationship") or data.get("relation") or "")
        kind = str(g.nodes[src].get("type") or "")
        if (rel == "qualifies" and kind == "Qualifier") or (rel == "results_in" and kind == "Rule"):
            out.append(src)
    return sorted(set(out))


def _textless_merge_error(
    name: str,
    kwargs: dict[str, Any],
    citations: list[tuple[str, str, str]],
    graph: Any,
) -> str | None:
    """Refuse a merge onto a node that stores neither text nor a formula.

    A Diagnosis holds a name and a short description. A finding merged onto it with nothing
    written would leave its content on no node. The merge is allowed when the same call
    writes a non-empty description on that node; otherwise the reply names valid targets.
    """
    if graph is None or not hasattr(graph, "G"):
        return None
    if name not in {"propose_tree", "decide_finding"}:
        return None
    carried: set[str] = set()
    if name == "propose_tree":
        for item in _item_rows(kwargs.get("nodes")):
            if str(item.get("description") or "").strip():
                carried.add(payload_node_id(item))
    rows = list(citations)
    if name == "decide_finding":
        rows = []
        if str(kwargs.get("decision") or "").strip() == "merged_into":
            rows = [(str(kwargs.get("finding_id") or ""), str(kwargs.get("node_id") or "").strip(), "merged_into")]
    bad: dict[str, list[str]] = {}
    for fid, node, decision in rows:
        if decision != "merged_into" or not node or node in carried or not graph.G.has_node(node):
            continue
        if str(graph.G.nodes[node].get("type") or "") != "Diagnosis":
            continue
        bad.setdefault(node, []).append(fid)
    if not bad:
        return None
    why: list[str] = []
    allowed: list[str] = []
    for node, ids in sorted(bad.items()):
        existing = _prose_targets(graph, node)
        why.append(
            f"{node} is a Diagnosis with no text or formula field; merging "
            f"{', '.join(i for i in ids if i)} onto it would drop what they say"
        )
        allowed.append(
            (f"{', '.join(existing)}, " if existing else "")
            + f"a Qualifier from propose_tree whose targets include {node} and whose text carries the finding, "
            f"a Rule or ECG/Patient node whose formula encodes it, "
            f"or a modify of {node} that writes the merged content in description"
        )
    return _error("findings", "; ".join(why), " | ".join(allowed))


def _draft_only_target_error(
    name: str,
    kwargs: dict[str, Any],
    graph: Any,
    run_path: Path,
) -> str | None:
    from graph_building.tree_write import draft_only_message

    if name in {"propose_tree", "view_draft", "remove_from_draft", "discard_draft"}:
        return None
    names: list[str] = []
    if "node_id" in kwargs:
        names.append(str(kwargs.get("node_id") or ""))
    if "node_name" in kwargs:
        names.append(str(kwargs.get("node_name") or ""))
    for item in _item_rows(kwargs.get("nodes")):
        names.append(payload_node_id(item) or str(item.get("node_name") or ""))
    if name in {"link_qualifier", "trigger_qualifier"}:
        for item in _item_rows(kwargs.get("links")):
            names.append(str(item.get("from") or ""))
            names.append(str(item.get("to") or ""))
    elif name == "add_or_update_edge":
        for item in _item_rows(kwargs.get("edges")):
            names.append(str(item.get("from") or ""))
            names.append(str(item.get("to") or ""))
    elif name == "delete_node":
        raw = kwargs.get("node_ids")
        if isinstance(raw, str):
            names.append(raw)
        elif isinstance(raw, list):
            names.extend(str(item) for item in raw)
    elif name == "merge_nodes":
        raw = kwargs.get("node_ids")
        if isinstance(raw, list):
            names.extend(str(item) for item in raw)
        names.append(str(kwargs.get("new_node_id") or ""))
    for node in names:
        text = str(node or "").strip()
        if not text:
            continue
        message = draft_only_message(run_path, text, graph)
        if message:
            return message
    return None


def _with_findings_schema(schema: Any, *, tree: bool = False) -> Any:
    if schema is None or not hasattr(schema, "model_fields"):
        return schema
    fields = schema.model_fields
    drop = bool(_DROP_SCHEMA_FIELDS & set(fields))
    if not drop and not tree:
        return schema
    kwargs: dict[str, Any] = {}
    for name, field in fields.items():
        if name in _DROP_SCHEMA_FIELDS:
            continue
        kwargs[name] = (field.annotation, field)
    if not tree:
        kwargs["findings"] = (
            list[str],
            Field(description="Finding ids from ask_sections. Code expands them to quote spans."),
        )
    return create_model(f"{schema.__name__}Findings", **kwargs)


def _call_level_findings_error(nodes: list[dict[str, Any]]) -> str:
    names: list[str] = []
    example = "nodes[0].findings"
    for index, item in enumerate(nodes):
        name = payload_node_id(item) or f"nodes[{index}]"
        names.append(name)
        if index == 0:
            example = f"nodes[{index}].findings"
    named = ", ".join(names) if names else "the nodes"
    return f"findings belongs on each node, e.g. {example} ({named})"


def _path_findings_error(path: str, err: str) -> str:
    text = str(err or "").strip()
    for prefix in ("Error:", "ArithmeticError:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    if text.startswith("findings:"):
        text = text[len("findings:") :].strip()
    return f"{path} {text}" if text else path


def _tree_nodes_from_call(kwargs: dict[str, Any], args: list[Any]) -> list[dict[str, Any]]:
    nodes = kwargs.get("nodes")
    if nodes is None and args:
        first = args[0]
        if isinstance(first, (dict, list)):
            nodes = first
    return _item_rows(nodes)


def _expand_tree_findings(
    name: str,
    kwargs: dict[str, Any],
    args: list[Any],
    run_path: Path,
    payload: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    rows = _tree_nodes_from_call(kwargs, args)
    raw_findings = kwargs.pop("findings", None)
    call_level = raw_findings is not None
    if call_level:
        errors.append(_call_level_findings_error(rows))
    for index, item in enumerate(rows):
        path = f"nodes[{index}].findings"
        action = str(item.get("action") or "").strip().lower()
        required = action != "modify" and not call_level
        if "findings" not in item:
            if required:
                errors.append(f"{path} is missing")
            continue
        err = _expand_item(
            item,
            run_path,
            "quote",
            required=False,
            payload=payload,
            include_sources=True,
        )
        if err:
            errors.append(_path_findings_error(path, err))
    return errors


def _invoke_tree_write(
    name: str,
    graph: Any,
    history: Any,
    run_path: Path,
    kwargs: dict[str, Any],
    args: list[Any],
    extra: list[str],
) -> str:
    from graph_building.tree_write import propose_tree

    nodes = kwargs.get("nodes")
    if nodes is None and args:
        nodes = args[0]
    thoughts = str(kwargs.get("thoughts") or "")
    return propose_tree(
        graph,
        history,
        run_path,
        nodes,
        thoughts=thoughts,
        extra_problems=extra,
    )


def _accepted_kwarg_names(func: Any) -> set[str] | None:
    """Keyword names ``func`` accepts, or None when it takes ``**kwargs``."""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    names: set[str] = set()
    for name, param in signature.parameters.items():
        if param.kind == param.VAR_KEYWORD:
            return None
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            names.add(name)
    return names


# The write tools. Each runs in one transaction; the read tools stay parallel (see wrap_graph_writes).
WRITE_TOOL_NAMES = frozenset(
    {
        "propose_tree",
        "remove_from_draft",
        "discard_draft",
        "link_qualifier",
        "trigger_qualifier",
        "add_or_update_edge",
        "delete_node",
        "resolve_conflict",
        "split_node",
        "add_citation",
        "refine_criterion",
        "supersede_edition",
        "apply_global_rule",
        "link_cross_reference",
        "merge_nodes",
        "define_ecg_script",
        "revise_ecg_script",
        "write_ecg_script",
        "record_global_rule",
    }
)


def wrap_graph_writes(
    tools: list[Any],
    run_path: Path,
    *,
    graph: Any = None,
    history: Any = None,
) -> list[Any]:
    """Graph writes take finding ids. Code expands them to stored quote spans."""
    root = Path(run_path)
    for item in tools:
        func = getattr(item, "func", None)
        if func is None or getattr(item, "_spans_wrapped", False):
            continue
        name = str(getattr(item, "name", "") or "")
        description = rewrite_cite_description(str(getattr(item, "description", "") or ""))
        if description:
            item.description = description
        schema = _with_findings_schema(
            getattr(item, "args_schema", None),
            tree=name in {"propose_tree", "remove_from_draft", "view_draft", "discard_draft"},
        )
        if schema is not None:
            item.args_schema = schema

        signature_names = _accepted_kwarg_names(func)

        def wrapped(
            *args: Any,
            _func: Any = func,
            _name: str = name,
            _signature_names: set[str] | None = signature_names,
            **kwargs: Any,
        ) -> Any:
            kwargs = {key: copy.deepcopy(_jsonish(val)) for key, val in kwargs.items()}
            incoming = {"args": list(args), **kwargs} if args else kwargs
            rejected = _reject_span_args(incoming)
            if rejected:
                return rejected
            expanded_args = []
            for arg in args:
                value = copy.deepcopy(_jsonish(arg))
                if isinstance(value, (dict, list)):
                    rejected = _reject_span_args(value)
                    if rejected:
                        return rejected
                expanded_args.append(value)

            def call() -> Any:
                try:
                    payload = _read_findings(root)
                except FindingsError as exc:
                    return str(exc)
                citations = _citations_for_committed_write(
                    _name, kwargs, expanded_args, root, graph
                )
                draft_error = _draft_only_target_error(_name, kwargs, graph, root)
                if draft_error:
                    return draft_error
                merge_error = _textless_merge_error(_name, kwargs, citations, graph)
                if merge_error:
                    return merge_error
                tx = get_run_state(root).active_tx()
                if _name == "propose_tree":
                    extra = _expand_tree_findings(_name, kwargs, expanded_args, root, payload)
                    if extra:
                        result = _invoke_tree_write(
                            _name, graph, history, root, kwargs, expanded_args, extra
                        )
                        return _after_committed_write(
                            root, result, citations, list(tx.citations) if tx else []
                        )
                err = _expand_kwargs(
                    _name,
                    kwargs,
                    root,
                    graph,
                    history,
                    payload,
                    signature_names=_signature_names,
                )
                if err:
                    return err
                result = _func(*tuple(expanded_args), **kwargs)
                return _after_committed_write(
                    root, result, citations, list(tx.citations) if tx else []
                )

            if _name not in WRITE_TOOL_NAMES:
                return call()
            # One transaction per write-tool call, around the pre-reads too: a tool that reads
            # outside the transaction and replaces inside it loses a parallel call's update.
            with get_run_state(root).write(f"tool:{_name}"):
                return call()

        item.func = wrapped
        setattr(item, "_spans_wrapped", True)
    return tools


def make_ask_sections_tool(
    run_path: Path,
    lookup: Lookup,
    *,
    graph: Any | None = None,
    worker_runner: WorkerRunner | None = None,
    model: Any = None,
    max_parallel_workers: int = DEFAULT_MAX_PARALLEL,
    max_ask_sections: int = DEFAULT_MAX_ASK_SECTIONS,
    system_prompt: str = "",
    finding_judge: FindingJudge | None = None,
    full_related_node_briefings: bool = False,
    worker_error_policy: WorkerErrorPolicy | None = None,
    worker_pool: WorkerPool | None = None,
    tool_contract_version: str | None = None,
):
    @tool("ask_sections")
    def ask_sections_tool(requests: list) -> str:
        """Send sections to short-lived workers.

        Each request has section_id, optional questions, optional
        context_sections, optional context_findings, and optional reason.
        A question may be a string or {question, node_ids}. Phrase the question
        as a question; do not state findings or values in it (pass those as
        finding ids in context_findings). Extra context is ids only; code
        expands them as a read-only block. The first visit sends one broad
        question. Omit questions to use the default. Asking again about a
        covered section starts a fresh worker that also receives that section's
        earlier findings, labelled as answers by an earlier worker to a
        different, earlier question. A done section needs a reason and at
        least one new question. The reply includes open_section_results_tokens
        so you can finish open sections before context fills.
        Example: {"requests": [{"section_id": "V1/18", "questions": ["What criterion does this section state?"], "context_sections": ["V1/19"], "context_findings": ["worker-012/f3"]}]}
        The result has id, statement, relation, target, and existing nodes
        that already cover a finding. When a listed node covers the finding,
        add those sources to that node.
        Cite those finding ids in findings on graph writes. Code expands them
        to stored quotes and marks them decided. If findings left context,
        call read_findings.
        """
        return ask_sections(
            run_path,
            requests,
            lookup=lookup,
            graph=graph,
            worker_runner=worker_runner,
            model=model,
            max_parallel_workers=max_parallel_workers,
            max_ask_sections=max_ask_sections,
            system_prompt=system_prompt,
            finding_judge=finding_judge,
            full_related_node_briefings=full_related_node_briefings,
            worker_error_policy=worker_error_policy,
            worker_pool=worker_pool,
            tool_contract_version=tool_contract_version,
        )

    return ask_sections_tool


def make_decide_finding_tool(run_path: Path, graph: Any | None = None):
    @tool("decide_finding")
    def decide_finding_tool(finding_id: str, decision: str, node_id: str = "", reason: str = "") -> str:
        """Record what you did with one finding.

        decision is created, merged_into, conflict_resolved, related, or rejected.
        node_id is the node you wrote or kept, when there is one.
        reason is required with rejected: one line on why you will not encode it.
        The worker's relation hint and this decision are both logged.
        """
        refused = _textless_merge_error(
            "decide_finding",
            {"finding_id": finding_id, "decision": decision, "node_id": node_id},
            [],
            graph,
        )
        if refused:
            return refused
        return decide_finding(run_path, finding_id, decision, node_id, reason)

    return decide_finding_tool


def make_finish_sections_tool(run_path: Path, lookup: Lookup | None, graph: Any | None = None):
    @tool("finish_sections")
    def finish_sections_tool(section_ids: list[str]) -> str:
        """Close one or more sections after every finding from each has a decision.

        node_ids and digest are derived per section like a single close. Refused
        while a finding is undecided. Returns one result per section_id.
        """
        return finish_sections(run_path, section_ids, lookup, graph=graph)

    return finish_sections_tool


def make_fail_sections_tool(run_path: Path, lookup: Lookup | None):
    @tool("fail_sections")
    def fail_sections_tool(items: list[dict[str, str]]) -> str:
        """Mark pending or in-progress sections failed and store each reason.

        Undecided findings from each section are rejected; each result lists
        how many and which ids. A done section is unchanged. Call ask_sections
        with no questions or the same question to reopen a failed section; a
        fresh worker also receives earlier findings. Returns one result per item.
        """
        return fail_sections(run_path, items, lookup)

    return fail_sections_tool


def make_read_findings_tool(
    run_path: Path,
    *,
    graph: Any | None = None,
    lookup: Lookup | None = None,
):
    @tool("read_findings")
    def read_findings_tool(section_id: str = "", ids: list | None = None) -> str:
        """Return stored findings after context clearing.

        Pass section_id for every finding of that section, or ids for specific
        finding ids. Returns id, statement, relation, target, decision, and
        decision_target. Existing nodes that already cover a finding are listed
        when the graph has them. Never returns full span objects. Call this
        instead of failing a section because findings left context.
        """
        return read_findings(run_path, section_id, ids, graph=graph, lookup=lookup)

    return read_findings_tool


def lead_ledger_tools(run_path: Path, lookup: Lookup | None, graph: Any | None = None) -> list[Any]:
    """Ledger tools for the lead. Code writes starts, answers, and revisits."""
    by_name = {item.name: item for item in get_ledger_tools(run_path, lookup=lookup)}
    return [
        by_name["read_ledger"],
        by_name["record_conflict"],
        make_fail_sections_tool(run_path, lookup),
        make_finish_sections_tool(run_path, lookup, graph),
        by_name["write_handoff"],
    ]


def lead_dispatch_tools(
    run_path: Path,
    lookup: Lookup,
    *,
    graph: Any | None = None,
    worker_runner: WorkerRunner | None = None,
    model: Any = None,
    max_parallel_workers: int = DEFAULT_MAX_PARALLEL,
    max_ask_sections: int = DEFAULT_MAX_ASK_SECTIONS,
    system_prompt: str = "",
    finding_judge: FindingJudge | None = None,
    full_related_node_briefings: bool = False,
    worker_error_policy: WorkerErrorPolicy | None = None,
    worker_pool: WorkerPool | None = None,
    tool_contract_version: str | None = None,
) -> list[Any]:
    return [
        make_ask_sections_tool(
            run_path,
            lookup,
            graph=graph,
            worker_runner=worker_runner,
            model=model,
            max_parallel_workers=max_parallel_workers,
            max_ask_sections=max_ask_sections,
            system_prompt=system_prompt,
            finding_judge=finding_judge,
            full_related_node_briefings=full_related_node_briefings,
            worker_error_policy=worker_error_policy,
            worker_pool=worker_pool,
            tool_contract_version=tool_contract_version,
        ),
        make_decide_finding_tool(run_path, graph),
        make_read_findings_tool(run_path, graph=graph, lookup=lookup),
        *lead_ledger_tools(run_path, lookup, graph),
    ]
