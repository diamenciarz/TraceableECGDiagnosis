"""Section ledger for one builder run.

One entry per section id. The file is working memory: a fork does not copy it.
A section is ``done`` only when ``finish_section`` writes its digest.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain.tools import tool

from graph_building.tool_errors import tool_error as _error
from graph_building.paths import SECTION_LEDGER_FILENAME
from graph_building.run_state import (
    FINDINGS_STORE,
    LEDGER_STORE,
    get_run_state,
    store_payload,
    thaw,
)
from graph_building.sources import coerce_sources, file_name_from_source, section_identity
from run_records.context import current_agent
from run_records.log import append_event, log_revisit, log_section_visit, read_run_log

STATUSES = ("pending", "in_progress", "done", "failed")
ANSWERS = ("found", "not_found_here")
SCHEMA_VERSION = 1
VISIT_KINDS = ("first_ask", "re_ask", "revisit", "reopen", "finish", "fail")
ASK_KINDS = frozenset({"first_ask", "re_ask", "revisit", "reopen"})
REVISIT_KINDS = frozenset({"re_ask", "revisit", "reopen"})

# One line, same length cap as a run-log result summary.
FINDING_LIMIT = 240
# Revisit and failure reasons fit a run-log argument.
REASON_LIMIT = 2000
# Plan, next step, and each open leaning. Same cap as a finding line.
HANDOFF_LINE_LIMIT = FINDING_LIMIT
# How many in-progress sections the state message names as the next write.
CURRENT_SECTION_CAP = 3
# Decisions that attach a finding to an existing graph node.
LINKED_DECISIONS = frozenset({"merged_into", "related", "conflict_resolved"})
COMMITTED_WRITE_TOOLS = frozenset({"propose_tree"})

LEDGER_TOOL_NAMES = (
    "read_ledger",
    "start_section",
    "record_answers",
    "record_conflict",
    "finish_sections",
    "fail_sections",
    "revisit_section",
    "write_handoff",
)

Lookup = Callable[[str], Any]

_PENDING_LEDGER_LOGS = threading.local()


class LedgerError(ValueError):
    """The ledger file cannot be read as the expected object."""


def ledger_path(run_path: Path) -> Path:
    return Path(run_path) / SECTION_LEDGER_FILENAME


def _blank() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "sections": {}}


def _blank_entry(section_id: str) -> dict[str, Any]:
    return {
        "section_id": section_id,
        "status": "pending",
        "node_ids": [],
        "digest": "",
        "questions": [],
        "open_conflicts": [],
        "conflict_pointers": [],
        "revisit_count": 0,
        "ask_count": 0,
        "visits": [],
        "failure_reason": "",
        "reason": "",
        "folded_into": "",
        "folded_headings": [],
    }




def normalize_question(text: str) -> str:
    """Whitespace and case folded form used to match a repeated question."""
    return " ".join(str(text or "").split()).casefold()


def _clean_question(text: str) -> str:
    return " ".join(str(text or "").split())


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("sections"), dict):
        if isinstance(payload, dict) and "sections" not in payload:
            return _blank()
        raise LedgerError(
            _error(
                "sections",
                "must be a JSON object keyed by section id",
                "an object of section entries",
            )
        )
    payload.setdefault("schema_version", SCHEMA_VERSION)
    return payload


def load_ledger(run_path: Path) -> dict[str, Any]:
    """Return the ledger from in-memory run state."""
    return _normalize_payload(store_payload(run_path, LEDGER_STORE))


def _write(run_path: Path, payload: dict[str, Any]) -> None:
    payload["schema_version"] = SCHEMA_VERSION
    state = get_run_state(run_path)
    with state.write("ledger") as tx:
        tx.replace(LEDGER_STORE, payload)


def _sections(payload: dict[str, Any]) -> dict[str, Any]:
    sections = payload.setdefault("sections", {})
    if not isinstance(sections, dict):
        raise LedgerError(
            _error("sections", "must be an object", "an object keyed by section id")
        )
    return sections


def _entry(sections: dict[str, Any], section_id: str) -> dict[str, Any] | None:
    raw = sections.get(section_id)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise LedgerError(
            _error(
                f"section {section_id}",
                "is not an object",
                "delete the file or replace that entry before writing",
            )
        )
    entry = _blank_entry(section_id)
    for key in entry:
        if key in raw:
            entry[key] = raw[key]
    entry["section_id"] = section_id
    status = str(entry.get("status") or "")
    if status not in STATUSES:
        raise LedgerError(
            _error(
                f"status of {section_id}",
                f"{status!r} is not a ledger status",
                ", ".join(STATUSES),
            )
        )
    entry["status"] = status
    entry["node_ids"] = _string_list(entry.get("node_ids"))
    entry["digest"] = str(entry.get("digest") or "")
    entry["questions"] = [dict(item) for item in entry.get("questions") or [] if isinstance(item, dict)]
    entry["open_conflicts"] = [
        dict(item) for item in entry.get("open_conflicts") or [] if isinstance(item, dict)
    ]
    entry["conflict_pointers"] = [
        dict(item) for item in entry.get("conflict_pointers") or [] if isinstance(item, dict)
    ]
    entry["visits"] = _visit_list(entry.get("visits"))
    _apply_visit_counts(entry)
    entry["failure_reason"] = str(entry.get("failure_reason") or "")
    entry["reason"] = str(entry.get("reason") or "")
    entry["folded_into"] = str(entry.get("folded_into") or "")
    entry["folded_headings"] = [
        {"section_id": str(item.get("section_id") or ""), "title": str(item.get("title") or "")}
        for item in entry.get("folded_headings") or []
        if isinstance(item, dict)
    ]
    sections[section_id] = entry
    return entry


def _visit_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    visits: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        visit = {
            "id": str(item.get("id") or "").strip(),
            "kind": str(item.get("kind") or "").strip(),
            "questions": _string_list(item.get("questions")),
            "worker_ids": _string_list(item.get("worker_ids")),
            "call_id": str(item.get("call_id") or "").strip(),
            "started_at": str(item.get("started_at") or "").strip(),
            "ended_at": str(item.get("ended_at") or "").strip(),
        }
        if item.get("turn") is not None and not isinstance(item.get("turn"), bool):
            try:
                visit["turn"] = int(item.get("turn"))
            except (TypeError, ValueError):
                pass
        visits.append(visit)
    return visits


def _next_visit_id(visits: Sequence[dict[str, Any]]) -> str:
    highest = 0
    taken: set[str] = set()
    for item in visits:
        label = str(item.get("id") or "")
        taken.add(label)
        if label.startswith("v") and label[1:].isdigit():
            highest = max(highest, int(label[1:]))
    number = highest + 1
    while f"v{number}" in taken:
        number += 1
    return f"v{number}"


def _apply_visit_counts(entry: dict[str, Any]) -> None:
    visits = entry.get("visits") or []
    if visits:
        entry["revisit_count"] = sum(
            1 for item in visits if str(item.get("kind") or "") in REVISIT_KINDS
        )
        entry["ask_count"] = sum(
            1 for item in visits if str(item.get("kind") or "") in ASK_KINDS
        )
        return
    try:
        entry["revisit_count"] = int(entry.get("revisit_count") or 0)
    except (TypeError, ValueError):
        entry["revisit_count"] = 0
    try:
        entry["ask_count"] = int(entry.get("ask_count") or 0)
    except (TypeError, ValueError):
        entry["ask_count"] = 0


def _visit_context() -> tuple[str, int | None, str | None, str | None, str | None]:
    from graph_building.progress import current_lead_turn, current_tool_call_id

    call_id = current_tool_call_id() or ""
    turn = None
    current = current_lead_turn()
    if current is not None and current[1] >= 0:
        turn = current[1]
    agent = current_agent()
    agent_id = str(agent.agent_id or "").strip() if agent is not None else ""
    parent_id = agent.parent_id if agent is not None else None
    role = agent.role if agent is not None else None
    return call_id, turn, agent_id or None, parent_id, role


def _append_visit(
    entry: dict[str, Any],
    *,
    kind: str,
    questions: Sequence[str] | None = None,
    worker_ids: Sequence[str] | None = None,
    call_id: str = "",
    turn: int | None = None,
    started_at: str = "",
    ended_at: str = "",
) -> dict[str, Any]:
    visits = entry.setdefault("visits", [])
    if not isinstance(visits, list):
        visits = []
        entry["visits"] = visits
    stamp = started_at or datetime.now(timezone.utc).isoformat()
    visit = {
        "id": _next_visit_id(visits),
        "kind": str(kind or "").strip(),
        "questions": [str(item) for item in (questions or []) if str(item).strip()],
        "worker_ids": [str(item) for item in (worker_ids or []) if str(item).strip()],
        "call_id": str(call_id or "").strip(),
        "started_at": stamp,
        "ended_at": ended_at or stamp,
    }
    if turn is not None:
        visit["turn"] = int(turn)
    visits.append(visit)
    _apply_visit_counts(entry)
    return visit


def _log_visit_event(
    run_path: Path,
    section_id: str,
    visit: dict[str, Any],
    *,
    agent_id: str | None = None,
    parent_id: str | None = None,
    role: str | None = None,
) -> None:
    def write() -> None:
        try:
            log_section_visit(
                Path(run_path),
                section_id=section_id,
                kind=str(visit.get("kind") or ""),
                questions=list(visit.get("questions") or []),
                agent_id=agent_id,
                call_id=str(visit.get("call_id") or "") or None,
                worker_ids=list(visit.get("worker_ids") or []),
                parent_id=parent_id,
                role=role,
                turn=visit.get("turn"),
            )
        except Exception:
            return

    queued = getattr(_PENDING_LEDGER_LOGS, "items", None)
    if queued is not None:
        queued.append(write)
        return
    write()


def attach_visit_workers(
    run_path: Path,
    section_id: str,
    worker_ids: Sequence[str],
    *,
    call_id: str = "",
) -> str:
    """Add worker ids to the visit for this lead call, or the latest visit."""
    wanted = [str(item).strip() for item in worker_ids if str(item).strip()]
    if not wanted:
        return ""
    section_id = str(section_id or "").strip()
    call = str(call_id or "").strip()

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        visits = got.setdefault("visits", [])
        if not isinstance(visits, list) or not visits:
            return ""
        target = None
        if call:
            for item in reversed(visits):
                if isinstance(item, dict) and str(item.get("call_id") or "") == call:
                    target = item
                    break
        if target is None:
            target = visits[-1] if isinstance(visits[-1], dict) else None
        if target is None:
            return ""
        existing = _string_list(target.get("worker_ids"))
        for worker_id in wanted:
            if worker_id not in existing:
                existing.append(worker_id)
        target["worker_ids"] = existing
        return ""

    return _with_ledger(run_path, mutate)


def ledger_visits_payload(run_path: Path) -> dict[str, Any]:
    """Compact visits per section for the viewer. Missing files are empty."""
    try:
        payload = load_ledger(run_path)
    except LedgerError:
        return {"sections": {}}
    return ledger_visits_from_payload(payload)


def ledger_visits_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        sections = _sections(payload)
    except LedgerError:
        return {"sections": {}}
    out: dict[str, Any] = {}
    for section_id in sections:
        try:
            entry = _entry(sections, str(section_id))
        except LedgerError:
            continue
        if entry is None:
            continue
        out[str(section_id)] = {
            "status": entry.get("status"),
            "revisit_count": entry.get("revisit_count") or 0,
            "ask_count": entry.get("ask_count") or 0,
            "visits": list(entry.get("visits") or []),
        }
    return {"sections": out}


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _require_id(section_id: str) -> str | None:
    if not str(section_id or "").strip():
        return _error(
            "section_id",
            "is empty",
            "a section_id from the section tools",
        )
    return None


def _require_known(section_id: str, lookup: Lookup | None) -> str | None:
    missing = _require_id(section_id)
    if missing:
        return missing
    if lookup is None:
        return None
    try:
        found = lookup(str(section_id))
    except Exception:
        found = None
    if found is None:
        shown = str(section_id).strip()
        return (
            f"Error: section_id {shown!r} is unknown. "
            "Allowed: a section_id from the section tools. "
            "Pass the section id to ask_sections."
        )
    return None


def _parse_list(value: Any, *, field: str) -> list[Any] | str:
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
                return [text]
        else:
            return [text]
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return list(value)
    return _error(field, f"got {type(value).__name__}", "a list")


def _questions(value: Any) -> list[str] | str:
    parsed = _parse_list(value, field="questions")
    if isinstance(parsed, str):
        return parsed
    questions: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        if isinstance(item, dict):
            text = _clean_question(str(item.get("question") or item.get("text") or ""))
        else:
            text = _clean_question(str(item or ""))
        if not text:
            return _error("questions", "contains an empty question", "one or more non-empty questions")
        key = text.casefold()
        if key in seen:
            return _error(
                f"question {text!r}",
                "is repeated in this call",
                "each question once",
            )
        seen.add(key)
        questions.append(text)
    return questions


def _one_line(field: str, text: str, *, limit: int, required: bool) -> str | None:
    """Return an error, or None when ``text`` is acceptable. The cleaned text is ``stripped``."""
    raw = str(text or "").strip()
    if not raw:
        if required:
            return _error(field, "is empty", f"one line of at most {limit} characters")
        return None
    if "\n" in raw or "\r" in raw or len(raw) > limit:
        return _error(
            field,
            f"is {len(raw)} characters" if len(raw) > limit else "spans more than one line",
            f"one line of at most {limit} characters",
        )
    return None


def _short_text(field: str, text: str, *, limit: int, required: bool) -> str | None:
    """Return the cleaned line, or an error string."""
    problem = _one_line(field, text, limit=limit, required=required)
    if isinstance(problem, str):
        return problem
    return str(text or "").strip()


def _reason(field: str, text: str) -> str | None:
    raw = str(text or "").strip()
    if not raw:
        return _error(field, "is empty", f"non-empty text of at most {REASON_LIMIT} characters")
    if len(raw) > REASON_LIMIT:
        return _error(
            field,
            f"is {len(raw)} characters",
            f"at most {REASON_LIMIT} characters",
        )
    return None


def _digest(text: str) -> str | None:
    raw = str(text or "").strip()
    if not raw:
        return _error("digest", "is empty", "one or two non-empty lines")
    lines = [line.strip() for line in raw.splitlines()]
    if any(not line for line in lines):
        return _error("digest", "has a blank line", "one or two non-empty lines")
    if len(lines) > 2:
        return _error("digest", f"has {len(lines)} lines", "at most two lines")
    return "\n".join(lines)


def _node_ids(value: Any) -> list[str] | str:
    parsed = _parse_list(value, field="node_ids")
    if isinstance(parsed, str):
        return parsed
    ids: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        if isinstance(item, dict):
            text = str(item.get("node_id") or item.get("id") or item.get("node") or "").strip()
        else:
            text = str(item or "").strip()
        if not text:
            return _error("node_ids", "contains an empty id", "node ids, or an empty list when the section produced none")
        if text in seen:
            continue
        seen.add(text)
        ids.append(text)
    return ids


def _find_question(questions: list[dict[str, Any]], normalized: str) -> dict[str, Any] | None:
    for item in questions:
        if normalize_question(str(item.get("question") or "")) == normalized:
            return item
    return None


def _with_ledger(run_path: Path, mutator: Callable[[dict[str, Any]], str]) -> str:
    state = get_run_state(run_path)
    previous = getattr(_PENDING_LEDGER_LOGS, "items", None)
    _PENDING_LEDGER_LOGS.items = []
    try:
        with state.write("ledger") as tx:
            try:
                payload = _normalize_payload(thaw(tx.current(LEDGER_STORE)))
            except LedgerError as exc:
                return str(exc)
            message = mutator(payload)
            if str(message).startswith("Error:"):
                return message
            tx.replace(LEDGER_STORE, payload)
        for write_log in list(_PENDING_LEDGER_LOGS.items):
            write_log()
        return message
    except LedgerError as exc:
        return str(exc)
    finally:
        _PENDING_LEDGER_LOGS.items = previous


def _require_entry(sections: dict[str, Any], section_id: str) -> dict[str, Any] | str:
    try:
        entry = _entry(sections, section_id)
    except LedgerError as exc:
        return str(exc)
    if entry is None:
        return _error(
            f"section_id {section_id!r}",
            "has no ledger entry",
            "start_section before recording answers, conflicts, a failure, or a digest",
        )
    return entry


def _source_file(section_id: str) -> str:
    name = file_name_from_source(section_id)
    if name:
        return name
    text = str(section_id or "").strip()
    if "/" in text:
        return text.split("/", 1)[0]
    return text or "unknown"


def _finding_bucket(decision: Any) -> str:
    text = str(decision or "").strip()
    if not text:
        return "undecided"
    if text == "created":
        return "created"
    if text == "rejected":
        return "rejected"
    if text in LINKED_DECISIONS:
        return "linked"
    return "linked"


def _decision_is_set(row: dict[str, Any]) -> bool:
    return bool(str(row.get("decision") or "").strip())


def _finding_rows_by_section(stored: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    findings = stored.get("findings")
    if not isinstance(findings, dict):
        return grouped
    for fid, row in findings.items():
        if not isinstance(row, dict):
            continue
        item = dict(row)
        item["id"] = str(item.get("id") or fid)
        section_id = str(item.get("section_id") or "").strip()
        if not section_id:
            continue
        grouped.setdefault(section_id, []).append(item)
    return grouped


def _has_open_question(entry: dict[str, Any]) -> bool:
    for item in entry.get("questions") or []:
        if not isinstance(item, dict):
            continue
        if not str(item.get("question") or "").strip():
            continue
        if not str(item.get("answer") or "").strip():
            return True
    return False


def _has_open_conflict(entry: dict[str, Any]) -> bool:
    for conflict in entry.get("open_conflicts") or []:
        if isinstance(conflict, dict) and _conflict_text(conflict):
            return True
    return False


def last_committed_graph_write_turn(run_path: Path) -> int | None:
    """Turn of the last lead propose_tree whose result committed nodes."""
    last: int | None = None
    try:
        rows = read_run_log(run_path)
    except OSError:
        return None
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("event") or "") != "tool_call":
            continue
        if str(row.get("tool") or "") not in COMMITTED_WRITE_TOOLS:
            continue
        if row.get("parent_id"):
            continue
        if not str(row.get("result_summary") or "").startswith("Wrote "):
            continue
        try:
            last = int(row["turn"])
        except (TypeError, ValueError, KeyError):
            continue
    return last


def last_graph_write_line(run_path: Path) -> str:
    turn = last_committed_graph_write_turn(run_path)
    if turn is None:
        return "Last graph write: none"
    return f"Last graph write: turn {turn}"


def choose_current_section_ids_from(
    ledger: dict[str, Any],
    findings: dict[str, Any],
    *,
    cap: int = CURRENT_SECTION_CAP,
) -> list[str]:
    """In-progress sections to work next: partly decided first, then ledger order."""
    try:
        sections = _sections(ledger)
    except LedgerError:
        return []
    by_section = _finding_rows_by_section(findings)
    ranked: list[tuple[int, int, str]] = []
    for index, section_id in enumerate(sections):
        try:
            entry = _entry(sections, str(section_id))
        except LedgerError:
            continue
        if entry is None:
            continue
        if str(entry.get("status") or "") != "in_progress":
            continue
        rows = by_section.get(str(section_id), [])
        undecided = [row for row in rows if not _decision_is_set(row)]
        decided = [row for row in rows if _decision_is_set(row)]
        if not undecided and not _has_open_question(entry) and not _has_open_conflict(entry):
            continue
        if undecided and decided:
            rank = 0
        elif undecided:
            rank = 1
        else:
            rank = 2
        ranked.append((rank, index, str(section_id)))
    ranked.sort()
    return [section_id for _rank, _index, section_id in ranked[: max(0, int(cap))]]


def choose_current_section_ids(
    run_path: Path,
    *,
    cap: int = CURRENT_SECTION_CAP,
) -> list[str]:
    """In-progress sections to work next: partly decided first, then ledger order."""
    try:
        return choose_current_section_ids_from(
            load_ledger(run_path),
            _load_findings(run_path),
            cap=cap,
        )
    except LedgerError:
        return []


def ready_to_finish_section_ids_from(
    ledger: dict[str, Any],
    findings: dict[str, Any],
) -> list[str]:
    """In-progress sections whose findings all have a decision, in ledger order."""
    try:
        sections = _sections(ledger)
    except LedgerError:
        return []
    by_section = _finding_rows_by_section(findings)
    ready: list[str] = []
    for section_id in sections:
        try:
            entry = _entry(sections, str(section_id))
        except LedgerError:
            continue
        if entry is None:
            continue
        if str(entry.get("status") or "") != "in_progress":
            continue
        rows = by_section.get(str(section_id), [])
        if any(not _decision_is_set(row) for row in rows):
            continue
        if not rows and (_has_open_question(entry) or _has_open_conflict(entry)):
            continue
        ready.append(str(section_id))
    return ready


def ready_to_finish_section_ids(run_path: Path) -> list[str]:
    """In-progress sections whose findings all have a decision, in ledger order."""
    try:
        return ready_to_finish_section_ids_from(load_ledger(run_path), _load_findings(run_path))
    except LedgerError:
        return []


def render_ledger_view_from(ledger: dict[str, Any], findings: dict[str, Any]) -> str:
    """Counts per source file for the injected state and read_ledger without an id."""
    try:
        sections = _sections(ledger)
    except LedgerError:
        return "Ledger: unavailable."
    if not sections:
        return "No sections."
    files: dict[str, dict[str, int]] = {}

    def bucket(file_name: str) -> dict[str, int]:
        return files.setdefault(
            file_name,
            {
                "done": 0,
                "in_progress": 0,
                "failed": 0,
                "pending": 0,
                "created": 0,
                "linked": 0,
                "rejected": 0,
                "undecided": 0,
            },
        )

    for section_id in sections:
        try:
            entry = _entry(sections, str(section_id))
        except LedgerError:
            return "Ledger: unavailable."
        if entry is None:
            continue
        row = bucket(_source_file(str(section_id)))
        status = str(entry.get("status") or "")
        if status in row:
            row[status] += 1
    stored_findings = findings.get("findings")
    if isinstance(stored_findings, dict):
        for _fid, raw in stored_findings.items():
            if not isinstance(raw, dict):
                continue
            section_id = str(raw.get("section_id") or "").strip()
            row = bucket(_source_file(section_id) if section_id else "unknown")
            row[_finding_bucket(raw.get("decision"))] += 1
    if not files:
        return "No sections."
    lines = ["Ledger:"]
    for file_name in sorted(files):
        row = files[file_name]
        sections_part = (
            f"sections done={row['done']} in_progress={row['in_progress']} "
            f"failed={row['failed']}"
        )
        if row["pending"]:
            sections_part += f" pending={row['pending']}"
        findings_part = (
            f"findings created={row['created']} linked={row['linked']} "
            f"rejected={row['rejected']} undecided={row['undecided']}"
        )
        lines.append(f"{file_name}: {sections_part}; {findings_part}")
    return "\n".join(lines)


def render_ledger_view(run_path: Path) -> str:
    """Counts per source file for the injected state and read_ledger without an id."""
    try:
        return render_ledger_view_from(load_ledger(run_path), _load_findings(run_path))
    except LedgerError:
        return "Ledger: unavailable."


def _clip_line(text: str, *, limit: int = FINDING_LIMIT) -> str:
    """One short line. Same cap as a finding. Empty input stays empty."""
    raw = " ".join(str(text or "").split())
    if len(raw) <= limit:
        return raw
    if limit <= 3:
        return raw[:limit]
    return raw[: limit - 3].rstrip() + "..."


def _blank_question(question: str) -> dict[str, Any]:
    return {
        "question": question,
        "answer": "",
        "finding": "",
        "finding_ids": [],
        "node_ids": [],
    }


def _finding_ids_value(value: Any) -> list[str] | str:
    parsed = _parse_list(value, field="finding_ids")
    if isinstance(parsed, str):
        return parsed
    ids: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        text = str(item or "").strip()
        if not text:
            return _error("finding_ids", "contains an empty id", "finding ids from ask_sections")
        if text in seen:
            continue
        seen.add(text)
        ids.append(text)
    return ids


def _load_findings(run_path: Path) -> dict[str, Any]:
    payload = store_payload(run_path, FINDINGS_STORE)
    return payload if isinstance(payload, dict) else {}


def findings_for_section(payload: dict[str, Any], section_id: str) -> list[dict[str, Any]]:
    """Findings for one section, in file order."""
    wanted = str(section_id or "")
    rows: list[dict[str, Any]] = []
    findings = payload.get("findings")
    if not isinstance(findings, dict):
        return rows
    for fid, row in findings.items():
        if not isinstance(row, dict):
            continue
        if str(row.get("section_id") or "") != wanted:
            continue
        item = dict(row)
        item["id"] = str(item.get("id") or fid)
        rows.append(item)
    return rows


def _finding_display_line(finding_id: str, row: dict[str, Any] | None) -> str:
    statement = _clip_line(str((row or {}).get("statement") or "").strip())
    decision = str((row or {}).get("decision") or "").strip() or "undecided"
    return f"{finding_id}: {statement} [{decision}]"


def undecided_finding_ids_by_section(run_path: Path) -> dict[str, list[str]]:
    """Undecided findings grouped by section_id, using findings.json decisions."""
    grouped: dict[str, list[str]] = {}
    findings = _load_findings(run_path).get("findings")
    if not isinstance(findings, dict):
        return grouped
    for fid, row in findings.items():
        if not isinstance(row, dict):
            continue
        if str(row.get("decision") or "").strip():
            continue
        section_id = str(row.get("section_id") or "").strip()
        if not section_id:
            continue
        grouped.setdefault(section_id, []).append(str(row.get("id") or fid))
    return grouped


def _conflict_text(conflict: dict[str, Any]) -> str:
    summary = " ".join(str(conflict.get("summary") or "").split())
    node_id = " ".join(str(conflict.get("node_id") or "").split())
    if node_id and summary:
        return _clip_line(f"{node_id}: {summary}")
    return _clip_line(summary or node_id)


def _nx_graph(graph: Any) -> Any:
    if graph is None:
        return None
    g = getattr(graph, "G", graph)
    if g is not None and hasattr(g, "nodes"):
        return g
    return None


def _node_on_graph(graph: Any, node_id: str) -> bool:
    if graph is None:
        return False
    has = getattr(graph, "has_node", None)
    if callable(has):
        try:
            return bool(has(node_id))
        except Exception:
            return False
    try:
        return node_id in graph
    except TypeError:
        return False


def _node_display(graph: Any, node_id: str) -> str:
    name = ""
    if graph is not None and _node_on_graph(graph, node_id):
        try:
            data = graph.nodes[node_id]
        except Exception:
            data = {}
        if isinstance(data, dict):
            name = str(data.get("Name") or "").strip()
    if name:
        return f"{node_id} ({name})"
    return node_id


def _nodes_touched(
    section_id: str,
    entry: dict[str, Any],
    finding_rows: Sequence[dict[str, Any]],
    graph: Any,
) -> list[str]:
    g = _nx_graph(graph)
    ids: list[str] = []
    seen: set[str] = set()

    def add(node_id: Any) -> None:
        text = str(node_id or "").strip()
        if not text or text in seen:
            return
        if g is not None and not _node_on_graph(g, text):
            return
        seen.add(text)
        ids.append(text)

    for node_id in entry.get("node_ids") or []:
        add(node_id)
    for row in finding_rows:
        add(row.get("target"))
        add(row.get("decision_target"))
    if g is None:
        return ids
    wanted = section_identity(section_id) or str(section_id)
    try:
        nodes_iter = g.nodes(data=True)
    except TypeError:
        return ids
    for node_id, data in nodes_iter:
        if not isinstance(data, dict):
            continue
        for source in coerce_sources(data.get("sources")):
            if source == section_id or section_identity(source) == wanted:
                add(node_id)
                break
    return ids


def render_open_work_from(
    ledger: dict[str, Any],
    findings: dict[str, Any],
    graph: Any = None,
) -> str:
    """Current sections to write next, plus sections ready for finish_sections."""
    try:
        sections = _sections(ledger)
    except LedgerError:
        return "Current sections: unavailable."
    by_section = _finding_rows_by_section(findings)
    current_ids = choose_current_section_ids_from(ledger, findings)
    ready = ready_to_finish_section_ids_from(ledger, findings)
    lines: list[str] = []
    if not current_ids:
        lines.append("Current sections: none.")
    else:
        lines.append("Current sections:")
        for section_id in current_ids:
            try:
                entry = _entry(sections, str(section_id))
            except LedgerError:
                return "Current sections: unavailable."
            if entry is None:
                continue
            rows = by_section.get(str(section_id), [])
            decided_n = sum(1 for row in rows if _decision_is_set(row))
            lines.append(
                f"{section_id} in_progress ({decided_n}/{len(rows)} findings decided)"
            )
            for item in entry.get("questions") or []:
                if str(item.get("answer") or "").strip():
                    continue
                question = _clip_line(str(item.get("question") or ""))
                if not question:
                    continue
                lines.append(f"{section_id} question: {question}")
            for conflict in entry.get("open_conflicts") or []:
                text = _conflict_text(conflict)
                if not text:
                    continue
                lines.append(f"{section_id} conflict: {text}")
            for row in rows:
                if _decision_is_set(row):
                    continue
                finding_id = str(row.get("id") or "")
                if finding_id:
                    lines.append(_finding_display_line(finding_id, row))
            nodes = _nodes_touched(str(section_id), entry, rows, graph)
            if nodes:
                shown = ", ".join(_node_display(_nx_graph(graph), node_id) for node_id in nodes)
                lines.append(f"graph nodes: {shown}")
            else:
                lines.append("graph nodes: none")
    if ready:
        lines.append("Ready to finish: " + ", ".join(ready))
    else:
        lines.append("Ready to finish: none.")
    blocking: list[str] = []
    for section_id in sections:
        try:
            entry = _entry(sections, str(section_id))
        except LedgerError:
            continue
        if entry is None or _is_terminal(entry):
            continue
        status = str(entry.get("status") or "")
        rows = by_section.get(str(section_id), [])
        needs: list[str] = []
        if _has_open_question(entry):
            needs.append("open question")
        if any(not _decision_is_set(row) for row in rows):
            needs.append("undecided finding")
        if _has_open_conflict(entry):
            needs.append("open conflict")
        if status == "in_progress" and not needs:
            needs.append("answered, call finish_sections")
        if status == "done" and not needs:
            needs.append("no digest")
        blocking.append(f"{section_id} {status}: " + ", ".join(needs or ["not started"]))
    if blocking:
        lines.append("Blocking closure:")
        lines.extend(blocking[:BLOCKING_CLOSURE_LINES])
        if len(blocking) > BLOCKING_CLOSURE_LINES:
            lines.append(f"... and {len(blocking) - BLOCKING_CLOSURE_LINES} more.")
    else:
        lines.append("Blocking closure: none.")
    return "\n".join(lines)


def render_open_work(run_path: Path, graph: Any = None) -> str:
    """Current sections to write next, plus sections ready for finish_sections.

    A finding is undecided when the findings store has an empty decision, the
    same rule ``finish_section`` uses. No model call.
    """
    try:
        return render_open_work_from(load_ledger(run_path), _load_findings(run_path), graph)
    except LedgerError:
        return "Current sections: unavailable."


HEADING_ONLY = "heading_only"
# The open-work view lists at most this many blocking sections, so a fresh run does not list every pending one.
BLOCKING_CLOSURE_LINES = 20


def heading_only_folds(documents: Sequence[Any]) -> list[dict[str, str]]:
    """Allowed sections whose body is empty (the title only), each with the section it folds into.

    The neighbour is the next allowed section of the same source and version that has text
    (D-B7: the empty heading joins that section's question; no worker is dispatched for it).
    """
    from graph_building.quote_spans import record_from_document

    records = [record_from_document(item) for item in documents]
    records = [record for record in records if record is not None and record.section_id]
    folds: list[dict[str, str]] = []
    for index, record in enumerate(records):
        if str(record.text or "").strip():
            continue
        prefix = record.section_id.rsplit("/", 1)[0]
        into = next(
            (
                later.section_id
                for later in records[index + 1 :]
                if later.section_id.rsplit("/", 1)[0] == prefix and str(later.text or "").strip()
            ),
            "",
        )
        folds.append({"section_id": record.section_id, "title": str(record.section or ""), "into": into})
    return folds


def seed_ledger(
    run_path: Path,
    allowed_section_ids: Sequence[str],
    *,
    folds: Sequence[dict[str, str]] | None = None,
) -> list[str]:
    """Give every allowed section without an entry a ``pending`` entry. Never touches an entry, except that a ``heading_only`` entry that is not ``done`` is set back to ``done``.

    A heading-only section named in ``folds`` is created ``done`` with reason ``heading_only``
    and no worker call; its title is recorded on the neighbour it folds into. Safe on a fresh
    run, a fork and a continuation. Returns the ids it created.
    """
    by_id = {str(item["section_id"]): item for item in (folds or [])}
    wanted = [str(item).strip() for item in allowed_section_ids if str(item).strip()]
    existing = _sections(load_ledger(run_path))
    missing = [sid for sid in dict.fromkeys(wanted) if sid not in existing]
    broken = [
        sid
        for sid, entry in existing.items()
        if isinstance(entry, dict)
        and entry.get("reason") == HEADING_ONLY
        and entry.get("status") != "done"
    ]
    if not missing and not broken:
        return []
    created: list[str] = []

    def mutate(payload: dict[str, Any]) -> str:
        sections = _sections(payload)
        for sid in broken:
            sections[sid]["status"] = "done"
            sections[sid]["failure_reason"] = ""
        for sid in missing:
            if sid not in sections:
                sections[sid] = _blank_entry(sid)
                created.append(sid)
        for sid in created:
            fold = by_id.get(sid)
            if fold is None:
                continue
            target = str(fold.get("into") or "")
            entry = sections[sid]
            entry["status"] = "done"
            entry["reason"] = HEADING_ONLY
            entry["folded_into"] = target
            entry["digest"] = (
                f"Heading only, no text: {fold.get('title') or sid}."
                + (f" Folded into {target}." if target else "")
            )
            if target in created:
                sections[target]["folded_headings"].append(
                    {"section_id": sid, "title": str(fold.get("title") or "")}
                )
        return f"Seeded {len(created)} sections."

    message = _with_ledger(run_path, mutate)
    if message.startswith("Error:"):
        raise LedgerError(message)
    return created


def _is_terminal(entry: dict[str, Any] | None) -> bool:
    if entry is None:
        return False
    status = str(entry.get("status") or "")
    if status == "done":
        return bool(str(entry.get("digest") or "").strip())
    if status == "failed":
        return bool(str(entry.get("failure_reason") or "").strip())
    return False


def open_section_ids(run_path: Path, allowed_section_ids: Sequence[str]) -> list[str]:
    """Allowed ids that are not terminal: done with a digest, or failed with a reason."""
    sections = _sections(load_ledger(run_path))
    ids = [str(item).strip() for item in allowed_section_ids if str(item).strip()]
    return [sid for sid in dict.fromkeys(ids) if not _is_terminal(_entry(sections, sid))]


def read_entry(run_path: Path, section_id: str, lookup: Lookup | None = None) -> str:
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    try:
        payload = load_ledger(run_path)
        entry = _entry(_sections(payload), str(section_id).strip())
    except LedgerError as exc:
        return str(exc)
    if entry is None:
        return _error(
            f"section_id {section_id!r}",
            "has no ledger entry",
            "start_section to record questions",
        )
    stored = _load_findings(run_path)
    findings = []
    for row in findings_for_section(stored, str(section_id).strip()):
        findings.append(
            {
                "id": row.get("id"),
                "statement": row.get("statement") or "",
                "decision": str(row.get("decision") or "").strip() or "undecided",
            }
        )
    payload = dict(entry)
    payload["findings"] = findings
    payload["finding_lines"] = [
        _finding_display_line(str(row["id"]), row) for row in findings_for_section(stored, str(section_id).strip())
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def start_section(
    run_path: Path,
    section_id: str,
    questions: Any,
    lookup: Lookup | None = None,
) -> str:
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    asked = _questions(questions)
    if isinstance(asked, str):
        return asked
    if not asked:
        return _error(
            "questions",
            "is empty",
            "at least one question to answer for this section",
        )

    def mutate(payload: dict[str, Any]) -> str:
        sections = _sections(payload)
        current = _entry(sections, section_id)
        if current is None:
            current = _blank_entry(section_id)
            sections[section_id] = current
        status = current["status"]
        if status == "done":
            return _error(
                "status",
                "is done",
                "revisit_section with a reason and at least one new question",
            )
        if status == "in_progress":
            return _error(
                "status",
                "is in_progress",
                "record_answers, record_conflict, finish_sections, or fail_sections",
            )
        clash = _duplicate_questions(current["questions"], asked)
        if clash:
            return clash
        for question in asked:
            current["questions"].append(_blank_question(question))
        current["status"] = "in_progress"
        current["failure_reason"] = ""
        call_id, turn, agent_id, parent_id, role = _visit_context()
        kind = "reopen" if status == "failed" else "first_ask"
        visit = _append_visit(
            current, kind=kind, questions=asked, call_id=call_id, turn=turn
        )
        _log_visit_event(
            run_path, section_id, visit, agent_id=agent_id, parent_id=parent_id, role=role
        )
        return f"Started {section_id}. Status is in_progress. Questions: {len(asked)}."

    return _with_ledger(run_path, mutate)


def _duplicate_questions(existing: Sequence[dict[str, Any]], questions: Sequence[str]) -> str | None:
    have = {normalize_question(str(item.get("question") or "")) for item in existing}
    for question in questions:
        if normalize_question(question) in have:
            return _error(
                f"question {question!r}",
                "was already asked of this section",
                "a new question, or record_answers for the question already asked",
            )
    return None


def record_answers(
    run_path: Path,
    section_id: str,
    answers: Any,
    lookup: Lookup | None = None,
) -> str:
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    parsed = _parse_list(answers, field="answers")
    if isinstance(parsed, str):
        return parsed
    if not parsed:
        return _error("answers", "is empty", "one object per question")
    cleaned: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in parsed:
        if not isinstance(item, dict):
            return _error("answers", "each answer must be an object", "question, answer, and finding when found")
        question = _clean_question(str(item.get("question") or ""))
        if not question:
            return _error("question", "is empty", "the question text this answer responds to")
        key = question.casefold()
        if key in seen:
            return _error(
                f"question {question!r}",
                "was already asked in this call",
                "each question once",
            )
        seen.add(key)
        answer = str(item.get("answer") or item.get("status") or "").strip()
        if answer not in ANSWERS:
            return _error(
                "answer",
                f"{answer!r} is not an answer",
                "found, or not_found_here",
            )
        finding = str(item.get("finding") or "")
        raw_ids = item.get("finding_ids")
        if raw_ids is None:
            raw_ids = item.get("findings")
        finding_ids = _finding_ids_value(raw_ids if raw_ids is not None else [])
        if isinstance(finding_ids, str):
            return finding_ids
        if answer == "found":
            if finding_ids:
                finding_text = ""
            else:
                short = _short_text("finding", finding, limit=FINDING_LIMIT, required=True)
                if isinstance(short, str) and short.startswith("Error:"):
                    return short
                finding_text = short or ""
        else:
            if str(finding).strip():
                return _error(
                    "finding",
                    "is set for not_found_here",
                    "omit finding when the answer is not_found_here",
                )
            if finding_ids:
                return _error(
                    "finding_ids",
                    "is set for not_found_here",
                    "omit finding_ids when the answer is not_found_here",
                )
            finding_text = ""
        cleaned.append(
            {
                "question": question,
                "answer": answer,
                "finding": finding_text,
                "finding_ids": finding_ids,
            }
        )

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        if got["status"] != "in_progress":
            return _error(
                "status",
                f"is {got['status']}",
                "record_answers while status is in_progress. start_section or revisit_section first",
            )
        for item in cleaned:
            prior = _find_question(got["questions"], normalize_question(item["question"]))
            if prior is None:
                got["questions"].append(item)
                continue
            if str(prior.get("answer") or "").strip():
                return _error(
                    f"question {item['question']!r}",
                    "was already asked of this section",
                    "a question that does not already have an answer",
                )
            prior["answer"] = item["answer"]
            prior["finding"] = item["finding"]
            prior["finding_ids"] = list(item["finding_ids"])
        return f"Recorded {len(cleaned)} answer(s) for {section_id}."

    return _with_ledger(run_path, mutate)


def record_conflict(
    run_path: Path,
    section_id: str,
    summary: str,
    node_id: str = "",
    lookup: Lookup | None = None,
) -> str:
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    text = _short_text("summary", summary, limit=FINDING_LIMIT, required=True)
    if isinstance(text, str) and text.startswith("Error:"):
        return text
    node = str(node_id or "").strip()
    if node and _one_line("node_id", node, limit=FINDING_LIMIT, required=True):
        return _error("node_id", "is not one short line", f"a node id of at most {FINDING_LIMIT} characters, or empty")

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        if got["status"] == "failed":
            return _error(
                "status",
                "is failed",
                "start_section again before recording a conflict",
            )
        conflict_id = _next_conflict_id(got["open_conflicts"])
        got["open_conflicts"].append(
            {"id": conflict_id, "summary": text, "node_id": node}
        )
        return f"Recorded open conflict {conflict_id} on {section_id}."

    return _with_ledger(run_path, mutate)


def _next_conflict_id(conflicts: Sequence[dict[str, Any]]) -> str:
    taken: set[str] = set()
    highest = 0
    for item in conflicts:
        label = str(item.get("id") or "")
        taken.add(label)
        if label.startswith("c") and label[1:].isdigit():
            highest = max(highest, int(label[1:]))
    number = highest + 1
    while f"c{number}" in taken:
        number += 1
    return f"c{number}"


def finish_section(
    run_path: Path,
    section_id: str,
    node_ids: Any,
    digest: str,
    lookup: Lookup | None = None,
) -> str:
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    nodes = _node_ids(node_ids)
    if isinstance(nodes, str):
        return nodes
    text = _digest(digest)
    if isinstance(text, str) and text.startswith("Error:"):
        return text

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        if got["status"] != "in_progress":
            return _error(
                "status",
                f"is {got['status']}",
                "finish_sections only from in_progress, and it is the only call that sets done",
            )
        got["status"] = "done"
        got["node_ids"] = nodes
        got["digest"] = text
        got["failure_reason"] = ""
        call_id, turn, agent_id, parent_id, role = _visit_context()
        visit = _append_visit(got, kind="finish", call_id=call_id, turn=turn)
        _log_visit_event(
            run_path, section_id, visit, agent_id=agent_id, parent_id=parent_id, role=role
        )
        shown = ", ".join(nodes) if nodes else "none"
        return f"Finished {section_id}. Status is done. Nodes: {shown}."

    return _with_ledger(run_path, mutate)


def add_closed_section_nodes(
    run_path: Path,
    section_id: str,
    node_ids: Sequence[str],
) -> str | None:
    """Union node_ids onto a done or failed section. Return a note, or None."""
    section_id = str(section_id or "").strip()
    wanted: list[str] = []
    seen: set[str] = set()
    for item in node_ids or []:
        name = str(item or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        wanted.append(name)
    if not section_id:
        return None
    try:
        payload = load_ledger(run_path)
    except LedgerError:
        return None
    entry = payload.get("sections", {}).get(section_id)
    if not isinstance(entry, dict):
        return None
    if str(entry.get("status") or "") not in {"done", "failed"}:
        return None

    def mutate(current: dict[str, Any]) -> str:
        got = _require_entry(_sections(current), section_id)
        if isinstance(got, str):
            return got
        if got["status"] not in {"done", "failed"}:
            return _error(
                "status",
                f"is {got['status']}",
                "add nodes only on a done or failed section",
            )
        existing = _string_list(got.get("node_ids"))
        for name in wanted:
            if name not in existing:
                existing.append(name)
        got["node_ids"] = existing
        shown = ", ".join(existing) if existing else "none"
        return f"Updated closed section {section_id}. Nodes: {shown}."

    return _with_ledger(run_path, mutate)


def fail_section(
    run_path: Path,
    section_id: str,
    reason: str,
    lookup: Lookup | None = None,
) -> str:
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    why = _reason("reason", reason)
    if why:
        return why
    cleaned = str(reason).strip()

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        if got["status"] == "done":
            return _error(
                "status",
                "is done",
                "leave it done, or revisit_section with a reason and new questions. fail_sections does not change a done section",
            )
        if got["status"] not in {"pending", "in_progress"}:
            return _error(
                "status",
                f"is {got['status']}",
                "fail_sections from pending or in_progress",
            )
        got["status"] = "failed"
        got["failure_reason"] = cleaned
        call_id, turn, agent_id, parent_id, role = _visit_context()
        visit = _append_visit(got, kind="fail", call_id=call_id, turn=turn)
        _log_visit_event(
            run_path, section_id, visit, agent_id=agent_id, parent_id=parent_id, role=role
        )
        return f"Failed {section_id}."

    return _with_ledger(run_path, mutate)


def _ledger_batch_row(section_id: str, message: str) -> dict[str, Any]:
    text = str(message or "").strip()
    if text.startswith("Error:") or text.startswith("ArithmeticError"):
        return {"section_id": section_id, "ok": False, "error": text}
    return {"section_id": section_id, "ok": True, "message": text}


def _parse_finish_section_items(items: Any) -> list[dict[str, Any]] | str:
    if isinstance(items, str):
        text = items.strip()
        if not text:
            return _error("items", "is empty", "one or more objects with section_id, node_ids, and digest")
        try:
            items = json.loads(text)
        except json.JSONDecodeError:
            return _error("items", "is not valid JSON", "a list of objects with section_id, node_ids, and digest")
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return _error("items", f"got {type(items).__name__}", "a list of objects with section_id, node_ids, and digest")
    parsed: list[dict[str, Any]] = []
    for index, raw in enumerate(items):
        if not isinstance(raw, dict):
            return _error(f"items[{index}]", f"got {type(raw).__name__}", "an object with section_id, node_ids, and digest")
        section_id = str(raw.get("section_id") or "").strip()
        if not section_id:
            return _error(f"items[{index}].section_id", "is empty", "a section id")
        parsed.append(
            {
                "section_id": section_id,
                "node_ids": raw.get("node_ids"),
                "digest": str(raw.get("digest") or ""),
            }
        )
    if not parsed:
        return _error("items", "is empty", "one or more objects with section_id, node_ids, and digest")
    return parsed


def _parse_fail_items(items: Any) -> list[dict[str, str]] | str:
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
    items: Any,
    lookup: Lookup | None = None,
) -> str:
    """Close multiple in-progress sections in one call."""
    parsed = _parse_finish_section_items(items)
    if isinstance(parsed, str):
        return parsed
    results = [
        _ledger_batch_row(
            row["section_id"],
            finish_section(run_path, row["section_id"], row["node_ids"], row["digest"], lookup),
        )
        for row in parsed
    ]
    return json.dumps({"results": results}, ensure_ascii=False)


def fail_sections(
    run_path: Path,
    items: Any,
    lookup: Lookup | None = None,
) -> str:
    """Fail multiple sections in one call."""
    parsed = _parse_fail_items(items)
    if isinstance(parsed, str):
        return parsed
    results = [
        _ledger_batch_row(
            row["section_id"],
            fail_section(run_path, row["section_id"], row["reason"], lookup),
        )
        for row in parsed
    ]
    return json.dumps({"results": results}, ensure_ascii=False)


def reopen_failed_section(
    run_path: Path,
    section_id: str,
    questions: Any = None,
    lookup: Lookup | None = None,
) -> str:
    """Move a failed section back to in_progress. Optional new questions are appended."""
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    asked = _questions(questions) if questions else []
    if isinstance(asked, str):
        return asked

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        if got["status"] != "failed":
            return _error(
                "status",
                f"is {got['status']}",
                "ask_sections reopens a failed section; finish_sections or fail_sections otherwise",
            )
        if asked:
            clash = _duplicate_questions(got["questions"], asked)
            if clash:
                return clash
            for question in asked:
                got["questions"].append(_blank_question(question))
        got["status"] = "in_progress"
        got["failure_reason"] = ""
        call_id, turn, agent_id, parent_id, role = _visit_context()
        visit = _append_visit(
            got, kind="reopen", questions=asked, call_id=call_id, turn=turn
        )
        _log_visit_event(
            run_path, section_id, visit, agent_id=agent_id, parent_id=parent_id, role=role
        )
        extra = f" New questions: {len(asked)}." if asked else ""
        return f"Reopened {section_id}. Status is in_progress.{extra}"

    return _with_ledger(run_path, mutate)


def append_questions(
    run_path: Path,
    section_id: str,
    questions: Any,
    lookup: Lookup | None = None,
) -> str:
    """Add follow-up questions to an in-progress section."""
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    asked = _questions(questions)
    if isinstance(asked, str):
        return asked
    if not asked:
        return _error("questions", "is empty", "at least one new question")

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        if got["status"] != "in_progress":
            return _error(
                "status",
                f"is {got['status']}",
                "append questions while status is in_progress",
            )
        clash = _duplicate_questions(got["questions"], asked)
        if clash:
            return clash
        for question in asked:
            got["questions"].append(_blank_question(question))
        call_id, turn, agent_id, parent_id, role = _visit_context()
        visit = _append_visit(
            got, kind="re_ask", questions=asked, call_id=call_id, turn=turn
        )
        _log_visit_event(
            run_path, section_id, visit, agent_id=agent_id, parent_id=parent_id, role=role
        )
        return f"Added {len(asked)} question(s) to {section_id}."

    return _with_ledger(run_path, mutate)


def _agent_ids(agent_id: str | None) -> tuple[str, str | None, str | None] | str:
    context = current_agent()
    chosen = str(agent_id or "").strip()
    if not chosen and context is not None:
        chosen = str(context.agent_id or "").strip()
        if not chosen:
            return _error(
                "agent_id",
                "is empty",
                "pass agent_id, or call revisit_section from a bound agent",
            )
        return chosen, context.parent_id, context.role
    if not chosen:
        return _error(
            "agent_id",
            "is empty",
            "pass agent_id, or call revisit_section from a bound agent",
        )
    parent_id = None
    role = None
    if context is not None and chosen == str(context.agent_id or "").strip():
        parent_id = context.parent_id
        role = context.role
    return chosen, parent_id, role


def revisit_section(
    run_path: Path,
    section_id: str,
    reason: str,
    questions: Any,
    lookup: Lookup | None = None,
    agent_id: str | None = None,
) -> str:
    section_id = str(section_id or "").strip()
    unknown = _require_known(section_id, lookup)
    if unknown:
        return unknown
    why = _reason("reason", reason)
    if why:
        return why
    asked = _questions(questions)
    if isinstance(asked, str):
        return asked
    if not asked:
        return _error(
            "questions",
            "is empty",
            "at least one new question",
        )
    cleaned_reason = str(reason).strip()
    stored: dict[str, Any] = {}

    def mutate(payload: dict[str, Any]) -> str:
        got = _require_entry(_sections(payload), section_id)
        if isinstance(got, str):
            return got
        if got.get("reason") == HEADING_ONLY:
            return _error(
                f"section_id {section_id!r}",
                "is a heading-only section with no text",
                f"ask about {got.get('folded_into') or 'the section it folds into'} instead",
            )
        if got["status"] != "done":
            return _error(
                "status",
                f"is {got['status']}",
                "revisit_section only when status is done",
            )
        clash = _duplicate_questions(got["questions"], asked)
        if clash:
            return clash
        identity = _agent_ids(agent_id)
        if isinstance(identity, str):
            return identity
        stored["identity"] = identity
        for question in asked:
            got["questions"].append(_blank_question(question))
        got["status"] = "in_progress"
        got["failure_reason"] = ""
        call_id, turn, _agent_id, _parent, _role = _visit_context()
        visit = _append_visit(
            got, kind="revisit", questions=asked, call_id=call_id, turn=turn
        )
        stored["visit"] = visit
        stored["revisit_count"] = got["revisit_count"]
        return (
            f"Reopened {section_id}. Status is in_progress. "
            f"Revisits: {got['revisit_count']}. New questions: {len(asked)}."
        )

    message = _with_ledger(run_path, mutate)
    if str(message).startswith("Error:"):
        return message
    chosen_agent, parent_id, role = stored.get("identity") or ("", None, None)
    try:
        log_revisit(
            Path(run_path),
            section_id=section_id,
            reason=cleaned_reason,
            questions=asked,
            agent_id=chosen_agent,
            parent_id=parent_id,
            role=role,
        )
        visit = stored.get("visit")
        if isinstance(visit, dict):
            _log_visit_event(
                Path(run_path),
                section_id,
                visit,
                agent_id=chosen_agent,
                parent_id=parent_id,
                role=role,
            )
    except ValueError as exc:
        return _error("revisit", str(exc), "a section id, a reason, questions, and an agent id")
    return message


def _quoted_section_ids(entry: dict[str, Any]) -> list[str]:
    quotes = entry.get("quotes")
    if isinstance(quotes, dict):
        quotes = [quotes]
    if not isinstance(quotes, list):
        return []
    ids: list[str] = []
    seen: set[str] = set()
    for quote in quotes:
        if not isinstance(quote, dict):
            continue
        section_id = str(quote.get("section_id") or "").strip()
        if not section_id or section_id in seen:
            continue
        seen.add(section_id)
        ids.append(section_id)
    return ids


def note_resolved_conflict(run_path: Path, entry: dict[str, Any]) -> str | None:
    """Point each quoted section at a written conflict entry, and close a match.

    Returns an error string when the ledger cannot be updated. Returns None
    when there is nothing to record or the pointers were written. Does nothing
    unless ``entry`` is a ``source_conflict_resolved`` row with an id.
    """
    if not isinstance(entry, dict):
        return None
    if str(entry.get("type") or "") != "source_conflict_resolved":
        return None
    entry_id = str(entry.get("entry_id") or "").strip()
    node_id = str(entry.get("node") or "").strip()
    if not entry_id:
        return None
    section_ids = _quoted_section_ids(entry)
    if not section_ids:
        return None
    root = Path(run_path)
    path = ledger_path(root)

    def mutate(payload: dict[str, Any]) -> str:
        sections = _sections(payload)
        for section_id in section_ids:
            current = _entry(sections, section_id)
            if current is None:
                current = _blank_entry(section_id)
                sections[section_id] = current
            pointers = current["conflict_pointers"]
            already = any(
                str(pointer.get("entry_id") or "") == entry_id
                and str(pointer.get("node_id") or "") == node_id
                for pointer in pointers
            )
            if not already:
                pointers.append({"entry_id": entry_id, "node_id": node_id})
            if node_id:
                current["open_conflicts"] = [
                    conflict
                    for conflict in current["open_conflicts"]
                    if str(conflict.get("node_id") or "") != node_id
                ]
        return f"Pointed {len(section_ids)} section(s) at {entry_id}."

    message = _with_ledger(root, mutate)
    if str(message).startswith("Error:"):
        return message
    return None


def _cleaned_line(field: str, text: str) -> tuple[str, None] | tuple[None, str]:
    """Return ``(line, None)`` or ``(None, error)``."""
    problem = _one_line(field, text, limit=HANDOFF_LINE_LIMIT, required=True)
    if problem:
        return None, problem
    return str(text or "").strip(), None


def _open_leanings(value: Any) -> list[str] | str:
    allowed = (
        "a non-empty list of non-empty one-line strings of at most "
        f"{HANDOFF_LINE_LIMIT} characters, or [\"none\"] when nothing is open"
    )
    if value is None or value == "" or value == []:
        return _error("open_leanings", "is empty", allowed)
    if not isinstance(value, list):
        return _error("open_leanings", f"got {type(value).__name__}", allowed)
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            return _error("open_leanings", f"contains {type(item).__name__}", allowed)
        problem = _one_line("open_leanings", item, limit=HANDOFF_LINE_LIMIT, required=True)
        if problem:
            if "is empty" in problem:
                return _error("open_leanings", "contains an empty item", allowed)
            return problem
        cleaned.append(item.strip())
    return cleaned


def _handoff_rows(payload: dict[str, Any]) -> list[Any] | str:
    raw = payload.get("handoffs", [])
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        return _error(
            "handoffs",
            "must be a list",
            "a list of hand-off notes, or delete the handoffs key before writing",
        )
    payload["handoffs"] = raw
    return raw


def _next_handoff_sequence(rows: Sequence[Any]) -> int:
    highest = 0
    for item in rows:
        if not isinstance(item, dict):
            continue
        try:
            number = int(item.get("sequence") or 0)
        except (TypeError, ValueError):
            continue
        highest = max(highest, number)
    return highest + 1


def write_handoff(run_path: Path, plan: str, next_step: str, open_leanings: Any) -> str:
    """Append one hand-off note under the run lock. Empty fields return an error."""
    cleaned_plan, plan_error = _cleaned_line("plan", plan)
    if plan_error:
        return plan_error
    cleaned_step, step_error = _cleaned_line("next_step", next_step)
    if step_error:
        return step_error
    leanings = _open_leanings(open_leanings)
    if isinstance(leanings, str):
        return leanings
    written_at = datetime.now(timezone.utc).isoformat()
    stored: dict[str, Any] = {}

    def mutate(payload: dict[str, Any]) -> str:
        rows = _handoff_rows(payload)
        if isinstance(rows, str):
            return rows
        sequence = _next_handoff_sequence(rows)
        rows.append(
            {
                "plan": cleaned_plan,
                "next_step": cleaned_step,
                "open_leanings": list(leanings),
                "written_at": written_at,
                "sequence": sequence,
            }
        )
        stored["sequence"] = sequence
        return f"Recorded hand-off {sequence}."

    message = _with_ledger(run_path, mutate)
    if str(message).startswith("Error:"):
        return message
    append_event(
        Path(run_path),
        {"event": "handoff_written", "sequence": stored.get("sequence")},
    )
    return message


def latest_handoff(run_path: Path) -> dict[str, Any] | None:
    """The last stored hand-off note, or None when the ledger has none."""
    try:
        payload = load_ledger(run_path)
    except LedgerError:
        return None
    rows = payload.get("handoffs")
    if not isinstance(rows, list):
        return None
    for item in reversed(rows):
        if isinstance(item, dict):
            return item
    return None


def render_handoff(entry: dict[str, Any]) -> str:
    """Plain text placed in context after a reset."""
    data = entry or {}
    plan = str(data.get("plan") or "").strip() or "-"
    step = str(data.get("next_step") or "").strip() or "-"
    raw = data.get("open_leanings")
    lines: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            text = str(item or "").strip()
            if text:
                lines.append(f"- {text}")
    leaning_block = "\n".join(lines) if lines else "- none"
    return (
        "Hand-off note written before the context reset:\n"
        f"Plan: {plan}\n"
        f"Next step: {step}\n"
        "Open leanings:\n"
        f"{leaning_block}"
    )


def get_ledger_tools(
    run_path: Path,
    *,
    lookup: Lookup | None = None,
    agent_id: str | None = None,
) -> list[Any]:
    """LangChain tools for the section ledger of one run."""
    root = Path(run_path)
    bound_agent_id = str(agent_id or "").strip() or None

    @tool("read_ledger")
    def read_ledger(section_id: str = "") -> str:
        """Read the section ledger.

        Omit section_id for counts per source file. Pass a section_id for that
        entry: status, node ids, digest, questions and answers, finding ids,
        open conflicts, conflict pointers, and the revisit count.
        """
        chosen = str(section_id or "").strip()
        if not chosen:
            return render_ledger_view(root)
        return read_entry(root, chosen, lookup)

    @tool("start_section")
    def start_section_tool(section_id: str, questions: list) -> str:
        """Start one section and record the questions to answer.

        Status becomes in_progress. A done section stays done until it is
        revisited with a reason and new questions. A question already asked
        of this section is rejected.
        """
        return start_section(root, section_id, questions, lookup)

    @tool("record_answers")
    def record_answers_tool(section_id: str, answers: list) -> str:
        """Record an answer for each question on one in-progress section.

        Each answer has question, and either found with finding_ids (or a short
        finding) or not_found_here. A question that is not on the section yet is
        recorded as asked. A question already answered is rejected.
        """
        return record_answers(root, section_id, answers, lookup)

    @tool("record_conflict")
    def record_conflict_tool(section_id: str, summary: str, node_id: str = "") -> str:
        """Record an unresolved conflict on one section.

        summary is one short line. node_id is the graph node it concerns, when
        there is one. The conflict stays open until a resolution names that node.
        """
        return record_conflict(root, section_id, summary, node_id, lookup)

    @tool("finish_sections")
    def finish_sections_tool(items: list) -> str:
        """Mark in-progress sections done.

        Each item needs section_id, node_ids, and digest. This is the only call
        that sets done. Returns one result per item.
        """
        return finish_sections(root, items, lookup)

    @tool("fail_sections")
    def fail_sections_tool(items: list) -> str:
        """Mark pending or in-progress sections failed and store each reason.

        A done section is unchanged. Call ask_sections on a failed section with
        no questions or the same question to reopen it and reuse cached findings.
        Returns one result per item.
        """
        return fail_sections(root, items, lookup)

    @tool("revisit_section")
    def revisit_section_tool(
        section_id: str,
        reason: str,
        questions: list,
        agent_id: str = "",
    ) -> str:
        """Re-open a done section with a reason and at least one new question.

        The reason and the new questions are written to the run log. ask_sections
        returns a cached result for a question already asked of this section.
        Direct revisit_section still rejects a repeated question. Pass agent_id
        when the caller has one. Otherwise the bound agent is used.
        """
        chosen = str(agent_id or "").strip() or bound_agent_id
        return revisit_section(
            root,
            section_id,
            reason,
            questions,
            lookup,
            chosen,
        )

    @tool("write_handoff")
    def write_handoff_tool(plan: str, next_step: str, open_leanings: list) -> str:
        """Record the current plan, the next step, and the open leanings before a context reset.

        plan and next_step are one line each. open_leanings is a non-empty list of
        one-line strings. Pass ["none"] when nothing is open.
        """
        return write_handoff(root, plan, next_step, open_leanings)

    return [
        read_ledger,
        start_section_tool,
        record_answers_tool,
        record_conflict_tool,
        finish_sections_tool,
        fail_sections_tool,
        revisit_section_tool,
        write_handoff_tool,
    ]
