"""Read-only run tree over existing run records (Inspector B2, extended in B4).

Reads files only. Never writes. Imports nothing above the kernel. The
``Run → Phase → Agent → Call`` tree is computed at read time and is never
stored. Events and summaries carry ids, counts, status, and cost only.

``read_run`` picks the adapter from the folder itself: a ``run_manifest.json``
kind (``kb_build``, ``mapping_lead``, ``evaluation_job``, ``case_session``)
uses the shared manifest-run adapter; otherwise a reasoning folder (markers)
or a cost-only folder. Listing is source-scoped in the app layer, so marker
and cost-only rows are not invented under a foreign root.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ecgpipeline.jsonl import read_jsonl_dicts
from ecgpipeline.worker_threads import worker_id_from_dir_name
from run_records.log import SUMMARY_LIMIT
from run_records.money import cost_row_role, row_cost_usd, sum_row_cost_usd
from ecgpipeline.atomic_io import read_text_locked
from run_records.names import (
    STEP_MESSAGES_FILENAME,
    STEP_RECORD_FILENAME,
    STEPS_DIRNAME,
    CONTINUATION_FILENAME,
    COST_LOG_FILENAME,
    MANIFEST_FILENAME,
    PROGRESS_FILENAME,
    RUN_LOG_FILENAME,
    WORKERS_LOG_FILENAME,
)
from run_records.workers_log import fold_cache_hits, fold_worker_events, is_subagent_row

RUN_KIND_REASONING = "reasoning"
REASONING_PHASE_ID = "reasoning"

# Manifest kinds share one adapter. Listing of these kinds is source-scoped
# and only includes folders that actually contain ``run_manifest.json``.
MANIFEST_RUN_KINDS = frozenset(
    {"kb_build", "mapping_lead", "evaluation_job", "case_session"}
)
KB_BUILD_LEAD_ID = "builder"
FINDING_CHECK_ROLE = "finding_check"
GRAPH_OUTPUT_NAME = "Graph.graphml"

# Source prefix of a child run id → kind stored on ``RunRef``.
_SOURCE_KIND = {
    "build": "kb_build",
    "reasoning": "reasoning",
    "evaluation": "evaluation_job",
    "mapping": "mapping",
    "mapping-lead": "mapping_lead",
    "case": "case_session",
}

WORKERS_DIRNAME = "workers"
WORKERS_INDEX_FILENAME = "index.json"

# Inspector payloads cap stop reasons and error strings to the same length as
# run-log result summaries (`run_records.log.SUMMARY_LIMIT`). Render as plain
# text, never HTML or markdown.
TEXT_CAP = SUMMARY_LIMIT
DEFAULT_CALL_PAGE_SIZE = 50
MAX_CALL_PAGE_SIZE = 200

_RUN_DIR_MARKERS = (
    CONTINUATION_FILENAME,
    PROGRESS_FILENAME,
)

_AGENT_VERSION_RE = re.compile(r"^V\d+$")
_KNOWN_STATUSES = frozenset({"completed", "stopped", "failed", "running", "ready", "continuing"})
_KNOWN_STOP_STATUSES = frozenset({"stopped", "failed"})
_COST_STOP_MARK = "cost limit"
_COST_UNSET = object()

_LEAD_ROLES = frozenset({"lead", "builder"})
_WORKER_STATE_FROM_KIND = {
    "started": "running",
    "question": "suspended",
    "resumed": "running",
    "result": "finished",
    "error": "error",
}

# Document files referenced by path only; contents are never read.
_INPUT_DOCUMENTS = {
    "case.json": "case",
}
_OUTPUT_DOCUMENTS = {
    "report.md": "report",
    "report.json": "report",
    "diagnosis_ledger.json": "ledger",
    "evidence.json": "evidence",
}


@dataclass(frozen=True, slots=True)
class Tokens:
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    total: int = 0


@dataclass(frozen=True, slots=True)
class DocumentRef:
    kind: str
    path: str
    role: str


@dataclass(frozen=True, slots=True)
class Stop:
    reason: str
    status: str


@dataclass(frozen=True, slots=True)
class Call:
    call_id: str
    turn: int | None
    tool: str
    arg_keys: tuple[str, ...]
    result_bytes: int | None
    tokens: Tokens
    cost_usd: float | None
    status: str
    agent_id: str


@dataclass(frozen=True, slots=True)
class RunRef:
    run_id: str
    kind: str
    role: str


@dataclass(frozen=True, slots=True)
class GitSnapshot:
    commit: str | None
    dirty: bool


@dataclass(frozen=True, slots=True)
class Agent:
    agent_id: str
    parent_id: str | None
    kind: str
    turns: int
    status: str
    cost_usd: float | None
    tokens: Tokens
    call_count: int
    calls: tuple[Call, ...]
    diagnosis_id: str | None = None
    section_id: str | None = None


@dataclass(frozen=True, slots=True)
class Phase:
    phase_id: str
    status: str
    cost_usd: float | None
    tokens: Tokens
    inputs: tuple[DocumentRef, ...]
    outputs: tuple[DocumentRef, ...]
    error: str | None
    stop: Stop | None
    agent_count: int
    agents: tuple[Agent, ...]
    counts: dict[str, int] = field(default_factory=dict)
    child_runs: tuple[RunRef, ...] = ()
    step_timing: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class Run:
    run_id: str
    kind: str
    kb_hash: str | None
    signal_id: str | None
    setup_id: str | None
    agent_version: str | None
    dataset: str | None
    path_kind: str | None
    status: str
    cost_usd: float | None
    tokens: Tokens
    stop: Stop | None
    phase_count: int
    phases: tuple[Phase, ...]
    git: GitSnapshot | None = None
    started_at: str | None = None
    ended_at: str | None = None
    audit: dict[str, Any] | None = None


def _audit_from_manifest(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    extra = manifest.get("extra")
    if not isinstance(extra, Mapping):
        return None
    audit = extra.get("audit")
    if not isinstance(audit, Mapping):
        return None
    return dict(audit)


def run_as_dict(run: Run) -> dict[str, Any]:
    """JSON-ready mapping of the computed tree (ids, counts, status, cost)."""
    payload = asdict(run)
    if payload.get("audit") is None:
        payload.pop("audit", None)
    return payload


def cap_inspector_text(value: str | None) -> str | None:
    """Truncate stop/error strings to ``TEXT_CAP``. Empty stays empty."""
    if value is None:
        return None
    text = str(value)
    if len(text) <= TEXT_CAP:
        return text
    return text[:TEXT_CAP] + "…"


def manifest_kind(path: Path) -> str:
    """Kind recorded in ``run_manifest.json``, or empty when the file is absent."""
    payload = _read_json_object(Path(path) / MANIFEST_FILENAME)
    return str(payload.get("kind") or "").strip()


def is_run_dir(path: Path) -> bool:
    """True when ``path`` holds on-disk run records (continuation, logs, or cost)."""
    root = Path(path)
    return any((root / name).is_file() for name in _RUN_DIR_MARKERS)


def iter_run_dirs(root: Path) -> tuple[Path, ...]:
    """Walk ``root`` for reasoning run folders. Never writes."""
    base = Path(root)
    if not base.is_dir():
        return ()
    found: list[Path] = []
    skip = {WORKERS_DIRNAME}

    def walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda item: item.name)
        except OSError:
            return
        run_here = is_run_dir(current)
        if run_here:
            found.append(current)
        for child in children:
            if not child.is_dir() or child.name in skip:
                continue
            if run_here and not _AGENT_VERSION_RE.fullmatch(child.name):
                continue
            walk(child)

    walk(base)
    return tuple(found)


def list_runs(root: Path) -> tuple[Run, ...]:
    """Read every run under ``root`` (ids, counts, status, cost). Never writes."""
    runs = [read_run(path, include_calls=False) for path in iter_run_dirs(root)]
    runs.sort(key=lambda item: item.run_id)
    return tuple(runs)


def run_listing_dict(run: Run) -> dict[str, Any]:
    """List-row payload: ids, counts, status, cost, and document paths only."""
    documents: list[dict[str, str]] = []
    agent_count = 0
    call_count = 0
    error: str | None = None
    for phase in run.phases:
        agent_count += phase.agent_count
        error = error or phase.error
        for ref in (*phase.inputs, *phase.outputs):
            documents.append(asdict(ref))
        for agent in phase.agents:
            call_count += agent.call_count
    return {
        "run_id": run.run_id,
        "kind": run.kind,
        "kb_hash": run.kb_hash,
        "signal_id": run.signal_id,
        "setup_id": run.setup_id,
        "agent_version": run.agent_version,
        "dataset": run.dataset,
        "path_kind": run.path_kind,
        "status": run.status,
        "cost_usd": run.cost_usd,
        "tokens": asdict(run.tokens),
        "stop": asdict(run.stop) if run.stop else None,
        "error": error,
        "phase_count": run.phase_count,
        "agent_count": agent_count,
        "call_count": call_count,
        "documents": documents,
        "git": asdict(run.git) if run.git else None,
        "started_at": run.started_at,
        "ended_at": run.ended_at,
    }


def run_tree_dict(run: Run) -> dict[str, Any]:
    """Tree payload without per-call rows (call_count stays)."""
    payload = run_as_dict(run)
    for phase in payload.get("phases") or []:
        if not isinstance(phase, dict):
            continue
        for agent in phase.get("agents") or []:
            if isinstance(agent, dict):
                agent.pop("calls", None)
    return payload


def page_agent_calls(
    run: Run,
    agent_id: str,
    *,
    offset: int = 0,
    limit: int = DEFAULT_CALL_PAGE_SIZE,
) -> dict[str, Any]:
    """One page of calls for ``agent_id``. Does not include patient or report text."""
    start = max(0, int(offset))
    size = min(MAX_CALL_PAGE_SIZE, max(1, int(limit)))
    agent = _find_agent(run, agent_id)
    if agent is None:
        return {
            "agent_id": agent_id,
            "offset": start,
            "limit": size,
            "total": 0,
            "calls": [],
            "found": False,
        }
    page = agent.calls[start : start + size]
    return {
        "agent_id": agent.agent_id,
        "offset": start,
        "limit": size,
        "total": agent.call_count,
        "calls": [asdict(call) for call in page],
        "found": True,
    }


def _find_agent(run: Run, agent_id: str) -> Agent | None:
    wanted = str(agent_id or "").strip()
    if not wanted:
        return None
    for phase in run.phases:
        for agent in phase.agents:
            if agent.agent_id == wanted:
                return agent
    return None


def read_run(run_dir: Path, *, include_calls: bool = True) -> Run:
    """Build the run tree from ``run_dir``. Never writes.

    The folder decides the adapter. A manifest kind wins over reasoning
    markers in the same folder. Marker and cost-only reads stay available
    for reasoning runs and for child folders linked by ``child_run`` events.
    """
    root = Path(run_dir)
    manifest_path = root / MANIFEST_FILENAME
    if manifest_path.is_file():
        manifest = _read_json_object(manifest_path)
        kind = str(manifest.get("kind") or "").strip()
        if kind in MANIFEST_RUN_KINDS:
            return _read_manifest_run(root, manifest, include_calls=include_calls)
    if _has_reasoning_markers(root):
        return _read_reasoning_run(root, include_calls=include_calls)
    return _read_reasoning_run(root, include_calls=include_calls)


def _has_reasoning_markers(root: Path) -> bool:
    from ecgpipeline.step_records import execution_log_path

    return any((root / name).is_file() for name in (CONTINUATION_FILENAME, PROGRESS_FILENAME)) or (
        execution_log_path(root).is_file()
    )


def _work_dir_for(root: Path) -> Path:
    """The folder that holds ``steps/`` for a run folder (the attempt ``work/``)."""
    from ecgpipeline.step_records import steps_root

    steps = steps_root(root)
    assert steps is not None
    return steps.parent


@dataclass(frozen=True, slots=True)
class _StepView:
    """One run folder as seen through ``work/steps``: its money rows, lead turn rows and worker events."""

    cost_rows: list[dict[str, Any]]
    execution_log: list[dict[str, Any]]
    worker_events: dict[str, list[dict[str, Any]]]
    step_timing: tuple[dict[str, Any], ...]


def _builder_step_view(root: Path) -> _StepView:
    """A standalone graph-builder run folder: its steps are ``<root>/work/steps``, its rows' source ``.``."""
    from ecgpipeline.step_records import standalone_work_dir

    return _view_of_work(standalone_work_dir(root))


def _step_view(root: Path) -> _StepView:
    from ecgpipeline.step_records import source_of

    return _view_of_work(_work_dir_for(root), source=source_of(root))


def _view_of_work(work: Path, *, source: str = ".") -> _StepView:
    steps = read_step_records(work)
    cost_rows: list[dict[str, Any]] = []
    events: dict[str, list[dict[str, Any]]] = {}
    for info in steps.values():
        for row in info["records"]:
            kind = row.get("kind")
            if kind == "model_call" and row.get("source") == source and isinstance(row.get("ledger_row"), Mapping):
                cost_rows.append(dict(row["ledger_row"]))
            elif "event" in row and row.get("worker_id"):
                payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
                events.setdefault(str(row["worker_id"]), []).append(
                    {"at": row.get("ts"), "kind": row.get("event"), **payload}
                )
    cost_rows.sort(key=lambda row: str(row.get("at") or row.get("ts_start") or ""))
    lead = steps.get("lead", {}).get("records", [])
    return _StepView(
        cost_rows=cost_rows,
        execution_log=[row for row in lead if "checkpoint_index" in row],
        worker_events=events,
        step_timing=tuple(step_timing_table(work)),
    )


def read_step_records(work_dir: Path) -> dict[str, dict[str, Any]]:
    """Every step under ``<work>/steps/``: its record events and whether it has a transcript.

    The audit view of one attempt. Money stays in the job ledger; ``model_call`` rows
    carry the ``call_id`` that joins them to it.
    """
    root = Path(work_dir) / STEPS_DIRNAME
    steps: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return steps
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        steps[worker_id_from_dir_name(folder.name)] = {
            "records": _read_jsonl(folder / STEP_RECORD_FILENAME),
            "has_messages": (folder / STEP_MESSAGES_FILENAME).is_file(),
        }
    return steps


def step_timing_table(work_dir: Path, ledger_rows: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Timing table as a direct projection of ``work/steps/*/record.jsonl`` (plus the ledger for money)."""
    from ecgpipeline.step_records import timing_table

    return timing_table(Path(work_dir), ledger_rows)


def _read_reasoning_run(root: Path, *, include_calls: bool = True) -> Run:
    """Reasoning adapter (Inspector B2), unchanged."""
    continuation = _read_json_object(root / CONTINUATION_FILENAME)
    progress = _read_json_object(root / PROGRESS_FILENAME)
    header = _header_from_path(root, continuation)
    view = _step_view(root)
    cost_rows = view.cost_rows
    run_log = _read_jsonl(root / RUN_LOG_FILENAME)
    execution_log = view.execution_log
    workers = _load_workers(root, view.worker_events)
    lead_id = header.agent_version or "lead"
    status, stop = _status_and_stop(continuation, progress)
    error = _phase_error(execution_log, workers, continuation)
    run_cost = _rows_cost(cost_rows)
    run_tokens = _rows_tokens(cost_rows)
    agents = _build_agents(
        lead_id=lead_id,
        cost_rows=cost_rows,
        run_log=run_log,
        execution_log=execution_log,
        workers=workers,
        include_calls=include_calls,
    )
    phase = Phase(
        phase_id=REASONING_PHASE_ID,
        status=status,
        cost_usd=run_cost,
        tokens=run_tokens,
        inputs=_document_refs(root, _INPUT_DOCUMENTS, "input"),
        outputs=_document_refs(root, _OUTPUT_DOCUMENTS, "output"),
        error=error,
        stop=stop,
        agent_count=len(agents),
        agents=agents,
        step_timing=view.step_timing,
    )
    return Run(
        run_id=header.run_id,
        kind=RUN_KIND_REASONING,
        kb_hash=header.kb_hash,
        signal_id=header.signal_id,
        setup_id=None,
        agent_version=header.agent_version,
        dataset=header.dataset,
        path_kind=header.path_kind,
        status=status,
        cost_usd=run_cost,
        tokens=run_tokens,
        stop=stop,
        phase_count=1,
        phases=(phase,),
    )


@dataclass(frozen=True, slots=True)
class _PathHeader:
    run_id: str
    kb_hash: str | None
    path_kind: str | None
    dataset: str | None
    signal_id: str | None
    agent_version: str | None


def _header_from_path(run_dir: Path, continuation: Mapping[str, Any]) -> _PathHeader:
    parts = [part for part in run_dir.as_posix().replace("\\", "/").strip("/").split("/") if part]
    agent_version: str | None = None
    name_index = len(parts) - 1
    if parts and _AGENT_VERSION_RE.fullmatch(parts[-1]):
        agent_version = parts[-1]
        name_index = len(parts) - 2
    signal_id = parts[name_index] if name_index >= 0 else None
    dataset = parts[name_index - 1] if name_index >= 1 else None
    path_kind = parts[name_index - 2] if name_index >= 2 else None
    kb_hash = parts[name_index - 3] if name_index >= 3 else None
    versioned = agent_version is not None
    if agent_version is None:
        named = str(continuation.get("agent_name") or "").strip()
        agent_version = named or None
    if agent_version is None and signal_id is not None and kb_hash is not None:
        agent_version = "V5"
    if versioned:
        id_parts = [item for item in (kb_hash, path_kind, dataset, signal_id, agent_version) if item]
    else:
        id_parts = [item for item in (kb_hash, path_kind, dataset, signal_id) if item]
    run_id = "/".join(id_parts) if id_parts else (run_dir.name or str(run_dir))
    return _PathHeader(
        run_id=run_id,
        kb_hash=kb_hash,
        path_kind=path_kind,
        dataset=dataset,
        signal_id=signal_id,
        agent_version=agent_version,
    )


def _status_and_stop(
    continuation: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> tuple[str, Stop | None]:
    status = str(continuation.get("status") or "").strip()
    progress_note = str(progress.get("note") or "").strip()
    if not status:
        if progress_note.lower() in _KNOWN_STATUSES:
            status = progress_note.lower()
        elif _COST_STOP_MARK in progress_note.lower():
            status = "stopped"
        else:
            status = "running"
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), Mapping) else {}
    reason = str((extra or {}).get("stop_reason") or "").strip()
    note = str(continuation.get("note") or "").strip()
    if not reason and _COST_STOP_MARK in note.lower():
        reason = note
    if not reason and _COST_STOP_MARK in progress_note.lower():
        reason = "cost limit reached"
    if not reason and status in _KNOWN_STOP_STATUSES:
        reason = status
    capped = cap_inspector_text(reason) or ""
    stop = Stop(reason=capped, status=status) if capped else None
    return status, stop


def _phase_error(
    execution_log: Sequence[Mapping[str, Any]],
    workers: Sequence[Mapping[str, Any]],
    continuation: Mapping[str, Any],
) -> str | None:
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), Mapping) else {}
    extra_error = str((extra or {}).get("error") or "").strip()
    if extra_error:
        return cap_inspector_text(extra_error)
    for row in execution_log:
        if str(row.get("kind") or "") == "error":
            name = str(row.get("name") or "").strip()
            if name:
                return cap_inspector_text(name)
            return "error"
    for worker in workers:
        if str(worker.get("state") or "") == "error":
            return "error"
        if worker.get("start_error"):
            return "start_error"
    return None


def _document_refs(
    run_dir: Path,
    catalog: Mapping[str, str],
    role: str,
) -> tuple[DocumentRef, ...]:
    refs: list[DocumentRef] = []
    for filename, kind in catalog.items():
        if (run_dir / filename).is_file():
            refs.append(DocumentRef(kind=kind, path=filename, role=role))
    return tuple(refs)


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(read_text_locked(path))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return read_jsonl_dicts(path)


def _count(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_id(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _rows_cost(rows: Sequence[Mapping[str, Any]]) -> float | None:
    if not any(row_cost_usd(row) is not None for row in rows):
        return None
    return sum_row_cost_usd(rows)


def _known_cost(rows: Sequence[Mapping[str, Any]]) -> float | None:
    """Same money rule as the job ledger. No rows is null; known ``$0`` is ``0.0``."""
    from run_records.money import known_cost_usd

    return known_cost_usd(rows)


def _rows_tokens(rows: Sequence[Mapping[str, Any]]) -> Tokens:
    prompt = 0
    completion = 0
    cached = 0
    for row in rows:
        prompt += _count(row.get("prompt_tokens"))
        completion += _count(row.get("completion_tokens"))
        cached += _count(row.get("cached_tokens"))
    return Tokens(prompt=prompt, completion=completion, cached=cached, total=prompt + completion)


def _is_lead_row(row: Mapping[str, Any], worker_ids: set[str]) -> bool:
    role = cost_row_role(row).strip().lower()
    if role in _LEAD_ROLES:
        return True
    agent_id = str(row.get("agent_id") or "").strip()
    if agent_id and agent_id in worker_ids:
        return False
    if agent_id and role in {"worker", "subagent"}:
        return False
    if str(row.get("worker_kind") or "").strip() and role not in _LEAD_ROLES:
        return False
    if str(row.get("parent_id") or "").strip() and role not in _LEAD_ROLES:
        return False
    return True


def _load_workers(run_dir: Path, worker_events: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    root = run_dir / WORKERS_DIRNAME
    index = _read_json_object(root / WORKERS_INDEX_FILENAME)
    listed: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_workers = index.get("workers") if isinstance(index.get("workers"), list) else []
    for item in raw_workers:
        if not isinstance(item, dict):
            continue
        worker_id = str(item.get("id") or "").strip()
        if not worker_id:
            continue
        listed.append(dict(item))
        seen.add(worker_id)
    for worker_id in sorted(worker_events):
        if worker_id in seen:
            continue
        listed.append({"id": worker_id, "state": ""})
        seen.add(worker_id)
    start_error = str(index.get("start_error") or "").strip()
    if start_error:
        listed.append({"id": "_start", "state": "error", "start_error": True})
    for worker in listed:
        worker_id = str(worker.get("id") or "")
        events = list(worker_events.get(worker_id, ()))
        worker["_events"] = events
        if not str(worker.get("state") or "").strip():
            worker["state"] = _state_from_events(events)
        if not str(worker.get("diagnosis") or "").strip():
            diagnosis = _diagnosis_id_from_events(events)
            if diagnosis:
                worker["diagnosis"] = diagnosis
        if not cost_row_role(worker):
            kind = _kind_from_events(events)
            if kind:
                worker["worker_kind"] = kind
    return listed


def _state_from_events(events: Sequence[Mapping[str, Any]]) -> str:
    state = ""
    for event in events:
        mapped = _WORKER_STATE_FROM_KIND.get(str(event.get("kind") or ""))
        if mapped:
            state = mapped
    return state


def _diagnosis_id_from_events(events: Sequence[Mapping[str, Any]]) -> str | None:
    for event in events:
        diagnosis = str(event.get("diagnosis") or event.get("dx") or "").strip()
        if diagnosis:
            return diagnosis
    return None


def _kind_from_events(events: Sequence[Mapping[str, Any]]) -> str | None:
    for event in events:
        kind = cost_row_role(event)
        if kind:
            return kind
    return None


def _arg_keys(body: Any) -> tuple[str, ...]:
    if isinstance(body, Mapping):
        return tuple(str(key) for key in body.keys())
    return ()


def _result_bytes(body: Any) -> int | None:
    if body is None:
        return None
    if isinstance(body, str):
        return len(body.encode("utf-8", errors="replace"))
    try:
        encoded = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
    except TypeError:
        encoded = str(body).encode("utf-8", errors="replace")
    return len(encoded)


def _build_agents(
    *,
    lead_id: str,
    cost_rows: Sequence[Mapping[str, Any]],
    run_log: Sequence[Mapping[str, Any]],
    execution_log: Sequence[Mapping[str, Any]],
    workers: Sequence[Mapping[str, Any]],
    include_calls: bool = True,
) -> tuple[Agent, ...]:
    worker_ids = {str(item.get("id") or "") for item in workers if item.get("id")}
    worker_ids.discard("_start")
    by_agent_cost: dict[str, list[Mapping[str, Any]]] = {}
    for row in cost_rows:
        agent_id = str(row.get("agent_id") or "").strip()
        if not agent_id or _is_lead_row(row, worker_ids):
            key = lead_id
        else:
            key = agent_id
            worker_ids.add(agent_id)
        by_agent_cost.setdefault(key, []).append(row)

    agents: list[Agent] = []
    lead_calls = _lead_calls(lead_id, execution_log, run_log, by_agent_cost.get(lead_id, []))
    agents.append(
        _agent(
            agent_id=lead_id,
            parent_id=None,
            kind="lead",
            status=_lead_status(execution_log),
            rows=by_agent_cost.get(lead_id, []),
            calls=lead_calls,
            diagnosis_id=None,
            include_calls=include_calls,
        )
    )
    for worker in workers:
        worker_id = str(worker.get("id") or "").strip()
        if not worker_id or worker_id == "_start":
            continue
        rows = by_agent_cost.get(worker_id, [])
        kind = _agent_kind(worker, rows)
        parent = _optional_id(worker.get("parent_id"))
        if parent is None and rows:
            parent = _optional_id(rows[0].get("parent_id")) or lead_id
        elif parent is None:
            parent = lead_id
        calls = _worker_calls(worker_id, worker.get("_events") or [], rows)
        agents.append(
            _agent(
                agent_id=worker_id,
                parent_id=parent,
                kind=kind,
                status=str(worker.get("state") or "running") or "running",
                rows=rows,
                calls=calls,
                diagnosis_id=_optional_id(worker.get("diagnosis")),
                include_calls=include_calls,
            )
        )
    listed_ids = {agent.agent_id for agent in agents}
    for agent_id, rows in by_agent_cost.items():
        if agent_id in listed_ids:
            continue
        parent = _optional_id(rows[0].get("parent_id")) if rows else None
        agents.append(
            _agent(
                agent_id=agent_id,
                parent_id=parent or lead_id,
                kind=_agent_kind({}, rows),
                status="running",
                rows=rows,
                calls=_cost_calls(agent_id, rows, start=0),
                diagnosis_id=None,
                include_calls=include_calls,
            )
        )
    return tuple(agents)


def _agent_kind(worker: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str:
    sources = (worker, *rows)
    for source in sources:
        text = str(source.get("worker_kind") or "").strip()
        if text:
            return text
    for source in sources:
        text = cost_row_role(source)
        if text and text.lower() not in _LEAD_ROLES:
            return text
    return "worker"


def _lead_status(execution_log: Sequence[Mapping[str, Any]]) -> str:
    for row in reversed(list(execution_log)):
        kind = str(row.get("kind") or "")
        if kind == "error":
            return "error"
        if kind == "complete":
            return "finished"
    return "running" if execution_log else "running"


def _agent(
    *,
    agent_id: str,
    parent_id: str | None,
    kind: str,
    status: str,
    rows: Sequence[Mapping[str, Any]],
    calls: Sequence[Call],
    diagnosis_id: str | None,
    include_calls: bool = True,
    section_id: str | None = None,
    cost_usd: Any = _COST_UNSET,
) -> Agent:
    turns = _turn_count(calls, rows)
    stored = tuple(calls) if include_calls else ()
    charge = _rows_cost(rows) if cost_usd is _COST_UNSET else cost_usd
    return Agent(
        agent_id=agent_id,
        parent_id=parent_id,
        kind=kind,
        turns=turns,
        status=status,
        cost_usd=charge,
        tokens=_rows_tokens(rows),
        call_count=len(calls),
        calls=stored,
        diagnosis_id=diagnosis_id,
        section_id=section_id or None,
    )


def _turn_count(calls: Sequence[Call], rows: Sequence[Mapping[str, Any]]) -> int:
    seen: set[int] = set()
    for call in calls:
        if call.turn is not None:
            seen.add(call.turn)
    for row in rows:
        turn = _optional_int(row.get("turn"))
        if turn is not None:
            seen.add(turn)
    return len(seen)


def _lead_calls(
    lead_id: str,
    execution_log: Sequence[Mapping[str, Any]],
    run_log: Sequence[Mapping[str, Any]],
    cost_rows: Sequence[Mapping[str, Any]],
) -> list[Call]:
    calls: list[Call] = []
    seen_ids: set[str] = set()
    open_calls: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(execution_log):
        kind = str(row.get("kind") or "")
        if kind == "tool_call":
            call_id = str(row.get("call_id") or f"{lead_id}:tool:{index}")
            open_calls[call_id] = {
                "call_id": call_id,
                "turn": _optional_int(row.get("turn")),
                "tool": str(row.get("name") or "tool"),
                "arg_keys": _arg_keys(row.get("body")),
                "result_bytes": None,
                "status": "open",
            }
        elif kind == "tool_result":
            call_id = str(row.get("call_id") or "")
            pending = open_calls.pop(call_id, None) if call_id else None
            if pending is None:
                call_id = call_id or f"{lead_id}:result:{index}"
                pending = {
                    "call_id": call_id,
                    "turn": _optional_int(row.get("turn")),
                    "tool": str(row.get("name") or "tool"),
                    "arg_keys": (),
                }
            pending["result_bytes"] = _result_bytes(row.get("body"))
            pending["status"] = "ok"
            call = _call_from_pending(lead_id, pending)
            calls.append(call)
            seen_ids.add(call.call_id)
    for pending in open_calls.values():
        call = _call_from_pending(lead_id, pending)
        calls.append(call)
        seen_ids.add(call.call_id)
    for index, row in enumerate(run_log):
        if str(row.get("event") or "") != "tool_call":
            continue
        call_id = str(row.get("call_id") or f"{lead_id}:run:{index}")
        if call_id in seen_ids:
            continue
        agent_id = str(row.get("agent_id") or lead_id).strip() or lead_id
        if agent_id != lead_id:
            continue
        calls.append(
            Call(
                call_id=call_id,
                turn=_optional_int(row.get("turn")),
                tool=str(row.get("tool") or "tool"),
                arg_keys=_arg_keys(row.get("arguments")),
                result_bytes=_optional_int(row.get("result_bytes")),
                tokens=_tokens_from_mapping(row.get("tokens")),
                cost_usd=row_cost_usd(row),
                status="ok",
                agent_id=lead_id,
            )
        )
        seen_ids.add(call_id)
    calls.extend(_cost_calls(lead_id, cost_rows, start=len(calls)))
    return calls


def _call_from_pending(agent_id: str, pending: Mapping[str, Any]) -> Call:
    return Call(
        call_id=str(pending["call_id"]),
        turn=pending.get("turn"),
        tool=str(pending.get("tool") or "tool"),
        arg_keys=tuple(pending.get("arg_keys") or ()),
        result_bytes=pending.get("result_bytes"),
        tokens=Tokens(),
        cost_usd=None,
        status=str(pending.get("status") or "open"),
        agent_id=agent_id,
    )


def _tokens_from_mapping(value: Any) -> Tokens:
    if not isinstance(value, Mapping):
        return Tokens()
    prompt = _count(value.get("prompt") or value.get("prompt_tokens"))
    completion = _count(value.get("completion") or value.get("completion_tokens"))
    cached = _count(value.get("cached") or value.get("cached_tokens"))
    total = _optional_int(value.get("total"))
    if total is None:
        total = prompt + completion
    return Tokens(prompt=prompt, completion=completion, cached=cached, total=total)


def _cost_calls(
    agent_id: str,
    cost_rows: Sequence[Mapping[str, Any]],
    *,
    start: int,
) -> list[Call]:
    calls: list[Call] = []
    for index, row in enumerate(cost_rows):
        tools = row.get("tool_names") or []
        if isinstance(tools, str):
            tools = [tools]
        tool = str(tools[0] or "").strip() if tools else ""
        if not tool:
            tool = str(row.get("category") or "llm")
        call_id = str(row.get("call_id") or f"cost:{agent_id}:{start + index}")
        calls.append(
            Call(
                call_id=call_id,
                turn=_optional_int(row.get("turn")),
                tool=tool,
                arg_keys=(),
                result_bytes=None,
                tokens=_rows_tokens([row]),
                cost_usd=row_cost_usd(row),
                status="ok",
                agent_id=agent_id,
            )
        )
    return calls


def _worker_calls(
    worker_id: str,
    events: Sequence[Mapping[str, Any]],
    cost_rows: Sequence[Mapping[str, Any]],
) -> list[Call]:
    calls: list[Call] = []
    for index, event in enumerate(events):
        kind = str(event.get("kind") or "").strip()
        if kind not in {"turn", "result", "error", "question"}:
            continue
        call_id = str(event.get("call_id") or f"{worker_id}:{kind}:{index}")
        status = _WORKER_STATE_FROM_KIND.get(kind, kind)
        if kind == "turn":
            status = "ok"
        calls.append(
            Call(
                call_id=call_id,
                turn=_optional_int(event.get("turn")),
                tool=kind,
                arg_keys=_event_id_keys(event),
                result_bytes=None,
                tokens=Tokens(),
                cost_usd=row_cost_usd(event),
                status=status,
                agent_id=worker_id,
            )
        )
    calls.extend(_cost_calls(worker_id, cost_rows, start=len(calls)))
    return calls


def _event_id_keys(event: Mapping[str, Any]) -> tuple[str, ...]:
    keys: list[str] = []
    for key in event.keys():
        if key in {"at", "kind", "argument", "message", "error", "content", "body", "text"}:
            continue
        keys.append(str(key))
    return tuple(keys)


def _provider_breakdown(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[float | None, float | None, float | None]:
    """Match ``graph_building.cost.cost_breakdowns`` money: all provider or none.

    Returns ``(total, lead, subagents)``. A missing provider charge makes every
    figure ``None`` rather than a zero.
    """
    from ecgpipeline.llm_cost import provider_usd

    if not rows:
        return None, None, None
    charges: list[float | None] = []
    for row in rows:
        charges.append(provider_usd(dict(row)))
    if any(item is None for item in charges):
        return None, None, None
    total = 0.0
    lead = 0.0
    sub = 0.0
    for row, usd in zip(rows, charges, strict=True):
        charge = float(usd or 0.0)
        total += charge
        if is_subagent_row(dict(row)):
            sub += charge
        else:
            lead += charge
    return round(total, 8), round(lead, 8), round(sub, 8)


def _provider_sum(rows: Sequence[Mapping[str, Any]]) -> float | None:
    from ecgpipeline.llm_cost import provider_usd

    if not rows:
        return None
    charges = [provider_usd(dict(row)) for row in rows]
    if any(item is None for item in charges):
        return None
    return round(sum(float(item or 0.0) for item in charges), 8)


def _git_from_manifest(manifest: Mapping[str, Any]) -> GitSnapshot | None:
    git = manifest.get("git")
    if not isinstance(git, Mapping):
        return None
    commit = git.get("commit")
    text = str(commit).strip() if commit else ""
    return GitSnapshot(commit=text or None, dirty=bool(git.get("dirty")))


def _meta(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = manifest.get("metadata")
    return metadata if isinstance(metadata, Mapping) else {}


def _manifest_status(manifest: Mapping[str, Any], continuation: Mapping[str, Any]) -> str:
    """Manifest status, else continuation. Never ``progress.json`` alone."""
    status = str(manifest.get("status") or "").strip()
    if not status:
        status = str(continuation.get("status") or "").strip()
    return status or "running"


def _manifest_stop(
    manifest: Mapping[str, Any],
    continuation: Mapping[str, Any],
    status: str,
) -> Stop | None:
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), Mapping) else {}
    reason = str((extra or {}).get("stop_reason") or manifest.get("stop_reason") or "").strip()
    if not reason and status in _KNOWN_STOP_STATUSES:
        reason = status
    capped = cap_inspector_text(reason) or ""
    return Stop(reason=capped, status=status) if capped else None


def _id_or_none(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _run_ref_from_event(event: Mapping[str, Any]) -> RunRef | None:
    ref = str(event.get("run_ref") or "").strip().replace("\\", "/")
    if not ref or ".." in ref.split("/"):
        return None
    source = ref.split(":", 1)[0] if ":" in ref else ""
    kind = str(event.get("kind") or "").strip() or _SOURCE_KIND.get(source, source or "run")
    role = str(event.get("stage") or event.get("role") or "").strip() or kind
    return RunRef(run_id=ref, kind=kind, role=role)


def _stage_groups(
    events: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Group stage events by stage name, in first-seen order."""
    order: list[str] = []
    groups: dict[str, dict[str, Any]] = {}
    for event in events:
        name = str(event.get("event") or "")
        if name not in {"stage", "child_run"}:
            continue
        stage = str(event.get("stage") or "").strip() or "stage"
        bucket = groups.get(stage)
        if bucket is None:
            bucket = {
                "starts": 0,
                "ends": 0,
                "done": 0,
                "cache_hit": 0,
                "failed": 0,
                "usd": 0.0,
                "usd_rows": 0,
                "usd_unknown": False,
                "error": None,
                "children": [],
            }
            groups[stage] = bucket
            order.append(stage)
        if name == "child_run":
            ref = _run_ref_from_event(event)
            if ref is not None:
                bucket["children"].append(ref)
            continue
        state = str(event.get("state") or "").strip().lower()
        if state == "start":
            bucket["starts"] += 1
            continue
        if state != "end":
            continue
        bucket["ends"] += 1
        status = str(event.get("status") or "").strip().lower()
        if bool(event.get("cache_hit")):
            bucket["cache_hit"] += 1
        if status in {"failed", "error"}:
            bucket["failed"] += 1
            detail = str(event.get("error") or "").strip()
            if detail and not bucket["error"]:
                bucket["error"] = cap_inspector_text(detail)
        else:
            bucket["done"] += 1
        usd = event.get("usd")
        if bool(event.get("cache_hit")) and (usd is None or isinstance(usd, bool)):
            bucket["usd_rows"] += 1
            continue
        if usd is None or isinstance(usd, bool):
            bucket["usd_unknown"] = True
            continue
        try:
            bucket["usd"] += float(usd)
            bucket["usd_rows"] += 1
        except (TypeError, ValueError):
            bucket["usd_unknown"] = True
            continue
    return order, groups


def _phase_status_for_stage(bucket: Mapping[str, Any], manifest_status: str) -> str:
    open_starts = int(bucket["starts"]) - int(bucket["ends"])
    if open_starts > 0:
        if manifest_status == "running":
            return "running"
        return "interrupted"
    if int(bucket["failed"]) > 0 and int(bucket["done"]) == 0:
        return "failed"
    if manifest_status in {"failed", "stopped", "interrupted"} and int(bucket["ends"]) == 0:
        return manifest_status
    return "completed"


def _tool_calls_from_fold(worker_id: str, tool_calls: Any, turn: int | None) -> list[Call]:
    """Tool name, arg keys, and call id only. No argument values, no summaries."""
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        return []
    calls: list[Call] = []
    for index, item in enumerate(tool_calls):
        if not isinstance(item, Mapping):
            continue
        arguments = item.get("arguments")
        arg_keys = tuple(str(key) for key in arguments.keys()) if isinstance(arguments, Mapping) else ()
        call_id = str(item.get("call_id") or f"{worker_id}:tool:{index}")
        calls.append(
            Call(
                call_id=call_id,
                turn=turn,
                tool=str(item.get("tool") or "tool"),
                arg_keys=arg_keys,
                result_bytes=None,
                tokens=Tokens(),
                cost_usd=None,
                status=str(item.get("status") or "done"),
                agent_id=worker_id,
            )
        )
    return calls


def _is_finding_check(row: Mapping[str, Any]) -> bool:
    return cost_row_role(row).strip().lower() == FINDING_CHECK_ROLE


def _kb_build_agents(
    root: Path,
    cost_rows: Sequence[Mapping[str, Any]],
    view: _StepView,
    *,
    include_calls: bool,
) -> tuple[tuple[Agent, ...], dict[str, int]]:
    events = _read_jsonl(root / WORKERS_LOG_FILENAME)
    folded = fold_worker_events([dict(event) for event in events])
    cache_hits = fold_cache_hits([dict(event) for event in events])
    execution_log = view.execution_log

    lead_rows: list[Mapping[str, Any]] = []
    by_worker: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    finding: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in cost_rows:
        if _is_finding_check(row):
            worker_id = str(row.get("agent_id") or "").strip() or "_finding_check"
            finding[worker_id].append(row)
            continue
        if is_subagent_row(dict(row)):
            worker_id = str(row.get("agent_id") or "").strip() or "_subagent"
            by_worker[worker_id].append(row)
            continue
        lead_rows.append(row)

    recorded_leads = {str(row.get("agent_id") or "").strip() for row in lead_rows}
    recorded_leads.discard("")
    _total, lead_usd, _sub = _provider_breakdown(cost_rows)
    strict = lead_usd is not None
    lead_calls = _lead_calls(KB_BUILD_LEAD_ID, execution_log, (), lead_rows)
    agents: list[Agent] = [
        _agent(
            agent_id=KB_BUILD_LEAD_ID,
            parent_id=None,
            kind="builder",
            status=_lead_status(execution_log),
            rows=lead_rows,
            calls=lead_calls,
            diagnosis_id=None,
            include_calls=include_calls,
            cost_usd=lead_usd if strict else _provider_sum(lead_rows),
        )
    ]
    seen: set[str] = set()
    done = failed = running = 0
    for worker in folded:
        worker_id = str(worker.get("id") or "").strip()
        if not worker_id:
            continue
        seen.add(worker_id)
        status = str(worker.get("status") or "running") or "running"
        if status == "finished":
            done += 1
        elif status in {"failed", "stopped"}:
            failed += 1
        else:
            running += 1
        rows = by_worker.pop(worker_id, [])
        parent = str(worker.get("parent_id") or "").strip()
        if not parent or parent in recorded_leads or parent.lower() in _LEAD_ROLES:
            parent = KB_BUILD_LEAD_ID
        turn = _optional_int(worker.get("turn"))
        calls = _tool_calls_from_fold(worker_id, worker.get("tool_calls"), turn)
        section = str(worker.get("section_id") or "").strip() or None
        agents.append(
            _agent(
                agent_id=worker_id,
                parent_id=parent,
                kind=str(worker.get("role") or "worker").strip() or "worker",
                status=status,
                rows=rows,
                calls=calls,
                diagnosis_id=None,
                include_calls=include_calls,
                section_id=section,
                cost_usd=_provider_sum(rows) if strict else None,
            )
        )
        check_rows = finding.pop(worker_id, [])
        if check_rows:
            child_id = f"{worker_id}/finding_check"
            agents.append(
                _agent(
                    agent_id=child_id,
                    parent_id=worker_id,
                    kind=FINDING_CHECK_ROLE,
                    status="finished",
                    rows=check_rows,
                    calls=_cost_calls(child_id, check_rows, start=0),
                    diagnosis_id=None,
                    include_calls=include_calls,
                    cost_usd=_provider_sum(check_rows) if strict else None,
                )
            )
    for worker_id, rows in by_worker.items():
        agents.append(
            _agent(
                agent_id=worker_id,
                parent_id=KB_BUILD_LEAD_ID,
                kind=cost_row_role(rows[0]) or "worker",
                status="finished",
                rows=rows,
                calls=_cost_calls(worker_id, rows, start=0),
                diagnosis_id=None,
                include_calls=include_calls,
                cost_usd=_provider_sum(rows) if strict else None,
            )
        )
    for worker_id, rows in finding.items():
        child_id = f"{worker_id}/finding_check"
        agents.append(
            _agent(
                agent_id=child_id,
                parent_id=worker_id if worker_id != "_finding_check" else KB_BUILD_LEAD_ID,
                kind=FINDING_CHECK_ROLE,
                status="finished",
                rows=rows,
                calls=_cost_calls(child_id, rows, start=0),
                diagnosis_id=None,
                include_calls=include_calls,
                cost_usd=_provider_sum(rows) if strict else None,
            )
        )
    counts = {
        "done": done,
        "cache_hit": len(cache_hits),
        "failed": failed,
        "running": running,
    }
    return tuple(agents), counts


def _rows_for_phase(
    rows: Sequence[Mapping[str, Any]],
    phase_id: str,
    *,
    tagged: bool,
) -> list[Mapping[str, Any]]:
    if not tagged:
        return list(rows)
    chosen: list[Mapping[str, Any]] = []
    for row in rows:
        phase = str(row.get("phase") or "").strip()
        if phase == phase_id:
            chosen.append(row)
    return chosen


def _agents_from_cost_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    include_calls: bool,
    parent_id: str,
) -> tuple[Agent, ...]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        agent_id = str(row.get("agent_id") or "").strip() or parent_id
        grouped[agent_id].append(row)
    agents: list[Agent] = []
    for agent_id, group in grouped.items():
        kind = cost_row_role(group[0]) or "agent"
        is_lead = not is_subagent_row(dict(group[0]))
        agents.append(
            _agent(
                agent_id=agent_id,
                parent_id=None if is_lead else (_id_or_none(group[0].get("parent_id")) or parent_id),
                kind=kind or ("lead" if is_lead else "worker"),
                status="finished",
                rows=group,
                calls=_cost_calls(agent_id, group, start=0),
                diagnosis_id=None,
                include_calls=include_calls,
            )
        )
    return tuple(agents)


_CASE_STAGES = ("signal", "delineation", "mapping", "context", "math", "reasoning", "report")


def _case_session_phases(events: Sequence[Mapping[str, Any]]) -> list[Phase]:
    """Seven case stages. Status is the last stage event; children come from ``child_run``."""
    last: dict[str, str] = {}
    children: dict[str, list[RunRef]] = {stage: [] for stage in _CASE_STAGES}
    for event in events:
        name = str(event.get("event") or "")
        stage = str(event.get("stage") or "").strip()
        if stage not in children:
            continue
        if name == "child_run":
            ref = _run_ref_from_event(event)
            if ref is not None:
                children[stage].append(ref)
            continue
        if name != "stage":
            continue
        state = str(event.get("state") or "").strip()
        if state:
            last[stage] = state
    phases: list[Phase] = []
    for stage in _CASE_STAGES:
        phases.append(
            Phase(
                phase_id=stage,
                status=last.get(stage) or "queued",
                cost_usd=None,
                tokens=Tokens(),
                inputs=(),
                outputs=(),
                error=None,
                stop=None,
                agent_count=0,
                agents=(),
                counts={"done": 0, "cache_hit": 0, "failed": 0, "running": 0},
                child_runs=tuple(children[stage]),
            )
        )
    return phases


def _read_manifest_run(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    include_calls: bool,
) -> Run:
    """One adapter for every kind that writes manifest + run log + cost log."""
    kind = str(manifest.get("kind") or "").strip()
    continuation = _read_json_object(root / CONTINUATION_FILENAME)
    # Status comes from the manifest and continuation. progress.json is not a source.
    status = _manifest_status(manifest, continuation)
    stop = _manifest_stop(manifest, continuation, status)
    meta = _meta(manifest)
    # The mapping lead is a case B step: its money is the ``model_call`` rows of ``work/steps``.
    builder_view = _builder_step_view(root) if kind == "kb_build" else None
    if kind == "mapping_lead":
        cost_rows = _step_view(root).cost_rows
    elif builder_view is not None:
        cost_rows = builder_view.cost_rows
    else:
        cost_rows = _read_jsonl(root / COST_LOG_FILENAME)
    events = _read_jsonl(root / RUN_LOG_FILENAME)
    order, groups = _stage_groups(events)
    tokens = _rows_tokens(cost_rows)
    if kind == "kb_build":
        total, _lead, _sub = _provider_breakdown(cost_rows)
        run_cost = total
    elif kind == "evaluation_job" and cost_rows:
        # Ledger total only. A missing charge stays null. Child folders are not added.
        run_cost = _known_cost(cost_rows)
    else:
        # Ledger total only. Child-run folders are not opened and not added.
        run_cost = _rows_cost(cost_rows)
    tagged = any(str(row.get("phase") or "").strip() for row in cost_rows)
    phases: list[Phase] = []
    if kind == "case_session":
        phases = _case_session_phases(events)
    elif order:
        for stage in order:
            bucket = groups[stage]
            phase_rows = _rows_for_phase(cost_rows, stage, tagged=tagged)
            if kind == "kb_build" and not tagged:
                phase_cost: float | None = run_cost
            elif bucket.get("usd_unknown") and kind == "evaluation_job":
                phase_cost = None
            elif bucket["usd_rows"]:
                phase_cost = round(float(bucket["usd"]), 8)
            elif tagged and phase_rows:
                phase_cost = _provider_sum(phase_rows) if kind == "kb_build" else (
                    _known_cost(phase_rows) if kind == "evaluation_job" else _rows_cost(phase_rows)
                )
            elif not tagged and len(order) == 1:
                phase_cost = run_cost
            else:
                phase_cost = None
            if kind == "kb_build" and len(order) == 1:
                agents, kb_counts = _kb_build_agents(root, cost_rows, builder_view, include_calls=include_calls)
                counts = kb_counts
            elif kind == "kb_build":
                agents = ()
                counts = {
                    "done": int(bucket["done"]),
                    "cache_hit": int(bucket["cache_hit"]),
                    "failed": int(bucket["failed"]),
                    "running": max(0, int(bucket["starts"]) - int(bucket["ends"])),
                }
            else:
                agents = _agents_from_cost_rows(
                    phase_rows,
                    include_calls=include_calls,
                    parent_id=kind,
                )
                counts = {
                    "done": int(bucket["done"]),
                    "cache_hit": int(bucket["cache_hit"]),
                    "failed": int(bucket["failed"]),
                    "running": max(0, int(bucket["starts"]) - int(bucket["ends"])),
                }
            phases.append(
                Phase(
                    phase_id=stage,
                    status=_phase_status_for_stage(bucket, status),
                    cost_usd=phase_cost,
                    tokens=_rows_tokens(phase_rows) if phase_rows else Tokens(),
                    inputs=(),
                    outputs=_kb_outputs(root) if kind == "kb_build" else (),
                    error=bucket["error"],
                    stop=stop,
                    agent_count=len(agents),
                    agents=agents,
                    counts=counts,
                    child_runs=tuple(bucket["children"]),
                )
            )
        if kind == "kb_build" and len(order) != 1 and not any(phase.agents for phase in phases):
            agents, counts = _kb_build_agents(root, cost_rows, builder_view, include_calls=include_calls)
            first = phases[0]
            phases[0] = Phase(
                phase_id=first.phase_id,
                status=first.status,
                cost_usd=first.cost_usd,
                tokens=first.tokens,
                inputs=first.inputs,
                outputs=first.outputs,
                error=first.error,
                stop=first.stop,
                agent_count=len(agents),
                agents=agents,
                counts={**first.counts, "cache_hit": counts.get("cache_hit", 0)},
                child_runs=first.child_runs,
            )
    else:
        if kind == "kb_build":
            agents, counts = _kb_build_agents(root, cost_rows, builder_view, include_calls=include_calls)
            outputs = _kb_outputs(root)
            phase_cost = run_cost
        else:
            agents = _agents_from_cost_rows(cost_rows, include_calls=include_calls, parent_id=kind)
            counts = {"done": 0, "cache_hit": 0, "failed": 0, "running": 0}
            outputs = ()
            phase_cost = run_cost
        phases.append(
            Phase(
                phase_id=kind,
                status=status,
                cost_usd=phase_cost,
                tokens=tokens,
                inputs=(),
                outputs=outputs,
                error=None,
                stop=stop,
                agent_count=len(agents),
                agents=agents,
                counts=counts,
                child_runs=(),
            )
        )
    if kind == "evaluation_job" and not cost_rows:
        values = [phase.cost_usd for phase in phases]
        if not values or any(value is None for value in values):
            run_cost = None
        else:
            run_cost = round(sum(float(value or 0.0) for value in values), 8)
    run_id = str(manifest.get("run_id") or root.name or kind).strip() or root.name
    return Run(
        run_id=run_id,
        kind=kind,
        kb_hash=_id_or_none(meta.get("kb_hash")),
        signal_id=_id_or_none(meta.get("signal_id")),
        setup_id=_id_or_none(meta.get("setup_id")),
        agent_version=_id_or_none(meta.get("agent_name") or manifest.get("agent_name")),
        dataset=_id_or_none(meta.get("dataset")),
        path_kind=_id_or_none(meta.get("path_kind") or meta.get("mode")),
        status=status,
        cost_usd=run_cost,
        tokens=tokens,
        stop=stop,
        phase_count=len(phases),
        phases=tuple(phases),
        git=_git_from_manifest(manifest),
        started_at=_id_or_none(manifest.get("started_at")),
        ended_at=_id_or_none(manifest.get("ended_at")),
        audit=_audit_from_manifest(manifest),
    )


def _kb_outputs(root: Path) -> tuple[DocumentRef, ...]:
    """Name ``Graph.graphml`` when it is present. The file is not opened."""
    if (root / GRAPH_OUTPUT_NAME).is_file():
        return (DocumentRef(kind="graph", path=GRAPH_OUTPUT_NAME, role="output"),)
    return ()
