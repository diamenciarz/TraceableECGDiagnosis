"""Mapping lead: resolve A3 conflicts and review context notes (STA-324 A4)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from agent_harness.context import ClosedWork, ContextEditingMiddleware, context_editing_kwargs
from agent_harness.context_clear import cleared_tool_stub, message_text
from agent_harness.errors import WorkerErrorAction, WorkerErrorPolicy
from agent_harness.prompt_loader import load_prompt, load_skills
from agent_harness.tool_contracts import ToolContract, ToolContractSpec, ToolOverride
from agent_harness.worker_pool import WorkerPool
from agent_harness.worker_stream import stream_worker_messages
from ecgpipeline.step_records import append_messages, cost_rows, mark_finished, step_id_for, write_record
from ecgpipeline.llm_cost import provider_total, token_totals
from mapping.cost import attach_mapping_cost
from mapping.followup import (
    document_ids_of,
    followup_run_path,
    parse_worker_document_id,
    run_followup_worker,
)
from mapping.merge import MergeResult, document_level_note, notes_offered_for_review
from mapping.paths import AGENT_NAME, LEAD_RUNS_DIR, package_dir
from mapping.quotes import document_id_of, quote_not_found_error, resolve_quotes
from mapping.resolution_cache import (
    NOTE_VERDICT_KIND,
    KIND_RESOLUTION,
    MappingResolutionCache,
    note_verdict_cache_key,
    resolution_cache_key,
)
from mapping.spec import MAPPING_WORKER_SPEC
from mapping.state_panel import MappingCommittedWrites, MappingHandoff, MappingLeadStatePanel
from run_records import bound_agent, finalize_manifest, start_manifest
from run_records.log import append_event
from symptom_detection.rule_cache import safe_component

LEAD_SYSTEM_ID = "mapping-lead-system"
LEAD_TASK_ID = "mapping-lead-task"
LEAD_AGENT_ID = "mapping-lead"
STOP_REASON_COST = "cost_limit"
STOP_REASON_INCOMPLETE = "incomplete"
COST_LIMIT_COMMENT = "cost limit reached"
INCOMPLETE_COMMENT = "incomplete"
_COMPLETED_MANIFEST_STATUSES = frozenset({"completed", "cache_hit"})
# LangGraph needs a finite step ceiling; 2**31-1 is the 32-bit int max, not a quality parameter.
_LEAD_RECURSION_LIMIT = 2**31 - 1
_EVENT_KEYS = frozenset(
    {
        "event",
        "tool",
        "subject_key",
        "note_id",
        "status",
        "verdict",
        "worker_id",
        "candidate_count",
        "quote_count",
        "cache_hit",
        "open_conflicts",
        "open_notes",
        "stopped_reason",
        "agent_id",
        "role",
        "parent_id",
    }
)

CostCallbackFactory = Callable[[Path, str, Any, int | None], Any]
BudgetFactory = Callable[[Path], Any]
StopFn = Callable[[Path | None], None]


@dataclass
class LeadResult:
    """Lead output applied onto ``MergeResult`` when the runner returns."""

    resolutions: list[dict[str, Any]]
    note_verdicts: list[dict[str, Any]]
    run_dir: str = ""
    stopped_reason: str = ""
    cache_hit: bool = False


@dataclass
class LeadSession:
    merged: MergeResult
    documents: list[dict[str, Any]]
    nodes: list[dict[str, Any]]
    prompt_version: str
    model: str
    patient_id: str
    cache: MappingResolutionCache
    run_path: Path | None = None
    resolutions: dict[str, dict[str, Any]] = field(default_factory=dict)
    note_verdicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_qa: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    finished: bool = False
    cached_subjects: set[str] = field(default_factory=set)
    cached_notes: set[str] = field(default_factory=set)
    context_fingerprint: str = ""
    resolution_policy: str = ""

    def __post_init__(self) -> None:
        self.by_subject = {
            str(row.get("subject_key") or ""): row
            for row in self.merged.conflicts
            if str(row.get("subject_key") or "")
        }
        review_all = bool(getattr(self.merged, "review_all_items", False))
        if not review_all:
            from mapping.paths import load_package_config

            review_all = bool(load_package_config(self.prompt_version).get("proposal_links"))
        self.by_note = {
            str(row.get("note_id") or ""): row
            for row in self.merged.notes
            if str(row.get("note_id") or "") and (review_all or document_level_note(row))
        }
        self.by_display = {
            str(row.get("node_name") or ""): str(row.get("subject_key") or "")
            for row in self.merged.conflicts
            if str(row.get("node_name") or "")
        }
        self.document_by_id = {document_id_of(item): item for item in self.documents}

    def load_cache(self) -> None:
        for subject, conflict in self.by_subject.items():
            digest = str(self.merged.candidate_set_hashes.get(subject) or "")
            if not digest:
                continue
            payload = self.cache.get(
                resolution_cache_key(
                    candidate_set_hash=digest,
                    prompt_version=self.prompt_version,
                    model=self.model,
                    context_fingerprint=self.context_fingerprint,
                    policy=self.resolution_policy,
                )
            )
            if payload is None or not _cached_resolution_ok(payload, self.context_fingerprint, self.resolution_policy):
                continue
            self.resolutions[subject] = dict(payload)
            self.cached_subjects.add(subject)
        for note_id, note in self.by_note.items():
            digest = str(note.get("note_hash") or "")
            if not digest:
                continue
            payload = self.cache.get(
                note_verdict_cache_key(
                    note_hash=digest,
                    prompt_version=self.prompt_version,
                    model=self.model,
                    context_fingerprint=self.context_fingerprint,
                    policy=self.resolution_policy,
                )
            )
            if payload is None or not _cached_resolution_ok(payload, self.context_fingerprint, self.resolution_policy):
                continue
            self.note_verdicts[note_id] = dict(payload)
            self.cached_notes.add(note_id)

    def all_cached(self) -> bool:
        return (not self.open_subjects()) and (not self.open_note_ids())

    def open_subjects(self) -> list[str]:
        return [key for key in sorted(self.by_subject) if key not in self.resolutions]

    def open_note_ids(self) -> list[str]:
        return [key for key in sorted(self.by_note) if key not in self.note_verdicts]

    def lookup_subject(self, raw: str) -> str | None:
        text = str(raw or "").strip()
        if not text:
            return None
        if text in self.by_subject:
            return text
        mapped = self.by_display.get(text)
        return mapped or None

    def status_text(self) -> str:
        lines = [
            "Lead status:",
            f"open_conflicts={len(self.open_subjects())} resolved={len(self.resolutions)}",
            f"open_notes={len(self.open_note_ids())} reviewed={len(self.note_verdicts)}",
        ]
        for subject in self.open_subjects():
            conflict = self.by_subject[subject]
            display = str(conflict.get("node_name") or subject)
            n = len(conflict.get("candidates") or [])
            lines.append(f"- {subject} (display {display}) candidates={n}")
        for note_id in self.open_note_ids():
            lines.append(f"- {note_id}")
        return "\n".join(lines)

    def take_qa(self, item_id: str) -> list[dict[str, str]]:
        return list(self.pending_qa.pop(str(item_id), []))

    def lookup_open_about(self, raw: str) -> tuple[str | None, str | None]:
        """Return (canonical id, error). id is a listed open subject_key or note_id."""
        text = str(raw or "").strip()
        if not text:
            return None, "Error: about is required (subject_key or note_id)."
        subject = self.lookup_subject(text)
        if subject is not None:
            if subject in self.resolutions:
                return None, f"Error: {subject} already has a resolution."
            return subject, None
        if text in self.by_note:
            if text in self.note_verdicts:
                return None, f"Error: {text} already has a verdict."
            return text, None
        return None, (
            f"Error: unknown subject_key or note_id {text!r}. "
            "about must be an open conflict or note."
        )

    def store_resolution(
        self,
        subject: str,
        payload: dict[str, Any],
        *,
        write_cache: bool = True,
    ) -> None:
        digest = str(self.merged.candidate_set_hashes.get(subject) or "")
        body = dict(payload)
        body["kind"] = KIND_RESOLUTION
        body["subject_key"] = subject
        body["candidate_set_hash"] = digest
        body["patient_id"] = self.patient_id
        body["document_ids"] = sorted(_subject_document_ids(self.by_subject[subject]))
        body["prompt_version"] = self.prompt_version
        body["model"] = self.model
        if self.context_fingerprint or self.resolution_policy:
            body["schema"] = "lead-ctx-1"
            body["context_fingerprint"] = self.context_fingerprint
            body["policy"] = self.resolution_policy
        self.resolutions[subject] = body
        if write_cache and digest:
            self.cache.put(
                resolution_cache_key(
                    candidate_set_hash=digest,
                    prompt_version=self.prompt_version,
                    model=self.model,
                    context_fingerprint=self.context_fingerprint,
                    policy=self.resolution_policy,
                ),
                body,
            )

    def store_verdict(
        self,
        note_id: str,
        payload: dict[str, Any],
        *,
        write_cache: bool = True,
    ) -> None:
        note = self.by_note[note_id]
        digest = str(note.get("note_hash") or "")
        body = dict(payload)
        body["kind"] = NOTE_VERDICT_KIND
        body["note_id"] = note_id
        body["note_hash"] = digest
        body["patient_id"] = self.patient_id
        body["document_ids"] = sorted(document_ids_of(note))
        body["prompt_version"] = self.prompt_version
        body["model"] = self.model
        if self.context_fingerprint or self.resolution_policy:
            body["schema"] = "lead-ctx-1"
            body["context_fingerprint"] = self.context_fingerprint
            body["policy"] = self.resolution_policy
        self.note_verdicts[note_id] = body
        if write_cache and digest:
            self.cache.put(
                note_verdict_cache_key(
                    note_hash=digest,
                    prompt_version=self.prompt_version,
                    model=self.model,
                    context_fingerprint=self.context_fingerprint,
                    policy=self.resolution_policy,
                ),
                body,
            )

    def apply_forced_ending(self, *, comment: str) -> None:
        for subject in list(self.open_subjects()):
            conflict = self.by_subject[subject]
            candidates = [
                {
                    "value": row.get("value"),
                    "quotes": list(row.get("quotes") or []),
                    "comment": "",
                }
                for row in (conflict.get("candidates") or [])
                if isinstance(row, dict)
            ]
            self.store_resolution(
                subject,
                {
                    "status": "escalated",
                    "candidates": candidates,
                    "comment": comment,
                    "qa": self.take_qa(subject),
                },
                write_cache=False,
            )
        for note_id in list(self.open_note_ids()):
            self.store_verdict(
                note_id,
                {
                    "verdict": "unverified",
                    "reason": comment,
                    "offered_for_review": True,
                    "qa": self.take_qa(note_id),
                },
                write_cache=False,
            )

    def to_result(self, *, stopped_reason: str, cache_hit: bool = False) -> LeadResult:
        return LeadResult(
            resolutions=[self.resolutions[key] for key in sorted(self.resolutions)],
            note_verdicts=[self.note_verdicts[key] for key in sorted(self.note_verdicts)],
            run_dir=str(self.run_path or ""),
            stopped_reason=stopped_reason,
            cache_hit=cache_hit,
        )


def apply_lead_result(merged: MergeResult, result: LeadResult) -> MergeResult:
    merged.resolutions = list(result.resolutions)
    merged.note_verdicts = list(result.note_verdicts)
    merged.lead_run_dir = result.run_dir
    merged.lead_stopped_reason = result.stopped_reason
    return merged


def _cached_resolution_ok(payload: dict[str, Any], fingerprint: str, policy: str) -> bool:
    """Reject old or mismatched lead JSON. A filename match is not validation."""
    if not fingerprint and not policy:
        return True
    if str(payload.get("schema") or "") != "lead-ctx-1":
        return False
    if str(payload.get("context_fingerprint") or "") != str(fingerprint or ""):
        return False
    if str(payload.get("policy") or "") != str(policy or ""):
        return False
    status = str(payload.get("status") or payload.get("verdict") or "")
    if status == "conflict" and "chosen" not in payload:
        return False
    if status == "clear" and "value" not in payload:
        return False
    if status == "escalated" and "candidates" not in payload:
        return False
    return True


def make_lead_runner(
    *,
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    llm_factory: Callable[[dict[str, Any]], Any],
    page_chars: int,
    model: str,
    prompt_version: str = AGENT_NAME,
    patient_id: str = "",
    pool: WorkerPool | None = None,
    agent_path: Path | None = None,
    lead_run_root: Path | None = None,
    resolution_cache: MappingResolutionCache | None = None,
    config: Mapping[str, Any] | None = None,
    error_policy: WorkerErrorPolicy | None = None,
    context_length: int | None = None,
    lead_llm: Any | None = None,
    cost_callback_factory: CostCallbackFactory | None = None,
    budget_factory: BudgetFactory | None = None,
    raise_if_stopped: StopFn | None = None,
    raise_if_checkpoint_stop: StopFn | None = None,
    context_fingerprint: str = "",
    resolution_policy: str = "",
) -> Callable[[MergeResult], LeadResult]:
    def _run(merged: MergeResult) -> LeadResult:
        result = run_mapping_lead(
            merged,
            documents=documents,
            nodes=nodes,
            llm_factory=llm_factory,
            page_chars=page_chars,
            model=model,
            prompt_version=prompt_version,
            patient_id=patient_id,
            pool=pool,
            agent_path=agent_path,
            lead_run_root=lead_run_root,
            resolution_cache=resolution_cache,
            config=config,
            error_policy=error_policy,
            context_length=context_length,
            lead_llm=lead_llm,
            cost_callback_factory=cost_callback_factory,
            budget_factory=budget_factory,
            raise_if_stopped=raise_if_stopped,
            raise_if_checkpoint_stop=raise_if_checkpoint_stop,
            context_fingerprint=context_fingerprint,
            resolution_policy=resolution_policy,
        )
        apply_lead_result(merged, result)
        return result

    return _run


def run_mapping_lead(
    merged: MergeResult,
    *,
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    llm_factory: Callable[[dict[str, Any]], Any],
    page_chars: int,
    model: str,
    prompt_version: str = AGENT_NAME,
    patient_id: str = "",
    pool: WorkerPool | None = None,
    agent_path: Path | None = None,
    lead_run_root: Path | None = None,
    resolution_cache: MappingResolutionCache | None = None,
    config: Mapping[str, Any] | None = None,
    error_policy: WorkerErrorPolicy | None = None,
    context_length: int | None = None,
    lead_llm: Any | None = None,
    cost_callback_factory: CostCallbackFactory | None = None,
    budget_factory: BudgetFactory | None = None,
    raise_if_stopped: StopFn | None = None,
    raise_if_checkpoint_stop: StopFn | None = None,
    context_fingerprint: str = "",
    resolution_policy: str = "",
) -> LeadResult:
    """Investigate conflicts and notes. Never dispatches the extraction batch."""
    docs = list(documents)
    agent_dir = Path(agent_path) if agent_path is not None else package_dir(prompt_version)
    cache = resolution_cache or MappingResolutionCache()
    session = LeadSession(
        merged=merged,
        documents=docs,
        nodes=list(nodes),
        prompt_version=prompt_version,
        model=model,
        patient_id=patient_id,
        cache=cache,
        context_fingerprint=context_fingerprint,
        resolution_policy=resolution_policy,
    )
    session.load_cache()
    if session.all_cached():
        return session.to_result(stopped_reason="cache_hit", cache_hit=True)

    cfg = dict(config or {})
    runs = Path(lead_run_root) if lead_run_root is not None else LEAD_RUNS_DIR
    run_path = runs / safe_component(patient_id or "patient") / "lead"
    run_path.mkdir(parents=True, exist_ok=True)
    session.run_path = run_path
    start_manifest(
        run_path,
        kind="mapping_lead",
        roles={"lead": LEAD_AGENT_ID},
        sources=[
            {"id": document_id_of(item), "name": str(item.get("name") or document_id_of(item))}
            for item in docs
        ],
        metadata={
            "patient_id": patient_id,
            "model": model,
            "prompt_version": prompt_version,
            "conflict_count": len(session.by_subject),
            "note_count": len(session.by_note),
            "cached_conflicts": len(session.cached_subjects),
            "cached_notes": len(session.cached_notes),
        },
        reset=True,
    )
    _log_lead(
        run_path,
        event="lead_start",
        open_conflicts=len(session.open_subjects()),
        open_notes=len(session.open_note_ids()),
        cache_hit=False,
    )

    llm = lead_llm if lead_llm is not None else llm_factory(
        {"name": "lead", "link": "lead", "text": ""}
    )
    policy = error_policy or WorkerErrorPolicy.on_client(llm) or WorkerErrorPolicy()
    tools = make_lead_tools(
        session,
        llm_factory=llm_factory,
        page_chars=page_chars,
        model=model,
        prompt_version=prompt_version,
        pool=pool,
        agent_path=agent_dir,
        config=cfg,
        error_policy=policy,
        context_length=context_length,
        cost_callback_factory=cost_callback_factory,
    )
    ToolContract.apply(tools, lead_tool_contract())
    panel = MappingLeadStatePanel(session, context_length=context_length)
    middleware = ContextEditingMiddleware(
        run_path,
        handoff=MappingHandoff(),
        state_panel=panel,
        committed_writes=MappingCommittedWrites(),
        closed_work=_lead_closed_work(session),
        context_length=context_length,
        **context_editing_kwargs(cfg),
    )
    system_text = _lead_system_text(agent_dir)
    prefix = [SystemMessage(content=system_text, id=LEAD_SYSTEM_ID)]
    task = HumanMessage(content=_lead_task_text(session), id=LEAD_TASK_ID)
    budget_cm = budget_factory(run_path) if budget_factory is not None else nullcontext()
    stopped_reason = "completed"
    try:
        with budget_cm:
            _attach_cost(llm, cost_callback_factory, run_path, model, context_length)
            middleware.set_request_overhead(message_text(prefix[0].content), tools)
            agent = create_agent(llm, tools, system_prompt=prefix[0], middleware=[middleware])

            def _on_message(message: Any) -> None:
                msg_type = str(getattr(message, "type", "") or "").lower()
                tool_calls = getattr(message, "tool_calls", None) or []
                turn_done = msg_type == "tool" or (msg_type == "ai" and not tool_calls)
                if turn_done and raise_if_checkpoint_stop is not None:
                    raise_if_checkpoint_stop(run_path)

            with bound_agent(run_path, agent_id=LEAD_AGENT_ID, role="lead"):
                step_id = step_id_for(LEAD_AGENT_ID, role="lead", run_dir=run_path)
                append_messages(run_path, step_id, prefix[0])
                stream_worker_messages(
                    agent,
                    [*prefix[1:], task],
                    run_path=run_path,
                    step_dir=run_path,
                    step_id=step_id,
                    skip_system=True,
                    raise_if_stopped=raise_if_stopped,
                    raise_if_checkpoint_stop=raise_if_checkpoint_stop,
                    stream_config={"recursion_limit": _LEAD_RECURSION_LIMIT},
                    on_message=_on_message,
                )
    except Exception as exc:
        names = {item.__name__ for item in type(exc).__mro__}
        lead_step = step_id_for(LEAD_AGENT_ID, role="lead", run_dir=run_path)
        write_record(run_path, lead_step, "error", error=f"{type(exc).__name__}: {exc}")
        mark_finished(run_path, lead_step, status="error", error=type(exc).__name__)
        if "PriceUnknown" in names:
            raise
        if "CostLimitReached" in names or "UnscopedPaidCall" in names:
            session.apply_forced_ending(comment=COST_LIMIT_COMMENT)
            stopped_reason = STOP_REASON_COST
        elif type(exc).__name__ in {"RunStopped", "WorkerPoolStopped"}:
            stopped_reason = "stopped"
            raise
        else:
            action = policy.classify(exc)
            if action is WorkerErrorAction.ABORT_RUN:
                policy.abort(run_path, exc)
            raise
    if (
        stopped_reason != STOP_REASON_COST
        and not session.finished
        and (session.open_subjects() or session.open_note_ids())
    ):
        session.apply_forced_ending(comment=INCOMPLETE_COMMENT)
        stopped_reason = STOP_REASON_INCOMPLETE
    _finalize_lead_run(run_path, session, stopped_reason)
    return session.to_result(stopped_reason=stopped_reason, cache_hit=False)


def make_lead_tools(
    session: LeadSession,
    *,
    llm_factory: Callable[[dict[str, Any]], Any],
    page_chars: int,
    model: str,
    prompt_version: str,
    pool: WorkerPool | None,
    agent_path: Path,
    config: Mapping[str, Any],
    error_policy: WorkerErrorPolicy,
    context_length: int | None,
    cost_callback_factory: CostCallbackFactory | None,
) -> list[Any]:
    documents = session.documents

    @tool("ask_worker")
    def ask_worker(worker_id: str, question: str, about: str) -> str:
        """Ask one extraction worker a fresh follow-up question.

        ``worker_id`` is ``document:<document id>`` from the conflict list.
        ``about`` is the subject_key of the conflict or the note_id of the note
        this question is about; it must be an open item. This is a new call,
        not a resumed transcript: the worker sees the cached shared prefix,
        its earlier answer, this question, and the text around its quoted
        spans. It can page with read_document when that window is not enough.
        Do not send the whole document; code withholds it.
        Example: {"worker_id": "document:clinic-note", "about": "has_diabetes", "question": "Was the 5.1 mmol/L glucose fasting or random?"}
        """
        if session.finished:
            return "Error: already finished."
        wanted = str(worker_id or "").strip()
        question_text = str(question or "").strip()
        about_id, about_error = session.lookup_open_about(about)
        if about_error:
            return about_error
        if not wanted:
            return "Error: worker_id is required."
        if not question_text:
            return "Error: question is required."
        doc_id = parse_worker_document_id(wanted)
        document = session.document_by_id.get(doc_id)
        if document is None:
            for item in documents:
                if str(item.get("name") or "") == doc_id:
                    document = item
                    doc_id = document_id_of(item)
                    break
        if document is None:
            return f"Error: unknown worker {wanted!r}."
        canonical = MAPPING_WORKER_SPEC.worker_id(doc_id)

        def _job() -> str:
            llm = llm_factory(document)
            if pool is not None:
                pool.bind(llm)
            error_policy.bind(llm)
            if session.run_path is not None:
                _attach_cost(
                    llm,
                    cost_callback_factory,
                    session.run_path,
                    model,
                    context_length,
                )
            follow_path = followup_run_path(session.run_path or Path("."), canonical)
            return run_followup_worker(
                document=document,
                nodes=session.nodes,
                merged=session.merged,
                question=question_text,
                llm=llm,
                page_chars=page_chars,
                model=model,
                prompt_version=prompt_version,
                agent_path=agent_path,
                run_path=follow_path,
                config=config,
                error_policy=error_policy,
                context_length=context_length,
            )

        try:
            answer = pool.submit(_job).result() if pool is not None else _job()
        except Exception as exc:
            if type(exc).__name__ in {"CostLimitReached", "RunStopped", "WorkerPoolStopped"}:
                raise
            action = error_policy.classify(exc)
            if action is WorkerErrorAction.ABORT_RUN:
                error_policy.abort(session.run_path, exc)
            return f"Error: follow-up failed ({type(exc).__name__})."
        item_id = about_id or ""
        session.pending_qa.setdefault(item_id, []).append(
            {"worker_id": canonical, "question": question_text, "answer": str(answer or "")}
        )
        if session.run_path is not None:
            log_fields: dict[str, Any] = {
                "event": "lead_tool",
                "tool": "ask_worker",
                "worker_id": canonical,
                "status": "ok",
            }
            if item_id in session.by_subject:
                log_fields["subject_key"] = item_id
            elif item_id in session.by_note:
                log_fields["note_id"] = item_id
            _log_lead(session.run_path, **log_fields)
        return str(answer or "")

    @tool("resolve_clear")
    def resolve_clear(node: str, quotes: list[str], value: Any = None) -> str:
        """Record that a listed conflict is not a real disagreement.

        Use this when follow-up showed the candidates agree, one was a
        misread, or the node has no value. ``node`` is the subject_key
        (node id is display only). ``value`` is the cleared value, or null.
        Quotes must appear in a source document.
        Order by measured date before document date. A later "denies" or
        silence does not erase a positive history finding. Compare only the
        same units, or units with a known conversion. Attach reference ranges
        only within the same lab or the same document.
        Example: {"node": "has_diabetes", "value": true, "quotes": ["Type 2 diabetes since 2014"]}
        """
        return _record_clear(session, documents, node, value, quotes)

    @tool("resolve_conflict")
    def resolve_conflict(
        node: str,
        chosen: Any,
        candidates: list[dict[str, Any]],
        reason: str,
    ) -> str:
        """Choose one value among at least two distinct candidate values.

        ``node`` is the subject_key. ``chosen`` must be one of ``candidates``.
        Each candidate is {value, quotes}. Code rejects fewer than two distinct
        values, and a chosen value that is not among them.
        Order by measured date before document date. A later "denies" or
        silence does not erase a positive history finding. Compare only the
        same units, or units with a known conversion. Attach reference ranges
        only within the same lab or the same document.
        Example: {"node": "has_diabetes", "chosen": true, "candidates": [{"value": true, "quotes": ["diabetes mellitus"]}, {"value": false, "quotes": ["denies diabetes"]}], "reason": "2014 clinic note states the diagnosis; 2022 silence does not retract it"}
        """
        return _record_conflict(session, documents, node, chosen, candidates, reason)

    @tool("escalate")
    def escalate(node: str, candidates: list[dict[str, Any]], comment: str) -> str:
        """Leave a conflict for a clinician. Do not pick a value.

        ``node`` is the subject_key. Each candidate is {value, quotes, comment}.
        Example: {"node": "systolic_bp", "candidates": [{"value": 118, "quotes": ["118/70 in clinic"], "comment": "clinic"}, {"value": 168, "quotes": ["168/94 at home"], "comment": "home cuff"}], "comment": "clinic versus home series, no conversion"}
        """
        return _record_escalate(session, documents, node, candidates, comment)

    @tool("review_note")
    def review_note(note_id: str, verdict: str, reason: str) -> str:
        """Record whether a context note's quotes support the note.

        ``verdict`` is supported or unsupported. Unsupported notes stay in the
        run record and Patient Context, and do not reach reasoning. Every
        supported or unjudged note reaches reasoning.
        You may ask_worker about the note first.
        Example: {"note_id": "note_ab12cd34ef56", "verdict": "supported", "reason": "the quoted family-history sentence states the fact"}
        """
        return _record_note(session, note_id, verdict, reason)

    @tool("finish")
    def finish() -> str:
        """End the lead after every conflict has one resolution and every note one verdict.

        Refused while a conflicting node has no resolution or a note has no verdict.
        Example: {}
        """
        if session.finished:
            return "Error: already finished."
        open_nodes = session.open_subjects()
        open_notes = session.open_note_ids()
        if open_nodes or open_notes:
            parts = []
            if open_nodes:
                parts.append("unresolved conflicts: " + ", ".join(open_nodes))
            if open_notes:
                parts.append("unreviewed notes: " + ", ".join(open_notes))
            return "Error: " + "; ".join(parts) + "."
        session.finished = True
        if session.run_path is not None:
            _log_lead(
                session.run_path,
                event="lead_tool",
                tool="finish",
                status="ok",
                open_conflicts=0,
                open_notes=0,
            )
        return "Finished."

    return [ask_worker, resolve_clear, resolve_conflict, escalate, review_note, finish]


def lead_tool_contract() -> ToolContractSpec:
    return ToolContractSpec(
        tools={
            "ask_worker": ToolOverride(description=_ASK_WORKER_DESCRIPTION),
            "resolve_clear": ToolOverride(description=_RESOLVE_CLEAR_DESCRIPTION),
            "resolve_conflict": ToolOverride(description=_RESOLVE_CONFLICT_DESCRIPTION),
            "escalate": ToolOverride(description=_ESCALATE_DESCRIPTION),
            "review_note": ToolOverride(description=_REVIEW_NOTE_DESCRIPTION),
            "finish": ToolOverride(description=_FINISH_DESCRIPTION),
        }
    )


def _record_clear(
    session: LeadSession,
    documents: list[dict[str, Any]],
    node: str,
    value: Any,
    quotes: Any,
) -> str:
    error = _begin_resolution(session, node)
    if error:
        return error
    subject = session.lookup_subject(node) or ""
    stored_quotes, _spans, quote_error = resolve_quotes(quotes, documents)
    if quote_error:
        return quote_error
    if value is not None and not stored_quotes:
        return quote_not_found_error("documents")
    session.store_resolution(
        subject,
        {
            "status": "clear",
            "value": value,
            "quotes": stored_quotes,
            "qa": session.take_qa(subject),
        },
    )
    _log_resolution(session, "resolve_clear", subject, status="clear", quote_count=len(stored_quotes))
    return f"Cleared {subject}."


def _record_conflict(
    session: LeadSession,
    documents: list[dict[str, Any]],
    node: str,
    chosen: Any,
    candidates: list[dict[str, Any]],
    reason: str,
) -> str:
    error = _begin_resolution(session, node)
    if error:
        return error
    subject = session.lookup_subject(node) or ""
    why = str(reason or "").strip()
    if not why:
        return "Error: reason is required."
    parsed, parse_error = _parse_candidates(candidates, documents, require_comment=False)
    if parse_error:
        return parse_error
    distinct = _distinct_values([row.get("value") for row in parsed])
    if len(distinct) < 2:
        return "Error: resolve_conflict needs at least 2 distinct values."
    if not any(_same_value(chosen, item) for item in distinct):
        return "Error: chosen is not one of the candidate values."
    session.store_resolution(
        subject,
        {
            "status": "conflict",
            "chosen": chosen,
            "candidates": parsed,
            "reason": why,
            "qa": session.take_qa(subject),
        },
    )
    _log_resolution(
        session,
        "resolve_conflict",
        subject,
        status="conflict",
        candidate_count=len(parsed),
    )
    return f"Resolved {subject}."


def _record_escalate(
    session: LeadSession,
    documents: list[dict[str, Any]],
    node: str,
    candidates: list[dict[str, Any]],
    comment: str,
) -> str:
    error = _begin_resolution(session, node)
    if error:
        return error
    subject = session.lookup_subject(node) or ""
    note = str(comment or "").strip()
    if not note:
        return "Error: comment is required."
    parsed, parse_error = _parse_candidates(candidates, documents, require_comment=True)
    if parse_error:
        return parse_error
    session.store_resolution(
        subject,
        {
            "status": "escalated",
            "candidates": parsed,
            "comment": note,
            "qa": session.take_qa(subject),
        },
    )
    _log_resolution(
        session,
        "escalate",
        subject,
        status="escalated",
        candidate_count=len(parsed),
    )
    return f"Escalated {subject}."


def _record_note(session: LeadSession, note_id: str, verdict: str, reason: str) -> str:
    if session.finished:
        return "Error: already finished."
    key = str(note_id or "").strip()
    if key not in session.by_note:
        return f"Error: unknown note {note_id!r}."
    if key in session.note_verdicts:
        return f"Error: {key} already has a verdict."
    kind = str(verdict or "").strip().lower()
    if kind not in {"supported", "unsupported"}:
        return "Error: verdict must be supported or unsupported."
    why = str(reason or "").strip()
    if not why:
        return "Error: reason is required."
    offered = kind != "unsupported"
    session.store_verdict(
        key,
        {
            "verdict": kind,
            "reason": why,
            "offered_for_review": offered,
            "qa": session.take_qa(key),
        },
    )
    if session.run_path is not None:
        _log_lead(
            session.run_path,
            event="lead_tool",
            tool="review_note",
            note_id=key,
            verdict=kind,
            status="ok",
        )
    return f"Reviewed {key} as {kind}."


def _begin_resolution(session: LeadSession, node: str) -> str | None:
    if session.finished:
        return "Error: already finished."
    subject = session.lookup_subject(node)
    if subject is None:
        return f"Error: unknown conflict node {node!r}. Use a listed subject_key."
    if subject in session.resolutions:
        return f"Error: {subject} already has a resolution."
    return None


def _parse_candidates(
    candidates: list[dict[str, Any]] | None,
    documents: list[dict[str, Any]],
    *,
    require_comment: bool,
) -> tuple[list[dict[str, Any]], str | None]:
    if not isinstance(candidates, list) or not candidates:
        return [], "Error: candidates are required."
    parsed: list[dict[str, Any]] = []
    for row in candidates:
        if not isinstance(row, dict):
            return [], "Error: each candidate must be an object."
        quotes, _spans, quote_error = resolve_quotes(row.get("quotes"), documents)
        if quote_error:
            return [], quote_error
        item: dict[str, Any] = {"value": row.get("value"), "quotes": quotes}
        comment = str(row.get("comment") or "").strip()
        if require_comment:
            item["comment"] = comment
        elif comment:
            item["comment"] = comment
        parsed.append(item)
    return parsed, None


def _distinct_values(values: Sequence[Any]) -> list[Any]:
    distinct: list[Any] = []
    for item in values:
        if not any(_same_value(item, existing) for existing in distinct):
            distinct.append(item)
    return distinct


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) is bool(right) and type(left) is type(right) and left == right
    if left == right:
        return True
    try:
        if left is None or right is None:
            return left is right
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return float(left) == float(right)
    except (TypeError, ValueError):
        return False
    return str(left) == str(right)


def _lead_closed_work(session: LeadSession) -> ClosedWork:
    return ClosedWork(
        closed_ids=lambda: set(session.resolutions) | set(session.note_verdicts),
        open_count=lambda: len(session.open_subjects()) + len(session.open_note_ids()),
        turns_per_closed=lambda: (),
        stub_renderer=lambda name, content, **kwargs: cleared_tool_stub(name, content),
        covers=lambda content, closed, **kwargs: False,
        result_tools=frozenset({"ask_worker"}),
    )


def _lead_system_text(agent_path: Path) -> str:
    prompt = load_prompt(agent_path, "lead").strip()
    skills = load_skills(agent_path, ("resolve",)).strip()
    parts = [part for part in (prompt, skills) if part]
    return "\n\n".join(parts).strip()


def _lead_task_text(session: LeadSession) -> str:
    lines = [
        "Resolve every conflict and review every context note.",
        "Lookups use subject_key; node id is display only.",
        "You may ask_worker for a fresh follow-up. Call finish when every item has exactly one decision.",
        "",
        "Conflicts:",
    ]
    if not session.by_subject:
        lines.append("(none)")
    for subject, conflict in session.by_subject.items():
        display = str(conflict.get("node_name") or subject)
        mark = " [already resolved]" if subject in session.resolutions else ""
        lines.append(f"- {subject} (display {display}){mark}")
        for row in conflict.get("candidates") or []:
            if not isinstance(row, dict):
                continue
            worker_ids = sorted(
                MAPPING_WORKER_SPEC.worker_id(doc_id) for doc_id in document_ids_of(row)
            )
            date = str(row.get("measured_date") or "").strip()
            unit = str(row.get("unit") or "").strip()
            extra = ""
            if date:
                extra += f" measured_date={date}"
            if unit:
                extra += f" unit={unit}"
            lines.append(
                f"  value={row.get('value')!r} polarity={row.get('polarity')} "
                f"workers={worker_ids}{extra}"
            )
            for quote in row.get("quotes") or []:
                text = str(quote or "").strip()
                if text:
                    lines.append(f"  quote: {text}")
    lines.append("")
    lines.append("Context notes:")
    if not session.by_note:
        lines.append("(none)")
    for note_id, note in session.by_note.items():
        mark = " [already reviewed]" if note_id in session.note_verdicts else ""
        worker_ids = sorted(
            MAPPING_WORKER_SPEC.worker_id(doc_id) for doc_id in document_ids_of(note)
        )
        lines.append(f"- {note_id}{mark} workers={worker_ids}")
        text = str(note.get("text") or "").strip()
        if text:
            lines.append(f"  text: {text}")
        why = str(note.get("why_relevant") or "").strip()
        if why:
            lines.append(f"  why_relevant: {why}")
        for quote in note.get("quotes") or []:
            q = str(quote or "").strip()
            if q:
                lines.append(f"  quote: {q}")
    return "\n".join(lines)


def _subject_document_ids(conflict: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    for row in conflict.get("candidates") or []:
        if isinstance(row, dict):
            found.update(document_ids_of(row))
    return found


def _attach_cost(
    llm: Any,
    factory: CostCallbackFactory | None,
    run_path: Path,
    model: str,
    context_length: int | None,
) -> None:
    attach_mapping_cost(llm, factory, run_path, model, context_length)


def _log_resolution(
    session: LeadSession,
    tool: str,
    subject: str,
    *,
    status: str,
    candidate_count: int | None = None,
    quote_count: int | None = None,
) -> None:
    if session.run_path is None:
        return
    payload: dict[str, Any] = {
        "event": "lead_tool",
        "tool": tool,
        "subject_key": subject,
        "status": status,
    }
    if candidate_count is not None:
        payload["candidate_count"] = candidate_count
    if quote_count is not None:
        payload["quote_count"] = quote_count
    _log_lead(session.run_path, **payload)


def _log_lead(run_path: Path, **fields: Any) -> None:
    event = {key: value for key, value in fields.items() if key in _EVENT_KEYS}
    event.setdefault("event", "lead")
    event.setdefault("agent_id", LEAD_AGENT_ID)
    event.setdefault("role", "lead")
    append_event(run_path, event)


def _finalize_lead_run(run_path: Path, session: LeadSession, stopped_reason: str) -> None:
    rows = cost_rows(run_path)
    prompt, completion = token_totals(rows)
    _log_lead(
        run_path,
        event="lead_end",
        stopped_reason=stopped_reason,
        open_conflicts=len(session.open_subjects()),
        open_notes=len(session.open_note_ids()),
        status=stopped_reason,
    )
    manifest_status = (
        "completed" if stopped_reason in _COMPLETED_MANIFEST_STATUSES else str(stopped_reason)
    )
    mark_finished(
        run_path,
        step_id_for(LEAD_AGENT_ID, role="lead", run_dir=run_path),
        status=str(stopped_reason),
        resolutions=len(session.resolutions),
        note_verdicts=len(session.note_verdicts),
    )
    finalize_manifest(
        run_path,
        status=manifest_status,
        tokens={"prompt": prompt, "completion": completion, "total": prompt + completion},
        cost_usd=provider_total(rows),
        metadata={
            "stopped_reason": stopped_reason,
            "resolution_count": len(session.resolutions),
            "note_verdict_count": len(session.note_verdicts),
            "offered_note_count": len(
                notes_offered_for_review(
                    MergeResult(
                        assignments=[],
                        conflicts=[],
                        notes=list(session.merged.notes),
                        note_verdicts=list(session.note_verdicts.values()),
                    )
                )
            ),
        },
    )


_ASK_WORKER_DESCRIPTION = (
    "Ask one extraction worker a fresh follow-up question. worker_id is "
    "document:<document id> from the conflict list. about is the subject_key of "
    "the conflict or the note_id of the note this question is about; it must be "
    "an open item. This is a new call, not a resumed transcript: the worker sees "
    "the cached shared prefix, its earlier answer, this question, and the text "
    "around its quoted spans. It can page with read_document when that window is "
    "not enough. Do not send the whole document; code withholds it. Example: "
    "{\"worker_id\": \"document:clinic-note\", \"about\": \"has_diabetes\", "
    "\"question\": \"Was the 5.1 mmol/L glucose fasting or random?\"}"
)
_RESOLVE_CLEAR_DESCRIPTION = (
    "Record that a listed conflict is not a real disagreement. Use this when "
    "follow-up showed the candidates agree, one was a misread, or the node has "
    "no value. node is the subject_key (node id is display only). value is the "
    "cleared value, or null. Quotes must appear in a source document. Order by "
    "measured date before document date. A later \"denies\" or silence does not "
    "erase a positive history finding. Compare only the same units, or units "
    "with a known conversion. Attach reference ranges only within the same lab "
    "or the same document. Example: {\"node\": \"has_diabetes\", \"value\": true, "
    "\"quotes\": [\"Type 2 diabetes since 2014\"]}"
)
_RESOLVE_CONFLICT_DESCRIPTION = (
    "Choose one value among at least two distinct candidate values. node is the "
    "subject_key. chosen must be one of candidates. Each candidate is {value, "
    "quotes}. Code rejects fewer than two distinct values, and a chosen value "
    "that is not among them. Order by measured date before document date. A "
    "later \"denies\" or silence does not erase a positive history finding. "
    "Compare only the same units, or units with a known conversion. Attach "
    "reference ranges only within the same lab or the same document. Example: "
    "{\"node\": \"has_diabetes\", \"chosen\": true, \"candidates\": [{\"value\": true, "
    "\"quotes\": [\"diabetes mellitus\"]}, {\"value\": false, \"quotes\": "
    "[\"denies diabetes\"]}], \"reason\": \"2014 clinic note states the diagnosis; "
    "2022 silence does not retract it\"}"
)
_ESCALATE_DESCRIPTION = (
    "Leave a conflict for a clinician. Do not pick a value. node is the "
    "subject_key. Each candidate is {value, quotes, comment}. Example: "
    "{\"node\": \"systolic_bp\", \"candidates\": [{\"value\": 118, \"quotes\": "
    "[\"118/70 in clinic\"], \"comment\": \"clinic\"}, {\"value\": 168, \"quotes\": "
    "[\"168/94 at home\"], \"comment\": \"home cuff\"}], \"comment\": "
    "\"clinic versus home series, no conversion\"}"
)
_REVIEW_NOTE_DESCRIPTION = (
    "Record whether a document-level context note's quotes support the note. "
    "verdict is supported or unsupported. An unsupported note stays in the "
    "run record and does not reach reasoning. Every supported or unjudged "
    "note reaches reasoning. Linked notes are not in this list and are not marked "
    "unsupported. You may ask_worker about the note first. Example: "
    "{\"note_id\": \"note_ab12cd34ef56\", \"verdict\": \"supported\", "
    "\"reason\": \"the quoted family-history sentence states the fact\"}"
)
_FINISH_DESCRIPTION = (
    "End the lead after every conflict has one resolution and every "
    "document-level note one verdict. Linked notes are not in this list and "
    "do not need a verdict. Refused while a conflicting node has no resolution "
    "or a document-level note has no verdict. Example: {}"
)
