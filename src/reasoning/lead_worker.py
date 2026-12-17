"""Shared lead-worker loop for V5 qualifier evaluators, tree workers, and signal check.

``WorkerKind`` is the per-kind spec (prompt, skills, tools, prefix, return).
``LeadWorker`` owns the agent loop, cached shared prefix, thread files, events,
usage rows, and resume. Kind-specific public functions stay as thin wrappers.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agent_harness.errors import WorkerErrorPolicy
from agent_harness.worker_pool import WorkerPool
from agent_harness.prompt_cache import enable_worker_tail_cache, prompt_cache_isolated
from agent_harness.prompt_loader import load_prompt
from agent_harness.worker_stream import stream_worker_messages
from reasoning.worker_lifecycle import (
    WorkerCancelled,
    WorkerTimedOut,
    cancel_flag,
    end_kind_for_exc,
    event_kind_for_status,
    mark_worker_ended,
    register_worker_future,
    worker_is_terminal,
    worker_wall_clock_timeout_s,
)
from ecgpipeline.llm_settings import WORKER_CALL_DEADLINE_S
from ecgpipeline.paths import repo_relative
from ecgpipeline.worker_threads import (
    THREAD_FILENAME,
    load_worker_thread,
    resume_thread,
    save_worker_thread,
    thread_path,
    worker_lock,
)
from graph_building.context_editing import assemble_cache_markers
from graph_building.control import raise_if_checkpoint_stop, raise_if_stopped, stop_mode
from graph_building.skill_index import skill_body


def immediate_stop(run_dir: Path | None) -> bool:
    """True when the run directory asked workers to stop now."""
    return stop_mode(run_dir) == "immediate"
from reasoning.case_id import (
    model_visible_graph_label,
    model_visible_recording_id,
    redact_model_text,
    wrap_tools_redact_identity,
)
from reasoning.ledger_view import render_case_facts
from reasoning.run_overrides import load_overrides
from reasoning.run_state import CASE_STORE, ReasoningRunState
from reasoning.turn_loop import fill_human_task, package_dir
from reasoning.worker_log import (
    accumulate_worker_usage_index,
    append_worker_messages,
    load_worker_index,
    record_worker_event,
)
from reasoning.worker_spec import WorkerSpec, worker_id_of
from run_records.context import bound_agent, bound_wall_deadline
from ecgpipeline.paid_attempt import is_wall_clock_error

WORKER_CASE_ID = "reasoning-worker-case"
STATUS_FINISHED = "finished"
STATUS_SUSPENDED = "suspended"
STATUS_ERROR = "error"
RESUME_ALTERNATIVE = "Start a new worker instead"

_LOG_LOCK = threading.Lock()

MakeTools = Callable[..., Sequence[Any]]
OwnMessage = Callable[..., HumanMessage]
PrefixBuilder = Callable[..., Sequence[BaseMessage]]
OutcomeParser = Callable[..., Any]
StartedPayload = Callable[..., Mapping[str, Any]]
WorkerIdFor = Callable[[Any], str]


@dataclass
class WorkerOutcome:
    """Structured return from one lead-worker run."""

    diagnosis: str
    worker_id: str
    wave: int | None = None
    status: str = STATUS_ERROR
    verdict: str | None = None
    reasoning: str | None = None
    concerns: list[dict[str, str]] = field(default_factory=list)
    report_snippet: str | None = None
    refs: list[str] = field(default_factory=list)
    argument: str | None = None
    question: str | None = None
    depends_on: str | None = None
    error: str | None = None
    after: dict[str, Any] = field(default_factory=dict)

    def as_verdict_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"status": self.status}
        if self.verdict:
            row["verdict"] = self.verdict
        if self.reasoning:
            row["reasoning"] = self.reasoning
        if self.concerns:
            row["concerns"] = list(self.concerns)
        if self.report_snippet:
            row["report_snippet"] = self.report_snippet
        if self.refs:
            row["refs"] = list(self.refs)
        if self.argument:
            row["argument"] = self.argument
        if self.question:
            row["question"] = self.question
        if self.depends_on:
            row["depends_on"] = self.depends_on
        if self.error:
            row["error"] = self.error
        return row


@dataclass(frozen=True)
class WorkerKind:
    """Spec for one worker kind. Callables receive ``worker`` for run context."""

    name: str
    prompt_file: str
    skill_names: tuple[str, ...] = ()
    role: str = "worker"
    system_id: str = ""
    include_shared_case: bool = True
    no_result_error: str = "worker returned no result"
    restore_wave: bool = False
    worker_id_for: WorkerIdFor = field(default=lambda item: str(item or "").strip())
    make_tools: MakeTools = field(default=lambda *args, **kwargs: ())
    bind_result_tools: MakeTools | None = None
    own_message: OwnMessage | None = None
    build_prefix: PrefixBuilder | None = None
    parse_outcome: OutcomeParser | None = None
    started_payload: StartedPayload | None = None
    normalize_resume_message: Callable[[Any], str] = field(
        default=lambda message: str(message or "")
    )
    resume_event_payload: Callable[..., Mapping[str, Any]] | None = None
    missing_thread_error: Callable[[Any, str], str] | None = None
    before_resume: Callable[..., Mapping[str, Any]] | None = None
    after_resume: Callable[..., Mapping[str, Any] | None] | None = None

    def system_prompt_text(self, agent_name: str = "V8") -> str:
        agent_path = package_dir(agent_name)
        prompt = load_prompt(agent_path, self.prompt_file).strip()
        parts: list[str] = []
        if prompt:
            parts.append(prompt)
        for name in self.skill_names:
            skill_path = agent_path / "skills" / f"{name}.md"
            if not skill_path.is_file():
                continue
            body = skill_body(skill_path.read_text(encoding="utf-8")).strip()
            if body:
                parts.append(body)
        return "\n\n".join(parts).strip()


class LeadWorker:
    """One kind's agent loop: start, resume, and data-driven waves."""

    def __init__(
        self,
        state: ReasoningRunState,
        kind: WorkerKind | WorkerSpec,
        llm: Any,
        model_name: str = "",
        *,
        agent_name: str = "V8",
        graph: Any = None,
        recording_id: str = "",
        graph_label: str = "",
        slot_range: str = "",
        operator_goal: str = "",
        config: Mapping[str, Any] | None = None,
        prior_results: Mapping[str, Mapping[str, Any] | WorkerOutcome] | None = None,
    ) -> None:
        self.config: dict[str, Any] = dict(config or {})
        self.state = state
        self.kind = kind
        self.llm = llm
        self.model_name = model_name
        self.agent_name = agent_name
        self.graph = graph
        self.recording_id = recording_id
        self.graph_label = graph_label
        self.slot_range = slot_range
        self.operator_goal = operator_goal
        self.prior_results: dict[str, Mapping[str, Any] | WorkerOutcome] = dict(
            prior_results or {}
        )
        self._prefix: list[BaseMessage] | None = None
        self._prefix_lock = threading.Lock()

    def prefix_messages(self) -> list[BaseMessage]:
        """Cached shared prefix (system + optional case). Copied per worker."""
        with self._prefix_lock:
            if self._prefix is None:
                build_prefix = _kind_build_prefix(self.kind)
                if build_prefix is not None:
                    built = list(build_prefix(self.state, worker=self))
                else:
                    built = self._default_prefix()
                self._prefix = [_redact_message(message, self.state) for message in built]
            return [_copy_message(message) for message in self._prefix]

    def start(self, item: Any, *, wave: int | None = None, llm: Any = None) -> WorkerOutcome:
        if llm is not None and llm is not self.llm:
            return self.start_with_llm(item, wave=wave, llm=llm)
        worker_id = worker_id_of(self.kind, item)
        try:
            return self._run(item, worker_id, messages=None, wave=wave, previous_len=0)
        except Exception as exc:
            _raise_if_unreachable(
                exc,
                run_dir=self.state.run_dir,
                record=_abort_on_worker_unreachable(self.config),
            )
            return error_outcome(
                self.state,
                item,
                worker_id=worker_id,
                wave=wave,
                error=str(exc).strip() or exc.__class__.__name__,
                already_logged=worker_is_terminal(self.state.run_dir, worker_id),
            )

    def start_with_message(
        self,
        item: Any,
        message: HumanMessage,
        *,
        wave: int | None = None,
    ) -> WorkerOutcome:
        """Start a worker that has no thread on a caller-built first message.

        Same lock and hooks as a resume (``before_resume`` once, ``after_resume`` once),
        but the thread begins with a ``started`` event and the usual system prefix, not
        a ``resumed`` event on a stored thread.
        """
        worker_id = worker_id_of(self.kind, item)
        with worker_lock(self.state.run_dir, worker_id):
            try:
                before: Mapping[str, Any] = {}
                before_resume = _kind_before_resume(self.kind)
                if before_resume is not None:
                    before = dict(before_resume(item, worker_id, worker=self, message=message.content) or {})
                outcome = self._run(
                    item,
                    worker_id,
                    messages=None,
                    wave=wave,
                    previous_len=0,
                    first_message=message,
                )
                after_resume = _kind_after_resume(self.kind)
                if after_resume is not None:
                    extra = after_resume(
                        outcome,
                        item=item,
                        worker_id=worker_id,
                        worker=self,
                        message=message.content,
                        before=before,
                    )
                    if extra:
                        outcome.after = dict(extra)
                return outcome
            except Exception as exc:
                _raise_if_unreachable(
                    exc,
                    run_dir=self.state.run_dir,
                    record=_abort_on_worker_unreachable(self.config),
                )
                return error_outcome(
                    self.state,
                    item,
                    worker_id=worker_id,
                    wave=wave,
                    error=str(exc).strip() or exc.__class__.__name__,
                    already_logged=worker_is_terminal(self.state.run_dir, worker_id),
                )

    def resume(self, worker_id: str, message: Any, *, item: Any | None = None) -> WorkerOutcome:
        worker_id = str(worker_id or "").strip()
        target = item if item is not None else worker_id
        with worker_lock(self.state.run_dir, worker_id):
            try:
                answer = _kind_normalize_resume_message(self.kind, message)

                def _continue(continued: list[Any]) -> WorkerOutcome:
                    resumed_payload = _kind_resume_event_payload(
                        self.kind, target, worker_id, worker=self
                    )
                    _record_event(self.state.run_dir, worker_id, "resumed", dict(resumed_payload))
                    _record_event(self.state.run_dir, worker_id, "answer", {"message": answer})
                    before: Mapping[str, Any] = {}
                    before_resume = _kind_before_resume(self.kind)
                    if before_resume is not None:
                        before = dict(
                            before_resume(
                                target, worker_id, worker=self, message=answer
                            )
                            or {}
                        )
                    wave = (
                        _wave_from_index(self.state.run_dir, worker_id)
                        if _kind_restore_wave(self.kind)
                        else None
                    )
                    previous_len = max(0, len(continued) - 1)
                    outcome = self._run(
                        target,
                        worker_id,
                        messages=continued,
                        wave=wave,
                        previous_len=previous_len,
                    )
                    after_resume = _kind_after_resume(self.kind)
                    if after_resume is not None:
                        extra = after_resume(
                            outcome,
                            item=target,
                            worker_id=worker_id,
                            worker=self,
                            message=answer,
                            before=before,
                        )
                        if extra:
                            outcome.after = dict(extra)
                    return outcome

                result, error = resume_thread(
                    self.state.run_dir,
                    worker_id,
                    answer,
                    _continue,
                    alternative=RESUME_ALTERNATIVE,
                )
                if error is not None:
                    return error_outcome(
                        self.state,
                        target,
                        worker_id=worker_id,
                        error=error,
                    )
                return result
            except Exception as exc:
                _raise_if_unreachable(
                    exc,
                    run_dir=self.state.run_dir,
                    record=_abort_on_worker_unreachable(self.config),
                )
                return error_outcome(
                    self.state,
                    target,
                    worker_id=worker_id,
                    error=str(exc).strip() or exc.__class__.__name__,
                    already_logged=worker_is_terminal(self.state.run_dir, worker_id),
                )

    def continue_messages(
        self,
        item: Any,
        messages: Sequence[Any],
        *,
        wave: int | None = None,
    ) -> WorkerOutcome:
        """Continue an already-assembled thread (public ``messages=`` path)."""
        worker_id = worker_id_of(self.kind, item)
        try:
            previous_len = len(load_worker_thread(self.state.run_dir, worker_id))
            return self._run(
                item,
                worker_id,
                messages=list(messages),
                wave=wave,
                previous_len=previous_len,
            )
        except Exception as exc:
            _raise_if_unreachable(
                exc,
                run_dir=self.state.run_dir,
                record=_abort_on_worker_unreachable(self.config),
            )
            return error_outcome(
                self.state,
                item,
                worker_id=worker_id,
                wave=wave,
                error=str(exc).strip() or exc.__class__.__name__,
                already_logged=worker_is_terminal(self.state.run_dir, worker_id),
            )

    def run_wave(self, items: Sequence[Any], *, wave: int) -> list[WorkerOutcome]:
        """Run one wave concurrently. A worker failure becomes an error result."""
        jobs = [item for item in items if str(item or "").strip()]
        if not jobs:
            return []
        self.prefix_messages()
        from reasoning.turn_loop import reasoning_parallel_workers

        pool = WorkerPool.attached(self.config)
        if pool is not None:
            raw = _run_wave_on_pool(self, pool, jobs, wave)
        else:
            cap = reasoning_parallel_workers(self.config)

            async def _one(item: Any) -> WorkerOutcome:
                return await asyncio.to_thread(
                    self.start,
                    item,
                    wave=wave,
                    llm=_model_for(self.llm, item),
                )

            async def _gather() -> list[WorkerOutcome | BaseException]:
                if cap is None:
                    tasks = [_one(item) for item in jobs]
                    return list(await asyncio.gather(*tasks, return_exceptions=True))
                sem = asyncio.Semaphore(cap)

                async def _limited(item: Any) -> WorkerOutcome:
                    async with sem:
                        return await _one(item)

                tasks = [_limited(item) for item in jobs]
                return list(await asyncio.gather(*tasks, return_exceptions=True))

            raw = _run_coro(_gather())
        abort = _abort_on_worker_unreachable(self.config)
        results: list[WorkerOutcome] = []
        unreachable: BaseException | None = None
        for item, value in zip(jobs, raw):
            worker_id = worker_id_of(self.kind, item)
            if isinstance(value, WorkerOutcome):
                _ensure_outcome_recorded(self.state.run_dir, worker_id, value)
                results.append(value)
                continue
            if isinstance(value, BaseException):
                kind, message = end_kind_for_exc(value)
                mark_worker_ended(
                    self.state.run_dir, worker_id, kind, {"error": message}
                )
                if abort and _is_unreachable(value):
                    unreachable = value
                results.append(
                    error_outcome(
                        self.state,
                        item,
                        worker_id=worker_id,
                        wave=wave,
                        error=message,
                        already_logged=True,
                    )
                )
                continue
            results.append(
                error_outcome(
                    self.state,
                    item,
                    worker_id=worker_id,
                    wave=wave,
                    error=str(value) or value.__class__.__name__,
                )
            )
        if unreachable is not None:
            _record_and_raise_unreachable(self.state.run_dir, unreachable)
        return results

    def run_waves(
        self,
        items: Sequence[Any],
        order: Sequence[Sequence[Any]] | None = None,
    ) -> list[WorkerOutcome]:
        """Run ``order`` waves (or one wave of ``items``). Updates ``prior_results``."""
        groups = [list(group) for group in order] if order is not None else [list(items)]
        outcomes: list[WorkerOutcome] = []
        for wave_index, group in enumerate(groups):
            wave_results = self.run_wave(group, wave=wave_index)
            for result in wave_results:
                self.prior_results[str(result.diagnosis)] = result
            outcomes.extend(wave_results)
        return outcomes

    def start_with_llm(self, item: Any, *, wave: int | None = None, llm: Any) -> WorkerOutcome:
        sibling = LeadWorker(
            self.state,
            self.kind,
            llm,
            self.model_name,
            agent_name=self.agent_name,
            graph=self.graph,
            recording_id=self.recording_id,
            graph_label=self.graph_label,
            slot_range=self.slot_range,
            operator_goal=self.operator_goal,
            config=self.config,
            prior_results=self.prior_results,
        )
        sibling._prefix = self._prefix
        return sibling.start(item, wave=wave)

    def _run(self, item: Any, worker_id: str, **kwargs: Any) -> WorkerOutcome:
        if getattr(self.kind, "name", None) != "tree":
            return self._run_worker(item, worker_id, **kwargs)
        from ecgpipeline import step_records

        with step_records.timed("tree_worker", parent="reasoning"):
            return self._run_worker(item, worker_id, **kwargs)

    def _run_worker(
        self,
        item: Any,
        worker_id: str,
        *,
        messages: Sequence[Any] | None,
        wave: int | None,
        previous_len: int,
        first_message: HumanMessage | None = None,
    ) -> WorkerOutcome:
        started = False
        timeout_s = worker_wall_clock_timeout_s(self.config)
        wall_at = time.monotonic() + timeout_s if timeout_s is not None else None
        try:
            holder: dict[str, Any] = {}
            tools = self._tools(holder, item)
            prefix = self.prefix_messages()
            if messages is None:
                own = (
                    _redact_message(first_message, self.state)
                    if first_message is not None
                    else self._own_message(item)
                )
                thread: list[Any] = list(prefix[1:]) + ([own] if own is not None else [])
                started_payload = {"diagnosis": str(item)}
                kind_started = _kind_started_payload(self.kind)
                if kind_started is not None:
                    started_payload = dict(
                        kind_started(
                            item, worker_id=worker_id, wave=wave, worker=self
                        )
                    )
                _record_event(self.state.run_dir, worker_id, "started", started_payload)
                started = True
                previous_len = 0
            else:
                thread = list(messages)
                started = True

            system = prefix[0] if prefix else SystemMessage(
                content="", id=_kind_system_id(self.kind)
            )
            agent = create_agent(self.llm, tools, system_prompt=system)
            incoming = list(thread)
            with bound_agent(
                self.state.run_dir,
                agent_id=worker_id,
                parent_id=self.agent_name,
                role=_kind_bound_role(self.kind),
                worker_kind=_kind_worker_kind(self.kind),
            ), bound_wall_deadline(wall_at, timeout_s):
                if prompt_cache_isolated(self.llm):
                    enable_worker_tail_cache(assemble_cache_markers, prefix=prefix)

                thread = stream_worker_messages(
                    agent,
                    incoming,
                    run_path=self.state.run_dir,
                    skip_system=True,
                    raise_if_stopped=raise_if_stopped,
                    raise_if_checkpoint_stop=raise_if_checkpoint_stop,
                    raise_if_budget=_limits_check(
                        self.state.run_dir,
                        worker_id,
                        self.config,
                    ),
                )
            _persist_conversation(self.state.run_dir, worker_id, thread, previous_len=previous_len)
            _record_usage_from_messages(
                self.state.run_dir,
                worker_id,
                thread[max(0, previous_len) :],
                model_name=self.model_name,
                kind=self.kind,
            )
            outcome = None
            parse_outcome = _kind_parse_outcome(self.kind)
            if parse_outcome is not None:
                outcome = parse_outcome(
                    holder,
                    item=item,
                    worker_id=worker_id,
                    wave=wave,
                    worker=self,
                )
            elif holder.get("kind") == "result":
                outcome = WorkerOutcome(
                    diagnosis=str(item),
                    worker_id=worker_id,
                    wave=wave,
                    status=STATUS_FINISHED,
                    argument=json.dumps(dict(holder.get("payload") or {}), ensure_ascii=False),
                )
            if outcome is not None:
                _ensure_outcome_recorded(self.state.run_dir, worker_id, outcome)
                return outcome
            return error_outcome(
                self.state,
                item,
                worker_id=worker_id,
                wave=wave,
                error=_kind_no_result_error(self.kind),
            )
        except BaseException as exc:
            if isinstance(exc, Exception) and timeout_s is not None and is_wall_clock_error(exc):
                # The hooked client aborted the in-flight call at the tree's wall-clock limit.
                exc = WorkerTimedOut(f"wall-clock timeout ({timeout_s:g}s)")
            if isinstance(exc, Exception) and _worker_deadline_exhausted(exc):
                return self._deadline_outcome(item, worker_id=worker_id, wave=wave, started=started)
            kind, message = end_kind_for_exc(exc)
            if started:
                mark_worker_ended(
                    self.state.run_dir, worker_id, kind, {"error": message}
                )
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            _raise_if_unreachable(
                exc,
                run_dir=self.state.run_dir,
                record=_abort_on_worker_unreachable(self.config),
            )
            if isinstance(exc, Exception):
                return error_outcome(
                    self.state,
                    item,
                    worker_id=worker_id,
                    wave=wave,
                    error=message,
                    already_logged=True,
                )
            raise
        finally:
            if started and not worker_is_terminal(self.state.run_dir, worker_id):
                mark_worker_ended(
                    self.state.run_dir,
                    worker_id,
                    "error",
                    {"error": "worker ended without a status"},
                )

    def _deadline_outcome(self, item: Any, *, worker_id: str, wave: int | None, started: bool) -> WorkerOutcome:
        """The model call hit the hard deadline twice: the tree ends undetermined, with the reason."""
        reason = WORKER_DEADLINE_REASON
        outcome = WorkerOutcome(
            diagnosis=str(item),
            worker_id=worker_id,
            wave=wave,
            status=STATUS_FINISHED,
            verdict="undetermined",
            reasoning=reason,
            argument=reason,
        )
        if started:
            _ensure_outcome_recorded(self.state.run_dir, worker_id, outcome)
        return outcome

    def _tools(self, holder: dict[str, Any], item: Any) -> list[Any]:
        make_tools, bind_result_tools = _kind_tools(self.kind)
        tools = list(make_tools(self.state, holder, item=item, worker=self) or ())
        if bind_result_tools is not None:
            tools.extend(
                bind_result_tools(self.state, holder, item=item, worker=self) or ()
            )
        return wrap_tools_redact_identity(
            tools, lambda: self.state.read().payload(CASE_STORE)
        )

    def _own_message(self, item: Any) -> HumanMessage | None:
        own_message = _kind_own_message(self.kind)
        if own_message is None:
            message = HumanMessage(content=str(item))
        else:
            message = own_message(self.state, item, worker=self)
        if message is None:
            return None
        return _redact_message(message, self.state)

    def _default_prefix(self) -> list[BaseMessage]:
        system = SystemMessage(
            content=self.kind.system_prompt_text(self.agent_name),
            id=_kind_system_id(self.kind),
        )
        if not _kind_include_shared_case(self.kind):
            return [system]
        return [
            system,
            HumanMessage(
                content=build_shared_case_message(
                    self.state,
                    recording_id=self.recording_id,
                    graph_label=self.graph_label,
                    slot_range=self.slot_range,
                    operator_goal=self.operator_goal,
                    agent_name=self.agent_name,
                ),
                id=WORKER_CASE_ID,
            ),
        ]


def build_shared_case_message(
    state: ReasoningRunState,
    *,
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    agent_name: str = "V8",
) -> str:
    """Recording/patient summary the lead already gets, identical across workers."""
    agent_path = package_dir(agent_name)
    case = state.read().payload(CASE_STORE)
    rec = model_visible_recording_id(case, recording_id) or "recording"
    graph_text = model_visible_graph_label(case, graph_label) or repo_relative(agent_path)
    human = fill_human_task(
        load_prompt(agent_path, "human_prompt"),
        recording_id=rec,
        graph=graph_text,
        slot_range=slot_range or "all",
        operator_goal=operator_goal,
    )
    facts = render_case_facts(case, load_overrides(state))
    return redact_model_text(f"{human}\n\n{facts}".strip(), case)


WORKER_DEADLINE_REASON = (
    f"Model call exceeded the hard {WORKER_CALL_DEADLINE_S:g} s deadline twice; the tree is undetermined "
    "(no decision was made, not a finding of absence)"
)


def _worker_deadline_exhausted(exc: BaseException) -> bool:
    from ecgpipeline.paid_attempt import is_deadline_error

    return is_deadline_error(exc)


def _abort_on_worker_unreachable(config: Mapping[str, Any] | None) -> bool:
    from reasoning.turn_loop import config_flag

    if WorkerErrorPolicy.enabled(config):
        return True
    return config_flag(config, "abort_on_worker_unreachable")


def _is_unreachable(exc: Any) -> bool:
    from ecgpipeline.llm_settings import ModelUnreachable

    return isinstance(exc, ModelUnreachable)


def _record_and_raise_unreachable(run_dir: Path, exc: BaseException) -> None:
    WorkerErrorPolicy().abort(run_dir, exc)


def _raise_if_unreachable(
    exc: BaseException,
    *,
    run_dir: Path | None = None,
    record: bool = False,
) -> None:
    """Always re-raise ``ModelUnreachable`` from a single worker start/resume.

    V5 already re-raised here. ``record`` writes the run notice used when a
    worker abort should fail the whole reasoning run (V6).
    """
    if not _is_unreachable(exc):
        return
    if record and run_dir is not None:
        _record_and_raise_unreachable(run_dir, exc)
    raise exc


def _reraise_unreachable(exc: BaseException, *, run_dir: Path | None = None, enabled: bool = False) -> None:
    """Re-raise ``ModelUnreachable`` only when the package asked to abort the run.

    Fan-out (``run_wave``, ``worker_status``) uses this so V5 still turns the
    exception into an error outcome / start_error.
    """
    if not enabled or not _is_unreachable(exc):
        return
    if run_dir is not None:
        _record_and_raise_unreachable(run_dir, exc)
    raise exc


def error_outcome(
    state: ReasoningRunState,
    item: Any,
    *,
    worker_id: str,
    wave: int | None = None,
    error: str,
    already_logged: bool = False,
) -> WorkerOutcome:
    if not already_logged:
        mark_worker_ended(state.run_dir, worker_id, "error", {"error": error})
    return WorkerOutcome(
        diagnosis=str(item),
        worker_id=worker_id,
        wave=wave,
        status=STATUS_ERROR,
        error=error,
    )


def _ensure_outcome_recorded(run_dir: Path, worker_id: str, outcome: WorkerOutcome) -> None:
    if worker_is_terminal(run_dir, worker_id):
        return
    payload: dict[str, Any] = {}
    if outcome.error:
        payload["error"] = outcome.error
    if outcome.verdict:
        payload["verdict"] = outcome.verdict
    if outcome.question:
        payload["question"] = outcome.question
    if outcome.depends_on:
        payload["depends_on"] = outcome.depends_on
    mark_worker_ended(run_dir, worker_id, event_kind_for_status(outcome.status), payload)


def _limits_check(
    run_dir: Path,
    worker_id: str,
    config: Mapping[str, Any] | None,
) -> Callable[[Path | None], None]:
    timeout_s = worker_wall_clock_timeout_s(config)
    deadline = time.monotonic() + timeout_s if timeout_s is not None else None
    flag = cancel_flag(run_dir, worker_id)

    def _check(_path: Path | None) -> None:
        from run_records.spend_gate import raise_if_spend_gate

        raise_if_spend_gate()
        if flag.is_set():
            raise WorkerCancelled("worker cancelled")
        if deadline is not None and time.monotonic() >= deadline:
            raise WorkerTimedOut(f"wall-clock timeout ({timeout_s:g}s)")

    return _check


def _run_wave_on_pool(
    worker: LeadWorker,
    pool: WorkerPool,
    jobs: Sequence[Any],
    wave: int,
) -> list[WorkerOutcome | BaseException]:
    """Submit the wave in item order; a waiting lead never holds a pool slot."""
    futures = []
    for item in jobs:
        future = pool.submit(
            worker.start, item, wave=wave, llm=_model_for(worker.llm, item)
        )
        register_worker_future(
            worker.state.run_dir, worker_id_of(worker.kind, item), future
        )
        futures.append(future)
    raw: list[WorkerOutcome | BaseException] = []
    for fut in futures:
        try:
            raw.append(fut.result())
        except BaseException as exc:
            raw.append(exc)
    return raw


def _model_for(llm: Any, item: Any) -> Any:
    if callable(llm) and not hasattr(llm, "_generate"):
        return llm(item)
    return llm


def _run_coro(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    ctx = contextvars.copy_context()
    result: dict[str, Any] = {}

    def _runner() -> None:
        try:
            result["value"] = ctx.run(asyncio.run, coro)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=_runner)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _record_event(run_dir: Path, worker_id: str, kind: str, payload: dict[str, Any]) -> None:
    with _LOG_LOCK:
        record_worker_event(run_dir, worker_id, kind, payload)


def _persist_conversation(
    run_dir: Path,
    worker_id: str,
    messages: Sequence[Any],
    *,
    previous_len: int,
) -> None:
    save_worker_thread(run_dir, worker_id, messages)
    fresh = [
        message
        for message in list(messages)[max(0, previous_len) :]
        if isinstance(message, BaseMessage)
    ]
    if fresh:
        with _LOG_LOCK:
            append_worker_messages(run_dir, worker_id, fresh)


def _record_usage_from_messages(
    run_dir: Path,
    worker_id: str,
    messages: Sequence[Any],
    *,
    model_name: str,
    kind: WorkerKind | WorkerSpec | None = None,
) -> None:
    """Update ``workers/index.json`` and the transcript turn event for the worker's new AI messages.

    Never writes a ledger row or a ``model_call``: the per-call writer (the paid gate, or the
    ``RunCostCallback`` where no gate is installed) books each call once, at call end.
    """
    for message in messages:
        if str(getattr(message, "type", "") or "") != "ai":
            continue
        usage = _usage_from_ai_message(message, model_name=model_name, kind=kind)
        with _LOG_LOCK:
            accumulate_worker_usage_index(run_dir, worker_id, usage)
            record_worker_event(
                run_dir,
                worker_id,
                "turn",
                {"context_tokens": usage.get("prompt_tokens")},
            )


def _usage_from_ai_message(
    message: Any,
    *,
    model_name: str,
    kind: WorkerKind | WorkerSpec | None = None,
) -> dict[str, Any]:
    usage_meta = getattr(message, "usage_metadata", None) or {}
    resp = dict(getattr(message, "response_metadata", None) or {})
    token_usage = dict(resp.get("token_usage") or resp.get("usage") or {})
    prompt = int(
        usage_meta.get("input_tokens")
        or token_usage.get("prompt_tokens")
        or token_usage.get("prompt")
        or 0
    )
    completion = int(
        usage_meta.get("output_tokens")
        or token_usage.get("completion_tokens")
        or token_usage.get("completion")
        or 0
    )
    cached = int(
        usage_meta.get("input_token_details", {}).get("cache_read")
        if isinstance(usage_meta.get("input_token_details"), dict)
        else 0
    )
    cached = int(token_usage.get("cached_tokens") or token_usage.get("cached") or cached or 0)
    from ecgpipeline.llm_cost import as_float

    cost = as_float(token_usage.get("cost"))
    if cost is None:
        cost = as_float(token_usage.get("usd"))
    if cost is None:
        cost = as_float(usage_meta.get("cost") or usage_meta.get("total_cost"))
    usage = {
        "model": model_name or "unknown",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
    }
    if isinstance(kind, WorkerSpec):
        usage["worker_kind"] = kind.name
    else:
        usage["role"] = "worker"
    if cost is not None:
        usage["cost"] = cost
    return usage


def _wave_from_index(run_dir: Path, worker_id: str) -> int | None:
    index = load_worker_index(run_dir)
    for row in index.get("workers") or []:
        if isinstance(row, dict) and str(row.get("id") or "") == worker_id:
            wave = row.get("wave")
            try:
                return int(wave) if wave is not None else None
            except (TypeError, ValueError):
                return None
    return None


def _copy_message(message: BaseMessage) -> BaseMessage:
    copier = getattr(message, "model_copy", None)
    if callable(copier):
        return copier()
    return message


def _redact_message(message: BaseMessage, state: ReasoningRunState) -> BaseMessage:
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        return message
    case = state.read().payload(CASE_STORE)
    redacted = redact_model_text(content, case)
    if redacted == content:
        return message
    copier = getattr(message, "model_copy", None)
    if callable(copier):
        return copier(update={"content": redacted})
    return message


def _kind_tools(kind: WorkerKind | WorkerSpec) -> tuple[MakeTools, MakeTools | None]:
    if isinstance(kind, WorkerSpec):
        return kind.tools.make_tools, kind.tools.bind_result_tools
    return kind.make_tools, kind.bind_result_tools


def _kind_own_message(kind: WorkerKind | WorkerSpec) -> OwnMessage | None:
    if isinstance(kind, WorkerSpec):
        return kind.task_message.own_message
    return kind.own_message


def _kind_build_prefix(kind: WorkerKind | WorkerSpec) -> PrefixBuilder | None:
    if isinstance(kind, WorkerSpec):
        return kind.task_message.build_prefix
    return kind.build_prefix


def _kind_parse_outcome(kind: WorkerKind | WorkerSpec) -> OutcomeParser | None:
    if isinstance(kind, WorkerSpec):
        return kind.output.parse_outcome
    return kind.parse_outcome


def _kind_started_payload(kind: WorkerKind | WorkerSpec) -> StartedPayload | None:
    if isinstance(kind, WorkerSpec):
        return kind.task_message.started_payload
    return kind.started_payload


def _kind_worker_kind(kind: WorkerKind | WorkerSpec) -> str | None:
    if isinstance(kind, WorkerSpec):
        return kind.name
    return None


def _kind_bound_role(kind: WorkerKind | WorkerSpec) -> str | None:
    if isinstance(kind, WorkerSpec):
        return None
    return kind.role


def _kind_before_resume(kind: WorkerKind | WorkerSpec):
    return kind.before_resume


def _kind_after_resume(kind: WorkerKind | WorkerSpec):
    return kind.after_resume


def _kind_system_id(kind: WorkerKind | WorkerSpec) -> str:
    if isinstance(kind, WorkerSpec):
        return kind.prompt.system_id
    return kind.system_id


def _kind_include_shared_case(kind: WorkerKind | WorkerSpec) -> bool:
    return kind.include_shared_case


def _kind_restore_wave(kind: WorkerKind | WorkerSpec) -> bool:
    if isinstance(kind, WorkerSpec):
        return False
    return kind.restore_wave


def _kind_normalize_resume_message(kind: WorkerKind | WorkerSpec, message: Any) -> str:
    if isinstance(kind, WorkerSpec):
        return str(message or "")
    return kind.normalize_resume_message(message)


def _kind_resume_event_payload(
    kind: WorkerKind | WorkerSpec,
    target: Any,
    worker_id: str,
    *,
    worker: LeadWorker,
) -> Mapping[str, Any]:
    if isinstance(kind, WorkerSpec):
        return {"diagnosis": str(target)}
    if kind.resume_event_payload is not None:
        return kind.resume_event_payload(target, worker_id, worker=worker)
    return {"diagnosis": str(target)}


def _kind_no_result_error(kind: WorkerKind | WorkerSpec) -> str:
    if isinstance(kind, WorkerSpec):
        return kind.no_result_error()
    return kind.no_result_error


__all__ = [
    "STATUS_ERROR",
    "STATUS_FINISHED",
    "STATUS_SUSPENDED",
    "THREAD_FILENAME",
    "WORKER_CASE_ID",
    "LeadWorker",
    "WorkerKind",
    "WorkerOutcome",
    "build_shared_case_message",
    "error_outcome",
    "load_worker_thread",
    "save_worker_thread",
    "thread_path",
]
