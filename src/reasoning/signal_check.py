"""Phase 0 signal-check worker: inspect the tracing, fix fiducials, rerun math."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import networkx as nx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool

from reasoning.report_model import STANDARD_LEADS
from reasoning.case_reads import case_reads, split_feature_id, window_ordinals
from reasoning.errors import tool_error
from reasoning.long_signal import make_long_signal_tools
from reasoning import effective_beats
from reasoning.preclose import apply_preclose
from reasoning.refs import canonicalize_lead, compact_ordinals, expand_beat_spec
from reasoning.report_measurements import median_of
from reasoning.rerun import (
    RerunWindow,
    diff_math_nodes,
    load_rerun_window,
    local_sample_to_window,
    math_snapshot,
    rerun_math,
    resolve_feature_node,
    window_sample_to_local,
)
from reasoning.run_overrides import (
    BY_SIGNAL_CHECK,
    KIND_BEAT_ARTIFACT,
    KIND_FEATURE,
    KIND_FIDUCIAL,
    SIGNAL_CHECK_WORKER_ID,
    allowed_fiducials,
    append_entry,
    canonical_fiducial,
    ensure_entry_ids,
    has_edits,
    load_overrides,
    mark_finished,
    reason_error,
    reason_tool_error,
    record_override_effect,
    save_overrides,
)
from reasoning.run_state import CASE_STORE, ReasoningRunState
from reasoning.signal_flags import flags_message, reconcile_flags, run_checks
from reasoning.lead_worker import (
    STATUS_FINISHED,
    LeadWorker,
    WorkerKind,
    WorkerOutcome,
    _record_event,
)
from reasoning.worker_spec import (
    WorkerOutput,
    WorkerPrompt,
    WorkerSpec,
    WorkerTaskMessage,
    WorkerTools,
    worker_id_of,
)

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)
SIGNAL_CHECK_SYSTEM_ID = "reasoning-signal-check-system"
SIGNAL_CHECK_FLAGS_ID = "reasoning-signal-check-flags"
AGENT_REASON_FLAGS = "flags"
AGENT_REASON_LEAD = "lead_request"
AGENT_REASON_KEY = "signal_check_agent_reason"
IDLE_SIGNAL_CHECK_SUMMARY = "No suspicious features."


class IdleSignalCheckModel(BaseChatModel):
    """Finish phase 0 with no edits. Separate from the lead's scripted fake."""

    cursor: int = 0
    summary: str = IDLE_SIGNAL_CHECK_SUMMARY

    @property
    def _llm_type(self) -> str:
        return "idle-signal-check"

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        token_usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}
        if self.cursor == 0:
            self.cursor += 1
            message: Any = AIMessage(
                content="Features look consistent across leads.",
                tool_calls=[
                    {
                        "name": "finish_signal_check",
                        "args": {"summary": self.summary},
                        "id": "sc-finish",
                        "type": "tool_call",
                    }
                ],
                response_metadata={"token_usage": token_usage},
            )
        else:
            self.cursor += 1
            message = AIMessage(
                content="Signal check finished.",
                response_metadata={"token_usage": token_usage},
            )
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )

    def bind_tools(self, tools: Sequence[BaseTool | dict], **kwargs: Any) -> "IdleSignalCheckModel":
        del tools, kwargs
        return self

    def with_config(self, config: dict | None = None, **kwargs: Any) -> "IdleSignalCheckModel":
        del config, kwargs
        return self


def neighbouring_leads(lead: str) -> list[str]:
    """Leads adjacent in the standard 12-lead order."""
    name = canonicalize_lead(lead)
    order = list(STANDARD_LEADS)
    if name not in order:
        return []
    index = order.index(name)
    out: list[str] = []
    if index > 0:
        out.append(order[index - 1])
    if index + 1 < len(order):
        out.append(order[index + 1])
    return out


def signal_check_kind_for(agent_name: str = "V8") -> WorkerKind | WorkerSpec:
    del agent_name
    return SIGNAL_CHECK_SPEC


def build_signal_check_prompt(agent_name: str = "V8") -> str:
    return signal_check_kind_for(agent_name).system_prompt_text(agent_name)


def make_signal_check_tools(state: ReasoningRunState, holder: dict[str, Any]) -> list[Any]:
    window = load_rerun_window(state)

    @tool("move_fiducial")
    def move_fiducial(lead: str, beat: int, fiducial: str, sample: int, reason: str) -> str:
        """Move one fiducial on one beat to a window sample index.

        Example: {"lead": "V2", "beat": 4, "fiducial": "R_peaks", "sample": 1243, "reason": "R peak sits on the S trough; the positive peak is 18 samples later."}
        """
        return _move_fiducial(state, window, lead, beat, fiducial, sample, reason)

    @tool("set_feature_value")
    def set_feature_value(feature: str, lead: str, beats: str, value: float, reason: str) -> str:
        """Override a feature the signal path cannot fix. Prefer move_fiducial when a fiducial is wrong.

        Example: {"feature": "st_deviation_j_point", "lead": "V3", "beats": "all", "value": 1.0, "reason": "100 mm is a baseline artefact; neighbouring leads read about 1 mm."}
        """
        return _set_feature_value(state, window, feature, lead, beats, value, reason)

    @tool("flag_beat_artifact")
    def flag_beat_artifact(beat: int, r_peak_sample: int, reason: str) -> str:
        """Flag one beat as artifact when the delineation put a beat where there is no QRS.

        The beat leaves the beat list for measurements, rules and the report; the
        remaining beats are renumbered from 0 and the result returns the new
        peak_to_ordinal, so re-read it before naming another beat. Name the beat by
        its current ordinal and its R-peak window sample. Phase 0 only. Prefer
        move_fiducial when the beat is real and a label is misplaced.

        Example: {"beat": 1, "r_peak_sample": 1050, "reason": "No QRS at sample 1050; the gradient is flat, and the real R is near 1240."}
        """
        return _flag_beat_artifact(state, beat, r_peak_sample, reason)

    @tool("finish_signal_check")
    def finish_signal_check(summary: str) -> str:
        """End the signal check. summary is the note for the lead and the report.

        Example: {"summary": "Moved V2 R peak on beat 4 onto the positive peak; ST in V3 was a baseline artefact and is now 1 mm."}
        """
        return _finish_signal_check(state, holder, summary)

    return list(make_long_signal_tools(state, graph=window.graph if window is not None else None)) + [
        move_fiducial,
        set_feature_value,
        flag_beat_artifact,
        finish_signal_check,
    ]


def run_signal_check_worker(
    state: ReasoningRunState,
    *,
    llm: Any,
    model_name: str = "",
    agent_name: str = "V8",
    graph: nx.DiGraph | None = None,
) -> WorkerOutcome:
    """One signal-check worker. Never raises to the caller."""
    worker = LeadWorker(
        state,
        signal_check_kind_for(agent_name),
        llm,
        model_name,
        agent_name=agent_name,
        graph=graph,
        config={AGENT_REASON_KEY: AGENT_REASON_FLAGS},
    )
    return worker.start(SIGNAL_CHECK_WORKER_ID)


def resume_signal_check_worker(
    state: ReasoningRunState,
    concern: str,
    *,
    llm: Any,
    model_name: str = "",
    agent_name: str = "V8",
    graph: nx.DiGraph | None = None,
) -> WorkerOutcome:
    """Continue the persisted phase 0 thread with an input concern."""
    worker = LeadWorker(
        state,
        signal_check_kind_for(agent_name),
        llm,
        model_name,
        agent_name=agent_name,
        graph=graph,
    )
    return worker.resume(
        worker_id_of(worker.kind, SIGNAL_CHECK_WORKER_ID),
        concern,
        item=SIGNAL_CHECK_WORKER_ID,
    )


def start_signal_check_with_concern(
    state: ReasoningRunState,
    concern: str,
    *,
    llm: Any,
    model_name: str = "",
    agent_name: str = "V8",
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> WorkerOutcome:
    """The lead's call with no thread: start the agent on the flags (maybe none) plus the concern."""
    settings = dict(config or {})
    settings[AGENT_REASON_KEY] = AGENT_REASON_LEAD
    worker = LeadWorker(
        state,
        signal_check_kind_for(agent_name),
        llm,
        model_name,
        agent_name=agent_name,
        graph=graph,
        config=settings,
    )
    case = state.read().payload(CASE_STORE)
    flags = list(load_overrides(state).get("flags") or [])
    message = HumanMessage(
        content=flags_message(case, flags, concern=concern),
        id=SIGNAL_CHECK_FLAGS_ID,
    )
    _note_lead_request(state, flags)
    return worker.start_with_message(SIGNAL_CHECK_WORKER_ID, message)


def _note_lead_request(state: ReasoningRunState, flags: Sequence[Mapping[str, Any]]) -> None:
    from ecgpipeline import step_records

    payload = load_overrides(state)
    payload["agent_called"] = True
    save_overrides(state, payload, label="signal_flags_lead_request")
    step_records.write_record(
        state.run_dir,
        "signal_flags",
        "agent_called",
        agent_reason=AGENT_REASON_LEAD,
        n_flags=len(flags),
    )


def _sc_before_resume(item, worker_id, *, worker, **_):
    del item, worker_id
    from reasoning.freeze import mark_signal_check_pending

    mark_signal_check_pending(worker.state, True)
    return {
        "math": math_snapshot(worker.state.read().payload(CASE_STORE)),
        "overrides_n": len(load_overrides(worker.state).get("entries") or []),
    }


def _sc_after_resume(outcome, *, worker, before, **_):
    from reasoning.freeze import (
        mark_signal_check_pending,
        mark_tree_reeval,
        maybe_auto_freeze,
        reeval_pending,
    )
    from reasoning.lead_corrections import _affected_trees
    from reasoning.tree_overrides import reevaluate_stale_facts

    if outcome.status != STATUS_FINISHED:
        return {
            "status": outcome.status,
            "error": str(outcome.error or "signal check did not finish").strip(),
            "pending": reeval_pending(worker.state),
        }
    before_n = int((before or {}).get("overrides_n") or 0)
    before_math = (before or {}).get("math") or {}
    overrides = load_overrides(worker.state)
    new_entries = list(overrides.get("entries") or [])[before_n:]
    edited = any(
        str(item.get("kind") or "") in {KIND_FIDUCIAL, KIND_FEATURE, KIND_BEAT_ARTIFACT}
        for item in new_entries
        if isinstance(item, Mapping)
    )
    reran = False
    changed: list[dict[str, Any]] = []
    qualifier_changed: list[dict[str, Any]] = []
    graph = worker.graph
    if edited:
        old_count = _beat_count(worker.state.read().payload(CASE_STORE))
        result = rerun_math(worker.state, load_overrides(worker.state), graph=graph)
        reran = bool(result.reran)
        after_math = math_snapshot(worker.state.read().payload(CASE_STORE))
        changed = diff_math_nodes(before_math, after_math)
        fresh = load_overrides(worker.state)
        new_applied = list(fresh.get("entries") or [])[before_n:]
        record_override_effect(
            worker.state,
            [str(item.get("id") or "") for item in new_applied if isinstance(item, Mapping)],
            changed,
            label="lead_correction_effect",
            graph=graph,
            beat_artifacts=_artifact_effects(new_applied, old_count, _beat_count(worker.state.read().payload(CASE_STORE))),
        )
        changed_nodes = [str(item.get("node") or "") for item in changed if item.get("node")]
        stale = reevaluate_stale_facts(
            worker.state,
            graph,
            changed_nodes,
            actor_dx=SIGNAL_CHECK_WORKER_ID,
            llm=worker.llm,
            model_name=worker.model_name,
            agent_name=worker.agent_name,
        )
        qualifier_changed = list(stale.get("qualifier_changed") or [])
    flags = _recheck(worker.state)
    affected = _affected_trees(worker.state, graph, changed, qualifier_changed)
    if affected:
        mark_tree_reeval(worker.state, affected)
    else:
        mark_signal_check_pending(worker.state, False)
    maybe_auto_freeze(worker.state)
    return {
        "status": outcome.status,
        "summary": outcome.argument or "",
        "reran": reran,
        "changed": changed,
        "qualifier_changed": qualifier_changed,
        "flags": [_flag_status(flag) for flag in flags],
        "pending": reeval_pending(worker.state),
    }


def run_signal_check_phase(
    state: ReasoningRunState,
    *,
    llm: Any,
    model_name: str = "",
    agent_name: str = "V8",
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Code checks first. The agent runs only when code flagged something.

    With edits, rerun the math once and pre-close. Then the checks run again and
    each earlier flag is marked resolved or still open.
    """
    current = load_overrides(state)
    if current.get("finished"):
        return current
    from ecgpipeline import step_records

    with step_records.code_step(state.run_dir, "signal_flags") as step:
        with step_records.timed("signal_flags", parent="reasoning"):
            flags, n_checks = run_checks(state)
            payload = load_overrides(state)
            payload["flags"] = flags
            payload["checks"] = {"run": n_checks, "flagged": len(flags)}
            payload["agent_called"] = bool(flags)
            save_overrides(state, payload, label="signal_flags")
        step["n_checks"] = n_checks
        step["n_flags"] = len(flags)
        step["flag_ids"] = [str(flag.get("id")) for flag in flags]
        step["agent_called"] = bool(flags)
        step["agent_reason"] = AGENT_REASON_FLAGS if flags else None
        if not flags:
            mark_finished(
                state,
                f"Code checks found no flags ({n_checks} checks). Signal check remains callable with ask_worker.",
            )
            return load_overrides(state)
        with step_records.timed("signal_check_agent", parent="reasoning"):
            run_signal_check_worker(
                state,
                llm=llm,
                model_name=model_name,
                agent_name=agent_name,
                graph=graph,
            )
        payload = load_overrides(state)
        if not payload.get("finished"):
            payload = mark_finished(state, str(payload.get("summary") or ""))
        edited = has_edits(payload)
        if edited:
            payload["entries"] = ensure_entry_ids(payload.get("entries") or [])
            save_overrides(state, payload, label="signal_check_ids")
            before = math_snapshot(state.read().payload(CASE_STORE))
            old_count = _beat_count(state.read().payload(CASE_STORE))
            result = rerun_math(state, payload, graph=graph)
            after = math_snapshot(state.read().payload(CASE_STORE))
            record_override_effect(
                state,
                [str(item.get("id") or "") for item in payload.get("entries") or []],
                diff_math_nodes(before, after),
                label="signal_check_effect",
                graph=graph,
                beat_artifacts=_artifact_effects(
                    payload.get("entries") or [], old_count, _beat_count(state.read().payload(CASE_STORE))
                ),
            )
            if result.reran:
                apply_preclose(
                    state,
                    graph=result.graph,
                    visualization=result.visualization,
                    config=config,
                    case=result.case,
                )
        reconciled = _recheck(state)
        step["flags"] = [_flag_status(flag) for flag in reconciled]
        step["new_flag_ids"] = [str(flag.get("id")) for flag in reconciled if "resolved" not in flag]
    return load_overrides(state)


def _flag_status(flag: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"id": str(flag.get("id"))}
    if "resolved" in flag:
        row["resolved"] = bool(flag["resolved"])
    return row


def _recheck(state: ReasoningRunState) -> list[dict[str, Any]]:
    """Run the checks again after a rerun and store each earlier flag as resolved or open."""
    payload = load_overrides(state)
    after, n_checks = run_checks(state)
    flags = reconcile_flags(payload.get("flags") or [], after)
    payload["flags"] = flags
    payload["checks"] = {
        "run": n_checks,
        "flagged": sum(1 for flag in flags if not flag.get("resolved")),
    }
    save_overrides(state, payload, label="signal_flags_recheck")
    return flags


def _beat_count(case: Mapping[str, Any]) -> int:
    index = case.get("beat_index") if isinstance(case.get("beat_index"), Mapping) else {}
    return int(index.get("count") or 0)


def _artifact_effects(
    entries: Sequence[Any],
    old_count: int,
    new_count: int,
) -> list[dict[str, Any]]:
    """Per flagged beat: the peak sample, its old ordinal, and the beat count before and after the rerun."""
    out: list[dict[str, Any]] = []
    for item in entries:
        if isinstance(item, Mapping) and str(item.get("kind") or "") == KIND_BEAT_ARTIFACT:
            out.append(
                {
                    "r_peak_sample": item.get("r_peak_sample"),
                    "old_ordinal": item.get("beat"),
                    "old_count": old_count,
                    "new_count": new_count,
                    "entry_id": item.get("id"),
                }
            )
    return out


def _move_fiducial(
    state: ReasoningRunState,
    window: RerunWindow | None,
    lead: Any,
    beat: Any,
    fiducial: Any,
    sample: Any,
    reason: Any,
) -> str:
    try:
        if window is None:
            return tool_error("lead", "no cleaned signal for this run", list(STANDARD_LEADS))
        why = reason_error(reason)
        if why:
            return reason_tool_error()
        lead_name, lead_err = _coerce_lead(lead, window.lead_names)
        if lead_err:
            return lead_err
        key = canonical_fiducial(fiducial)
        if key is None:
            return tool_error("fiducial", f"{fiducial} is not a fiducial", allowed_fiducials())
        try:
            ordinal = int(beat)
        except (TypeError, ValueError):
            return tool_error("beat", "beat must be an integer ordinal", _effective_ordinals(state) or ["(none)"])
        try:
            new_sample = int(sample)
        except (TypeError, ValueError):
            return tool_error("sample", "sample must be a window sample index", "an integer sample index on this window")
        entries = list(load_overrides(state).get("entries") or [])
        window_beats = _window_beats(window, entries)
        from reasoning.rerun import _beats_by_ordinal, _slot_beat_for_ordinal

        by_ordinal = _beats_by_ordinal(window_beats)
        slot, record = _slot_beat_for_ordinal(window.slots, by_ordinal, ordinal, window.fs, entries)
        if slot is None or record is None:
            return tool_error(
                "beat",
                f"{ordinal} is not an analysable beat",
                compact_ordinals(_effective_ordinals(state)) or "(none)",
            )
        peak = (by_ordinal.get(ordinal) or {}).get("r_peak_sample")
        local = window_sample_to_local(new_sample, slot.measure_start)
        measure_len = max(0, slot.measure_end - slot.measure_start)
        if local < 0 or (measure_len and local >= measure_len):
            lo = slot.measure_start
            hi = max(lo, slot.measure_end - 1)
            return tool_error("sample", f"{new_sample} is outside the beat's measure range", f"{lo}-{hi}")
        feats = (record.leads or {}).get(lead_name) or {}
        old_local = feats.get(key)
        old_window = local_sample_to_window(int(old_local), slot.measure_start) if old_local is not None else None
        entry = {
            "kind": KIND_FIDUCIAL,
            "lead": lead_name,
            "beat": ordinal,
            "r_peak_sample": int(peak) if peak is not None else None,
            "fiducial": key,
            "old": old_window,
            "new": new_sample,
            "reason": str(reason).strip(),
            "by": BY_SIGNAL_CHECK,
        }
        append_entry(state, entry)
        return json.dumps(entry, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("fiducial", str(exc) or "invalid move_fiducial", allowed_fiducials())


def qualifier_phase_started(state: ReasoningRunState) -> bool:
    """True once qualifier facts exist or a qualifier step was written (phase 0 is over)."""
    from collections.abc import Mapping as _Mapping

    from reasoning.run_state import QUALIFIER_FACTS_STORE

    payload = state.read().payload(QUALIFIER_FACTS_STORE)
    facts = payload.get("facts") if isinstance(payload, _Mapping) else None
    if isinstance(facts, _Mapping) and len(facts) > 0:
        return True
    from ecgpipeline import step_records

    return any(str(step).startswith("qualifier:") for step in step_records.list_steps(state.run_dir))


def _flag_beat_artifact(state: ReasoningRunState, beat: Any, r_peak_sample: Any, reason: Any) -> str:
    try:
        beats = _case_beats(state)
        ordinals = [item.ordinal for item in beats]
        allowed = compact_ordinals(ordinals) or "(none)"
        if qualifier_phase_started(state):
            return tool_error(
                "beat",
                "flag_beat_artifact is phase 0 only: the qualifier phase has started, and flagging a beat now would "
                "renumber the beats that qualifier facts, evidence and the ledger already cite",
                "fiducial and feature edits through move_fiducial and set_feature_value",
            )
        try:
            ordinal = int(beat)
        except (TypeError, ValueError):
            return tool_error("beat", "beat must be an integer ordinal", allowed)
        if ordinal not in ordinals:
            return tool_error("beat", f"{ordinal} is not an analysable beat", allowed)
        try:
            sample = int(r_peak_sample)
        except (TypeError, ValueError):
            return tool_error("r_peak_sample", "r_peak_sample must be a window sample index", "the R-peak sample of that beat")
        current = next(item for item in beats if item.ordinal == ordinal)
        if current.peak is None or int(current.peak) != sample:
            return tool_error(
                "r_peak_sample",
                f"{sample} is not the R peak of beat {ordinal}",
                str(current.peak) if current.peak is not None else "(none)",
            )
        if reason_error(reason):
            return reason_tool_error()
        if len(beats) <= 1:
            return tool_error("beat", "the last remaining beat cannot be flagged", "keep at least one beat")
        entry = {
            "kind": KIND_BEAT_ARTIFACT,
            "beat": ordinal,
            "r_peak_sample": sample,
            "reason": str(reason).strip(),
            "by": BY_SIGNAL_CHECK,
        }
        append_entry(state, entry)
        remaining = effective_beats.effective_beat_list(
            [(item.peak, None) for item in beats if item.peak is not None and item.peak != sample],
            [],
        )
        return json.dumps(
            {**entry, "peak_to_ordinal": {str(item.peak): item.ordinal for item in remaining}},
            ensure_ascii=False,
        )
    except _BAD_INPUT as exc:
        return tool_error("beat", str(exc) or "invalid flag_beat_artifact", "a beat ordinal and its R-peak sample")


def _set_feature_value(
    state: ReasoningRunState,
    window: RerunWindow | None,
    feature: Any,
    lead: Any,
    beats: Any,
    value: Any,
    reason: Any,
) -> str:
    try:
        why = reason_error(reason)
        if why:
            return reason_tool_error()
        name = str(feature or "").strip()
        if not name:
            return tool_error("feature", "a feature id is required", _feature_names(state))
        lead_name = canonicalize_lead(str(lead or "").strip()) if str(lead or "").strip() else ""
        if str(lead or "").strip() and lead_name not in set(STANDARD_LEADS):
            allowed = window.lead_names if window is not None else list(STANDARD_LEADS)
            return tool_error("lead", f"{lead} is not a standard lead", allowed)
        beat_text = str(beats or "all").strip() or "all"
        ordinals, beat_err = _coerce_beats(state, beat_text)
        if beat_err:
            return beat_err
        try:
            number = float(value)
        except (TypeError, ValueError):
            return tool_error("value", "value must be a number", "a finite feature value")
        old = _feature_old_value(state, name, lead_name, ordinals)
        graph = window.graph if window is not None else None
        node_id = resolve_feature_node(graph, name, lead_name) if graph is not None else name
        entry = {
            "kind": KIND_FEATURE,
            "lead": lead_name,
            "feature": name,
            "node": node_id,
            "beats": compact_ordinals(ordinals) if ordinals and beat_text.lower() != "all" else "all",
            "r_peaks": _peaks_of(state, ordinals) if ordinals and beat_text.lower() != "all" else None,
            "old": old,
            "new": number,
            "reason": str(reason).strip(),
            "by": BY_SIGNAL_CHECK,
        }
        append_entry(state, entry)
        return json.dumps(entry, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("feature", str(exc) or "invalid set_feature_value", _feature_names(state))


def _finish_signal_check(state: ReasoningRunState, holder: dict[str, Any], summary: Any) -> str:
    if holder.get("kind"):
        return tool_error(
            "finish_signal_check",
            "was already called",
            "stop after a successful finish_signal_check",
        )
    text = str(summary or "").strip()
    if not text:
        return tool_error(
            "summary",
            "a summary is required",
            "what changed, or that the features stand",
        )
    payload = mark_finished(state, text)
    holder["kind"] = "finished"
    holder["payload"] = {"summary": payload.get("summary") or text}
    return json.dumps({"summary": payload.get("summary") or text}, ensure_ascii=False)


def _coerce_lead(lead: Any, allowed: Sequence[str]) -> tuple[str | None, str | None]:
    name = canonicalize_lead(str(lead or "").strip())
    if not name:
        return None, tool_error("lead", "a lead name is required", allowed or list(STANDARD_LEADS))
    have = {canonicalize_lead(item) for item in allowed if str(item).strip()}
    if have and name not in have:
        return None, tool_error("lead", f"{lead} is not a lead of this recording", allowed)
    return name, None


def _case_beats(state: ReasoningRunState) -> list[effective_beats.EffectiveBeat]:
    """The case's beats through the one effective beat list (flagged artifacts left out)."""
    case = state.read().payload(CASE_STORE)
    index = case.get("beat_index") if isinstance(case.get("beat_index"), dict) else {}
    mapping = index.get("peak_to_ordinal") if isinstance(index.get("peak_to_ordinal"), dict) else {}
    entries = list(load_overrides(state).get("entries") or [])
    if mapping:
        items = [(int(peak), int(ordinal)) for peak, ordinal in mapping.items()]
        return effective_beats.effective_beat_list(items, entries)
    return [
        effective_beats.EffectiveBeat(ordinal=int(ordinal), peak=None)
        for ordinal in window_ordinals(case)
    ]


def _effective_ordinals(state: ReasoningRunState) -> list[int]:
    return [item.ordinal for item in _case_beats(state)]


def _peaks_of(state: ReasoningRunState, ordinals: Sequence[int]) -> list[int] | None:
    by_ordinal = {item.ordinal: item.peak for item in _case_beats(state)}
    peaks = [by_ordinal.get(int(o)) for o in ordinals]
    return [int(p) for p in peaks] if peaks and all(p is not None for p in peaks) else None


def _coerce_beats(state: ReasoningRunState, beats: Any) -> tuple[list[int] | None, str | None]:
    window = _effective_ordinals(state)
    ordinals, err = expand_beat_spec(beats, window)
    if err or ordinals is None:
        allowed = compact_ordinals(window) if window else "(none)"
        return None, tool_error("beats", err or "invalid beat range", f"all, {allowed}")
    return list(ordinals), None


def _window_beats(window: RerunWindow, entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    from reasoning.rerun import _window_beats_from_slots

    return _window_beats_from_slots(window.slots, window.fs, list(entries))


def _numeric_values(raw: Any) -> list[float]:
    if not isinstance(raw, dict):
        return []
    out: list[float] = []
    for value in raw.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        out.append(float(value))
    return out


def _feature_names(state: ReasoningRunState) -> list[str]:
    from reasoning.case_reads import feature_ids

    return feature_ids(state.read().payload(CASE_STORE)) or ["(none)"]


def _feature_old_value(
    state: ReasoningRunState,
    feature: str,
    lead: str,
    ordinals: list[int],
) -> float | None:
    reads = case_reads(state.read().payload(CASE_STORE))
    features = reads.get("features") if isinstance(reads.get("features"), dict) else {}
    target = str(feature or "").strip().lower()
    lead_c = canonicalize_lead(lead) if lead else None
    for node_id, row in features.items():
        if not isinstance(row, dict):
            continue
        stem = str(row.get("stem") or split_feature_id(str(row.get("id") or node_id))[0] or "")
        ident = str(row.get("id") or node_id)
        if target not in {ident.lower(), stem.lower(), node_id.lower()}:
            continue
        row_lead = canonicalize_lead(str(row.get("lead") or "")) if row.get("lead") else None
        if lead_c and row_lead and row_lead != lead_c:
            continue
        values = row.get("values") if isinstance(row.get("values"), dict) else {}
        picked: list[float] = []
        for ordinal in ordinals:
            raw = values.get(str(int(ordinal)))
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                picked.append(float(raw))
        return median_of(picked) if picked else median_of(_numeric_values(values))
    return None


def _sc_make_tools(state, holder, **_):
    return make_signal_check_tools(state, holder)


def _sc_own_message(state, item, *, worker, **_):
    del item, worker
    case = state.read().payload(CASE_STORE)
    flags = list(load_overrides(state).get("flags") or [])
    return HumanMessage(content=flags_message(case, flags), id=SIGNAL_CHECK_FLAGS_ID)


def _sc_prefix(state, *, worker, **_):
    del state
    return [
        SystemMessage(
            content=build_signal_check_prompt(worker.agent_name),
            id=SIGNAL_CHECK_SYSTEM_ID,
        )
    ]


def _sc_started(item, *, worker_id, worker=None, **_):
    del item
    payload: dict[str, Any] = {"wave": None, "diagnosis": worker_id}
    reason = str((getattr(worker, "config", None) or {}).get(AGENT_REASON_KEY) or "")
    if reason:
        payload["agent_reason"] = reason
    return payload


def _sc_parse(holder, *, item, worker_id, wave, worker, **_):
    del wave
    if holder.get("kind") != "finished":
        return None
    summary = str((holder.get("payload") or {}).get("summary") or "")
    _record_event(worker.state.run_dir, worker_id, "result", {"summary": summary})
    return WorkerOutcome(
        diagnosis=str(item),
        worker_id=worker_id,
        status=STATUS_FINISHED,
        argument=summary,
    )


SIGNAL_CHECK_KIND = WorkerKind(
    name="signal_check",
    prompt_file="signal_check",
    skill_names=("signal_check",),
    role="worker",
    system_id=SIGNAL_CHECK_SYSTEM_ID,
    include_shared_case=False,
    no_result_error="signal check returned no result",
    worker_id_for=lambda item: SIGNAL_CHECK_WORKER_ID,
    make_tools=_sc_make_tools,
    own_message=_sc_own_message,
    build_prefix=_sc_prefix,
    parse_outcome=_sc_parse,
    started_payload=_sc_started,
    normalize_resume_message=lambda message: str(message or "").strip(),
    resume_event_payload=lambda item, worker_id, **_: {"diagnosis": worker_id},
    before_resume=_sc_before_resume,
    after_resume=_sc_after_resume,
)

SIGNAL_CHECK_SPEC = WorkerSpec(
    name="signal_check",
    prompt=WorkerPrompt(file="signal_check", system_id=SIGNAL_CHECK_SYSTEM_ID),
    skills=("signal_check",),
    tools=WorkerTools(make_tools=_sc_make_tools),
    output=WorkerOutput(parse_outcome=_sc_parse),
    task_message=WorkerTaskMessage(
        own_message=_sc_own_message,
        build_prefix=_sc_prefix,
        started_payload=_sc_started,
    ),
    include_shared_case=False,
    before_resume=_sc_before_resume,
    after_resume=_sc_after_resume,
)
