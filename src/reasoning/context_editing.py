"""Context editing for diagnosis reasoning V5 (frozen prefix + trailing state)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence, Set
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.types import Command

from agent_harness.context import ClosedWork, context_editing_kwargs
from ecgpipeline import step_records
from ecgpipeline.paths import GENERATED_ROOT
from graph_building.context_editing import (
    ContextEditingMiddleware,
    _as_text,
    _call_payload,
    _result_text,
    _state_messages,
    _tool_name,
    complete_tool_pairs,
)
from graph_building.section_ledger import render_handoff
from run_records.log import append_event
from graph_building.context_offload import (
    REASONING_CONTEXT_CAP_KEY,
    agent_context_window,
    call_args_offloaded,
    cleared_tool_stub,
    is_cleared_stub,
    context_status_line,
    last_context_usage_of_rows,
    operator_context_cap,
)
from graph_building.cost import merge_cache_turn_log, set_cache_turn_log
from graph_building.paths import SKILLS_DIR
from graph_building.progress import atrack_tool_call, track_tool_call
from graph_building.skill_index import (
    gated_tool_names,
    load_skill_catalog,
    load_unlocked_tools,
    model_facing_tools,
    skill_slug,
    unlocked_name_set,
)
from graph_building.run_state import LOG_STREAM_RUN, commit_point, thaw
from graph_building.tools import load_memory_entries, render_memory_text
from reasoning.ledger_view import (
    render_case_facts,
    render_ledger_view,
    render_open_tasks,
    render_report_outline,
    render_turn_usage,
)
from reasoning.preclose import STATUS_OPEN
from reasoning.run_overrides import load_overrides
from reasoning.run_state import (
    CASE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    TASKS_STORE,
    ReasoningRunState,
)

COMMITTED_WRITE_TOOLS = frozenset({"decide", "write_interpretation", "write_report", "submit_report"})
COMMITTED_WRITE_ARG_KEY = "committed"
COMMITTED_WRITE_ARG_SUFFIX = "stored in run state"
REASONING_TASK_ID = "reasoning-task"
HANDOFFS_KEY = "handoffs"
_HANDOFF_LINE_MAX = 240


def _handoff_line(text: str, fallback: str) -> str:
    cleaned = " ".join(str(text or "").split()) or fallback
    return cleaned[:_HANDOFF_LINE_MAX]


def handoff_from_ledger(
    ledger: Mapping[str, Any],
    case: Mapping[str, Any],
    tasks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Plan, next step, and open leanings from durable reasoning stores."""
    del case, tasks
    rows = ledger.get("rows") if isinstance(ledger.get("rows"), dict) else {}
    open_ids = [
        str(dx_id)
        for dx_id, row in rows.items()
        if isinstance(row, dict) and str(row.get("status") or STATUS_OPEN) == STATUS_OPEN and str(dx_id).strip()
    ]
    open_ids.sort()
    if open_ids:
        plan = _handoff_line(
            f"Continue the review from the diagnosis ledger ({len(open_ids)} open).",
            "Continue the review from the diagnosis ledger.",
        )
        next_step = _handoff_line(
            f"Inspect and decide {open_ids[0]}.",
            "Inspect the next open diagnosis.",
        )
        leanings = [_handoff_line(name, name) for name in open_ids[:8]]
    else:
        plan = _handoff_line(
            "Open diagnoses are closed. Write Findings and Conclusion.",
            "Write the report from the ledger.",
        )
        from reasoning.worker_lifecycle import REPORT_NEXT_STEP

        next_step = _handoff_line(
            REPORT_NEXT_STEP,
            "Submit the report.",
        )
        leanings = ["none"]
    return {"plan": plan, "next_step": next_step, "open_leanings": leanings}


def latest_reasoning_handoff(ledger: Mapping[str, Any]) -> dict[str, Any] | None:
    rows = ledger.get(HANDOFFS_KEY)
    if not isinstance(rows, list):
        return None
    for item in reversed(rows):
        if isinstance(item, dict):
            return item
    return None


def write_reasoning_handoff(state: ReasoningRunState) -> dict[str, Any]:
    """Persist a code-written hand-off from the ledger, then return it."""
    snapshot = state.read()
    note = handoff_from_ledger(
        snapshot.payload(LEDGER_STORE),
        snapshot.payload(CASE_STORE),
        snapshot.payload(TASKS_STORE),
    )
    return _write_handoff_note(state, note)


def _write_handoff_note(
    state: ReasoningRunState,
    note: Mapping[str, Any],
) -> dict[str, Any]:
    stored: dict[str, Any] = dict(note)
    with state.write("handoff") as tx:
        current = thaw(tx.current(LEDGER_STORE))
        if not isinstance(current, dict):
            current = {"schema_version": 1, "rows": {}}
        rows = current.get(HANDOFFS_KEY)
        if not isinstance(rows, list):
            rows = []
        sequence = 1
        for item in rows:
            if not isinstance(item, dict):
                continue
            try:
                sequence = max(sequence, int(item.get("sequence") or 0) + 1)
            except (TypeError, ValueError):
                continue
        stored = {
            **dict(note),
            "sequence": sequence,
            "source": "ledger",
        }
        rows.append(stored)
        current[HANDOFFS_KEY] = rows
        tx.replace(LEDGER_STORE, current)
    event = {
        "event": "handoff_written",
        "sequence": stored.get("sequence"),
        "source": "code",
    }
    try:
        state.logs.append(LOG_STREAM_RUN, event)
    except Exception:
        append_event(state.run_dir, event)
    try:
        state.persist(label="handoff")
    except Exception:
        pass
    return stored


def write_tool_committed(result_text: str) -> bool:
    text = str(result_text or "").strip()
    return bool(text) and not text.startswith("Error:")


def committed_write_args_stubbed(args: Any) -> bool:
    """True once ``stub_committed_write_results`` replaced this call's arguments."""
    if not isinstance(args, Mapping):
        return False
    label = args.get(COMMITTED_WRITE_ARG_KEY)
    return isinstance(label, str) and label.strip().endswith(COMMITTED_WRITE_ARG_SUFFIX)


def committed_write_call_ids(
    messages: Sequence[BaseMessage],
    *,
    exclude: set[str] | None = None,
) -> list[str]:
    """Committed writes whose full result is still in the transcript.

    A call that was already stubbed is never listed again: stubbing the stub
    would rewrite a message the provider has cached on every later turn.
    """
    skip = exclude or set()
    ordered: list[str] = []
    for call_id, name in complete_tool_pairs(messages):
        if name not in COMMITTED_WRITE_TOOLS or call_id in skip:
            continue
        payload = _call_payload(messages, call_id)
        if payload is None:
            continue
        args = payload.get("args")
        if call_args_offloaded(args) or committed_write_args_stubbed(args):
            continue
        if write_tool_committed(_result_text(messages, call_id)):
            ordered.append(call_id)
    return ordered


def stub_committed_write_results(
    messages: list[BaseMessage],
    call_ids: Sequence[str],
) -> tuple[list[BaseMessage], bool]:
    pending = {str(item) for item in call_ids if item}
    if not pending:
        return messages, False
    changed = False
    out: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            calls = []
            for call in message.tool_calls:
                payload = call if isinstance(call, dict) else {}
                call_id = str(payload.get("id") or "")
                if call_id in pending:
                    name = str(payload.get("name") or "")
                    updated = dict(payload)
                    updated["args"] = {
                        COMMITTED_WRITE_ARG_KEY: f"{name} {COMMITTED_WRITE_ARG_SUFFIX}"
                    }
                    calls.append(updated)
                    changed = True
                else:
                    calls.append(call)
            out.append(message.model_copy(update={"tool_calls": calls}))
            continue
        if isinstance(message, ToolMessage):
            call_id = str(getattr(message, "tool_call_id", "") or "")
            if call_id in pending:
                text = _as_text(message.content)
                if is_cleared_stub(text):
                    # The clear batch already stubbed this result: keep it as is.
                    out.append(message)
                else:
                    stub = cleared_tool_stub(_tool_name(message), text)
                    out.append(message.model_copy(update={"content": stub}))
                changed = True
                continue
        out.append(message)
    return out, changed


def write_stub_call_ids_after_tool(
    messages: Sequence[BaseMessage],
    *,
    tool_name: str,
    call_id: str,
    result_text: str,
) -> list[str]:
    if tool_name not in COMMITTED_WRITE_TOOLS:
        return []
    stub_ids = committed_write_call_ids(messages, exclude={call_id})
    if write_tool_committed(result_text):
        stub_ids.append(call_id)
    return list(dict.fromkeys(stub_ids))


class ReasoningContextEditingMiddleware(ContextEditingMiddleware):
    """Builder-style clearing with reasoning stores in the trailing state message."""

    def __init__(
        self,
        state: ReasoningRunState,
        *,
        package_dir: Path,
        prefix_skills: Sequence[str] | None = None,
        on_demand_skills: Sequence[str] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        raw = dict(config or {})
        editing = raw.get("context_editing") if isinstance(raw.get("context_editing"), dict) else {}
        memory_path = state.run_dir / "state" / "memory.json"
        honor_cap = bool(raw.get("honor_operator_context_cap"))
        cap_path = raw.get("context_cap_path")
        if honor_cap and cap_path is None:
            cap_path = GENERATED_ROOT / "ui_preferences.json"
        cap_key = raw.get("context_cap_key")
        if honor_cap and not cap_key:
            cap_key = REASONING_CONTEXT_CAP_KEY
        super().__init__(
            state.run_dir,
            memory_path if memory_path.is_file() else state.run_dir / "memory.json",
            inject_memory=True,
            inject_status=True,
            stub_cleared=True,
            context_length=raw.get("context_length"),
            package_skills_dir=Path(package_dir) / "skills",
            prefix_skills=tuple(prefix_skills or raw.get("prefix_skills") or ()),
            clear_high_tokens=int(editing.get("clear_high_tokens") or 220_000),
            clear_low_tokens=int(editing.get("clear_low_tokens") or 120_000),
            keep_pairs=int(editing.get("keep_pairs") if editing.get("keep_pairs") is not None else 3),
            exclude_tools=list(editing.get("exclude_tools") or []),
            context_cap_path=Path(cap_path) if honor_cap and cap_path else None,
            context_cap_key=str(cap_key) if honor_cap and cap_key else None,
        )
        self.state = state
        self._on_demand_skills = tuple(on_demand_skills or raw.get("on_demand_skills") or ())
        self._last_prompt_tokens: int | None = None
        self._turn_hint = 0
        self.committed_write_call_ids: set[str] = set()

    def _lead_cost_rows(self) -> list[dict[str, Any]]:
        """A reasoning run's money rows are ``model_call`` step records."""
        return step_records.cost_rows(self.state.run_dir)

    def _read_store(self, name: str) -> dict[str, Any]:
        snapshot = self.state.read()
        payload = snapshot.stores.get(name)
        return thaw(payload) if payload is not None else {}

    def _graph_line(self) -> str:
        return ""

    def _draft_line(self) -> str:
        return ""

    def _coverage_line(self) -> str:
        case = self._read_store(CASE_STORE)
        ledger = self._read_store(LEDGER_STORE)
        return render_ledger_view(ledger, case)

    def _state_parts(self, messages=None) -> list[str]:
        del messages
        case = self._read_store(CASE_STORE)
        report = self._read_store(REPORT_STORE)
        tasks = self._read_store(TASKS_STORE)
        parts: list[str] = []
        prompt, window, _capped = self._window_numbers()
        if prompt is not None:
            self._last_prompt_tokens = prompt
        from graph_building.context_editing import context_status_line

        status = context_status_line(prompt, window)
        if status:
            parts.append(status)
        parts.append(render_case_facts(case, load_overrides(self.state)))
        ledger = self._read_store(LEDGER_STORE)
        parts.append(render_ledger_view(ledger, case))
        latest = latest_reasoning_handoff(ledger)
        if latest is not None:
            parts.append(render_handoff(latest))
        parts.append(render_report_outline(report))
        task_line = render_open_tasks(tasks)
        if task_line:
            parts.append(task_line)
        memory = self._memory_block()
        if memory:
            parts.append(memory)
        parts.append(
            render_turn_usage(
                turn=max(0, self._turn_hint),
                prompt_tokens=self._last_prompt_tokens,
                window=window,
            )
        )
        return [part for part in parts if str(part).strip()]

    def set_turn_hint(self, turn: int, *, prompt_tokens: int | None = None) -> None:
        self._turn_hint = int(turn)
        if prompt_tokens is not None:
            self._last_prompt_tokens = int(prompt_tokens)

    def _note_committed_write(self, request: Any, result: Any) -> None:
        tool_call = request.tool_call or {}
        tool_name = str(tool_call.get("name") or "")
        call_id = str(tool_call.get("id") or "")
        if tool_name not in COMMITTED_WRITE_TOOLS:
            return
        tool_message = self._tool_result_message(result, call_id=call_id, tool_name=tool_name)
        if tool_message is None:
            return
        result_text = _as_text(tool_message.content)
        messages = list(_state_messages(request.state))
        stub_ids = write_stub_call_ids_after_tool(
            messages,
            tool_name=tool_name,
            call_id=call_id,
            result_text=result_text,
        )
        if stub_ids:
            self.committed_write_call_ids.update(str(item) for item in stub_ids if item)

    def _apply_committed_write_stubs(
        self,
        messages: list[BaseMessage],
    ) -> tuple[list[BaseMessage], bool]:
        if not self.committed_write_call_ids:
            return messages, False
        pending = [
            call_id
            for call_id in committed_write_call_ids(messages)
            if call_id in self.committed_write_call_ids
        ]
        if not pending:
            return messages, False
        return stub_committed_write_results(messages, pending)

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        result = super().wrap_tool_call(request, handler)
        self._note_committed_write(request, result)
        return result

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        result = await super().awrap_tool_call(request, handler)
        self._note_committed_write(request, result)
        return result

    def _refresh_last_prompt_tokens(self) -> None:
        prompt, _window, _capped = self._window_numbers()
        if prompt is not None:
            self._last_prompt_tokens = prompt

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        result = super().wrap_model_call(request, handler)
        self._refresh_last_prompt_tokens()
        return result

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        result = await super().awrap_model_call(request, handler)
        self._refresh_last_prompt_tokens()
        return result

    def before_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        if self.on_model_turn is not None:
            self.on_model_turn()
        messages, edited = self._edit(_state_messages(state))
        stubbed, stub_changed = self._apply_committed_write_stubs(messages)
        if stub_changed:
            messages = stubbed
            edited = True
        if edited and self._last_clear_cut_id:
            from graph_building.context_editing import _breakpoints_before_cut

            self._cache_cut_id = self._last_clear_cut_id
            self._cache_breakpoint_ids = _breakpoints_before_cut(
                messages,
                self._cache_breakpoint_ids,
                self._cache_cut_id,
            )
        elif edited:
            self._cache_cut_id = None
        placed, state_changed = self._place_state(messages)
        self._arm_cache_breakpoints(placed)
        self._publish_cache_log(placed)
        self._cache_cut_id = None
        if edited or state_changed:
            from langchain_core.messages import RemoveMessage
            from langgraph.graph.message import REMOVE_ALL_MESSAGES

            return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *placed]}
        return None

    def _memory_block(self) -> str:
        path = self.memory_file
        entries = load_memory_entries(path)
        if not entries and (path.parent / "memory.json").is_file():
            entries = load_memory_entries(path.parent / "memory.json")
        text = render_memory_text(entries)
        return text.strip()

    def _stored_handoff_count(self) -> int:
        ledger = self._read_store(LEDGER_STORE)
        rows = ledger.get(HANDOFFS_KEY)
        if not isinstance(rows, list):
            return 0
        return sum(1 for item in rows if isinstance(item, dict))

    def _write_ledger_handoff(self) -> None:
        write_reasoning_handoff(self.state)

    def _on_reset(
        self, messages: list[BaseMessage], edited: bool
    ) -> tuple[list[BaseMessage], bool]:
        del edited
        self._write_ledger_handoff()
        return self._compact(messages, handoff=True)

    def _edit(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        """Reset immediately. Code writes the hand-off from the ledger."""
        self._clear_batch = False
        self._last_cleared_ids = []
        self._last_clear_cut_id = None
        return self._clear_if_high(messages)


REASONING_RESULT_TOOLS = frozenset(
    {
        "inspect_diagnosis",
        "inspect_diagnosis_detail",
        "inspect_rule",
        "inspect_feature",
        "ask_worker",
        "wait_for",
        "wait_for_workers",
        "worker_status",
        "missing_info",
    }
)


class ReasoningHandoffPolicy:
    def __init__(self, state: ReasoningRunState) -> None:
        self.state = state

    def write(self) -> None:
        write_reasoning_handoff(self.state)


class ReasoningTurnTracker:
    """Lead-turn spans for agent-closed diagnosis branches."""

    def __init__(self) -> None:
        self.turn = 0
        self.first_seen: dict[str, int] = {}
        self.closed_spans: dict[str, int] = {}

    def note(self, dx_id: str, *, closed: bool = False) -> None:
        ident = str(dx_id or "").strip()
        if not ident:
            return
        if ident not in self.first_seen:
            self.first_seen[ident] = max(0, int(self.turn))
        if closed:
            start = self.first_seen.get(ident, 0)
            self.closed_spans[ident] = max(1, max(0, int(self.turn)) - start + 1)


class ReasoningStatePanel:
    def __init__(
        self,
        state: ReasoningRunState,
        *,
        config: Mapping[str, Any] | None = None,
        tracker: ReasoningTurnTracker | None = None,
    ) -> None:
        raw = dict(config or {})
        self.state = state
        self.tracker = tracker or ReasoningTurnTracker()
        self.context_length = raw.get("context_length")
        honor_cap = bool(raw.get("honor_operator_context_cap"))
        cap_path = raw.get("context_cap_path")
        if honor_cap and cap_path is None:
            cap_path = GENERATED_ROOT / "ui_preferences.json"
        cap_key = raw.get("context_cap_key")
        if honor_cap and not cap_key:
            cap_key = REASONING_CONTEXT_CAP_KEY
        self.context_cap_path = Path(cap_path) if honor_cap and cap_path else None
        self.context_cap_key = str(cap_key) if honor_cap and cap_key else None
        self._last_prompt_tokens: int | None = None
        self._turn_hint = 0
        agent_name = str(raw.get("agent_name") or "V7")
        self.package_skills_dir = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "reasoning_agents"
            / agent_name
            / "skills"
        )
        self.prefix_skills = tuple(
            skill_slug(item) for item in (raw.get("prefix_skills") or []) if str(item).strip()
        )
        self.run_skills_dir = Path(state.run_dir) / SKILLS_DIR

    def set_turn_hint(self, turn: int, *, prompt_tokens: int | None = None) -> None:
        self._turn_hint = int(turn)
        self.tracker.turn = int(turn)
        if prompt_tokens is not None:
            self._last_prompt_tokens = int(prompt_tokens)

    def window_numbers(self) -> tuple[int | None, int | None, bool]:
        prompt, stored = last_context_usage_of_rows(step_records.cost_rows(self.state.run_dir))
        model_window = stored or self.context_length
        cap = (
            operator_context_cap(self.context_cap_path, key=self.context_cap_key)
            if self.context_cap_path is not None
            else None
        )
        window, capped = agent_context_window(model_window, cap)
        if prompt is not None:
            self._last_prompt_tokens = prompt
        return prompt, window, capped

    def _read_store(self, name: str) -> dict[str, Any]:
        snapshot = self.state.read()
        payload = snapshot.stores.get(name)
        return thaw(payload) if payload is not None else {}

    def _memory_block(self) -> str:
        path = self.state.run_dir / "state" / "memory.json"
        entries = load_memory_entries(path)
        if not entries and (path.parent / "memory.json").is_file():
            entries = load_memory_entries(path.parent / "memory.json")
        return render_memory_text(entries).strip()

    def parts(self, messages: Sequence[BaseMessage] | None = None) -> list[str]:
        del messages
        case = self._read_store(CASE_STORE)
        report = self._read_store(REPORT_STORE)
        tasks = self._read_store(TASKS_STORE)
        parts: list[str] = []
        prompt, window, _capped = self.window_numbers()
        status = context_status_line(prompt, window)
        if status:
            parts.append(status)
        parts.append(render_case_facts(case, load_overrides(self.state)))
        ledger = self._read_store(LEDGER_STORE)
        parts.append(render_ledger_view(ledger, case))
        latest = latest_reasoning_handoff(ledger)
        if latest is not None:
            parts.append(render_handoff(latest))
        parts.append(render_report_outline(report))
        task_line = render_open_tasks(tasks)
        if task_line:
            parts.append(task_line)
        memory = self._memory_block()
        if memory:
            parts.append(memory)
        parts.append(
            render_turn_usage(
                turn=max(0, self._turn_hint),
                prompt_tokens=self._last_prompt_tokens,
                window=window,
            )
        )
        return [part for part in parts if str(part).strip()]

    def place_prefix(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]:
        return messages, False

    def reset_prefix(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        del messages
        return []

    def model_facing_tools(self, tools: Sequence[Any] | None) -> list[Any]:
        catalog = load_skill_catalog(self.package_skills_dir, self.run_skills_dir)
        gated = gated_tool_names(catalog)
        if not gated:
            return list(tools or [])
        unlocked = unlocked_name_set(
            load_unlocked_tools(self.state.run_dir),
            catalog,
            prefix_skills=self.prefix_skills,
        )
        return model_facing_tools(tools, gated=gated, unlocked=unlocked)

    def publish_cache_log(self, payload: dict[str, Any]) -> None:
        set_cache_turn_log(payload)

    def merge_request_size(self, estimates: dict[str, int]) -> None:
        merge_cache_turn_log({"estimated_tokens": estimates})


class ReasoningCommittedWrites:
    names = COMMITTED_WRITE_TOOLS
    # As before: the stubs run in any clear batch, a trim-only one included.
    stubs_in_any_clear_batch = True

    def __init__(
        self,
        state: ReasoningRunState,
        tracker: ReasoningTurnTracker | None = None,
    ) -> None:
        self.state = state
        self.tracker = tracker or ReasoningTurnTracker()
        self.committed_write_call_ids: set[str] = set()

    def wrap(self, request: Any, handler: Any) -> Any:
        def run(req: Any) -> Any:
            return commit_point(self.state.run_dir, handler(req))

        return track_tool_call(request, run, run_path=self.state.run_dir)

    async def awrap(self, request: Any, handler: Any) -> Any:
        async def run(req: Any) -> Any:
            return commit_point(self.state.run_dir, await handler(req))

        return await atrack_tool_call(request, run, run_path=self.state.run_dir)

    def _tool_result_message(
        self,
        result: Any,
        *,
        call_id: str,
        tool: str,
    ) -> ToolMessage | None:
        if isinstance(result, ToolMessage):
            return result
        if not isinstance(result, Command):
            return None
        update = result.update
        if not isinstance(update, dict):
            return None
        rows = update.get("messages")
        if not isinstance(rows, list):
            return None
        for message in reversed(rows):
            if isinstance(message, ToolMessage) and str(getattr(message, "tool_call_id", "") or "") == call_id:
                return message
        for message in reversed(rows):
            if isinstance(message, ToolMessage) and _tool_name(message) == tool:
                return message
        return None

    def after_tool(self, request: Any, result: Any) -> None:
        tool_call = request.tool_call or {}
        name = str(tool_call.get("name") or "")
        call_id = str(tool_call.get("id") or "")
        args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
        for dx_id in _diagnosis_ids_from_args(name, args, _known_ids(self.state)):
            self.tracker.note(dx_id, closed=name == "decide")
        if name not in COMMITTED_WRITE_TOOLS:
            return
        tool_message = self._tool_result_message(result, call_id=call_id, tool=name)
        if tool_message is None:
            return
        result_text = _as_text(tool_message.content)
        messages = list(_state_messages(request.state))
        stub_ids = write_stub_call_ids_after_tool(
            messages,
            tool_name=name,
            call_id=call_id,
            result_text=result_text,
        )
        if stub_ids:
            self.committed_write_call_ids.update(str(item) for item in stub_ids if item)

    def at_clear(
        self, messages: list[BaseMessage], *, keep_pairs: int
    ) -> tuple[list[BaseMessage], list[str]]:
        del keep_pairs
        if not self.committed_write_call_ids:
            return messages, []
        pending = [
            call_id
            for call_id in committed_write_call_ids(messages)
            if call_id in self.committed_write_call_ids
        ]
        if not pending:
            return messages, []
        stubbed, changed = stub_committed_write_results(messages, pending)
        return stubbed, pending if changed else []


def _ledger_rows(state: ReasoningRunState) -> dict[str, Any]:
    snapshot = state.read()
    payload = snapshot.payload(LEDGER_STORE)
    ledger = thaw(payload) if payload is not None else {}
    if not isinstance(ledger, dict):
        return {}
    rows = ledger.get("rows")
    return rows if isinstance(rows, dict) else {}


def _known_ids(state: ReasoningRunState) -> set[str]:
    rows = _ledger_rows(state)
    case = thaw(state.read().payload(CASE_STORE)) or {}
    ids = {str(key).strip() for key in rows if str(key).strip()}
    for item in case.get("candidates") or []:
        if isinstance(item, dict):
            ident = str(item.get("id") or item.get("diagnosis") or "").strip()
            if ident:
                ids.add(ident)
    return ids


def _diagnosis_ids_from_args(
    name: str,
    args: Mapping[str, Any] | None,
    known: Set[str],
) -> set[str]:
    found: set[str] = set()
    if not isinstance(args, Mapping):
        return found
    if name == "inspect_diagnosis_detail":
        text = str(args.get("diagnosis") or "").strip()
        if text in known:
            found.add(text)
        return found
    if name == "inspect_diagnosis":
        raw = args.get("diagnoses") or []
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, list):
            for item in raw:
                text = str(item or "").strip()
                if text in known:
                    found.add(text)
    for key in ("diagnosis", "diagnoses"):
        text = str(args.get(key) or "").strip()
        if text in known:
            found.add(text)
    return found


def _diagnosis_ids_from_content(content: str, known: Set[str]) -> set[str]:
    found: set[str] = set()
    text = str(content or "")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        for key in ("diagnosis", "id"):
            ident = str(payload.get(key) or "").strip()
            if ident in known:
                found.add(ident)
        rows = payload.get("diagnoses")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    ident = str(row.get("id") or row.get("diagnosis") or "").strip()
                    if ident in known:
                        found.add(ident)
                else:
                    ident = str(row or "").strip()
                    if ident in known:
                        found.add(ident)
    return found


def _closed_ids(state: ReasoningRunState) -> set[str]:
    closed: set[str] = set()
    for dx_id, row in _ledger_rows(state).items():
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or STATUS_OPEN) == STATUS_OPEN:
            continue
        ident = str(dx_id).strip()
        if ident:
            closed.add(ident)
    return closed


def _open_count(state: ReasoningRunState) -> int:
    count = 0
    for row in _ledger_rows(state).values():
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or STATUS_OPEN) == STATUS_OPEN:
            count += 1
    return count


def _turns_per_closed(
    state: ReasoningRunState,
    tracker: ReasoningTurnTracker,
) -> list[int]:
    turns: list[int] = []
    for dx_id, row in _ledger_rows(state).items():
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or STATUS_OPEN) == STATUS_OPEN:
            continue
        if str(row.get("decided_by") or "") == "code":
            continue
        ident = str(dx_id).strip()
        span = tracker.closed_spans.get(ident)
        if span is None:
            span = 1
        if span > 0:
            turns.append(int(span))
    return turns


def reasoning_branch_stub(
    state: ReasoningRunState,
    name: str,
    content: str,
    *,
    args: Mapping[str, Any] | None = None,
    **_kwargs: Any,
) -> str:
    known = _known_ids(state)
    closed = _closed_ids(state)
    ids = _diagnosis_ids_from_args(name, args, known)
    ids |= _diagnosis_ids_from_content(content, known)
    ids &= closed
    rows = _ledger_rows(state)
    parts: list[str] = []
    for dx_id in sorted(ids):
        row = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
        status = str((row or {}).get("status") or "").strip()
        note = str((row or {}).get("note") or "").strip()
        eids = [
            str(item).strip()
            for item in ((row or {}).get("evidence_ids") or [])
            if str(item).strip()
        ]
        conclusion = note or status or "closed"
        eid_text = ", ".join(eids) if eids else "none"
        parts.append(
            f"{dx_id} {status}: {conclusion}. Evidence ids: {eid_text}."
        )
    if not parts:
        return cleared_tool_stub(name, content)
    return f"Cleared {name} result. " + " ".join(parts)


def reasoning_covers(
    state: ReasoningRunState,
    content: str,
    closed: Set[str],
    *,
    tool_name: str = "",
    args: Mapping[str, Any] | None = None,
) -> bool:
    known = _known_ids(state)
    ids = _diagnosis_ids_from_args(tool_name, args, known)
    if not ids:
        ids = _diagnosis_ids_from_content(content, known)
    return bool(ids) and ids <= set(closed)


def reasoning_closed_work(
    state: ReasoningRunState,
    tracker: ReasoningTurnTracker | None = None,
) -> ClosedWork:
    clock = tracker or ReasoningTurnTracker()
    return ClosedWork(
        closed_ids=lambda: _closed_ids(state),
        open_count=lambda: _open_count(state),
        turns_per_closed=lambda: _turns_per_closed(state, clock),
        stub_renderer=lambda name, content, **kwargs: reasoning_branch_stub(
            state, name, content, **kwargs
        ),
        covers=lambda content, closed, **kwargs: reasoning_covers(
            state, content, closed, **kwargs
        ),
        result_tools=REASONING_RESULT_TOOLS,
    )


def reasoning_injections(
    state: ReasoningRunState,
    *,
    config: Mapping[str, Any] | None = None,
) -> tuple[ReasoningHandoffPolicy, ReasoningStatePanel, ReasoningCommittedWrites, ClosedWork]:
    tracker = ReasoningTurnTracker()
    panel = ReasoningStatePanel(state, config=config, tracker=tracker)
    writes = ReasoningCommittedWrites(state, tracker=tracker)
    closed = reasoning_closed_work(state, tracker)
    return ReasoningHandoffPolicy(state), panel, writes, closed


# Tools whose identical repeated result becomes a one-line pointer (agent_harness.duplicate_results).
REASONING_POINTER_TOOLS = ("inspect_diagnosis", "view_report")


def reasoning_context_kwargs(config: Mapping[str, Any] | None) -> dict[str, Any]:
    return {**context_editing_kwargs(config), "pointer_tools": REASONING_POINTER_TOOLS}
