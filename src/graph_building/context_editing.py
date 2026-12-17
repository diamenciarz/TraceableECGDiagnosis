"""Clear old tool pairs and compact the transcript without a summary model call.

The lead prompt keeps a frozen prefix and one dynamic state message. Cache
markers stay on the prefix, the previous tail, the new tail, and the last
clearing checkpoint — at most four. Clearing waits until a high mark, then
stubs down to a low mark in one batch. V4 uses this instead of the offload
tools. V2 and V3 keep ``context_offload``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command

from graph_building.context_offload import (
    CONTEXT_MESSAGE_ID,
    FINDING_RESULT_TOOLS,
    HANDOFF_MESSAGE_ID,
    LEDGER_MESSAGE_ID,
    MEMORY_MESSAGE_ID,
    OPEN_WORK_MESSAGE_ID,
    STATE_MESSAGE_ID,
    WARNING_ID,
    ContextOffloadMiddleware,
    _as_text,
    _breakpoints_before_cut,
    _message_positions,
    _tool_name,
    call_args_offloaded,
    cleared_tool_stub,
    context_status_line,
    extract_section_findings,
    is_cleared_stub,
)
from agent_harness.context_clear import (
    CHARS_PER_TOKEN,
    DEFAULT_CLEAR_HIGH_TOKENS,
    DEFAULT_CLEAR_LOW_TOKENS,
    DEFAULT_KEEP_PAIRS,
    DYNAMIC_CACHE_IDS,
    DYNAMIC_TAIL_IDS,
    MAX_CACHE_MARKERS,
    PROTECTED_CLEAR_TOOLS,
    RESET_CONTINUATION_LINE,
    RESET_FRACTION,
    SKIPPED_TASK_IDS,
    SMALL_WINDOW_CLEAR_FRACTION,
    SUPERSEDED_LIST_TOOLS,
    CLEAR_REFIRE_GROWTH_TOKENS,
    all_call_ids as _all_call_ids,
    apply_pair_clear as _apply_pair_clear,
    as_call as _as_call,
    assemble_cache_markers,
    call_payload as _call_payload,
    checkpoint_host_before_cut,
    clear_bounds,
    clear_closed_section_results,
    clear_old_tool_pairs,
    clear_to_low_mark,
    closed_section_ids,
    complete_tool_pairs,
    covers_open_section as _covers_open_section,
    estimate_lead_request_size,
    estimate_tokens,
    first_changed_message_id as _first_changed_message_id,
    kept_pair_messages,
    latest_turn_pair_ids,
    marker_token_offsets,
    message_token_estimate,
    newest_skill_read_ids,
    open_section_result_tokens,
    opening_cache_host_id,
    priority_clear_candidates,
    reset_trigger_tokens,
    result_is_stub as _result_is_stub,
    result_text as _result_text,
    state_messages as _state_messages,
    tail_cache_host_id,
    task_message as _task_message,
    task_with_continuation as _task_with_continuation,
)
from ecgpipeline.llm_resilience import set_kb_cache_breakpoint
from graph_building.cost import merge_cache_turn_log, set_cache_turn_log
from graph_building.paths import SKILLS_DIR
from graph_building.skill_index import (
    gated_tool_names,
    load_skill_catalog,
    load_unlocked_tools,
    model_facing_tools,
    registered_tool_name,
    skill_slug,
    unlocked_name_set,
)
from graph_building.section_ledger import (
    LedgerError,
    last_graph_write_line,
    latest_handoff,
    load_ledger,
    render_handoff,
    render_ledger_view,
    render_open_work,
)
from run_records.log import append_event

def _request_system_text(request: Any) -> str:
    system = getattr(request, "system_message", None)
    if system is None:
        system = getattr(request, "system_prompt", None)
    if isinstance(system, SystemMessage):
        return _as_text(system.content)
    if isinstance(system, str):
        return system
    return ""


TREE_WRITE_TOOLS = frozenset({"propose_tree"})
_SKIPPED_TASK_IDS = SKIPPED_TASK_IDS
_complete_pairs = complete_tool_pairs


# Extra warnings after the first. Then the reset runs even with no new note.
HANDOFF_RETRY_TURNS = 1
WARNING_TEXT = (
    "Call write_handoff now with the current plan, the next step, and the open leanings. "
    'Pass open_leanings as ["none"] when nothing is open. '
    "The context resets after that note, to the task, the section ledger, the note, "
    "the open work, and the last tool pairs."
)


def _arg_chars(messages: Sequence[BaseMessage], call_id: str) -> int:
    payload = _call_payload(messages, call_id)
    if payload is None:
        return 0
    args = payload.get("args")
    if isinstance(args, str):
        return len(args)
    if not isinstance(args, dict):
        return 0
    return len(json.dumps(args, ensure_ascii=False, default=str))


def tree_write_committed(content: str) -> bool:
    """True when a propose_tree result wrote nodes to the graph."""
    text = str(content or "").strip()
    if not text or text.startswith("Error") or text.startswith("Nothing"):
        return False
    cleaned = re.sub(r"^\[#\d+\]\s*", "", text)
    return cleaned.startswith("Wrote ")


class ContextEditingMiddleware(ContextOffloadMiddleware):
    """Frozen prefix, one dynamic state message, batched clearing, four cache markers.

    The offload tools are not mounted. The operator cap stays with the parent
    middleware. No model call writes a summary.
    """

    def __init__(
        self,
        run_path: Path,
        memory_file: Path | None = None,
        *,
        inject_memory: bool = False,
        context_length: int | None = None,
        on_model_turn: Any = None,
        stub_stored: bool = False,
        inject_status: bool = False,
        graph: Any = None,
        documents: Sequence[Any] | None = None,
        file_status: dict[str, dict[str, Any]] | None = None,
        context_cap_path: Path | None = None,
        context_cap_key: str | None = None,
        clear_high_tokens: int = DEFAULT_CLEAR_HIGH_TOKENS,
        clear_low_tokens: int = DEFAULT_CLEAR_LOW_TOKENS,
        keep_pairs: int = DEFAULT_KEEP_PAIRS,
        exclude_tools: Sequence[str] | None = None,
        stub_cleared: bool = False,
        package_skills_dir: Path | None = None,
        prefix_skills: Sequence[str] | None = None,
        run_skills_dir: Path | None = None,
    ):
        super().__init__(
            run_path,
            memory_file,
            inject_memory=inject_memory,
            context_length=context_length,
            on_model_turn=on_model_turn,
            stub_stored=stub_stored,
            inject_status=inject_status,
            graph=graph,
            documents=documents,
            file_status=file_status,
            context_cap_path=context_cap_path,
            context_cap_key=context_cap_key or None,
        )
        self.tools = []
        self.clear_high_tokens = max(0, int(clear_high_tokens))
        self.clear_low_tokens = max(0, int(clear_low_tokens))
        self.keep_pairs = max(0, int(keep_pairs))
        self.exclude_tools = frozenset(
            str(item).strip() for item in (exclude_tools or []) if str(item).strip()
        )
        # V5 only: cleared results become stubs. Finding-id tools name
        # read_findings; other tools get a neutral one-line stub. Older
        # builders have no read_findings tool, so their cleared pairs are dropped.
        self.stub_cleared = bool(stub_cleared)
        # Count of stored hand-offs when the current warning was issued, and how
        # many times that warning has been re-issued. Recovered from the warning
        # message when this instance did not issue it.
        self._handoff_baseline: int | None = None
        self._handoff_reissues = 0
        self._previous_tail_id: str | None = None
        self._checkpoint_id: str | None = None
        self._clear_batch = False
        self._last_cleared_ids: list[str] = []
        self._last_clear_cut_id: str | None = None
        # Prompt size at the last clear pass that stayed above the low mark.
        self._stalled_clear_prompt: int | None = None
        self.package_skills_dir = Path(package_skills_dir) if package_skills_dir is not None else None
        self.prefix_skills = tuple(
            skill_slug(item) for item in (prefix_skills or []) if str(item).strip()
        )
        self.run_skills_dir = (
            Path(run_skills_dir) if run_skills_dir is not None else Path(self.run_path) / SKILLS_DIR
        )

    def _state_parts(self, messages: Sequence[BaseMessage] | None = None) -> list[str]:
        """Lines of the single trailing state message. STA-88 adds a draft line here."""
        parts: list[str] = []
        prompt, window, _capped = self._window_numbers()
        status = context_status_line(prompt, window)
        if status:
            parts.append(status)
        if messages:
            open_tokens = open_section_result_tokens(messages)
            if open_tokens:
                parts.append(f"Open-section results: {open_tokens} tokens.")
        if self.inject_status:
            tasks = self._tasks_line()
            if tasks:
                parts.append(tasks)
            graph = self._graph_line()
            if graph:
                parts.append(graph)
            unused = self._unused_nodes_line()
            if unused:
                parts.append(unused)
        draft = self._draft_line()
        if draft:
            parts.append(draft)
        write_line = last_graph_write_line(self.run_path)
        if write_line:
            parts.append(write_line)
        coverage = self._coverage_line()
        if coverage:
            parts.append(coverage)
        memory = self._memory_block()
        if memory:
            parts.append(memory)
        work = render_open_work(self.run_path, graph=self.graph)
        if work:
            parts.append(work)
        latest = latest_handoff(self.run_path)
        if latest is not None:
            parts.append(render_handoff(latest))
        return [part for part in parts if str(part).strip()]

    def _unused_nodes_line(self) -> str:
        if not self.inject_status:
            return ""
        try:
            from graph_building.section_ledger import load_ledger
            from graph_building.unused_nodes import (
                all_sections_closed,
                build_section_index_from_documents,
                build_section_index_from_ledger,
                format_status_unused_line,
                open_section_count,
            )

            ledger = load_ledger(self.run_path)
            section_index = build_section_index_from_ledger(ledger)
            section_index.update(build_section_index_from_documents(self.documents))
            return format_status_unused_line(
                self.graph,
                open_sections=open_section_count(ledger),
                all_sections_done=all_sections_closed(ledger),
                section_index=section_index,
            )
        except Exception:
            return ""

    def _state_text(self, messages: Sequence[BaseMessage] | None = None) -> str:
        return "\n".join(self._state_parts(messages))

    def _place_state(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        """One trailing HumanMessage. Never a cache-marker host."""
        text = self._state_text(messages)
        others = [
            message
            for message in messages
            if getattr(message, "id", None) not in DYNAMIC_TAIL_IDS
        ]
        current = next(
            (message for message in messages if getattr(message, "id", None) == STATE_MESSAGE_ID),
            None,
        )
        already = (
            current is not None
            and bool(messages)
            and messages[-1] is current
            and _as_text(current.content) == text
            and len(others) + 1 == len(messages)
        )
        if already:
            return messages, False
        if not text:
            return others, current is not None or len(others) != len(messages)
        return [*others, HumanMessage(content=text, id=STATE_MESSAGE_ID)], True

    def _place_open_work(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        """Open work lives in the trailing state message."""
        return self._place_state(messages)

    def _coverage_line(self) -> str:
        view = render_ledger_view(self.run_path)
        if view == "No sections.":
            return "Ledger: none."
        if view.startswith("Ledger:"):
            return view
        return "Ledger:\n" + view

    def _log(
        self,
        event: str,
        removed_ids: Sequence[str],
        *,
        kept_count: int,
        handoff: bool | None = None,
        clear_batch: bool | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "event": event,
            "removed_tool_call_ids": [str(item) for item in removed_ids],
            "removed_count": len(list(removed_ids)),
            "kept_count": int(kept_count),
        }
        if handoff is not None:
            payload["handoff"] = bool(handoff)
        if clear_batch is not None:
            payload["clear_batch"] = bool(clear_batch)
        append_event(self.run_path, payload)

    def _stored_handoff_count(self) -> int:
        try:
            payload = load_ledger(self.run_path)
        except LedgerError:
            return 0
        rows = payload.get("handoffs")
        if not isinstance(rows, list):
            return 0
        return sum(1 for item in rows if isinstance(item, dict))

    def _stamp_warning(self, messages: list[BaseMessage], *, reissues: int) -> list[BaseMessage]:
        count = self._stored_handoff_count()
        self._handoff_baseline = count
        self._handoff_reissues = reissues
        open_tokens = open_section_result_tokens(messages)
        content = WARNING_TEXT
        if open_tokens:
            content = f"{WARNING_TEXT}\nOpen-section results: {open_tokens} tokens."
        warning = HumanMessage(
            content=content,
            id=WARNING_ID,
            additional_kwargs={"handoff_count": count, "reissues": reissues},
        )
        kept = [message for message in messages if getattr(message, "id", None) != WARNING_ID]
        return [*kept, warning]

    def _recall_warning(self, message: BaseMessage) -> tuple[int, int]:
        if self._handoff_baseline is not None:
            return int(self._handoff_baseline), int(self._handoff_reissues)
        kwargs = getattr(message, "additional_kwargs", None) or {}
        if "handoff_count" in kwargs:
            try:
                self._handoff_baseline = int(kwargs["handoff_count"])
            except (TypeError, ValueError):
                self._handoff_baseline = self._stored_handoff_count()
        else:
            self._handoff_baseline = self._stored_handoff_count()
        if "reissues" in kwargs:
            try:
                self._handoff_reissues = int(kwargs["reissues"])
            except (TypeError, ValueError):
                self._handoff_reissues = 0
        return int(self._handoff_baseline), int(self._handoff_reissues)

    def _clear_warning_state(self) -> None:
        self._handoff_baseline = None
        self._handoff_reissues = 0

    def _clear_pairs(self, messages: Sequence[BaseMessage]) -> tuple[list[BaseMessage], list[str]]:
        return clear_old_tool_pairs(
            messages,
            keep_pairs=self.keep_pairs,
            exclude_tools=self.exclude_tools,
            stub=self.stub_cleared,
        )

    def _clear_closed_sections(
        self, messages: Sequence[BaseMessage]
    ) -> tuple[list[BaseMessage], list[str]]:
        if not self.stub_cleared:
            return list(messages), []
        return clear_closed_section_results(
            messages,
            exclude_tools=self.exclude_tools,
            stub=True,
        )

    def _kept_pair_messages(
        self, messages: Sequence[BaseMessage]
    ) -> tuple[list[BaseMessage], list[str]]:
        return kept_pair_messages(messages, keep_pairs=self.keep_pairs)

    def _reset(self, messages: Sequence[BaseMessage]) -> tuple[list[BaseMessage], list[str], int]:
        tail, kept_ids = self._kept_pair_messages(messages)
        kept_set = set(kept_ids)
        removed = [call_id for call_id in _all_call_ids(messages) if call_id not in kept_set]
        kept: list[BaseMessage] = []
        for message in messages:
            if isinstance(message, SystemMessage):
                kept.append(message.model_copy())
        kept.append(_task_with_continuation(_task_message(messages)))
        kept.extend(tail)
        return kept, removed, len(kept_ids)

    def _note_clear_batch(self, removed: Sequence[str], cut_id: str | None) -> None:
        self._clear_batch = True
        self._last_cleared_ids = [str(item) for item in removed]
        self._last_clear_cut_id = cut_id

    def _compact(self, messages: Sequence[BaseMessage], *, handoff: bool) -> tuple[list[BaseMessage], bool]:
        baseline = int(self._handoff_baseline or 0)
        reissues = int(self._handoff_reissues)
        reset, removed, kept_count = self._reset(messages)
        self._log("context_compacted", removed, kept_count=kept_count, handoff=handoff)
        if not handoff:
            append_event(
                self.run_path,
                {
                    "event": "handoff_missing",
                    "retries": reissues,
                    "handoff_count": baseline,
                },
            )
        self._clear_warning_state()
        self._previous_tail_id = None
        self._note_clear_batch(removed, None)
        return reset, True

    def _on_reset(
        self, messages: list[BaseMessage], edited: bool
    ) -> tuple[list[BaseMessage], bool]:
        del edited
        messages = self._stamp_warning(messages, reissues=0)
        return messages, True

    def _clear_if_high(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        prompt, window, _capped = self._window_numbers()
        edited = False
        high, low = clear_bounds(window, self.clear_high_tokens, self.clear_low_tokens)
        stalled = self._stalled_clear_prompt
        if prompt is None or prompt < high:
            self._stalled_clear_prompt = None
        if (
            prompt is not None
            and prompt >= high
            and (stalled is None or prompt - stalled >= CLEAR_REFIRE_GROWTH_TOKENS)
        ):
            before_tokens = sum(message_token_estimate(m) for m in messages)
            messages, removed, cut_id = clear_to_low_mark(
                messages,
                prompt_tokens=prompt,
                low_tokens=low,
                keep_pairs=self.keep_pairs,
                exclude_tools=self.exclude_tools,
                stub=self.stub_cleared,
            )
            if removed:
                kept_full = sum(
                    1
                    for call_id, _name in _complete_pairs(messages)
                    if not _result_is_stub(messages, call_id)
                )
                self._log(
                    "context_cleared",
                    removed,
                    kept_count=kept_full,
                    clear_batch=True,
                )
                self._note_clear_batch(removed, cut_id)
                edited = True
                saved = before_tokens - sum(message_token_estimate(m) for m in messages)
                self._stalled_clear_prompt = prompt if prompt - saved > low else None
        if prompt is None:
            return messages, edited
        reset_at = reset_trigger_tokens(window)
        if reset_at is not None and prompt >= reset_at:
            return self._on_reset(messages, edited)
        return messages, edited

    def _edit(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        self._clear_batch = False
        self._last_cleared_ids = []
        self._last_clear_cut_id = None
        warning = next(
            (message for message in messages if getattr(message, "id", None) == WARNING_ID),
            None,
        )
        if warning is not None:
            baseline, reissues = self._recall_warning(warning)
            if self._stored_handoff_count() > baseline:
                return self._compact(messages, handoff=True)
            if reissues < HANDOFF_RETRY_TURNS:
                return self._stamp_warning(messages, reissues=reissues + 1), True
            return self._compact(messages, handoff=False)
        return self._clear_if_high(messages)

    def _arm_cache_breakpoints(self, messages: list[BaseMessage]) -> None:
        if self._clear_batch:
            checkpoint = checkpoint_host_before_cut(messages, self._cache_cut_id)
            self._checkpoint_id = checkpoint or opening_cache_host_id(messages)
        ids, new_tail = assemble_cache_markers(
            messages,
            previous_ids=self._cache_breakpoint_ids,
            previous_tail_id=self._previous_tail_id,
            checkpoint_id=self._checkpoint_id,
            cut_id=self._cache_cut_id,
        )
        self._previous_tail_id = new_tail
        self._cache_breakpoint_ids = ids
        set_kb_cache_breakpoint(tuple(ids))

    def _publish_cache_log(self, messages: list[BaseMessage]) -> None:
        ids = list(self._cache_breakpoint_ids)
        payload: dict[str, Any] = {
            "cache_marker_ids": ids,
            "cache_marker_count": len(ids),
            "cache_marker_offsets": marker_token_offsets(messages, ids),
            "cache_clear_batch": bool(self._clear_batch),
        }
        if self._clear_batch:
            payload["cache_cleared_ids"] = list(self._last_cleared_ids)
        set_cache_turn_log(payload)

    def _tool_result_message(
        self,
        result: Any,
        *,
        call_id: str,
        tool_name: str,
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
            if isinstance(message, ToolMessage) and _tool_name(message) == tool_name:
                return message
        return None

    def before_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        if self.on_model_turn is not None:
            self.on_model_turn()
        messages, edited = self._edit(_state_messages(state))
        if edited and self._last_clear_cut_id:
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
            return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *placed]}
        return None

    def _skill_catalog(self) -> dict[str, dict[str, Any]]:
        if self.package_skills_dir is None and not self.run_skills_dir.is_dir():
            return {}
        return load_skill_catalog(self.package_skills_dir, self.run_skills_dir)

    def model_facing_tools(self, tools: Sequence[Any] | None) -> list[Any]:
        """Registered tools the model should see: in-view plus unlocked, stable order."""
        catalog = self._skill_catalog()
        gated = gated_tool_names(catalog)
        if not gated:
            return list(tools or [])
        unlocked = unlocked_name_set(
            load_unlocked_tools(self.run_path),
            catalog,
            prefix_skills=self.prefix_skills,
        )
        return model_facing_tools(tools, gated=gated, unlocked=unlocked)

    def _record_request_size(self, request: Any, tools: Sequence[Any]) -> None:
        messages = list(getattr(request, "messages", None) or [])
        estimates = estimate_lead_request_size(
            messages,
            tools,
            system_text=_request_system_text(request),
        )
        merge_cache_turn_log({"estimated_tokens": estimates})

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        tools = list(getattr(request, "tools", None) or [])
        visible = self.model_facing_tools(tools)
        outgoing = request
        if [registered_tool_name(item) for item in visible] != [
            registered_tool_name(item) for item in tools
        ]:
            override = getattr(request, "override", None)
            if callable(override):
                outgoing = override(tools=visible)
            tools = visible
        else:
            tools = visible
        self._record_request_size(outgoing, tools)
        return handler(outgoing)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        tools = list(getattr(request, "tools", None) or [])
        visible = self.model_facing_tools(tools)
        outgoing = request
        if [registered_tool_name(item) for item in visible] != [
            registered_tool_name(item) for item in tools
        ]:
            override = getattr(request, "override", None)
            if callable(override):
                outgoing = override(tools=visible)
            tools = visible
        else:
            tools = visible
        self._record_request_size(outgoing, tools)
        return await handler(outgoing)
