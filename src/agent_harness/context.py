"""V7 shared context middleware (kernel, ADR-0001 layer 0).

Both V7 leads mount this class. Agent packages inject ``HandoffPolicy``,
``StatePanel``, ``CommittedWriteTools``, and ``ClosedWork``. Stage 1 calls
the existing ``clear_closed_section_results``; stage 2 is high-mark
``clear_to_low_mark``; stage 3 is a code-written ledger handoff at 80%.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from agent_harness.context_clear import (
    DEFAULT_CACHE_READ_RATIO,
    DEFAULT_CACHE_WRITE_RATIO,
    DEFAULT_CLEAR_HIGH_TOKENS,
    DEFAULT_CLEAR_LOW_TOKENS,
    DEFAULT_CLEAR_MIN_GROWTH_TOKENS,
    DEFAULT_KEEP_PAIRS,
    DYNAMIC_TAIL_IDS,
    STATE_MESSAGE_ID,
    CoversFn,
    StubRenderer,
    all_call_ids,
    LEDGER_READ_TOOLS,
    stub_older_same_tool_results,
    message_positions,
    assemble_cache_markers,
    breakpoints_before_cut,
    checkpoint_host_before_cut,
    clear_bounds,
    clear_closed_section_results,
    clear_to_low_mark,
    complete_tool_pairs,
    estimate_lead_request_size,
    estimate_turns_left,
    fit_to_window,
    first_changed_message_id,
    is_trimmed_result,
    kept_pair_messages,
    kept_result_budget_tokens,
    marker_token_offsets,
    message_text,
    opening_cache_host_id,
    request_total_tokens,
    reset_trigger_tokens,
    result_is_stub,
    stage1_should_fire,
    state_messages,
    task_message,
    task_with_continuation,
    tokens_after_edit_point,
    tokens_of_results,
    trim_tool_results,
)
from agent_harness.duplicate_results import point_duplicate, reconcile_pointers
from agent_harness.prompt_cache import set_kb_cache_breakpoint
from run_records.log import append_event


class HandoffPolicy(Protocol):
    """Code-written ledger handoff used at the 80% reset."""

    def write(self) -> None: ...


class StatePanel(Protocol):
    """Trailing state, frozen prefix, window, and request-size side effects."""

    def parts(self, messages: Sequence[BaseMessage] | None = None) -> list[str]: ...

    def window_numbers(self) -> tuple[int | None, int | None, bool]: ...

    def place_prefix(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]: ...

    def reset_prefix(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]: ...

    def model_facing_tools(self, tools: Sequence[Any] | None) -> list[Any]: ...

    def publish_cache_log(self, payload: dict[str, Any]) -> None: ...

    def merge_request_size(self, estimates: dict[str, int]) -> None: ...

    def set_turn_hint(self, turn: int, *, prompt_tokens: int | None = None) -> None: ...


class CommittedWriteTools(Protocol):
    """Committed writes (propose_tree / decide / write_report) and their call arguments."""

    names: frozenset[str]

    def wrap(self, request: Any, handler: Any) -> Any: ...

    async def awrap(self, request: Any, handler: Any) -> Any: ...

    # True: ``at_clear`` also runs in any clear batch (a trim-only one too), after the edit
    # of the turn, as the reasoning lead always did. False: only inside the high-mark clear
    # pass, after ``clear_to_low_mark`` removed something (the builder lead).
    stubs_in_any_clear_batch: bool

    def at_clear(
        self, messages: list[BaseMessage], *, keep_pairs: int
    ) -> tuple[list[BaseMessage], list[str]]:
        """Stub or shorten committed writes inside a clear batch. Returns the call ids changed."""
        ...


@dataclass(frozen=True, slots=True)
class ClosedWork:
    """Closed ids, open count, turns per closed item, and the stub renderer."""

    closed_ids: Callable[[], Set[str]]
    open_count: Callable[[], int]
    turns_per_closed: Callable[[], Sequence[int]]
    stub_renderer: StubRenderer
    covers: CoversFn
    result_tools: frozenset[str]


class ContextEditingMiddleware(AgentMiddleware):
    """One V7 lead middleware: batched close-clear, high-mark clear, 80% reset."""

    def __init__(
        self,
        run_path: Path,
        *,
        handoff: HandoffPolicy,
        state_panel: StatePanel,
        committed_writes: CommittedWriteTools,
        closed_work: ClosedWork,
        cache_read_ratio: float = DEFAULT_CACHE_READ_RATIO,
        cache_write_ratio: float = DEFAULT_CACHE_WRITE_RATIO,
        context_length: int | None = None,
        clear_high_tokens: int = DEFAULT_CLEAR_HIGH_TOKENS,
        clear_low_tokens: int = DEFAULT_CLEAR_LOW_TOKENS,
        clear_min_growth_tokens: int = DEFAULT_CLEAR_MIN_GROWTH_TOKENS,
        keep_pairs: int = DEFAULT_KEEP_PAIRS,
        exclude_tools: Sequence[str] | None = None,
        pointer_tools: Sequence[str] = (),
        result_hooks: Sequence[Callable[[Any, Any], Any]] = (),
        on_model_turn: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.run_path = Path(run_path)
        self.handoff = handoff
        self.state_panel = state_panel
        self.committed_writes = committed_writes
        self.closed_work = closed_work
        self.cache_read_ratio = float(cache_read_ratio)
        self.cache_write_ratio = float(cache_write_ratio)
        self.context_length = int(context_length) if context_length else None
        self.clear_high_tokens = max(0, int(clear_high_tokens))
        self.clear_low_tokens = max(0, int(clear_low_tokens))
        self.clear_min_growth_tokens = max(0, int(clear_min_growth_tokens))
        self.keep_pairs = max(0, int(keep_pairs))
        self.exclude_tools = frozenset(
            str(item).strip() for item in (exclude_tools or []) if str(item).strip()
        )
        self.pointer_tools = frozenset(
            str(item).strip() for item in pointer_tools if str(item).strip()
        )
        # (request, result) -> result, applied to every tool result before the identical-result pointer.
        self.result_hooks = tuple(result_hooks)
        self.on_model_turn = on_model_turn
        self.stub_cleared = True
        self._previous_tail_id: str | None = None
        self._checkpoint_id: str | None = None
        self._clear_batch = False
        self._last_cleared_ids: list[str] = []
        self._last_clear_cut_id: str | None = None
        self._cache_breakpoint_ids: list[str] = []
        self._cache_log_payload: dict[str, Any] | None = None
        self._cache_cut_id: str | None = None
        self._stage1_fired = False
        self._fixed_tokens = 0
        # Request size right after the last stage-2 clear (hysteresis baseline).
        self._last_clear_after_tokens: int | None = None
        # call id -> trimmed text. A result trimmed once is trimmed to the same
        # bytes on every later request, so cached prefixes never change.
        self._trimmed_texts: dict[str, str] = {}

    def set_turn_hint(self, turn: int, *, prompt_tokens: int | None = None) -> None:
        self.state_panel.set_turn_hint(turn, prompt_tokens=prompt_tokens)

    def _window_numbers(self) -> tuple[int | None, int | None, bool]:
        return self.state_panel.window_numbers()

    def _log(
        self,
        event: str,
        removed_ids: Sequence[str],
        *,
        kept_count: int,
        handoff: bool | None = None,
        clear_batch: bool | None = None,
        stage: int | None = None,
        tokens_before: int | None = None,
        tokens_after: int | None = None,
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
        if stage is not None:
            payload["stage"] = int(stage)
        if tokens_before is not None:
            payload["tokens_before"] = int(tokens_before)
        if tokens_after is not None:
            payload["tokens_after"] = int(tokens_after)
        append_event(self.run_path, payload)

    def _note_clear_batch(self, removed: Sequence[str], cut_id: str | None) -> None:
        self._clear_batch = True
        if removed:
            seen = set(self._last_cleared_ids)
            for call_id in removed:
                text = str(call_id)
                if text and text not in seen:
                    self._last_cleared_ids.append(text)
                    seen.add(text)
        if cut_id and self._last_clear_cut_id is None:
            self._last_clear_cut_id = cut_id

    def _kept_count(self, messages: Sequence[BaseMessage]) -> int:
        return sum(
            1
            for call_id, _name in complete_tool_pairs(messages)
            if not result_is_stub(messages, call_id)
        )

    def _clear_closed_sections(
        self, messages: Sequence[BaseMessage]
    ) -> tuple[list[BaseMessage], list[str]]:
        return clear_closed_section_results(
            messages,
            exclude_tools=self.exclude_tools,
            stub=True,
            closed_ids=self.closed_work.closed_ids(),
            stub_renderer=self.closed_work.stub_renderer,
            covers=self.closed_work.covers,
            result_tools=self.closed_work.result_tools,
        )

    def _stage1(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]:
        self._stage1_fired = False
        turns_left = estimate_turns_left(
            self.closed_work.open_count(),
            self.closed_work.turns_per_closed(),
        )
        if turns_left is None:
            return messages, False
        proposed, removed = self._clear_closed_sections(messages)
        if not removed:
            return messages, False
        cut_id = first_changed_message_id(messages, proposed)
        cleared = tokens_of_results(messages, removed)
        after = tokens_after_edit_point(messages, cut_id)
        if not stage1_should_fire(
            tokens_cleared=cleared,
            est_turns_left=turns_left,
            tokens_after_edit_point=after,
            cache_read_ratio=self.cache_read_ratio,
            cache_write_ratio=self.cache_write_ratio,
        ):
            return messages, False
        self._log(
            "context_cleared",
            removed,
            kept_count=self._kept_count(proposed),
            clear_batch=True,
            stage=1,
        )
        self._note_clear_batch(removed, cut_id)
        self._stage1_fired = True
        return proposed, True

    def _on_reset(
        self, messages: list[BaseMessage], edited: bool
    ) -> tuple[list[BaseMessage], bool]:
        del edited
        self.handoff.write()
        return self._compact(messages, handoff=True)

    def _reset(
        self, messages: Sequence[BaseMessage]
    ) -> tuple[list[BaseMessage], list[str], int]:
        tail, kept_ids = kept_pair_messages(messages, keep_pairs=self.keep_pairs)
        tail, _trimmed = trim_tool_results(
            tail, max_result_tokens=self._kept_result_budget()
        )
        kept_set = set(kept_ids)
        removed = [call_id for call_id in all_call_ids(messages) if call_id not in kept_set]
        kept: list[BaseMessage] = []
        for message in messages:
            if isinstance(message, SystemMessage):
                kept.append(message.model_copy())
        kept.append(task_with_continuation(task_message(messages)))
        kept.extend(self.state_panel.reset_prefix(messages))
        kept.extend(tail)
        return kept, removed, len(kept_ids)

    def _remember_trims(
        self, before: Sequence[BaseMessage], after: Sequence[BaseMessage]
    ) -> None:
        old_text = {
            str(getattr(m, "tool_call_id", "") or ""): message_text(m.content)
            for m in before
            if isinstance(m, ToolMessage)
        }
        for new in after:
            if not isinstance(new, ToolMessage):
                continue
            text = message_text(new.content)
            call_id = str(getattr(new, "tool_call_id", "") or "")
            if call_id in old_text and is_trimmed_result(text) and text != old_text[call_id]:
                self._trimmed_texts.setdefault(call_id, text)

    def _replay_trims(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        out = list(messages)
        if not self._trimmed_texts:
            return out
        for index, message in enumerate(out):
            if not isinstance(message, ToolMessage):
                continue
            text = self._trimmed_texts.get(str(getattr(message, "tool_call_id", "") or ""))
            current = message_text(message.content)
            if text is not None and text != current and not is_trimmed_result(current):
                out[index] = message.model_copy(update={"content": text})
        return out

    def _kept_result_budget(self) -> int:
        """Token budget of one kept tool result (low mark shared by the kept pairs)."""
        _prompt, window, _capped = self._window_numbers()
        return kept_result_budget_tokens(window, self.clear_low_tokens, self.keep_pairs)

    def set_request_overhead(self, system_text: str, tools: Sequence[Any]) -> None:
        """Measure system prompt and tools before the first ``before_model``."""
        fixed = estimate_lead_request_size([], tools, system_text=system_text)
        self._fixed_tokens = fixed["system"] + fixed["tools"]

    def _estimated_request_tokens(self, messages: Sequence[BaseMessage]) -> int:
        return request_total_tokens(messages, self._fixed_tokens)

    def _compact(
        self, messages: Sequence[BaseMessage], *, handoff: bool
    ) -> tuple[list[BaseMessage], bool]:
        reset, removed, kept_count = self._reset(messages)
        self._log("context_compacted", removed, kept_count=kept_count, handoff=handoff)
        self._last_clear_after_tokens = None
        self._previous_tail_id = None
        self._note_clear_batch(removed, None)
        return reset, True

    def _clear_pass(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Runs only in the high-mark clear batch, never on an ordinary turn.

        Superseded ``read_ledger`` results become stubs (the newest stays as it was),
        then the arguments of completed calls older than the kept pairs are cut.
        The cache cut moves to the earliest message this pass changed.
        """
        entry = list(messages)
        removed: list[str] = []
        stubbed, superseded = stub_older_same_tool_results(
            messages,
            LEDGER_READ_TOOLS,
            stub_renderer=self.closed_work.stub_renderer,
        )
        if superseded:
            removed = list(superseded)
            messages = stubbed
        cut_ids: list[str] = []
        if not self.committed_writes.stubs_in_any_clear_batch:
            shortened, cut_ids = self.committed_writes.at_clear(messages, keep_pairs=self.keep_pairs)
        if cut_ids:
            append_event(
                self.run_path,
                {"event": "args_shortened", "call_ids": list(cut_ids), "count": len(cut_ids)},
            )
            messages = shortened
        if not removed and not cut_ids:
            return messages
        cut = first_changed_message_id(entry, messages)
        self._note_clear_batch(removed, None)
        if cut:
            positions = message_positions(entry)
            current = self._last_clear_cut_id
            if current is None or positions.get(cut, len(entry)) < positions.get(current, len(entry)):
                self._last_clear_cut_id = cut
        return messages

    def _clear_if_high(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]:
        billed, window, _capped = self._window_numbers()
        # The billed prompt is one turn late and misses results not sent yet.
        prompt = max(billed or 0, self._estimated_request_tokens(messages))
        edited = False
        high, low = clear_bounds(window, self.clear_high_tokens, self.clear_low_tokens)
        # STA-496: after a clear the request must grow by the minimum again, else a
        # protected floor at the high mark re-clears every turn and busts the cache.
        # A clear that left the request above the low mark found little to free (a
        # protected floor): the next one must be worth a cache bust, so it needs a
        # whole high-low band of growth, not just the minimum.
        last_after = self._last_clear_after_tokens
        needed = self.clear_min_growth_tokens
        if last_after is not None and last_after > low:
            needed = max(needed, high - low)
        regrown = last_after is None or prompt >= last_after + needed
        if prompt >= high and regrown:
            messages, removed, cut_id = clear_to_low_mark(
                messages,
                prompt_tokens=prompt,
                low_tokens=low,
                keep_pairs=self.keep_pairs,
                exclude_tools=self.exclude_tools,
                stub=True,
                closed_ids=self.closed_work.closed_ids(),
            )
            if removed:
                self._log(
                    "context_cleared",
                    removed,
                    kept_count=self._kept_count(messages),
                    clear_batch=True,
                    stage=2,
                    tokens_before=prompt,
                    tokens_after=self._estimated_request_tokens(messages),
                )
                self._note_clear_batch(removed, cut_id)
                edited = True
                messages = self._clear_pass(messages)
            if self._estimated_request_tokens(messages) > low:
                # The kept pairs count against the low mark: bound them.
                bounded, trimmed = trim_tool_results(
                    messages, max_result_tokens=self._kept_result_budget()
                )
                if trimmed:
                    self._log(
                        "context_cleared",
                        trimmed,
                        kept_count=self._kept_count(bounded),
                        clear_batch=True,
                        stage=2,
                        tokens_before=prompt,
                        tokens_after=self._estimated_request_tokens(bounded),
                    )
                    self._note_clear_batch(
                        trimmed, first_changed_message_id(messages, bounded)
                    )
                    messages = bounded
                    edited = True
            # Edited or not, a pass at this size counts: the floor may sit above the low mark.
            self._last_clear_after_tokens = self._estimated_request_tokens(messages)
        reset_at = reset_trigger_tokens(window)
        if reset_at is not None and prompt >= reset_at:
            return self._on_reset(messages, edited)
        return messages, edited

    def _enforce_window(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]:
        """Never hand the model a request at or above the window."""
        _billed, window, _capped = self._window_numbers()
        if not window:
            return messages, False
        fitted, trimmed = fit_to_window(
            messages,
            window=window,
            overhead_tokens=self._fixed_tokens,
            max_result_tokens=self._kept_result_budget(),
        )
        if not trimmed:
            return messages, False
        self._log(
            "context_trimmed",
            trimmed,
            kept_count=self._kept_count(fitted),
            clear_batch=True,
        )
        self._note_clear_batch(trimmed, first_changed_message_id(messages, fitted))
        return fitted, True

    def _edit(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        self._clear_batch = False
        self._last_cleared_ids = []
        self._last_clear_cut_id = None
        messages, edited = self._stage1(messages)
        high_messages, high_edited = self._clear_if_high(messages)
        return high_messages, edited or high_edited

    def _place_state(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        text = "\n".join(
            part for part in self.state_panel.parts(messages) if str(part).strip()
        )
        others = [
            message
            for message in messages
            if getattr(message, "id", None) not in DYNAMIC_TAIL_IDS
        ]
        current = next(
            (
                message
                for message in messages
                if getattr(message, "id", None) == STATE_MESSAGE_ID
            ),
            None,
        )
        already = (
            current is not None
            and bool(messages)
            and messages[-1] is current
            and message_text(current.content) == text
            and len(others) + 1 == len(messages)
        )
        if already:
            return messages, False
        if not text:
            return others, current is not None or len(others) != len(messages)
        return [*others, HumanMessage(content=text, id=STATE_MESSAGE_ID)], True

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

    def _apply_cache_context(self) -> None:
        # LangGraph runs before_model and the model node in separate context
        # copies, so the ContextVars must be set here, inside wrap_model_call.
        set_kb_cache_breakpoint(tuple(self._cache_breakpoint_ids))
        if self._cache_log_payload is not None:
            self.state_panel.publish_cache_log(dict(self._cache_log_payload))

    def _build_cache_log(self, messages: list[BaseMessage]) -> None:
        ids = list(self._cache_breakpoint_ids)
        payload: dict[str, Any] = {
            "cache_marker_ids": ids,
            "cache_marker_count": len(ids),
            "cache_marker_offsets": marker_token_offsets(messages, ids),
            "cache_clear_batch": bool(self._clear_batch),
        }
        if self._clear_batch:
            payload["cache_cleared_ids"] = list(self._last_cleared_ids)
        if self._stage1_fired:
            payload["cache_stage1"] = True
        self._cache_log_payload = payload

    def _request_system_text(self, request: Any) -> str:
        system = getattr(request, "system_message", None)
        if system is None:
            system = getattr(request, "system_prompt", None)
        if isinstance(system, SystemMessage):
            return message_text(system.content)
        if isinstance(system, str):
            return system
        return ""

    def _guard_request(self, request: Any, tools: Sequence[Any]) -> Any:
        """Exact last check on the outgoing request: trim or raise, never overflow."""
        _billed, window, _capped = self._window_numbers()
        original = list(getattr(request, "messages", None) or [])
        messages = self._replay_trims(original)
        system_text = self._request_system_text(request)
        self.set_request_overhead(system_text, tools)
        fitted, trimmed = messages, []
        if window:
            fitted, trimmed = fit_to_window(
                messages,
                window=window,
                overhead_tokens=self._fixed_tokens,
                max_result_tokens=self._kept_result_budget(),
            )
        fitted, _ = reconcile_pointers(messages, fitted)
        self._remember_trims(messages, fitted)
        if fitted == original:
            return request
        if trimmed:
            self._log(
                "context_trimmed",
                trimmed,
                kept_count=self._kept_count(fitted),
                clear_batch=True,
            )
        override = getattr(request, "override", None)
        return override(messages=fitted) if callable(override) else request

    def _record_request_size(self, request: Any, tools: Sequence[Any]) -> None:
        messages = list(getattr(request, "messages", None) or [])
        estimates = estimate_lead_request_size(
            messages,
            tools,
            system_text=self._request_system_text(request),
        )
        self.state_panel.merge_request_size(estimates)

    def _after_tool(self, request: Any, result: Any) -> None:
        """Optional observer: a committed-write object that tracks tool calls defines ``after_tool``."""
        observer = getattr(self.committed_writes, "after_tool", None)
        if observer is not None:
            observer(request, result)

    def _point(self, request: Any, result: Any) -> Any:
        for hook in self.result_hooks:
            result = hook(request, result)
        return point_duplicate(request, result, tools=self.pointer_tools, run_path=self.run_path)

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        result = self.committed_writes.wrap(request, handler)
        self._after_tool(request, result)
        return self._point(request, result)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        result = await self.committed_writes.awrap(request, handler)
        self._after_tool(request, result)
        return self._point(request, result)

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        tools = list(getattr(request, "tools", None) or [])
        visible = self.state_panel.model_facing_tools(tools)
        outgoing = request
        if [getattr(item, "name", None) for item in visible] != [
            getattr(item, "name", None) for item in tools
        ]:
            override = getattr(request, "override", None)
            if callable(override):
                outgoing = override(tools=visible)
            tools = visible
        outgoing = self._guard_request(outgoing, tools)
        self._apply_cache_context()
        self._record_request_size(outgoing, tools)
        return handler(outgoing)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        tools = list(getattr(request, "tools", None) or [])
        visible = self.state_panel.model_facing_tools(tools)
        outgoing = request
        if [getattr(item, "name", None) for item in visible] != [
            getattr(item, "name", None) for item in tools
        ]:
            override = getattr(request, "override", None)
            if callable(override):
                outgoing = override(tools=visible)
            tools = visible
        outgoing = self._guard_request(outgoing, tools)
        self._apply_cache_context()
        self._record_request_size(outgoing, tools)
        return await handler(outgoing)

    def before_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        del runtime
        if self.on_model_turn is not None:
            self.on_model_turn()
        incoming = state_messages(state)
        replayed = self._replay_trims(incoming)
        replay_edited = replayed != list(incoming)
        messages, edited = self._edit(replayed)
        edited = edited or replay_edited
        if self._clear_batch and self.committed_writes.stubs_in_any_clear_batch:
            stubbed, stubbed_ids = self.committed_writes.at_clear(messages, keep_pairs=self.keep_pairs)
            if stubbed_ids:
                self._note_clear_batch([], first_changed_message_id(messages, stubbed))
                messages = stubbed
                edited = True
        messages, guarded = self._enforce_window(messages)
        edited = edited or guarded
        # After every pass above: no pointer may name a body that a pass removed.
        reconciled, pointers_changed = reconcile_pointers(replayed, messages)
        if pointers_changed:
            self._note_clear_batch([], first_changed_message_id(messages, reconciled))
            messages = reconciled
            edited = True
        self._remember_trims(replayed, messages)
        if edited and self._last_clear_cut_id:
            self._cache_cut_id = self._last_clear_cut_id
            self._cache_breakpoint_ids = breakpoints_before_cut(
                messages,
                self._cache_breakpoint_ids,
                self._cache_cut_id,
            )
        elif edited:
            self._cache_cut_id = None
        placed, prefix_changed = self.state_panel.place_prefix(messages)
        placed, state_changed = self._place_state(placed)
        self._arm_cache_breakpoints(placed)
        self._build_cache_log(placed)
        self._cache_cut_id = None
        if edited or prefix_changed or state_changed:
            return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *placed]}
        return None


def context_editing_kwargs(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Shared V7 constructor kwargs from the ``context_editing`` config block."""
    raw = config.get("context_editing") if isinstance(config, Mapping) else None
    block = raw if isinstance(raw, dict) else {}
    kwargs: dict[str, Any] = {
        "clear_high_tokens": int(block.get("clear_high_tokens") or DEFAULT_CLEAR_HIGH_TOKENS),
        "clear_low_tokens": int(block.get("clear_low_tokens") or DEFAULT_CLEAR_LOW_TOKENS),
        "clear_min_growth_tokens": int(
            DEFAULT_CLEAR_MIN_GROWTH_TOKENS
            if block.get("clear_min_growth_tokens") is None
            else block["clear_min_growth_tokens"]
        ),
        "keep_pairs": (
            DEFAULT_KEEP_PAIRS
            if block.get("keep_pairs") is None
            else int(block["keep_pairs"])
        ),
        "cache_read_ratio": float(
            block.get("cache_read_ratio")
            if block.get("cache_read_ratio") is not None
            else DEFAULT_CACHE_READ_RATIO
        ),
        "cache_write_ratio": float(
            block.get("cache_write_ratio")
            if block.get("cache_write_ratio") is not None
            else DEFAULT_CACHE_WRITE_RATIO
        ),
    }
    exclude = block.get("exclude_tools")
    if isinstance(exclude, list):
        kwargs["exclude_tools"] = exclude
    return kwargs
