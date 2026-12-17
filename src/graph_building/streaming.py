"""Stream completed agent updates (not token chunks) into the progress logger."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import HumanMessage

from agent_harness.duplicate_results import logged_tool_body
from graph_building.control import (
    RunStopped,
    is_cooperative_stop,
    raise_if_checkpoint_stop,
    raise_if_stopped,
    stop_mode,
)
from graph_building.cost import CostLimitReached
from graph_building.progress import message_text
from graph_building.thread_state import save_messages
from ecgpipeline.step_records import append_messages, in_job_work, mark_started, standalone_work_dir

LEAD_STEP_ID = "lead"


def _persist_thread(run_path: Path | None, messages: list[Any]) -> None:
    if run_path is None:
        return
    try:
        save_messages(run_path, messages)
    except Exception:
        pass


def run_agent_streaming(
    agent: Any,
    task: str,
    progress_logger: Any | None = None,
    run_path: Path | None = None,
    messages: list[Any] | None = None,
    persist_messages: bool = True,
    keep_accumulated: bool = False,
    max_lead_calls: int | None = None,
    checkpoint_stop_at_turn: bool = False,
    raise_if_abort: Callable[[], None] | None = None,
    stop_after_tool: Callable[[str, Any], bool] | None = None,
) -> dict[str, Any]:
    """Invoke `create_agent` with `stream_mode='updates'` and return messages.

    Workers pass ``persist_messages=False`` so only the lead writes
    ``messages.json``. ``max_lead_calls``, ``checkpoint_stop_at_turn``, and
    ``raise_if_abort`` default off so existing callers keep today's loop.
    Cooperative stop files named ``checkpoint`` or ``end_of_turn`` are the
    same turn-boundary stop when ``checkpoint_stop_at_turn`` is on.
    """
    thread: list[Any] = list(messages) if messages else [HumanMessage(content=task)]
    # Item 8: the lead's own messages and reasoning text, one transcript. A case B run keeps it in
    # its attempt's ``work/steps``; a standalone builder lead (the one that persists messages) in
    # ``<run_dir>/work/steps``.
    steps_dir: Path | None = None
    if run_path is not None:
        if in_job_work(run_path):
            steps_dir = Path(run_path)
        elif persist_messages:
            steps_dir = standalone_work_dir(run_path)
    record_lead = steps_dir is not None
    if record_lead:
        mark_started(steps_dir, LEAD_STEP_ID)
        append_messages(steps_dir, LEAD_STEP_ID, thread)
    final_state: dict[str, Any] = {"messages": thread}
    seen_ids: set[str] = set()
    lead_calls = 0
    capped = False
    pending_tools = False
    for message in thread:
        msg_id = getattr(message, "id", None)
        if isinstance(msg_id, str) and msg_id:
            seen_ids.add(msg_id)

    stream_kwargs: dict[str, Any] = {}
    if max_lead_calls is not None:
        cap = max(1, int(max_lead_calls))
        stream_kwargs["config"] = {"recursion_limit": max(cap * 8, 16)}
    elif checkpoint_stop_at_turn:
        # V7 has no lead-call cap. LangGraph still needs a finite step
        # ceiling; 2**31-1 is the 32-bit int max, not a quality parameter.
        stream_kwargs["config"] = {"recursion_limit": 2**31 - 1}

    try:
        for update in agent.stream(
            {"messages": thread},
            stream_mode="updates",
            **stream_kwargs,
        ):
            raise_if_stopped(run_path)
            if raise_if_abort is not None:
                raise_if_abort()
            if not isinstance(update, dict):
                continue
            turn_finished = False
            for _node, payload in update.items():
                if not isinstance(payload, dict):
                    continue
                incoming = payload.get("messages") or []
                for message in incoming:
                    msg_type = getattr(message, "type", None)
                    if str(msg_type or "").lower() in {"remove", "remover"}:
                        continue
                    msg_id = getattr(message, "id", None)
                    if isinstance(msg_id, str) and msg_id:
                        if msg_id in seen_ids:
                            continue
                        seen_ids.add(msg_id)
                    thread.append(message)
                    if record_lead:
                        append_messages(steps_dir, LEAD_STEP_ID, message)
                    tool_calls = getattr(message, "tool_calls", None) or []
                    if str(msg_type or "").lower() == "ai":
                        lead_calls += 1
                        pending_tools = bool(tool_calls)
                        if not tool_calls:
                            turn_finished = True
                    if tool_calls and progress_logger is not None:
                        progress_logger.consume_llm_turn()
                        thought = message_text(message)
                        if thought:
                            progress_logger.on_thought(thought)
                        for tool_call in tool_calls:
                            name = (tool_call.get("name") or "") if isinstance(tool_call, dict) else ""
                            args = tool_call.get("args", {}) if isinstance(tool_call, dict) else {}
                            call_id = (tool_call.get("id") or "") if isinstance(tool_call, dict) else ""
                            if name.strip():
                                progress_logger.on_tool_start(name, args, call_id=str(call_id or ""))
                    elif msg_type == "tool":
                        tool_name = getattr(message, "name", None) or "tool"
                        tool_body = getattr(message, "content", "")
                        call_id = getattr(message, "tool_call_id", None) or ""
                        if progress_logger is not None:
                            logged, pointer = logged_tool_body(message)
                            extra = {"pointer": pointer} if pointer else {}
                            progress_logger.on_tool_end(
                                tool_name, logged, call_id=str(call_id or ""), **extra
                            )
                        if tool_name == "create_checkpoint":
                            raise_if_checkpoint_stop(run_path)
                        pending_tools = False
                        turn_finished = True
                        if stop_after_tool is not None and stop_after_tool(str(tool_name), tool_body):
                            if persist_messages:
                                _persist_thread(run_path, thread)
                            return {
                                "messages": thread,
                                "output": getattr(thread[-1], "content", "") if thread else "",
                                "stopped": True,
                            }
                    elif msg_type == "ai" and progress_logger is not None:
                        thought = message_text(message)
                        if thought:
                            progress_logger.consume_llm_turn()
                            progress_logger.on_thought(thought)
                if "messages" in payload:
                    final_state = payload
            if persist_messages:
                _persist_thread(run_path, thread)
            if max_lead_calls is not None and lead_calls >= max(1, int(max_lead_calls)):
                capped = True
                break
            if checkpoint_stop_at_turn and turn_finished and not pending_tools:
                raise_if_checkpoint_stop(run_path)
        if raise_if_abort is not None:
            raise_if_abort()
    except CostLimitReached:
        if persist_messages:
            _persist_thread(run_path, thread)
        return {
            "messages": thread,
            "output": getattr(thread[-1], "content", "") if thread else "",
            "cost_limit": True,
            "stopped": True,
        }
    except RunStopped:
        if persist_messages:
            _persist_thread(run_path, thread)
        if checkpoint_stop_at_turn and is_cooperative_stop(stop_mode(run_path)):
            return {
                "messages": thread,
                "output": getattr(thread[-1], "content", "") if thread else "",
                "stopped": True,
            }
        raise

    if final_state.get("messages") and not keep_accumulated and not capped:
        thread = list(final_state["messages"])
        if persist_messages:
            _persist_thread(run_path, thread)
    result = {"messages": thread, "output": getattr(thread[-1], "content", "") if thread else ""}
    if capped:
        result["capped"] = True
    return result


def run_agent_streaming_until_stop(
    agent: Any,
    task: str,
    progress_logger: Any | None = None,
    run_path: Path | None = None,
    messages: list[Any] | None = None,
    persist_messages: bool = True,
) -> dict[str, Any]:
    """Like run_agent_streaming, but convert a cooperative stop into a result flag."""
    try:
        result = run_agent_streaming(
            agent,
            task,
            progress_logger,
            run_path=run_path,
            messages=messages,
            persist_messages=persist_messages,
        )
        result["stopped"] = False
        return result
    except RunStopped:
        if progress_logger is not None:
            progress_logger.on_complete("Run stopped by operator")
        return {"messages": [], "output": "", "stopped": True}
