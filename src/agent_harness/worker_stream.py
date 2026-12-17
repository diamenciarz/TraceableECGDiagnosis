"""Shared worker streaming accumulator for builder section workers and reasoning workers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from agent_harness.duplicate_results import logged_tool_body

StopFn = Callable[[Path | None], None]


def _text_from_block(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    kind = str(item.get("type") or "")
    if kind not in {"", "text", "output_text", "reasoning", "thinking"}:
        return ""
    for key in ("text", "content", "reasoning", "thinking"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _message_text(message: Any) -> str:
    """Visible assistant text, matching ``graph_building.progress.message_text``."""
    parts: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            parts.append(text)

    content = getattr(message, "content", None)
    if isinstance(content, str):
        add(content)
    elif isinstance(content, list):
        for item in content:
            add(_text_from_block(item))
    blocks = getattr(message, "content_blocks", None)
    if isinstance(blocks, list):
        for item in blocks:
            add(_text_from_block(item))
    kwargs = getattr(message, "additional_kwargs", None) or {}
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = kwargs.get(key)
        if isinstance(value, str):
            add(value)
        elif isinstance(value, dict):
            add(_text_from_block(value))
    return "\n".join(parts)


OnMessage = Callable[[Any], None]


def stream_worker_messages(
    agent: Any,
    messages: Sequence[Any],
    *,
    run_path: Path | None = None,
    progress_logger: Any | None = None,
    skip_system: bool = False,
    raise_if_stopped: StopFn | None = None,
    raise_if_checkpoint_stop: StopFn | None = None,
    raise_if_budget: StopFn | None = None,
    stream_config: dict[str, Any] | None = None,
    on_message: OnMessage | None = None,
    step_dir: Path | None = None,
    step_id: str | None = None,
) -> list[Any]:
    """Accumulate ``stream_mode='updates'`` into the worker thread.

    Builder section workers pass a progress logger and keep streamed ``system``
    messages. Reasoning workers pass ``skip_system=True`` and no logger. Both
    skip ``remove``/``remover``, dedupe by message id, and always keep the
    accumulated thread (they do not replace it with the last payload).
    """
    thread: list[Any] = list(messages)
    record_step = step_dir is not None and bool(step_id)
    if record_step:
        # Item 8: the transcript lives only under work/steps/<step_id>/.
        from ecgpipeline.step_records import append_messages, mark_started

        mark_started(step_dir, step_id)
        append_messages(step_dir, step_id, thread)
    seen_ids: set[str] = set()
    for message in thread:
        msg_id = getattr(message, "id", None)
        if isinstance(msg_id, str) and msg_id:
            seen_ids.add(msg_id)

    skip_types = {"remove", "remover"}
    if skip_system:
        skip_types.add("system")

    extra = {"config": stream_config} if stream_config else {}
    for update in agent.stream({"messages": thread}, stream_mode="updates", **extra):
        if raise_if_budget is not None:
            raise_if_budget(run_path)
        if raise_if_stopped is not None:
            raise_if_stopped(run_path)
        if not isinstance(update, dict):
            continue
        for _node, payload in update.items():
            if not isinstance(payload, dict):
                continue
            incoming = payload.get("messages") or []
            for message in incoming:
                raw_type = getattr(message, "type", None)
                msg_type = str(raw_type or "").lower()
                if msg_type in skip_types:
                    continue
                msg_id = getattr(message, "id", None)
                if isinstance(msg_id, str) and msg_id:
                    if msg_id in seen_ids:
                        continue
                    seen_ids.add(msg_id)
                thread.append(message)
                if record_step:
                    append_messages(step_dir, step_id, message)
                if on_message is not None:
                    on_message(message)
                if skip_system:
                    if (
                        msg_type == "tool"
                        and getattr(message, "name", None) == "create_checkpoint"
                    ):
                        if raise_if_checkpoint_stop is not None:
                            raise_if_checkpoint_stop(run_path)
                    continue
                tool_calls = getattr(message, "tool_calls", None) or []
                if tool_calls and progress_logger is not None:
                    progress_logger.consume_llm_turn()
                    thought = _message_text(message)
                    if thought:
                        progress_logger.on_thought(thought)
                    for tool_call in tool_calls:
                        name = (tool_call.get("name") or "") if isinstance(tool_call, dict) else ""
                        args = tool_call.get("args", {}) if isinstance(tool_call, dict) else {}
                        call_id = (tool_call.get("id") or "") if isinstance(tool_call, dict) else ""
                        if name.strip():
                            progress_logger.on_tool_start(
                                name, args, call_id=str(call_id or "")
                            )
                elif raw_type == "tool":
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
                        if raise_if_checkpoint_stop is not None:
                            raise_if_checkpoint_stop(run_path)
                elif raw_type == "ai" and progress_logger is not None:
                    thought = _message_text(message)
                    if thought:
                        progress_logger.consume_llm_turn()
                        progress_logger.on_thought(thought)
    return thread
