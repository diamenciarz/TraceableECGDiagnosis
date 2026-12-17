"""Explicit prompt-cache breakpoints for both V7 agents (kernel, ADR-0001 layer 0).

OpenRouter's top-level ``cache_control`` marks the last block on every turn.
Explicit mode writes only the breakpoints the middleware (or a worker prefix)
keeps on the stable prefix. ``prompt_cache_key`` pins one run to one cache
route; at request time it is made unique to the running agent's run folder and
role (``route_cache_key_by_run_and_role``), because the key the agent package
passes in is only the folder's name.

The breakpoint annotation on a message moves with the tail (explicit mode needs
the previous tail marked again). It is provider metadata, not prompt content:
the text and tool-call bytes of every history message never change between
turns unless a clear batch or a reset deliberately rewrites them.

V5/V6 keep the process-wide fallback so a worker thread still sees the lead's
ids. V7 isolates ids per ``bound_agent`` call: a worker never reads the lead's
fallback.

V7 reasoning workers have no context middleware. ``enable_worker_tail_cache``
is the adapter that lets them call the same ``assemble_cache_markers`` the
lead uses, so each model request marks the shared prefix end plus the
worker's previous and new tail (at most four ids).
"""

from __future__ import annotations

import contextvars
import hashlib
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage

# Existing builder explicit-cache TTL from configure_builder_prompt_cache
# (src/ecgpipeline/llm_resilience.py, STA-89 / OpenRouter explicit mode).
PROMPT_CACHE_TTL = "30m"
# Existing truncation in configure_builder_prompt_cache.
PROMPT_CACHE_KEY_MAX_LEN = 256
PROMPT_CACHE_MODE_EXPLICIT = "explicit"
_ISOLATE_ATTR = "_prompt_cache_isolate"
_EXPLICIT_BREAKPOINT = {"mode": PROMPT_CACHE_MODE_EXPLICIT}

_CACHE_BREAKPOINT: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "kb_prompt_cache_breakpoint",
    default=(),
)
_cache_breakpoint_fallback: dict[str, tuple[str, ...]] = {"ids": ()}
_cache_breakpoint_lock = threading.Lock()

AssembleCacheMarkers = Callable[..., tuple[list[str], str | None]]


@dataclass
class _WorkerTailCache:
    """Rolling tail state for one isolated worker ``bound_agent`` call."""

    assemble: AssembleCacheMarkers
    previous_ids: tuple[str, ...] = ()
    previous_tail_id: str | None = None
    prefix_end_id: str | None = None
    # Message ids of the last request armed and the ids it got. A transport or
    # body retry builds the same request again; it must get the same markers.
    armed_signature: tuple[str, ...] = ()
    armed_ids: tuple[str, ...] = ()


_WORKER_TAIL: contextvars.ContextVar[_WorkerTailCache | None] = contextvars.ContextVar(
    "kb_prompt_cache_worker_tail",
    default=None,
)

_CacheScope = tuple[
    contextvars.Token[tuple[str, ...]],
    contextvars.Token[_WorkerTailCache | None],
]


def begin_agent_cache_scope() -> _CacheScope:
    """Start a fresh breakpoint tuple for this ``bound_agent`` call."""
    return (_CACHE_BREAKPOINT.set(()), _WORKER_TAIL.set(None))


def end_agent_cache_scope(token: _CacheScope) -> None:
    breakpoint_token, worker_tail_token = token
    _WORKER_TAIL.reset(worker_tail_token)
    _CACHE_BREAKPOINT.reset(breakpoint_token)


def configure_prompt_cache(
    llm: Any,
    session_id: str,
    *,
    isolate: bool = True,
) -> None:
    """Apply explicit OpenRouter caching. Default for V7 use cases.

    ``isolate=True`` (V7) scopes breakpoint ids to the current agent call.
    ``isolate=False`` keeps the V5 builder process-wide fallback.
    """
    extra = dict(getattr(llm, "extra_body", None) or {})
    extra.pop("cache_control", None)
    _set_if_present(llm, "extra_body", extra or None)
    _set_if_present(
        llm,
        "prompt_cache_options",
        {"mode": PROMPT_CACHE_MODE_EXPLICIT, "ttl": PROMPT_CACHE_TTL},
    )
    kwargs = dict(getattr(llm, "model_kwargs", None) or {})
    kwargs["prompt_cache_key"] = str(session_id)[:PROMPT_CACHE_KEY_MAX_LEN]
    _set_if_present(llm, "model_kwargs", kwargs)
    object.__setattr__(llm, _ISOLATE_ATTR, bool(isolate))


def run_route_suffix(run_dir: str | Path, role: str | None) -> str:
    """Provider cache route of one agent role in one run.

    A digest of the resolved run folder, not its name. Evaluation attempts all
    keep their reasoning run in ``<attempt>/work/reasoning``, so the name is the
    same string for every record and attempt, and so would be the route. The
    lead and its parallel workers share one client; workers send many requests
    a minute, and if they share the lead's route the provider spills the
    lead's requests to other machines where its prefix is not cached.
    """
    resolved = os.path.normcase(str(Path(run_dir).resolve()))
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return f"{digest}:{role}" if role else digest


def route_cache_key_by_run_and_role(payload: dict[str, Any]) -> dict[str, Any]:
    """Make ``prompt_cache_key`` unique to the running agent's run folder and role.

    The run folder and role come from the bound agent, as in the per-role call
    deadline. A request made outside any bound agent keeps the client's key.
    """
    key = payload.get("prompt_cache_key")
    if not key:
        return payload
    from run_records.context import current_agent

    agent = current_agent()
    if agent is None:
        return payload
    suffix = run_route_suffix(agent.run_dir, agent.role)
    room = PROMPT_CACHE_KEY_MAX_LEN - len(suffix) - 1
    payload["prompt_cache_key"] = f"{str(key)[: max(0, room)]}:{suffix}"
    return payload


def configure_builder_prompt_cache(llm: Any, session_id: str) -> None:
    """V5/V6 builder path: explicit cache with the process-wide fallback."""
    configure_prompt_cache(llm, session_id, isolate=False)


def prompt_cache_isolated(llm: Any | None) -> bool:
    return bool(llm is not None and getattr(llm, _ISOLATE_ATTR, False))


def set_kb_cache_breakpoint(message_ids: str | Sequence[str] | None) -> None:
    """Remember the explicit cache breakpoints for this agent call.

    Explicit mode only reuses a prefix when this request still marks that
    endpoint. ``before_model`` sets the tuple in the agent thread. The chat
    client also reads a process fallback so a V5 model call on another thread
    still sees it. ``None`` or an empty sequence clears it.
    """
    ids = _normalize_ids(message_ids)
    _CACHE_BREAKPOINT.set(ids)
    with _cache_breakpoint_lock:
        _cache_breakpoint_fallback["ids"] = ids


def kb_cache_breakpoint() -> tuple[str, ...]:
    """Current ids, then the V5 process-wide fallback."""
    current = _CACHE_BREAKPOINT.get()
    if current:
        return current
    with _cache_breakpoint_lock:
        return _cache_breakpoint_fallback["ids"]


def cache_breakpoint_ids(llm: Any | None = None) -> tuple[str, ...]:
    """Ids for this request. Isolated clients never read the process fallback."""
    current = _CACHE_BREAKPOINT.get()
    if current:
        return current
    if prompt_cache_isolated(llm):
        return ()
    with _cache_breakpoint_lock:
        return _cache_breakpoint_fallback["ids"]


def arm_prefix_breakpoint(messages: Sequence[BaseMessage]) -> None:
    """Mark the last non-empty prefix message as this call's cache breakpoint."""
    for message in reversed(list(messages)):
        message_id = str(getattr(message, "id", None) or "")
        if message_id and _message_text(message).strip():
            set_kb_cache_breakpoint((message_id,))
            return
    set_kb_cache_breakpoint(None)


def enable_worker_tail_cache(
    assemble: AssembleCacheMarkers,
    prefix: Sequence[BaseMessage] | None = None,
) -> None:
    """Opt in to rolling tail markers for this isolated worker call.

    ``assemble`` is ``assemble_cache_markers`` (one implementation; no copy).
    Marker ids stay on this ``bound_agent`` contextvar, never the lead's.
    """
    prefix_end_id: str | None = None
    if prefix is not None:
        arm_prefix_breakpoint(prefix)
    current = _CACHE_BREAKPOINT.get()
    if current:
        prefix_end_id = current[-1]
    _WORKER_TAIL.set(
        _WorkerTailCache(assemble=assemble, prefix_end_id=prefix_end_id)
    )


def arm_worker_tail_cache(messages: Sequence[BaseMessage]) -> tuple[str, ...]:
    """Mark prefix end plus previous tail and new tail. Cap is assemble's."""
    state = _WORKER_TAIL.get()
    if state is None:
        return cache_breakpoint_ids()
    signature = tuple(str(getattr(message, "id", None) or "") for message in messages)
    if signature == state.armed_signature:
        set_kb_cache_breakpoint(state.armed_ids)
        return state.armed_ids
    ids, new_tail = state.assemble(
        messages,
        previous_ids=state.previous_ids,
        previous_tail_id=state.previous_tail_id,
        checkpoint_id=state.prefix_end_id,
    )
    state.previous_ids = tuple(ids)
    state.previous_tail_id = new_tail
    state.armed_signature = signature
    state.armed_ids = tuple(ids)
    set_kb_cache_breakpoint(state.armed_ids)
    return state.armed_ids


def apply_explicit_breakpoints(llm: Any, input_: Any) -> Any:
    """Copy marked messages with breakpoints. Stored transcript stays unchanged."""
    options = getattr(llm, "prompt_cache_options", None) or {}
    if not (isinstance(options, dict) and options.get("mode") == PROMPT_CACHE_MODE_EXPLICIT):
        return input_
    rolling = _WORKER_TAIL.get() is not None
    messages: list[BaseMessage] | None = None
    if rolling:
        messages = llm._convert_input(input_).to_messages()
        known_ids = cache_breakpoint_ids(llm)
        if not _ids_in_messages(messages, known_ids):
            messages = _ensure_cache_host_ids(messages)
        arm_worker_tail_cache(messages)
    message_ids = cache_breakpoint_ids(llm)
    if messages is None:
        messages = llm._convert_input(input_).to_messages()
    if not _ids_in_messages(messages, message_ids) and (
        message_ids or prompt_cache_isolated(llm)
    ):
        messages = _ensure_cache_host_ids(messages)
        from agent_harness.context_clear import assemble_cache_markers

        ids, _tail = assemble_cache_markers(messages, previous_ids=message_ids)
        set_kb_cache_breakpoint(tuple(ids))
        message_ids = cache_breakpoint_ids(llm)
    if not message_ids:
        return input_
    return _with_cache_breakpoints(messages, message_ids)


def cache_payload_slice(payload: dict[str, Any]) -> dict[str, Any]:
    """Request fields the V5/V6 snapshot compares."""
    keys = ("messages", "extra_body", "prompt_cache_key", "prompt_cache_options")
    return {key: payload[key] for key in keys if key in payload}


def attach_provider_cache_control(payload: dict[str, Any]) -> dict[str, Any]:
    """Add Anthropic/OpenRouter ``cache_control`` on explicit breakpoint blocks.

    LangChain's chat-completions sanitizer keeps ``prompt_cache_breakpoint``
    and drops other keys. Isolated V7 clients re-attach ``cache_control`` on
    those same blocks so Anthropic models cache the stable prefix.
    """
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if "prompt_cache_breakpoint" not in block:
                continue
            block["cache_control"] = {"type": "ephemeral"}
    return payload


def _set_if_present(llm: Any, name: str, value: Any) -> None:
    fields = getattr(type(llm), "model_fields", None)
    if isinstance(fields, dict) and name in fields:
        setattr(llm, name, value)
        return
    if hasattr(llm, name):
        setattr(llm, name, value)


def _ids_in_messages(messages: Sequence[BaseMessage], message_ids: Sequence[str]) -> bool:
    if not message_ids:
        return False
    have = {str(getattr(message, "id", None) or "") for message in messages}
    return any(message_id in have for message_id in message_ids)


def _ensure_cache_host_ids(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Assign stable ids to the opening system/task when conversion stripped them."""
    from agent_harness.context_clear import DYNAMIC_CACHE_IDS
    from langchain_core.messages import HumanMessage, SystemMessage

    copied: list[BaseMessage] = []
    assigned_system = False
    assigned_task = False
    for message in messages:
        message_id = str(getattr(message, "id", None) or "")
        if message_id:
            copied.append(message)
            continue
        if isinstance(message, SystemMessage) and not assigned_system and _message_text(message).strip():
            clone = message.model_copy()
            clone.id = "prompt-cache-system"
            copied.append(clone)
            assigned_system = True
            continue
        if (
            isinstance(message, HumanMessage)
            and not assigned_task
            and message_id not in DYNAMIC_CACHE_IDS
            and _message_text(message).strip()
        ):
            clone = message.model_copy()
            clone.id = "prompt-cache-task"
            copied.append(clone)
            assigned_task = True
            continue
        copied.append(message)
    return copied


def _normalize_ids(message_ids: str | Sequence[str] | None) -> tuple[str, ...]:
    if message_ids is None:
        return ()
    if isinstance(message_ids, str):
        return (message_ids,) if message_ids else ()
    return tuple(str(item) for item in message_ids if item)


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content or "")


def _with_cache_breakpoints(
    messages: list[BaseMessage],
    message_ids: tuple[str, ...],
) -> list[BaseMessage]:
    """Copy each marked message. Stored transcript content stays unchanged."""
    wanted = set(message_ids)
    marked: list[BaseMessage] = []
    for message in messages:
        message_id = str(getattr(message, "id", None) or "")
        if message_id in wanted:
            copied = _mark_breakpoint(message)
            if copied is not None:
                marked.append(copied)
                continue
        marked.append(message)
    return marked


def _mark_breakpoint(message: BaseMessage) -> BaseMessage | None:
    content = message.content
    if isinstance(content, str):
        if not content.strip():
            return None
        copied = message.model_copy(deep=True)
        copied.content = [
            {
                "type": "text",
                "text": content,
                "extras": {"prompt_cache_breakpoint": dict(_EXPLICIT_BREAKPOINT)},
            }
        ]
        return copied
    if isinstance(content, list):
        blocks: list[Any] = []
        target = -1
        for index, block in enumerate(content):
            blocks.append(dict(block) if isinstance(block, dict) else block)
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and str(block.get("text") or "").strip()
            ):
                target = index
        if target < 0:
            return None
        block = dict(blocks[target])
        extras = dict(block.get("extras") or {})
        extras["prompt_cache_breakpoint"] = dict(_EXPLICIT_BREAKPOINT)
        block["extras"] = extras
        blocks[target] = block
        copied = message.model_copy(deep=True)
        copied.content = blocks
        return copied
    return None
