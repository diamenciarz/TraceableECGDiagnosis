"""Which agent is writing records on this thread or task.

A context var follows asyncio tasks and threads started after it is set.
Callers pass agent ids explicitly when they already have them. The current
builder binds one context for the run so tools can log without new parameters.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AgentContext:
    run_dir: Path
    agent_id: str
    parent_id: str | None = None
    role: str | None = None
    worker_kind: str | None = None
    checkpoint_index: int | None = None
    turn: int | None = None


_AGENT: ContextVar[AgentContext | None] = ContextVar("run_records_agent", default=None)


def current_agent() -> AgentContext | None:
    return _AGENT.get()


# (monotonic deadline, configured seconds) of the worker running in this context.
_WALL_DEADLINE: ContextVar[tuple[float, float] | None] = ContextVar("run_records_wall_deadline", default=None)


def wall_deadline() -> tuple[float, float] | None:
    """The running worker's wall-clock limit as ``(monotonic deadline, seconds)``, or None."""
    return _WALL_DEADLINE.get()


@contextmanager
def bound_wall_deadline(deadline: float | None, seconds: float | None) -> Iterator[None]:
    """Make every model call in this context end at ``deadline`` (``time.monotonic()`` clock)."""
    if deadline is None or seconds is None:
        yield
        return
    token = _WALL_DEADLINE.set((float(deadline), float(seconds)))
    try:
        yield
    finally:
        _WALL_DEADLINE.reset(token)


@contextmanager
def bound_agent(
    run_dir: Path,
    *,
    agent_id: str,
    parent_id: str | None = None,
    role: str | None = None,
    worker_kind: str | None = None,
    checkpoint_index: int | None = None,
    turn: int | None = None,
) -> Iterator[AgentContext]:
    agent = AgentContext(
        run_dir=Path(run_dir),
        agent_id=str(agent_id or "").strip(),
        parent_id=_optional_id(parent_id),
        role=_optional_text(role),
        worker_kind=_optional_text(worker_kind),
        checkpoint_index=_optional_int(checkpoint_index),
        turn=_optional_int(turn),
    )
    token = _AGENT.set(agent)
    from agent_harness.prompt_cache import begin_agent_cache_scope, end_agent_cache_scope

    cache_token = begin_agent_cache_scope()
    try:
        yield agent
    finally:
        end_agent_cache_scope(cache_token)
        _AGENT.reset(token)


def _optional_id(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: int | None) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
