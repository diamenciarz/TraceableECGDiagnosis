"""Optional spend check for reasoning streams (STA-350).

App runs install ``raise_if_spent`` via ``bound_spend_gate`` on the shared
job budget. Agent code calls ``raise_if_spend_gate`` without importing ``app``.
``bound_cost_runs`` publishes the same run directories that budget writes
``cost.jsonl`` into, so a caller can see a row the gate already appended.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_SPEND_GATE: ContextVar[Callable[[], None] | None] = ContextVar("run_records_spend_gate", default=None)
_COST_RUNS: ContextVar[tuple[Path, ...]] = ContextVar("run_records_cost_runs", default=())


@contextmanager
def bound_spend_gate(check: Callable[[], None] | None) -> Iterator[None]:
    token = _SPEND_GATE.set(check)
    try:
        yield
    finally:
        _SPEND_GATE.reset(token)


def raise_if_spend_gate() -> None:
    fn = _SPEND_GATE.get()
    if fn is not None:
        fn()


@contextmanager
def bound_cost_runs(runs: Sequence[Path]) -> Iterator[None]:
    """Remember run directories whose ``cost.jsonl`` this budget already owns."""
    current = tuple(_COST_RUNS.get() or ())
    extra = tuple(Path(item) for item in runs if item is not None)
    token = _COST_RUNS.set(current + extra)
    try:
        yield
    finally:
        _COST_RUNS.reset(token)


def cost_run_dirs() -> tuple[Path, ...]:
    return tuple(_COST_RUNS.get() or ())
