"""Lead tool listing math changes since the previous reasoning run (STA-182 / U7)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from reasoning.errors import tool_error
from reasoning.run_scope import load_changes_since_last_run
from reasoning.run_state import ReasoningRunState

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


def changes_since_last_run(state: ReasoningRunState) -> str:
    """Math nodes and diagnoses that changed since the previous run's frozen snapshot."""
    try:
        payload = load_changes_since_last_run(state)
        nodes = [dict(item) for item in (payload.get("nodes") or []) if isinstance(item, dict)]
        diagnoses = [str(name).strip() for name in (payload.get("diagnoses") or []) if str(name).strip()]
        return json.dumps(
            {
                "nodes": nodes,
                "diagnoses": diagnoses,
                "previous_run_id": str(payload.get("previous_run_id") or ""),
            },
            ensure_ascii=False,
        )
    except _BAD_INPUT as exc:
        return tool_error("changes_since_last_run", str(exc) or "could not load changes", "{}")


def make_changes_since_last_run_tool(state: ReasoningRunState) -> Any:
    @tool("changes_since_last_run")
    def changes_since_last_run_call() -> str:
        """Math nodes and diagnoses that changed since the previous run.

        Code already compared the previous frozen snapshot with this run's
        click-time scope. Use this list to see which trees were reopened.
        An empty list means this is the first run, or nothing moved.

        Example: {}
        """
        return changes_since_last_run(state)

    return changes_since_last_run_call


__all__ = ["changes_since_last_run", "make_changes_since_last_run_tool"]
