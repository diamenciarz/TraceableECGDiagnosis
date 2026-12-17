"""Lead tool that asks the existing context-tab agent for one more tab (V8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from langchain_core.tools import tool

from ecgpipeline.atomic_io import replace_text
from reasoning.context_tabs import (
    PATIENT_TAB_SCOPE,
    SIGNAL_TAB_SCOPE,
    load_context_tabs,
    load_typed_records,
    records_have_rows,
    run_context_tabs_worker,
)
from reasoning.errors import tool_error
from reasoning.run_state import CASE_STORE, ReasoningRunState

REQUESTS_FILENAME = "context_tab_requests.json"
_ALLOWED_KINDS = (PATIENT_TAB_SCOPE, SIGNAL_TAB_SCOPE, "patient_context")


def request_budget(config: Mapping[str, Any] | None) -> int:
    raw = config.get("context_tab_requests") if isinstance(config, Mapping) else None
    if not isinstance(raw, Mapping):
        return 0
    try:
        return max(0, int(raw.get("max") or 0))
    except (TypeError, ValueError):
        return 0


def load_request_count(run_dir: Path) -> int:
    path = Path(run_dir) / REQUESTS_FILENAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return 0
    if not isinstance(payload, dict):
        return 0
    try:
        return max(0, int(payload.get("count") or 0))
    except (TypeError, ValueError):
        return 0


def store_request_count(run_dir: Path, count: int) -> None:
    path = Path(run_dir) / REQUESTS_FILENAME
    replace_text(path, json.dumps({"count": int(count)}, ensure_ascii=False) + "\n")


def make_request_context_tab_tool(
    state: ReasoningRunState,
    *,
    config: Mapping[str, Any] | None,
    llm: Any = None,
    graph: Any = None,
    model_name: str = "",
    agent_name: str = "V8",
    context_tabs_llm: Any = None,
) -> Any:
    @tool("request_context_tab")
    def request_context_tab(kind: str = PATIENT_TAB_SCOPE, focus: str = "") -> str:
        """Ask the context-tab agent to build one patient-context tab from the records.

        Use this when a document or lab set bears on a candidate and no tab
        for it exists yet. The number of calls is capped by this package's
        config. Existing tabs stay; this adds at most one more.

        Example: {"kind": "patient_context", "focus": "labs"}
        """
        del focus
        budget = request_budget(config)
        used = load_request_count(state.run_dir)
        if budget <= 0:
            return tool_error(
                "request_context_tab",
                "context-tab requests are not enabled",
                "omit this tool",
            )
        if used >= budget:
            return tool_error(
                "request_context_tab",
                f"the request budget ({budget}) is already used",
                "link to an existing patient-context tab",
            )
        token = str(kind or PATIENT_TAB_SCOPE).strip() or PATIENT_TAB_SCOPE
        if token not in {PATIENT_TAB_SCOPE, SIGNAL_TAB_SCOPE}:
            return tool_error("kind", f"{token} is not a tab kind", list(_ALLOWED_KINDS))
        records = load_typed_records(state)
        if not records_have_rows(records):
            return json.dumps(
                {
                    "built": False,
                    "reason": "no patient records are available for a tab",
                    "tabs": list(load_context_tabs(state).get("tabs") or []),
                },
                ensure_ascii=False,
            )
        model = context_tabs_llm if context_tabs_llm is not None else llm
        if model is None:
            return tool_error(
                "request_context_tab",
                "the context-tab agent is not available",
                "link to an existing patient-context tab",
            )
        case = state.read().payload(CASE_STORE)
        candidates = []
        for item in case.get("candidates") or []:
            if isinstance(item, dict) and item.get("id"):
                candidates.append(str(item["id"]))
        outcome = run_context_tabs_worker(
            state,
            token,
            llm=model,
            model_name=str(model_name or "context-tabs"),
            agent_name=agent_name,
            graph=graph,
            records=records,
            scope=token,
            candidates=candidates if token == SIGNAL_TAB_SCOPE else None,
        )
        store_request_count(state.run_dir, used + 1)
        tabs = list(load_context_tabs(state).get("tabs") or [])
        payload: dict[str, Any] = {
            "built": True,
            "kind": token,
            "used": used + 1,
            "budget": budget,
            "tabs": tabs,
            "status": getattr(outcome, "status", ""),
        }
        error = str(getattr(outcome, "error", "") or "").strip()
        if error:
            payload["error"] = error
        return json.dumps(payload, ensure_ascii=False)

    return request_context_tab


__all__ = [
    "REQUESTS_FILENAME",
    "load_request_count",
    "make_request_context_tab_tool",
    "request_budget",
    "store_request_count",
]
