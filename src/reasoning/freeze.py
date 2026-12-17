"""Frozen case snapshot for the report (STA-158 / R4)."""

from __future__ import annotations

import json
from typing import Any, Mapping

from graph_building.run_state import thaw
from reasoning.case_reads import candidate_ids
from reasoning.errors import tool_error
from reasoning.preclose import STATUS_OPEN
from reasoning.run_overrides import load_overrides
from reasoning.run_state import (
    CASE_STORE,
    FROZEN_STORE,
    LEDGER_ROWS_KEY,
    LEDGER_STORE,
    QUALIFIER_FACTS_STORE,
    ReasoningRunState,
)
from reasoning.worker_lifecycle import TERMINAL_EVENT_KINDS
from reasoning.worker_log import load_worker_events

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)


def blank_frozen() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "frozen": False,
        "pending": [],
        "reeval": {"signal_check": False, "trees": {}},
        "case": None,
        "overrides": None,
        "facts": None,
    }


def load_frozen(state: ReasoningRunState) -> dict[str, Any]:
    payload = thaw(state.read().payload(FROZEN_STORE))
    if not isinstance(payload, dict):
        return blank_frozen()
    body = blank_frozen()
    body.update(payload)
    reeval = body.get("reeval") if isinstance(body.get("reeval"), dict) else {}
    body["reeval"] = {
        "signal_check": bool(reeval.get("signal_check")),
        "trees": dict(reeval.get("trees") or {}) if isinstance(reeval.get("trees"), dict) else {},
    }
    return body


def save_frozen(state: ReasoningRunState, payload: Mapping[str, Any], *, label: str = "freeze") -> dict[str, Any]:
    body = blank_frozen()
    body["frozen"] = bool(payload.get("frozen"))
    body["pending"] = [dict(item) for item in (payload.get("pending") or []) if isinstance(item, dict)]
    reeval = payload.get("reeval") if isinstance(payload.get("reeval"), dict) else {}
    body["reeval"] = {
        "signal_check": bool(reeval.get("signal_check")),
        "trees": {
            str(name): dict(row) if isinstance(row, dict) else {"settled_before": row}
            for name, row in (reeval.get("trees") or {}).items()
            if str(name).strip()
        },
    }
    for key in ("case", "overrides", "facts"):
        value = payload.get(key)
        body[key] = thaw(value) if isinstance(value, (dict, list, tuple)) else value
    with state.write(label) as tx:
        tx.replace(FROZEN_STORE, body)
    return body


def is_frozen(state: ReasoningRunState) -> bool:
    return bool(load_frozen(state).get("frozen"))


def settled_event_count(run_dir: Any, worker_id: str) -> int:
    """Settling events a worker has logged so far.

    The same set the lead's wait settles on (``TERMINAL_EVENT_KINDS``: result,
    question, error, timed_out, cancelled, skipped). A re-run that times out,
    errors or pauses is final for this round and must not be restarted by every
    wait.
    """
    from reasoning.worker_spec import derived_worker_id, resolve_tree_worker_id

    wanted = str(worker_id or "").strip()
    if not wanted:
        return 0
    known = [wanted, derived_worker_id("tree", wanted)]
    try:
        from reasoning.worker_log import load_worker_index

        index = load_worker_index(run_dir)
        ids = [
            str(row.get("id") or "").strip()
            for row in (index.get("workers") or [])
            if isinstance(row, dict) and str(row.get("id") or "").strip()
        ]
        known.append(resolve_tree_worker_id(ids, wanted))
    except Exception:
        pass
    seen: set[str] = set()
    count = 0
    for name in known:
        if not name or name in seen:
            continue
        seen.add(name)
        for event in load_worker_events(run_dir, name):
            if str(event.get("kind") or "") in TERMINAL_EVENT_KINDS:
                count += 1
    return count


def mark_signal_check_pending(state: ReasoningRunState, pending: bool) -> dict[str, Any]:
    current = load_frozen(state)
    if current.get("frozen"):
        return current
    reeval = dict(current.get("reeval") or {})
    reeval["signal_check"] = bool(pending)
    current["reeval"] = reeval
    current["pending"] = pending_items(state, payload=current)
    return save_frozen(state, current, label="reeval")


def mark_tree_reeval(state: ReasoningRunState, trees: list[str]) -> dict[str, Any]:
    current = load_frozen(state)
    if current.get("frozen"):
        return current
    reeval = dict(current.get("reeval") or {})
    stored = dict(reeval.get("trees") or {})
    for raw in trees:
        dx_id = str(raw or "").strip()
        if not dx_id:
            continue
        stored[dx_id] = {"settled_before": settled_event_count(state.run_dir, dx_id)}
    reeval["trees"] = stored
    reeval["signal_check"] = False
    current["reeval"] = reeval
    current["pending"] = pending_items(state, payload=current)
    return save_frozen(state, current, label="reeval")


def pending_items(state: ReasoningRunState, *, payload: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    current = dict(payload) if payload is not None else load_frozen(state)
    items: list[dict[str, Any]] = []
    reeval = current.get("reeval") if isinstance(current.get("reeval"), dict) else {}
    if reeval.get("signal_check"):
        items.append({"kind": "signal_check", "id": "signal_check"})
    trees = reeval.get("trees") if isinstance(reeval.get("trees"), dict) else {}
    for dx_id, row in trees.items():
        marker = row if isinstance(row, dict) else {"settled_before": row}
        try:
            before = int(marker.get("settled_before") or 0)
        except (TypeError, ValueError):
            before = 0
        if settled_event_count(state.run_dir, str(dx_id)) <= before:
            items.append({"kind": "tree", "id": str(dx_id)})
    snapshot = state.read()
    case = snapshot.payload(CASE_STORE)
    ledger = snapshot.payload(LEDGER_STORE)
    rows = ledger.get(LEDGER_ROWS_KEY) if isinstance(ledger.get(LEDGER_ROWS_KEY), dict) else {}
    for dx_id in candidate_ids(case if isinstance(case, dict) else {}):
        row = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
        status = str((row or {}).get("status") or STATUS_OPEN).strip().lower()
        if status == STATUS_OPEN or not status:
            items.append({"kind": "undecided", "id": dx_id})
    return items


def pending_clears_text(item: Mapping[str, Any]) -> str:
    """What clears one pending item, in the words the lead reads."""
    kind = str(item.get("kind") or "")
    ident = str(item.get("id") or "")
    if kind == "tree":
        return (
            f"tree {ident} was marked for re-evaluation; wait_for_workers starts "
            "the re-run and returns it. Freeze again after that."
        )
    if kind == "signal_check":
        return (
            "the signal check was resumed and has not finished; wait_for_workers "
            "returns it when it does. Freeze again after that."
        )
    if kind == "undecided":
        return (
            f"row {ident} is still open; decide it (or accept_verdicts if a worker "
            "proposed it uncontested). Freeze again after that."
        )
    return "resolve this item, then freeze again."


def describe_pending(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pending items with a ``clears`` line. Only the result text; no behaviour."""
    return [{**item, "clears": pending_clears_text(item)} for item in items]


def reeval_pending(state: ReasoningRunState) -> list[dict[str, Any]]:
    return [item for item in pending_items(state) if item.get("kind") in {"signal_check", "tree"}]


def freeze_ready(state: ReasoningRunState) -> bool:
    return not pending_items(state)


def report_case_ledger(state: ReasoningRunState) -> tuple[dict[str, Any], dict[str, Any]]:
    """Case the report reads (frozen once freeze_values succeeds) and the LIVE ledger.

    The freeze pins case values, overrides and facts so the report does not drift. It is
    not a second ledger: ``decide`` after the freeze writes the live ledger, and checks,
    report assembly and wiki pages read that one.
    """
    current = load_frozen(state)
    snapshot = state.read()
    ledger = snapshot.payload(LEDGER_STORE)
    live_ledger = thaw(ledger) if isinstance(ledger, dict) else {}
    if current.get("frozen") and isinstance(current.get("case"), dict):
        return thaw(current["case"]), live_ledger
    case = snapshot.payload(CASE_STORE)
    return (dict(case) if isinstance(case, dict) else {}), live_ledger


def freeze_values(state: ReasoningRunState) -> str:
    """Snapshot case values, overrides and qualifier facts for the report (not the ledger)."""
    try:
        current = load_frozen(state)
        if current.get("frozen"):
            return json.dumps({"frozen": True}, ensure_ascii=False)
        pending = pending_items(state, payload=current)
        reeval = [item for item in pending if item.get("kind") in {"signal_check", "tree"}]
        if reeval:
            return json.dumps(
                {"frozen": False, "pending": describe_pending(reeval)}, ensure_ascii=False
            )
        if pending:
            return json.dumps(
                {"frozen": False, "pending": describe_pending(pending)}, ensure_ascii=False
            )
        snapshot = state.read()
        facts_store = thaw(snapshot.payload(QUALIFIER_FACTS_STORE))
        facts = facts_store.get("facts") if isinstance(facts_store, dict) else {}
        body = blank_frozen()
        body["frozen"] = True
        body["pending"] = []
        body["reeval"] = {"signal_check": False, "trees": {}}
        body["case"] = thaw(snapshot.payload(CASE_STORE))
        body["overrides"] = load_overrides(state)
        body["facts"] = dict(facts) if isinstance(facts, dict) else {}
        save_frozen(state, body, label="freeze_values")
        return json.dumps({"frozen": True}, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("freeze_values", str(exc) or "could not freeze values", "{}")


def maybe_auto_freeze(state: ReasoningRunState) -> None:
    if is_frozen(state):
        return
    if freeze_ready(state):
        freeze_values(state)


__all__ = [
    "blank_frozen",
    "freeze_ready",
    "freeze_values",
    "is_frozen",
    "load_frozen",
    "mark_signal_check_pending",
    "describe_pending",
    "mark_tree_reeval",
    "pending_clears_text",
    "maybe_auto_freeze",
    "pending_items",
    "reeval_pending",
    "report_case_ledger",
    "save_frozen",
]
