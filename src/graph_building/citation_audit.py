"""End-of-build check that every successful ``add_citation`` call is in the committed state.

A lost update used to drop citations silently: the tool said "modified" while the node's
``sources`` or the history entry was overwritten by a parallel call. The audit matches each
successful call by (node, section) against the committed node ``sources`` and the committed
``citation_added`` history entries, and writes one ``citation_audit`` row on the lead's step
record. It is a diagnostic: it never raises and never fails a run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ecgpipeline.step_records import EXECUTION_STEP_ID, standalone_work_dir, write_record
from graph_building.progress import read_execution_rows
from graph_building.run_metrics import _lead_call_failed, _result_text
from graph_building.run_state import (
    FINDINGS_STORE,
    NODE_HISTORY_STORE,
    get_run_state,
)

KIND = "citation_audit"
TOOL = "add_citation"


def _finding_ids(value: Any) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        if text[:1] == "[":
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                value = [text]
        else:
            value = [text] if text else []
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _arguments(body: Any) -> dict[str, Any]:
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            return {}
    return body if isinstance(body, dict) else {}


def _successful_calls(rows: list[dict[str, Any]]) -> list[tuple[str, str, list[str]]]:
    """(call_id, node_id, finding ids) of each add_citation call that changed something."""
    calls: dict[str, dict[str, Any]] = {}
    out: list[tuple[str, str, list[str]]] = []
    for row in rows:
        kind = str(row.get("kind") or "")
        call_id = str(row.get("call_id") or "").strip()
        if not call_id or str(row.get("name") or "") != TOOL:
            continue
        if kind == "tool_call":
            calls[call_id] = _arguments(row.get("body"))
            continue
        if kind != "tool_result" or call_id not in calls:
            continue
        if _lead_call_failed(TOOL, row.get("body")) or _result_text(row.get("body")).startswith("No change"):
            continue
        args = calls[call_id]
        out.append((call_id, str(args.get("node_id") or "").strip(), _finding_ids(args.get("findings"))))
    return out


def _committed_sources(state: Any) -> dict[str, set[str]]:
    snapshot = state.read()
    graph = snapshot.graph.G if snapshot.graph is not None else None
    out: dict[str, set[str]] = {}
    if graph is None:
        return out
    for node, data in graph.nodes(data=True):
        sources = data.get("sources") or []
        out[str(node)] = {
            str(item.get("section_id") if isinstance(item, dict) else item) for item in sources
        }
    return out


def _committed_history(state: Any) -> set[tuple[str, str]]:
    entries = state.read().payload(NODE_HISTORY_STORE).get("entries") or []
    pairs: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("type") != "citation_added":
            continue
        for quote in entry.get("quotes") or []:
            if isinstance(quote, dict) and quote.get("section_id"):
                pairs.add((str(entry.get("node") or ""), str(quote["section_id"])))
    return pairs


def compute_citation_audit(run_path: Path) -> dict[str, Any]:
    state = get_run_state(Path(run_path))
    calls = _successful_calls(read_execution_rows(Path(run_path)))
    findings = state.read().payload(FINDINGS_STORE).get("findings") or {}
    sources = _committed_sources(state)
    history = _committed_history(state)
    missing: list[str] = []
    in_history = in_sources = 0
    for call_id, node, finding_ids in calls:
        pairs = [
            (node, str((findings.get(fid) or {}).get("section_id") or ""))
            for fid in finding_ids
        ]
        pairs = [pair for pair in pairs if pair[1]]
        sources_ok = all(section in sources.get(node, set()) for _node, section in pairs)
        history_ok = all(pair in history for pair in pairs)
        in_sources += int(sources_ok)
        in_history += int(history_ok)
        if not (sources_ok and history_ok):
            missing.append(call_id)
    return {
        "add_citation_ok": len(calls),
        "citation_added": in_history,
        "sources_ok": in_sources,
        "ok": not missing,
        "missing": missing,
    }


def audit_add_citation_commits(run_path: Path) -> dict[str, Any]:
    """Write the ``citation_audit`` row. On its own error the row says ``ok=false`` and ``error``."""
    try:
        result = compute_citation_audit(run_path)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail the run
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        write_record(standalone_work_dir(Path(run_path)), EXECUTION_STEP_ID, KIND, **result)
    except Exception:  # noqa: BLE001
        pass
    return result
