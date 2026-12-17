"""Compare two diagnosis-reasoning run directories (STA-126 / E1).

Reads counts only: turns, wall time, unsupported exclusions, report-ledger
mismatches, and check rejections. Never returns report prose, quotes, or
patient text.

V5 run dirs under ``data/generated/reasoning_runs/`` are the primary input.
A folder that only has a V4 ``*_reasoning.jsonl`` still yields turns, wall
time, and rejection counts; ledger metrics are left as null.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from ecgpipeline.jsonl import read_jsonl_dicts
from ecgpipeline.step_records import cost_rows as step_cost_rows
from ecgpipeline.step_records import execution_rows as lead_execution_rows
from reasoning.case_builder import RULE_STATUS_NOT_EVALUABLE
from reasoning.checks import submit_check_issues
from reasoning.paths import REPORT_JSON_FILENAME, REPORT_MD_FILENAME
from reasoning.preclose import STATUS_ABSENT
from reasoning.resolve import rule_is_not_evaluable
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
    peek_reasoning_run_state,
)
from run_records.names import RUN_LOG_FILENAME

METRIC_KEYS = (
    "turns",
    "wall_time_s",
    "unsupported_exclusions",
    "report_ledger_mismatches",
    "check_rejections",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _parse_iso(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _wall_time_s(timestamps: list[Any]) -> float | None:
    parsed = [item for item in (_parse_iso(raw) for raw in timestamps) if item is not None]
    if len(parsed) < 2:
        return 0.0 if parsed else None
    delta = max(parsed) - min(parsed)
    return round(delta.total_seconds(), 3)


def _ledger_rows(ledger: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    payload = ledger if isinstance(ledger, Mapping) else {}
    rows = payload.get("rows") if isinstance(payload.get("rows"), dict) else {}
    return {str(key): dict(value) for key, value in rows.items() if isinstance(value, dict)}


def _evidence_items(evidence: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    payload = evidence if isinstance(evidence, Mapping) else {}
    items = payload.get("items") if isinstance(payload.get("items"), dict) else {}
    return {str(key): dict(value) for key, value in items.items() if isinstance(value, dict)}


def _analysable_beats(case: Mapping[str, Any] | None) -> int:
    evaluability = (case or {}).get("evaluability") if isinstance(case, Mapping) else {}
    if not isinstance(evaluability, dict):
        return 0
    try:
        return int(evaluability.get("analysable_beats") or 0)
    except (TypeError, ValueError):
        return 0


def _rule_status(case: Mapping[str, Any], rule_id: str) -> str:
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    rules = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    meta = rules.get(rule_id) if isinstance(rules, dict) else None
    if isinstance(meta, dict):
        return str(meta.get("status") or "")
    return ""


def _ref_rule_id(ref: str) -> str:
    text = str(ref or "").strip()
    if not text.startswith("rule:"):
        return ""
    body = text[len("rule:") :]
    if "@" in body:
        body = body.split("@", 1)[0]
    return body.strip()


def unsupported_exclusion_ids(
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> list[str]:
    """Absent rows whose cited rules were not evaluable, or a zero-beat window."""
    rows = _ledger_rows(ledger)
    items = _evidence_items(evidence)
    zero_window = _analysable_beats(case) == 0
    found: list[str] = []
    for dx_id, row in rows.items():
        if str(row.get("status") or "") != STATUS_ABSENT:
            continue
        if zero_window:
            found.append(dx_id)
            continue
        unsupported = False
        live = 0
        for eid in row.get("evidence_ids") or []:
            item = items.get(str(eid))
            if not isinstance(item, dict) or item.get("retired"):
                continue
            live += 1
            for resolved in item.get("resolved") or []:
                if isinstance(resolved, dict) and (
                    resolved.get("scheme") == "rule" and rule_is_not_evaluable(resolved)
                ):
                    unsupported = True
            for ref in item.get("refs") or []:
                rule_id = _ref_rule_id(str(ref))
                if rule_id and _rule_status(case, rule_id) == RULE_STATUS_NOT_EVALUABLE:
                    unsupported = True
        if live == 0 or unsupported:
            found.append(dx_id)
    return found


def report_ledger_mismatch_count(
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any],
    report: Mapping[str, Any],
) -> int:
    issues, _by_ev, _by_embed = submit_check_issues(
        case=case,
        evidence=evidence,
        ledger=ledger,
        report=report,
    )
    return len(issues)


def _check_rejection_count(
    checks: Mapping[str, Any] | None,
    execution_rows: list[dict[str, Any]],
    v4_events: list[dict[str, Any]],
) -> int:
    from_log = 0
    for row in execution_rows:
        if str(row.get("kind") or "") != "tool_result":
            continue
        body = row.get("body")
        text = body if isinstance(body, str) else json.dumps(body, default=str) if body else ""
        if str(text).lstrip().startswith("Error:"):
            from_log += 1
    failures = checks.get("failures") if isinstance(checks, Mapping) else None
    from_store = 0
    if isinstance(failures, list):
        for item in failures:
            if not isinstance(item, dict):
                continue
            try:
                from_store += int(item.get("count") or 0)
            except (TypeError, ValueError):
                from_store += 1
    from_v4 = sum(1 for event in v4_events if str(event.get("kind") or "") == "rejection")
    return from_log + from_store + from_v4


def _v4_jsonl_paths(run_dir: Path) -> list[Path]:
    found: list[Path] = []
    for path in sorted(run_dir.glob("*_reasoning.jsonl")):
        found.append(path)
    nested = run_dir / "run.jsonl"
    if nested.is_file():
        found.append(nested)
    return found


def _v5_stores(run_dir: Path) -> dict[str, dict[str, Any]] | None:
    existing = peek_reasoning_run_state(run_dir)
    if existing is not None:
        state = existing
    else:
        try:
            state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
        except Exception:
            return None
    snapshot = state.read()
    stores: dict[str, dict[str, Any]] = {}
    for name in (CASE_STORE, LEDGER_STORE, EVIDENCE_STORE, REPORT_STORE, CHECKS_STORE):
        payload = snapshot.payload(name)
        stores[name] = payload if isinstance(payload, dict) else {}
    if not stores[CASE_STORE].get("candidates") and not stores[LEDGER_STORE].get("rows"):
        return None
    return stores


def _turns_from_execution(rows: list[dict[str, Any]]) -> int | None:
    turns = [
        int(row.get("turn") or 0)
        for row in rows
        if isinstance(row.get("turn"), (int, float)) or str(row.get("turn") or "").isdigit()
    ]
    if turns:
        return max(turns)
    modelish = [
        row
        for row in rows
        if str(row.get("kind") or "") in {"thought", "tool_call", "model_call"}
    ]
    return len(modelish) or None


def compute_reasoning_run_metrics(run_dir: Path) -> dict[str, Any]:
    """Return a JSON-serializable metrics dict for one run folder."""
    run_dir = Path(run_dir)
    execution_rows = lead_execution_rows(run_dir)
    cost_rows = step_cost_rows(run_dir)
    run_log_rows = read_jsonl_dicts(run_dir / RUN_LOG_FILENAME)
    v4_events: list[dict[str, Any]] = []
    for path in _v4_jsonl_paths(run_dir):
        v4_events.extend(read_jsonl_dicts(path))

    timestamps: list[Any] = []
    for row in execution_rows:
        timestamps.append(row.get("timestamp") or row.get("at"))
    for row in cost_rows:
        timestamps.append(row.get("at") or row.get("timestamp"))
    for row in run_log_rows:
        timestamps.append(row.get("at") or row.get("started_at") or row.get("ended_at"))
    for event in v4_events:
        timestamps.append(event.get("at"))

    stores = _v5_stores(run_dir)
    case = stores.get(CASE_STORE) if stores else {}
    ledger = stores.get(LEDGER_STORE) if stores else {}
    evidence = stores.get(EVIDENCE_STORE) if stores else {}
    report = stores.get(REPORT_STORE) if stores else {}
    checks = stores.get(CHECKS_STORE) if stores else {}

    if stores:
        exclusions = unsupported_exclusion_ids(case, ledger, evidence)
        mismatches = report_ledger_mismatch_count(case, ledger, evidence, report)
    else:
        exclusions = None
        mismatches = None

    turns = _turns_from_execution(execution_rows)
    if turns is None and cost_rows:
        turns = len(cost_rows)
    if turns is None and v4_events:
        turns = sum(1 for event in v4_events if str(event.get("kind") or "") == "model_call")

    report_json = _read_json(run_dir / REPORT_JSON_FILENAME) or {}
    submitted = bool((report or {}).get("submitted") or report_json.get("submitted"))
    incomplete = bool((report or {}).get("incomplete") or report_json.get("incomplete"))

    return {
        "run_id": run_dir.name,
        "run_path": str(run_dir),
        "turns": turns,
        "model_calls": len(cost_rows) or None,
        "wall_time_s": _wall_time_s(timestamps),
        "unsupported_exclusions": None if exclusions is None else len(exclusions),
        "unsupported_exclusion_ids": exclusions,
        "report_ledger_mismatches": mismatches,
        "check_rejections": _check_rejection_count(checks, execution_rows, v4_events),
        "submitted": submitted,
        "incomplete": incomplete,
        "has_report_md": (run_dir / REPORT_MD_FILENAME).is_file(),
        "source": "v5" if stores else ("v4_jsonl" if v4_events else "unknown"),
    }


def format_comparison_table(runs: Iterable[Mapping[str, Any]]) -> str:
    """Plain-text comparison table for the five E1 columns."""
    columns = [dict(item) for item in runs]
    if not columns:
        return ""
    labels = [str(item.get("run_id") or item.get("run_path") or "") for item in columns]
    width = max(22, max(len(label) for label in labels) + 2)

    def row(label: str, values: list[str]) -> str:
        parts = [f"{label:<28}"] + [f"{value:>{width}}" for value in values]
        return " | ".join(parts)

    def cell(item: Mapping[str, Any], key: str) -> str:
        value = item.get(key)
        return "n/a" if value is None else str(value)

    lines = [row("metric", labels), row("-" * 28, ["-" * width for _ in labels])]
    for key in METRIC_KEYS:
        lines.append(row(key, [cell(item, key) for item in columns]))
    return "\n".join(lines)
