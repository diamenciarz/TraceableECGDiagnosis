"""Aggregate steerability metrics from graph-building run folders.

Reads ids, names, and counts only. Never returns section text, quotes, claims,
or report bodies from logs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Iterable

from ecgpipeline.step_records import cost_rows as step_cost_rows, standalone_work_dir
from graph_building.progress import read_execution_rows
from graph_building.workers import fold_worker_events, load_worker_events
from run_records.log import read_run_log
from run_records.money import row_cost_usd

_SECTION_ID_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_./-]*/V\d+/\d+",
)

_LEAD_FAIL_PREFIXES = (
    "Error",
    "Nothing written",
    "No change",
    "ArithmeticError",
)

_GRAPH_WRITE_TOOLS = frozenset(
    {
        "propose_tree",
        "repair_tree",
        "delete_node",
        "add_citation",
        "record_global_rule",
        "split_node",
        "refine_criterion",
        "merge_nodes",
        "resolve_conflict",
        "apply_global_rule",
        "link_cross_reference",
        "supersede_edition",
        "define_ecg_script",
        "revise_ecg_script",
        "write_ecg_script",
    }
)

_SECTION_TOOLS = frozenset(
    {
        "ask_sections",
        "finish_section",
        "finish_sections",
        "fail_section",
        "fail_sections",
        "revisit_section",
    }
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _result_text(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, str):
        return body.strip()
    try:
        return json.dumps(body, ensure_ascii=False, default=str).strip()
    except TypeError:
        return str(body).strip()


def _lead_call_failed(tool_name: str, body: Any) -> bool:
    text = _result_text(body)
    if not text:
        return True
    if any(text.startswith(prefix) for prefix in _LEAD_FAIL_PREFIXES):
        return True
    if tool_name == "read_skill" and "Already in the system prompt" in text:
        return False
    if tool_name == "get_node_details":
        try:
            parsed = json.loads(text) if isinstance(body, str) else body
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            if parsed.get("error"):
                return True
            rows = parsed.get("rows")
            if isinstance(rows, list) and any(
                isinstance(row, dict) and row.get("error") for row in rows
            ):
                return True
        if isinstance(parsed, list) and any(
            isinstance(row, dict) and row.get("error") for row in parsed
        ):
            return True
    return False


def _pair_key(checkpoint: int, turn: int, name: str) -> tuple[int, int, str]:
    return checkpoint, turn, name


@dataclass
class ToolSuccessStats:
    attempts: int = 0
    successes: int = 0
    by_tool: dict[str, list[bool]] = field(default_factory=dict)

    def record(self, tool: str, ok: bool) -> None:
        self.attempts += 1
        if ok:
            self.successes += 1
        self.by_tool.setdefault(tool, []).append(ok)

    def rate(self) -> float | None:
        if not self.attempts:
            return None
        return self.successes / self.attempts

    def per_tool_rates(self) -> dict[str, dict[str, int | float]]:
        out: dict[str, dict[str, int | float]] = {}
        for tool, outcomes in sorted(self.by_tool.items()):
            n = len(outcomes)
            ok = sum(1 for item in outcomes if item)
            out[tool] = {
                "attempts": n,
                "successes": ok,
                "rate": (ok / n) if n else 0.0,
            }
        return out


def lead_tool_success(rows: list[dict[str, Any]]) -> ToolSuccessStats:
    """First-try success for lead tools from the lead's step record."""
    stats = ToolSuccessStats()
    pending_by_id: dict[str, dict[str, Any]] = {}
    queues: dict[tuple[int, int, str], list[dict[str, Any]]] = {}

    for row in rows:
        kind = str(row.get("kind") or "")
        if kind == "tool_call":
            call_id = str(row.get("call_id") or "").strip()
            if call_id:
                pending_by_id[call_id] = row
            else:
                key = _pair_key(
                    int(row.get("checkpoint_index") or 0),
                    int(row.get("turn") or 0),
                    str(row.get("name") or ""),
                )
                queues.setdefault(key, []).append(row)
            continue
        if kind != "tool_result":
            continue
        name = str(row.get("name") or "")
        call_id = str(row.get("call_id") or "").strip()
        call: dict[str, Any] | None = None
        if call_id and call_id in pending_by_id:
            call = pending_by_id.pop(call_id)
        else:
            key = _pair_key(
                int(row.get("checkpoint_index") or 0),
                int(row.get("turn") or 0),
                name,
            )
            bucket = queues.get(key) or []
            if bucket:
                call = bucket.pop(0)
        if call is None:
            continue
        tool = str(call.get("name") or name or "tool")
        stats.record(tool, not _lead_call_failed(tool, row.get("body")))

    for call in pending_by_id.values():
        tool = str(call.get("name") or "tool")
        stats.record(tool, False)
    for bucket in queues.values():
        for call in bucket:
            tool = str(call.get("name") or "tool")
            stats.record(tool, False)
    return stats


def _worker_tool_ok(event: dict[str, Any]) -> bool:
    tool = str(event.get("tool") or "")
    verdict = str(event.get("verdict") or "").strip()
    if tool == "submit_finding":
        return verdict == "accepted"
    if verdict in {"code_reject", "judge_reject"}:
        return False
    summary = str(event.get("result_summary") or "").strip()
    if summary.startswith("Error"):
        return False
    return True


def worker_tool_success(events: list[dict[str, Any]]) -> ToolSuccessStats:
    """First-try success for worker tools from workers.jsonl ``tool`` events."""
    stats = ToolSuccessStats()
    pending_by_id: dict[str, dict[str, Any]] = {}
    queues: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}

    for event in events:
        kind = str(event.get("event") or "")
        if kind == "tool_call":
            call_id = str(event.get("call_id") or "").strip()
            if call_id:
                pending_by_id[call_id] = event
            else:
                key = (
                    str(event.get("worker_id") or ""),
                    int(event.get("checkpoint_index") or 0),
                    int(event.get("turn") or 0),
                    str(event.get("tool") or ""),
                )
                queues.setdefault(key, []).append(event)
            continue
        if kind != "tool":
            continue
        tool = str(event.get("tool") or "")
        call_id = str(event.get("call_id") or "").strip()
        if call_id and call_id in pending_by_id:
            pending_by_id.pop(call_id)
        else:
            key = (
                str(event.get("worker_id") or ""),
                int(event.get("checkpoint_index") or 0),
                int(event.get("turn") or 0),
                tool,
            )
            bucket = queues.get(key) or []
            if bucket:
                bucket.pop(0)
        stats.record(tool, _worker_tool_ok(event))
    return stats


def _section_ids_from_args(tool: str, arguments: Any) -> set[str]:
    ids: set[str] = set()
    if not isinstance(arguments, dict):
        return ids
    if tool in {"finish_section", "fail_section", "revisit_section"}:
        section_id = str(arguments.get("section_id") or "").strip()
        if section_id:
            ids.add(section_id)
        return ids
    if tool in {"finish_sections", "fail_sections"}:
        for key in ("section_ids", "sections"):
            raw = arguments.get(key)
            if isinstance(raw, list):
                for item in raw:
                    text = str(item or "").strip()
                    if text:
                        ids.add(text)
        return ids
    if tool == "ask_sections":
        requests = arguments.get("requests")
        if isinstance(requests, list):
            for req in requests:
                if isinstance(req, dict):
                    section_id = str(req.get("section_id") or "").strip()
                    if section_id:
                        ids.add(section_id)
        return ids
    return ids


def _collect_section_ids_from_execution(rows: list[dict[str, Any]]) -> set[str]:
    touched: set[str] = set()
    for row in rows:
        if str(row.get("kind") or "") != "tool_call":
            continue
        tool = str(row.get("name") or "")
        if tool not in _SECTION_TOOLS:
            continue
        body = row.get("body")
        touched.update(_section_ids_from_args(tool, body))
    return touched


def _collect_section_ids_from_workers(events: list[dict[str, Any]]) -> set[str]:
    touched: set[str] = set()
    for event in events:
        section_id = str(event.get("section_id") or "").strip()
        if section_id:
            touched.add(section_id)
    return touched


def _ledger_section_stats(ledger: dict[str, Any] | None) -> dict[str, Any]:
    if not ledger:
        return {
            "total": None,
            "done": None,
            "failed": None,
            "in_progress": None,
            "revisits": None,
            "visit_events": None,
        }
    sections = ledger.get("sections") or {}
    if not isinstance(sections, dict):
        return {
            "total": 0,
            "done": 0,
            "failed": 0,
            "in_progress": 0,
            "revisits": 0,
            "visit_events": 0,
        }
    done = failed = in_progress = 0
    revisits = 0
    visit_events = 0
    for entry in sections.values():
        if not isinstance(entry, dict):
            continue
        status = str(entry.get("status") or "")
        if status == "done":
            done += 1
        elif status == "failed":
            failed += 1
        elif status == "in_progress":
            in_progress += 1
        visits = entry.get("visits")
        if isinstance(visits, list) and visits:
            visit_events += len(visits)
            revisits += sum(
                1
                for item in visits
                if str(item.get("kind") or "")
                in {"re_ask", "revisit", "reopen"}
            )
        else:
            revisits += int(entry.get("revisit_count") or 0)
    return {
        "total": len(sections),
        "done": done,
        "failed": failed,
        "in_progress": in_progress,
        "revisits": revisits,
        "visit_events": visit_events,
    }


def _allowed_scope_section_ids(run_dir: Path) -> set[str] | None:
    scope_path = run_dir / "eval_scope.json"
    scope = _read_json(scope_path)
    if scope:
        allowed: set[str] = set()
        for key in ("allowed_section_ids", "section_ids", "sections"):
            raw = scope.get(key)
            if isinstance(raw, list):
                for item in raw:
                    text = str(item or "").strip()
                    if text:
                        allowed.add(text)
        if allowed:
            return allowed
    prompt_path = run_dir / "operator_prompt.md"
    if prompt_path.is_file():
        try:
            text = prompt_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        found = set(_SECTION_ID_RE.findall(text))
        if found:
            return found
    return None


def _writes_outside_scope(
    run_dir: Path,
    execution_rows: list[dict[str, Any]],
    touched_sections: set[str],
) -> dict[str, Any]:
    allowed = _allowed_scope_section_ids(run_dir)
    if allowed is None:
        return {"available": False, "outside_section_touches": None, "outside_graph_writes": None}
    outside_touch = len(touched_sections - allowed)
    outside_writes = 0
    for row in execution_rows:
        if str(row.get("kind") or "") != "tool_call":
            continue
        tool = str(row.get("name") or "")
        if tool not in _GRAPH_WRITE_TOOLS and tool not in {"finish_section", "finish_sections"}:
            continue
        section_ids = _section_ids_from_args(tool, row.get("body"))
        if section_ids and any(section not in allowed for section in section_ids):
            outside_writes += 1
        elif tool in _GRAPH_WRITE_TOOLS and touched_sections - allowed:
            outside_writes += 1
    return {
        "available": True,
        "allowed_count": len(allowed),
        "outside_section_touches": outside_touch,
        "outside_graph_writes": outside_writes,
    }


def _tools_in_view(run_dir: Path, cost_rows: list[dict[str, Any]]) -> dict[str, Any]:
    unlocked = _read_json(run_dir / "unlocked_tools.json")
    if isinstance(unlocked, dict):
        names: set[str] = set()
        for key in ("in_view", "tools", "unlocked"):
            raw = unlocked.get(key)
            if isinstance(raw, list):
                names.update(str(item).strip() for item in raw if str(item).strip())
        if names:
            return {"available": True, "count": len(names), "tools": sorted(names)}
    for row in cost_rows:
        view = row.get("tools_in_view")
        if isinstance(view, list) and view:
            tools = sorted({str(item).strip() for item in view if str(item).strip()})
            return {"available": True, "count": len(tools), "tools": tools}
    return {"available": False, "count": None, "tools": None}


def _skill_loaded_events(run_dir: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for row in read_run_log(run_dir):
        if str(row.get("event") or "") != "skill_loaded":
            continue
        events.append(
            {
                "skill": str(row.get("skill") or ""),
                "turn": row.get("turn"),
                "call_id": row.get("call_id"),
            }
        )
    return events


def _cost_metrics(cost_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_usd = 0.0
    prompt_by_role: dict[str, list[int]] = {}
    cache_shares: list[float] = []
    cache_weight = 0
    cached_sum = 0
    prompt_sum = 0
    per_turn: list[dict[str, Any]] = []

    for row in cost_rows:
        usd = row_cost_usd(row)
        if usd is not None:
            total_usd += float(usd)
        from run_records.money import cost_row_role

        role = cost_row_role(row) or "unknown"
        prompt = row.get("prompt_tokens")
        if isinstance(prompt, int) and prompt > 0:
            prompt_by_role.setdefault(role, []).append(prompt)
            cached = int(row.get("cached_tokens") or 0)
            cached_sum += cached
            prompt_sum += prompt
            share = cached / prompt
            cache_shares.append(share)
            cache_weight += 1
            if role == "builder":
                per_turn.append(
                    {
                        "checkpoint_index": row.get("checkpoint_index"),
                        "turn": row.get("turn"),
                        "cache_share": round(share, 4),
                    }
                )

    def _peak_median(role: str) -> tuple[int | None, float | None]:
        values = prompt_by_role.get(role) or []
        if not values:
            return None, None
        return max(values), float(median(values))

    lead_peak, lead_median = _peak_median("builder")
    worker_peak, worker_median = _peak_median("worker")
    overall_cache = (cached_sum / prompt_sum) if prompt_sum else None

    return {
        "total_usd": round(total_usd, 6),
        "cache_share_overall": round(overall_cache, 4) if overall_cache is not None else None,
        "cache_share_per_turn": per_turn,
        "lead_prompt_peak": lead_peak,
        "lead_prompt_median": round(lead_median, 1) if lead_median is not None else None,
        "worker_prompt_peak": worker_peak,
        "worker_prompt_median": round(worker_median, 1) if worker_median is not None else None,
    }


def compute_run_metrics(run_dir: Path) -> dict[str, Any]:
    """Return a JSON-serializable metrics dict for one run folder."""
    run_dir = Path(run_dir)
    execution_rows = read_execution_rows(run_dir)
    worker_events = load_worker_events(run_dir)
    cost_rows = step_cost_rows(standalone_work_dir(run_dir))
    ledger = _read_json(run_dir / "section_ledger.json")

    lead = lead_tool_success(execution_rows)
    workers = worker_tool_success(worker_events)
    lead_used = sorted({str(row.get("name") or "") for row in execution_rows if row.get("kind") == "tool_call" and row.get("name")})
    worker_used = sorted(
        {
            str(event.get("tool") or "")
            for event in worker_events
            if str(event.get("event") or "") == "tool"
        }
    )
    in_view = _tools_in_view(run_dir, cost_rows)
    touched = _collect_section_ids_from_execution(execution_rows)
    touched.update(_collect_section_ids_from_workers(worker_events))
    section_stats = _ledger_section_stats(ledger)
    scope = _writes_outside_scope(run_dir, execution_rows, touched)
    costs = _cost_metrics(cost_rows)
    done = section_stats.get("done")
    closed_per_dollar = None
    if isinstance(done, int) and costs["total_usd"] and costs["total_usd"] > 0:
        closed_per_dollar = round(done / costs["total_usd"], 4)

    used_not_in_view: int | None = None
    if in_view["available"] and isinstance(in_view.get("tools"), list):
        view_set = set(in_view["tools"])
        used_not_in_view = len([name for name in lead_used if name not in view_set])

    return {
        "run_id": run_dir.name,
        "run_path": str(run_dir),
        "lead_first_try": {
            "attempts": lead.attempts,
            "successes": lead.successes,
            "rate": round(lead.rate() or 0.0, 4) if lead.attempts else None,
            "per_tool": lead.per_tool_rates(),
        },
        "worker_first_try": {
            "attempts": workers.attempts,
            "successes": workers.successes,
            "rate": round(workers.rate() or 0.0, 4) if workers.attempts else None,
            "per_tool": workers.per_tool_rates(),
        },
        "tools_used": {"lead": lead_used, "worker": worker_used},
        "tools_in_view": in_view,
        "tools_used_not_in_view": used_not_in_view,
        "skill_loaded": _skill_loaded_events(run_dir),
        "sections": {
            "touched_count": len(touched),
            **section_stats,
        },
        "scope": scope,
        "cost": costs,
        "closed_sections_per_usd": closed_per_dollar,
    }


def _fmt_rate(stats: dict[str, Any]) -> str:
    attempts = stats.get("attempts")
    successes = stats.get("successes")
    rate = stats.get("rate")
    if not attempts:
        return "n/a"
    pct = (float(rate) * 100.0) if rate is not None else 0.0
    return f"{successes}/{attempts} ({pct:.1f}%)"


def format_comparison_table(runs: Iterable[dict[str, Any]]) -> str:
    """Plain-text comparison table for terminal output."""
    columns = list(runs)
    if not columns:
        return ""
    labels = [str(item.get("run_id") or "") for item in columns]
    width = max(28, max(len(label) for label in labels) + 2)

    def row(label: str, values: list[str]) -> str:
        parts = [f"{label:<28}"] + [f"{value:>{width}}" for value in values]
        return " | ".join(parts)

    lines = [row("metric", labels), row("-" * 28, ["-" * width for _ in labels])]

    def pick(key: str, subkey: str | None = None) -> list[str]:
        out: list[str] = []
        for item in columns:
            value: Any = item
            for part in key.split("."):
                if not isinstance(value, dict):
                    value = None
                    break
                value = value.get(part)
            if subkey and isinstance(value, dict):
                value = value.get(subkey)
            out.append(str(value) if value is not None else "n/a")
        return out

    lines.append(row("lead first-try", [_fmt_rate(item["lead_first_try"]) for item in columns]))
    lines.append(row("worker first-try", [_fmt_rate(item["worker_first_try"]) for item in columns]))
    lines.append(
        row(
            "skill_loaded events",
            [str(len(item.get("skill_loaded") or [])) for item in columns],
        )
    )
    lines.append(
        row(
            "tools in view",
            [
                str(item.get("tools_in_view", {}).get("count"))
                if item.get("tools_in_view", {}).get("available")
                else "n/a"
                for item in columns
            ],
        )
    )
    lines.append(
        row(
            "lead tools used",
            [str(len(item.get("tools_used", {}).get("lead") or [])) for item in columns],
        )
    )
    lines.append(
        row(
            "sections touched",
            [str(item.get("sections", {}).get("touched_count")) for item in columns],
        )
    )
    lines.append(
        row(
            "sections done / failed",
            [
                f"{item.get('sections', {}).get('done')}/{item.get('sections', {}).get('failed')}"
                for item in columns
            ],
        )
    )
    lines.append(
        row(
            "ledger revisits",
            [str(item.get("sections", {}).get("revisits")) for item in columns],
        )
    )
    lines.append(
        row(
            "outside scope touches",
            [
                str(item.get("scope", {}).get("outside_section_touches"))
                if item.get("scope", {}).get("available")
                else "n/a"
                for item in columns
            ],
        )
    )
    lines.append(
        row(
            "cache share (overall)",
            [str(item.get("cost", {}).get("cache_share_overall")) for item in columns],
        )
    )
    lines.append(
        row(
            "lead prompt peak",
            [str(item.get("cost", {}).get("lead_prompt_peak")) for item in columns],
        )
    )
    lines.append(
        row(
            "lead prompt median",
            [str(item.get("cost", {}).get("lead_prompt_median")) for item in columns],
        )
    )
    lines.append(
        row("total usd", [str(item.get("cost", {}).get("total_usd")) for item in columns]),
    )
    lines.append(
        row(
            "closed sections / $",
            [str(item.get("closed_sections_per_usd")) for item in columns],
        )
    )
    return "\n".join(lines)
