"""Tool docs for reasoning agent packages (Diagnosis Reasoning Agent panel)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ecgpipeline.atomic_io import replace_text
from graph_building.skill_index import gated_tool_skills, load_skill_catalog
from graph_building.tool_catalog import _group_tools, format_tool_text
from reasoning.read_tools import make_read_tools_from_case
from reasoning.run_state import ReasoningRunState
from reasoning.turn_loop import is_turn_loop_package, package_extra_tools

BOUND_TOOLS_FILENAME = "tools.json"

_REASONING_LEAD_GROUPS: list[tuple[str, str, frozenset[str]]] = [
    (
        "changes",
        "Changes since last run",
        frozenset({"changes_since_last_run"}),
    ),
    (
        "case",
        "Case reads",
        frozenset(
            {
                "inspect_diagnosis",
                "inspect_diagnosis_detail",
                "inspect_rule",
                "inspect_feature",
                "rule_timeline",
                "feature_series",
                "inspect_beat_signal",
                "read_patient",
                "read_document",
                "missing_info",
                "kb_attributes",
                "standard_statement",
            }
        ),
    ),
    (
        "workers",
        "Workers",
        frozenset(
            {
                "worker_status",
                "wait_for_workers",
                "ask_worker",
                "wait_for",
                "reopen",
                "accept_verdicts",
                "freeze_values",
            }
        ),
    ),
    ("decide", "Decide", frozenset({"decide"})),
    (
        "report",
        "Report",
        frozenset(
            {"write_interpretation", "write_report", "view_report", "submit_report", "request_context_tab"}
        ),
    ),
]


def _lead_groups(agent_name: str) -> list[tuple[str, str, frozenset[str]]]:
    from reasoning.turn_loop import config_flag, load_package_config

    groups = [tuple(row) for row in _REASONING_LEAD_GROUPS]
    if not config_flag(load_package_config(agent_name), "mapped_context_only"):
        return groups
    updated: list[tuple[str, str, frozenset[str]]] = []
    for group_id, title, names in groups:
        if group_id == "case":
            names = frozenset((set(names) - {"read_document"}) | {"read_context_note"})
        updated.append((group_id, title, names))
    return updated


def lead_tools_for_agent(agent_name: str = "V8") -> list[Any]:
    """Same LangChain tools the turn loop binds (read tools + run.py extras)."""
    if not is_turn_loop_package(agent_name):
        return []
    from reasoning.turn_loop import config_flag, load_package_config

    mapped = config_flag(load_package_config(agent_name), "mapped_context_only")
    empty_case = {"schema_version": 1, "candidates": [], "mapped_context_only": mapped}
    read_tools = make_read_tools_from_case(empty_case, mapped_context_only=mapped)
    with tempfile.TemporaryDirectory(prefix="reasoning_tool_catalog_") as raw:
        state = ReasoningRunState.load(Path(raw))
        extras = package_extra_tools(state, agent_name=agent_name)
    return list(read_tools) + list(extras)


def lead_tool_names(agent_name: str = "V8") -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for item in lead_tools_for_agent(agent_name):
        name = str(getattr(item, "name", "") or "").strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def catalog_for_reasoning_agent(agent_path: Path) -> list[dict[str, Any]]:
    """Tool descriptions in the builder Agent Instructions shape."""
    agent_path = Path(agent_path)
    if not is_turn_loop_package(agent_path.name):
        return []
    tools = lead_tools_for_agent(agent_path.name)
    return catalog_from_tools(tools, agent_path=agent_path)


def catalog_from_tools(tools: Sequence[Any], *, agent_path: Path | None = None) -> list[dict[str, Any]]:
    skill_for: dict[str, str] = {}
    if agent_path is not None:
        skills_dir = Path(agent_path) / "skills"
        skill_for = gated_tool_skills(load_skill_catalog(skills_dir if skills_dir.is_dir() else None))
    groups = _lead_groups(agent_path.name) if agent_path is not None else _REASONING_LEAD_GROUPS
    lead = _group_tools(list(tools), groups=groups, skill_for=skill_for)
    return [{"id": "lead", "title": "Lead", "groups": lead}]


def bound_tool_records(tools: Sequence[Any]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in tools:
        name = str(getattr(item, "name", "") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        records.append(
            {
                "id": name,
                "title": name,
                "content": format_tool_text(item),
            }
        )
    return records


def persist_bound_tools(run_dir: Path, tools: Sequence[Any]) -> Path:
    """Write the bound tool schemas once, from the list passed to create_agent."""
    path = Path(run_dir) / BOUND_TOOLS_FILENAME
    if path.is_file():
        return path
    payload = {"tools": bound_tool_records(tools)}
    replace_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return path


def load_bound_tool_records(run_dir: Path) -> list[dict[str, str]]:
    path = Path(run_dir) / BOUND_TOOLS_FILENAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = raw.get("tools") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return []
    records: list[dict[str, str]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        name = str(item.get("id") or item.get("name") or "").strip()
        if not name:
            continue
        records.append(
            {
                "id": name,
                "title": str(item.get("title") or name),
                "content": str(item.get("content") or item.get("description") or ""),
            }
        )
    return records


def catalog_from_bound_records(records: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    class _Record:
        def __init__(self, row: dict[str, str]) -> None:
            self.name = row["id"]
            self.description = row.get("content") or ""

    tools = [_Record(row) for row in records]
    lead = _group_tools(tools, groups=_REASONING_LEAD_GROUPS, skill_for={})
    # Preserve stored content (already formatted) instead of re-deriving from a stub.
    by_id = {row["id"]: row for row in records}
    for group in lead:
        for tool in group.get("tools") or []:
            stored = by_id.get(str(tool.get("id") or ""))
            if stored:
                tool["content"] = stored.get("content") or tool.get("content") or ""
                tool["title"] = stored.get("title") or tool.get("title") or tool["id"]
    return [{"id": "lead", "title": "Lead", "groups": lead}]


def tool_text_for_agent(agent_name: str, tool_name: str) -> str:
    for item in lead_tools_for_agent(agent_name):
        if getattr(item, "name", None) == tool_name:
            return format_tool_text(item)
    return ""
