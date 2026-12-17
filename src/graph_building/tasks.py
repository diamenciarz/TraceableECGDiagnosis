"""Shared task list for a builder run."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain.tools import tool

from graph_building.paths import RUN_DIR, TASKS_FILENAME
from graph_building.run_state import TASKS_STORE, mutate_store, store_payload

ASSIGNEES = ("orchestrator", "research", "graph", "audit")
STATUSES = ("open", "in_progress", "done", "cancelled")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(run_name: Path) -> Path:
    return RUN_DIR / run_name / TASKS_FILENAME


def _run_dir(path: Path) -> Path:
    path = Path(path)
    if path.name == str(TASKS_FILENAME):
        return path.parent
    return path


def _load(path: Path) -> dict[str, Any]:
    payload = store_payload(_run_dir(path), TASKS_STORE)
    if isinstance(payload, dict) and isinstance(payload.get("tasks"), list):
        return payload
    return {"tasks": []}


def _edit(path: Path, fn: Any) -> Any:
    """Run ``fn(tasks)`` on the committed task list inside one transaction. Returns its value."""
    box: dict[str, Any] = {}

    def apply(current: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(current.get("tasks"), list):
            current["tasks"] = []
        box["value"] = fn(current["tasks"])
        return current

    mutate_store(_run_dir(path), TASKS_STORE, apply, label="tasks")
    return box.get("value")


def add_task_row(run_dir: Path, title: str, notes: str = "", *, assignee: str = "") -> dict[str, Any]:
    """Append one open task to the run's task store and return it."""

    def add(tasks: list[dict[str, Any]]) -> dict[str, Any]:
        task: dict[str, Any] = {
            "id": f"t{len(tasks) + 1}",
            "title": str(title).strip(),
            "status": "open",
            "notes": str(notes or "").strip(),
            "created_at": _now(),
        }
        if assignee:
            task["assignee"] = assignee
        tasks.append(task)
        return task

    return _edit(_path(run_dir), add)


def open_task_lines(run_dir: Path) -> list[str]:
    """One line per open or in-progress task: ``t3: title``."""
    rows = _load(_path(run_dir)).get("tasks") or []
    return [
        f"{row.get('id')}: {row.get('title')}"
        for row in rows
        if str(row.get("status") or "open") in {"open", "in_progress"}
    ]


def get_task_tools(
    run_name: Path,
    *,
    with_assignees: bool = True,
    include_complete: bool = True,
) -> list[Any]:
    path = _path(run_name)

    def _list(status: str = "", assignee: str = "") -> str:
        tasks = list(_load(path).get("tasks") or [])
        if status.strip():
            tasks = [row for row in tasks if row.get("status") == status.strip()]
        if with_assignees and assignee.strip():
            tasks = [row for row in tasks if row.get("assignee") == assignee.strip()]
        return json.dumps(tasks, ensure_ascii=False, indent=2) if tasks else "No tasks."

    def _add(title: str, notes: str = "", assignee: str = "") -> str:
        who = (assignee or "").strip().lower()
        if with_assignees:
            who = who or "orchestrator"
            if who not in ASSIGNEES:
                return f"Error: assignee must be one of {ASSIGNEES}."

        def add(tasks: list[dict[str, Any]]) -> dict[str, Any]:
            task = {
                "id": f"t{len(tasks) + 1}",
                "title": str(title).strip(),
                "status": "open",
                "notes": str(notes or "").strip(),
                "created_at": _now(),
            }
            if with_assignees:
                task["assignee"] = who
            tasks.append(task)
            return task

        return json.dumps(_edit(path, add), ensure_ascii=False)

    def _update(task_id: str, status: str = "", notes: str = "", assignee: str = "") -> str:
        if status.strip() and status.strip() not in STATUSES:
            return f"Error: status must be one of {STATUSES}."
        if assignee.strip() and assignee.strip() not in ASSIGNEES:
            return f"Error: assignee must be one of {ASSIGNEES}."

        def update(tasks: list[dict[str, Any]]) -> dict[str, Any] | None:
            for task in tasks:
                if task.get("id") != task_id:
                    continue
                if status.strip():
                    task["status"] = status.strip()
                if assignee.strip():
                    task["assignee"] = assignee.strip()
                if notes:
                    task["notes"] = str(notes).strip()
                task["updated_at"] = _now()
                return task
            return None

        task = _edit(path, update)
        return json.dumps(task, ensure_ascii=False) if task else f"Error: unknown task {task_id}."

    if with_assignees:
        @tool
        def list_tasks(status: str = "", assignee: str = "") -> str:
            """List the run task list."""
            return _list(status, assignee)

        @tool
        def add_task(title: str, assignee: str = "", notes: str = "") -> str:
            """Add a task. status starts open."""
            return _add(title, notes, assignee)

        @tool
        def update_task(task_id: str, status: str = "", assignee: str = "", notes: str = "") -> str:
            """Update a task. status is open | in_progress | done | cancelled."""
            return _update(task_id, status, notes, assignee)
    else:
        @tool
        def list_tasks(status: str = "") -> str:
            """List the run task list."""
            return _list(status)

        @tool
        def add_task(title: str, notes: str = "") -> str:
            """Add a task. status starts open."""
            return _add(title, notes)

        @tool
        def update_task(task_id: str, status: str = "", notes: str = "") -> str:
            """Update a task. status is open | in_progress | done | cancelled."""
            return _update(task_id, status, notes)

    @tool
    def complete_task(task_id: str, notes: str = "") -> str:
        """Mark a shared task done."""

        def done(tasks: list[dict[str, Any]]) -> dict[str, Any] | None:
            for task in tasks:
                if task.get("id") != task_id:
                    continue
                task["status"] = "done"
                if notes:
                    task["notes"] = str(notes).strip()
                task["updated_at"] = _now()
                return task
            return None

        task = _edit(path, done)
        return json.dumps(task, ensure_ascii=False) if task else f"Error: unknown task {task_id}."

    tools = [list_tasks, add_task, update_task]
    if include_complete:
        tools.append(complete_task)
    return tools
