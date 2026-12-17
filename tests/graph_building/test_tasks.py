import json
from pathlib import Path

from graph_building import tasks as taskmod


def _tools(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(taskmod, "RUN_DIR", tmp_path)
    return {item.name: item for item in taskmod.get_task_tools(Path("run_test"))}


def test_task_tools_roundtrip(tmp_path: Path, monkeypatch):
    tools = _tools(tmp_path, monkeypatch)
    added = json.loads(tools["add_task"].invoke({"title": "encode RCA", "assignee": "graph"}))
    assert added["id"] == "t1"
    assert added["status"] == "open"
    listed = tools["list_tasks"].invoke({"assignee": "graph"})
    assert "encode RCA" in listed
    done = json.loads(tools["complete_task"].invoke({"task_id": "t1"}))
    assert done["status"] == "done"
    open_only = tools["list_tasks"].invoke({"status": "open"})
    assert open_only == "No tasks."
    from graph_building.run_state import TASKS_STORE, store_payload

    saved = store_payload(tmp_path / "run_test", TASKS_STORE)
    assert saved["tasks"][0]["status"] == "done"


def test_task_tools_reject_bad_assignee(tmp_path: Path, monkeypatch):
    tools = _tools(tmp_path, monkeypatch)
    bad = tools["add_task"].invoke({"title": "x", "assignee": "nobody"})
    assert bad.startswith("Error")
