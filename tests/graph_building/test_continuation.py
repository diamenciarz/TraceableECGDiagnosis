from pathlib import Path

from tests.graph_building.span_factory import quotes
from graph_building.continuation import (
    ARTIFACTS,
    apply_operator_prompt,
    copy_continuation_artifacts,
    seed_run_workspace,
    write_continuation,
    write_progress,
)
from graph_building.control import request_stop, stop_requested
from graph_building.GraphBuilder import GraphBuilder
from graph_building.run_state import (
    MEMORY_STORE,
    TASKS_STORE,
    RunState,
    discard_run_state,
    persist_run,
    replace_store,
    state_dir,
)
from graph_building.tools import report_progress_tool


S1 = "ECG_Emergency_Decision_Making/V1/1"


def test_report_progress_writes_percent(tmp_path: Path):
    tool = report_progress_tool(tmp_path)
    message = tool.invoke({"percent": 37.4, "note": "Finished STEMI tree"})
    assert "37%" in message or "37.4" in message
    payload = (tmp_path / "progress.json").read_text(encoding="utf-8")
    assert "Finished STEMI tree" in payload
    assert "37.4" in payload


def test_continuation_snapshot_lists_present_artifacts(tmp_path: Path):
    gb = GraphBuilder()
    gb.define_diagnosis_node("rca_occlusion", "RCA", [S1], quote=quotes(gb, {S1: "RCA occlusion"}), Name="RCA Occlusion")
    state = RunState.load(tmp_path)
    state.attach_graph(gb)
    persist_run(tmp_path)
    write_progress(tmp_path, 42, "mid diagnosis")
    payload = write_continuation(
        tmp_path,
        status="stopped",
        agent_name="V9",
        note="Stopped by operator",
    )
    assert payload["status"] == "stopped"
    assert payload["artifacts"]["graph"] == "Graph.graphml"
    assert payload["artifacts"]["memory"] == "memory.json"
    assert payload["last_progress"]["percent"] == 42
    assert "graph" in ARTIFACTS
    discard_run_state(tmp_path)


def test_apply_operator_prompt_none_keeps_inherited_file(tmp_path: Path):
    path = tmp_path / "operator_prompt.md"
    path.write_text("parent instructions\n", encoding="utf-8")
    apply_operator_prompt(tmp_path, None)
    assert path.read_text(encoding="utf-8") == "parent instructions\n"
    apply_operator_prompt(tmp_path, "")
    assert not path.is_file()
    apply_operator_prompt(tmp_path, "Prefer the later edition.")
    assert path.read_text(encoding="utf-8") == "Prefer the later edition.\n"


def test_copy_then_apply_replaces_inherited_prompt(tmp_path: Path):
    parent = tmp_path / "parent"
    dest = tmp_path / "child"
    parent.mkdir()
    RunState.load(parent)
    persist_run(parent, label="seed")
    (parent / "operator_prompt.md").write_text("old prompt\n", encoding="utf-8")
    copy_continuation_artifacts(parent, dest)
    assert (dest / "operator_prompt.md").read_text(encoding="utf-8") == "old prompt\n"
    apply_operator_prompt(dest, "new prompt")
    assert (dest / "operator_prompt.md").read_text(encoding="utf-8") == "new prompt\n"
    copy_continuation_artifacts(parent, dest)
    apply_operator_prompt(dest, "")
    assert not (dest / "operator_prompt.md").is_file()
    discard_run_state(parent)
    discard_run_state(dest)


def test_fork_copy_skips_messages_json(tmp_path: Path):
    parent = tmp_path / "parent"
    dest = tmp_path / "child"
    parent.mkdir()
    state = RunState.load(parent)
    persist_run(parent, label="seed")
    (parent / "messages.json").write_text("[]", encoding="utf-8")
    write_continuation(parent, status="stopped", agent_name="V2")
    copied = copy_continuation_artifacts(
        parent, dest, skip=("messages.json",), status="forked"
    )
    assert "state" in copied
    assert "messages.json" not in copied
    assert not (dest / "messages.json").is_file()
    assert state_dir(dest).is_dir()
    payload = (dest / "continuation.json").read_text(encoding="utf-8")
    assert '"status": "forked"' in payload
    discard_run_state(parent)
    discard_run_state(dest)


def test_copy_continuation_and_stop_flag(tmp_path: Path):
    parent = tmp_path / "parent"
    dest = tmp_path / "child"
    parent.mkdir()
    state = RunState.load(parent)
    with state.write("tasks") as tx:
        tx.replace(TASKS_STORE, {"tasks": []})
    persist_run(parent)
    write_continuation(parent, status="stopped", agent_name="V9")
    copied = copy_continuation_artifacts(parent, dest)
    assert "state" in copied
    assert state_dir(dest).is_dir()
    assert (dest / "continuation.json").is_file()
    request_stop(parent)
    assert stop_requested(parent)
    assert not stop_requested(dest)
    discard_run_state(parent)
    discard_run_state(dest)


def test_seed_run_workspace_writes_state_manifest(tmp_path: Path):
    seed_run_workspace(tmp_path, agent_name="V2")
    assert (state_dir(tmp_path) / "manifest.v000001.json").is_file()
    assert not (tmp_path / "Graph.graphml").exists()
    assert not (tmp_path / "memory.json").exists()
    assert not (tmp_path / "tasks.json").exists()
    assert not (tmp_path / "diagnosis_concepts.json").exists()
    assert not (tmp_path / "node_history.json").exists()
    assert not (tmp_path / "section_reasoning.json").exists()
    assert not (tmp_path / "execution_log.jsonl").exists()
    assert not (tmp_path / "cost.jsonl").exists()
    assert (tmp_path / "progress.json").is_file()
    assert (tmp_path / "continuation.json").is_file()
    assert not (tmp_path / "checkpoints").exists()
    discard_run_state(tmp_path)
    state = RunState.load(tmp_path)
    graph = state.graph.G if state.graph is not None else None
    assert graph is not None
    assert graph.number_of_nodes() > 0
    discard_run_state(tmp_path)


def test_seed_run_workspace_keeps_existing_graph(tmp_path: Path):
    gb = GraphBuilder()
    gb.define_diagnosis_node("rca_occlusion", "RCA", [S1], quote=quotes(gb, {S1: "RCA occlusion"}), Name="RCA Occlusion")
    state = RunState.load(tmp_path)
    state.attach_graph(gb)
    persist_run(tmp_path)
    discard_run_state(tmp_path)
    replace_store(tmp_path, MEMORY_STORE, {"memory": [{"id": "keep"}]})
    persist_run(tmp_path)
    discard_run_state(tmp_path)
    seed_run_workspace(tmp_path, agent_name="V2")
    discard_run_state(tmp_path)
    resumed = RunState.load(tmp_path)
    assert resumed.read().payload(MEMORY_STORE)["memory"][0]["id"] == "keep"
    loaded = resumed.graph.G if resumed.graph is not None else None
    assert loaded is not None and loaded.has_node("rca_occlusion")
    discard_run_state(tmp_path)
