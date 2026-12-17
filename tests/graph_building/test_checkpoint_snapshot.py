import json
import threading
from tests.helpers.step_fixtures import builder_cost_rows, builder_lead_rows, write_builder_cost_rows, write_builder_lead_rows
from pathlib import Path

from langchain_core.messages import HumanMessage

from graph_building.checkpointing import CheckpointManager
from graph_building.context_offload import ContextOffloadMiddleware
from graph_building.control import request_stop, stop_mode
from graph_building.graph_saving import load_graphml
from graph_building.GraphBuilder import GraphBuilder
from graph_building.run_state import (
    GRAPH_STORE,
    MEMORY_STORE,
    TASKS_STORE,
    labelled_manifests,
    persist_run,
    replace_store,
    state_dir,
)
from graph_building.thread_state import save_messages
from graph_building.tools import create_checkpoint_tool
from tests.graph_building.span_factory import quotes


S1 = "ECG_Emergency_Decision_Making/V1/1"


def _names(run: Path) -> list[str]:
    return [label for _version, label, _payload in labelled_manifests(run)]


def _graph_from_label(run: Path, label: str):
    for _version, name, payload in labelled_manifests(run):
        if name != label:
            continue
        files = payload.get("files") if isinstance(payload.get("files"), dict) else {}
        meta = files.get(GRAPH_STORE) if isinstance(files, dict) else None
        assert isinstance(meta, dict) and meta.get("path")
        return load_graphml(state_dir(run) / str(meta["path"]))
    raise AssertionError(f"no labelled manifest {label}")


def test_checkpoint_is_a_labelled_manifest_not_a_copy(tmp_path: Path):
    gb = GraphBuilder()
    gb.define_diagnosis_node("rca_occlusion", "RCA", [S1], quote=quotes(gb, {S1: "RCA occlusion"}), Name="RCA Occlusion")
    run = tmp_path / "run"
    run.mkdir()
    write_builder_cost_rows(run, [{"usd": 0.1}])
    write_builder_lead_rows(run, [{"kind": "thought", "checkpoint_index": 0, "turn": 0, "title": "Thought", "body": "start"}])
    (run / "progress.json").write_text('{"percent": 40}\n', encoding="utf-8")
    (run / "skills").mkdir()
    (run / "skills" / "grounding.md").write_text("skill", encoding="utf-8")
    ckpt = CheckpointManager(
        run_path=run,
        kg_builder=gb,
        memory_file=run / "memory.json",
        skills_dir=run / "skills",
        agent_name="V9",
    )
    folder = ckpt.create_checkpoint("dx_rca")
    assert folder.is_file()
    assert folder.parent == state_dir(run)
    names = _names(run)
    assert names == ["0001_dx_rca"]
    loaded = _graph_from_label(run, "0001_dx_rca")
    assert loaded.has_node("rca_occlusion")
    assert not (run / "checkpoints").exists()
    assert not (run / "Graph.graphml").exists()
    assert [row["usd"] for row in builder_cost_rows(run)] == [0.1]
    assert [row["title"] for row in builder_lead_rows(run)] == ["Thought"]
    assert (run / "progress.json").is_file()
    assert (run / "continuation.json").is_file()
    assert (run / "skills" / "grounding.md").is_file()


def test_checkpoint_does_not_copy_ecg_feature_scripts(tmp_path: Path):
    gb = GraphBuilder()
    run = tmp_path / "run"
    script = run / "ecg_features" / "concave_st.py"
    script.parent.mkdir(parents=True)
    script.write_text("def compute(ecg):\n    return False\n", encoding="utf-8")
    ckpt = CheckpointManager(
        run_path=run,
        kg_builder=gb,
        memory_file=run / "memory.json",
        skills_dir=run / "skills",
        agent_name="V2",
    )
    ckpt.create_checkpoint("dx_st")
    assert script.is_file()
    assert not (run / "checkpoints").exists()


def test_checkpoint_graph_comes_from_memory_not_live_file(tmp_path: Path):
    gb = GraphBuilder()
    gb.define_diagnosis_node(
        "rca_occlusion", "RCA", [S1], quote=quotes(gb, {S1: "RCA occlusion"}), Name="RCA Occlusion"
    )
    run = tmp_path / "run"
    run.mkdir()
    (run / "Graph.graphml").write_text(
        '<?xml version="1.0"?><graphml><graph><node id="x"><data key="d1">Trunc',
        encoding="utf-8",
    )
    ckpt = CheckpointManager(
        run_path=run,
        kg_builder=gb,
        memory_file=run / "memory.json",
        skills_dir=run / "skills",
        agent_name="V2",
    )
    ckpt.create_checkpoint("dx_rca")
    loaded = _graph_from_label(run, "0001_dx_rca")
    assert loaded.has_node("rca_occlusion")


def test_checkpoint_manifest_includes_memory_and_tasks(tmp_path: Path):
    gb = GraphBuilder()
    run = tmp_path / "run"
    run.mkdir()
    save_messages(run, [HumanMessage(content="keep going")])
    replace_store(run, MEMORY_STORE, {"memory": [{"note": "RCA"}]})
    replace_store(run, TASKS_STORE, {"tasks": [{"id": "t1", "title": "encode"}]})
    persist_run(run)
    ckpt = CheckpointManager(
        run_path=run,
        kg_builder=gb,
        memory_file=run / "memory.json",
        skills_dir=run / "skills",
        agent_name="V2",
    )
    ckpt.create_checkpoint("dx_rca")
    _version, _label, payload = labelled_manifests(run)[-1]
    files = payload["files"]
    assert MEMORY_STORE in files
    assert TASKS_STORE in files
    memory = json.loads((state_dir(run) / files[MEMORY_STORE]["path"]).read_text(encoding="utf-8"))
    tasks = json.loads((state_dir(run) / files[TASKS_STORE]["path"]).read_text(encoding="utf-8"))
    assert memory["memory"][0]["note"] == "RCA"
    assert tasks["tasks"][0]["title"] == "encode"
    assert json.loads((run / "messages.json").read_text(encoding="utf-8"))[0]["kwargs"]["content"] == "keep going"


def test_checkpoint_tool_records_checkpoint_stop(tmp_path: Path):
    gb = GraphBuilder()
    run = tmp_path / "run"
    run.mkdir()
    ckpt = CheckpointManager(
        run_path=run,
        kg_builder=gb,
        memory_file=run / "memory.json",
        skills_dir=run / "skills",
        agent_name="V9",
    )
    request_stop(run, mode="checkpoint")
    assert stop_mode(run) == "checkpoint"
    tool = create_checkpoint_tool(ckpt)
    message = tool.invoke({"label": "dx_stemi", "note": "done"})
    assert "stop" in message.lower()
    assert (run / "continuation.json").read_text(encoding="utf-8").find("stopped") >= 0
    extra = tool.invoke({"label": "dx_other", "note": "same turn"})
    assert extra.startswith("Error:")
    assert "dx_stemi" in extra
    assert _names(run) == ["0001_dx_stemi"]


def _manager(tmp_path: Path) -> tuple[CheckpointManager, Path]:
    run = tmp_path / "run"
    run.mkdir()
    ckpt = CheckpointManager(
        run_path=run,
        kg_builder=GraphBuilder(),
        memory_file=run / "memory.json",
        skills_dir=run / "skills",
        agent_name="V3",
    )
    return ckpt, run


def test_second_tool_checkpoint_in_a_turn_writes_nothing(tmp_path: Path):
    ckpt, run = _manager(tmp_path)
    tool = create_checkpoint_tool(ckpt)
    first = tool.invoke({"label": "dx_large", "note": "chunk"})
    second = tool.invoke({"label": "dx_other", "note": "no"})
    assert first.startswith("Checkpoint 'dx_large' saved")
    assert second == (
        "Error: this turn already saved checkpoint 'dx_large'. "
        "Keep working. Checkpoint again after the next coherent set of diagnoses."
    )
    assert _names(run) == ["0001_dx_large"]
    assert "coherent set of diagnoses" in (tool.description or "")
    assert "once per turn" not in (tool.description or "").lower()


def test_begin_model_turn_allows_the_next_checkpoint(tmp_path: Path):
    ckpt, run = _manager(tmp_path)
    tool = create_checkpoint_tool(ckpt)
    tool.invoke({"label": "dx_one"})
    middleware = ContextOffloadMiddleware(run, on_model_turn=ckpt.begin_model_turn)
    middleware.before_model({"messages": []})
    second = tool.invoke({"label": "dx_two"})
    assert second.startswith("Checkpoint 'dx_two' saved")
    assert _names(run) == ["0001_dx_one", "0002_dx_two"]


def test_overlapping_tool_checkpoints_keep_the_first(tmp_path: Path):
    ckpt, run = _manager(tmp_path)
    tool = create_checkpoint_tool(ckpt)
    gate = threading.Barrier(2)
    results: list[str] = []

    def call(label: str) -> None:
        gate.wait()
        results.append(tool.invoke({"label": label}))

    threads = [threading.Thread(target=call, args=(label,)) for label in ("dx_a", "dx_b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    errors = [text for text in results if text.startswith("Error:")]
    saved = [text for text in results if text.startswith("Checkpoint ")]
    assert len(saved) == 1
    assert len(errors) == 1
    assert "coherent set of diagnoses" in errors[0]
    assert len(_names(run)) == 1


def test_manager_create_checkpoint_is_not_limited_to_one_per_turn(tmp_path: Path):
    ckpt, run = _manager(tmp_path)
    ckpt.create_checkpoint("dx_a")
    ckpt.create_checkpoint("dx_b")
    assert _names(run) == ["0001_dx_a", "0002_dx_b"]
