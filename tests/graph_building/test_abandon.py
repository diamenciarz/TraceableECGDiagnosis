from pathlib import Path

from graph_building.abandon import (
    last_checkpoint_dir,
    unclean_exit_run,
)
from graph_building.continuation import write_continuation
from graph_building.GraphBuilder import GraphBuilder
from graph_building.run_state import (
    MEMORY_STORE,
    NODE_HISTORY_STORE,
    persist_run,
    replace_store,
    discard_run_state,
    labelled_manifests,
)


def test_unclean_exit_does_not_copy_over_live_state(tmp_path: Path):
    run = tmp_path / "run_live"
    run.mkdir()
    gb = GraphBuilder()
    from graph_building.run_state import RunState

    state = RunState.load(run)
    state.attach_graph(gb)
    persist_run(run, label="0002_dx_stemi")
    replace_store(run, MEMORY_STORE, {"memory": ["dirty"]})
    replace_store(
        run,
        NODE_HISTORY_STORE,
        {"schema_version": 2, "run_id": "run_live", "events": ["after checkpoint"], "entries": [], "extracted": {}},
    )
    persist_run(run)
    write_continuation(
        run,
        status="running",
        agent_name="V11",
        extra={"last_checkpoint": "0002_dx_stemi"},
    )
    discard_run_state(run)

    result = unclean_exit_run(run)

    assert result["status"] == "stopped"
    assert result["restored"] == "0002_dx_stemi"
    assert result["skipped"] is False
    resumed = RunState.load(run)
    assert resumed.read().payload(MEMORY_STORE)["memory"] == ["dirty"]
    assert resumed.read().payload(NODE_HISTORY_STORE)["events"] == ["after checkpoint"]
    continuation = (run / "continuation.json").read_text(encoding="utf-8")
    assert '"status": "stopped"' in continuation
    assert "0002_dx_stemi" in continuation
    assert "Newest complete state is already on disk" in continuation
    discard_run_state(run)


def test_unclean_exit_skips_completed_run(tmp_path: Path):
    run = tmp_path / "run_done"
    run.mkdir()
    write_continuation(run, status="completed", agent_name="V11")
    result = unclean_exit_run(run)
    assert result["skipped"] is True


def test_last_checkpoint_dir_is_gone(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir()
    gb = GraphBuilder()
    from graph_building.run_state import RunState

    state = RunState.load(run)
    state.attach_graph(gb)
    persist_run(run, label="0003_c")
    write_continuation(run, status="running", agent_name="V9")
    discard_run_state(run)
    assert last_checkpoint_dir(run) is None
    unclean_exit_run(run)
    RunState.load(run)
    assert labelled_manifests(run)[-1][1] == "0003_c"
    discard_run_state(run)
