"""Issue 2: graph copy-on-write, remaining stores, labelled checkpoints.

Fake graphs only. No LLM calls and no source-document text.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import MappingProxyType

import networkx as nx
import pytest

from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import (
    GRAPH_STORE,
    KEEP_RECENT_MANIFESTS,
    LEDGER_STORE,
    NODE_HISTORY_STORE,
    STORES,
    RunState,
    RunStateError,
    discard_run_state,
    persist_run,
    state_dir,
    store_payload,
)
def _bind(run: Path, builder: GraphBuilder | None = None) -> tuple[RunState, GraphBuilder]:
    discard_run_state(run)
    run.mkdir(parents=True, exist_ok=True)
    state = RunState.load(run)
    gb = builder or GraphBuilder()
    state.attach_graph(gb)
    return state, gb


def test_transient_read_error_cannot_shrink_node_history(tmp_path: Path, monkeypatch):
    run = tmp_path / "run"
    state, _gb = _bind(run)
    history = NodeHistoryLog(run)
    history.append(
        op="created",
        node="dx_one",
        thoughts="The section names this diagnosis.",
        quotes=[],
        sources=["-1"],
        tool="define_diagnosis_node",
    )
    assert len(history.events()) == 1

    def boom(*_args, **_kwargs):
        raise OSError("transient")

    monkeypatch.setattr(Path, "read_text", boom)
    monkeypatch.setattr(Path, "read_bytes", boom)
    history.append(
        op="edited",
        node="dx_one",
        thoughts="The same diagnosis is restated.",
        quotes=[],
        sources=["-1"],
        tool="modify_diagnosis_node",
    )
    assert len(history.events()) == 2
    payload = store_payload(run, NODE_HISTORY_STORE)
    assert len(payload["events"]) == 2


def test_checkpoint_manifest_lists_every_store_and_survives_pruning(tmp_path: Path):
    run = tmp_path / "run"
    state, gb = _bind(run)
    ckpt = CheckpointManager(run, gb, run / "memory.json", agent_name="V5")
    labelled = ckpt.create_checkpoint("dx_rca")
    assert labelled.is_file()
    labelled_version = max(state.persister.known)
    manifest = state.persister.known[labelled_version]
    assert set(manifest["files"]) == {name for name, spec in STORES.items() if not spec.opt_in}
    assert "audit_flags" not in manifest["files"]
    assert LEDGER_STORE in manifest["files"]
    assert "ask_sections_cache" not in manifest["files"]
    assert str(manifest.get("label") or "") == "0001_dx_rca"
    for index in range(KEEP_RECENT_MANIFESTS + 4):
        with state.write(f"pad-{index}") as tx:
            tx.replace(
                LEDGER_STORE,
                {"schema_version": 1, "sections": {f"s{index}": {"status": "open"}}},
            )
        persist_run(run)
    state.persister.prune()
    assert labelled_version in state.persister.known
    assert str(state.persister.known[labelled_version].get("label") or "") == "0001_dx_rca"
    assert (state_dir(run) / labelled.name).is_file() or any(
        path.name.startswith("manifest.v")
        and state.persister.known.get(
            int(path.name.split(".v")[1].split(".")[0])
        )
        for path in state_dir(run).glob("manifest.v*.json")
    )


def test_resume_equals_pre_stop_state_and_corrupt_store_names_the_file(tmp_path: Path):
    run = tmp_path / "run"
    state, gb = _bind(run)
    with state.write("memory") as tx:
        tx.replace("memory", {"memory": [{"category": "plan", "note": "keep this"}]})
    persist_run(run)
    snapshot = state.read()
    version = snapshot.version
    discard_run_state(run)
    resumed = RunState.load(run)
    assert resumed.version == version
    assert resumed.read().payload("memory")["memory"][0]["note"] == "keep this"

    files = resumed._manifest_files
    memory_meta = files["memory"]
    corrupt = state_dir(run) / str(memory_meta["path"])
    corrupt.write_text("{not json", encoding="utf-8")
    discard_run_state(run)
    with pytest.raises(RunStateError, match="memory"):
        RunState.load(run)


def test_snapshot_graph_iteration_survives_commits_and_abort_rolls_back(tmp_path: Path):
    run = tmp_path / "run"
    state, gb = _bind(run)
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        snap = state.read()
        graph = snap.graph.G if snap.graph is not None else gb.G
        try:
            while not stop.is_set():
                total = 0
                for _node in graph.nodes:
                    total += 1
                for _edge in graph.edges:
                    total += 1
                if total < 0:
                    break
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for index in range(100):
            with state.write(f"add-{index}") as tx:
                tx.touch_graph()
                gb.G.add_node(f"dx_{index}")
        snap = state.read()
        frozen = snap.graph.G
        assert getattr(frozen, "frozen", False)
        before = gb.G.number_of_nodes()
        try:
            with state.write("abort") as tx:
                tx.touch_graph()
                gb.G.add_node("dx_abort")
                raise RuntimeError("roll back")
        except RuntimeError:
            pass
        assert gb.G.number_of_nodes() == before
        assert not gb.G.has_node("dx_abort")
        with pytest.raises((TypeError, nx.NetworkXError, AttributeError)):
            if isinstance(frozen, MappingProxyType):
                frozen["x"] = 1  # type: ignore[index]
            else:
                frozen.add_node("should_fail")
    finally:
        stop.set()
        thread.join(timeout=5)
    assert errors == []
    assert "changed size during iteration" not in " ".join(str(item) for item in errors)
